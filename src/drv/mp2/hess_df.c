#include "priv.h"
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

static int mp2_hess_df_resp_c(const mp2_hess_ctx *restrict ctx, double *c_out) {
    const gdft_wfn *w = ctx->w;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
    double *dens_in = malloc((size_t)(2 * nxu * nn) * sizeof(double));
    if (!dens_in)
        return -1;
    for (int64_t e = 0; e < nxu * nn; e++)
        dens_in[e] = (double)p_tot_x_sum[e], dens_in[nxu * nn + e] = (double)d_scf_x_all[e];
    gdft_df_coul(bl, w->dfb, &d->mf, n, d->pack, dens_in, 2 * nxu, c_out, NULL, nthreads);
    free(dens_in);
            /* Complete c_mp2_x and c_scf_x with explicit integral derivatives: V^-1 ( (P|D)^(x) - V^(x) c ) */
            {
                const int64_t limit_c = (16 * 1024 * 1024) / (3 * nn * (int64_t)sizeof(float));
                const int64_t blk_c = limit_c > 0 ? limit_c : 1;
                int64_t *cut_c = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut_c = 0, widest_c = 0;
                cut_c[0] = m->nbas;
                for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
                    if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut_c[ncut_c]] > blk_c)
                        cut_c[++ncut_c] = sh;
                for (int64_t b = 0; b < ncut_c; b++) {
                    const int64_t nb = d->offs[cut_c[b + 1]] - d->offs[cut_c[b]];
                    if (nb > widest_c)
                        widest_c = nb;
                }
                float *first_c = malloc((size_t)(3 * nn * widest_c) * sizeof(float));
                float *keep_c = malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(float));
                double *rhs_c = calloc((size_t)(2 * nxu * naux), sizeof(double));
                void *opt_c = NULL;
                if (d->mf.low && rhs_c) {
                    typedef int (*cint_fn_t)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
                    cint_fn_t fn3 = (cint_fn_t)(intptr_t)ci->iperi3c;
                    ci->opt_iperi3c(&opt_c, m->atm, m->natm, d->bas, d->nsh, d->env);
                    const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                    int64_t max_ao = 1, max_ax = 1;
                    for (int64_t sh = 0; sh < m->nbas; sh++)
                        if (d->offs[sh + 1] - d->offs[sh] > max_ao) max_ao = d->offs[sh + 1] - d->offs[sh];
                    for (int64_t sh = m->nbas; sh < d->nsh; sh++)
                        if (d->offs[sh + 1] - d->offs[sh] > max_ax) max_ax = d->offs[sh + 1] - d->offs[sh];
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
                        if (blk && work && loc_r) {
#pragma omp for schedule(dynamic, 1)
                            for (int64_t ksh = m->nbas; ksh < d->nsh; ksh++) {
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
                                        int shs[3] = { (int)ish, (int)jsh, (int)ksh };
                                        if (!fn3(blk, NULL, shs, m->atm, m->natm, d->bas, (int)d->nsh, d->env, opt_c, work))
                                            continue;
                                        const int64_t nji = nj * ni;
                                        const int ui = ctx->atm_orbit[Ai], uj = ctx->atm_orbit[Aj];
                                        const int is_ui = (ctx->rep_atm[ui] == Ai), is_uj = (ctx->rep_atm[uj] == Aj);
                                        if (!is_ui && !is_uj && !is_uk)
                                            continue;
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
                        }
                        gdft_arena_free(tmark);
                    }
                    for (int t = 0; t < nth_r; t++) {
                        const double *loc_r = r_parts + (size_t)t * r_stride;
                        for (int64_t e = 0; e < 2 * nxu * naux; e++)
                            rhs_c[e] += loc_r[e];
                    }
                    gdft_arena_free(rmark);
                    if (opt_c) { ci->opt_del(&opt_c); opt_c = NULL; }
                    double *deriv2_c = calloc((size_t)(3 * naux * naux), sizeof(double));
                    double *v2_dbl = calloc((size_t)(nxu * naux * naux), sizeof(double));
                    if (deriv2_c && v2_dbl) {
                        const int64_t shs_c[2] = { m->nbas, d->nsh };
                        gdft_int_mat(ci->iperi2c, 0, gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env),
                            deriv2_c, d->offs, shs_c, shs_c, 0, 3, naux, naux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
                        for (int64_t p = 0; p < naux; p++) {
                            const int64_t A = aux_atm[p];
                            const int u = ctx->atm_orbit[A];
                            if (ctx->rep_atm[u] != A)
                                continue;
                            for (int k = 0; k < 3; k++) {
                                const int64_t xu = 3 * u + k;
                                for (int64_t q = 0; q < naux; q++) {
                                    const double v = -deriv2_c[(k * naux + p) * naux + q];
                                    v2_dbl[(xu * naux + p) * naux + q] += v;
                                    v2_dbl[(xu * naux + q) * naux + p] += v;
                                }
                            }
                        }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nxu > 1)
                        for (int64_t x = 0; x < nxu; x++) {
                            const double *vx = v2_dbl + x * naux * naux;
                            for (int64_t p = 0; p < naux; p++) {
                                double a1 = 0.0, a2 = 0.0;
                                for (int64_t q = 0; q < naux; q++) {
                                    a1 += vx[p * naux + q] * c_mp2[q];
                                    a2 += vx[p * naux + q] * c_scf[q];
                                }
                                rhs_c[x * naux + p] -= a1;
                                rhs_c[(nxu + x) * naux + p] -= a2;
                            }
                        }
                    }
                    free(deriv2_c), free(v2_dbl);
                    gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
                    for (int64_t e = 0; e < 2 * nxu * naux; e++)
                        c_out[e] += rhs_c[e];
                } else if (first_c && keep_c && rhs_c) {
                    for (int64_t e = 0; e < m->nbas * m->nbas + d->nsh; e++)
                        keep_c[e] = 1.0f;
                    ci->opt_iperi3c(&opt_c, m->atm, m->natm, d->bas, d->nsh, d->env);
                    for (int64_t b = 0; b < ncut_c; b++) {
                        const int64_t k0 = cut_c[b], k1 = cut_c[b + 1];
                        const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                        const int64_t *own = aux_atm + b0;
                        const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                        memset(first_c, 0, (size_t)(3 * nn * nb) * sizeof(float));
                        gdft_3c_deriv(ci->iperi3c, (int64_t)opt_c, w1, first_c, d->offs, ao, aux, 3, n, nb, 0,
                            keep_c, keep_c, 0.0, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nb > 1)
                        for (int64_t p = 0; p < nb; p++) {
                            const int64_t gp = b0 + p, A_p = own[p];
                            for (int k = 0; k < 3; k++) {
                                const float *h0k = first_c + k * nn * nb;
                                for (int64_t u = 0; u < ctx->nu; u++) {
                                    const int A = ctx->rep_atm[u];
                                    double s_mp2 = 0.0, s_scf = 0.0;
                                    for (int64_t mu = 0; mu < n; mu++)
                                        for (int64_t nu = 0; nu < n; nu++) {
                                            const float val = h0k[(mu * n + nu) * nb + p];
                                            const float val_t = h0k[(nu * n + mu) * nb + p];
                                            float acc = 0.0f;
                                            if (nuc->fn_atm[mu] == A)
                                                acc -= val;
                                            if (nuc->fn_atm[nu] == A)
                                                acc -= val_t;
                                            if (A_p == A)
                                                acc += val + val_t;
                                            if (acc != 0.0f) {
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
                        const float *vx = v2_d + ctx->u_map[x] * naux * naux;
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
                    if (d->mf.low)
                        gdft_metfac_solve(bl, &d->mf, rhs_c, 2 * nxu);
                    else {
                        float *vi_f = malloc((size_t)(naux * naux) * sizeof(float));
                        double *vi_d = malloc((size_t)(naux * naux) * sizeof(double));
                        double *tmp_r = malloc((size_t)(2 * nxu * naux) * sizeof(double));
                        if (vi_f && vi_d && tmp_r) {
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, d->mf.rm12, nfit,
                                d->mf.rm12, nfit, 0.0f, vi_f, naux);
                            for (int64_t e = 0; e < naux * naux; e++)
                                vi_d[e] = (double)vi_f[e];
                            memcpy(tmp_r, rhs_c, (size_t)(2 * nxu * naux) * sizeof(double));
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 2 * nxu, naux, naux, 1.0, tmp_r, naux, vi_d,
                                naux, 0.0, rhs_c, naux);
                        }
                        free(vi_f), free(vi_d), free(tmp_r);
                    }
                    for (int64_t e = 0; e < 2 * nxu * naux; e++)
                        c_out[e] += rhs_c[e];
                }
                free(cut_c), free(first_c), free(keep_c), free(rhs_c);
            }

    return 0;
}

static void mp2_hess_wts0_fit(const mp2_hess_ctx *restrict ctx, float *wts_0_fit, float *wts_0_aux) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, core = ctx->core, dim = ctx->dim;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
            /* Build wts_0_fit = 4 * gamma * C_o C_v^T (sym) for R^x contribution */
            memset(wts_0_fit, 0, (size_t)(nfit * nn) * sizeof(float));
            for (int s = 0; s < ns; s++) {
                if (o[s] <= 0 || v[s] <= 0)
                    continue;
                const int64_t os = o[s], vs = v[s], Os = O[s];
                const float *Cs = w->C_f + s * n * nmo;
                const gdft_mark am = gdft_arena_mark();
                float *co = gdft_take((size_t)(n * os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    for (int64_t i = 0; i < os; i++)
                        co[mu * os + i] = Cs[mu * nmo + core + i];
                    for (int64_t a = 0; a < vs; a++)
                        cv[mu * vs + a] = Cs[mu * nmo + Os + a];
                }
                const int saved_w0 = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                for (int64_t p = 0; p < nfit; p++) {
                    const gdft_mark pam = gdft_arena_mark();
                    float *gv = gdft_take((size_t)(os * vs) * sizeof(float));
                    float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                    float *ao = gdft_take((size_t)nn * sizeof(float));
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv, vs, cv, vs, 0.0f, gn, n);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, co, os, gn, n, 0.0f, ao, n);
                    float *dst = wts_0_fit + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0f * (ao[a * n + b] + ao[b * n + a]);
                    gdft_arena_free(pam);
                }
                if (bl->set_threads && saved_w0 > 0) bl->set_threads(saved_w0);
                gdft_arena_free(am);
            }
            if ((float)job->func->hyb_x != 0.0f) {
                const float hyb0 = (ns == 1 ? 1.0f : 0.5f) * (float)job->func->hyb_x;
                for (int s = 0; s < ns; s++) {
                    const int64_t Os = O[s];
                    if (Os <= 0)
                        continue;
                    const float *Cs = w->C_f + s * n * nmo;
                    const gdft_mark am = gdft_arena_mark();
                    float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *xp = gdft_take((size_t)(n * Os) * sizeof(float));
                    float *yp = gdft_take((size_t)(n * Os) * sizeof(float)), *ao = gdft_take((size_t)nn * sizeof(float));
                    for (int64_t mu = 0; mu < n; mu++)
                        memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                    for (int64_t p = 0; p < nfit; p++) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os, 0.0f, xp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xp, Os, 0.0f, yp, Os);
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, yp, Os, co, Os, 0.0f, ao, n);
                        float *dst = wts_0_fit + p * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= hyb0 * (ao[a * n + b] + ao[b * n + a]);
                    }
                    gdft_arena_free(am);
                }
            }
            if (!d->mf.low)
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0f, d->mf.rm12, nfit, wts_0_fit, nn, 0.0f,
                    wts_0_aux, nn);
            else {
                if (wts_0_aux != wts_0_fit)
                    memcpy(wts_0_aux, wts_0_fit, (size_t)(naux * nn) * sizeof(float));
                gdft_metfac_rx(bl, &d->mf, nn, wts_0_aux, nthreads);
            }

}

static int mp2_hess_df_3c_resp(const mp2_hess_ctx *restrict ctx, const double *c_out, const float *wts_0_fit, const float *wts_0_aux,
    float *wts_x_fit, float *wts_x_aux) {
    int status = 0;
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
            /* Precompute (mu nu | P)^(y) in AO basis per fitting block and contract with wts_x */
            const int64_t limit = (16 * 1024 * 1024) / (3 * nn * (int64_t)sizeof(float));
            const int64_t blk_lim = limit > 0 ? limit : 1;
            int64_t *cut = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0, widest = 0;
            cut[0] = m->nbas;
            for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
                if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > blk_lim)
                    cut[++ncut] = sh;
            for (int64_t b = 0; b < ncut; b++) {
                const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
                if (nb > widest)
                    widest = nb;
            }
            float *first = malloc((size_t)(3 * nn * widest) * sizeof(float));
            float *keep = malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(float));
            float *d3_ao = malloc((size_t)(nx * (widest > 0 ? widest : 1) * nn) * sizeof(float));
            float *wts_x_all = malloc((size_t)(nxu * naux * nn) * sizeof(float));
            void *opt = NULL;
            if (!first || !keep || !d3_ao || !wts_x_all)
                status = -1;
            else {
                for (int64_t e = 0; e < m->nbas * m->nbas + d->nsh; e++)
                    keep[e] = 1.0f;
                ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
                /* Precompute B^(x) * C_o (nx, nfit, n, O[s]) when hyb != 0 */
                const float hyb_f = (float)job->func->hyb_x;
                float *xk_exp[2] = { NULL, NULL };
                if (hyb_f != 0.0f) {
                    float *xk_aux[2] = { NULL, NULL };
                    for (int s = 0; s < ns; s++)
                        if (O[s] > 0) {
                            xk_aux[s] = gdft_big_alloc((size_t)(nxu * naux * n * O[s]) * sizeof(float));
                            xk_exp[s] = gdft_big_alloc((size_t)(nxu * nfit * n * O[s]) * sizeof(float));
                            if (xk_aux[s])
                                memset(xk_aux[s], 0, (size_t)(nxu * naux * n * O[s]) * sizeof(float));
                        }
                    for (int64_t b = 0; b < ncut; b++) {
                        const int64_t k0 = cut[b], k1 = cut[b + 1];
                        const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                        const int64_t *own = aux_atm + b0;
                        const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                        memset(first, 0, (size_t)(3 * nn * nb) * sizeof(float));
                        gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep,
                            keep, 0.0, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
                        for (int s = 0; s < ns; s++) {
                            if (O[s] <= 0 || !xk_aux[s])
                                continue;
                            const int64_t Os = O[s];
                            const float *Cs = w->C_f + s * n * nmo;
                            const gdft_mark am = gdft_arena_mark();
                            float *co = gdft_take((size_t)(n * Os) * sizeof(float));
                            for (int64_t mu = 0; mu < n; mu++)
                                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                            const int saved_xk = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nb > 1)
                            {
                                const gdft_mark tam = gdft_arena_mark();
                                float *mat = gdft_take((size_t)nn * sizeof(float));
#pragma omp for schedule(dynamic, 1)
                                for (int64_t p = 0; p < nb; p++) {
                                    const int64_t gp = b0 + p, A_p = own[p];
                                    for (int k = 0; k < 3; k++) {
                                        const float *h0k = first + k * nn * nb;
                                        for (int64_t u = 0; u < ctx->nu; u++) {
                                            const int A = ctx->rep_atm[u];
                                            for (int64_t mu = 0; mu < n; mu++)
                                                for (int64_t nu = 0; nu < n; nu++) {
                                                    const float val = h0k[(mu * n + nu) * nb + p];
                                                    const float val_t = h0k[(nu * n + mu) * nb + p];
                                                    float acc = 0.0f;
                                                    if (nuc->fn_atm[mu] == A)
                                                        acc -= val;
                                                    if (nuc->fn_atm[nu] == A)
                                                        acc -= val_t;
                                                    if (A_p == A)
                                                        acc += val + val_t;
                                                    mat[mu * n + nu] = acc;
                                                }
                                            const int64_t x = 3 * u + k;
                                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, mat, n, co, Os,
                                                0.0f, xk_aux[s] + ((x * naux + gp) * n * Os), Os);
                                        }
                                    }
                                }
                                gdft_arena_free(tam);
                            }
                            if (bl->set_threads && saved_xk > 0) bl->set_threads(saved_xk);
                            gdft_arena_free(am);
                        }
                    }
                    for (int s = 0; s < ns; s++) {
                        if (O[s] <= 0 || !xk_aux[s] || !xk_exp[s])
                            continue;
                        const int64_t Os = O[s], nOs = n * Os;
                        const float *Cs = w->C_f + s * n * nmo;
                        float *co = malloc((size_t)nOs * sizeof(float));
                        float *xk0 = gdft_big_alloc((size_t)(nfit * nOs) * sizeof(float));
                        float *vbx = gdft_big_alloc((size_t)(naux * nOs) * sizeof(float));
                        float *vx_vbx = gdft_big_alloc((size_t)(naux * nOs) * sizeof(float));
                        for (int64_t mu = 0; mu < n; mu++)
                            memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                        for (int64_t p = 0; p < nfit; p++)
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os,
                                0.0f, xk0 + p * nOs, Os);
                        const int64_t nb_col = nOs < 512 ? nOs : 512;
                        const int64_t nblk_col = (nOs + nb_col - 1) / nb_col;
                        float *mx_all = malloc((size_t)(nxu * nfit * naux + 1) * sizeof(float));
                        const int sv_3c = mp2_blas_single(bl, nthreads > 1);
                        if (mx_all) {
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu > 1)
                            for (int64_t x = 0; x < nxu; x++) {
                                const float *vx = v2_d + ctx->u_map[x] * naux * naux;
                                float *mx = mx_all + x * nfit * naux;
                                const gdft_mark xam = gdft_arena_mark();
                                if (!d->mf.low) {
                                    float *tm = gdft_take((size_t)(naux * nfit) * sizeof(float));
                                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, naux, naux, 1.0f, d->mf.rm12, nfit,
                                        vx, naux, 0.0f, tm, naux);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, naux, -0.5f, tm, naux,
                                        d->mf.rm12, nfit, 0.0f, mx, nfit);
                                } else {
                                    double *dmx = gdft_take((size_t)(naux * naux) * sizeof(double));
                        mp2_chol_gauge(bl, &d->mf, vx, dmx, mx);
                                }
                                gdft_arena_free(xam);
                            }
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nxu * nblk_col > 1)
                            for (int64_t x = 0; x < nxu; x++) {
                                for (int64_t hb = 0; hb < nblk_col; hb++) {
                                    const int64_t h0 = hb * nb_col;
                                    const int64_t wid = nOs - h0 < nb_col ? nOs - h0 : nb_col;
                                    const float *src = xk_aux[s] + x * naux * nOs + h0;
                                    float *dst = xk_exp[s] + x * nfit * nOs + h0;
                                    const float *mx = mx_all + x * nfit * naux;
                                    if (!d->mf.low) {
                                        /* Tiled 3-index transform + -0.5 * R^T Vx R xk0 for column slice [h0, h0+wid) */
                                        const gdft_mark xam = gdft_arena_mark();
                                        float *s_blk = gdft_take((size_t)(naux * wid) * sizeof(float));
                                        float *k_blk = gdft_take((size_t)(nfit * wid) * sizeof(float));
                                        float *d_blk = gdft_take((size_t)(nfit * wid) * sizeof(float));
                                        for (int64_t p = 0; p < naux; p++)
                                            memcpy(s_blk + p * wid, src + p * nOs, (size_t)wid * sizeof(float));
                                        for (int64_t p = 0; p < nfit; p++)
                                            memcpy(k_blk + p * wid, xk0 + p * nOs + h0, (size_t)wid * sizeof(float));
                                        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, wid, naux, 1.0f, d->mf.rm12, nfit,
                                            s_blk, wid, 0.0f, d_blk, wid);
                                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, wid, nfit, 1.0f, mx, nfit,
                                            k_blk, wid, 1.0f, d_blk, wid);
                                        for (int64_t p = 0; p < nfit; p++)
                                            memcpy(dst + p * nOs, d_blk + p * wid, (size_t)wid * sizeof(float));
                                        gdft_arena_free(xam);
                                    } else {
                                        const gdft_mark xam = gdft_arena_mark();
                                        double *dblk = gdft_take((size_t)(naux * wid) * sizeof(double));
                                        float *k_blk = gdft_take((size_t)(naux * wid) * sizeof(float));
                                        float *d_blk = gdft_take((size_t)(nfit * wid) * sizeof(float));
                                        for (int64_t p = 0; p < naux; p++) {
                                            const double sc = d->mf.scl[p];
                                            const float *restrict sp = src + p * nOs;
                                            double *restrict bp = dblk + p * wid;
                                            for (int64_t e = 0; e < wid; e++)
                                                bp[e] = sc * (double)sp[e];
                                        }
                                        bl->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, naux, wid, 1.0,
                                            d->mf.low, naux, dblk, wid);
                                        for (int64_t p = 0; p < nfit; p++) {
                                            float *restrict dp = d_blk + p * wid;
                                            const double *restrict bp = dblk + p * wid;
                                            for (int64_t e = 0; e < wid; e++)
                                                dp[e] = (float)bp[e];
                                        }
                                        for (int64_t p = 0; p < naux; p++)
                                            memcpy(k_blk + p * wid, xk0 + p * nOs + h0, (size_t)wid * sizeof(float));
                                        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, wid, naux, 1.0f, mx, naux,
                                            k_blk, wid, 1.0f, d_blk, wid);
                                        for (int64_t p = 0; p < nfit; p++)
                                            memcpy(dst + p * nOs, d_blk + p * wid, (size_t)wid * sizeof(float));
                                        gdft_arena_free(xam);
                                    }
                                }
                            }
                            free(mx_all);
                        }
                        mp2_blas_restore(bl, sv_3c);
                        free(co), gdft_big_free(xk0), gdft_big_free(vbx), gdft_big_free(vx_vbx);
                    }
                    for (int s = 0; s < 2; s++)
                        gdft_big_free(xk_aux[s]);
                }
                /* Precompute gn0[s] (nfit, os, n) = gamma0[s] * C_v^T once before the x loop */
                float *gn0_all[2] = { NULL, NULL };
                for (int s = 0; s < ns; s++) {
                    if (o[s] <= 0 || v[s] <= 0)
                        continue;
                    const int64_t os = o[s], vs = v[s], Os = O[s];
                    const float *Cs = w->C_f + s * n * nmo;
                    gn0_all[s] = gdft_big_alloc((size_t)(nfit * os * n) * sizeof(float));
                    if (gn0_all[s]) {
                        float *cv0 = malloc((size_t)(n * vs) * sizeof(float));
                        const int sv_gn = mp2_blas_single(bl, nthreads > 1);
                        float *gn0_t = gdft_big_alloc((size_t)(os * nfit * n) * sizeof(float));
                        if (cv0 && gn0_t) {
                            for (int64_t mu = 0; mu < n; mu++)
                                for (int64_t a = 0; a < vs; a++)
                                    cv0[mu * vs + a] = Cs[mu * nmo + Os + a];
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os * nfit, n, vs, 1.0f, gamma[s], vs, cv0, vs, 0.0f, gn0_t, n);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && nfit > 1)
                            for (int64_t p = 0; p < nfit; p++) {
                                float *dst_p = gn0_all[s] + p * os * n;
                                for (int64_t i = 0; i < os; i++)
                                    memcpy(dst_p + i * n, gn0_t + (i * nfit + p) * n, (size_t)n * sizeof(float));
                            }
                        }
                        mp2_blas_restore(bl, sv_gn);
                        gdft_big_free(gn0_t);
                        free(cv0);
                    }
                }
                /* Assemble wts_x_all (nx, naux, nn) */
                double *vm_d = calloc((size_t)(naux * nn), sizeof(double));
                float *v_inv_3c = NULL;
                int64_t *atm_p0 = NULL, *atm_p1 = NULL;
                uint8_t *atm_contig = NULL;
                if (!d->mf.low && vm_d) {
                    v_inv_3c = malloc((size_t)(naux * naux) * sizeof(float));
                    atm_p0 = malloc((size_t)natm * sizeof(int64_t));
                    atm_p1 = malloc((size_t)natm * sizeof(int64_t));
                    atm_contig = malloc((size_t)natm * sizeof(uint8_t));
                    if (v_inv_3c && atm_p0 && atm_p1 && atm_contig) {
                        if (bl->ssyrk) {
                            bl->ssyrk(ROW_MAJOR, UPPER, NO_TRANS, naux, nfit, 1.0f, d->mf.rm12, nfit, 0.0f, v_inv_3c, naux);
                            for (int64_t i = 0; i < naux; i++)
                                for (int64_t j = 0; j < i; j++)
                                    v_inv_3c[i * naux + j] = v_inv_3c[j * naux + i];
                        } else {
                            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, d->mf.rm12, nfit, d->mf.rm12, nfit,
                                0.0f, v_inv_3c, naux);
                        }
                        for (int64_t A = 0; A < natm; A++) {
                            atm_p0[A] = naux;
                            atm_p1[A] = 0;
                            atm_contig[A] = 1;
                        }
                        for (int64_t p = 0; p < naux; p++) {
                            const int64_t A = aux_atm[p];
                            if (A >= 0 && A < natm) {
                                if (p < atm_p0[A])
                                    atm_p0[A] = p;
                                if (p + 1 > atm_p1[A])
                                    atm_p1[A] = p + 1;
                            }
                        }
                        for (int64_t p = 0; p < naux; p++) {
                            const int64_t A = aux_atm[p];
                            if (A >= 0 && A < natm) {
                                /* verify no other atom lies inside [atm_p0[A], atm_p1[A]) */
                                for (int64_t B = 0; B < natm; B++) {
                                    if (B != A && p >= atm_p0[B] && p < atm_p1[B])
                                        atm_contig[B] = 0;
                                }
                            }
                        }
                    } else {
                        free(v_inv_3c), free(atm_p0), free(atm_p1), free(atm_contig);
                        v_inv_3c = NULL, atm_p0 = atm_p1 = NULL, atm_contig = NULL;
                    }
                }
                for (int64_t x = 0; x < nxu; x++) {
                    memset(wts_x_fit, 0, (size_t)(nfit * nn) * sizeof(float));
                    for (int s = 0; s < ns; s++) {
                        if (o[s] <= 0 || v[s] <= 0)
                            continue;
                        const int64_t os = o[s], vs = v[s], Os = O[s];
                        const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                        const float *gx_s = gamma_x_all[s] + x * os * nfit * vs;
                        const gdft_mark am = gdft_arena_mark();
                        float *co = gdft_take((size_t)(n * os) * sizeof(float)), *cv = gdft_take((size_t)(n * vs) * sizeof(float));
                        float *cxo = gdft_take((size_t)(n * os) * sizeof(float)), *cxv = gdft_take((size_t)(n * vs) * sizeof(float));
                        for (int64_t mu = 0; mu < n; mu++) {
                            for (int64_t i = 0; i < os; i++)
                                co[mu * os + i] = Cs[mu * nmo + core + i], cxo[mu * os + i] = Cxs[mu * nmo + core + i];
                            for (int64_t a = 0; a < vs; a++)
                                cv[mu * vs + a] = Cs[mu * nmo + Os + a], cxv[mu * vs + a] = Cxs[mu * nmo + Os + a];
                        }
                        float *gn_x_t = gdft_big_alloc((size_t)(os * nfit * n) * sizeof(float));
                        if (gn_x_t) {
                            const int64_t gn_rows = os * nfit;
                            const int64_t gn_tile = 256;
                            const int64_t gn_nblk = (gn_rows + gn_tile - 1) / gn_tile;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && gn_nblk > 1)
                            for (int64_t br = 0; br < gn_nblk; br++) {
                                const int64_t r0 = br * gn_tile;
                                const int64_t nr = gn_rows - r0 < gn_tile ? gn_rows - r0 : gn_tile;
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0f, gx_s + r0 * vs, vs, cv, vs,
                                    0.0f, gn_x_t + r0 * n, n);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nr, n, vs, 1.0f, gamma[s] + r0 * vs, vs, cxv,
                                    vs, 1.0f, gn_x_t + r0 * n, n);
                            }
                            const int saved_3c = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                            for (int64_t p = 0; p < nfit; p++) {
                                const gdft_mark pam = gdft_arena_mark();
                                float *gn = gdft_take((size_t)(os * n) * sizeof(float));
                                float *ao = gdft_take((size_t)nn * sizeof(float));
                                for (int64_t i = 0; i < os; i++)
                                    memcpy(gn + i * n, gn_x_t + (i * nfit + p) * n, (size_t)n * sizeof(float));
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, co, os, gn, n, 0.0f, ao, n);
                                if (gn0_all[s]) {
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, cxo, os, gn0_all[s] + p * os * n, n, 1.0f, ao, n);
                                } else {
                                    float *gv0 = gdft_take((size_t)(os * vs) * sizeof(float));
                                    for (int64_t i = 0; i < os; i++)
                                        memcpy(gv0 + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(float));
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0f, gv0, vs, cv, vs, 0.0f, gn, n);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0f, cxo, os, gn, n, 1.0f, ao, n);
                                }
                                float *dst = wts_x_fit + p * nn;
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        dst[a * n + b] += 2.0f * (ao[a * n + b] + ao[b * n + a]);
                                gdft_arena_free(pam);
                            }
                            if (bl->set_threads && saved_3c > 0) bl->set_threads(saved_3c);
                            gdft_big_free(gn_x_t);
                        }
                        gdft_arena_free(am);
                    }
                    const float hyb = (float)job->func->hyb_x, hyb_s = hyb;
                    float *m_x_d = hyb != 0.0f ? calloc((size_t)(nfit * nfit), sizeof(float)) : NULL;
                    float *m_x_0 = hyb != 0.0f ? calloc((size_t)(nfit * nfit), sizeof(float)) : NULL;
                    if (hyb != 0.0f && m_x_d && m_x_0) {
                        for (int s = 0; s < ns; s++) {
                            const int64_t Os = O[s];
                            if (Os <= 0)
                                continue;
                            const float *Cs = w->C_f + s * n * nmo, *Cxs = cx_all + (x * ns + s) * n * nmo;
                            const float *pxs = p_tot_x_s + (x * ns + s) * nn;
                            const gdft_mark am = gdft_arena_mark();
                            float *co = gdft_take((size_t)(n * Os) * sizeof(float)), *cxo = gdft_take((size_t)(n * Os) * sizeof(float));
                            float *xk0 = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *yk0 = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *xkx = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *ykx = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            for (int64_t mu = 0; mu < n; mu++) {
                                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
                                memcpy(cxo + mu * Os, Cxs + mu * nmo, (size_t)Os * sizeof(float));
                            }
                            const int saved_hyb = bl->get_threads ? bl->get_threads() : 0;
                            if (bl->set_threads) bl->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                            for (int64_t p = 0; p < nfit; p++) {
                                const gdft_mark pam = gdft_arena_mark();
                                float *ao = gdft_take((size_t)nn * sizeof(float));
                                const float *bp = w->dfb + p * nn;
                                float *xp0 = xk0 + p * n * Os, *yp0 = yk0 + p * n * Os;
                                float *xpx = xkx + p * n * Os, *ypx = ykx + p * n * Os;
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, bp, n, co, Os, 0.0f, xp0, Os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, bp, n, cxo, Os, 0.0f, xpx, Os);
                                if (xk_exp[s]) {
                                    const float *xke = xk_exp[s] + (x * nfit + p) * n * Os;
                                    for (int64_t e = 0; e < n * Os; e++)
                                        xpx[e] += xke[e];
                                }
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xp0, Os, 0.0f, yp0, Os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, pxs, n, xp0, Os, 0.0f, ypx, Os);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xpx, Os, 1.0f, ypx, Os);
                                /* ao = ypx * co^T + yp0 * cxo^T */
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, ypx, Os, co, Os, 0.0f, ao, n);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0f, yp0, Os, cxo, Os, 1.0f, ao, n);
                                float *dst = wts_x_fit + p * nn;
                                for (int64_t a = 0; a < n; a++)
                                    for (int64_t b = 0; b < n; b++)
                                        dst[a * n + b] -= hyb_s * (ao[a * n + b] + ao[b * n + a]);
                                gdft_arena_free(pam);
                            }
                            if (bl->set_threads && saved_hyb > 0) bl->set_threads(saved_hyb);
                            const int64_t mf_tile = 128;
                            const int64_t mf_nblk = (nfit + mf_tile - 1) / mf_tile;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && mf_nblk > 1)
                            for (int64_t bp = 0; bp < mf_nblk; bp++) {
                                for (int64_t bq = 0; bq < mf_nblk; bq++) {
                                    const int64_t p0 = bp * mf_tile, q0 = bq * mf_tile;
                                    const int64_t np_b = nfit - p0 < mf_tile ? nfit - p0 : mf_tile;
                                    const int64_t nq_b = nfit - q0 < mf_tile ? nfit - q0 : mf_tile;
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, np_b, nq_b, n * Os, 1.0f,
                                        xkx + p0 * n * Os, n * Os, yk0 + q0 * n * Os, n * Os, 1.0f,
                                        m_x_d + p0 * nfit + q0, nfit);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, np_b, nq_b, n * Os, 1.0f,
                                        xk0 + p0 * n * Os, n * Os, ykx + q0 * n * Os, n * Os, 1.0f,
                                        m_x_d + p0 * nfit + q0, nfit);
                                }
                            }
                            gdft_big_free(xk0), gdft_big_free(yk0), gdft_big_free(xkx), gdft_big_free(ykx);
                            gdft_arena_free(am);
                        }
                    }
                    if (hyb != 0.0f && m_x_d) {
                        float *mfx = m_fit_x_all + x * nfit * nfit;
                        for (int64_t e = 0; e < nfit * nfit; e++)
                            mfx[e] -= 0.5f * hyb_s * m_x_d[e];
                    }
                    free(m_x_d), free(m_x_0);
                    const int64_t e_tile = 1024;
                    const int64_t e_nblk = (nn + e_tile - 1) / e_tile;
        if (d->mf.low) { /* the transform of the unperturbed weights moves with the coordinate too: G^T wts_0 */
            const gdft_mark am = gdft_arena_mark();
            double *work = gdft_take((size_t)(naux * naux) * sizeof(double));
            float *gx = gdft_take((size_t)(nfit * nfit) * sizeof(float));
            mp2_chol_gauge(bl, &d->mf, v2_d + ctx->u_map[x] * naux * naux, work, gx);
            bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, nn, nfit, 1.0f, gx, nfit, wts_0_fit, nn, 1.0f, wts_x_fit, nn);
            gdft_arena_free(am);
        }
                    if (!d->mf.low) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && e_nblk > 1)
                        for (int64_t be = 0; be < e_nblk; be++) {
                            const int64_t e0 = be * e_tile;
                            const int64_t ne = nn - e0 < e_tile ? nn - e0 : e_tile;
                            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, ne, nfit, 1.0f, d->mf.rm12, nfit,
                                wts_x_fit + e0, nn, 0.0f, wts_x_aux + e0, nn);
                        }
                    } else {
                        if (wts_x_aux != wts_x_fit)
                            memcpy(wts_x_aux, wts_x_fit, (size_t)(naux * nn) * sizeof(float));
                        gdft_metfac_rx(bl, &d->mf, nn, wts_x_aux, nthreads);
                    }
            if (!d->mf.low && vm_d && v_inv_3c) {
                const int64_t coord = ctx->u_map[x];
                const int64_t A = coord / 3;
                const float *vxf = v2_d + coord * naux * naux;
                const gdft_mark am = gdft_arena_mark();
                if (A >= 0 && A < natm && atm_contig[A] && atm_p1[A] > atm_p0[A]) {
                    const int64_t p0 = atm_p0[A], p1 = atm_p1[A], na = p1 - p0;
                    /* V^(x) = E_A R_A + C_A E_A^T where R_A = vxf[p0:p1, :], C_A = vxf[:, p0:p1] with rows [p0:p1) zeroed */
                    float *t1 = gdft_take((size_t)(na * nn) * sizeof(float));
                    float *ca = gdft_take((size_t)(naux * na) * sizeof(float));
                    float *u2 = gdft_take((size_t)(naux * na) * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nn, naux, 1.0f, vxf + p0 * naux, naux,
                        wts_0_aux, nn, 0.0f, t1, nn);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, na, -0.5f, v_inv_3c + p0, naux,
                        t1, nn, 1.0f, wts_x_aux, nn);
                    for (int64_t p = 0; p < naux; p++) {
                        float *restrict dst = ca + p * na;
                        if (p >= p0 && p < p1) {
                            memset(dst, 0, (size_t)na * sizeof(float));
                        } else {
                            memcpy(dst, vxf + p * naux + p0, (size_t)na * sizeof(float));
                        }
                    }
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, na, naux, 1.0f, v_inv_3c, naux, ca, na, 0.0f, u2, na);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, na, -0.5f, u2, na,
                        wts_0_aux + p0 * nn, nn, 1.0f, wts_x_aux, nn);
                } else {
                    float *vi_vx = gdft_take((size_t)(naux * naux) * sizeof(float));
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, naux, naux, 1.0f, v_inv_3c, naux, vxf, naux, 0.0f, vi_vx, naux);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, naux, -0.5f, vi_vx, naux, wts_0_aux, nn, 1.0f, wts_x_aux, nn);
                }
                gdft_arena_free(am);
            }
                    const double *cmp2x = c_out + x * naux, *cscfx = c_out + (nxu + x) * naux;
                    const float *px = p_tot_x_sum + x * nn, *dx = d_scf_x_all + x * nn;
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && naux > 1)
                    for (int64_t p = 0; p < naux; p++) {
                        const float cm = (float)c_mp2[p], cs = (float)c_scf[p];
                        const float cmx = (float)cmp2x[p], csx = (float)cscfx[p];
                        float *restrict dst = wts_x_all + (x * naux + p) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] = wts_x_aux[p * nn + e] + cmx * w->D_f[e] + cm * dx[e] + csx * p_tot_sum[e]
                                + cs * px[e];
                    }
                }
                for (int s = 0; s < 2; s++)
                    gdft_big_free(xk_exp[s]), gdft_big_free(gn0_all[s]);
                free(v_inv_3c), free(atm_p0), free(atm_p1), free(atm_contig);
                free(vm_d);

        GDFT_MP2_PROBE_AT("dwts", 0, 'f', wts_x_all, nxu * naux * nn);
                /* Block over fitting shells to contract wts_x_all with (mu nu | P)^(y) */
                for (int64_t b = 0; b < ncut; b++) {
                    const int64_t k0 = cut[b], k1 = cut[b + 1];
                    const int64_t b0 = d->offs[k0] - n, nb = d->offs[k1] - d->offs[k0];
                    const int64_t *own = aux_atm + b0;
                    const int64_t ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
                    const int64_t w1 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
                    memset(first, 0, (size_t)(3 * nn * nb) * sizeof(float));
                    gdft_3c_deriv(ci->iperi3c, (int64_t)opt, w1, first, d->offs, ao, aux, 3, n, nb, 0, keep, keep,
                        0.0, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads, 0);
                    memset(d3_ao, 0, (size_t)(nx * nb * nn) * sizeof(float));
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nb > 1)
                    for (int64_t p = 0; p < nb; p++) {
                        const int64_t A_p = own[p];
                        for (int k = 0; k < 3; k++) {
                            const float *h0k = first + k * nn * nb;
                            for (int A = 0; A < natm; A++) {
                                float *dst = d3_ao + ((3 * A + k) * nb + p) * nn;
                                for (int64_t mu = 0; mu < n; mu++)
                                    for (int64_t nu = 0; nu < n; nu++) {
                                        const float val = h0k[(mu * n + nu) * nb + p];
                                        const float val_t = h0k[(nu * n + mu) * nb + p];
                                        float acc = 0.0f;
                                        if (nuc->fn_atm[mu] == A)
                                            acc -= val;
                                        if (nuc->fn_atm[nu] == A)
                                            acc -= val_t;
                                        if (A_p == A)
                                            acc += val + val_t;
                                        dst[mu * n + nu] = acc;
                                    }
                            }
                        }
                    }
                    {
                        const gdft_mark hm = gdft_arena_mark();
                        const int n_chunks = nthreads > 1 ? nthreads : 1;
                        const int64_t k_tot = nb * nn;
                        float *h_loc = gdft_take_zeros((size_t)(n_chunks * nxu * nx) * sizeof(float));
                        if (h_loc) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
                            for (int t = 0; t < n_chunks; t++) {
                                const int64_t k0 = (k_tot * t) / n_chunks;
                                const int64_t k1 = (k_tot * (t + 1)) / n_chunks;
                                if (k1 > k0)
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, k1 - k0, 1.0f,
                                        wts_x_all + b0 * nn + k0, naux * nn, d3_ao + k0, nb * nn, 0.0f,
                                        h_loc + (int64_t)t * nxu * nx, nx);
                            }
                            for (int t = 0; t < n_chunks; t++) {
                                const float *hl = h_loc + (int64_t)t * nxu * nx;
                                for (int64_t e = 0; e < nxu * nx; e++)
                                    h_resp[e] += (double)hl[e];
                            }
                        }
                        gdft_arena_free(hm);
                    }
                }
            }
            if (opt)
                ci->opt_del(&opt);
            free(cut), free(first), free(keep), free(d3_ao), free(wts_x_all);
            return status;
}

static int mp2_hess_df_2c_resp(const mp2_hess_ctx *restrict ctx, const double *c_out, double wt, double *hess, double *dipd) {
    const gdft_wfn *w = ctx->w;
    const gdft_job *job = ctx->job;
    const gdft_mol *m = ctx->m;
    const gdft_grid *grid = ctx->grid;
    const gdft_cphf_nuc *nuc = ctx->nuc;
    const gdft_blas *bl = ctx->bl;
    const gdft_cint *ci = ctx->ci;
    const gdft_dfit *d = ctx->d;
    const int nthreads = ctx->nthreads, ns = ctx->ns, natm = ctx->natm;
    const int64_t n = ctx->n, nmo = ctx->nmo, nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux;
    const int64_t nx = ctx->nx, nxu = ctx->nx_u, core = ctx->core, dim = ctx->dim;
    double *h_resp = ctx->h_u ? ctx->h_u : ctx->h_mp2;
    const int64_t *O = ctx->O, *o = ctx->o, *v = ctx->v, *off = ctx->off;
    float *const *gamma = ctx->gamma, *const *gamma_x_all = ctx->gamma_x_all;
    float *const *p_oo_full = ctx->p_oo_full, *const *p_vv = ctx->p_vv;
    float *const *y_pi = ctx->y_pi, *const *y_pa = ctx->y_pa;
    float *const *p_tot = ctx->p_tot, *const *v_tot = ctx->v_tot;
    const float *m_fit = ctx->m_fit, *z_sol = ctx->z_sol, *p_tot_sum = ctx->p_tot_sum, *xc_map = ctx->xc_map;
    const double *c_mp2 = ctx->c_mp2, *c_scf = ctx->c_scf;
    double *h_mp2 = ctx->h_mp2;
    const float *h_d = ctx->h_d, *v2_d = ctx->v2_d;
    const int64_t *aux_atm = ctx->aux_atm;
    const int64_t o_max = ctx->o_max, v_max = ctx->v_max, oa_max = ctx->oa_max;
    const float *z_d = ctx->z_d, *cx_all = ctx->cx_all;
    float *p_tot_x_sum = ctx->p_tot_x_sum, *p_tot_x_s = ctx->p_tot_x_s, *w_mp2_x = ctx->w_mp2_x;
    float *m_fit_x_all = ctx->m_fit_x_all;
    const float *d_scf_x_all = ctx->d_scf_x_all, *p_unrel_x_all = ctx->p_unrel_x_all;
    const float *p_oo_full_x_all = ctx->p_oo_full_x_all, *p_vv_x_all = ctx->p_vv_x_all;
    const float *y_pi_x_all = ctx->y_pi_x_all, *y_pa_x_all = ctx->y_pa_x_all;
    (void)grid; (void)nuc; (void)bl; (void)ci; (void)d; (void)nthreads; (void)ns; (void)natm;
    (void)n; (void)nmo; (void)nn; (void)nfit; (void)naux; (void)nx; (void)core; (void)dim;
    (void)O; (void)o; (void)v; (void)off; (void)gamma; (void)gamma_x_all;
    (void)p_oo_full; (void)p_vv; (void)y_pi; (void)y_pa; (void)p_tot; (void)v_tot;
    (void)m_fit; (void)z_sol; (void)p_tot_sum; (void)xc_map; (void)c_mp2; (void)c_scf;
    (void)h_mp2; (void)h_d; (void)v2_d; (void)aux_atm; (void)o_max; (void)v_max; (void)oa_max;
    (void)z_d; (void)cx_all; (void)p_tot_x_sum; (void)p_tot_x_s; (void)w_mp2_x;
    (void)m_fit_x_all; (void)d_scf_x_all; (void)p_unrel_x_all;
    (void)p_oo_full_x_all; (void)p_vv_x_all; (void)y_pi_x_all; (void)y_pa_x_all;
    int status = 0;
            /* Metric 2c response: -sum_{PQ} M_aux^x[PQ] * V^(y)[PQ] */
            double *m_aux_x = calloc((size_t)(naux * naux), sizeof(double));
            double *m_aux_0 = calloc((size_t)(naux * naux), sizeof(double));
            double *vx_d = malloc((size_t)(naux * naux) * sizeof(double));
            double *vm_d = malloc((size_t)(naux * naux) * sizeof(double));
            if (m_aux_x && m_aux_0 && vx_d && vm_d) {
        float *m_fit_0 = malloc((size_t)(nfit * nfit) * sizeof(float));
        for (int64_t e = 0; m_fit_0 && e < nfit * nfit; e++)
            m_fit_0[e] = 4.0f * m_fit[e];
        status |= !m_fit_0;
                mp2_metric_to_aux(bl, &d->mf, m_fit, 4.0, m_aux_0, nthreads);
                if ((float)job->func->hyb_x != 0.0f) {
                    const float hyb0 = (ns == 1 ? 1.0f : 0.5f) * (float)job->func->hyb_x;
                    float *mx0 = calloc((size_t)(nfit * nfit), sizeof(float));
                    if (mx0) {
                        for (int s = 0; s < ns; s++) {
                            const int64_t Os = O[s];
                            if (Os <= 0)
                                continue;
                            const float *Cs = w->C_f + s * n * nmo;
                            float *co = malloc((size_t)(n * Os) * sizeof(float));
                            float *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            float *yk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(float));
                            if (co && xk && yk) {
                                const int sv_mx = mp2_blas_single(bl, nthreads > 1);
                                for (int64_t mu = 0; mu < n; mu++)
                                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(float));
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1 && nfit > 1)
                                for (int64_t p = 0; p < nfit; p++) {
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, w->dfb + p * nn, n, co, Os, 0.0f, xk + p * n * Os, Os);
                                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0f, p_tot[s], n, xk + p * n * Os, Os, 0.0f, yk + p * n * Os, Os);
                                }
                                mp2_blas_restore(bl, sv_mx);
                                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * Os, 1.0f, xk, n * Os, yk, n * Os, 1.0f, mx0, nfit);
                            }
                            free(co), gdft_big_free(xk), gdft_big_free(yk);
                        }
                        for (int64_t e = 0; m_fit_0 && e < nfit * nfit; e++)
                    m_fit_0[e] -= 2.0f * hyb0 * mx0[e];
                mp2_metric_to_aux(bl, &d->mf, mx0, -2.0 * (double)hyb0, m_aux_0, nthreads);
                        free(mx0);
                    }
                }
                double *v_inv_shared = NULL;
                if (!d->mf.low) {
                    v_inv_shared = malloc((size_t)(naux * naux) * sizeof(double));
                    float *vi_f = malloc((size_t)(naux * naux) * sizeof(float));
                    if (v_inv_shared && vi_f) {
                        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, nfit, 1.0f, d->mf.rm12, nfit,
                            d->mf.rm12, nfit, 0.0f, vi_f, naux);
                        for (int64_t e = 0; e < naux * naux; e++)
                            v_inv_shared[e] = (double)vi_f[e];
                    }
                    free(vi_f);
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
#pragma omp for schedule(dynamic)
                    for (int64_t x = 0; x < nxu; x++) {
                        if (!mx || !vx || !vm || (v_inv_shared && !mv))
                            continue;
                        memset(mx, 0, (size_t)(naux * naux) * sizeof(double));
                        mp2_metric_to_aux(bl, &d->mf, m_fit_x_all + x * nfit * nfit, 4.0, mx, 1);
                        const float *vxf = v2_d + ctx->u_map[x] * naux * naux;
                        for (int64_t e = 0; e < naux * naux; e++)
                            vx[e] = (double)vxf[e];
                if (d->mf.low) {
                    /* R^x carries the Cholesky gauge G: -> R^T (G^T M0 + M0 G) R of the unperturbed fitted weight M0 */
                    const gdft_mark gm = gdft_arena_mark();
                    float *gx = gdft_take((size_t)(nfit * nfit) * sizeof(float));
                    float *dm = gdft_take((size_t)(nfit * nfit) * sizeof(float));
                    mp2_chol_gauge(bl, &d->mf, vxf, vm, gx);
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, nfit, nfit, 1.0f, gx, nfit, m_fit_0, nfit, 0.0f, dm, nfit);
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nfit, nfit, 1.0f, m_fit_0, nfit, gx, nfit, 1.0f, dm, nfit);
                    mp2_metric_to_aux(bl, &d->mf, dm, 1.0, mx, 1);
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
                        const double *cmp2x = c_out + x * naux, *cscfx = c_out + (nxu + x) * naux;
                        for (int64_t p = 0; p < naux; p++)
                            for (int64_t q = 0; q < naux; q++)
                                mx[p * naux + q] += cmp2x[p] * c_scf[q] + c_scf[p] * cmp2x[q]
                                    + c_mp2[p] * cscfx[q] + cscfx[p] * c_mp2[q];
                GDFT_MP2_PROBE_AT("dm", x, 'd', mx, naux * naux);
                        const int64_t nn2 = naux * naux;
                        const int64_t tile = 32768;
                        double acc_y[8];
                        for (int64_t y0 = 0; y0 < nx; y0 += 8) {
                            const int64_t yb = y0 + 8 < nx ? 8 : nx - y0;
                            for (int64_t k = 0; k < yb; k++) acc_y[k] = 0.0;
                            for (int64_t e0 = 0; e0 < nn2; e0 += tile) {
                                const int64_t e1 = e0 + tile < nn2 ? e0 + tile : nn2;
                                const double *restrict mx_t = mx + e0;
                                for (int64_t k = 0; k < yb; k++) {
                                    const float *restrict vy = v2_d + (y0 + k) * nn2 + e0;
                                    double a = 0.0;
#pragma omp simd reduction(+ : a)
                                    for (int64_t e = 0; e < e1 - e0; e++)
                                        a += mx_t[e] * (double)vy[e];
                                    acc_y[k] += a;
                                }
                            }
                            for (int64_t k = 0; k < yb; k++)
                                h_resp[x * nx + y0 + k] -= 0.5 * acc_y[k];
                        }
                    }
                    gdft_arena_free(tam);
                }
                if (bl->set_threads && saved_2c > 0)
                    bl->set_threads(saved_2c);
                free(v_inv_shared), free(m_fit_0);
            } else
                status = -1;
            free(m_aux_x), free(m_aux_0), free(vx_d), free(vm_d);
        if (ctx->h_u) {
            const float *rmat = ctx->r_mat;
            for (int A = 0; A < natm; A++) {
                const int u = ctx->atm_orbit[A], g = ctx->atm_g[A];
                const float *R = rmat + g * 9;
                for (int B = 0; B < natm; B++) {
                    int Bp = 0;
                    for (int t = 0; t < natm; t++)
                        if (ctx->perm[g * natm + t] == B) { Bp = t; break; }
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
            float *dip = gdft_vec_ints(ci->r, m, m->env, 3, nthreads);
            float *irp = gdft_vec_ints(ci->irp, m, m->env, 9, nthreads);
            if (dip && irp) {
                float *dp = malloc((size_t)(3 * nxu) * sizeof(float));
                if (dp) {
                    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, nn, 1.0f, p_tot_x_sum, nn, dip, nn, 0.0f, dp, 3);
                    for (int A = 0; A < natm; A++) {
                        const int u = ctx->atm_orbit[A], g = ctx->atm_g[A];
                        const float *R = ctx->r_mat + g * 9;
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
                                float s = 0.0f;
                                for (int64_t nu = 0; nu < n; nu++)
                                    s += p_tot_sum[mu * n + nu] * irp[(3 * b + a) * nn + nu * n + mu];
                                dipd[3 * (3 * nuc->fn_atm[mu] + a) + b] += wt * 2.0 * (double)s;
                            }
                        }
                    free(dp);
                }
            }
            free(dip), free(irp);
        }
    return status ? -1 : 0;
}

int mp2_hess_contract(mp2_hess_ctx *restrict ctx, double wt, double *hess, double *dipd) {
    const int64_t nn = ctx->nn, nfit = ctx->nfit, naux = ctx->naux, nxu = ctx->nx_u;
    int status = mp2_hess_ptotx_wmp2x(ctx);
    if (!status)
        GDFT_MP2_PROBE("weights", ctx);
    if (!status) {
        double *c_out = malloc((size_t)(2 * nxu * naux) * sizeof(double));
        float *wts_0_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
        float *wts_0_aux = gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
        float *wts_x_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(float));
        float *wts_x_aux = naux == nfit ? wts_x_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
        if (!c_out || !wts_0_fit || !wts_0_aux || !wts_x_fit || !wts_x_aux)
            status = -1;
        else {
            status = mp2_hess_df_resp_c(ctx, c_out);
            if (!status) {
                mp2_hess_wts0_fit(ctx, wts_0_fit, wts_0_aux);
                status = mp2_hess_df_3c_resp(ctx, c_out, wts_0_fit, wts_0_aux, wts_x_fit, wts_x_aux);
                if (!status)
                    status = mp2_hess_df_2c_resp(ctx, c_out, wt, hess, dipd);
            }
        }
        gdft_big_free(wts_0_fit);
        if (wts_0_aux != wts_0_fit)
            gdft_big_free(wts_0_aux);
        gdft_big_free(wts_x_fit);
        if (wts_x_aux != wts_x_fit)
            gdft_big_free(wts_x_aux);
        free(c_out);
    }
    return status ? -1 : 0;
}
