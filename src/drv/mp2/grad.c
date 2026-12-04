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

int mp2_lagrangian(const gdft_wfn *w, const gdft_job *job, int ns, int64_t core, const int64_t *O,
    const int64_t *o, const int64_t *v, const int64_t *off, double *const *p_oo, double *const *p_vv,
    double *const *gamma, double **y_pi, double **y_pa, double *l_ov, double *const *p_oo_full,
    double *const *p_unrel) {
        const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int nthreads = job->nthreads;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    int status = 0;

    for (int s = 0; s < ns && !status; s++) {
        if (o[s] <= 0 || v[s] <= 0)
            continue;
        const int64_t os = o[s], vs = v[s], Os = O[s];
        const double *Cs = w->C_f + s * n * nmo;
        y_pi[s] = calloc((size_t)(nmo * os), sizeof(double));
        y_pa[s] = calloc((size_t)(nmo * vs), sizeof(double));
        double *co = malloc((size_t)(n * os) * sizeof(double));
        double *cv = malloc((size_t)(n * vs) * sizeof(double));
        double *x_occ = calloc((size_t)(n * os), sizeof(double));
        double *x_vrt = calloc((size_t)(n * vs), sizeof(double));
        if (!y_pi[s] || !y_pa[s] || !co || !cv || !x_occ || !x_vrt)
            status = -1;
        if (!status) {
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            if (bl->set_threads)
                bl->set_threads(1);
            const int nth = nthreads > 1 ? nthreads : 1;
            const size_t xo_stride = ((size_t)(n * os) + 15u) & ~(size_t)15u;
            const size_t xv_stride = ((size_t)(n * vs) + 15u) & ~(size_t)15u;
            const gdft_mark pmark = gdft_arena_mark();
            double *xo_parts = gdft_take_zeros((size_t)nth * xo_stride * sizeof(double));
            double *xv_parts = gdft_take_zeros((size_t)nth * xv_stride * sizeof(double));
#pragma omp parallel num_threads(nth)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *bko = gdft_take((size_t)(n * os) * sizeof(double));
                double *gv = gdft_take((size_t)(os * vs) * sizeof(double));
                double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                double *xo_loc = xo_parts + (size_t)gdft_tid() * xo_stride;
                double *xv_loc = xv_parts + (size_t)gdft_tid() * xv_stride;
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    const double *bp = w->dfb + p * nn;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, os, n, 1.0, bp, n, co, os, 0.0, bko, os);
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv, vs, cv, vs, 0.0, gn, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, bp, n, gn, n, 1.0, xo_loc, os);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bko, os, gv, vs, 1.0, xv_loc, vs);
                }
                gdft_arena_free(tmark);
            }
            for (int t = 0; t < nth; t++) {
                const double *xo_loc = xo_parts + (size_t)t * xo_stride;
                const double *xv_loc = xv_parts + (size_t)t * xv_stride;
                for (int64_t e = 0; e < n * os; e++)
                    x_occ[e] += xo_loc[e];
                for (int64_t e = 0; e < n * vs; e++)
                    x_vrt[e] += xv_loc[e];
            }
            gdft_arena_free(pmark);
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, os, n, 1.0, Cs, nmo, x_occ, os, 0.0, y_pi[s], os);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, vs, n, 1.0, Cs, nmo, x_vrt, vs, 0.0, y_pa[s], vs);
            for (int64_t m_idx = 0; m_idx < core; m_idx++) {
                const double em = (double)w->eps[s * n + m_idx];
                for (int64_t a = 0; a < vs; a++)
                    l_ov[off[s] + m_idx * vs + a] = -y_pa[s][m_idx * vs + a];
                for (int64_t i = 0; i < os; i++) {
                    const double pmi = y_pi[s][m_idx * os + i] / (2.0 * ((double)w->eps[s * n + core + i] - em));
                    p_oo_full[s][m_idx * Os + core + i] = pmi;
                    p_oo_full[s][(core + i) * Os + m_idx] = pmi;
                }
            }
            for (int64_t i = 0; i < os; i++) {
                for (int64_t j = 0; j < os; j++)
                    p_oo_full[s][(core + i) * Os + core + j] = p_oo[s][i * os + j];
                for (int64_t a = 0; a < vs; a++)
                    l_ov[off[s] + (core + i) * vs + a] = y_pi[s][(Os + a) * os + i] - y_pa[s][(core + i) * vs + a];
            }
            double *c_full_o = malloc((size_t)(n * Os) * sizeof(double));
            double *tmp_no = malloc((size_t)(n * Os) * sizeof(double));
            double *tmp_nv = malloc((size_t)(n * vs) * sizeof(double));
            if (!c_full_o || !tmp_no || !tmp_nv)
                status = -1;
            else {
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(c_full_o + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, c_full_o, Os, p_oo_full[s], Os, 0.0, tmp_no, Os);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp_no, Os, c_full_o, Os, 0.0, p_unrel[s], n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cv, vs, p_vv[s], vs, 0.0, tmp_nv, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp_nv, vs, cv, vs, 1.0, p_unrel[s], n);
            }
            free(c_full_o), free(tmp_no), free(tmp_nv);
        }
        free(co), free(cv), free(x_occ), free(x_vrt);
    }
    return status;
}

/* Build XC response kernel map and ground-state potential fields for double-hybrid DFT. */
int mp2_weighted_dens(const gdft_wfn *w, const gdft_job *job, int ns, int64_t core, const int64_t *O,
    const int64_t *o, const int64_t *v, const int64_t *off, double *const *p_oo_full, double *const *p_vv,
    double *const *y_pi, double *const *y_pa, const double *z_sol, double *const *v_tot, double *w_mp2) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const double occ_s = ns == 1 ? 2.0 : 1.0;
    int status = 0;
    for (int s = 0; s < ns && !status; s++) {
        const int64_t Os = O[s], os = o[s], vs = v[s];
        const double *Cs = w->C_f + s * n * nmo;
        const double *es = w->eps + s * n;
        double *co = malloc((size_t)(n * Os) * sizeof(double)), *cv = malloc((size_t)(n * vs + 1) * sizeof(double));
        double *goo = calloc((size_t)(Os * Os), sizeof(double));
        double *woo = calloc((size_t)(Os * Os), sizeof(double)), *wvv = calloc((size_t)(vs * vs + 1), sizeof(double));
        double *wov = calloc((size_t)(Os * vs + 1), sizeof(double)), *ov_ao = malloc((size_t)nn * sizeof(double));
        double *tmp = malloc((size_t)(n * nmo) * sizeof(double));
        if (!co || !cv || !goo || !woo || !wvv || !wov || !ov_ao || !tmp)
            status = -1;
        if (!status) {
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_tot[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, Os, n, 1.0, tmp, n, co, Os, 0.0, goo, Os);
            for (int64_t i = 0; i < Os; i++)
                for (int64_t j = 0; j < Os; j++) {
                    double yij = 0.0;
                    if (y_pi[s]) {
                        if (j >= core)
                            yij += y_pi[s][i * os + (j - core)];
                        if (i >= core)
                            yij += y_pi[s][j * os + (i - core)];
                    }
                    woo[i * Os + j] = 0.25 * yij + 0.5 * occ_s * (goo[i * Os + j] + goo[j * Os + i])
                        + 0.5 * (double)(es[i] + es[j]) * p_oo_full[s][i * Os + j];
                }
            for (int64_t a = 0; a < vs; a++)
                for (int64_t b = 0; b < vs; b++) {
                    const double yab = y_pa[s] ? (y_pa[s][(Os + a) * vs + b] + y_pa[s][(Os + b) * vs + a]) : 0.0;
                    const double pv = p_vv[s] ? p_vv[s][a * vs + b] : 0.0;
                    wvv[a * vs + b] = 0.25 * yab + 0.5 * (double)(es[Os + a] + es[Os + b]) * pv;
                }
            for (int64_t i = 0; i < Os; i++)
                for (int64_t a = 0; a < vs; a++) {
                    const double yia = y_pa[s] ? y_pa[s][i * vs + a] : 0.0;
                    wov[i * vs + a] = 0.5 * yia + (double)es[i] * z_sol[off[s] + i * vs + a];
                }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, Os, 1.0, co, Os, woo, Os, 0.0, tmp, Os);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, tmp, Os, co, Os, 1.0, w_mp2, n);
            if (vs > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, vs, 1.0, cv, vs, wvv, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 1.0, w_mp2, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co, Os, wov, vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 0.0, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        w_mp2[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
        }
        free(co), free(cv), free(goo), free(woo), free(wvv), free(wov), free(ov_ao), free(tmp);
    }
    return status;
}

/* Two-electron DF gradient of MP2 2-PDM + cross Coulomb + cross HF exchange. */
static int mp2_grad_2e(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ns, int64_t core,
    const int64_t *O, const int64_t *o, const int64_t *v, double *const *gamma, const double *m_fit,
    double *const *p_tot, const double *p_tot_sum, double *part) {
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const gdft_dfit *d = &w->df;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = d->nfit, naux = d->mf.naux;
    const int64_t norb = m->nbas, nax = d->nsh - norb;
    const int saved = bl->get_threads ? bl->get_threads() : 0;

    double *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
    double *wts = naux == nfit ? wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
    double *schw = malloc((size_t)(norb * norb) * sizeof(double));
    double *orb = calloc((size_t)(3 * norb), sizeof(double)), *aux = calloc((size_t)(3 * nax), sizeof(double));
    double *coeff_zero = calloc((size_t)naux, sizeof(double));
    double *metric = calloc((size_t)(naux * naux), sizeof(double));
    double *deriv = calloc((size_t)(3 * naux * naux), sizeof(double)), *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int bad = !wts_fit || !wts || !schw || !orb || !aux || !coeff_zero || !metric || !deriv || !rows;

    if (!bad) {
        memset(wts_fit, 0, (size_t)(nfit * nn) * sizeof(double));
        for (int s = 0; s < ns && !bad; s++) {
            if (o[s] <= 0 || v[s] <= 0)
                continue;
            const int64_t os = o[s], vs = v[s], Os = O[s];
            const double *Cs = w->C_f + s * n * nmo;
            double *co = malloc((size_t)(n * os) * sizeof(double)), *cv = malloc((size_t)(n * vs) * sizeof(double));
            if (!co || !cv) {
                free(co), free(cv);
                bad = 1;
                break;
            }
            for (int64_t mu = 0; mu < n; mu++) {
                for (int64_t i = 0; i < os; i++)
                    co[mu * os + i] = Cs[mu * nmo + core + i];
                for (int64_t a = 0; a < vs; a++)
                    cv[mu * vs + a] = Cs[mu * nmo + Os + a];
            }
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *gv = gdft_take((size_t)(os * vs) * sizeof(double));
                double *gn = gdft_take((size_t)(os * n) * sizeof(double));
                double *ao = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t p = 0; p < nfit; p++) {
                    for (int64_t i = 0; i < os; i++)
                        memcpy(gv + i * vs, gamma[s] + (i * nfit + p) * vs, (size_t)vs * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, os, n, vs, 1.0, gv, vs, cv, vs, 0.0, gn, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, co, os, gn, n, 0.0, ao, n);
                    double *dst = wts_fit + p * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            dst[a * n + b] += 2.0 * (ao[a * n + b] + ao[b * n + a]);
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            free(co), free(cv);
        }
        const double hyb = (double)job->func->hyb_x;
        if (!bad && hyb != 0.0) {
            double *m_x = calloc((size_t)(nfit * nfit), sizeof(double));
            if (!m_x)
                bad = 1;
            for (int s = 0; s < ns && !bad; s++) {
                const int64_t Os = O[s];
                if (Os <= 0)
                    continue;
                const double *Cs = w->C_f + s * n * nmo;
                double *co = malloc((size_t)(n * Os) * sizeof(double));
                double *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                double *yk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                if (!co || !xk || !yk) {
                    free(co), gdft_big_free(xk), gdft_big_free(yk);
                    bad = 1;
                    break;
                }
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                if (bl->set_threads)
                    bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
                {
                    const gdft_mark tmark = gdft_arena_mark();
                    double *ao = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < nfit; p++) {
                        double *xp = xk + p * n * Os, *yp = yk + p * n * Os;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, w->dfb + p * nn, n, co, Os, 0.0, xp, Os);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot[s], n, xp, Os, 0.0, yp, Os);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, yp, Os, co, Os, 0.0, ao, n);
                        double *dst = wts_fit + p * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= hyb * (ao[a * n + b] + ao[b * n + a]);
                    }
                    gdft_arena_free(tmark);
                }
                if (bl->set_threads)
                    bl->set_threads(saved > 0 ? saved : nthreads);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * Os, 1.0, xk, n * Os, yk, n * Os, 1.0, m_x, nfit);
                free(co), gdft_big_free(xk), gdft_big_free(yk);
            }
            if (!bad)
                bad |= mp2_metric_to_aux(bl, &d->mf, m_x, -2.0 * (double)hyb, metric, nthreads) != 0;
            free(m_x);
        }
        if (!bad) {
            if (d->mf.low)
                gdft_metfac_rx(bl, &d->mf, nn, wts_fit, nthreads);
            else
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, d->mf.rm12, nfit, wts_fit, nn, 0.0, wts, nn);
            bad |= mp2_metric_to_aux(bl, &d->mf, m_fit, 4.0, metric, nthreads) != 0;
        }
        if (!bad) {
            double *dens_in = malloc((size_t)(2 * nn) * sizeof(double));
            double *c_out = malloc((size_t)(2 * naux) * sizeof(double));
            if (!dens_in || !c_out)
                bad = 1;
            else {
                for (int64_t e = 0; e < nn; e++)
                    dens_in[e] = (double)p_tot_sum[e], dens_in[nn + e] = w->D[e];
                gdft_df_coul(bl, w->dfb, &d->mf, n, d->pack, dens_in, 2, c_out, NULL, nthreads);
                const double *cmp2 = c_out, *cscf = c_out + naux;
#pragma omp parallel num_threads(nthreads)
                {
#pragma omp for schedule(static)
                    for (int64_t p = 0; p < naux; p++) {
                        const double cm = (double)cmp2[p], cs = (double)cscf[p];
                        double *restrict wp = wts + p * nn;
                        for (int64_t e = 0; e < nn; e++)
                            wp[e] += cm * w->D_f[e] + cs * p_tot_sum[e];
                    }
                }
                for (int64_t p = 0; p < naux; p++)
                    for (int64_t q = 0; q < naux; q++)
                        metric[p * naux + q] += cmp2[p] * cscf[q] + cscf[p] * cmp2[q];
            }
            free(dens_in), free(c_out);
        }
        if (!bad) {
            for (int64_t e = 0; e < norb * norb; e++)
                schw[e] = (double)w->schwarz[e];
            const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
            void *opt = NULL;
            ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, d->offs, ao_sh, aux_sh, wts, coeff_zero, p_tot_sum, n,
                schw, _MP2_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            ci->opt_del(&opt);
            gdft_int_mat(ci->iperi2c, 0, w2, deriv, d->offs, aux_sh, aux_sh, 0, 3, naux, naux, (int *)m->atm, m->natm,
                d->bas, d->nsh, d->env, nthreads);
            gdft_metric_grad(deriv, metric, naux, rows, nthreads);
            for (int64_t s = 0; s < d->nsh; s++) {
                const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
                for (int k = 0; k < 3; k++) {
                    if (s < norb) {
                        part[3 * a + k] -= 2.0 * orb[3 * s + k];
                        continue;
                    }
                    double tot = -(double)aux[3 * (s - norb) + k];
                    for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                        tot += rows[3 * p + k];
                    part[3 * a + k] += (double)tot;
                }
            }
        }
    }
    gdft_big_free(wts_fit);
    if (wts != wts_fit)
        gdft_big_free(wts);
    free(schw), free(orb), free(aux), free(coeff_zero), free(metric), free(deriv), free(rows);
    return bad ? -1 : 0;
}

/* Double-hybrid XC grid derivative: tr(P_tot * V_xc^x[D_SCF]). */
static int mp2_grad_xc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int ns,
    double *const *p_tot, const double *xc_map, const double *xc_ground, double *part) {
    const gdft_blas *bl = job->bl;
    if (!job->func->is_dft || !grid || !xc_map || !xc_ground)
        return !job->func->is_dft || !grid ? 0 : -1;
    const int64_t n = w->n, nn = n * n, np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int64_t nc = job->func->level > 0 ? 4 : 1;
    const int nthreads = job->nthreads;
    double *p_all = malloc((size_t)(ns * nn) * sizeof(double));
    double *f_in = malloc((size_t)(ns * 5 * np) * sizeof(double));
    double *f_out = calloc((size_t)(ns * 5 * np), sizeof(double));
    double *rows = calloc((size_t)(3 * n), sizeof(double));
    double *dens2 = malloc((size_t)(2 * nn) * sizeof(double));
    double *fld2 = malloc((size_t)(10 * np) * sizeof(double));
    int status = !p_all || !f_in || !f_out || !rows || !dens2 || !fld2;
    if (!status) {
        for (int s = 0; s < ns; s++)
            memcpy(p_all + s * nn, p_tot[s], (size_t)nn * sizeof(double));
        status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, bl, ns, job->func->level, p_all, nthreads, f_in);
    }
    if (!status) {
        if (ns == 1) {
            const double *from[4];
            double *to[4];
            for (int64_t a = 0; a < nc; a++)
                from[a] = f_in + a * np, to[a] = f_out + a * np;
            gdft_xc_map(nc, np, xc_map, np, from, to);
            for (int64_t e = 0; e < 5 * np; e++)
                f_out[e] *= 0.5;
            memcpy(dens2, p_tot[0], (size_t)nn * sizeof(double));
            memcpy(dens2 + nn, w->D_f, (size_t)nn * sizeof(double));
            memcpy(fld2, xc_ground, (size_t)(5 * np) * sizeof(double));
            memcpy(fld2 + 5 * np, f_out, (size_t)(5 * np) * sizeof(double));
            status = gdft_xc_gfld(&m->xc_basis, &grid->xc_grid, bl, 2, job->func->level, dens2, fld2, nthreads, rows);
            for (int64_t mu = 0; mu < n && !status; mu++) {
                const int64_t a = m->sh_atm[m->ao_sh[mu]];
                for (int k = 0; k < 3; k++)
                    part[3 * a + k] -= 2.0 * rows[3 * mu + k];
            }
        } else {
            const double *from[8];
            double *to[8];
            for (int s = 0; s < 2; s++)
                for (int64_t a = 0; a < nc; a++)
                    from[s * nc + a] = f_in + (s * 5 + a) * np, to[s * nc + a] = f_out + (s * 5 + a) * np;
            gdft_xc_map(2 * nc, np, xc_map, np, from, to);
            for (int s = 0; s < 2 && !status; s++) {
                memset(rows, 0, (size_t)(3 * n) * sizeof(double));
                memcpy(dens2, p_tot[s], (size_t)nn * sizeof(double));
                memcpy(dens2 + nn, w->Ds_f + s * nn, (size_t)nn * sizeof(double));
                memcpy(fld2, xc_ground + s * 5 * np, (size_t)(5 * np) * sizeof(double));
                memcpy(fld2 + 5 * np, f_out + s * 5 * np, (size_t)(5 * np) * sizeof(double));
                status = gdft_xc_gfld(&m->xc_basis, &grid->xc_grid, bl, 2, job->func->level, dens2, fld2, nthreads, rows);
                for (int64_t mu = 0; mu < n && !status; mu++) {
                    const int64_t a = m->sh_atm[m->ao_sh[mu]];
                    for (int k = 0; k < 3; k++)
                        part[3 * a + k] -= 2.0 * rows[3 * mu + k];
                }
            }
        }
    }
    free(p_all), free(f_in), free(f_out), free(rows), free(dens2), free(fld2);
    return status;
}

int gdft_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double wt, double *grad) {
    GDFT_SPAN_FN("drv");
    if (!w->dfb || w->df.pack || wt == 0.0)
        return w->dfb && !w->df.pack ? 0 : -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int ns = m->nspin;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;

    int64_t O[2] = { 0, 0 }, o[2] = { 0, 0 }, v[2] = { 0, 0 }, off[3] = { 0, 0, 0 };
    for (int s = 0; s < ns; s++) {
        O[s] = m->nel[s], o[s] = O[s] - core, v[s] = nmo - O[s];
        off[s + 1] = off[s] + O[s] * v[s];
    }
    if ((ns == 1 && (o[0] <= 0 || v[0] <= 0)) || (ns == 2 && (o[0] <= 0 || v[0] <= 0) && (o[1] <= 0 || v[1] <= 0)))
        return 0;
    const int64_t dim = off[ns];

    double *b_ov[2] = { NULL, NULL }, *gamma[2] = { NULL, NULL };
    double *p_oo[2] = { NULL, NULL }, *p_vv[2] = { NULL, NULL };
    double *y_pi[2] = { NULL, NULL }, *y_pa[2] = { NULL, NULL };
    double *p_oo_full[2] = { NULL, NULL }, *p_unrel[2] = { NULL, NULL }, *v_unrel[2] = { NULL, NULL };
    double *p_tot[2] = { NULL, NULL }, *v_tot[2] = { NULL, NULL };
    double *m_fit = calloc((size_t)(nfit * nfit + 1), sizeof(double));
    double *rhs = calloc((size_t)(dim + 1), sizeof(double)), *z_sol = calloc((size_t)(dim + 1), sizeof(double));
    double *l_ov = calloc((size_t)(dim + 1), sizeof(double));
    double *p_tot_sum = calloc((size_t)nn, sizeof(double)), *w_mp2 = calloc((size_t)nn, sizeof(double));
    double *part = calloc((size_t)(3 * m->natm), sizeof(double));
    double *xc_map = NULL, *xc_ground = NULL;
    int status = !m_fit || !rhs || !z_sol || !l_ov || !p_tot_sum || !w_mp2 || !part;

    for (int s = 0; s < ns && !status; s++) {
        p_oo_full[s] = calloc((size_t)(O[s] * O[s] + 1), sizeof(double));
        p_unrel[s] = calloc((size_t)nn, sizeof(double));
        v_unrel[s] = calloc((size_t)nn, sizeof(double));
        p_tot[s] = calloc((size_t)nn, sizeof(double));
        v_tot[s] = calloc((size_t)nn, sizeof(double));
        status |= !p_oo_full[s] || !p_unrel[s] || !v_unrel[s] || !p_tot[s] || !v_tot[s];
        if (!status && o[s] > 0 && v[s] > 0) {
            b_ov[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(double));
            gamma[s] = gdft_big_alloc((size_t)(o[s] * nfit * v[s]) * sizeof(double));
            p_oo[s] = calloc((size_t)(o[s] * o[s]), sizeof(double));
            p_vv[s] = calloc((size_t)(v[s] * v[s]), sizeof(double));
            if (!b_ov[s] || !gamma[s] || !p_oo[s] || !p_vv[s])
                status = -1;
            else {
                memset(gamma[s], 0, (size_t)(o[s] * nfit * v[s]) * sizeof(double));
                build_bov(bl, nfit, n, nmo, core, o[s], v[s], w->dfb, w->C_f + s * n * nmo, b_ov[s], nthreads);
            }
        }
    }

    if (!status)
        status = ns == 1
            ? mp2_pdm_rmp2(bl, nfit, core, o[0], v[0], w->eps, b_ov[0], p_oo[0], p_vv[0], gamma[0], nthreads)
            : mp2_pdm_ump2(bl, n, nfit, core, o, v, w->eps, (const double *const *)b_ov, p_oo, p_vv, gamma, nthreads);

    for (int s = 0; s < ns && !status; s++)
        for (int64_t i = 0; i < o[s]; i++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, v[s], 1.0, gamma[s] + i * nfit * v[s], v[s],
                b_ov[s] + i * nfit * v[s], v[s], 1.0, m_fit, nfit);
    for (int64_t p = 0; p < nfit && !status; p++)
        for (int64_t q = p + 1; q < nfit; q++) {
            const double avg = 0.5 * (m_fit[p * nfit + q] + m_fit[q * nfit + p]);
            m_fit[p * nfit + q] = avg, m_fit[q * nfit + p] = avg;
        }

    if (!status)
        status = mp2_lagrangian(w, job, ns, core, O, o, v, off, p_oo, p_vv, gamma, y_pi, y_pa, l_ov, p_oo_full, p_unrel);
    if (!status && job->func->is_dft && grid)
        status = mp2_xc_setup(w, job, m, grid, ns, &xc_map, &xc_ground);
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_unrel, xc_map, v_unrel);

    for (int s = 0; s < ns && !status; s++) {
        if (!O[s] || !v[s])
            continue;
        const int64_t Os = O[s], vs = v[s];
        const double *Cs = w->C_f + s * n * nmo;
        double *co = malloc((size_t)(n * Os) * sizeof(double)), *cv = malloc((size_t)(n * vs) * sizeof(double));
        double *tmp = malloc((size_t)(n * Os) * sizeof(double)), *gov = malloc((size_t)(Os * vs) * sizeof(double));
        if (!co || !cv || !tmp || !gov)
            status = -1;
        else {
            for (int64_t mu = 0; mu < n; mu++) {
                memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_unrel[s], n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, vs, n, 1.0, tmp, n, cv, vs, 0.0, gov, vs);
            for (int64_t e = 0; e < Os * vs; e++)
                rhs[off[s] + e] = -0.5 * l_ov[off[s] + e] - (ns == 1 ? 2.0 : 1.0) * gov[e];
        }
        free(co), free(cv), free(tmp), free(gov);
    }
    if (!status && dim > 0)
        status = gdft_cphf_zvec(w, job, m, grid, rhs, z_sol);

    for (int s = 0; s < ns && !status; s++) {
        memcpy(p_tot[s], p_unrel[s], (size_t)nn * sizeof(double));
        if (O[s] > 0 && v[s] > 0) {
            const int64_t Os = O[s], vs = v[s];
            const double *Cs = w->C_f + s * n * nmo;
            double *co = malloc((size_t)(n * Os) * sizeof(double)), *cv = malloc((size_t)(n * vs) * sizeof(double));
            double *tmp = malloc((size_t)(n * vs) * sizeof(double)), *resp = malloc((size_t)nn * sizeof(double));
            if (!co || !cv || !tmp || !resp)
                status = -1;
            else {
                for (int64_t mu = 0; mu < n; mu++) {
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                    memcpy(cv + mu * vs, Cs + mu * nmo + Os, (size_t)vs * sizeof(double));
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, Os, 1.0, co, Os, z_sol + off[s], vs, 0.0, tmp, vs);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vs, 1.0, tmp, vs, cv, vs, 0.0, resp, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        p_tot[s][a * n + b] += resp[a * n + b] + resp[b * n + a];
            }
            free(co), free(cv), free(tmp), free(resp);
        }
        for (int64_t e = 0; e < nn; e++)
            p_tot_sum[e] += p_tot[s][e];
    }
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_tot, xc_map, v_tot);
    if (!status)
        status = mp2_weighted_dens(w, job, ns, core, O, o, v, off, p_oo_full, p_vv, y_pi, y_pa, z_sol, v_tot, w_mp2);
    if (!status)
        status = gdft_grad_1e(job, m, p_tot_sum, w_mp2, nthreads, part);
    if (!status)
        status = mp2_grad_2e(w, job, m, ns, core, O, o, v, gamma, m_fit, p_tot, p_tot_sum, part);
    if (!status && job->func->is_dft && grid)
        status = mp2_grad_xc(w, job, m, grid, ns, p_tot, xc_map, xc_ground, part);
    if (!status)
        for (int e = 0; e < 3 * m->natm; e++)
            grad[e] += wt * (double)part[e];

    for (int s = 0; s < 2; s++) {
        gdft_big_free(b_ov[s]), gdft_big_free(gamma[s]);
        free(p_oo[s]), free(p_vv[s]), free(y_pi[s]), free(y_pa[s]);
        free(p_oo_full[s]), free(p_unrel[s]), free(v_unrel[s]), free(p_tot[s]), free(v_tot[s]);
    }
    free(m_fit), free(rhs), free(z_sol), free(l_ov), free(xc_map), free(xc_ground), free(p_tot_sum), free(w_mp2), free(part);
    return status ? -1 : 0;
}
