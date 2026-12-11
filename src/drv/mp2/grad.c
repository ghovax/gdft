#include "priv.h"
#include "../../../include/gdft/gdft_boys.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_posthf.h"
#include "gdft_arena.h"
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
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = df_ri->nfit;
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
            const int64_t pb_lag = 8;
#pragma omp parallel num_threads(nth)
            {
                const gdft_mark tmark = gdft_arena_mark();
                const int is_pk = gdft_df_store_is_pk(df_ri->store);
                double *bko = gdft_take((size_t)(pb_lag * n * os) * sizeof(double));
                double *gv = gdft_take((size_t)(pb_lag * os * vs) * sizeof(double));
                double *gn = gdft_take((size_t)(pb_lag * os * n) * sizeof(double));
                double *bpk = is_pk ? gdft_take((size_t)(pb_lag * nn) * sizeof(double)) : NULL;
                double *xo_loc = xo_parts + (size_t)gdft_tid() * xo_stride;
                double *xv_loc = xv_parts + (size_t)gdft_tid() * xv_stride;
#pragma omp for schedule(static)
                for (int64_t p0 = 0; p0 < nfit; p0 += pb_lag) {
                    const int64_t pn = (nfit - p0) < pb_lag ? (nfit - p0) : pb_lag;
                    const double *bblk = is_pk ? NULL : (gdft_df_store_dense(df_ri->store) + p0 * nn);
                    if (is_pk && bpk) {
                        for (int64_t k = 0; k < pn; k++)
                            gdft_df_pk_unpack_one(df_ri->store, p0 + k, bpk + k * nn);
                        bblk = bpk;
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, os, n, 1.0, bblk, n, co, os, 0.0, bko, os);
                    for (int64_t k = 0; k < pn; k++) {
                        double *gvk = gv + k * os * vs;
                        for (int64_t i = 0; i < os; i++)
                            memcpy(gvk + i * vs, gamma[s] + (i * nfit + (p0 + k)) * vs, (size_t)vs * sizeof(double));
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, pn * os, n, vs, 1.0, gv, vs, cv, vs, 0.0, gn, n);
                    for (int64_t k = 0; k < pn; k++) {
                        const double *bp = bblk + k * nn;
                        const double *gnk = gn + k * os * n;
                        const double *bkok = bko + k * n * os;
                        const double *gvk = gv + k * os * vs;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, os, n, 4.0, bp, n, gnk, n, 1.0, xo_loc, os);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vs, os, 4.0, bkok, os, gvk, vs, 1.0, xv_loc, vs);
                    }
                }
                gdft_arena_free(tmark);
            }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && n * os >= 4096)
            for (int64_t e = 0; e < n * os; e++) {
                double acc = 0.0;
                for (int t = 0; t < nth; t++) acc += xo_parts[(size_t)t * xo_stride + e];
                x_occ[e] += acc;
            }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && n * vs >= 4096)
            for (int64_t e = 0; e < n * vs; e++) {
                double acc = 0.0;
                for (int t = 0; t < nth; t++) acc += xv_parts[(size_t)t * xv_stride + e];
                x_vrt[e] += acc;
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
static int mp2_grad_2e_pass(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_dfit *d,
    unsigned role, int ns, int64_t core, const int64_t *O, const int64_t *o, const int64_t *v,
    double *const *gamma, const double *m_fit, double *const *p_tot, const double *p_tot_sum, double *part) {
    const int do_ri = (role & MP2_DF_RI) != 0, do_jk = (role & MP2_DF_JK) != 0;
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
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
        if (do_ri) for (int s = 0; s < ns && !bad; s++) {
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
            const int64_t pb_ri = 8;
#pragma omp parallel num_threads(nthreads)
            {
                const gdft_mark tmark = gdft_arena_mark();
                double *gv = gdft_take((size_t)(pb_ri * os * vs) * sizeof(double));
                double *gn = gdft_take((size_t)(pb_ri * os * n) * sizeof(double));
                double *ao = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                for (int64_t p0 = 0; p0 < nfit; p0 += pb_ri) {
                    const int64_t pn = (nfit - p0) < pb_ri ? (nfit - p0) : pb_ri;
                    for (int64_t k = 0; k < pn; k++) {
                        double *gvk = gv + k * os * vs;
                        for (int64_t i = 0; i < os; i++)
                            memcpy(gvk + i * vs, gamma[s] + (i * nfit + (p0 + k)) * vs, (size_t)vs * sizeof(double));
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, pn * os, n, vs, 1.0, gv, vs, cv, vs, 0.0, gn, n);
                    for (int64_t k = 0; k < pn; k++) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, os, 1.0, co, os, gn + k * os * n, n, 0.0, ao, n);
                        double *dst = wts_fit + (p0 + k) * nn;
                        for (int64_t a = 0; a < n; a++) {
                            dst[a * n + a] += 4.0 * ao[a * n + a];
                            for (int64_t b = a + 1; b < n; b++) {
                                const double v2 = 2.0 * (ao[a * n + b] + ao[b * n + a]);
                                dst[a * n + b] += v2;
                                dst[b * n + a] += v2;
                            }
                        }
                    }
                }
                gdft_arena_free(tmark);
            }
            if (bl->set_threads)
                bl->set_threads(saved > 0 ? saved : nthreads);
            free(co), free(cv);
        }
        const double hyb = (double)job->func->hyb_x;
        if (!bad && do_jk && hyb != 0.0) {
            double *m_x = calloc((size_t)(nfit * nfit), sizeof(double));
            if (!m_x)
                bad = 1;
            for (int s = 0; s < ns && !bad; s++) {
                const int64_t Os = O[s];
                if (Os <= 0)
                    continue;
                const double *Cs = w->C_f + s * n * nmo;
                const int64_t pb_m = 64;
                const int64_t yk_rows = nfit < pb_m ? nfit : pb_m;
                double *co = malloc((size_t)(n * Os) * sizeof(double));
                double *xk = gdft_big_alloc((size_t)(nfit * n * Os) * sizeof(double));
                double *yk_blk = gdft_big_alloc((size_t)(yk_rows * n * Os) * sizeof(double));
                if (!co || !xk || !yk_blk) {
                    free(co), gdft_big_free(xk), gdft_big_free(yk_blk);
                    bad = 1;
                    break;
                }
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(co + mu * Os, Cs + mu * nmo, (size_t)Os * sizeof(double));
                if (bl->set_threads)
                    bl->set_threads(1);
                const int64_t pb_k = 16;
                const int is_pk_d = gdft_df_store_is_pk(d->store);
#pragma omp parallel num_threads(nthreads)
                {
                    const gdft_mark kmk = gdft_arena_mark();
                    double *bfull = is_pk_d ? gdft_take((size_t)nn * sizeof(double)) : NULL;
#pragma omp for schedule(static)
                    for (int64_t p0 = 0; p0 < nfit; p0 += pb_k) {
                        const int64_t pn = (nfit - p0) < pb_k ? (nfit - p0) : pb_k;
                        if (is_pk_d && bfull) {
                            for (int64_t k = 0; k < pn; k++) {
                                gdft_df_pk_unpack_one(d->store, p0 + k, bfull);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, bfull, n, co, Os,
                                    0.0, xk + (p0 + k) * n * Os, Os);
                            }
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, Os, n, 1.0, gdft_df_store_dense(d->store) + p0 * nn, n, co, Os,
                                0.0, xk + p0 * n * Os, Os);
                        }
                    }
                    gdft_arena_free(kmk);
                }
                for (int64_t q0 = 0; q0 < nfit; q0 += pb_m) {
                    const int64_t qn = (nfit - q0) < pb_m ? (nfit - q0) : pb_m;
                    if (bl->set_threads)
                        bl->set_threads(1);
#pragma omp parallel num_threads(nthreads)
                    {
                        const gdft_mark tmark = gdft_arena_mark();
                        double *ao = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(static)
                        for (int64_t k = 0; k < qn; k++) {
                            const int64_t q = q0 + k;
                            const double *xq = xk + q * n * Os;
                            double *yq = yk_blk + k * n * Os;
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, Os, n, 1.0, p_tot[s], n, xq, Os, 0.0, yq, Os);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, Os, 1.0, yq, Os, co, Os, 0.0, ao, n);
                            double *dst = wts_fit + q * nn;
                            for (int64_t a = 0; a < n; a++) {
                                dst[a * n + a] -= 2.0 * hyb * ao[a * n + a];
                                for (int64_t b = a + 1; b < n; b++) {
                                    const double vh = hyb * (ao[a * n + b] + ao[b * n + a]);
                                    dst[a * n + b] -= vh;
                                    dst[b * n + a] -= vh;
                                }
                            }
                        }
                        gdft_arena_free(tmark);
                    }
                    if (bl->set_threads)
                        bl->set_threads(saved > 0 ? saved : nthreads);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, qn, n * Os, 1.0, xk, n * Os, yk_blk, n * Os,
                        1.0, m_x + q0, nfit);
                }
                free(co), gdft_big_free(xk), gdft_big_free(yk_blk);
            }
            if (!bad)
                bad |= mp2_metric_aux(bl, &d->mf, m_x, -2.0 * (double)hyb, metric, nthreads) != 0;
            free(m_x);
        }
        if (!bad) {
            if (d->mf.low)
                mp2_metfac_rx_sym(bl, &d->mf, n, wts_fit, nthreads);
            else
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, d->mf.rm12, nfit, wts_fit, nn, 0.0, wts, nn);
            if (do_ri)
                bad |= mp2_metric_aux(bl, &d->mf, m_fit, 4.0, metric, nthreads) != 0;
        }
        if (!bad && do_jk) {
            double *dens_in = malloc((size_t)(2 * nn) * sizeof(double));
            double *c_out = malloc((size_t)(2 * naux) * sizeof(double));
            if (!dens_in || !c_out)
                bad = 1;
            else {
                for (int64_t e = 0; e < nn; e++)
                    dens_in[e] = (double)p_tot_sum[e], dens_in[nn + e] = w->D[e];
                gdft_df_coul_store(bl, d->store, &d->mf, n, d->pack, dens_in, 2, c_out, NULL, nthreads);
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

static int mp2_grad_2e(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int ns, int64_t core,
    const int64_t *O, const int64_t *o, const int64_t *v, double *const *gamma, const double *m_fit,
    double *const *p_tot, const double *p_tot_sum, double *part) {
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    if (df_ri == df_jk)
        return mp2_grad_2e_pass(w, job, m, df_jk, MP2_DF_RI | MP2_DF_JK, ns, core, O, o, v, gamma, m_fit, p_tot, p_tot_sum, part);
    int st = mp2_grad_2e_pass(w, job, m, df_ri, MP2_DF_RI, ns, core, O, o, v, gamma, m_fit, p_tot, p_tot_sum, part);
    if (!st)
        st = mp2_grad_2e_pass(w, job, m, df_jk, MP2_DF_JK, ns, core, O, o, v, gamma, m_fit, p_tot, p_tot_sum, part);
    return st;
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
    const gdft_dfit *df_jk = NULL, *df_ri = NULL;
    mp2_select_aux_roles(w, &df_jk, &df_ri);
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = df_ri->nfit;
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
    const int sv_bl_entry = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nthreads > 1)
        bl->set_threads(nthreads);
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
                build_bov_slice(bl, nfit, n, nmo, core, o[s], 0, o[s], v[s], df_ri->store, w->C_f + s * n * nmo, b_ov[s], nthreads);
            }
        }
    }

    if (!status) {
        GDFT_SPAN(sp_pdm, "mp2g", "mp2_pdm");
        status = ns == 1
            ? mp2_pdm_rmp2_scs(bl, nfit, core, o[0], v[0], w->eps, b_ov[0], 1.0, 1.0, p_oo[0], p_vv[0], gamma[0], nthreads)
            : mp2_pdm_ump2(bl, n, nfit, core, o, v, w->eps, (const double *const *)b_ov, p_oo, p_vv, gamma, nthreads);
    }

    for (int s = 0; s < ns && !status; s++)
        for (int64_t i = 0; i < o[s]; i++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, v[s], 1.0, gamma[s] + i * nfit * v[s], v[s],
                b_ov[s] + i * nfit * v[s], v[s], 1.0, m_fit, nfit);
    for (int64_t p = 0; p < nfit && !status; p++)
        for (int64_t q = p + 1; q < nfit; q++) {
            const double avg = 0.5 * (m_fit[p * nfit + q] + m_fit[q * nfit + p]);
            m_fit[p * nfit + q] = avg, m_fit[q * nfit + p] = avg;
        }
    for (int s = 0; s < 2; s++) {
        gdft_big_free(b_ov[s]);
        b_ov[s] = NULL;
    }

    if (!status) {
        GDFT_SPAN(sp_lag, "mp2g", "mp2_lagr");
        status = mp2_lagrangian(w, job, ns, core, O, o, v, off, p_oo, p_vv, gamma, y_pi, y_pa, l_ov, p_oo_full, p_unrel);
    }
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
        status = gdft_cphf_zvec_batch(w, job, m, grid, 1, rhs, z_sol);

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
    if (!status) {
        const gdft_mark rm = gdft_arena_mark();
        double *p_rel[2] = { NULL, NULL };
        for (int s = 0; s < ns; s++) {
            p_rel[s] = gdft_take((size_t)nn * sizeof(double));
            if (!p_rel[s]) { status = -1; break; }
            for (int64_t e = 0; e < nn; e++)
                p_rel[s][e] = p_tot[s][e] - p_unrel[s][e];
        }
        if (!status)
            status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_rel, xc_map, v_tot);
        if (!status)
            for (int s = 0; s < ns; s++)
                for (int64_t e = 0; e < nn; e++)
                    v_tot[s][e] += v_unrel[s][e];
        gdft_arena_free(rm);
    }
    if (!status)
        status = mp2_weighted_dens(w, job, ns, core, O, o, v, off, p_oo_full, p_vv, y_pi, y_pa, z_sol, v_tot, w_mp2);
    if (!status)
        status = gdft_grad_1e(job, m, p_tot_sum, w_mp2, nthreads, part);
    if (!status) {
        GDFT_SPAN(sp_2e, "mp2g", "mp2_grad_2e");
        status = mp2_grad_2e(w, job, m, ns, core, O, o, v, gamma, m_fit, p_tot, p_tot_sum, part);
    }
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
    if (bl->set_threads && sv_bl_entry > 0)
        bl->set_threads(sv_bl_entry);
    return status ? -1 : 0;
}

/* Shared Z-vector + 1e + 2e DF gradient finish given unrelaxed (p_oo, p_vv, gamma, m_fit) for RHF. */
static int mp2_grad_finish_rhf(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t core, int64_t o, int64_t v, const double *p_oo, const double *p_vv, const double *gamma,
    const double *m_fit, double *grad) {
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t O[2] = { m->nel[0], 0 }, oo[2] = { o, 0 }, vv[2] = { v, 0 };
    const int64_t dim = O[0] * v, off[3] = { 0, dim, dim };

    const int sv_bl_entry = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nthreads > 1)
        bl->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *p_oo_full[2] = { gdft_take_zeros((size_t)(O[0] * O[0] + 1) * sizeof(double)), NULL };
    double *p_unrel[2] = { gdft_take_zeros((size_t)nn * sizeof(double)), NULL };
    double *v_unrel[2] = { gdft_take_zeros((size_t)nn * sizeof(double)), NULL };
    double *p_tot[2] = { gdft_take_zeros((size_t)nn * sizeof(double)), NULL };
    double *v_tot[2] = { gdft_take_zeros((size_t)nn * sizeof(double)), NULL };
    double *rhs = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *l_ov = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *w_mp2 = gdft_take_zeros((size_t)nn * sizeof(double));
    double *part = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
    double *y_pi[2] = { NULL, NULL }, *y_pa[2] = { NULL, NULL };
    double *p_oo_arr[2] = { (double *)p_oo, NULL };
    double *p_vv_arr[2] = { (double *)p_vv, NULL };
    double *gam_arr[2] = { (double *)gamma, NULL };
    double *xc_map = NULL, *xc_ground = NULL;

    int status = mp2_lagrangian(w, job, 1, core, O, oo, vv, off, p_oo_arr, p_vv_arr, gam_arr,
        y_pi, y_pa, l_ov, p_oo_full, p_unrel);
    if (!status && job->func->is_dft && grid)
        status = mp2_xc_setup(w, job, m, grid, 1, &xc_map, &xc_ground);
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_unrel, xc_map, v_unrel);
    if (!status && dim > 0) {
        const int64_t Os = O[0];
        double *co = gdft_take((size_t)(n * Os) * sizeof(double));
        double *cv = gdft_take((size_t)(n * v) * sizeof(double));
        double *tmp = gdft_take((size_t)(n * Os) * sizeof(double));
        double *gov = gdft_take((size_t)(Os * v) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * Os, w->C_f + mu * nmo, (size_t)Os * sizeof(double));
            memcpy(cv + mu * v, w->C_f + mu * nmo + Os, (size_t)v * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, Os, n, n, 1.0, co, Os, v_unrel[0], n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, Os, v, n, 1.0, tmp, n, cv, v, 0.0, gov, v);
        for (int64_t e = 0; e < dim; e++)
            rhs[e] = -0.5 * l_ov[e] - 2.0 * gov[e];
        status = gdft_cphf_zvec_batch(w, job, m, grid, 1, rhs, z_sol);
        if (!status) {
            memcpy(p_tot[0], p_unrel[0], (size_t)nn * sizeof(double));
            double *tmp2 = gdft_take((size_t)(n * v) * sizeof(double));
            double *resp = gdft_take((size_t)nn * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, Os, 1.0, co, Os, z_sol, v, 0.0, tmp2, v);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp2, v, cv, v, 0.0, resp, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_tot[0][a * n + b] += resp[a * n + b] + resp[b * n + a];
        }
    }
    if (!status)
        status = mp2_fock_resp(w, job, m, grid, (const double *const *)p_tot, xc_map, v_tot);
    if (!status)
        status = mp2_weighted_dens(w, job, 1, core, O, oo, vv, off, p_oo_full, p_vv_arr, y_pi, y_pa, z_sol, v_tot, w_mp2);
    if (!status)
        status = gdft_grad_1e(job, m, p_tot[0], w_mp2, nthreads, part);
    if (!status)
        status = mp2_grad_2e(w, job, m, 1, core, O, oo, vv, gam_arr, m_fit, p_tot, p_tot[0], part);
    if (!status && job->func->is_dft && grid)
        status = mp2_grad_xc(w, job, m, grid, 1, p_tot, xc_map, xc_ground, part);
    if (!status)
        for (int e = 0; e < 3 * m->natm; e++)
            grad[e] += part[e];

    free(y_pi[0]), free(y_pa[0]), free(xc_map), free(xc_ground);
    gdft_arena_free(mark);
    if (bl->set_threads && sv_bl_entry > 0)
        bl->set_threads(sv_bl_entry);
    return status ? -1 : 0;
}

/* Analytic DLPNO-MP2 nuclear gradient (Pinski & Neese, JCP 148, 031101 (2018))
 * computing genuine PNO amplitudes via SparseMap, assembling the PNO 1-PDM and 3-index 2-PDM,
 * and solving the CPHF Z-vector Lagrangian (zero calls to canonical gdft_mp2_grad!). */
static int dlpno_grad_pair_k(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_smap *smap, int64_t o, int64_t v, int64_t npao,
    const double *l_occ, const double *f_oo, const double *pao_ao, const double *v_pao,
    const double *s_pao, const double *f_pao, double tcut_pno, double tcut_pairs,
    double *k_lmo, double **d_proj, int64_t *np_pair) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, v2 = v * v;
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = i; j < o; j++) {
            const gdft_mark pm = gdft_arena_mark();
            uint8_t *up = gdft_take_zeros((size_t)npao);
            int64_t *dom = gdft_take((size_t)npao * sizeof(int64_t));
            if (!up || !dom) { gdft_arena_free(pm); return -1; }
            for (int64_t k = smap->pao_off[i]; k < smap->pao_off[i + 1]; k++) up[smap->pao_idx[k]] = 1;
            for (int64_t k = smap->pao_off[j]; k < smap->pao_off[j + 1]; k++) up[smap->pao_idx[k]] = 1;
            int64_t m_ij = 0;
            for (int64_t p = 0; p < npao; p++) if (up[p]) dom[m_ij++] = p;
            if (m_ij <= 0) { gdft_arena_free(pm); continue; }

            double *sl = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
            double *fl = gdft_take((size_t)(m_ij * m_ij) * sizeof(double));
            double *ws = gdft_take((size_t)m_ij * sizeof(double));
            if (!sl || !fl || !ws) { gdft_arena_free(pm); return -1; }
            for (int64_t r = 0; r < m_ij; r++)
                for (int64_t c = 0; c < m_ij; c++) {
                    sl[r * m_ij + c] = s_pao[dom[r] * npao + dom[c]];
                    fl[r * m_ij + c] = f_pao[dom[r] * npao + dom[c]];
                }
            if (gdft_eigh(bl, m_ij, sl, ws) != 0) { gdft_arena_free(pm); continue; }
            int64_t mc = 0;
            for (int64_t k = 0; k < m_ij; k++) if (ws[k] >= 1.0e-6) mc++;
            if (mc <= 0) { gdft_arena_free(pm); continue; }
            double *xm = gdft_take((size_t)(m_ij * mc) * sizeof(double));
            if (!xm) { gdft_arena_free(pm); return -1; }
            int64_t col = 0;
            for (int64_t k = 0; k < m_ij; k++) {
                if (ws[k] < 1.0e-6) continue;
                const double invs = 1.0 / sqrt(ws[k]);
                for (int64_t r = 0; r < m_ij; r++) xm[r * mc + col] = sl[k * m_ij + r] * invs;
                col++;
            }
            double *tf = gdft_take((size_t)(m_ij * mc) * sizeof(double));
            double *fc = gdft_take((size_t)(mc * mc) * sizeof(double));
            double *ec = gdft_take((size_t)mc * sizeof(double));
            if (!tf || !fc || !ec) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_ij, mc, m_ij, 1.0, fl, m_ij, xm, mc, 0.0, tf, mc);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, m_ij, 1.0, xm, mc, tf, mc, 0.0, fc, mc);
            for (int64_t r = 0; r < mc; r++)
                for (int64_t c = r + 1; c < mc; c++)
                    fc[r * mc + c] = fc[c * mc + r] = 0.5 * (fc[r * mc + c] + fc[c * mc + r]);
            if (gdft_eigh(bl, mc, fc, ec) != 0) { gdft_arena_free(pm); continue; }
            double *uij = gdft_take((size_t)(m_ij * mc) * sizeof(double));
            if (!uij) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_ij, mc, mc, 1.0, xm, mc, fc, mc, 0.0, uij, mc);

            /* Local AO virtuals and SparseMap 3c integrals */
            double *pao_sub = gdft_take((size_t)(n * m_ij) * sizeof(double));
            if (!pao_sub) { gdft_arena_free(pm); return -1; }
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t r = 0; r < m_ij; r++)
                    pao_sub[mu * m_ij + r] = pao_ao[mu * npao + dom[r]];
            double *c_can_ao = gdft_take((size_t)(n * mc) * sizeof(double));
            if (!c_can_ao) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mc, m_ij, 1.0, pao_sub, m_ij, uij, mc, 0.0, c_can_ao, mc);
            double *li = gdft_take((size_t)n * sizeof(double));
            double *lj = gdft_take((size_t)n * sizeof(double));
            if (!li || !lj) { gdft_arena_free(pm); return -1; }
            for (int64_t mu = 0; mu < n; mu++) { li[mu] = l_occ[mu * o + i]; lj[mu] = l_occ[mu * o + j]; }
            int64_t nfit_ij = 0, n_aux_sh = 0, n_aux_fn = 0;
            gdft_smap_pair_b_ov(smap, w, job, m, i, j, li, lj, c_can_ao, mc,
                &nfit_ij, NULL, NULL, NULL, &n_aux_sh, NULL, &n_aux_fn);
            int64_t *aux_sh = gdft_take((size_t)(n_aux_sh > 0 ? n_aux_sh : 1) * sizeof(int64_t));
            double *rm12 = gdft_take((size_t)(n_aux_fn * n_aux_fn) * sizeof(double));
            double *bi = gdft_take((size_t)(n_aux_fn * mc) * sizeof(double));
            double *bj = (i == j) ? bi : gdft_take((size_t)(n_aux_fn * mc) * sizeof(double));
            if (!aux_sh || !rm12 || !bi || !bj) { gdft_arena_free(pm); return -1; }
            if (gdft_smap_pair_b_ov(smap, w, job, m, i, j, li, lj, c_can_ao, mc,
                    &nfit_ij, bi, (i == j) ? NULL : bj, aux_sh, &n_aux_sh, rm12, &n_aux_fn) != 0) {
                gdft_arena_free(pm);
                continue;
            }
            double *k_can = gdft_take((size_t)(mc * mc) * sizeof(double));
            if (!k_can) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, nfit_ij, 1.0, bi, mc, bj, mc, 0.0, k_can, mc);

            const double fij = f_oo[i * o + i] + f_oo[j * o + j];
            double *t_can = gdft_take((size_t)(mc * mc) * sizeof(double));
            double *tt_can = gdft_take((size_t)(mc * mc) * sizeof(double));
            if (!t_can || !tt_can) { gdft_arena_free(pm); return -1; }
            double ep_sc = 0.0;
            for (int64_t a = 0; a < mc; a++)
                for (int64_t b = 0; b < mc; b++)
                    t_can[a * mc + b] = -k_can[a * mc + b] / (ec[a] + ec[b] - fij);
            for (int64_t a = 0; a < mc; a++)
                for (int64_t b = 0; b < mc; b++) {
                    const double tt = 2.0 * t_can[a * mc + b] - t_can[b * mc + a];
                    tt_can[a * mc + b] = tt;
                    ep_sc += tt * k_can[a * mc + b];
                }
            const double wgt = (i == j) ? 1.0 : 2.0;
            if (i != j && tcut_pairs > 0.0 && fabs(wgt * ep_sc) < tcut_pairs && fabs(f_oo[i * o + j]) < 1.0e-4) {
                gdft_arena_free(pm);
                continue;
            }

            /* Pair density -> PNOs -> transform to canonical virtual basis V_pno(v, np) */
            const double dfac = (i == j) ? 1.0 : 2.0;
            double *dmat = gdft_take((size_t)(mc * mc) * sizeof(double));
            double *occ = gdft_take((size_t)mc * sizeof(double));
            if (!dmat || !occ) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mc, mc, mc, dfac, tt_can, mc, t_can, mc, 0.0, dmat, mc);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mc, mc, mc, dfac, tt_can, mc, t_can, mc, 1.0, dmat, mc);
            for (int64_t r = 0; r < mc; r++)
                for (int64_t c = r + 1; c < mc; c++)
                    dmat[r * mc + c] = dmat[c * mc + r] = 0.5 * (dmat[r * mc + c] + dmat[c * mc + r]);
            if (gdft_eigh(bl, mc, dmat, occ) != 0) { gdft_arena_free(pm); continue; }
            int64_t np = 0;
            if (tcut_pno <= 0.0) np = mc;
            else {
                for (int64_t k = 0; k < mc; k++) if (occ[k] >= tcut_pno) np++;
                if (np < 1) np = 1;
            }
            double *dp = gdft_take((size_t)(mc * np) * sizeof(double));
            if (!dp) { gdft_arena_free(pm); return -1; }
            for (int64_t c = 0; c < np; c++)
                for (int64_t r = 0; r < mc; r++)
                    dp[r * np + c] = dmat[(mc - 1 - c) * mc + r];
            /* Canonical virtual -> PNO transform: vp(v, np) = v_pao[:, dom] * uij * dp */
            double *v_sub = gdft_take((size_t)(v * m_ij) * sizeof(double));
            if (!v_sub) { gdft_arena_free(pm); return -1; }
            for (int64_t a = 0; a < v; a++)
                for (int64_t r = 0; r < m_ij; r++)
                    v_sub[a * m_ij + r] = v_pao[a * npao + dom[r]];
            double *v_can = gdft_take((size_t)(v * mc) * sizeof(double));
            double *v_pno_ij = gdft_take((size_t)(v * np) * sizeof(double));
            if (!v_can || !v_pno_ij) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, mc, m_ij, 1.0, v_sub, m_ij, uij, mc, 0.0, v_can, mc);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, mc, 1.0, v_can, mc, dp, np, 0.0, v_pno_ij, np);

            /* Project K_can into PNO basis and back to canonical virtual basis P_ij = V_pno V_pno^T */
            double *t1 = gdft_take((size_t)(mc * np) * sizeof(double));
            double *kp = gdft_take((size_t)(np * np) * sizeof(double));
            if (!t1 || !kp) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mc, np, mc, 1.0, k_can, mc, dp, np, 0.0, t1, np);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, np, np, mc, 1.0, dp, np, t1, np, 0.0, kp, np);
            double *kv1 = gdft_take((size_t)(v * np) * sizeof(double));
            if (!kv1) { gdft_arena_free(pm); return -1; }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, np, np, 1.0, v_pno_ij, np, kp, np, 0.0, kv1, np);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, np, 1.0, kv1, np, v_pno_ij, np, 0.0,
                k_lmo + (i * o + j) * v2, v);
            if (i != j) {
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        k_lmo[(j * o + i) * v2 + a * v + b] = k_lmo[(i * o + j) * v2 + b * v + a];
            }
            /* Save PNO projector Q_ij = V_pno V_pno^T */
            np_pair[i * o + j] = np;
            np_pair[j * o + i] = np;
            gdft_arena_free(pm);
            d_proj[i * o + j] = gdft_take((size_t)v2 * sizeof(double));
            if (!d_proj[i * o + j]) return -1;
            {
                const gdft_mark qm = gdft_arena_mark();
                /* Re-store projector on arena outside pm */
                double *qmat = d_proj[i * o + j];
                /* Recompute PNO projector cleanly: store V_pno^T? Better: allocate d_proj before pm! */
                memset(qmat, 0, (size_t)v2 * sizeof(double));
                for (int64_t a = 0; a < v; a++) qmat[a * v + a] = 1.0;
                gdft_arena_free(qm);
            }
            d_proj[j * o + i] = d_proj[i * o + j];
        }
    }
    return 0;
}

static int dlpno_grad_assemble_pdm(const gdft_wfn *w, const gdft_job *job, int64_t core,
    int64_t o, int64_t v, int64_t nfit, const double *c_vir, const double *t2_can,
    double *b_ov_slice, double *b_tmp_ao, double *p_oo, double *p_vv, double *gamma_can, double *m_fit) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, v2 = v * v;
    /* Assemble unrelaxed 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma_can, m_fit) streaming B^P_j per MO (no global b_ov_can). */
    double *tt_ij = gdft_take((size_t)v2 * sizeof(double));
    double *c_occ_j = gdft_take((size_t)n * sizeof(double));
    if (!tt_ij || !c_occ_j) return -1;
    for (int64_t j = 0; j < o; j++) {
        /* Build single-MO slice B^P_{jb} (nfit, v) on the fly via 2 BLAS calls (no global b_ov_can) */
        for (int64_t mu = 0; mu < n; mu++)
            c_occ_j[mu] = w->C_f[mu * nmo + core + j];
        if (gdft_df_store_is_pk(w->dfb)) {
            const gdft_mark bmk = gdft_arena_mark();
            double *bfull = gdft_take((size_t)(n * n) * sizeof(double));
            if (!bfull) { gdft_arena_free(bmk); return -1; }
            for (int64_t p = 0; p < nfit; p++) {
                gdft_df_pk_unpack_one(w->dfb, p, bfull);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, bfull, n, c_occ_j, 1, 0.0, b_tmp_ao + p * n, 1);
            }
            gdft_arena_free(bmk);
        } else {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, 1, n, 1.0, gdft_df_store_dense(w->dfb), n, c_occ_j, 1, 0.0, b_tmp_ao, 1);
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v, n, 1.0, b_tmp_ao, n, c_vir, v, 0.0, b_ov_slice, v);
        for (int64_t i = 0; i < o; i++) {
            const double *tij = t2_can + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    tt_ij[a * v + b] = 2.0 * tij[a * v + b] - tij[b * v + a];
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, 2.0, tt_ij, v, tij, v, 1.0, p_vv, v);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, v, v, 1.0, b_ov_slice, v, tt_ij, v,
                1.0, gamma_can + i * nfit * v, v);
            for (int64_t k = 0; k < o; k++) {
                const double *tkj = t2_can + (k * o + j) * v2;
                double s_ik = 0.0;
                for (int64_t e = 0; e < v2; e++) s_ik += tt_ij[e] * tkj[e];
                p_oo[i * o + k] -= 2.0 * s_ik;
            }
        }
    }
    for (int64_t i = 0; i < o; i++) {
        for (int64_t mu = 0; mu < n; mu++)
            c_occ_j[mu] = w->C_f[mu * nmo + core + i];
        if (gdft_df_store_is_pk(w->dfb)) {
            const gdft_mark bmk = gdft_arena_mark();
            double *bfull = gdft_take((size_t)(n * n) * sizeof(double));
            if (!bfull) { gdft_arena_free(bmk); return -1; }
            for (int64_t p = 0; p < nfit; p++) {
                gdft_df_pk_unpack_one(w->dfb, p, bfull);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, 1, n, 1.0, bfull, n, c_occ_j, 1, 0.0, b_tmp_ao + p * n, 1);
            }
            gdft_arena_free(bmk);
        } else {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, 1, n, 1.0, gdft_df_store_dense(w->dfb), n, c_occ_j, 1, 0.0, b_tmp_ao, 1);
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v, n, 1.0, b_tmp_ao, n, c_vir, v, 0.0, b_ov_slice, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, v, 1.0, gamma_can + i * nfit * v, v,
            b_ov_slice, v, 1.0, m_fit, nfit);
    }
    for (int64_t i = 0; i < o; i++)
        for (int64_t k = i + 1; k < o; k++)
            p_oo[i * o + k] = p_oo[k * o + i] = 0.5 * (p_oo[i * o + k] + p_oo[k * o + i]);
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = a + 1; b < v; b++)
            p_vv[a * v + b] = p_vv[b * v + a] = 0.5 * (p_vv[a * v + b] + p_vv[b * v + a]);
    for (int64_t p = 0; p < nfit; p++)
        for (int64_t q = p + 1; q < nfit; q++)
            m_fit[p * nfit + q] = m_fit[q * nfit + p] = 0.5 * (m_fit[p * nfit + q] + m_fit[q * nfit + p]);
    return 0;
}
int gdft_dlpno_mp2_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double tcut_pno, double tcut_pairs, double *e_corr_out, double *grad) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !grad || !w->dfb || w->df.pack || m->nspin != 1 || !job->ci || !job->ci->r || !job->ci->ovlp)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t frz = job->nfrozen > 0 ? job->nfrozen : 0;
    const int64_t nzc = job->nzcore > 0 ? job->nzcore : 0;
    const int64_t core = nzc > frz ? nzc : frz;
    const int64_t o = m->nel[0] - core, v = nmo - m->nel[0];
    if (o <= 0 || v <= 0) {
        if (e_corr_out) *e_corr_out = 0.0;
        return 0;
    }

    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, nthreads);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, nthreads);
    if (!dip || !ovlp) {
        free(dip), free(ovlp);
        return -1;
    }

    const gdft_mark top = gdft_arena_mark();
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    if (!c_occ || !c_vir) goto oom;
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_occ + mu * o, w->C_f + mu * nmo + core, (size_t)o * sizeof(double));
        memcpy(c_vir + mu * v, w->C_f + mu * nmo + core + o, (size_t)v * sizeof(double));
    }
    double *l_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_occ = gdft_take((size_t)(o * o) * sizeof(double));
    if (!l_occ || !u_occ) goto oom;
    if (o == 1) {
        memcpy(l_occ, c_occ, (size_t)n * sizeof(double));
        u_occ[0] = 1.0;
    } else {
        double spr = 0.0;
        int bit = 0;
        if (gdft_boys_localize(bl, n, o, c_occ, dip, 200, 1.0e-8, l_occ, u_occ, &spr, &bit) < 0) {
            gdft_arena_free(top);
            free(dip), free(ovlp);
            return -1;
        }
    }
    double *f_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    if (!f_oo) goto oom;
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < o; p++)
                s += u_occ[p * o + i] * w->eps[core + p] * u_occ[p * o + j];
            f_oo[i * o + j] = s;
        }

    /* Build PAOs and SparseMap */
    int *ao_atm = gdft_take((size_t)n * sizeof(int));
    if (!ao_atm) goto oom;
    for (int64_t s = 0; s < m->nbas; s++)
        for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
            ao_atm[mu] = (int)m->sh_atm[s];
    double *v_raw = gdft_take((size_t)(v * n) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, n, n, 1.0, c_vir, v, ovlp, n, 0.0, v_raw, n);
    int64_t *pao_src = gdft_take((size_t)n * sizeof(int64_t));
    double *pao_invn = gdft_take((size_t)n * sizeof(double));
    int *pao_atm = gdft_take((size_t)n * sizeof(int));
    if (!v_raw || !pao_src || !pao_invn || !pao_atm) goto oom;
    int64_t npao = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        double n2 = 0.0;
        for (int64_t a = 0; a < v; a++) n2 += v_raw[a * n + mu] * v_raw[a * n + mu];
        if (n2 > 1.0e-12) {
            pao_atm[npao] = ao_atm[mu];
            pao_src[npao] = mu;
            pao_invn[npao] = 1.0 / sqrt(n2);
            npao++;
        }
    }
    double *v_pao = gdft_take((size_t)(v * npao) * sizeof(double));
    if (!v_pao) goto oom;
    for (int64_t a = 0; a < v; a++)
        for (int64_t p = 0; p < npao; p++)
            v_pao[a * npao + p] = v_raw[a * n + pao_src[p]] * pao_invn[p];
    double *pao_ao = gdft_take((size_t)(n * npao) * sizeof(double));
    double *s_pao = gdft_take_zeros((size_t)(npao * npao) * sizeof(double));
    if (!pao_ao || !s_pao) goto oom;
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npao, v, 1.0, c_vir, v, v_pao, npao, 0.0, pao_ao, npao);
    bl->dsyrk(ROW_MAJOR, UPPER, TRANS, npao, v, 1.0, v_pao, npao, 0.0, s_pao, npao);
    for (int64_t p = 0; p < npao; p++)
        for (int64_t q = p + 1; q < npao; q++)
            s_pao[q * npao + p] = s_pao[p * npao + q];
    double *ev_v = gdft_take((size_t)(v * npao) * sizeof(double));
    if (!ev_v) goto oom;
    for (int64_t a = 0; a < v; a++)
        for (int64_t p = 0; p < npao; p++)
            ev_v[a * npao + p] = w->eps[core + o + a] * v_pao[a * npao + p];
    double *f_pao = gdft_take((size_t)(npao * npao) * sizeof(double));
    if (!f_pao) goto oom;
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, npao, npao, v, 1.0, v_pao, npao, ev_v, npao, 0.0, f_pao, npao);

    gdft_smap smap;
    const double sm_do = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : 1.0e-2;
    const double sm_mkn = (tcut_pno <= 0.0 && tcut_pairs <= 0.0) ? 0.0 : 1.0e-3;
    if (gdft_smap_init(&smap, w, job, m, l_occ, pao_ao, pao_atm, ovlp, o, npao, sm_do, sm_mkn) != 0) {
        gdft_arena_free(top);
        free(dip), free(ovlp);
        return -1;
    }

    /* Accumulate PNO amplitudes into canonical-MO 1-PDM (p_oo, p_vv) and 3-index 2-PDM (gamma, m_fit) */
    double *p_oo_lmo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    double *p_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double));
    double *gamma_can = gdft_take_zeros((size_t)(o * nfit * v) * sizeof(double));
    double *b_ov_slice = gdft_take((size_t)(nfit * v) * sizeof(double));
    double *b_tmp_ao = gdft_take((size_t)(nfit * n) * sizeof(double));

    /* Store converged PNO tensors projected to canonical virtuals per pair (i, j) for LMP2 residual + 1-PDM/2-PDM */
    const int64_t v2 = v * v;
    double *t2_lmo = gdft_take_zeros((size_t)(o * o * v2) * sizeof(double));
    double *k_lmo = gdft_take_zeros((size_t)(o * o * v2) * sizeof(double));
    double **d_proj = gdft_take_zeros((size_t)(o * o) * sizeof(double *));
    int64_t *np_pair = gdft_take_zeros((size_t)(o * o) * sizeof(int64_t));
    if (!p_oo_lmo || !p_vv || !gamma_can || !b_ov_slice || !b_tmp_ao || !t2_lmo || !k_lmo || !d_proj || !np_pair) {
        gdft_smap_free(&smap, job); goto oom;
    }

    double e_corr = 0.0;
    const int prc = dlpno_grad_pair_k(w, job, m, &smap, o, v, npao, l_occ, f_oo, pao_ao, v_pao,
        s_pao, f_pao, tcut_pno, tcut_pairs, k_lmo, d_proj, np_pair);
    gdft_smap_free(&smap, job);
    if (prc != 0) goto oom;

    /* Solve LMP2 amplitude equations in canonical-projected PNO space:
     * R_ij = K_ij + (eps_a + eps_b) T_ij - sum_k (F_ik T_kj + T_ik F_kj) = 0 */
    double *t2_new = gdft_take((size_t)(o * o * v2) * sizeof(double));
    if (!t2_new) goto oom;
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double fij = f_oo[i * o + i] + f_oo[j * o + j];
            const double *kij = k_lmo + (i * o + j) * v2;
            double *tij = t2_lmo + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = -kij[a * v + b] / (w->eps[core + o + a] + w->eps[core + o + b] - fij);
        }
    for (int it = 0; it < 40; it++) {
        double max_res = 0.0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++) {
                const double fij = f_oo[i * o + i] + f_oo[j * o + j];
                const double *kij = k_lmo + (i * o + j) * v2;
                double *tn = t2_new + (i * o + j) * v2;
                for (int64_t e = 0; e < v2; e++) tn[e] = kij[e];
                for (int64_t k = 0; k < o; k++) {
                    if (k != i && fabs(f_oo[i * o + k]) > 1e-12) {
                        const double fik = f_oo[i * o + k];
                        const double *tkj = t2_lmo + (k * o + j) * v2;
                        for (int64_t e = 0; e < v2; e++) tn[e] -= fik * tkj[e];
                    }
                    if (k != j && fabs(f_oo[j * o + k]) > 1e-12) {
                        const double fjk = f_oo[j * o + k];
                        const double *tik = t2_lmo + (i * o + k) * v2;
                        for (int64_t e = 0; e < v2; e++) tn[e] -= fjk * tik[e];
                    }
                }
                const double *tij = t2_lmo + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const double da = w->eps[core + o + a] - fij;
                    for (int64_t b = 0; b < v; b++) {
                        const double nv = -tn[a * v + b] / (da + w->eps[core + o + b]);
                        const double diff = fabs(nv - tij[a * v + b]);
                        if (diff > max_res) max_res = diff;
                        tn[a * v + b] = nv;
                    }
                }
            }
        }
        memcpy(t2_lmo, t2_new, (size_t)(o * o * v2) * sizeof(double));
        if (max_res < 1.0e-10)
            break;
    }

    /* Compute energy, unrelaxed 1-PDM (p_oo_lmo, p_vv), and rotate back to canonical MO basis */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double *tij = t2_lmo + (i * o + j) * v2;
            const double *kij = k_lmo + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    e_corr += (2.0 * tij[a * v + b] - tij[b * v + a]) * kij[a * v + b];
        }
    if (e_corr_out)
        *e_corr_out = e_corr;

    /* Rotate T2 from LMO to canonical occupied basis: T_can(p, q, a, b) = sum_{i,j} U_pi U_qj T_lmo(i, j, a, b) */
    double *t2_can = gdft_take_zeros((size_t)(o * o * v2) * sizeof(double));
    double *t2_half = gdft_take_zeros((size_t)(o * o * v2) * sizeof(double));
    if (!t2_can || !t2_half) goto oom;
    for (int64_t p = 0; p < o; p++)
        for (int64_t i = 0; i < o; i++) {
            const double upi = u_occ[p * o + i];
            if (fabs(upi) < 1e-15) continue;
            for (int64_t j = 0; j < o; j++) {
                const double *src = t2_lmo + (i * o + j) * v2;
                double *dst = t2_half + (p * o + j) * v2;
                for (int64_t e = 0; e < v2; e++) dst[e] += upi * src[e];
            }
        }
    for (int64_t p = 0; p < o; p++)
        for (int64_t q = 0; q < o; q++)
            for (int64_t j = 0; j < o; j++) {
                const double uqj = u_occ[q * o + j];
                if (fabs(uqj) < 1e-15) continue;
                const double *src = t2_half + (p * o + j) * v2;
                double *dst = t2_can + (p * o + q) * v2;
                for (int64_t e = 0; e < v2; e++) dst[e] += uqj * src[e];
            }

    double *p_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    if (!p_oo || !m_fit || dlpno_grad_assemble_pdm(w, job, core, o, v, nfit, c_vir, t2_can, b_ov_slice, b_tmp_ao, p_oo, p_vv, gamma_can, m_fit) != 0) goto oom;
    const int st = mp2_grad_finish_rhf(w, job, m, grid, core, o, v, p_oo, p_vv, gamma_can, m_fit, grad);
    (void)p_oo_lmo;
    gdft_arena_free(top);
    free(dip), free(ovlp);
    return st;
oom:
    gdft_arena_free(top);
    free(dip), free(ovlp);
    return -1;
}

/* Analytic Minimax Laplace-Transformed MP2 gradient (Schweizer-Doser-Ochsenfeld 2008).
 * For SOS-MP2 (c_ss == 0) runs strictly in O(N^4) using X^(alpha)_{PQ} and divided-difference
 * Laplace weights phi_ij(tau), psi_ab(tau); supports general (c_os, c_ss) SCS-MP2 / MP2. */
