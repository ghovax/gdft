#include "gdft_linalg.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../mp2/priv.h"

typedef int (*posthf_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static void posthf_metric_grad_stream(int64_t fn, int64_t w2, const int64_t *offs, int64_t norb,
    int64_t nsh, int64_t n, int64_t naux, const double *metric, double *rows,
    const int *atm, int natm, const int *bas, const double *env, int nthreads) {
    int64_t max_sh = 1;
    for (int64_t s = norb; s < nsh; s++) {
        const int64_t ns = offs[s + 1] - offs[s];
        if (ns > max_sh) max_sh = ns;
    }
    const int nth = nthreads > 1 ? nthreads : 1;
    const posthf_intg_fn cfn = (posthf_intg_fn)fn;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && nsh - norb >= 2)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *blk = gdft_take((size_t)(3 * max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(w2 > 0 ? w2 : 1) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t i = norb; i < nsh; i++) {
            const int64_t ni = offs[i + 1] - offs[i], i0 = offs[i] - n;
            memset(rows + 3 * i0, 0, (size_t)(3 * ni) * sizeof(double));
            if (!blk || !work) continue;
            for (int64_t j = norb; j < nsh; j++) {
                const int64_t nj = offs[j + 1] - offs[j], j0 = offs[j] - n;
                double m_max = 0.0;
                for (int64_t a = 0; a < ni; a++) {
                    const double *mrow = metric + (i0 + a) * naux + j0;
                    for (int64_t b = 0; b < nj; b++) {
                        const double av = fabs(mrow[b]);
                        if (av > m_max) m_max = av;
                    }
                }
                if (m_max <= 1.0e-15) continue;
                int shs[2] = { (int)i, (int)j };
                if (!cfn(blk, NULL, shs, (int *)atm, natm, (int *)bas, (int)nsh, (double *)env, NULL, work))
                    continue;
                for (int c = 0; c < 3; c++)
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++)
                            rows[3 * (i0 + a) + c] += blk[(c * nj + b) * ni + a] * metric[(i0 + a) * naux + (j0 + b)];
            }
        }
        gdft_arena_free(tm);
    }
}

int gdft_df_grad_2e_raw(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const double *wts_fit,
    const double *m_fit, double scale_m, double *grad) {
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const gdft_dfit *d = &w->df;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nn = n * n, nfit = d->nfit, naux = d->mf.naux;
    const int64_t norb = m->nbas, nax = d->nsh - norb;
    double *wts = naux == nfit ? (double *)wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
    double *schw = malloc((size_t)(norb * norb) * sizeof(double));
    double *orb = calloc((size_t)(3 * norb), sizeof(double)), *aux = calloc((size_t)(3 * nax), sizeof(double));
    double *coeff_zero = calloc((size_t)naux, sizeof(double));
    double *metric = calloc((size_t)(naux * naux), sizeof(double));
    double *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int bad = !wts || !schw || !orb || !aux || !coeff_zero || !metric || !rows;
    if (!bad) {
        if (!d->mf.low)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, d->mf.rm12, nfit, wts_fit, nn, 0.0, wts, nn);
        else {
            if (wts != wts_fit)
                memcpy(wts, wts_fit, (size_t)(naux * nn) * sizeof(double));
            gdft_metfac_rx(bl, &d->mf, nn, wts, nthreads);
        }
        mp2_metric_to_aux(bl, &d->mf, m_fit, scale_m, metric, nthreads);
        for (int64_t e = 0; e < norb * norb; e++)
            schw[e] = (double)w->schwarz[e];
        void *opt = NULL;
        ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w1 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
        if (opt && w1 > 0 && w2 > 0) {
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w1, d->offs, ao_sh, aux_sh, wts, coeff_zero, w->D_f, n,
                schw, _MP2_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
            ci->opt_del(&opt);
            posthf_metric_grad_stream(ci->iperi2c, w2, d->offs, norb, d->nsh, n, naux, metric, rows,
                (int *)m->atm, m->natm, d->bas, d->env, nthreads);
            for (int64_t s = 0; s < d->nsh; s++) {
                const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
                for (int k = 0; k < 3; k++) {
                    if (s < norb) {
                        grad[3 * a + k] -= 2.0 * (double)orb[3 * s + k];
                        continue;
                    }
                    double tot = -(double)aux[3 * (s - norb) + k];
                    for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                        tot += rows[3 * p + k];
                    grad[3 * a + k] += tot;
                }
            }
        } else {
            if (opt)
                ci->opt_del(&opt);
            bad = 1;
        }
    }
    if (wts != wts_fit)
        gdft_big_free(wts);
    free(schw), free(orb), free(aux), free(coeff_zero), free(metric), free(rows);
    return bad ? -1 : 0;
}

/* General DF post-HF analytic gradient from restricted MO active-space 1-PDM (p_oo, p_vv, optional p_ov)
 * and 4-index 2-PDM gamma_mo (nact^4) normalized so E_2e_corr = 0.5 * sum_{pqrs} gamma_mo[p,q,r,s] (pq|rs). */
int gdft_posthf_grad_from_rdm(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core, int64_t oo,
    int64_t vv, const double *p_oo, const double *p_vv, const double *p_ov, const double *gamma_mo, double *grad) {
    if (!w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit, nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    if (nact <= 0)
        return 0;

    double *b_act = gdft_big_alloc((size_t)(nfit * na2) * sizeof(double));
    double *g_act = gdft_big_alloc((size_t)(nfit * na2) * sizeof(double));
    double *b_full = gdft_big_alloc((size_t)(nfit * nmo * nact) * sizeof(double));
    double *m_fit = calloc((size_t)(nfit * nfit), sizeof(double));
    double *y_pq = calloc((size_t)(nmo * nact), sizeof(double));
    double *p_oo_full = calloc((size_t)(O * O + 1), sizeof(double));
    double *p_unrel = calloc((size_t)nn, sizeof(double)), *v_unrel = calloc((size_t)nn, sizeof(double));
    double *p_tot = calloc((size_t)nn, sizeof(double)), *v_tot = calloc((size_t)nn, sizeof(double));
    double *rhs = calloc((size_t)(dim + 1), sizeof(double)), *z_sol = calloc((size_t)(dim + 1), sizeof(double));
    double *w_mo = calloc((size_t)(nmo * nmo), sizeof(double)), *w_ao = calloc((size_t)nn, sizeof(double));
    double *part = calloc((size_t)(3 * m->natm), sizeof(double));
    int status = !b_act || !g_act || !b_full || !m_fit || !y_pq || !p_oo_full || !p_unrel || !v_unrel || !p_tot
        || !v_tot || !rhs || !z_sol || !w_mo || !w_ao || !part;

    if (!status) {
        gdft_df_bpq(bl, nfit, n, nmo, core, nact, w->dfb, w->C_f, b_act);
        /* b_full[P, p, q] for p in [0, nmo), q in [core, core+nact) */
        const gdft_mark am = gdft_arena_mark();
        double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
        double *tmp = gdft_take((size_t)(nmo * n) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(c_act + mu * nact, w->C_f + mu * nmo + core, (size_t)nact * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, w->C_f, nmo, w->dfb + P * nn, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nact, n, 1.0, tmp, n, c_act, nact, 0.0,
                b_full + P * nmo * nact, nact);
        }
        gdft_arena_free(am);

        /* g_act[P, pq] = 0.25 * sum_{rs} b_act[P, rs] * gamma_mo[rs, pq] so E_2e = 2 * sum g_act * b_act */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, na2, na2, 0.25, b_act, na2, gamma_mo, na2, 0.0, g_act, na2);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 1.0, g_act, na2, b_act, na2, 0.0, m_fit, nfit);
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = P + 1; Q < nfit; Q++) {
                const double avg = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
                m_fit[P * nfit + Q] = avg, m_fit[Q * nfit + P] = avg;
            }
        /* y_pq[p, q] = 2 * sum_{P, r} b_full[P, p, r] * g_act[P, q, r] (for p in [0, nmo), q in [0, nact)) */
        for (int64_t P = 0; P < nfit; P++)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 2.0, b_full + P * nmo * nact, nact,
                g_act + P * na2, nact, 1.0, y_pq, nact);

        /* Core-active p_oo and Z-vector RHS */
        for (int64_t m_idx = 0; m_idx < core; m_idx++) {
            const double em = (double)w->eps[m_idx];
            for (int64_t a = 0; a < vv; a++)
                rhs[m_idx * vv + a] = 0.5 * y_pq[m_idx * nact + oo + a];
            for (int64_t i = 0; i < oo; i++) {
                const double val = y_pq[m_idx * nact + i] / (2.0 * ((double)w->eps[core + i] - em));
                p_oo_full[m_idx * O + (core + i)] = val;
                p_oo_full[(core + i) * O + m_idx] = val;
            }
        }
        for (int64_t i = 0; i < oo; i++) {
            for (int64_t j = 0; j < oo; j++)
                p_oo_full[(core + i) * O + (core + j)] = p_oo[i * oo + j];
            for (int64_t a = 0; a < vv; a++) {
                const double lia = y_pq[(O + a) * nact + i] - y_pq[(core + i) * nact + oo + a];
                rhs[(core + i) * vv + a] = -0.5 * lia;
            }
        }

        /* Backtransform p_unrel (p_oo_full + p_vv + optional p_ov) */
        const gdft_mark am2 = gdft_arena_mark();
        double *co = gdft_take((size_t)(n * O) * sizeof(double)), *cv = gdft_take((size_t)(n * vv + 1) * sizeof(double));
        double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double)), *ov_ao = gdft_take((size_t)nn * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            memcpy(co + mu * O, w->C_f + mu * nmo, (size_t)O * sizeof(double));
            memcpy(cv + mu * vv, w->C_f + mu * nmo + O, (size_t)vv * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, O, 1.0, co, O, p_oo_full, O, 0.0, tmo, O);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, tmo, O, co, O, 0.0, p_unrel, n);
        if (vv > 0) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, vv, 1.0, cv, vv, p_vv, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 1.0, p_unrel, n);
            if (p_ov) {
                double *cao = gdft_take((size_t)(n * oo) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++)
                    memcpy(cao + mu * oo, w->C_f + mu * nmo + core, (size_t)oo * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, oo, 1.0, cao, oo, p_ov, vv, 0.0, tmo, vv);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        p_unrel[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
        }
        status = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_unrel, NULL, &v_unrel);
        if (!status && O > 0 && vv > 0) {
            double *gov = gdft_take((size_t)(O * vv) * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_unrel, n, 0.0, tmo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, vv, n, 1.0, tmo, n, cv, vv, 0.0, gov, vv);
            for (int64_t e = 0; e < O * vv; e++)
                rhs[e] -= gov[e];
        }
        if (!status && dim > 0)
            status = gdft_cphf_zvec(w, job, m, NULL, rhs, z_sol);
        if (!status) {
            memcpy(p_tot, p_unrel, (size_t)nn * sizeof(double));
            if (O > 0 && vv > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, O, 1.0, co, O, z_sol, vv, 0.0, tmo, vv);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        p_tot[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
            }
            status = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_tot, NULL, &v_tot);
        }
        if (!status) {
            double *goo = gdft_take((size_t)(O * O) * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_tot, n, 0.0, tmo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, O, n, 1.0, tmo, n, co, O, 0.0, goo, O);
            for (int64_t i = 0; i < O; i++)
                for (int64_t j = 0; j < O; j++) {
                    double yij = 0.0;
                    if (j >= core)
                        yij += y_pq[i * nact + (j - core)];
                    if (i >= core)
                        yij += y_pq[j * nact + (i - core)];
                    w_mo[i * nmo + j] = 0.25 * yij + (goo[i * O + j] + goo[j * O + i])
                        + 0.5 * (double)(w->eps[i] + w->eps[j]) * p_oo_full[i * O + j];
                }
            for (int64_t a = 0; a < vv; a++)
                for (int64_t b = 0; b < vv; b++) {
                    const double yab = y_pq[(O + a) * nact + oo + b] + y_pq[(O + b) * nact + oo + a];
                    w_mo[(O + a) * nmo + (O + b)] = 0.25 * yab
                        + 0.5 * (double)(w->eps[O + a] + w->eps[O + b]) * p_vv[a * vv + b];
                }
            for (int64_t i = 0; i < O; i++)
                for (int64_t a = 0; a < vv; a++) {
                    const double yia = i >= core ? y_pq[(O + a) * nact + (i - core)] : y_pq[i * nact + oo + a];
                    const double pov = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0;
                    const double wia = 0.5 * yia + (double)w->eps[i] * z_sol[i * vv + a]
                        + 0.5 * (double)(w->eps[i] + w->eps[O + a]) * pov;
                    w_mo[i * nmo + (O + a)] = wia;
                    w_mo[(O + a) * nmo + i] = wia;
                }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C_f, nmo, w_mo, nmo, 0.0, tmo, nmo);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmo, nmo, w->C_f, nmo, 0.0, w_ao, n);
        }
        gdft_arena_free(am2);
    }

    if (!status)
        status = gdft_grad_1e(job, m, p_tot, w_ao, nthreads, part);
    if (!status) {
        /* 2e gradient: transform g_act (with 2*(ao + ao^T)) to wts_fit, plus HF-exchange cross term via mp2_grad_2e */
        double *g_ov_dummy = calloc((size_t)(oo * nfit * vv + 1), sizeof(double));
        /* Use mp2_grad_2e by passing g_act? Wait: mp2_grad_2e expects gamma[o, nfit, v] (ov only).
         * For general pqrs, build wts_fit directly from g_act + Coulomb + HF exchange! */
        double *wts_fit = gdft_big_alloc((size_t)(nfit * nn) * sizeof(double));
        if (!wts_fit || !g_ov_dummy)
            status = -1;
        else {
            const gdft_mark am3 = gdft_arena_mark();
            double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
            double *gn = gdft_take((size_t)(nact * n) * sizeof(double));
            double *ao = gdft_take((size_t)nn * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(c_act + mu * nact, w->C_f + mu * nmo + core, (size_t)nact * sizeof(double));
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nact, n, nact, 1.0, g_act + P * na2, nact, c_act, nact, 0.0, gn, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, nact, 1.0, c_act, nact, gn, n, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] = 2.0 * (ao[a * n + b] + ao[b * n + a]);
            }
            /* Add HF Coulomb (c_corr * D_HF + c_scf * p_tot) and HF exchange (-1.0 * K cross term) */
            double *d_in = gdft_take((size_t)(2 * nn) * sizeof(double));
            double *c_out = gdft_take((size_t)(2 * w->df.mf.naux) * sizeof(double));
            for (int64_t e = 0; e < nn; e++)
                d_in[e] = (double)p_tot[e], d_in[nn + e] = w->D[e];
            gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, d_in, 2, c_out, NULL, nthreads);
            const int64_t naux = w->df.mf.naux;
            double *wts = naux == nfit ? wts_fit : gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
            if (!wts)
                status = -1;
            else {
                /* Add exchange cross-term: -2 * C_o^T B^P p_tot C_o to m_fit and -1.0 * sym(C_o (B^P C_o)^T p_tot) to wts_fit? */
                /* Actually, build exchange in fit space BEFORE metfac_rx! */
                double *co_f = gdft_take((size_t)(n * O) * sizeof(double));
                double *xk = gdft_big_alloc((size_t)(nfit * n * O) * sizeof(double));
                double *yk = gdft_big_alloc((size_t)(nfit * n * O) * sizeof(double));
                if (co_f && xk && yk && O > 0) {
                    for (int64_t mu = 0; mu < n; mu++)
                        memcpy(co_f + mu * O, w->C_f + mu * nmo, (size_t)O * sizeof(double));
                    for (int64_t P = 0; P < nfit; P++) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, w->dfb + P * nn, n, co_f, O, 0.0, xk + P * n * O, O);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, p_tot, n, xk + P * n * O, O, 0.0, yk + P * n * O, O);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, yk + P * n * O, O, co_f, O, 0.0, ao, n);
                        double *dst = wts_fit + P * nn;
                        for (int64_t a = 0; a < n; a++)
                            for (int64_t b = 0; b < n; b++)
                                dst[a * n + b] -= (ao[a * n + b] + ao[b * n + a]);
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -0.5, xk, n * O, yk, n * O, 1.0, m_fit, nfit);
                }
                gdft_big_free(xk), gdft_big_free(yk);
                if (!w->df.mf.low)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, w->df.mf.rm12, nfit, wts_fit, nn, 0.0, wts, nn);
                else {
                    if (wts != wts_fit)
                        memcpy(wts, wts_fit, (size_t)(naux * nn) * sizeof(double));
                    gdft_metfac_rx(bl, &w->df.mf, nn, wts, nthreads);
                }
                for (int64_t P = 0; P < naux; P++) {
                    const double cm = (double)c_out[P], cs = (double)c_out[naux + P];
                    double *dst = wts + P * nn;
                    for (int64_t e = 0; e < nn; e++)
                        dst[e] += cm * w->D_f[e] + cs * p_tot[e];
                }
                /* Now run 3c + 2c gradient with pre-transformed wts and metric (including c_out * c_scf^T) */
                double *metric = calloc((size_t)(naux * naux), sizeof(double));
                double *schw = malloc((size_t)(m->nbas * m->nbas) * sizeof(double));
                double *orb = calloc((size_t)(3 * m->nbas), sizeof(double));
                double *aux = calloc((size_t)(3 * (w->df.nsh - m->nbas)), sizeof(double));
                double *cz = calloc((size_t)naux, sizeof(double));
                double *rows = malloc((size_t)(3 * naux) * sizeof(double));
                if (!metric || !schw || !orb || !aux || !cz || !rows)
                    status = -1;
                else {
                    mp2_metric_to_aux(bl, &w->df.mf, m_fit, 4.0, metric, nthreads);
                    for (int64_t e = 0; e < m->nbas * m->nbas; e++)
                        schw[e] = (double)w->schwarz[e];
                    for (int64_t P = 0; P < naux; P++)
                        for (int64_t Q = 0; Q < naux; Q++)
                            metric[P * naux + Q] += c_out[P] * c_out[naux + Q] + c_out[naux + P] * c_out[Q];
                    void *opt = NULL;
                    job->ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
                    const int64_t w1 = gdft_query_work(job->ci->iperi3c, 3, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
                    const int64_t w2 = gdft_query_work(job->ci->iperi2c, 2, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
                    const int64_t ao_sh[2] = { 0, m->nbas }, aux_sh[2] = { m->nbas, w->df.nsh };
                    gdft_3c_grad(job->ci->iperi3c, (int64_t)opt, w1, w->df.offs, ao_sh, aux_sh, wts, cz, w->D_f, n,
                        schw, _MP2_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env, nthreads);
                    job->ci->opt_del(&opt);
                    posthf_metric_grad_stream(job->ci->iperi2c, w2, w->df.offs, m->nbas, w->df.nsh, n, naux, metric, rows,
                        (int *)m->atm, m->natm, w->df.bas, w->df.env, nthreads);
                    for (int64_t s = 0; s < w->df.nsh; s++) {
                        const int a = w->df.bas[s * BAS_SLOTS + ATOM_OF];
                        for (int k = 0; k < 3; k++) {
                            if (s < m->nbas) {
                                part[3 * a + k] -= 2.0 * orb[3 * s + k];
                                continue;
                            }
                            double tot = -(double)aux[3 * (s - m->nbas) + k];
                            for (int64_t p = w->df.offs[s] - n; p < w->df.offs[s + 1] - n; p++)
                                tot += rows[3 * p + k];
                            part[3 * a + k] += (double)tot;
                        }
                    }
                }
                free(metric), free(schw), free(orb), free(aux), free(cz), free(rows);
            }
            if (wts != wts_fit)
                gdft_big_free(wts);
            gdft_arena_free(am3);
        }
        gdft_big_free(wts_fit), free(g_ov_dummy);
    }

    if (!status)
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += (double)part[i];

    gdft_big_free(b_act), gdft_big_free(g_act), gdft_big_free(b_full);
    free(m_fit), free(y_pq), free(p_oo_full), free(p_unrel), free(v_unrel), free(p_tot), free(v_tot);
    free(rhs), free(z_sol), free(w_mo), free(w_ao), free(part);
    return status;
}

int gdft_pno_trunc_wfn(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t n_occ_tot, int64_t core, double tcut_pno, gdft_wfn *w_out, int64_t *n_pno_kept_out) {
    if (!w || !job || !m || !w_out || !w->C || !w->eps)
        return -1;
    *w_out = *w;
    const int64_t n = w->n, nmo = w->nmo;
    const int64_t v = nmo - n_occ_tot;
    const int64_t o = n_occ_tot - core;
    if (n_pno_kept_out) *n_pno_kept_out = v > 0 ? v : 0;
    if (v <= 1 || o <= 0 || !w->dfb || w->df.pack || w->df.nfit <= 0 || tcut_pno <= 0.0)
        return 0;

    const gdft_blas *bl = job->bl;
    const int64_t nfit = w->df.nfit, nn = n * n;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    /* Transform B_ov(nfit, o, v) using current MOs */
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * o * v) * sizeof(double));
    double *d_pno = gdft_take_zeros((size_t)(v * v) * sizeof(double));
    if (!c_occ || !c_vir || !b_ov || !d_pno)
        return -1;

    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C[mu * nmo + core + i];
        for (int64_t a = 0; a < v; a++)
            c_vir[mu * v + a] = w->C[mu * nmo + n_occ_tot + a];
    }

    const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nth > 1)
        bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit >= 4)
#endif
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *tmp = gdft_take((size_t)(n * o) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t P = 0; P < nfit; P++) {
            if (!tmp) continue;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, w->dfb + P * nn, n, c_occ, o, 0.0, tmp, o);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, tmp, o, c_vir, v, 0.0, b_ov + P * (o * v), v);
        }
        gdft_arena_free(tmk);
    }

    /* Accumulate total external MP2 pair natural orbital density D_vv = sum_{i<=j} w_ij (tt^T t + t^T tt) */
    const int64_t npair = o * (o + 1) / 2;
    double *d_thr = gdft_take_zeros((size_t)nth * (size_t)(v * v) * sizeof(double));
    if (!d_thr) {
        if (bl->set_threads && saved_bl > 0) bl->set_threads(saved_bl);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && npair >= 4)
#endif
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double *d_loc = d_thr + (size_t)tid * (size_t)(v * v);
        const gdft_mark tmk = gdft_arena_mark();
        double *bi = gdft_take((size_t)(nfit * v) * sizeof(double));
        double *bj = gdft_take((size_t)(nfit * v) * sizeof(double));
        double *kij = gdft_take((size_t)(v * v) * sizeof(double));
        double *tij = gdft_take((size_t)(v * v) * sizeof(double));
        double *ttij = gdft_take((size_t)(v * v) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t p = 0; p < npair; p++) {
            if (!bi || !bj || !kij || !tij || !ttij) continue;
            int64_t i = 0, rem = p;
            while (rem >= o - i) { rem -= (o - i); i++; }
            const int64_t j = i + rem;
            for (int64_t P = 0; P < nfit; P++) {
                memcpy(bi + P * v, b_ov + (P * o + i) * v, (size_t)v * sizeof(double));
                if (i != j)
                    memcpy(bj + P * v, b_ov + (P * o + j) * v, (size_t)v * sizeof(double));
            }
            const double *b2 = (i == j) ? bi : bj;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, nfit, 1.0, bi, v, b2, v, 0.0, kij, v);
            const double eij = w->eps[core + i] + w->eps[core + j];
            for (int64_t a = 0; a < v; a++) {
                const double ea = w->eps[n_occ_tot + a];
                for (int64_t b = 0; b < v; b++) {
                    const double den = eij - ea - w->eps[n_occ_tot + b];
                    tij[a * v + b] = (fabs(den) > 1e-12) ? (kij[a * v + b] / den) : 0.0;
                }
            }
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    ttij[a * v + b] = 2.0 * tij[a * v + b] - tij[b * v + a];
            const double sc = (i == j) ? 1.0 : 2.0;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, sc, ttij, v, tij, v, 1.0, d_loc, v);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, sc, tij, v, ttij, v, 1.0, d_loc, v);
        }
        gdft_arena_free(tmk);
    }
    if (bl->set_threads && saved_bl > 0)
        bl->set_threads(saved_bl);

    for (int t = 0; t < nth; t++) {
        const double *dl = d_thr + (size_t)t * (size_t)(v * v);
        for (int64_t e = 0; e < v * v; e++)
            d_pno[e] += dl[e];
    }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = a + 1; b < v; b++)
            d_pno[a * v + b] = d_pno[b * v + a] = 0.5 * (d_pno[a * v + b] + d_pno[b * v + a]);

    double *occ_pno = gdft_take((size_t)v * sizeof(double));
    if (!occ_pno || gdft_eigh(bl, v, d_pno, occ_pno) != 0)
        return 0;

    int64_t n_keep = 0;
    for (int64_t k = 0; k < v; k++)
        if (occ_pno[k] >= tcut_pno)
            n_keep++;
    const int64_t min_keep = o < v ? o : v;
    if (n_keep < min_keep)
        n_keep = min_keep;
    if (n_keep >= v) {
        if (n_pno_kept_out) *n_pno_kept_out = v;
        return 0;
    }

    /* Extract top n_keep eigenvectors U_keep (v x n_keep) and canonicalize F_vv in PNO basis */
    double *u_keep = gdft_take((size_t)(v * n_keep) * sizeof(double));
    double *fu = gdft_take((size_t)(v * n_keep) * sizeof(double));
    double *f_pno = gdft_take((size_t)(n_keep * n_keep) * sizeof(double));
    double *e_pno = gdft_take((size_t)n_keep * sizeof(double));
    double *u_can = gdft_take((size_t)(v * n_keep) * sizeof(double));
    double *c_vir_pno = gdft_take((size_t)(n * n_keep) * sizeof(double));
    const int64_t nmo_new = n_occ_tot + n_keep;
    double *c_new = gdft_take((size_t)(n * nmo_new) * sizeof(double));
    double *eps_new = gdft_take((size_t)nmo_new * sizeof(double));
    if (!u_keep || !fu || !f_pno || !e_pno || !u_can || !c_vir_pno || !c_new || !eps_new)
        return -1;

    for (int64_t k = 0; k < n_keep; k++) {
        const int64_t src = v - 1 - k;
        for (int64_t a = 0; a < v; a++) {
            const double val = d_pno[src * v + a];
            u_keep[a * n_keep + k] = val;
            fu[a * n_keep + k] = w->eps[n_occ_tot + a] * val;
        }
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_keep, n_keep, v, 1.0, u_keep, n_keep, fu, n_keep, 0.0, f_pno, n_keep);
    for (int64_t p = 0; p < n_keep; p++)
        for (int64_t q = p + 1; q < n_keep; q++)
            f_pno[p * n_keep + q] = f_pno[q * n_keep + p] = 0.5 * (f_pno[p * n_keep + q] + f_pno[q * n_keep + p]);
    if (gdft_eigh(bl, n_keep, f_pno, e_pno) != 0)
        return 0;
    /* u_can (v x n_keep) = u_keep * f_pno^T */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, n_keep, n_keep, 1.0, u_keep, n_keep, f_pno, n_keep, 0.0, u_can, n_keep);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_keep, v, 1.0, c_vir, v, u_can, n_keep, 0.0, c_vir_pno, n_keep);

    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_new + mu * nmo_new, w->C + mu * nmo, (size_t)n_occ_tot * sizeof(double));
        memcpy(c_new + mu * nmo_new + n_occ_tot, c_vir_pno + mu * n_keep, (size_t)n_keep * sizeof(double));
    }
    memcpy(eps_new, w->eps, (size_t)n_occ_tot * sizeof(double));
    memcpy(eps_new + n_occ_tot, e_pno, (size_t)n_keep * sizeof(double));

    w_out->nmo = nmo_new;
    w_out->C = c_new;
    w_out->C_f = c_new;
    w_out->eps = eps_new;
    if (n_pno_kept_out) *n_pno_kept_out = n_keep;
    return 0;
}
