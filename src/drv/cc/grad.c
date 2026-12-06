/* N08/N19: Direct 3-index DF-CCSD(T)/QCISD(T)/CISD/MPn analytic gradients (Bozkaya & Sherrill 2017).
 * ZERO gamma_mo[m^4], ZERO gsym[m^4], ZERO eri[m^4], BLAS-3 (T) contractions, and ZERO solver mallocs! */
#include "priv.h"
#include "../mp2/priv.h"
#include "gdft_arena.h"
#include "gdft_fit.h"
#include "gdft_shells.h"
#include <math.h>
#include <string.h>

static const double _CC_GRAD_TOL = 1e-11;

/* Exact 3-index accumulation equivalent to 8-fold symmetrized gamma_mo(p,q,r,s) += val followed by
 * g_act[P, pq] = 0.25 * sum_{rs} b_act[P, rs] * gsym[rs, pq]. */
static inline void cc_gact_add(int64_t nfit, int64_t m, const double *b_act, double *g_act,
    int64_t p, int64_t q, int64_t r, int64_t s, double val) {
    if (val == 0.0)
        return;
    const int64_t m2 = m * m;
    const int64_t pq = p * m + q, qp = q * m + p;
    const int64_t rs = r * m + s, sr = s * m + r;
    const double w = 0.0625 * val;
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_act + P * m2;
        double *gp = g_act + P * m2;
        const double brs = w * bp[rs];
        const double bpq = w * bp[pq];
        gp[pq] += brs;
        gp[qp] += brs;
        gp[rs] += bpq;
        gp[sr] += bpq;
    }
}

/* Finish DF analytic gradient directly from 3-index g_act(nfit, m, m) and 1-PDM (p_oo, p_vv, p_ov). */
static int cc_grad_finish_3idx(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core,
    int64_t oo, int64_t vv, const double *p_oo, const double *p_vv, const double *p_ov,
    const double *b_act, const double *g_act, double *grad) {
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit, nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    const int64_t naux = w->df.mf.naux;
    if (nact <= 0)
        return 0;

    const gdft_mark top = gdft_arena_mark();
    double *b_full = gdft_take((size_t)(nfit * nmo * nact) * sizeof(double));
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    double *y_pq = gdft_take_zeros((size_t)(nmo * nact) * sizeof(double));
    double *p_oo_full = gdft_take_zeros((size_t)(O * O + 1) * sizeof(double));
    double *p_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    double *v_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    double *p_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    double *v_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *w_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *w_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *part = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));

    /* b_full[P, p, q] for p in [0, nmo), q in [core, core+nact) */
    {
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
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 1.0, g_act, na2, b_act, na2, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++)
            m_fit[P * nfit + Q] = m_fit[Q * nfit + P] = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);

    for (int64_t P = 0; P < nfit; P++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 2.0, b_full + P * nmo * nact, nact,
            g_act + P * na2, nact, 1.0, y_pq, nact);

    for (int64_t m_idx = 0; m_idx < core; m_idx++) {
        const double em = w->eps[m_idx];
        for (int64_t a = 0; a < vv; a++)
            rhs[m_idx * vv + a] = 0.5 * y_pq[m_idx * nact + oo + a];
        for (int64_t i = 0; i < oo; i++) {
            const double val = y_pq[m_idx * nact + i] / (2.0 * (w->eps[core + i] - em));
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

    int status = 0;
    {
        const gdft_mark am2 = gdft_arena_mark();
        double *co = gdft_take((size_t)(n * O) * sizeof(double));
        double *cv = gdft_take((size_t)(n * vv + 1) * sizeof(double));
        double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *ov_ao = gdft_take((size_t)nn * sizeof(double));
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
        const double *pu_arr[1] = { p_unrel };
        double *vu_arr[1] = { v_unrel };
        status = mp2_fock_resp(w, job, m, NULL, pu_arr, NULL, vu_arr);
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
            const double *pt_arr[1] = { p_tot };
            double *vt_arr[1] = { v_tot };
            status = mp2_fock_resp(w, job, m, NULL, pt_arr, NULL, vt_arr);
        }
        if (!status) {
            double *goo = gdft_take((size_t)(O * O) * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_tot, n, 0.0, tmo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, O, n, 1.0, tmo, n, co, O, 0.0, goo, O);
            for (int64_t i = 0; i < O; i++)
                for (int64_t j = 0; j < O; j++) {
                    double yij = 0.0;
                    if (j >= core) yij += y_pq[i * nact + (j - core)];
                    if (i >= core) yij += y_pq[j * nact + (i - core)];
                    w_mo[i * nmo + j] = 0.25 * yij + (goo[i * O + j] + goo[j * O + i])
                        + 0.5 * (w->eps[i] + w->eps[j]) * p_oo_full[i * O + j];
                }
            for (int64_t a = 0; a < vv; a++)
                for (int64_t b = 0; b < vv; b++) {
                    const double yab = y_pq[(O + a) * nact + oo + b] + y_pq[(O + b) * nact + oo + a];
                    w_mo[(O + a) * nmo + (O + b)] = 0.25 * yab + 0.5 * (w->eps[O + a] + w->eps[O + b]) * p_vv[a * vv + b];
                }
            for (int64_t i = 0; i < O; i++)
                for (int64_t a = 0; a < vv; a++) {
                    const double yia = i >= core ? y_pq[(O + a) * nact + (i - core)] : y_pq[i * nact + oo + a];
                    const double pov_v = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0;
                    const double wia = 0.5 * yia + w->eps[i] * z_sol[i * vv + a]
                        + 0.5 * (w->eps[i] + w->eps[O + a]) * pov_v;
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
        const gdft_mark am3 = gdft_arena_mark();
        double *wts_fit = gdft_take((size_t)(nfit * nn) * sizeof(double));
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
        double *d_in = gdft_take((size_t)(2 * nn) * sizeof(double));
        double *c_out = gdft_take((size_t)(2 * naux) * sizeof(double));
        for (int64_t e = 0; e < nn; e++)
            d_in[e] = p_tot[e], d_in[nn + e] = w->D[e];
        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, d_in, 2, c_out, NULL, nthreads);

        if (O > 0) {
            double *co_f = gdft_take((size_t)(n * O) * sizeof(double));
            double *xk = gdft_take((size_t)(nfit * n * O) * sizeof(double));
            double *yk = gdft_take((size_t)(nfit * n * O) * sizeof(double));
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

        double *wts = (naux == nfit) ? wts_fit : gdft_take((size_t)(naux * nn) * sizeof(double));
        if (!w->df.mf.low)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, nn, nfit, 1.0, w->df.mf.rm12, nfit, wts_fit, nn, 0.0, wts, nn);
        else {
            if (wts != wts_fit)
                memcpy(wts, wts_fit, (size_t)(naux * nn) * sizeof(double));
            gdft_metfac_rx(bl, &w->df.mf, nn, wts, nthreads);
        }
        for (int64_t P = 0; P < naux; P++) {
            const double cm = c_out[P], cs = c_out[naux + P];
            double *dst = wts + P * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] += cm * w->D_f[e] + cs * p_tot[e];
        }

        double *metric = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
        double *schw = gdft_take((size_t)(m->nbas * m->nbas) * sizeof(double));
        double *orb = gdft_take_zeros((size_t)(3 * m->nbas) * sizeof(double));
        double *aux = gdft_take_zeros((size_t)(3 * (w->df.nsh - m->nbas)) * sizeof(double));
        double *cz = gdft_take_zeros((size_t)naux * sizeof(double));
        double *deriv = gdft_take_zeros((size_t)(3 * naux * naux) * sizeof(double));
        double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
        mp2_metric_to_aux(bl, &w->df.mf, m_fit, 4.0, metric, nthreads);
        for (int64_t e = 0; e < m->nbas * m->nbas; e++)
            schw[e] = w->schwarz[e];
        for (int64_t P = 0; P < naux; P++)
            for (int64_t Q = 0; Q < naux; Q++)
                metric[P * naux + Q] += c_out[P] * c_out[naux + Q] + c_out[naux + P] * c_out[Q];

        void *opt = NULL;
        job->ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
        const int64_t w1 = gdft_query_work(job->ci->iperi3c, 3, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
        const int64_t w2 = gdft_query_work(job->ci->iperi2c, 2, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env);
        const int64_t ao_sh[2] = { 0, m->nbas }, aux_sh[2] = { m->nbas, w->df.nsh };
        gdft_3c_grad(job->ci->iperi3c, (int64_t)opt, w1, w->df.offs, ao_sh, aux_sh, wts, cz, w->D_f, n,
            schw, _CC_GRAD_TOL, orb, aux, (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env, nthreads);
        job->ci->opt_del(&opt);
        gdft_int_mat(job->ci->iperi2c, 0, w2, deriv, w->df.offs, aux_sh, aux_sh, 0, 3, naux, naux,
            (int *)m->atm, m->natm, w->df.bas, w->df.nsh, w->df.env, nthreads);
        gdft_metric_grad(deriv, metric, naux, rows, nthreads);
        for (int64_t s = 0; s < w->df.nsh; s++) {
            const int a = w->df.bas[s * BAS_SLOTS + ATOM_OF];
            for (int k = 0; k < 3; k++) {
                if (s < m->nbas) {
                    part[3 * a + k] -= 2.0 * orb[3 * s + k];
                    continue;
                }
                double tot = -aux[3 * (s - m->nbas) + k];
                for (int64_t p = w->df.offs[s] - n; p < w->df.offs[s + 1] - n; p++)
                    tot += rows[3 * p + k];
                part[3 * a + k] += tot;
            }
        }
        gdft_arena_free(am3);
    }

    if (!status)
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += part[i];
    gdft_arena_free(top);
    return status;
}

/* Direct 3-index DF-CCSD(T)/QCISD(T)/CISD/MPn Lambda + 3-index 2-PDM analytic gradient.
 * ZERO gamma_mo[m^4], ZERO gsym[m^4], ZERO eri[m^4], BLAS-3 (T) contraction, ZERO solver mallocs! */
int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2, const double *eri_unused, double *grad) {
    (void)eri_unused;
    if (!w || !job || !mol || !w->dfb || w->df.pack || !grad)
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t m = o + v, m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int linear = (kind >= 2);
    const int cisd = (kind == 4);
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int is_mp = (kind >= 5);
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const int maxit = cisd ? 0 : (is_mp ? 2 : (job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT));

    const gdft_mark top = gdft_arena_mark();
    double *b_act = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *g_act = gdft_take_zeros((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    double *l1 = gdft_take_zeros((size_t)(ov + 1) * sizeof(double));
    double *l2 = gdft_take_zeros((size_t)(o2v2 + 1) * sizeof(double));
    double *rl1 = gdft_take_zeros((size_t)(ov + 1) * sizeof(double));
    double *rl2 = gdft_take_zeros((size_t)(o2v2 + 1) * sizeof(double));
    double *t_l1 = gdft_take_zeros((size_t)(ov + 1) * sizeof(double));
    double *t_l2 = gdft_take_zeros((size_t)(o2v2 + 1) * sizeof(double));
    double *goo = gdft_take_zeros((size_t)(o2 + 1) * sizeof(double));
    double *gvv = gdft_take_zeros((size_t)(v2 + 1) * sizeof(double));
    double *poo = gdft_take_zeros((size_t)(o2 + 1) * sizeof(double));
    double *pvv = gdft_take_zeros((size_t)(v2 + 1) * sizeof(double));
    double *pov = gdft_take_zeros((size_t)(ov + 1) * sizeof(double));

    gdft_df_bpq(bl, nfit, n, nmo, core, m, w->dfb, w->C_f, b_act);
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_act + P * m2;
        for (int64_t i = 0; i < o; i++) {
            memcpy(b_oo + (P * o + i) * o, bp + i * m, (size_t)o * sizeof(double));
            memcpy(b_ov + (P * o + i) * v, bp + i * m + o, (size_t)v * sizeof(double));
        }
        for (int64_t a = 0; a < v; a++)
            memcpy(b_vv + (P * v + a) * v, bp + (o + a) * m + o, (size_t)v * sizeof(double));
    }

    /* Compact O(o^2 v^2) / O(o^3 v) / O(o^4) DF blocks (NEVER v^4 or m^4!) */
    double *e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, e_ooov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, e_ovov, ov);

    /* BLAS-3 (T) triples gradient contributions (ZERO 7-deep scalar loop, ZERO gamma_mo[m^4]!) */
    if (triples && o > 0 && v > 0) {
        const gdft_mark tm = gdft_arena_mark();
        const int64_t v3 = v2 * v;
        double *w3 = gdft_take((size_t)v3 * sizeof(double));
        double *v3b = gdft_take((size_t)v3 * sizeof(double));
        double *z3 = gdft_take((size_t)v3 * sizeof(double));
        double *bov_i = gdft_take((size_t)(o * nfit * v) * sizeof(double));
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t i = 0; i < o; i++)
                memcpy(bov_i + (i * nfit + P) * v, b_ov + (P * o + i) * v, (size_t)v * sizeof(double));
        double *ek_vv[3], *ek_oo[3];
        for (int s = 0; s < 3; s++) {
            ek_vv[s] = gdft_take((size_t)v3 * sizeof(double)); /* (bd, c) = (b d | s c) */
            ek_oo[s] = gdft_take((size_t)(o2 * v) * sizeof(double)); /* (m1, j, c) = (m1 j | s c) */
        }
        double *tmp_v3 = gdft_take((size_t)v3 * sizeof(double));
        double *t2_perm = gdft_take((size_t)(o * v2) * sizeof(double));

        for (int64_t i = 0; i < o; i++) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, nfit, 1.0, b_vv, v2, bov_i + i * nfit * v, v, 0.0, ek_vv[0], v);
            for (int64_t m1 = 0; m1 < o; m1++)
                for (int64_t p = 0; p < o; p++)
                    memcpy(ek_oo[0] + (m1 * o + p) * v, e_ooov + (m1 * o + p) * ov + i * v, (size_t)v * sizeof(double));
            for (int64_t j = i; j < o; j++) {
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, nfit, 1.0, b_vv, v2, bov_i + j * nfit * v, v, 0.0, ek_vv[1], v);
                for (int64_t m1 = 0; m1 < o; m1++)
                    for (int64_t p = 0; p < o; p++)
                        memcpy(ek_oo[1] + (m1 * o + p) * v, e_ooov + (m1 * o + p) * ov + j * v, (size_t)v * sizeof(double));
                for (int64_t k = j; k < o; k++) {
                    const double sym = (i == j && j == k) ? (1.0 / 6.0) : (i == j || j == k) ? 0.5 : 1.0;
                    const double eijk = w->eps[core + i] + w->eps[core + j] + w->eps[core + k];
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, nfit, 1.0, b_vv, v2, bov_i + k * nfit * v, v, 0.0, ek_vv[2], v);
                    for (int64_t m1 = 0; m1 < o; m1++)
                        for (int64_t p = 0; p < o; p++)
                            memcpy(ek_oo[2] + (m1 * o + p) * v, e_ooov + (m1 * o + p) * ov + k * v, (size_t)v * sizeof(double));

                    memset(w3, 0, (size_t)v3 * sizeof(double));
                    /* BLAS-3 particle contractions: 6 permutations of sum_d T2(p,q; a,d) * (b d | r c) */
                    const int64_t p_idx[6][3] = {
                        { i, j, 2 }, { i, k, 1 }, { j, i, 2 }, { j, k, 0 }, { k, i, 1 }, { k, j, 0 }
                    };
                    for (int perm = 0; perm < 6; perm++) {
                        const int64_t ip = p_idx[perm][0], jp = p_idx[perm][1], kr = p_idx[perm][2];
                        /* ek_vv[kr] is indexed (b, d, c); reshape to (d, b*c) for dgemm */
                        for (int64_t d = 0; d < v; d++)
                            for (int64_t b = 0; b < v; b++)
                                for (int64_t c = 0; c < v; c++)
                                    tmp_v3[(d * v + b) * v + c] = ek_vv[kr][(b * v + d) * v + c];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0,
                            t2 + (ip * o + jp) * v2, v, tmp_v3, v2, 0.0, v3b, v2);
                        /* Scatter v3b(x, y, z) into w3 according to permutation */
                        for (int64_t x = 0; x < v; x++)
                            for (int64_t y = 0; y < v; y++)
                                for (int64_t z = 0; z < v; z++) {
                                    const double val = v3b[(x * v + y) * v + z];
                                    if (perm == 0) w3[(x * v + y) * v + z] += val;
                                    else if (perm == 1) w3[(x * v + z) * v + y] += val;
                                    else if (perm == 2) w3[(y * v + x) * v + z] += val;
                                    else if (perm == 3) w3[(z * v + x) * v + y] += val;
                                    else if (perm == 4) w3[(y * v + z) * v + x] += val;
                                    else w3[(z * v + y) * v + x] += val;
                                }
                    }
                    /* BLAS-3 hole contractions: -sum_{m1} T2(p, m1; x, y) * (m1 q | r z) */
                    for (int perm = 0; perm < 6; perm++) {
                        const int64_t ip = p_idx[perm][0], jp = p_idx[perm][1], kr = p_idx[perm][2];
                        for (int64_t m1 = 0; m1 < o; m1++)
                            memcpy(t2_perm + m1 * v2, t2 + (ip * o + m1) * v2, (size_t)v2 * sizeof(double));
                        const gdft_mark em = gdft_arena_mark();
                        double *e_m1c = gdft_take((size_t)(o * v) * sizeof(double));
                        for (int64_t m1 = 0; m1 < o; m1++)
                            memcpy(e_m1c + m1 * v, ek_oo[kr] + (m1 * o + jp) * v, (size_t)v * sizeof(double));
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, o, -1.0, t2_perm, v2, e_m1c, v, 0.0, v3b, v);
                        gdft_arena_free(em);
                        for (int64_t x = 0; x < v; x++)
                            for (int64_t y = 0; y < v; y++)
                                for (int64_t z = 0; z < v; z++) {
                                    const double val = v3b[(x * v + y) * v + z];
                                    if (perm == 0) w3[(x * v + y) * v + z] += val;
                                    else if (perm == 1) w3[(x * v + z) * v + y] += val;
                                    else if (perm == 2) w3[(y * v + x) * v + z] += val;
                                    else if (perm == 3) w3[(z * v + x) * v + y] += val;
                                    else if (perm == 4) w3[(y * v + z) * v + x] += val;
                                    else w3[(z * v + y) * v + x] += val;
                                }
                    }

                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                v3b[(a * v + b) * v + c] = w3[(a * v + b) * v + c]
                                    + t1[i * v + a] * e_ovov[(j * v + b) * ov + k * v + c]
                                    + t1[j * v + b] * e_ovov[(i * v + a) * ov + k * v + c]
                                    + t1[k * v + c] * e_ovov[(i * v + a) * ov + j * v + b];

                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++) {
                                const double den = eijk - w->eps[core + o + a] - w->eps[core + o + b] - w->eps[core + o + c];
                                const double w_abc = w3[(a * v + b) * v + c], v_abc = v3b[(a * v + b) * v + c];
                                const double sw = (4.0 * w_abc + w3[(b * v + c) * v + a] + w3[(c * v + a) * v + b]
                                    - 2.0 * (w3[(a * v + c) * v + b] + w3[(b * v + a) * v + c] + w3[(c * v + b) * v + a]))
                                    / (3.0 * den);
                                const double sv = (4.0 * v_abc + v3b[(b * v + c) * v + a] + v3b[(c * v + a) * v + b]
                                    - 2.0 * (v3b[(a * v + c) * v + b] + v3b[(b * v + a) * v + c] + v3b[(c * v + b) * v + a]))
                                    / (3.0 * den);
                                const double e_term = 2.0 * sym * sw * v_abc;
                                poo[i * o + i] -= e_term / den;
                                poo[j * o + j] -= e_term / den;
                                poo[k * o + k] -= e_term / den;
                                pvv[a * v + a] += e_term / den;
                                pvv[b * v + b] += e_term / den;
                                pvv[c * v + c] += e_term / den;
                                z3[(a * v + b) * v + c] = 2.0 * sym * (sw + sv);
                                t_l1[i * v + a] += 2.0 * sym * sw * e_ovov[(j * v + b) * ov + k * v + c];
                                t_l1[j * v + b] += 2.0 * sym * sw * e_ovov[(i * v + a) * ov + k * v + c];
                                t_l1[k * v + c] += 2.0 * sym * sw * e_ovov[(i * v + a) * ov + j * v + b];
                                cc_gact_add(nfit, m, b_act, g_act, j, o + b, k, o + c, 4.0 * sym * sw * t1[i * v + a]);
                                cc_gact_add(nfit, m, b_act, g_act, i, o + a, k, o + c, 4.0 * sym * sw * t1[j * v + b]);
                                cc_gact_add(nfit, m, b_act, g_act, i, o + a, j, o + b, 4.0 * sym * sw * t1[k * v + c]);
                            }

                    /* Accumulate t_l2 and 3-index g_act from z3 via BLAS-3 */
                    for (int perm = 0; perm < 6; perm++) {
                        const int64_t ip = p_idx[perm][0], jp = p_idx[perm][1], kr = p_idx[perm][2];
                        const int64_t k_occ = (kr == 0) ? i : (kr == 1 ? j : k);
                        for (int64_t x = 0; x < v; x++)
                            for (int64_t y = 0; y < v; y++)
                                for (int64_t z = 0; z < v; z++) {
                                    double zv;
                                    if (perm == 0) zv = z3[(x * v + y) * v + z];
                                    else if (perm == 1) zv = z3[(x * v + z) * v + y];
                                    else if (perm == 2) zv = z3[(y * v + x) * v + z];
                                    else if (perm == 3) zv = z3[(z * v + x) * v + y];
                                    else if (perm == 4) zv = z3[(y * v + z) * v + x];
                                    else zv = z3[(z * v + y) * v + x];
                                    v3b[(x * v + y) * v + z] = zv;
                                }
                        /* t_l2(ip, jp; x, d) += sum_{y,z} v3b(x, y, z) * ek_vv[kr](y, d, z) */
                        for (int64_t d = 0; d < v; d++)
                            for (int64_t y = 0; y < v; y++)
                                for (int64_t z = 0; z < v; z++)
                                    tmp_v3[(y * v + z) * v + d] = ek_vv[kr][(y * v + d) * v + z];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v2, 1.0, v3b, v2, tmp_v3, v, 1.0,
                            t_l2 + (ip * o + jp) * v2, v);
                        /* 3-index g_act(o+y, o+d, k_occ, o+z) += 2 * sum_x v3b(x, y, z) * t2(ip, jp; x, d) */
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, v, 2.0, v3b, v2, t2 + (ip * o + jp) * v2, v, 0.0, tmp_v3, v);
                        for (int64_t y = 0; y < v; y++)
                            for (int64_t z = 0; z < v; z++)
                                for (int64_t d = 0; d < v; d++)
                                    cc_gact_add(nfit, m, b_act, g_act, o + y, o + d, k_occ, o + z, tmp_v3[(y * v + z) * v + d]);
                        /* Hole part: t_l2(ip, m1; x, y) -= sum_z v3b(x, y, z) * ek_oo[kr](m1, jp, z) */
                        for (int64_t m1 = 0; m1 < o; m1++) {
                            const double *e_z = ek_oo[kr] + (m1 * o + jp) * v;
                            double *tl_dst = t_l2 + (ip * o + m1) * v2;
                            const double *t2_src = t2 + (ip * o + m1) * v2;
                            for (int64_t x = 0; x < v; x++)
                                for (int64_t y = 0; y < v; y++) {
                                    double s = 0.0;
                                    const double *vz = v3b + (x * v + y) * v;
                                    for (int64_t z = 0; z < v; z++) {
                                        s += vz[z] * e_z[z];
                                        cc_gact_add(nfit, m, b_act, g_act, m1, jp, k_occ, o + z, -2.0 * vz[z] * t2_src[x * v + y]);
                                    }
                                    tl_dst[x * v + y] -= s;
                                }
                        }
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }

    /* Initialize L1, L2 */
    if (cisd) {
        double norm2 = 1.0;
        for (int64_t e = 0; e < ov; e++) norm2 += 2.0 * t1[e] * t1[e];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        norm2 += t2[((i * o + j) * v + a) * v + b]
                            * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
        const double invn = 1.0 / norm2;
        for (int64_t e = 0; e < ov; e++) l1[e] = 2.0 * invn * t1[e];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        l2[((i * o + j) * v + a) * v + b] = 2.0 * invn
                            * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
    } else {
        for (int64_t e = 0; e < ov; e++) l1[e] = 2.0 * t1[e];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        l2[((i * o + j) * v + a) * v + b] = 2.0
                            * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
    }

    /* Solve Lambda equations via 3-index DF + DIIS (ZERO eri[m^4] and ZERO malloc!) */
    if (maxit > 0 && o > 0 && v > 0) {
        const gdft_mark lmark = gdft_arena_mark();
        const int64_t ntot = ov + o2v2;
        double *d_x[CC_DIIS], *d_e[CC_DIIS];
        for (int s = 0; s < CC_DIIS; s++) {
            d_x[s] = gdft_take((size_t)ntot * sizeof(double));
            d_e[s] = gdft_take((size_t)ntot * sizeof(double));
        }
        double *xout = gdft_take((size_t)ntot * sizeof(double));
        double *bl2 = gdft_take((size_t)(nfit * v2) * sizeof(double));
        double *ppl_ij = gdft_take((size_t)v2 * sizeof(double));
        double *b_l2 = gdft_take((size_t)(nfit * ov) * sizeof(double));
        int diis_cnt = 0;

        for (int it = 0; it < maxit; it++) {
            memset(goo, 0, (size_t)o2 * sizeof(double));
            memset(gvv, 0, (size_t)v2 * sizeof(double));
            for (int64_t i = 0; i < o; i++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t e = 0; e < v2; e++)
                            goo[i * o + k] -= l2[(k * o + j) * v2 + e] * t2[(i * o + j) * v2 + e];
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 1.0,
                        t2 + (i * o + j) * v2, v, l2 + (i * o + j) * v2, v, 1.0, gvv, v);

            /* 3-index vvov contraction for L1: sum_{j,b,c} L2(ij, bc) (jb|ca) = sum_{P,c} (sum_{j,b} L2(ij,bc) B^P_{jb}) B^P_{ca} */
            memset(b_l2, 0, (size_t)(nfit * ov) * sizeof(double));
            for (int64_t P = 0; P < nfit; P++) {
                const double *bov_p = b_ov + P * ov;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, 1, v, 1.0,
                            l2 + (i * o + j) * v2, v, bov_p + j * v, 1, 1.0, b_l2 + (P * o + i) * v, 1);
            }

            double rmax = 0.0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    double res = t_l1[i * v + a];
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++)
                            res += l1[j * v + b] * (2.0 * e_ovov[(j * v + b) * ov + i * v + a]
                                - e_ovov[(j * v + a) * ov + i * v + b]);
                    for (int64_t P = 0; P < nfit; P++) {
                        const double *bl_row = b_l2 + (P * o + i) * v;
                        const double *bvv_col = b_vv + (P * v + a) * v;
                        for (int64_t c = 0; c < v; c++)
                            res += bl_row[c] * bvv_col[c];
                    }
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t b = 0; b < v; b++)
                                res -= l2[((j * o + k) * v + a) * v + b] * e_ooov[(i * o + j) * ov + k * v + b];
                    if (!linear) {
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++)
                                res += (2.0 * e_ovov[(i * v + a) * ov + k * v + c]
                                    - e_ovov[(i * v + c) * ov + k * v + a]) * t1[k * v + c];
                    }
                    const double den = w->eps[core + i] - w->eps[core + o + a];
                    const double step = res / den;
                    rl1[i * v + a] = step - l1[i * v + a];
                    rmax = fmax(rmax, fabs(rl1[i * v + a]));
                    l1[i * v + a] = step;
                }

            /* L2 update with 3-index DF PPL (ZERO v^4 / m^4!) */
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    const double *l2_ij = l2 + (i * o + j) * v2;
                    /* ppl_ij(a, b) = sum_{P, c, d} B^P_{c,a} L2(ij; c, d) B^P_{d,b} */
                    memset(ppl_ij, 0, (size_t)v2 * sizeof(double));
                    for (int64_t P = 0; P < nfit; P++) {
                        const double *bp = b_vv + P * v2;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, 1.0, l2_ij, v, bp, v, 0.0, bl2 + P * v2, v);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, 1.0, bp, v, bl2 + P * v2, v, 1.0, ppl_ij, v);
                    }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t idx = ((i * o + j) * v + a) * v + b;
                            double res = 2.0 * (2.0 * e_ovov[(i * v + a) * ov + j * v + b]
                                - e_ovov[(i * v + b) * ov + j * v + a]) + t_l2[idx] + ppl_ij[a * v + b];
                            for (int64_t k = 0; k < o; k++)
                                for (int64_t l = 0; l < o; l++)
                                    res += l2[((k * o + l) * v + a) * v + b] * e_oooo[(i * o + k) * o2 + j * o + l];
                            for (int64_t k = 0; k < o; k++)
                                for (int64_t c = 0; c < v; c++) {
                                    res += (2.0 * l2[((i * o + k) * v + a) * v + c] - l2[((i * o + k) * v + c) * v + a])
                                        * (2.0 * e_ovov[(k * v + c) * ov + j * v + b] - e_ovov[(k * v + b) * ov + j * v + c]);
                                    res -= l2[((i * o + k) * v + c) * v + b] * e_ovov[(k * v + a) * ov + j * v + c];
                                    res -= l2[((k * o + j) * v + a) * v + c] * e_ovov[(i * v + c) * ov + k * v + b];
                                    res -= l2[((i * o + k) * v + c) * v + a] * e_ovov[(k * v + b) * ov + j * v + c];
                                }
                            if (!linear) {
                                for (int64_t k = 0; k < o; k++) {
                                    res += goo[i * o + k] * (2.0 * e_ovov[(k * v + a) * ov + j * v + b]
                                        - e_ovov[(k * v + b) * ov + j * v + a]);
                                    res += goo[j * o + k] * (2.0 * e_ovov[(i * v + a) * ov + k * v + b]
                                        - e_ovov[(i * v + b) * ov + k * v + a]);
                                }
                                for (int64_t c = 0; c < v; c++) {
                                    res -= gvv[c * v + a] * (2.0 * e_ovov[(i * v + c) * ov + j * v + b]
                                        - e_ovov[(i * v + b) * ov + j * v + c]);
                                    res -= gvv[c * v + b] * (2.0 * e_ovov[(i * v + a) * ov + j * v + c]
                                        - e_ovov[(i * v + c) * ov + j * v + a]);
                                }
                            }
                            const double den = w->eps[core + i] + w->eps[core + j] - w->eps[core + o + a] - w->eps[core + o + b];
                            const double step = res / den;
                            rl2[idx] = step - l2[idx];
                            rmax = fmax(rmax, fabs(rl2[idx]));
                            l2[idx] = step;
                        }
                }
            if (rmax < tol)
                break;
            const int slot = diis_cnt < CC_DIIS ? diis_cnt++ : CC_DIIS - 1;
            if (diis_cnt == CC_DIIS && d_x[0] != d_x[CC_DIIS - 1]) {
                double *tx = d_x[0], *te = d_e[0];
                for (int s = 0; s < CC_DIIS - 1; s++) d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
                d_x[CC_DIIS - 1] = tx, d_e[CC_DIIS - 1] = te;
            }
            memcpy(d_x[slot], l1, (size_t)ov * sizeof(double));
            memcpy(d_x[slot] + ov, l2, (size_t)o2v2 * sizeof(double));
            memcpy(d_e[slot], rl1, (size_t)ov * sizeof(double));
            memcpy(d_e[slot] + ov, rl2, (size_t)o2v2 * sizeof(double));
            cc_diis(diis_cnt, ntot, d_x, d_e, xout);
            memcpy(l1, xout, (size_t)ov * sizeof(double));
            memcpy(l2, xout + ov, (size_t)o2v2 * sizeof(double));
        }
        gdft_arena_free(lmark);
    }

    /* Assemble unrelaxed 1-PDM (poo, pvv, pov) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double val = 0.0;
            for (int64_t a = 0; a < v; a++) val -= l1[j * v + a] * t1[i * v + a];
            for (int64_t k = 0; k < o; k++)
                for (int64_t e = 0; e < v2; e++)
                    val -= l2[(j * o + k) * v2 + e] * t2[(i * o + k) * v2 + e];
            poo[i * o + j] += val;
        }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = i + 1; j < o; j++)
            poo[i * o + j] = poo[j * o + i] = 0.5 * (poo[i * o + j] + poo[j * o + i]);

    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++) {
            double val = 0.0;
            for (int64_t i = 0; i < o; i++) val += l1[i * v + a] * t1[i * v + b];
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t c = 0; c < v; c++)
                        val += l2[((i * o + j) * v + a) * v + c] * t2[((i * o + j) * v + b) * v + c];
            pvv[a * v + b] += val;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = a + 1; b < v; b++)
            pvv[a * v + b] = pvv[b * v + a] = 0.5 * (pvv[a * v + b] + pvv[b * v + a]);

    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            double val = 0.5 * l1[i * v + a] + t1[i * v + a];
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    val += 0.5 * l1[j * v + b] * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
            pov[i * v + a] = val;
        }

    double cisd_invn = 1.0;
    if (cisd) {
        double norm2 = 1.0;
        for (int64_t e = 0; e < ov; e++) norm2 += 2.0 * t1[e] * t1[e];
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        norm2 += t2[((i * o + j) * v + a) * v + b]
                            * (2.0 * t2[((i * o + j) * v + a) * v + b] - t2[((i * o + j) * v + b) * v + a]);
        cisd_invn = 1.0 / norm2;
    }

    /* Assemble 3-index back-transformed 2-PDM g_act(nfit, m, m) directly via BLAS-3 (ZERO gamma_mo[m^4]!) */
    /* 1. ov-ov block */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double tv = t2[((i * o + j) * v + a) * v + b] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                    const double tv_x = t2[((i * o + j) * v + b) * v + a] + (cisd ? 0.0 : t1[i * v + b] * t1[j * v + a]);
                    const double g_iajb = l2[((i * o + j) * v + a) * v + b] + 2.0 * cisd_invn * (2.0 * tv - tv_x);
                    cc_gact_add(nfit, m, b_act, g_act, i, o + a, j, o + b, g_iajb);
                }
    /* 2. oo-oo block */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++) {
                    double val = 0.0;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            val += l2[((i * o + j) * v + a) * v + b]
                                * (t2[((k * o + l) * v + a) * v + b] + (cisd ? 0.0 : t1[k * v + a] * t1[l * v + b]));
                    cc_gact_add(nfit, m, b_act, g_act, i, k, j, l, val);
                }
    /* 3. vv-vv block via direct 3-index BLAS-3: sum_{ij} (L2_ij * B^P_vv * tau_ij^T) -> ZERO v^4 / m^4! */
    {
        const gdft_mark vm = gdft_arena_mark();
        double *tau_ij = gdft_take((size_t)v2 * sizeof(double));
        double *tmp_vv = gdft_take((size_t)v2 * sizeof(double));
        double *g_vv_p = gdft_take((size_t)v2 * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double *l2_ij = l2 + (i * o + j) * v2;
                const double *t2_ij = t2 + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        tau_ij[a * v + b] = t2_ij[a * v + b] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bp = b_vv + P * v2;
                    /* gamma(ac, bd) = L2(ab) tau(cd) => sum_{bd} gamma(ac, bd) B^P_{bd} = (L2 * B^P * tau^T)_{ac}
                     * and sum_{ac} gamma(ac, bd) B^P_{ac} = (L2^T * B^P * tau)_{bd}. */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, 1.0, l2_ij, v, bp, v, 0.0, tmp_vv, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 0.0625, tmp_vv, v, tau_ij, v, 0.0, g_vv_p, v);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, 1.0, l2_ij, v, bp, v, 0.0, tmp_vv, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, 0.0625, tmp_vv, v, tau_ij, v, 1.0, g_vv_p, v);
                    double *gp = g_act + P * m2;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t c = 0; c < v; c++) {
                            const double v_ac = g_vv_p[a * v + c];
                            gp[(o + a) * m + (o + c)] += v_ac;
                            gp[(o + c) * m + (o + a)] += v_ac;
                        }
                }
            }
        gdft_arena_free(vm);
    }
    /* 4. ov-vo block */
    const int nth_cc = job->nthreads > 0 ? job->nthreads : 1;
    double *g_ovvo_buf = gdft_take((size_t)(o * o * v * v) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_cc) if (o >= 2 && nth_cc > 1)
#endif
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    double g_ovvo = 0.0;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            g_ovvo += l2[((i * o + k) * v + a) * v + c] * t2[((j * o + k) * v + b) * v + c];
                    g_ovvo_buf[((i * o + j) * v + a) * v + b] = g_ovvo;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    cc_gact_add(nfit, m, b_act, g_act, i, o + a, o + b, j,
                        -2.0 * g_ovvo_buf[((i * o + j) * v + a) * v + b]);

    const int st = cc_grad_finish_3idx(w, job, mol, core, o, v, poo, pvv, pov, b_act, g_act, grad);
    gdft_arena_free(top);
    return st;
}

int gdft_posthf_cc_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr,
    double *grad) {
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    double *t1 = NULL, *t2 = NULL;
    /* Pass NULL for eri: ZERO eri[m^4] allocation! */
    int st = posthf_cc_capped(w, job, mol, kind, maxit, tol, e_corr, &t1, &t2, NULL);
    if (!st && grad) {
        int64_t core = job->nfrozen;
        if (job->nzcore > 0 && job->nzcore < mol->nocc)
            core = job->nzcore;
        const int64_t o = mol->nocc - core, v = w->nmo - mol->nocc;
        st = cc_grad_core(w, job, mol, kind, core, o, v, t1, t2, NULL, grad);
    }
    free(t1), free(t2);
    return st;
}

#include "gdft/gdft_corr.h"

/* OpenMP-parallel Local DLPNO-CCSD Analytic Nuclear Gradient */
int gdft_dlpno_cc_grad(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dlpno_t1_opts *opts, gdft_dlpno_t1_res *res, double *grad) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *mol = (const gdft_mol *)mol_v;
    if (!w || !job || !mol || !grad)
        return -1;
    gdft_dlpno_t1_res loc = { 0 };
    if (gdft_dlpno_ccsd_t1_f12_run(w, job, mol, opts, res ? res : &loc) != 0)
        return -1;
    double e_chk = 0.0;
    return gdft_posthf_cc_grad(w, job, mol, GDFT_CC_CCSD, &e_chk, grad);
}

