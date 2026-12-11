/* Direct 3-index DF-CCSD(T)/QCISD(T)/CISD/MPn analytic gradients (Bozkaya & Sherrill 2017).
 * ZERO gamma_mo[m^4], ZERO gsym[m^4], ZERO eri[m^4], BLAS-3 (T) contractions, and ZERO solver mallocs! */
#include "priv.h"
#include "../../../include/gdft/gdft_parallel.h"
#include "../mp2/priv.h"
#include "gdft_arena.h"
#include "gdft_fit.h"
#include "gdft_shells.h"
#include <math.h>
#include <string.h>
#include <stdatomic.h>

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
typedef int (*cc_grad_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static void cc_metric_grad_stream(int64_t fn, int64_t w2, const int64_t *offs, int64_t norb,
    int64_t nsh, int64_t n, int64_t naux, const double *metric, double *rows,
    const int *atm, int natm, const int *bas, const double *env, int nthreads) {
    int64_t max_sh = 1;
    for (int64_t s = norb; s < nsh; s++) {
        const int64_t ns = offs[s + 1] - offs[s];
        if (ns > max_sh) max_sh = ns;
    }
    const int nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
    const cc_grad_intg_fn cfn = (cc_grad_intg_fn)fn;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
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

static int cc_grad_stream_ypq(const gdft_wfn *w, const gdft_blas *bl, int nth, int64_t core,
    int64_t nact, const double *g_act, double *y_pq) {
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit, na2 = nact * nact;
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const gdft_mark am = gdft_arena_mark();
    double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
    double *y_all = gdft_take_zeros((size_t)pthr * (size_t)(nmo * nact) * sizeof(double));
    if (!c_act || !y_all) { gdft_arena_free(am); return -1; }
    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_act + mu * nact, w->C_f + mu * nmo + core, (size_t)nact * sizeof(double));
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    const int is_pk = gdft_df_store_is_pk(w->dfb);
    _Atomic int fail = 0;
#pragma omp parallel num_threads(pthr)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *tmp = gdft_take((size_t)(nmo * n) * sizeof(double));
        double *bp_mo = gdft_take((size_t)(nmo * nact) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        double *yl = y_all + (size_t)gdft_tid() * (size_t)(nmo * nact);
        const int ok = (tmp != NULL && bp_mo != NULL && (!is_pk || bfull != NULL));
        if (!ok) atomic_store_explicit(&fail, 1, memory_order_relaxed);
#pragma omp for schedule(static)
        for (int64_t P = 0; P < nfit; P++) {
            if (!ok) continue;
            const double *bp = gdft_df_slice_ptr(w->dfb, P, n, bfull);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, w->C_f, nmo, bp, n, 0.0, tmp, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nact, n, 1.0, tmp, n, c_act, nact, 0.0, bp_mo, nact);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 16.0, bp_mo, nact, g_act + P * na2, nact, 1.0, yl, nact);
        }
        gdft_arena_free(tm);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    if (!fail) {
        for (int t = 0; t < pthr; t++) {
            const double *yl = y_all + (size_t)t * (size_t)(nmo * nact);
            for (int64_t e = 0; e < nmo * nact; e++) y_pq[e] += yl[e];
        }
    }
    gdft_arena_free(am);
    return fail ? -1 : 0;
}

static int cc_grad_finish_3c(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core,
    int64_t nact, int64_t O, const double *g_act, const double *p_tot, double *m_fit, double *part) {
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit, na2 = nact * nact;
    const int64_t naux = w->df.mf.naux;
    const int pthr = (nthreads > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nthreads : 1;
    const gdft_mark am3 = gdft_arena_mark();
    double *wts_fit = gdft_take((size_t)(nfit * nn) * sizeof(double));
    double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
    double *d_in = gdft_take((size_t)(2 * nn) * sizeof(double));
    double *c_out = gdft_take((size_t)(2 * naux) * sizeof(double));
    if (!wts_fit || !c_act || !d_in || !c_out) { gdft_arena_free(am3); return -1; }
    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_act + mu * nact, w->C_f + mu * nmo + core, (size_t)nact * sizeof(double));
    _Atomic int fail = 0;
    {
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
#pragma omp parallel num_threads(pthr)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *gn = gdft_take((size_t)(nact * n) * sizeof(double));
            double *ao = gdft_take((size_t)nn * sizeof(double));
            const int ok = (gn != NULL && ao != NULL);
            if (!ok) atomic_store_explicit(&fail, 1, memory_order_relaxed);
#pragma omp for schedule(static)
            for (int64_t P = 0; P < nfit; P++) {
                if (!ok) continue;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nact, n, nact, 1.0, g_act + P * na2, nact, c_act, nact, 0.0, gn, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, nact, 1.0, c_act, nact, gn, n, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] = 4.0 * (ao[a * n + b] + ao[b * n + a]);
            }
            gdft_arena_free(tm);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    }
    if (fail) { gdft_arena_free(am3); return -1; }
    for (int64_t e = 0; e < nn; e++)
        d_in[e] = p_tot[e], d_in[nn + e] = w->D[e];
    gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, d_in, 2, c_out, NULL, nthreads);
    if (O > 0) {
        double *co_f = gdft_take((size_t)(n * O) * sizeof(double));
        double *xk = gdft_take((size_t)(nfit * n * O) * sizeof(double));
        double *yk = gdft_take((size_t)(nfit * n * O) * sizeof(double));
        if (!co_f || !xk || !yk) { gdft_arena_free(am3); return -1; }
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(co_f + mu * O, w->C_f + mu * nmo, (size_t)O * sizeof(double));
        const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (pthr > 1 && bl->set_threads) bl->set_threads(1);
        const int is_pk = gdft_df_store_is_pk(w->dfb);
#pragma omp parallel num_threads(pthr)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *ao = gdft_take((size_t)nn * sizeof(double));
            double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
            const int ok = (ao != NULL && (!is_pk || bfull != NULL));
            if (!ok) atomic_store_explicit(&fail, 1, memory_order_relaxed);
#pragma omp for schedule(static)
            for (int64_t P = 0; P < nfit; P++) {
                if (!ok) continue;
                const double *bp = gdft_df_slice_ptr(w->dfb, P, n, bfull);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, bp, n, co_f, O, 0.0, xk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, p_tot, n, xk + P * n * O, O, 0.0, yk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, yk + P * n * O, O, co_f, O, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] -= (ao[a * n + b] + ao[b * n + a]);
            }
            gdft_arena_free(tm);
        }
        if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
        if (fail) { gdft_arena_free(am3); return -1; }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -0.5, xk, n * O, yk, n * O, 1.0, m_fit, nfit);
    }
    double *wts = (naux == nfit) ? wts_fit : gdft_take((size_t)(naux * nn) * sizeof(double));
    if (!wts) { gdft_arena_free(am3); return -1; }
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
    int status = 0;
    double *metric = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    double *schw = gdft_take((size_t)(m->nbas * m->nbas) * sizeof(double));
    double *orb = gdft_take_zeros((size_t)(3 * m->nbas) * sizeof(double));
    double *aux = gdft_take_zeros((size_t)(3 * (w->df.nsh - m->nbas)) * sizeof(double));
    double *cz = gdft_take_zeros((size_t)naux * sizeof(double));
    double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
    if (!metric || !schw || !orb || !aux || !cz || !rows) { gdft_arena_free(am3); return -1; }
    mp2_metric_aux(bl, &w->df.mf, m_fit, 4.0, metric, nthreads);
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
    cc_metric_grad_stream(job->ci->iperi2c, w2, w->df.offs, m->nbas, w->df.nsh, n, naux,
        metric, rows, (int *)m->atm, m->natm, w->df.bas, w->df.env, nthreads);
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
    return status;
}

static int cc_grad_finish_3idx(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int64_t core,
    int64_t oo, int64_t vv, const double *p_oo, const double *p_vv, const double *p_ov,
    const double *b_act, const double *g_act, double *grad) {
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit, nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    if (nact <= 0)
        return 0;

    const gdft_mark top = gdft_arena_mark();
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
    if (!m_fit || !y_pq || !p_oo_full || !p_unrel || !v_unrel || !p_tot || !v_tot
        || !rhs || !z_sol || !w_mo || !w_ao || !part) {
        gdft_arena_free(top);
        return -1;
    }

    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 2.0, g_act, na2, b_act, na2, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++)
            m_fit[P * nfit + Q] = m_fit[Q * nfit + P] = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
    if (cc_grad_stream_ypq(w, bl, nthreads, core, nact, g_act, y_pq) != 0) {
        gdft_arena_free(top);
        return -1;
    }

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
            const double pov_v = p_ov ? p_ov[i * vv + a] : 0.0;
            rhs[(core + i) * vv + a] = -0.5 * lia - 2.0 * (w->eps[O + a] - w->eps[core + i]) * pov_v;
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
                rhs[e] -= 2.0 * gov[e];
        }
        if (!status && dim > 0)
            status = gdft_cphf_zvec_batch(w, job, m, NULL, 1, rhs, z_sol);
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
                    const double yia = y_pq[i * nact + oo + a];
                    const double pov_v = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0;
                    const double wia = 0.5 * yia + w->eps[i] * (z_sol[i * vv + a] + pov_v);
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
    if (!status)
        status = cc_grad_finish_3c(w, job, m, core, nact, O, g_act, p_tot, m_fit, part);

    if (!status)
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += part[i];
    gdft_arena_free(top);
    return status;
}

/* Direct 3-index DF-CCSD(T)/QCISD(T)/CISD/MPn Lambda + 3-index 2-PDM analytic gradient.
 * ZERO gamma_mo[m^4], ZERO gsym[m^4], ZERO eri[m^4], BLAS-3 (T) contraction, ZERO solver mallocs! */

/* Exact closed-shell DF-CCSD Lambda + 1-PDM + 3-index 2-PDM (Stanton & Gauss 1995; PySCF ccsd_lambda/ccsd_rdm). */
static int cc_grad_df_ppl_l2(const gdft_blas *bl, int nth, int64_t nfit, int64_t o, int64_t v,
    const double *b_vv, const double *l2, double *ppl_all) {
    const int64_t ov = o * v, v2 = v * v, ov2 = o * v2;
    if (o <= 0 || v <= 0) return 0;
    const int pthr = (nth > 1 && (bl->set_threads || gdft_blas_single_thr())) ? nth : 1;
    const int sv = (pthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (pthr > 1 && bl->set_threads) bl->set_threads(1);
    _Atomic int fail = 0;
#pragma omp parallel num_threads(pthr)
    {
        const gdft_mark tm = gdft_arena_mark();
        double *tmp_p = gdft_take((size_t)ov2 * sizeof(double));
        const int ok = (tmp_p != NULL);
        if (!ok) atomic_store_explicit(&fail, 1, memory_order_relaxed);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < o; i++) {
            if (!ok) continue;
            double *dst_i = ppl_all + i * ov2;
            const double *l2_i = l2 + i * ov2;
            memset(dst_i, 0, (size_t)ov2 * sizeof(double));
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = b_vv + P * v2;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, v, v, 1.0, l2_i, v, bp, v, 0.0, tmp_p, v);
                for (int64_t j = 0; j < o; j++)
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, 1.0, bp, v, tmp_p + j * v2, v, 1.0, dst_i + j * v2, v);
            }
        }
        gdft_arena_free(tm);
    }
    if (pthr > 1 && bl->set_threads && sv > 0) bl->set_threads(sv);
    return fail ? -1 : 0;
}

typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_blas *bl;
    int64_t core, nfit, o, v, m, o2, v2, ov, m2, o2v2;
    const double *t1, *t2, *eo, *ev;
    int maxit;
    double tol;
    double *b_act, *g_act, *b_oo, *b_ov, *b_vv;
    double *e_oooo, *e_ooov, *e_ovov, *e_oovv, *e_ovvv;
    double *w1, *w2, *w3, *w4, *woooo, *wvooo, *wVOov, *wvOOv, *wvvov, *tau;
    double *l1, *l2;
    double *poo, *pvv, *pov;
} cc_grad_ex_ctx;

#define EX_UNPACK(c) \
    const gdft_wfn *w = (c)->w; \
    const gdft_job *job = (c)->job; \
    const gdft_blas *bl = (c)->bl; \
    const int64_t core = (c)->core, nfit = (c)->nfit, o = (c)->o, v = (c)->v, m = (c)->m; \
    const int64_t o2 = (c)->o2, v2 = (c)->v2, ov = (c)->ov, m2 = (c)->m2, o2v2 = (c)->o2v2; \
    const double *t1 = (c)->t1, *t2 = (c)->t2, *eo = (c)->eo, *ev = (c)->ev; \
    const int maxit = (c)->maxit; const double tol = (c)->tol; \
    double *b_act = (c)->b_act, *g_act = (c)->g_act, *b_oo = (c)->b_oo, *b_ov = (c)->b_ov, *b_vv = (c)->b_vv; \
    double *e_oooo = (c)->e_oooo, *e_ooov = (c)->e_ooov, *e_ovov = (c)->e_ovov, *e_oovv = (c)->e_oovv, *e_ovvv = (c)->e_ovvv; \
    double *w1 = (c)->w1, *w2 = (c)->w2, *w3 = (c)->w3, *w4 = (c)->w4; \
    double *woooo = (c)->woooo, *wvooo = (c)->wvooo, *wVOov = (c)->wVOov, *wvOOv = (c)->wvOOv, *wvvov = (c)->wvvov, *tau = (c)->tau; \
    double *l1 = (c)->l1, *l2 = (c)->l2; \
    (void)w; (void)job; (void)bl; (void)core; (void)nfit; (void)o; (void)v; (void)m; \
    (void)o2; (void)v2; (void)ov; (void)m2; (void)o2v2; (void)t1; (void)t2; \
    (void)b_act; (void)g_act; (void)b_oo; (void)b_ov; (void)b_vv; \
    (void)e_oooo; (void)e_ooov; (void)e_ovov; (void)e_oovv; (void)e_ovvv; \
    (void)w1; (void)w2; (void)w3; (void)w4; (void)woooo; (void)wvooo; (void)wVOov; (void)wvOOv; (void)wvvov; (void)tau; \
    (void)l1; (void)l2; (void)eo; (void)ev; (void)maxit; (void)tol

#define E_OOOO(i, j, k, l) e_oooo[((i) * o + (j)) * o2 + (k) * o + (l)]
#define E_OVOO(i, a, j, k) e_ooov[((j) * o + (k)) * ov + (i) * v + (a)]
#define E_OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define E_OOVV(i, j, a, b) e_oovv[((i) * o + (j)) * v2 + (a) * v + (b)]
#define E_OVVV(i, a, b, c) e_ovvv[((i) * v + (a)) * v2 + (b) * v + (c)]
#define T2(i, j, a, b) t2[((i) * o + (j)) * v2 + (a) * v + (b)]
#define L2(i, j, a, b) l2[((i) * o + (j)) * v2 + (a) * v + (b)]

static int cc_grad_ex_w_inter(const cc_grad_ex_ctx *c) {
    EX_UNPACK(c);
    const gdft_mark wm0 = gdft_arena_mark();
    /* w4[k, c] = sum_{l,d} (2 (kc|ld) - (kd|lc)) t1[l,d] */
    for (int64_t k = 0; k < o; k++)
        for (int64_t c = 0; c < v; c++) {
            double s = 0.0;
            for (int64_t l = 0; l < o; l++)
                for (int64_t d = 0; d < v; d++)
                    s += (2.0 * E_OVOV(k, c, l, d) - E_OVOV(k, d, l, c)) * t1[l * v + d];
            w4[k * v + c] = s;
        }
    /* w1[b, a] (without diagonal ev) */
    for (int64_t b = 0; b < v; b++)
        for (int64_t a = 0; a < v; a++) {
            double s = 0.0;
            for (int64_t j = 0; j < o; j++) {
                s -= w4[j * v + a] * t1[j * v + b];
                for (int64_t c = 0; c < v; c++)
                    s += (2.0 * E_OVVV(j, c, b, a) - E_OVVV(j, a, b, c)) * t1[j * v + c];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        s -= (2.0 * E_OVOV(k, c, j, a) - E_OVOV(k, a, j, c)) * T2(k, j, c, b);
            }
            w1[b * v + a] = s;
        }
    /* w2[i, j] (without diagonal eo) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double s = 0.0;
            for (int64_t b = 0; b < v; b++) {
                s += w4[i * v + b] * t1[j * v + b];
                for (int64_t k = 0; k < o; k++)
                    s += (2.0 * E_OVOO(k, b, i, j) - E_OVOO(i, b, k, j)) * t1[k * v + b];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        s += (2.0 * E_OVOV(i, b, k, c) - E_OVOV(i, c, k, b)) * T2(j, k, b, c);
            }
            w2[i * o + j] = s;
        }
    /* woooo[i,j,k,l] */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++) {
                    double s = E_OOOO(i, k, j, l);
                    for (int64_t c = 0; c < v; c++) {
                        s += t1[l * v + c] * E_OVOO(j, c, i, k) + t1[k * v + c] * E_OVOO(i, c, j, l);
                        for (int64_t d = 0; d < v; d++)
                            s += E_OVOV(i, c, j, d) * tau[((k * o + l) * v + c) * v + d];
                    }
                    woooo[((i * o + j) * o + k) * o + l] = s;
                }
    /* wVOov[b,j,k,c] and wvOOv[b,j,k,c] */
    double *VOov = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *vOOv = gdft_take((size_t)(ov * ov) * sizeof(double));
    {
        const gdft_mark vm = gdft_arena_mark();
        double *g2_bjld = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *e1_bjld = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *e2_bjld = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *t_kcld = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *t_kcdl = gdft_take((size_t)(ov * ov) * sizeof(double));
        if (!VOov || !vOOv || !g2_bjld || !e1_bjld || !e2_bjld || !t_kcld || !t_kcdl) { gdft_arena_free(wm0); return -1; }
        for (int64_t b = 0; b < v; b++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++) {
                        const int64_t r = (b * o + j) * ov + l * v + d;
                        const double jbld = E_OVOV(j, b, l, d), lbjd = E_OVOV(l, b, j, d);
                        g2_bjld[r] = 2.0 * jbld - lbjd;
                        e1_bjld[r] = jbld;
                        e2_bjld[r] = lbjd;
                    }
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t d = 0; d < v; d++) {
                        const int64_t r = (k * v + c) * ov + l * v + d;
                        t_kcld[r] = T2(k, l, c, d);
                        t_kcdl[r] = T2(k, l, d, c);
                    }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, g2_bjld, ov, t_kcld, ov, 0.0, VOov, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, -1.0, e1_bjld, ov, t_kcdl, ov, 1.0, VOov, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, e2_bjld, ov, t_kcdl, ov, 0.0, vOOv, ov);
        gdft_arena_free(vm);
    }
    for (int64_t b = 0; b < v; b++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const int64_t idx = ((b * o + j) * o + k) * v + c;
                    const double sV = VOov[idx] + E_OVOV(j, b, k, c);
                    const double sv = vOOv[idx] - E_OOVV(k, j, b, c);
                    VOov[idx] = sV;
                    vOOv[idx] = sv;
                    double wV = sV, wv = sv;
                    for (int64_t d = 0; d < v; d++) {
                        wV += E_OVVV(j, b, c, d) * t1[k * v + d];
                        wv -= E_OVVV(j, d, b, c) * t1[k * v + d];
                    }
                    for (int64_t l = 0; l < o; l++) {
                        wV -= E_OVOO(j, b, k, l) * t1[l * v + c];
                        wv += E_OVOO(l, b, j, k) * t1[l * v + c];
                        for (int64_t d = 0; d < v; d++) {
                            wV -= E_OVOV(j, b, l, d) * t1[k * v + d] * t1[l * v + c];
                            wv += E_OVOV(l, b, j, d) * t1[k * v + d] * t1[l * v + c];
                        }
                    }
                    wVOov[idx] = wV;
                    wvOOv[idx] = wv;
                }
    /* w3[b, j] */
    for (int64_t b = 0; b < v; b++)
        for (int64_t j = 0; j < o; j++) {
            double s = (ev[b] - eo[j]) * t1[j * v + b];
            for (int64_t c = 0; c < v; c++) s += w1[b * v + c] * t1[j * v + c];
            for (int64_t k = 0; k < o; k++) s -= w2[k * o + j] * t1[k * v + b];
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++) {
                    const double ov2 = 2.0 * VOov[((c * o + k) * o + j) * v + b] + vOOv[((c * o + k) * o + j) * v + b];
                    s += ov2 * t1[k * v + c] + w4[k * v + c] * t1[k * v + b] * t1[j * v + c];
                }
            for (int64_t k = 0; k < o; k++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = 0; d < v; d++)
                        s += (2.0 * T2(j, k, c, d) - T2(k, j, c, d)) * E_OVVV(k, d, c, b);
            for (int64_t k = 0; k < o; k++)
                for (int64_t l = 0; l < o; l++)
                    for (int64_t c = 0; c < v; c++)
                        s -= E_OVOO(l, c, k, j) * (2.0 * T2(l, k, c, b) - T2(k, l, c, b));
            w3[b * o + j] = s;
        }
    /* wvooo[c,k,i,j] */
    for (int64_t c = 0; c < v; c++)
        for (int64_t k = 0; k < o; k++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double s = 2.0 * E_OVOO(j, c, i, k) - E_OVOO(k, c, i, j);
                    for (int64_t b = 0; b < v; b++) {
                        const double ov1_i = 2.0 * vOOv[((b * o + i) * o + k) * v + c] + VOov[((b * o + i) * o + k) * v + c];
                        const double ov2_i = 2.0 * VOov[((b * o + i) * o + j) * v + c] + vOOv[((b * o + i) * o + j) * v + c];
                        s -= t1[j * v + b] * ov1_i;
                        s += t1[k * v + b] * ov2_i;
                        for (int64_t d = 0; d < v; d++)
                            s += (2.0 * E_OVVV(i, d, c, b) - E_OVVV(i, b, c, d)) * tau[((j * o + k) * v + b) * v + d];
                    }
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t b = 0; b < v; b++) {
                            s -= 1.5 * T2(k, l, b, c) * E_OVOO(i, b, l, j);
                            const double g2 = 2.0 * E_OVOO(l, b, i, k) - E_OVOO(i, b, l, k);
                            const double g2j = 2.0 * E_OVOO(l, b, i, j) - E_OVOO(i, b, l, j);
                            const double th_j = 2.0 * T2(j, l, c, b) - T2(l, j, c, b);
                            const double th_k = 2.0 * T2(k, l, c, b) - T2(l, k, c, b);
                            s += th_j * g2 - 0.5 * th_k * g2j;
                        }
                    wvooo[((c * o + k) * o + i) * o + j] = s;
                }
    /* wvvov[a,b,k,c] via BLAS-3 */
    {
        const gdft_mark wm = gdft_arena_mark();
        double *e_ab_jd = gdft_take((size_t)(v2 * ov) * sizeof(double));
        double *g_ab_jd = gdft_take((size_t)(v2 * ov) * sizeof(double));
        double *t_kc_jd = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *th_kc_jd = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *m1 = gdft_take((size_t)(v2 * ov) * sizeof(double));
        double *m2 = gdft_take((size_t)(v2 * ov) * sizeof(double));
        double *g_ak_jl = gdft_take((size_t)(ov * o2) * sizeof(double));
        double *m3 = gdft_take((size_t)(ov * v2) * sizeof(double));
        if (!e_ab_jd || !g_ab_jd || !t_kc_jd || !th_kc_jd || !m1 || !m2 || !g_ak_jl || !m3) { gdft_arena_free(wm0); return -1; }
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t d = 0; d < v; d++) {
                        const int64_t r = (a * v + b) * ov + j * v + d;
                        const double jabd = E_OVVV(j, a, b, d);
                        e_ab_jd[r] = jabd;
                        g_ab_jd[r] = 2.0 * E_OVVV(j, d, a, b) - jabd;
                    }
        for (int64_t k = 0; k < o; k++)
            for (int64_t c = 0; c < v; c++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t d = 0; d < v; d++) {
                        const int64_t r = (k * v + c) * ov + j * v + d;
                        t_kc_jd[r] = T2(j, k, c, d);
                        th_kc_jd[r] = 2.0 * T2(k, j, c, d) - T2(k, j, d, c);
                    }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v2, ov, ov, -1.5, e_ab_jd, ov, t_kc_jd, ov, 0.0, m1, ov);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v2, ov, ov, 1.0, g_ab_jd, ov, th_kc_jd, ov, 0.0, m2, ov);
        for (int64_t a = 0; a < v; a++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t l = 0; l < o; l++)
                        g_ak_jl[(a * o + k) * o2 + j * o + l] = 2.0 * E_OVOO(l, a, j, k) - E_OVOO(j, a, l, k);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, v2, o2, 1.0, g_ak_jl, o2, tau, v2, 0.0, m3, v2);
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        double s = 2.0 * E_OVVV(k, b, a, c) - E_OVVV(k, c, a, b)
                            + m1[(a * v + b) * ov + k * v + c]
                            + m2[(a * v + c) * ov + k * v + b]
                            - 0.5 * m2[(a * v + b) * ov + k * v + c]
                            + m3[(a * o + k) * v2 + b * v + c];
                        for (int64_t j = 0; j < o; j++) {
                            const double ov1 = 2.0 * vOOv[((a * o + j) * o + k) * v + c] + VOov[((a * o + j) * o + k) * v + c];
                            const double ov2 = 2.0 * VOov[((a * o + j) * o + k) * v + b] + vOOv[((a * o + j) * o + k) * v + b];
                            s += ov1 * t1[j * v + b] - ov2 * t1[j * v + c];
                        }
                        wvvov[((a * v + b) * o + k) * v + c] = s;
                    }
        gdft_arena_free(wm);
    }
    gdft_arena_free(wm0);
    return 0;
}

static int cc_grad_ex_lambda(const cc_grad_ex_ctx *c) {
    EX_UNPACK(c);
    double *l1new = gdft_take((size_t)(ov + 1) * sizeof(double));
    double *l2new = gdft_take((size_t)(o2v2 + 1) * sizeof(double));
    double *rl1 = gdft_take((size_t)(ov + 1) * sizeof(double));
    double *rl2 = gdft_take((size_t)(o2v2 + 1) * sizeof(double));
    if (!l1new || !l2new || !rl1 || !rl2) return -1;
    memcpy(l1, t1, (size_t)ov * sizeof(double));
    memcpy(l2, t2, (size_t)o2v2 * sizeof(double));

    {
        const gdft_mark lmark = gdft_arena_mark();
        const int64_t ntot = ov + o2v2;
        const int n_diis = (job->cc_diis_max > 0 && job->cc_diis_max <= CC_DIIS_CAP) ? job->cc_diis_max : (job->cc_diis_max > CC_DIIS_CAP ? CC_DIIS_CAP : CC_DIIS);
    double *d_x[CC_DIIS_CAP], *d_e[CC_DIIS_CAP];
        for (int s = 0; s < n_diis; s++) {
            d_x[s] = gdft_take((size_t)ntot * sizeof(double));
            d_e[s] = gdft_take((size_t)ntot * sizeof(double));
        }
        double *xout = gdft_take((size_t)ntot * sizeof(double));
        double *mba = gdft_take((size_t)v2 * sizeof(double));
        double *mij = gdft_take((size_t)o2 * sizeof(double));
        double *mba1 = gdft_take((size_t)v2 * sizeof(double));
        double *mij1 = gdft_take((size_t)o2 * sizeof(double));
        double *mia1 = gdft_take((size_t)ov * sizeof(double));
        double *l2tau = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *l2t1 = gdft_take((size_t)(o2 * ov) * sizeof(double));
        double *e_ovvv_kdab = gdft_take((size_t)(ov * v2) * sizeof(double));
        double *e_ovov_klab = gdft_take((size_t)(o2 * v2) * sizeof(double));
        double *w_ring1 = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *w_ring2 = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *m4v_buf = gdft_take((size_t)o2v2 * sizeof(double));
        double *m4o_buf = gdft_take((size_t)o2v2 * sizeof(double));
        double *m3_buf = gdft_take((size_t)o2v2 * sizeof(double));
        double *l_bar = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *l_x = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *r1_buf = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *r2_buf = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *ppl_all = gdft_take((size_t)o2v2 * sizeof(double));
        int d_ok = (xout && mba && mij && mba1 && mij1 && mia1 && l2tau && l2t1 && e_ovvv_kdab && e_ovov_klab && w_ring1 && w_ring2 && m4v_buf && m4o_buf && m3_buf && l_bar && l_x && r1_buf && r2_buf && ppl_all);
        for (int s = 0; s < n_diis; s++) if (!d_x[s] || !d_e[s]) d_ok = 0;
        if (!d_ok) { gdft_arena_free(lmark); return -1; }
        for (int64_t k = 0; k < o; k++)
            for (int64_t d = 0; d < v; d++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        e_ovvv_kdab[(k * v + d) * v2 + a * v + b] = E_OVVV(k, a, d, b);
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        e_ovov_klab[(k * o + l) * v2 + a * v + b] = E_OVOV(k, a, l, b);
        for (int64_t a = 0; a < v; a++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++) {
                        const int64_t id = ((a * o + i) * o + k) * v + c;
                        w_ring1[(a * o + i) * ov + k * v + c] = 2.0 * wVOov[id] + wvOOv[id];
                        w_ring2[(a * o + i) * ov + k * v + c] = wvOOv[id];
                    }
        int diis_cnt = 0;

        for (int it = 0; it < maxit; it++) {
            memset(l1new, 0, (size_t)ov * sizeof(double));
            memset(l2new, 0, (size_t)o2v2 * sizeof(double));
            for (int64_t b = 0; b < v; b++)
                for (int64_t a = 0; a < v; a++) {
                    double s = 0.0;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t l = 0; l < o; l++)
                            for (int64_t c = 0; c < v; c++)
                                s += L2(k, l, c, a) * (2.0 * T2(k, l, c, b) - T2(k, l, b, c));
                    mba[b * v + a] = s;
                    for (int64_t j = 0; j < o; j++) s += l1[j * v + a] * t1[j * v + b];
                    mba1[b * v + a] = s;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double s = 0.0;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            for (int64_t d = 0; d < v; d++)
                                s += L2(i, k, c, d) * (2.0 * T2(j, k, c, d) - T2(j, k, d, c));
                    mij[i * o + j] = s;
                    for (int64_t b = 0; b < v; b++) s += l1[i * v + b] * t1[j * v + b];
                    mij1[i * o + j] = s;
                }
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    double s = t1[j * v + b];
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++)
                            s += l1[k * v + c] * (2.0 * T2(j, k, b, c) - T2(j, k, c, b) - t1[j * v + c] * t1[k * v + b]);
                    for (int64_t d = 0; d < v; d++) s -= mba[b * v + d] * t1[j * v + d];
                    for (int64_t l = 0; l < o; l++) s -= mij[l * o + j] * t1[l * v + b];
                    mia1[j * v + b] = s;
                }

            /* Lock-free ij-parallel 3-index DF PPL on l2 (O(V^2) per-thread scratch) */
            if (cc_grad_df_ppl_l2(bl, job->nthreads > 1 ? job->nthreads : 1, nfit, o, v, b_vv, l2, ppl_all) != 0) {
                gdft_arena_free(lmark);
                return -1;
            }
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const double pv = ppl_all[((i * o + j) * v + a) * v + b];
                            l2new[((i * o + j) * v + a) * v + b] += 0.5 * pv;
                            l1new[i * v + a] += 2.0 * pv * t1[j * v + b];
                            l1new[j * v + a] -= pv * t1[i * v + b];
                        }

            /* l2tau[i,j,k,l] = sum_{cd} l2[i,j,c,d] * tau[k,l,c,d] */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, l2, v2, tau, v2, 0.0, l2tau, o2);
            /* l2t1[i,j,k,d] = sum_c l2[j,i,d,c] * t1[k,c] */
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t d = 0; d < v; d++) {
                            double s = 0.0;
                            for (int64_t c = 0; c < v; c++) s += L2(j, i, d, c) * t1[k * v + c];
                            l2t1[((i * o + j) * o + k) * v + d] = s;
                        }

            /* l1new terms */
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    double s = l1new[i * v + a];
                    for (int64_t b = 0; b < v; b++) s += l1[i * v + b] * w1[b * v + a];
                    for (int64_t j = 0; j < o; j++) s -= l1[j * v + a] * w2[i * o + j];
                    for (int64_t k = 0; k < o; k++) s -= mij[i * o + k] * w4[k * v + a];
                    for (int64_t c = 0; c < v; c++) s -= mba[c * v + a] * w4[i * v + c];
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++) {
                            s += (2.0 * L2(i, j, a, b) - L2(i, j, b, a)) * w3[b * o + j];
                            s += l1[j * v + b] * (2.0 * E_OVOV(i, a, j, b) - E_OOVV(j, i, a, b));
                            s += (2.0 * E_OVOV(i, a, j, b) - E_OVOV(i, b, j, a)) * mia1[j * v + b];
                        }
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t k = 0; k < o; k++)
                            s -= (2.0 * E_OVOO(i, a, j, k) - E_OVOO(j, a, i, k)) * mij1[k * o + j];
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            s += (2.0 * E_OVVV(i, a, b, c) - E_OVVV(i, b, c, a)) * mba1[b * v + c];
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++)
                                s -= wvooo[((c * o + k) * o + i) * o + j] * L2(j, k, c, a);
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++)
                                s += wvvov[((a * v + b) * o + k) * v + c] * L2(k, i, b, c);
                    l1new[i * v + a] = s;
                }

            /* BLAS-3 m4_ovvv, m4_voov, m3_oooo, and L2 ring contractions */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, v2, ov, 1.0, l2t1, ov, e_ovvv_kdab, v2, 0.0, m4v_buf, v2);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, v2, o2, 1.0, l2tau, o2, e_ovov_klab, v2, 0.0, m4o_buf, v2);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, v2, o2, 1.0, woooo, o2, l2, v2, 0.0, m3_buf, v2);
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const int64_t r = (j * v + b) * ov + k * v + c;
                            l_bar[r] = L2(j, k, b, c) - 0.5 * L2(j, k, c, b);
                            l_x[r] = L2(j, k, c, b);
                        }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, l_bar, ov, w_ring1, ov, 0.0, r1_buf, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, l_x, ov, w_ring2, ov, 0.0, r2_buf, ov);
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t id = ((i * o + j) * v + a) * v + b;
                            const double m4v = m4v_buf[id], m4o = m4o_buf[id], m3 = m3_buf[id];
                            double s = l2new[id] + 0.5 * E_OVOV(i, a, j, b) + l1[i * v + a] * w4[j * v + b]
                                - m4v + 0.5 * m4o + 0.5 * m3
                                + r1_buf[(j * v + b) * ov + a * o + i]
                                + r2_buf[(i * v + b) * ov + a * o + j]
                                + 0.5 * r2_buf[(j * v + b) * ov + a * o + i];
                            for (int64_t c = 0; c < v; c++) s += L2(i, j, c, b) * w1[c * v + a];
                            for (int64_t k = 0; k < o; k++) s -= w2[i * o + k] * L2(k, j, a, b);
                            for (int64_t k = 0; k < o; k++) s -= E_OVOO(i, a, k, j) * l1[k * v + b];
                            for (int64_t c = 0; c < v; c++) s += E_OVVV(i, a, b, c) * l1[j * v + c];
                            for (int64_t c = 0; c < v; c++) s -= E_OVOV(i, a, j, c) * mba1[c * v + b];
                            for (int64_t k = 0; k < o; k++) s -= E_OVOV(i, a, k, b) * mij1[j * o + k];
                            l1new[i * v + a] += (-2.0 * m4v + 2.0 * m4o + 2.0 * m3) * t1[j * v + b];
                            l1new[j * v + b] -= 2.0 * m4v * t1[i * v + a];
                            l1new[j * v + a] += m4v * t1[i * v + b];
                            l1new[i * v + b] += (m4v - m4o - m3) * t1[j * v + a];
                            l2new[id] = s;
                        }

            /* Symmetrize l2new(i,j,a,b) + l2new(j,i,b,a) and divide by denominators */
            double rmax = 0.0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const double step = l1new[i * v + a] / (eo[i] - ev[a]);
                    rl1[i * v + a] = step - l1[i * v + a];
                    rmax = fmax(rmax, fabs(rl1[i * v + a]));
                    l1[i * v + a] = step;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j <= i; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            if (i == j && b < a) continue;
                            const int64_t id1 = ((i * o + j) * v + a) * v + b;
                            const int64_t id2 = ((j * o + i) * v + b) * v + a;
                            const double den = eo[i] + eo[j] - ev[a] - ev[b];
                            const double step = (l2new[id1] + l2new[id2]) / den;
                            rl2[id1] = step - l2[id1];
                            rl2[id2] = step - l2[id2];
                            rmax = fmax(rmax, fabs(rl2[id1]));
                            l2[id1] = l2[id2] = step;
                        }
            if (rmax < tol)
                break;
            const int slot = diis_cnt < n_diis ? diis_cnt++ : n_diis - 1;
            if (diis_cnt == n_diis && d_x[0] != d_x[n_diis - 1]) {
                double *tx = d_x[0], *te = d_e[0];
                for (int s = 0; s < n_diis - 1; s++) d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
                d_x[n_diis - 1] = tx, d_e[n_diis - 1] = te;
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

    return 0;
}

static int cc_grad_ex_pdm1(const cc_grad_ex_ctx *c) {
    EX_UNPACK(c);
    double *poo = c->poo, *pvv = c->pvv, *pov = c->pov;
    /* Exact 1-PDM (PySCF ccsd_rdm._gamma1_intermediates -> spin-summed poo, pvv, pov) */
    {
        const gdft_mark d1m = gdft_arena_mark();
        double *doo = gdft_take_zeros((size_t)o2 * sizeof(double));
        double *dvv = gdft_take_zeros((size_t)v2 * sizeof(double));
        double *xt1 = gdft_take_zeros((size_t)o2 * sizeof(double));
        double *xt2 = gdft_take_zeros((size_t)v2 * sizeof(double));
        if (!doo || !dvv || !xt1 || !xt2) { gdft_arena_free(d1m); return -1; }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                double s = 0.0, sx = 0.0;
                for (int64_t a = 0; a < v; a++) s -= t1[j * v + a] * l1[i * v + a];
                for (int64_t k = 0; k < o; k++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const double th = 2.0 * T2(j, k, a, b) - T2(j, k, b, a);
                            s -= th * L2(i, k, a, b);
                            sx += L2(i, k, a, b) * (2.0 * T2(j, k, a, b) - T2(j, k, b, a));
                        }
                doo[i * o + j] = s;
                xt1[i * o + j] = sx;
            }
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++) {
                double s = 0.0, sx = 0.0;
                for (int64_t i = 0; i < o; i++) s += t1[i * v + a] * l1[i * v + b];
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t c = 0; c < v; c++) {
                            s += (2.0 * T2(j, i, c, a) - T2(j, i, a, c)) * L2(j, i, c, b);
                            sx += L2(i, j, a, c) * (2.0 * T2(i, j, b, c) - T2(i, j, c, b));
                        }
                dvv[a * v + b] = s;
                xt2[b * v + a] = sx; /* xt2[e, a] = sum_{mnf} l2[m,n,e,f] theta[m,n,a,f] */
            }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                poo[i * o + j] = doo[i * o + j] + doo[j * o + i];
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                pvv[a * v + b] = dvv[a * v + b] + dvv[b * v + a];
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double dvo_ai = t1[i * v + a];
                for (int64_t m0 = 0; m0 < o; m0++) {
                    double xtv = 0.0;
                    for (int64_t e = 0; e < v; e++) xtv += t1[i * v + e] * l1[m0 * v + e];
                    dvo_ai -= xtv * t1[m0 * v + a];
                    dvo_ai -= xt1[m0 * o + i] * t1[m0 * v + a];
                    for (int64_t e = 0; e < v; e++)
                        dvo_ai += (2.0 * T2(i, m0, a, e) - T2(i, m0, e, a)) * l1[m0 * v + e];
                }
                for (int64_t e = 0; e < v; e++)
                    dvo_ai -= t1[i * v + e] * xt2[a * v + e];
                pov[i * v + a] = l1[i * v + a] + dvo_ai;
            }
        gdft_arena_free(d1m);
    }
    return 0;
}

static int cc_grad_ex_pdm2_vv(const cc_grad_ex_ctx *c, const double *pvOOv, const double *pvoOV, const double *mvv) {
    EX_UNPACK(c);
    const gdft_mark vvm = gdft_arena_mark();
        /* dvvvv via OpenMP-parallel 3-index BLAS-3 (zero v^4) and dovvv */
        double *l2t1_v = gdft_take((size_t)(o * v2) * sizeof(double));
        if (!l2t1_v) { gdft_arena_free(vvm); return -1; }
        _Atomic int vv_fail = 0;
        {
            const int nth_v = (job->nthreads > 1 && (bl->set_threads || gdft_blas_single_thr())) ? job->nthreads : 1;
            const int sv_v = (nth_v > 1 && bl->get_threads) ? bl->get_threads() : 0;
            if (nth_v > 1 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth_v)
#endif
            {
                const gdft_mark tm = gdft_arena_mark();
                double *tmp_vv = gdft_take((size_t)v2 * sizeof(double));
                double *g_vv_p = gdft_take((size_t)v2 * sizeof(double));
                const int ok = (tmp_vv != NULL && g_vv_p != NULL);
                if (!ok) atomic_store_explicit(&vv_fail, 1, memory_order_relaxed);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int64_t P = 0; P < nfit; P++) {
                    if (!ok) continue;
                    const double *bp = b_vv + P * v2;
                    memset(g_vv_p, 0, (size_t)v2 * sizeof(double));
                    for (int64_t ij = 0; ij < o2; ij++) {
                        const double *l2_ij = l2 + ij * v2;
                        const double *tau_ij = tau + ij * v2;
                        /* bp is symmetric, so bp^T == bp -> only 2 left products instead of 4! */
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, 1.0, l2_ij, v, bp, v, 0.0, tmp_vv, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, 0.125, tmp_vv, v, tau_ij, v, 1.0, g_vv_p, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, -0.0625, tmp_vv, v, tau_ij, v, 1.0, g_vv_p, v);
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, 1.0, l2_ij, v, bp, v, 0.0, tmp_vv, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v, 0.125, tmp_vv, v, tau_ij, v, 1.0, g_vv_p, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, -0.0625, tmp_vv, v, tau_ij, v, 1.0, g_vv_p, v);
                    }
                    double *gp = g_act + P * m2;
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t c = 0; c < v; c++) {
                            const double v_ac = g_vv_p[a * v + c];
                            gp[(o + a) * m + (o + c)] += v_ac;
                            gp[(o + c) * m + (o + a)] += v_ac;
                        }
                }
                gdft_arena_free(tm);
            }
            if (sv_v > 0 && bl->set_threads) bl->set_threads(sv_v);
        }
        if (vv_fail) { gdft_arena_free(vvm); return -1; }
        /* dovvv: gvovv[a,i,b,c] */
        double *gvovv = gdft_take_zeros((size_t)(ov * v2) * sizeof(double));
        if (!gvovv) { gdft_arena_free(vvm); return -1; }
        for (int64_t a = 0; a < v; a++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t c = 0; c < v; c++) {
                        double s = 0.5 * mvv[b * v + a] * t1[i * v + c];
                        for (int64_t k = 0; k < o; k++) {
                            s += pvoOV[((a * o + k) * o + i) * v + c] * t1[k * v + b]
                               - pvOOv[((a * o + k) * o + i) * v + b] * t1[k * v + c];
                            s += l1[k * v + a] * tau[((k * o + i) * v + b) * v + c]
                               + t1[k * v + a] * L2(k, i, b, c);
                        }
                        gvovv[((a * o + i) * v + b) * v + c] = s;
                    }
        /* -sum_d gvvvv[a,d,b,c] * t1[i,d] = -sum_{mn} (sum_d l2[m,n,a,d]*t1[i,d]) * tau[m,n,b,c] */
        for (int64_t m0 = 0; m0 < o; m0++)
            for (int64_t n0 = 0; n0 < o; n0++) {
                const double *l2_mn = l2 + (m0 * o + n0) * v2;
                const double *tau_mn = tau + (m0 * o + n0) * v2;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, o, v, 1.0, l2_mn, v, t1, v, 0.0, l2t1_v, o);
                for (int64_t a = 0; a < v; a++)
                    for (int64_t i = 0; i < o; i++) {
                        const double fac = -l2t1_v[a * o + i];
                        double *dst = gvovv + (a * o + i) * v2;
                        for (int64_t bc = 0; bc < v2; bc++)
                            dst[bc] += fac * tau_mn[bc];
                    }
            }
        {
            double *d_ov_vv = gdft_take((size_t)(ov * v2) * sizeof(double));
            double *g_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
            double *g_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
            if (!d_ov_vv || !g_ov || !g_vv) { gdft_arena_free(vvm); return -1; }
            for (int64_t i = 0; i < o; i++)
                for (int64_t c = 0; c < v; c++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            d_ov_vv[(i * v + c) * v2 + a * v + b] = 2.0 * gvovv[((a * o + i) * v + b) * v + c]
                                - gvovv[((a * o + i) * v + c) * v + b];
            /* cc_gact_add(i, o+c, o+a, o+b, 2*d): w = 0.0625 * 2 = 0.125 */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, ov, v2, 0.125, b_vv, v2, d_ov_vv, v2, 0.0, g_ov, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v2, ov, 0.125, b_ov, ov, d_ov_vv, v2, 0.0, g_vv, v2);
            for (int64_t P = 0; P < nfit; P++) {
                double *gp = g_act + P * m2;
                const double *govp = g_ov + P * ov, *gvvp = g_vv + P * v2;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t c = 0; c < v; c++) {
                        const double val = govp[i * v + c];
                        gp[i * m + (o + c)] += val;
                        gp[(o + c) * m + i] += val;
                    }
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        const double val = gvvp[a * v + b];
                        gp[(o + a) * m + (o + b)] += val;
                        gp[(o + b) * m + (o + a)] += val;
                    }
            }
        }
    gdft_arena_free(vvm);
    return 0;
}

static int cc_grad_ex_pdm2(const cc_grad_ex_ctx *c) {
    EX_UNPACK(c);
    /* Exact 2-PDM streamed directly into 3-index g_act (2.0 * each block of PySCF _gamma2_outcore) */
    {
        const gdft_mark d2m = gdft_arena_mark();
        double *pvOOv = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *pvoOV = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *moo = gdft_take_zeros((size_t)o2 * sizeof(double));
        double *mvv = gdft_take_zeros((size_t)v2 * sizeof(double));
        double *mia = gdft_take_zeros((size_t)ov * sizeof(double));
        double *mab = gdft_take_zeros((size_t)v2 * sizeof(double));
        double *mij = gdft_take_zeros((size_t)o2 * sizeof(double));
        double *goooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
        double *goovv = gdft_take_zeros((size_t)o2v2 * sizeof(double));
        if (!pvOOv || !pvoOV || !moo || !mvv || !mia || !mab || !mij || !goooo || !goovv) { gdft_arena_free(d2m); return -1; }

        {
            const gdft_mark pm = gdft_arena_mark();
            double *l_ai_kc = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *l_ai_ck = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *t_jb_kc = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *t_jb_ck = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *th_jb_kc = gdft_take((size_t)(ov * ov) * sizeof(double));
            if (!l_ai_kc || !l_ai_ck || !t_jb_kc || !t_jb_ck || !th_jb_kc) { gdft_arena_free(d2m); return -1; }
            for (int64_t a = 0; a < v; a++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const int64_t r = (a * o + i) * ov + k * v + c;
                            l_ai_kc[r] = L2(i, k, a, c);
                            l_ai_ck[r] = L2(i, k, c, a);
                        }
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const int64_t r = (j * v + b) * ov + k * v + c;
                            const double tbc = T2(j, k, b, c), tcb = T2(j, k, c, b);
                            t_jb_kc[r] = tbc;
                            t_jb_ck[r] = tcb;
                            th_jb_kc[r] = 2.0 * tbc - tcb;
                        }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, l_ai_ck, ov, t_jb_ck, ov, 0.0, pvOOv, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, l_ai_kc, ov, th_jb_kc, ov, 0.0, pvoOV, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, -1.0, l_ai_ck, ov, t_jb_kc, ov, 1.0, pvoOV, ov);
            gdft_arena_free(pm);
        }
        for (int64_t j = 0; j < o; j++)
            for (int64_t l = 0; l < o; l++) {
                double s = 0.0;
                for (int64_t d = 0; d < v; d++)
                    s += 2.0 * pvOOv[((d * o + l) * o + j) * v + d] + pvoOV[((d * o + l) * o + j) * v + d];
                moo[j * o + l] = s;
            }
        for (int64_t d = 0; d < v; d++)
            for (int64_t b = 0; b < v; b++) {
                double s = 0.0;
                for (int64_t l = 0; l < o; l++)
                    s += 2.0 * pvOOv[((b * o + l) * o + l) * v + d] + pvoOV[((b * o + l) * o + l) * v + d];
                mvv[d * v + b] = s;
            }
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double s = 0.0;
                for (int64_t k = 0; k < o; k++)
                    for (int64_t c = 0; c < v; c++)
                        s += l1[k * v + c] * (2.0 * T2(i, k, a, c) - T2(i, k, c, a));
                mia[i * v + a] = s;
            }
        for (int64_t c = 0; c < v; c++)
            for (int64_t b = 0; b < v; b++) {
                double s = 0.0;
                for (int64_t k = 0; k < o; k++) s += l1[k * v + c] * t1[k * v + b];
                mab[c * v + b] = s;
            }
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++) {
                double s = 0.5 * moo[j * o + k];
                for (int64_t c = 0; c < v; c++) s += l1[k * v + c] * t1[j * v + c];
                mij[j * o + k] = s;
            }
        /* goooo[i,j,k,l] = 0.5 * sum_{ab} tau[i,j,a,b] * l2[k,l,a,b] */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 0.5, tau, v2, l2, v2, 0.0, goooo, o2);
        /* doooo */
        for (int64_t i = 0; i < o; i++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t l = 0; l < o; l++) {
                        const double v_ikjl = 2.0 * goooo[((i * o + j) * o + k) * o + l]
                            - goooo[((i * o + j) * o + l) * o + k];
                        cc_gact_add(nfit, m, b_act, g_act, i, k, j, l, 2.0 * v_ikjl);
                    }
        /* dooov */
        double *gooov = gdft_take_zeros((size_t)(o2 * ov) * sizeof(double));
        if (!gooov) { gdft_arena_free(d2m); return -1; }
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        double s = -0.5 * moo[j * o + i] * t1[k * v + a];
                        for (int64_t c = 0; c < v; c++)
                            s += t1[k * v + c] * pvOOv[((c * o + i) * o + j) * v + a]
                               - t1[j * v + c] * pvoOV[((c * o + i) * o + k) * v + a];
                        for (int64_t l = 0; l < o; l++)
                            s += 2.0 * t1[l * v + a] * goooo[((j * o + k) * o + i) * o + l];
                        for (int64_t b = 0; b < v; b++)
                            s -= l1[i * v + b] * tau[((j * o + k) * v + b) * v + a]
                               + L2(j, k, b, a) * t1[i * v + b];
                        gooov[((j * o + k) * o + i) * v + a] = s;
                    }
        for (int64_t j = 0; j < o; j++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t k = 0; k < o; k++)
                    for (int64_t a = 0; a < v; a++) {
                        const double d_jika = 2.0 * gooov[((j * o + k) * o + i) * v + a]
                            - gooov[((k * o + j) * o + i) * v + a];
                        cc_gact_add(nfit, m, b_act, g_act, j, i, k, o + a, 2.0 * d_jika);
                    }
        /* dovvo & doovv */
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    for (int64_t j = 0; j < o; j++) {
                        double gO = pvOOv[((a * o + i) * o + j) * v + b];
                        double gv = l1[i * v + a] * t1[j * v + b] + pvoOV[((a * o + i) * o + j) * v + b];
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++) {
                                gO += L2(k, i, a, c) * t1[j * v + c] * t1[k * v + b];
                                gv -= L2(i, k, a, c) * t1[j * v + c] * t1[k * v + b];
                            }
                        cc_gact_add(nfit, m, b_act, g_act, i, o + a, o + b, j, 2.0 * (2.0 * gv + gO));
                        cc_gact_add(nfit, m, b_act, g_act, j, i, o + a, o + b, 2.0 * (-2.0 * gO - gv));
                    }
        /* dovov */
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        double s = mia[i * v + a] * t1[j * v + b]
                            + 0.5 * tau[((i * o + j) * v + a) * v + b] + 0.5 * L2(i, j, a, b);
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t l = 0; l < o; l++)
                                s += goooo[((i * o + j) * o + k) * o + l] * tau[((k * o + l) * v + a) * v + b];
                        for (int64_t k = 0; k < o; k++) s -= mij[j * o + k] * tau[((i * o + k) * v + a) * v + b];
                        for (int64_t c = 0; c < v; c++) s -= mab[c * v + b] * T2(i, j, a, c);
                        for (int64_t d = 0; d < v; d++) s -= 0.5 * mvv[b * v + d] * tau[((i * o + j) * v + a) * v + d];
                        goovv[((i * o + j) * v + a) * v + b] = s;
                    }
        {
            const gdft_mark gm = gdft_arena_mark();
            double *p1_ib_ld = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *p2_ia_ld = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *p3_ia_ld = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *th_ja_ld = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *t_jb_ld = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *r1 = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *r2 = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *r3 = gdft_take((size_t)(ov * ov) * sizeof(double));
            if (!p1_ib_ld || !p2_ia_ld || !p3_ia_ld || !th_ja_ld || !t_jb_ld || !r1 || !r2 || !r3) { gdft_arena_free(d2m); return -1; }
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t l = 0; l < o; l++)
                        for (int64_t d = 0; d < v; d++) {
                            const int64_t r = (i * v + a) * ov + l * v + d;
                            const int64_t id = ((d * o + l) * o + i) * v + a;
                            p1_ib_ld[r] = pvOOv[id];
                            p2_ia_ld[r] = pvoOV[id];
                            p3_ia_ld[r] = pvoOV[id] + 0.5 * pvOOv[id];
                            th_ja_ld[r] = tau[((i * o + l) * v + d) * v + a] - 0.5 * T2(i, l, d, a);
                            t_jb_ld[r] = T2(i, l, a, d);
                        }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, p1_ib_ld, ov, th_ja_ld, ov, 0.0, r1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, -1.0, p2_ia_ld, ov, th_ja_ld, ov, 0.0, r2, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, p3_ia_ld, ov, t_jb_ld, ov, 0.0, r3, ov);
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            goovv[((i * o + j) * v + a) * v + b] += r1[(i * v + b) * ov + j * v + a]
                                + r2[(i * v + a) * ov + j * v + b] + r3[(i * v + a) * ov + j * v + b];
            gdft_arena_free(gm);
        }
        {
            double *d_ov_ov = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *g_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
            if (!d_ov_ov || !g_ov) { gdft_arena_free(d2m); return -1; }
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t b = 0; b < v; b++)
                            d_ov_ov[(i * v + a) * ov + j * v + b] = 2.0 * goovv[((i * o + j) * v + a) * v + b]
                                - goovv[((j * o + i) * v + a) * v + b];
            /* cc_gact_add(i,o+a,j,o+b,2*d): w=0.125, both (ia) and (jb) -> 0.125*(d + d^T) */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, ov, ov, 0.125, b_ov, ov, d_ov_ov, ov, 0.0, g_ov, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, ov, 0.125, b_ov, ov, d_ov_ov, ov, 1.0, g_ov, ov);
            for (int64_t P = 0; P < nfit; P++) {
                double *gp = g_act + P * m2;
                const double *govp = g_ov + P * ov;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        const double val = govp[i * v + a];
                        gp[i * m + (o + a)] += val;
                        gp[(o + a) * m + i] += val;
                    }
            }
        }
        const int vst = cc_grad_ex_pdm2_vv(c, pvOOv, pvoOV, mvv);
        gdft_arena_free(d2m);
        return vst;
    }
}

static int cc_grad_ccsd_exact(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2, double *grad) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t m = o + v, m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const double tol = job->cc_tol > 0.0 ? job->cc_tol : CC_TOL;
    const int maxit = job->cc_maxcyc > 0 ? job->cc_maxcyc : CC_MAXIT;
    const double *eo = w->eps + core, *ev = w->eps + core + o;

    const gdft_mark top = gdft_arena_mark();
    double *b_act = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *g_act = gdft_take_zeros((size_t)(nfit * m2) * sizeof(double));
    double *b_oo = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v2) * sizeof(double));
    if (!b_act || !g_act || !b_oo || !b_ov || !b_vv) {
        gdft_arena_free(top);
        return -1;
    }
    {
        const gdft_mark am = gdft_arena_mark();
        double *c_act = gdft_take((size_t)(n * m) * sizeof(double));
        if (!c_act) { gdft_arena_free(top); return -1; }
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(c_act + mu * m, w->C_f + mu * nmo + core, (size_t)m * sizeof(double));
        const int nth_cc = (job->nthreads > 1 && (bl->set_threads || gdft_blas_single_thr())) ? job->nthreads : 1;
        const int sv_cc = (nth_cc > 1 && bl->get_threads) ? bl->get_threads() : 0;
        if (nth_cc > 1 && bl->set_threads) bl->set_threads(1);
        const int is_pk = gdft_df_store_is_pk(w->dfb);
        _Atomic int bfail = 0;
#pragma omp parallel num_threads(nth_cc)
        {
            const gdft_mark tm = gdft_arena_mark();
            double *tmp = gdft_take((size_t)(m * n) * sizeof(double));
            double *bfull = is_pk ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
            const int ok = (tmp != NULL && (!is_pk || bfull != NULL));
            if (!ok) atomic_store_explicit(&bfail, 1, memory_order_relaxed);
#pragma omp for schedule(static)
            for (int64_t P = 0; P < nfit; P++) {
                if (!ok) continue;
                const double *bpf = gdft_df_slice_ptr(w->dfb, P, n, bfull);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, n, n, 1.0, c_act, m, bpf, n, 0.0, tmp, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, n, 1.0, tmp, n, c_act, m, 0.0, b_act + P * m2, m);
                const double *bp = b_act + P * m2;
                for (int64_t i = 0; i < o; i++) {
                    memcpy(b_oo + (P * o + i) * o, bp + i * m, (size_t)o * sizeof(double));
                    memcpy(b_ov + (P * o + i) * v, bp + i * m + o, (size_t)v * sizeof(double));
                }
                for (int64_t a = 0; a < v; a++)
                    memcpy(b_vv + (P * v + a) * v, bp + (o + a) * m + o, (size_t)v * sizeof(double));
            }
            gdft_arena_free(tm);
        }
        if (sv_cc > 0 && bl->set_threads) bl->set_threads(sv_cc);
        gdft_arena_free(am);
        if (bfail) { gdft_arena_free(top); return -1; }
    }

    /* MO integral blocks in chemist's notation:
     * e_oooo[i,j,k,l] = (ij|kl), e_ooov[i,j,k,a] = (ij|ka), e_ovov[i,a,j,b] = (ia|jb),
     * e_oovv[i,j,a,b] = (ij|ab), e_ovvv[i,a,b,c] = (ia|bc). */
    double *e_oooo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *e_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_oovv = gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_ovvv = gdft_take((size_t)(ov * v2) * sizeof(double));
    if (!e_oooo || !e_ooov || !e_ovov || !e_oovv || !e_ovvv) {
        gdft_arena_free(top);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, e_ooov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, e_ovov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv, v2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, v2, nfit, 1.0, b_ov, ov, b_vv, v2, 0.0, e_ovvv, v2);


    /* Lambda intermediates (Stanton & Gauss 1995 / PySCF ccsd_lambda.make_intermediates) */
    double *w1 = gdft_take_zeros((size_t)v2 * sizeof(double));
    double *w2 = gdft_take_zeros((size_t)o2 * sizeof(double));
    double *w3 = gdft_take_zeros((size_t)ov * sizeof(double)); /* w3[b, j] */
    double *w4 = gdft_take_zeros((size_t)ov * sizeof(double)); /* w4[k, c] */
    double *woooo = gdft_take_zeros((size_t)(o2 * o2) * sizeof(double));
    double *wvooo = gdft_take_zeros((size_t)(ov * o2) * sizeof(double));
    double *wVOov = gdft_take_zeros((size_t)(ov * ov) * sizeof(double));
    double *wvOOv = gdft_take_zeros((size_t)(ov * ov) * sizeof(double));
    double *wvvov = gdft_take_zeros((size_t)(v2 * ov) * sizeof(double));
    double *tau = gdft_take((size_t)o2v2 * sizeof(double));
    if (!w1 || !w2 || !w3 || !w4 || !woooo || !wvooo || !wVOov || !wvOOv || !wvvov || !tau) { gdft_arena_free(top); return -1; }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    tau[((i * o + j) * v + a) * v + b] = T2(i, j, a, b) + t1[i * v + a] * t1[j * v + b];

    double *l1 = gdft_take((size_t)(ov + 1) * sizeof(double));
    double *l2 = gdft_take((size_t)(o2v2 + 1) * sizeof(double));
    double *poo = gdft_take_zeros((size_t)(o2 + 1) * sizeof(double));
    double *pvv = gdft_take_zeros((size_t)(v2 + 1) * sizeof(double));
    double *pov = gdft_take_zeros((size_t)(ov + 1) * sizeof(double));
    if (!w1 || !w2 || !w3 || !w4 || !woooo || !wvooo || !wVOov || !wvOOv || !wvvov || !tau
        || !l1 || !l2 || !poo || !pvv || !pov) {
        gdft_arena_free(top);
        return -1;
    }
    const cc_grad_ex_ctx ctx = {
        .w = w, .job = job, .bl = bl,
        .core = core, .nfit = nfit, .o = o, .v = v, .m = m, .o2 = o2, .v2 = v2, .ov = ov, .m2 = m2, .o2v2 = o2v2,
        .t1 = t1, .t2 = t2, .eo = eo, .ev = ev, .maxit = maxit, .tol = tol,
        .b_act = b_act, .g_act = g_act, .b_oo = b_oo, .b_ov = b_ov, .b_vv = b_vv,
        .e_oooo = e_oooo, .e_ooov = e_ooov, .e_ovov = e_ovov, .e_oovv = e_oovv, .e_ovvv = e_ovvv,
        .w1 = w1, .w2 = w2, .w3 = w3, .w4 = w4,
        .woooo = woooo, .wvooo = wvooo, .wVOov = wVOov, .wvOOv = wvOOv, .wvvov = wvvov, .tau = tau,
        .l1 = l1, .l2 = l2, .poo = poo, .pvv = pvv, .pov = pov
    };
    if (cc_grad_ex_w_inter(&ctx) != 0 || cc_grad_ex_lambda(&ctx) != 0
        || cc_grad_ex_pdm1(&ctx) != 0 || cc_grad_ex_pdm2(&ctx) != 0) {
        gdft_arena_free(top);
        return -1;
    }
    const int st = cc_grad_finish_3idx(w, job, mol, core, o, v, poo, pvv, NULL, b_act, g_act, grad);
    gdft_arena_free(top);
    return st;
}
#undef EX_UNPACK
#undef E_OOOO
#undef E_OVOO
#undef E_OVOV
#undef E_OOVV
#undef E_OVVV
#undef T2
#undef L2


typedef enum cc_grad_kind {
    CC_GRAD_CCSD = 0,
    CC_GRAD_CCSD_T = 1,
    CC_GRAD_QCISD = 2,
    CC_GRAD_QCISD_T = 3,
    CC_GRAD_CISD = 4,
    CC_GRAD_MP3 = 5,
    CC_GRAD_MP4_SDQ = 6,
    CC_GRAD_MP4_SDTQ = 7
} cc_grad_kind;

static int cc_grad_triples_flush(const gdft_blas *bl, int64_t nfit, int64_t o, int64_t v, int64_t m,
    const double *b_oo, const double *b_ov, const double *b_vv, const double *bov_i,
    const double *g_ovov, const double *g_ooov, const double *g_vvov, double *g_act) {
    const int64_t o2 = o * o, ov = o * v, v2 = v * v, v3 = v2 * v, m2 = m * m;
    const gdft_mark fm = gdft_arena_mark();
    double *g_ov_sym = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *g_ov_3 = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *g_oo_3 = gdft_take((size_t)(nfit * o2) * sizeof(double));
    double *g_vv_3 = gdft_take_zeros((size_t)(nfit * v2) * sizeof(double));
    double *g_ov_i = gdft_take_zeros((size_t)(o * nfit * v) * sizeof(double));
    if (!g_ov_sym || !g_ov_3 || !g_oo_3 || !g_vv_3 || !g_ov_i) { gdft_arena_free(fm); return -1; }
    for (int64_t p = 0; p < ov; p++)
        for (int64_t q = 0; q < ov; q++)
            g_ov_sym[p * ov + q] = g_ovov[p * ov + q] + g_ovov[q * ov + p];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, ov, 0.0625, b_ov, ov, g_ov_sym, ov, 0.0, g_ov_3, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, o2, 0.0625, b_oo, o2, g_ooov, ov, 1.0, g_ov_3, ov);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, o2, ov, 0.0625, b_ov, ov, g_ooov, ov, 0.0, g_oo_3, o2);
    for (int64_t k_occ = 0; k_occ < o; k_occ++) {
        const double *mk = g_vvov + k_occ * v3;
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, v2, v, 0.0625, bov_i + k_occ * nfit * v, v, mk, v, 1.0, g_vv_3, v2);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v, v2, 0.0625, b_vv, v2, mk, v, 1.0, g_ov_i + k_occ * nfit * v, v);
    }
    for (int64_t P = 0; P < nfit; P++) {
        double *gp = g_act + P * m2;
        const double *goo = g_oo_3 + P * o2;
        const double *gov = g_ov_3 + P * ov;
        const double *gvv = g_vv_3 + P * v2;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++) {
                const double val = goo[i * o + j];
                gp[i * m + j] += val;
                gp[j * m + i] += val;
            }
            const double *gov_ki = g_ov_i + (i * nfit + P) * v;
            for (int64_t a = 0; a < v; a++) {
                const double val = gov[i * v + a] + gov_ki[a];
                gp[i * m + (o + a)] += val;
                gp[(o + a) * m + i] += val;
            }
        }
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++) {
                const double val = gvv[a * v + b];
                gp[(o + a) * m + (o + b)] += val;
                gp[(o + b) * m + (o + a)] += val;
            }
    }
    gdft_arena_free(fm);
    return 0;
}

static int cc_grad_triples_3idx(const gdft_wfn *w, const gdft_blas *bl, int64_t core, int64_t nfit, int64_t o, int64_t v,
    int64_t m, const double *t1, const double *t2, const double *b_oo, const double *b_ov, const double *b_vv,
    const double *e_ooov, const double *e_ovov, double *t_l1, double *t_l2, double *poo, double *pvv, double *g_act) {
    const int64_t o2 = o * o, v2 = v * v, ov = o * v;
    const int triples = 1;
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
        double *tmp_buf = gdft_take((size_t)v3 * sizeof(double));
        double *t2_perm = gdft_take((size_t)(o * v2) * sizeof(double));
        double *e_m1z = gdft_take((size_t)(o * v) * sizeof(double));
        double *c_mz = gdft_take((size_t)(o * v) * sizeof(double));
        double *g_ovov = gdft_take_zeros((size_t)(ov * ov) * sizeof(double));
        double *g_ooov = gdft_take_zeros((size_t)(o2 * ov) * sizeof(double));
        double *g_vvov = gdft_take_zeros((size_t)(o * v3) * sizeof(double));
        if (!w3 || !v3b || !z3 || !bov_i || !ek_vv[0] || !ek_vv[1] || !ek_vv[2]
            || !ek_oo[0] || !ek_oo[1] || !ek_oo[2] || !tmp_buf || !t2_perm
            || !e_m1z || !c_mz || !g_ovov || !g_ooov || !g_vvov) {
            gdft_arena_free(tm);
            return -1;
        }
        if (!w3 || !v3b || !z3 || !bov_i || !ek_vv[0] || !ek_vv[1] || !ek_vv[2]
            || !ek_oo[0] || !ek_oo[1] || !ek_oo[2] || !tmp_buf || !t2_perm) {
            gdft_arena_free(tm);
            return -1;
        }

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
                                    tmp_buf[(d * v + b) * v + c] = ek_vv[kr][(b * v + d) * v + c];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0,
                            t2 + (ip * o + jp) * v2, v, tmp_buf, v2, 0.0, v3b, v2);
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
                                g_ovov[(j * v + b) * ov + k * v + c] += 4.0 * sym * sw * t1[i * v + a];
                                g_ovov[(i * v + a) * ov + k * v + c] += 4.0 * sym * sw * t1[j * v + b];
                                g_ovov[(i * v + a) * ov + j * v + b] += 4.0 * sym * sw * t1[k * v + c];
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
                                    tmp_buf[(y * v + z) * v + d] = ek_vv[kr][(y * v + d) * v + z];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v, v2, 1.0, v3b, v2, tmp_buf, v, 1.0,
                            t_l2 + (ip * o + jp) * v2, v);
                        /* 3-index g_act(o+y, o+d, k_occ, o+z) += 2 * sum_x v3b(x, y, z) * t2(ip, jp; x, d) */
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, v, v, 2.0, v3b, v2, t2 + (ip * o + jp) * v2, v, 0.0, tmp_buf, v);
                        double *gvk = g_vvov + k_occ * v3;
                        for (int64_t y = 0; y < v; y++)
                            for (int64_t z = 0; z < v; z++)
                                for (int64_t d = 0; d < v; d++)
                                    gvk[(y * v + d) * v + z] += tmp_buf[(y * v + z) * v + d];
                        /* Hole part via BLAS-3: t_l2(ip, m1; xy) -= e_m1z * v3b^T, g_ooov += -2 * t2 * v3b */
                        for (int64_t m1 = 0; m1 < o; m1++)
                            memcpy(e_m1z + m1 * v, ek_oo[kr] + (m1 * o + jp) * v, (size_t)v * sizeof(double));
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v2, v, -1.0, e_m1z, v, v3b, v, 1.0, t_l2 + ip * o * v2, v2);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, v2, -2.0, t2 + ip * o * v2, v2, v3b, v, 0.0, c_mz, v);
                        for (int64_t m1 = 0; m1 < o; m1++) {
                            double *gdst = g_ooov + (m1 * o + jp) * ov + k_occ * v;
                            const double *csrc = c_mz + m1 * v;
                            for (int64_t z = 0; z < v; z++) gdst[z] += csrc[z];
                        }
                    }
                }
            }
        }
        const int fst = cc_grad_triples_flush(bl, nfit, o, v, m, b_oo, b_ov, b_vv, bov_i, g_ovov, g_ooov, g_vvov, g_act);
        gdft_arena_free(tm);
        return fst;
    }
    return 0;
}

static int cc_grad_solve_lambda_3idx(const gdft_wfn *w, const gdft_job *job, const gdft_blas *bl, int64_t core,
    int64_t nfit, int64_t o, int64_t v, int maxit, double tol, int linear,
    const double *t1, const double *t2, const double *b_ov, const double *b_vv,
    const double *e_oooo, const double *e_ooov, const double *e_ovov, const double *e_oovv,
    const double *t_l1, const double *t_l2, double *l1, double *l2, double *rl1, double *rl2,
    double *goo, double *gvv) {
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    if (maxit > 0 && o > 0 && v > 0) {
        const gdft_mark lmark = gdft_arena_mark();
        const int64_t ntot = ov + o2v2;
        const int n_diis = (job->cc_diis_max > 0 && job->cc_diis_max <= CC_DIIS_CAP) ? job->cc_diis_max : (job->cc_diis_max > CC_DIIS_CAP ? CC_DIIS_CAP : CC_DIIS);
    double *d_x[CC_DIIS_CAP], *d_e[CC_DIIS_CAP];
        for (int s = 0; s < n_diis; s++) {
            d_x[s] = gdft_take((size_t)ntot * sizeof(double));
            d_e[s] = gdft_take((size_t)ntot * sizeof(double));
        }
        double *xout = gdft_take((size_t)ntot * sizeof(double));
        double *bl2 = gdft_take((size_t)(nfit * v2) * sizeof(double));
        double *ppl_ij = gdft_take((size_t)v2 * sizeof(double));
        double *b_l2 = gdft_take((size_t)(nfit * ov) * sizeof(double));
        int oom = !xout || !bl2 || !ppl_ij || !b_l2;
        for (int s = 0; s < n_diis; s++)
            if (!d_x[s] || !d_e[s]) oom = 1;
        if (oom) {
            gdft_arena_free(lmark);
            return -1;
        }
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
                                        * (2.0 * e_ovov[(k * v + c) * ov + j * v + b] - e_oovv[(k * o + j) * v2 + b * v + c]);
                                    res -= l2[((i * o + k) * v + c) * v + b] * e_oovv[(k * o + j) * v2 + a * v + c];
                                    res -= l2[((k * o + j) * v + a) * v + c] * e_oovv[(i * o + k) * v2 + c * v + b];
                                    res -= l2[((i * o + k) * v + c) * v + a] * e_oovv[(k * o + j) * v2 + b * v + c];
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
            const int slot = diis_cnt < n_diis ? diis_cnt++ : n_diis - 1;
            if (diis_cnt == n_diis && d_x[0] != d_x[n_diis - 1]) {
                double *tx = d_x[0], *te = d_e[0];
                for (int s = 0; s < n_diis - 1; s++) d_x[s] = d_x[s + 1], d_e[s] = d_e[s + 1];
                d_x[n_diis - 1] = tx, d_e[n_diis - 1] = te;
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
    return 0;
}

static void cc_grad_assemble_pdms_3idx(const gdft_job *job, const gdft_blas *bl, int64_t nfit, int64_t o, int64_t v,
    int64_t m, int cisd, const double *t1, const double *t2, const double *l1, const double *l2,
    const double *b_act, const double *b_vv, double *poo, double *pvv, double *pov, double *g_act) {
    const int64_t v2 = v * v, ov = o * v, m2 = m * m;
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
    /* ov-ov block */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double tv = t2[((i * o + j) * v + a) * v + b] + (cisd ? 0.0 : t1[i * v + a] * t1[j * v + b]);
                    const double tv_x = t2[((i * o + j) * v + b) * v + a] + (cisd ? 0.0 : t1[i * v + b] * t1[j * v + a]);
                    const double g_iajb = l2[((i * o + j) * v + a) * v + b] + 2.0 * cisd_invn * (2.0 * tv - tv_x);
                    cc_gact_add(nfit, m, b_act, g_act, i, o + a, j, o + b, g_iajb);
                }
    /* oo-oo block */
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
    /* vv-vv block via direct 3-index BLAS-3: sum_{ij} (L2_ij * B^P_vv * tau_ij^T) -> ZERO v^4 / m^4! */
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
    /* Ring blocks: ov-ov and oo-vv from L2 * T2 via BLAS-3 */
    (void)job;
    const int64_t o2 = o * o;
    if (ov > 0) {
        const gdft_mark rm = gdft_arena_mark();
        double *b_oo_r = gdft_take((size_t)(nfit * o2) * sizeof(double));
        double *b_ov_r = gdft_take((size_t)(nfit * ov) * sizeof(double));
        double *mat_a = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *mat_b = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *btmp = gdft_take((size_t)(nfit * ov) * sizeof(double));
        double *gov = gdft_take_zeros((size_t)(nfit * ov) * sizeof(double));
        double *goo = gdft_take((size_t)(nfit * o2) * sizeof(double));
        double *gvv = gdft_take((size_t)(nfit * v2) * sizeof(double));
        if (b_oo_r && b_ov_r && mat_a && mat_b && btmp && gov && goo && gvv) {
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = b_act + P * m2;
                for (int64_t i = 0; i < o; i++) {
                    memcpy(b_oo_r + (P * o + i) * o, bp + i * m, (size_t)o * sizeof(double));
                    memcpy(b_ov_r + (P * o + i) * v, bp + i * m + o, (size_t)v * sizeof(double));
                }
            }
            /* ov-ov ring: g_ov += 0.0625 * ((b_ov * T_til) * L_til^T + (b_ov * L_til) * T_til^T) */
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            mat_a[(i * v + a) * ov + k * v + c] =
                                2.0 * l2[((i * o + k) * v + a) * v + c] - l2[((i * o + k) * v + c) * v + a];
                            mat_b[(i * v + a) * ov + k * v + c] =
                                2.0 * t2[((i * o + k) * v + a) * v + c] - t2[((i * o + k) * v + c) * v + a];
                        }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, ov, 1.0, b_ov_r, ov, mat_b, ov, 0.0, btmp, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, ov, ov, 0.0625, btmp, ov, mat_a, ov, 1.0, gov, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, ov, 1.0, b_ov_r, ov, mat_a, ov, 0.0, btmp, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, ov, ov, 0.0625, btmp, ov, mat_b, ov, 1.0, gov, ov);
            /* oo-vv ring: s_oovv(i,a;j,b) = -2*LA*TS^T + LB*TD^T, reshaped to (i,j;a,b) */
            double *s_ov = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *s_oovv = gdft_take((size_t)(o2 * v2) * sizeof(double));
            if (s_ov && s_oovv) {
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++) {
                                mat_a[(i * v + a) * ov + k * v + c] = l2[((i * o + k) * v + a) * v + c];
                                mat_b[(i * v + a) * ov + k * v + c] =
                                    t2[((i * o + k) * v + c) * v + a] + t2[((i * o + k) * v + a) * v + c];
                            }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, -2.0, mat_a, ov, mat_b, ov, 0.0, s_ov, ov);
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t k = 0; k < o; k++)
                            for (int64_t c = 0; c < v; c++) {
                                mat_a[(i * v + a) * ov + k * v + c] = l2[((i * o + k) * v + c) * v + a];
                                mat_b[(i * v + a) * ov + k * v + c] =
                                    t2[((i * o + k) * v + c) * v + a] - t2[((i * o + k) * v + a) * v + c];
                            }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov, ov, ov, 1.0, mat_a, ov, mat_b, ov, 1.0, s_ov, ov);
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++)
                                s_oovv[((i * o + j) * v + a) * v + b] = s_ov[(i * v + a) * ov + j * v + b];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v2, o2, 0.0625, b_oo_r, o2, s_oovv, v2, 0.0, gvv, v2);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, o2, v2, 0.0625, b_vv, v2, s_oovv, v2, 0.0, goo, o2);
                for (int64_t P = 0; P < nfit; P++) {
                    double *gp = g_act + P * m2;
                    for (int64_t i = 0; i < o; i++) {
                        for (int64_t j = 0; j < o; j++) {
                            const double val = goo[(P * o + i) * o + j];
                            gp[i * m + j] += val;
                            gp[j * m + i] += val;
                        }
                        for (int64_t a = 0; a < v; a++) {
                            const double val = gov[(P * o + i) * v + a];
                            gp[i * m + (o + a)] += val;
                            gp[(o + a) * m + i] += val;
                        }
                    }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const double val = gvv[(P * v + a) * v + b];
                            gp[(o + a) * m + (o + b)] += val;
                            gp[(o + b) * m + (o + a)] += val;
                        }
                }
            }
        }
        gdft_arena_free(rm);
    }

}

int cc_grad_core(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind_i, int64_t core,
    int64_t o, int64_t v, const double *t1, const double *t2, const double *eri_unused, double *grad) {
    (void)eri_unused;
    const cc_grad_kind kind = (cc_grad_kind)kind_i;
    if (!w || !job || !mol || !w->dfb || w->df.pack || !grad)
        return -1;
    if (kind == CC_GRAD_CCSD)
        return cc_grad_ccsd_exact(w, job, mol, core, o, v, t1, t2, grad);
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nfit = w->df.nfit;
    const int64_t m = o + v, m2 = m * m, o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int linear = (kind >= CC_GRAD_QCISD);
    const int cisd = (kind == CC_GRAD_CISD);
    const int triples = (kind == CC_GRAD_CCSD_T || kind == CC_GRAD_QCISD_T || kind == CC_GRAD_MP4_SDTQ);
    const int is_mp = (kind >= CC_GRAD_MP3);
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

    if (!b_act || !g_act || !b_oo || !b_ov || !b_vv || !l1 || !l2 || !rl1 || !rl2
        || !t_l1 || !t_l2 || !goo || !gvv || !poo || !pvv || !pov
        || gdft_df_bpq(bl, job, nfit, n, nmo, core, m, w->dfb, w->C_f, b_act) != 0) {
        gdft_arena_free(top);
        return -1;
    }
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
    double *e_oovv = gdft_take((size_t)(o2 * v2) * sizeof(double));
    if (!e_oooo || !e_ooov || !e_ovov || !e_oovv) {
        gdft_arena_free(top);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, e_ooov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, e_ovov, ov);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv, v2);

    if (triples && o > 0 && v > 0
        && cc_grad_triples_3idx(w, bl, core, nfit, o, v, m, t1, t2, b_oo, b_ov, b_vv, e_ooov, e_ovov, t_l1, t_l2, poo, pvv, g_act) != 0) {
        gdft_arena_free(top);
        return -1;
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

    if (maxit > 0 && o > 0 && v > 0
        && cc_grad_solve_lambda_3idx(w, job, bl, core, nfit, o, v, maxit, tol, linear, t1, t2, b_ov, b_vv,
            e_oooo, e_ooov, e_ovov, e_oovv, t_l1, t_l2, l1, l2, rl1, rl2, goo, gvv) != 0) {
        gdft_arena_free(top);
        return -1;
    }

    cc_grad_assemble_pdms_3idx(job, bl, nfit, o, v, m, cisd, t1, t2, l1, l2, b_act, b_vv, poo, pvv, pov, g_act);

    const int st = cc_grad_finish_3idx(w, job, mol, core, o, v, poo, pvv, pov, b_act, g_act, grad);
    gdft_arena_free(top);
    return st;
}

int gdft_posthf_cc_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mol, int kind, double *e_corr,
    double *grad) {
    GDFT_SPAN_STAGE(sp_ccg, "cc", "cc_grad");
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
