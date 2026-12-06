#include "../../../include/gdft/gdft_api.h"
#include "gdft_pg.h"
#include "priv.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static void mdl_free(mdl_t *m) {
    gdft_tric_free(&m->tric);
    free(m->ic), free(m->hess), free(m->q), free(m->q_prev), free(m->g), free(m->g_prev), free(m->pg);
    free(m->crd), free(m->dq), free(m->eig), free(m->diis_q), free(m->diis_g), free(m->diis_e), free(m->ts_mode);
    m->ic = NULL, m->hess = m->q = m->q_prev = m->g = m->g_prev = m->pg = NULL;
    m->crd = NULL, m->dq = m->eig = m->diis_q = m->diis_g = m->diis_e = m->ts_mode = NULL;
    m->diis_n = 0, m->n_bfgs = 0, m->has_ts_mode = 0;
}

static void mdl_coords(const mdl_t *m, gdft_coord *crd) {
    for (int i = 0; i < m->nq; i++) {
        crd[i] = (gdft_coord) { .kind = GDFT_IC_CART, .at = { i / 3, i % 3 } };
        if (!m->ic)
            continue;
        if (m->ic[i].kind == OPT_IC_TRANS || m->ic[i].kind == OPT_IC_ROT) {
            crd[i].kind = GDFT_IC_CART;
            crd[i].at[0] = m->ic[i].at[0];
            crd[i].at[1] = m->ic[i].at[1];
        } else {
            crd[i].kind = m->ic[i].kind;
            memcpy(crd[i].at, m->ic[i].at, sizeof(crd[i].at));
        }
    }
}

/* storage of the record of a step, once the coordinates are known */
static int mdl_record(mdl_t *m) {
    const size_t nq = (size_t)m->nq;
    m->crd = malloc(nq * sizeof(*m->crd)), m->dq = calloc(nq, sizeof(double)), m->eig = calloc(nq, sizeof(double));
    m->diis_q = calloc((size_t)OPT_DIIS_MAX * nq, sizeof(double));
    m->diis_g = calloc((size_t)OPT_DIIS_MAX * nq, sizeof(double));
    m->diis_e = calloc((size_t)OPT_DIIS_MAX, sizeof(double));
    m->ts_mode = calloc(nq, sizeof(double));
    m->diis_n = 0, m->n_bfgs = 0, m->has_ts_mode = 0;
    if (!m->crd || !m->dq || !m->eig || !m->diis_q || !m->diis_g || !m->diis_e || !m->ts_mode)
        return -1;
    mdl_coords(m, m->crd);
    return 0;
}

/* b (nq, dof), gi = (b^T b)^+ (dof, dof); returns the rank. */
static void mdl_init(mdl_t *m, const gdft_job *job, const double *x, int internals) {
    GDFT_SPAN_FN("drv");
    mdl_free(m);
    const int natm = m->natm, dof = m->dof;
    const gdft_mark amark = gdft_arena_mark();
    double *proj = gdft_take((size_t)(dof * dof) * sizeof(double));
    const int nvib = opt_rigid_proj(natm, x, proj);
    gdft_arena_free(amark);
    m->nq = internals && !job->opt_cart && natm > 1 ? gdft_ic_init_tric(natm, job->z, x, &m->ic, &m->tric) : 0;
    if (m->nq) {
        const gdft_mark bmark = gdft_arena_mark();
        double *q = gdft_take((size_t)m->nq * sizeof(double)), *b = gdft_take((size_t)m->nq * (size_t)dof * sizeof(double));
        double *gi = gdft_take((size_t)(dof * dof) * sizeof(double));
        if (bmat_pinv(m, x, q, b, gi) < nvib)
            m->nq = 0;
        gdft_arena_free(bmark);
    }
    if (!m->nq) {
        free(m->ic);
        m->ic = NULL;
        m->nq = dof;
    }
    const size_t nq = (size_t)m->nq;
    m->hess = calloc(nq * nq, sizeof(double));
    m->q = calloc(nq, sizeof(double)), m->q_prev = calloc(nq, sizeof(double));
    m->g = calloc(nq, sizeof(double)), m->g_prev = calloc(nq, sizeof(double)), m->pg = calloc(nq, sizeof(double));
    for (int i = 0; i < m->nq; i++)
        m->hess[i * nq + i] = m->ic ? gdft_ic_fc(&m->ic[i]) : 1.0;
    mdl_record(m);
}

/* model of a stored state; the coordinates are restored, not rebuilt from the current geometry */
static int mdl_load(mdl_t *m, const gdft_ckopt *o) {
    mdl_free(m);
    const size_t nq = (size_t)o->nq;
    if (o->nq <= 0 || (o->internals ? o->icsize != (int)sizeof(gdft_ic) || !o->ic : o->nq != m->dof))
        return -1;
    m->nq = o->nq;
    m->hess = malloc(nq * nq * sizeof(double));
    m->q = calloc(nq, sizeof(double)), m->q_prev = malloc(nq * sizeof(double));
    m->g = calloc(nq, sizeof(double)), m->g_prev = malloc(nq * sizeof(double)), m->pg = calloc(nq, sizeof(double));
    if (o->internals)
        m->ic = malloc(nq * sizeof(gdft_ic));
    if (!m->hess || !m->q || !m->q_prev || !m->g || !m->g_prev || (o->internals && !m->ic))
        return -1;
    memcpy(m->hess, o->hess, nq * nq * sizeof(double));
    memcpy(m->q_prev, o->q_prev, nq * sizeof(double));
    memcpy(m->g_prev, o->g_prev, nq * sizeof(double));
    if (o->internals)
        memcpy(m->ic, o->ic, nq * sizeof(gdft_ic));
    return mdl_record(m);
}

/* copy of the model and geometry; the scalar members are set by the caller */
static int mdl_store(const mdl_t *m, const double *at, gdft_ckopt *o) {
    gdft_ckopt_free(o);
    const size_t nq = (size_t)m->nq;
    o->nq = m->nq, o->internals = m->ic != NULL, o->icsize = (int)sizeof(gdft_ic);
    o->hess = malloc(nq * nq * sizeof(double));
    o->q_prev = malloc(nq * sizeof(double)), o->g_prev = malloc(nq * sizeof(double));
    o->at = malloc((size_t)m->dof * sizeof(double));
    if (m->ic)
        o->ic = malloc(nq * sizeof(gdft_ic));
    if (!o->hess || !o->q_prev || !o->g_prev || !o->at || (m->ic && !o->ic))
        return gdft_ckopt_free(o), -1;
    memcpy(o->hess, m->hess, nq * nq * sizeof(double));
    memcpy(o->q_prev, m->q_prev, nq * sizeof(double));
    memcpy(o->g_prev, m->g_prev, nq * sizeof(double));
    memcpy(o->at, at, (size_t)m->dof * sizeof(double));
    if (m->ic)
        memcpy(o->ic, m->ic, nq * sizeof(gdft_ic));
    return 0;
}

int gdft_opt_coords(const gdft_job *job, int cap, gdft_coord *crd, double *q) {
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    double *x = malloc((size_t)dof * sizeof(double));
    if (!x || natm <= 0)
        return free(x), -1;
    mdl_t m = { .bl = job->bl, .natm = natm, .dof = dof, .hess_upd = job->opt_hess_upd };
    const gdft_ckopt *keep = job->opt_restart && job->ck ? &job->ck->opt : NULL;
    for (int i = 0; i < dof; i++)
        x[i] = (double)(keep && keep->at ? keep->at[i] : job->xyz[i]);
    int nq = -1;
    if (job->opt_restart ? keep && keep->at && !mdl_load(&m, keep) : (mdl_init(&m, job, x, 1), m.crd != NULL)) {
        nq = m.nq;
        if (nq <= cap) {
            mdl_coords(&m, crd);
            if (m.ic)
                gdft_ic_bmat(m.ic, nq, natm, x, q, NULL);
            else
                memcpy(q, x, (size_t)dof * sizeof(double));
        }
    }
    mdl_free(&m);
    free(x);
    return nq;
}

/* Project a 3*natm Cartesian vector (gradient or centered coordinates) onto the initial Abelian point group. */
static void opt_sym_vec(const gdft_pg_orb *pgo, double *v) {
    if (!pgo || pgo->nabel <= 1)
        return;
    const int natm = pgo->natm, ng = pgo->nabel;
    const double inv = 1.0 / (double)ng;
    double *tmp = malloc((size_t)(3 * natm) * sizeof(double));
    if (!tmp)
        return;
    memset(tmp, 0, (size_t)(3 * natm) * sizeof(double));
    for (int g = 0; g < ng; g++) {
        const double *R = pgo->r_mat + g * 9;
        const int *perm = pgo->perm + g * natm;
        for (int A = 0; A < natm; A++) {
            const int B = perm[A];
            const double *vB = v + 3 * B;
            double *tA = tmp + 3 * A;
            for (int a = 0; a < 3; a++)
                tA[a] += (double)R[0 * 3 + a] * vB[0] + (double)R[1 * 3 + a] * vB[1] + (double)R[2 * 3 + a] * vB[2];
        }
    }
    for (int i = 0; i < 3 * natm; i++)
        v[i] = inv * tmp[i];
    free(tmp);
}

int gdft_opt_run(const gdft_job *job, double *xyz_out, gdft_opt_trace trace, void *ctx, gdft_res *res) {
    if (job && job->opt_hess_upd == 4 && !trace) {
        gdft_opt_gpr_cfg gcfg = { .max_steps = job->opt_maxit > 0 ? job->opt_maxit : GDFT_OPT_MAXIT, .ts = job->opt_ts };
        return gdft_opt_gpr_run(job, &gcfg, xyz_out, res);
    }
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 0)
        return -1;
    double *g_user = res->grad;
    gdft_prop *prop = res->prop;
    gdft_state *states = res->states;
    const int state_cap = res->state_cap;
    memset(res, 0, sizeof(*res));
    res->grad = g_user, res->prop = prop;
    res->states = states, res->state_cap = state_cap;
    double *vec = calloc((size_t)(4 * dof), sizeof(double));
    double *xyz = vec, *next = vec + dof, *g_proj = vec + 2 * dof, *g_cart = vec + 3 * dof;
    /* the job interface takes the geometry and returns the gradient and energy in double */
    double *wide = calloc((size_t)(3 * dof), sizeof(double));
    double *at = wide, *got = wide + dof, *last = wide + 2 * dof;
    double *proj = malloc((size_t)(dof * dof) * sizeof(double));
    for (int i = 0; i < dof; i++)
        at[i] = job->xyz[i], xyz[i] = (double)job->xyz[i];
    double *qst_tang = NULL;
    if (!job->opt_restart && (job->opt_ts == 2 || job->opt_ts == 3) && job->qst_xyz2) {
        /* Peng-Schlegel QST2/QST3: Kabsch-align endpoints, maximize along transit curve, hand off TS tangent. */
        double *x_p = malloc((size_t)dof * sizeof(double));
        double *x_m = malloc((size_t)dof * sizeof(double));
        double *qpt = malloc((size_t)dof * sizeof(double));
        double *qg = malloc((size_t)dof * sizeof(double));
        qst_tang = calloc((size_t)dof, sizeof(double));
        if (x_p && x_m && qpt && qg && qst_tang) {
            gdft_geom_kabsch(natm, job->xyz, job->qst_xyz2, x_p);
            if (job->opt_ts == 3 && job->qst_xyz3) {
                double *x_g = malloc((size_t)dof * sizeof(double));
                if (x_g) {
                    gdft_geom_kabsch(natm, job->xyz, job->qst_xyz3, x_g);
                    for (int i = 0; i < dof; i++)
                        x_m[i] = 2.0 * x_g[i] - 0.5 * (job->xyz[i] + x_p[i]);
                    free(x_g);
                } else {
                    for (int i = 0; i < dof; i++)
                        x_m[i] = 0.5 * (job->xyz[i] + x_p[i]);
                }
            } else {
                for (int i = 0; i < dof; i++)
                    x_m[i] = 0.5 * (job->xyz[i] + x_p[i]);
            }
            double t_lo = 0.15, t_hi = 0.85, t_best = 0.5, e_best = -1e30;
            double t_cur = 0.5;
            for (int iter = 0; iter < 4; iter++) {
                const double omt = 1.0 - t_cur;
                double tnorm = 0.0;
                for (int i = 0; i < dof; i++) {
                    qpt[i] = omt * omt * job->xyz[i] + 2.0 * t_cur * omt * x_m[i] + t_cur * t_cur * x_p[i];
                    const double dx = 2.0 * omt * (x_m[i] - job->xyz[i]) + 2.0 * t_cur * (x_p[i] - x_m[i]);
                    qst_tang[i] = dx;
                    tnorm += dx * dx;
                }
                tnorm = sqrt(tnorm);
                gdft_job qp = *job;
                qp.xyz = qpt;
                gdft_res qr = { .grad = qg };
                if (gdft_job_run(&qp, GDFT_FORCE, NULL, &qr) != 0 || qr.scf_unconv)
                    break;
                if (qr.energy > e_best)
                    e_best = qr.energy, t_best = t_cur;
                double dEdt = 0.0;
                for (int i = 0; i < dof; i++)
                    dEdt += qg[i] * qst_tang[i];
                if (fabs(dEdt) < 1e-3 * (tnorm > 1.0 ? tnorm : 1.0))
                    break;
                if (dEdt > 0.0)
                    t_lo = t_cur;
                else
                    t_hi = t_cur;
                t_cur = 0.5 * (t_lo + t_hi);
            }
            const double omt = 1.0 - t_best;
            double tnorm = 0.0;
            for (int i = 0; i < dof; i++) {
                at[i] = omt * omt * job->xyz[i] + 2.0 * t_best * omt * x_m[i] + t_best * t_best * x_p[i];
                xyz[i] = at[i];
                qst_tang[i] = 2.0 * omt * (x_m[i] - job->xyz[i]) + 2.0 * t_best * (x_p[i] - x_m[i]);
                tnorm += qst_tang[i] * qst_tang[i];
            }
            tnorm = sqrt(tnorm);
            if (tnorm > 1e-10)
                for (int i = 0; i < dof; i++)
                    qst_tang[i] /= tnorm;
            else
                free(qst_tang), qst_tang = NULL;
        }
        free(x_p), free(x_m), free(qpt), free(qg);
    } else if (!job->opt_restart && job->opt_ts == 3 && job->qst_xyz3) {
        for (int i = 0; i < dof; i++)
            at[i] = job->qst_xyz3[i], xyz[i] = (double)at[i];
    }
    mdl_t m = { .bl = job->bl, .natm = natm, .dof = dof, .hess_upd = job->opt_hess_upd };
    gdft_pg_orb pgo = { 0 };
    const int use_pg = (!job->opt_ts && !job->opt_restart && !job->opt_conical && job->nmods == 0
        && gdft_pg_orbits(natm, job->z, xyz, job->bl, GDFT_PG_TOL, &pgo) == 0 && pgo.nabel > 1);
    double pg_com[3] = { 0.0, 0.0, 0.0 };
    if (use_pg) {
        double mtot = 0.0;
        for (int a = 0; a < natm; a++) {
            const double ma = (double)gdft_pg_mass(job->z[a]);
            mtot += ma;
            for (int k = 0; k < 3; k++)
                pg_com[k] += ma * at[3 * a + k];
        }
        if (mtot > 0.0)
            for (int k = 0; k < 3; k++)
                pg_com[k] /= mtot;
    }
    gdft_warm warm = { NULL, 0 };
    const double oc = job->opt_conv > 0.0 ? job->opt_conv : 1.0;
    const double trmin = oc * GDFT_OPT_DMAX;
    const double tight_fmax = 4.0 * oc * GDFT_OPT_FMAX;
    const double tight_err = 0.1 * oc * GDFT_OPT_FMAX;
    const double gdiis_gmax = 10.0 * oc * GDFT_OPT_FMAX;
    const double trmax_auto = 0.35 * sqrt((double)dof / 3.0);
    const double trmax = job->opt_maxstep > 0.0 ? job->opt_maxstep : (trmax_auto < 0.8 ? 0.8 : (trmax_auto > 1.2 ? 1.2 : trmax_auto));
    const double tr0 = 0.3 * sqrt((double)dof / 9.0);
    double trust = (tr0 < 0.3 ? 0.3 : (tr0 > 0.5 ? 0.5 : tr0));
    if (trust > trmax)
        trust = trmax;
    double pred = 0.0, fmax = 1.0;
    double e_last = 0.0, e_best = 1e30;
    double *at_best = malloc((size_t)dof * sizeof(double));
    double *g_best = calloc((size_t)dof, sizeof(double));
    double *d_best = NULL;
    int64_t d_best_sz = 0;
    int total_scf = 0, converged = 0, nstep = 0, status = 0, update = 0, clamped = 0, done = 0, n_reject = 0;
    const int maxit = job->opt_maxit > 0 ? job->opt_maxit : GDFT_OPT_MAXIT;
    gdft_ckopt *keep = job->ck ? &job->ck->opt : NULL;
    if (job->opt_restart) {
        if (!keep || !keep->at || mdl_load(&m, keep)) {
            status = -1;
        } else {
            for (int i = 0; i < dof; i++)
                at[i] = keep->at[i], xyz[i] = (double)at[i];
            if (m.ic) {
                for (int i = 0; i < m.nq; i++)
                    if (m.ic[i].kind == OPT_IC_TRANS || m.ic[i].kind == OPT_IC_ROT) {
                        gdft_tric_init_ref(&m.tric, natm, job->z, xyz);
                        break;
                    }
            }
            done = keep->nstep, update = keep->update, clamped = keep->clamped;
            trust = keep->trust, pred = keep->pred, fmax = keep->fmax, e_last = keep->e_last;
        }
    } else {
        if (keep)
            gdft_ckopt_free(keep);
        mdl_init(&m, job, xyz, 1);
        if (qst_tang)
            mdl_seed_ts_tangent(&m, xyz, qst_tang);
    }
    free(qst_tang);
    if (trust > trmax)
        trust = trmax;
    memcpy(last, at, (size_t)dof * sizeof(double));
    if (at_best)
        memcpy(at_best, at, (size_t)dof * sizeof(double));
    for (nstep = done + 1; !status && nstep <= done + maxit; nstep++) {
        GDFT_SPAN(sp, "drv", "opt_step");
        GDFT_SPAN_ARG(sp, "step", nstep);
        gdft_job pt = *job;
        pt.xyz = at;
        if (nstep > 1 && fmax < tight_fmax && (pt.scf_err == 0.0 || pt.scf_err > (double)tight_err))
            pt.scf_err = (double)tight_err;
        const int want_fc = job->opt_calcfc == 2 || (job->opt_calcfc == 1 && nstep == 1);
        double *h_cart = want_fc ? calloc((size_t)(dof * dof), sizeof(double)) : NULL;
        double *dipd = want_fc ? calloc((size_t)(3 * dof), sizeof(double)) : NULL;
        gdft_freq freq_buf = { .hess = h_cart, .dipd = dipd };
        gdft_res one = { .grad = got, .freq = want_fc ? &freq_buf : NULL, .states = states, .state_cap = state_cap, .prop = res->prop };
        if ((want_fc && (!h_cart || !dipd)) || gdft_job_run(&pt, want_fc ? GDFT_FREQ : GDFT_FORCE, &warm, &one) != 0) {
            free(h_cart), free(dipd);
            status = -1;
            break;
        }
        if (one.scf_unconv) { /* no gradient, so the optimization ends at this geometry */
            memcpy(last, at, (size_t)dof * sizeof(double));
            res->energy = one.energy, res->scf_unconv += 1, total_scf += one.iters;
            res->s2 = one.s2, res->s2a = one.s2a;
            if (trace) {
                const gdft_opt_step info = { .step = nstep, .maxstep = job->opt_maxtot > 0 ? job->opt_maxtot : done + maxit, .iters = one.iters, .scf_unconv = 1, .res = &one, .opt_conv = job->opt_conv > 0.0 ? job->opt_conv : 1.0, .energy = one.energy, .xyz = last };
                trace(ctx, &info);
            }
            break;
        }
        if (use_pg)
            opt_sym_vec(&pgo, got);
        memcpy(last, at, (size_t)dof * sizeof(double));
        for (int i = 0; i < dof; i++)
            g_cart[i] = (double)got[i];
        total_scf += one.iters;
        res->ck_fail += one.ck_fail;
        res->scf_unconv += one.scf_unconv;
        for (int s = 0; s < GDFT_ST_COUNT; s++)
            res->stage_ms[s] += one.stage_ms[s];
        res->energy = one.energy;
        res->s2 = one.s2, res->s2a = one.s2a;
        res->energy_root = one.energy_root;
        res->nmo = one.nmo, res->s_kept = one.s_kept, res->s_dropped = one.s_dropped;
        res->scf_rmsd = one.scf_rmsd, res->scf_etol = one.scf_etol;
        res->n_ex = one.n_ex, res->has_osc = one.has_osc, res->td_unconv = one.td_unconv;
        res->grad_max = one.grad_max;
        /* there is no gradient of a root that did not converge */
        if (one.td_unconv)
            break;
        double value = job->root > 0 ? one.energy_root : one.energy;
        if (job->opt_conical) {
            const int hi = job->root > 1 ? job->root : 1, lo = hi - 1;
            double *glo = calloc((size_t)dof, sizeof(double));
            if (glo) {
                gdft_job jlo = pt;
                jlo.root = lo;
                gdft_res rlo = { .grad = glo, .states = states, .state_cap = state_cap };
                if (gdft_job_run(&jlo, GDFT_FORCE, &warm, &rlo) == 0) {
                    const double elo = lo > 0 ? rlo.energy_root : rlo.energy;
                    const double de_ci = value - elo, ad = fabs(de_ci), sig = 3.5, alp = 0.02;
                    value = 0.5 * (value + elo) + sig * (de_ci * de_ci) / (ad + alp);
                    const double sgn = de_ci >= 0.0 ? 1.0 : -1.0;
                    const double df = sig * sgn * (ad * (ad + 2.0 * alp)) / ((ad + alp) * (ad + alp));
                    for (int i = 0; i < dof; i++) {
                        got[i] = 0.5 * (got[i] + glo[i]) + df * (got[i] - glo[i]);
                        g_cart[i] = (double)got[i];
                    }
                }
                free(glo);
            }
        }
        opt_rigid_proj(natm, xyz, proj);
        opt_matmul(dof, dof, 1, proj, g_cart, g_proj);
        double frms = 0.0, w_upd = 1.0;
        const double de = nstep > 1 ? (double)(value - e_last) : 0.0, depred = nstep > 1 ? pred : 0.0;
        const double pred_floor = 0.05 * fmax * trmin;
        if (job->opt_ts) {
            if (nstep > 1 && fabs(pred) > pred_floor) {
                const double ratio = (double)(value - e_last) / pred;
                if (ratio < -0.5 || ratio > 2.5) {
                    trust = 0.7 * trust > trmin ? 0.7 * trust : trmin;
                    w_upd = 0.5;
                } else if (ratio > 0.5 && ratio < 1.5 && clamped) {
                    trust = 1.3 * trust < trmax ? 1.3 * trust : trmax;
                }
            }
        } else if (nstep > 1 && pred < -pred_floor) {
            const double ratio = (double)(value - e_last) / pred;
            if (ratio < 0.0) {
                trust = 0.35 * trust > trmin ? 0.35 * trust : trmin;
            } else if (ratio < 0.25) {
                trust = 0.5 * trust > trmin ? 0.5 * trust : trmin;
            } else if (ratio > 0.75 && clamped) {
                trust = 1.5 * trust < trmax ? 1.5 * trust : trmax;
            }
        }
        const double reject_tol = 0.25 * fabs(pred) > 1e-3 ? 0.25 * fabs(pred) : 1e-3;
        const int reject = (!job->opt_ts && nstep > 1 && n_reject < 2 && value > e_best + reject_tol && at_best != NULL);
        if (reject)
            n_reject++;
        else
            n_reject = 0;
        if (!job->opt_ts && value < e_best) {
            e_best = value;
            if (at_best)
                memcpy(at_best, at, (size_t)dof * sizeof(double));
            if (g_best)
                memcpy(g_best, g_proj, (size_t)dof * sizeof(double));
            if (warm.dens && warm.size > 0) {
                if (warm.size > d_best_sz) {
                    free(d_best);
                    d_best = malloc((size_t)warm.size * sizeof(double));
                    d_best_sz = d_best ? warm.size : 0;
                }
                if (d_best)
                    memcpy(d_best, warm.dens, (size_t)warm.size * sizeof(double));
            }
        }
        if (reject) {
            trust = 0.35 * trust > trmin ? 0.35 * trust : trmin;
            update = 0;
            m.diis_n = 0;
            if (d_best && warm.dens && warm.size > 0 && warm.size <= d_best_sz)
                memcpy(warm.dens, d_best, (size_t)warm.size * sizeof(double));
        }
        e_last = value;
        if (m.ic && gdft_ic_stale_tric(m.ic, &m.tric, m.nq, xyz)) {
            mdl_init(&m, job, xyz, 1);
            update = 0;
        }
        if (want_fc && h_cart) {
            mdl_set_cart_hess(&m, xyz, h_cart);
            update = 0;
        }
        free(h_cart), free(dipd);
        if (reject) {
            /* 1D cubic Hermite overshoot interpolation between best and current geometry */
            double alpha = 0.5;
            if (g_best) {
                double g0 = 0.0, g1 = 0.0;
                for (int i = 0; i < dof; i++) {
                    const double dx = xyz[i] - (double)at_best[i];
                    g0 += g_best[i] * dx, g1 += g_proj[i] * dx;
                }
                const double df = (double)(value - e_best);
                const double d1 = g0 + g1 - 3.0 * df;
                const double disc = d1 * d1 - g0 * g1;
                const double d2 = sqrt(disc > 0.0 ? disc : 0.0);
                const double den = g1 - g0 + 2.0 * d2;
                if (fabs(den) > 1e-10) {
                    const double a_cub = 1.0 - (g1 + d2 - d1) / den;
                    if (isfinite(a_cub))
                        alpha = a_cub < 0.1 ? 0.1 : (a_cub > 0.75 ? 0.75 : a_cub);
                }
            }
            for (int i = 0; i < dof; i++)
                next[i] = (double)at_best[i] + alpha * (xyz[i] - (double)at_best[i]);
            pred = 0.0;
            clamped = 1;
        } else {
            pred = mdl_step(&m, xyz, g_proj, value, update, w_upd, job->opt_ts, trust, gdiis_gmax, next, &clamped);
        }
        update = 1;
        const int nf = m.ic ? m.nq : dof;
        const double *fv = m.ic ? m.pg : g_proj;
        fmax = 0.0, frms = 0.0;
        for (int i = 0; i < nf; i++) {
            fmax = fabs(fv[i]) > fmax ? fabs(fv[i]) : fmax;
            frms += fv[i] * fv[i] / nf;
        }
        double dmax = 0.0, drms = 0.0;
        if (m.ic) {
            for (int i = 0; i < m.nq; i++) {
                dmax = fabs(m.dq[i]) > dmax ? fabs(m.dq[i]) : dmax;
                drms += m.dq[i] * m.dq[i] / m.nq;
            }
        } else {
            for (int i = 0; i < dof; i++) {
                const double d = next[i] - xyz[i];
                dmax = fabs(d) > dmax ? fabs(d) : dmax;
                drms += d * d / dof;
            }
        }
        converged = fmax < oc * GDFT_OPT_FMAX && sqrt(frms) < oc * GDFT_OPT_FRMS && dmax < oc * GDFT_OPT_DMAX && sqrt(drms) < oc * GDFT_OPT_DRMS;
        GDFT_COUNTER("opt_e", value);
        GDFT_COUNTER("opt_fm", (double)fmax);
        GDFT_COUNTER("opt_fr", (double)sqrt(frms));
        GDFT_COUNTER("opt_dm", (double)dmax);
        GDFT_COUNTER("opt_dr", (double)sqrt(drms));
        GDFT_COUNTER("opt_tr", (double)trust);
        if (nstep > 1)
            GDFT_COUNTER("opt_de", (double)de);
        GDFT_COUNTER("opt_lam", (double)m.lambda);
        gdft_trc_flush();
        if (trace) {
            const gdft_opt_model model = { .nq = m.nq, .neig = m.neig, .nbx = m.nbx, .crd = m.crd, .q = m.q, .grad = m.g, .dq = m.dq, .hess = m.hess, .eig = m.eig, .bx_cart = m.bx_cart, .bx_int = m.bx_int, .lambda = m.lambda, .trust = trust, .scale = m.scale, .pred = m.pred, .de = de, .depred = depred };
            const gdft_opt_step info = { .step = nstep, .maxstep = job->opt_maxtot > 0 ? job->opt_maxtot : done + maxit, .converged = converged, .model = &model, .res = &one, .iters = one.iters, .scf_unconv = one.scf_unconv, .energy = res->energy, .energy_root = res->energy_root, .n_ex = one.n_ex, .has_osc = one.has_osc, .states = states, .fmax = fmax, .frms = sqrt(frms), .dmax = dmax, .drms = sqrt(drms), .xyz = last, .grad = got, .opt_conv = oc };
            trace(ctx, &info);
        }
        /* the double geometry accumulates the steps, so rounding does not build up over an optimization */
        if (!converged) {
            for (int i = 0; i < dof; i++)
                at[i] += (double)(next[i] - xyz[i]);
            if (use_pg) {
                for (int a = 0; a < natm; a++)
                    for (int k = 0; k < 3; k++)
                        at[3 * a + k] -= pg_com[k];
                opt_sym_vec(&pgo, at);
                for (int a = 0; a < natm; a++)
                    for (int k = 0; k < 3; k++)
                        at[3 * a + k] += pg_com[k];
            }
            for (int i = 0; i < dof; i++)
                xyz[i] = (double)at[i];
        }
        if (keep) {
            if (mdl_store(&m, at, keep)) {
                res->ck_fail++;
            } else {
                keep->nstep = nstep, keep->converged = converged, keep->update = update, keep->clamped = clamped;
                keep->trust = trust, keep->pred = pred, keep->fmax = fmax, keep->e_last = e_last;
            }
            gdft_ck_write(job, res);
        }
        if (converged)
            break;
    }
    gdft_pg_orbits_free(&pgo);
    free(at_best), free(g_best), free(d_best);
    memcpy(xyz_out, last, (size_t)dof * sizeof(double));
    if (g_user)
        memcpy(g_user, got, (size_t)dof * sizeof(double));
    res->steps = nstep > done + maxit ? done + maxit : nstep;
    res->converged = converged;
    res->iters = total_scf;
    mdl_free(&m);
    free(vec), free(wide), free(proj), free(warm.dens);
    return status;
}

/* Matérn-5/2 Gradient-Enhanced Gaussian Process Regression (Cholesky Kriging) for RFO-GPR. */

static void matern52_eval(int dim, const double *a, const double *b, double ell, double sf2,
    double *k_val, double *dk_da, double *d2k_dadb) {
    const double s5 = 2.2360679774997896964; /* sqrt(5) */
    const double inv_l = 1.0 / ell;
    const double inv_l2 = inv_l * inv_l;
    double r2 = 0.0;
    for (int i = 0; i < dim; i++) {
        const double d = a[i] - b[i];
        r2 += d * d;
    }
    const double r = sqrt(r2);
    const double u = s5 * r * inv_l;
    const double eu = exp(-u);
    const double c1 = 1.0 + u;
    const double f_grad = (5.0 / 3.0) * sf2 * inv_l2 * eu;
    if (k_val)
        *k_val = sf2 * (1.0 + u + (5.0 / 3.0) * r2 * inv_l2) * eu;
    if (dk_da) {
        for (int i = 0; i < dim; i++)
            dk_da[i] = -f_grad * c1 * (a[i] - b[i]);
    }
    if (d2k_dadb) {
        /* d^2 k(a, b) / (da_i db_j) = (5 sf2 / (3 l^2)) exp(-u) [ (1+u) delta_ij - (5 / l^2) (a_i - b_i)(a_j - b_j) ] */
        for (int i = 0; i < dim; i++) {
            const double di = a[i] - b[i];
            for (int j = 0; j < dim; j++) {
                const double dj = a[j] - b[j];
                double val = -5.0 * inv_l2 * di * dj;
                if (i == j)
                    val += c1;
                d2k_dadb[i * dim + j] = f_grad * val;
            }
        }
    }
}

/* Dense Cholesky factorization A = L L^T (row-major lower triangle L); returns 0 on success. */
static int gpr_cholesky(int n, const double *A, double *L) {
    memset(L, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (int k = 0; k < j; k++)
                s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1.0e-15 || !isfinite(s))
                    return -1;
                L[i * n + i] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return 0;
}

static void gpr_solve_l(int n, const double *L, const double *b, double *x) {
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int j = 0; j < i; j++)
            s -= L[i * n + j] * x[j];
        x[i] = s / L[i * n + i];
    }
}

static void gpr_solve_lt(int n, const double *L, const double *b, double *x) {
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++)
            s -= L[j * n + i] * x[j];
        x[i] = s / L[i * n + i];
    }
}

int gdft_gpr_init(gdft_gpr *gp, int dim, int max_obs, double length_scale, double sigma_f) {
    if (!gp || dim <= 0 || max_obs <= 0)
        return -1;
    memset(gp, 0, sizeof(*gp));
    gp->dim = dim;
    gp->max_obs = max_obs;
    gp->length_scale = length_scale > 0.0 ? length_scale : 1.5;
    gp->sigma_f = sigma_f > 0.0 ? sigma_f : 0.5;
    gp->noise_e = 1.0e-8;
    gp->noise_g = 1.0e-7;
    gp->q_obs = calloc((size_t)max_obs * (size_t)dim + 1, sizeof(double));
    gp->e_obs = calloc((size_t)max_obs + 1, sizeof(double));
    gp->g_obs = calloc((size_t)max_obs * (size_t)dim + 1, sizeof(double));
    if (!gp->q_obs || !gp->e_obs || !gp->g_obs) {
        gdft_gpr_free(gp);
        return -1;
    }
    return 0;
}

void gdft_gpr_free(gdft_gpr *gp) {
    if (!gp)
        return;
    free(gp->q_obs), free(gp->e_obs), free(gp->g_obs), free(gp->chol_L), free(gp->alpha);
    memset(gp, 0, sizeof(*gp));
}

int gdft_gpr_add(gdft_gpr *gp, const double *q, double e, const double *g) {
    if (!gp || !q || !g)
        return -1;
    const int d = gp->dim;
    if (gp->n_obs >= gp->max_obs) {
        /* Sliding window: drop oldest observation. */
        memmove(gp->q_obs, gp->q_obs + d, (size_t)(gp->max_obs - 1) * (size_t)d * sizeof(double));
        memmove(gp->e_obs, gp->e_obs + 1, (size_t)(gp->max_obs - 1) * sizeof(double));
        memmove(gp->g_obs, gp->g_obs + d, (size_t)(gp->max_obs - 1) * (size_t)d * sizeof(double));
        gp->n_obs = gp->max_obs - 1;
    }
    const int idx = gp->n_obs++;
    memcpy(gp->q_obs + (size_t)idx * (size_t)d, q, (size_t)d * sizeof(double));
    gp->e_obs[idx] = e;
    memcpy(gp->g_obs + (size_t)idx * (size_t)d, g, (size_t)d * sizeof(double));
    return 0;
}

int gdft_gpr_fit(gdft_gpr *gp) {
    if (!gp || gp->n_obs <= 0)
        return -1;
    const int n = gp->n_obs, d = gp->dim, blk = 1 + d;
    const int M = n * blk;
    double mean_e = 0.0;
    for (int i = 0; i < n; i++)
        mean_e += gp->e_obs[i];
    gp->e_mean = mean_e / (double)n;

    double *K = calloc((size_t)M * (size_t)M, sizeof(double));
    double *y = calloc((size_t)M, sizeof(double));
    double *z = calloc((size_t)M, sizeof(double));
    double *dk = malloc((size_t)d * sizeof(double));
    double *d2k = malloc((size_t)d * (size_t)d * sizeof(double));
    free(gp->chol_L);
    free(gp->alpha);
    gp->chol_L = calloc((size_t)M * (size_t)M, sizeof(double));
    gp->alpha = calloc((size_t)M, sizeof(double));
    gp->m_tot = M;
    if (!K || !y || !z || !dk || !d2k || !gp->chol_L || !gp->alpha) {
        free(K), free(y), free(z), free(dk), free(d2k);
        return -1;
    }

    const double sf2 = gp->sigma_f * gp->sigma_f;
    for (int i = 0; i < n; i++) {
        y[i * blk + 0] = gp->e_obs[i] - gp->e_mean;
        for (int a = 0; a < d; a++)
            y[i * blk + 1 + a] = gp->g_obs[(size_t)i * (size_t)d + a];
        for (int j = 0; j <= i; j++) {
            double kv = 0.0;
            matern52_eval(d, gp->q_obs + (size_t)i * (size_t)d, gp->q_obs + (size_t)j * (size_t)d,
                gp->length_scale, sf2, &kv, dk, d2k);
            const int ri = i * blk, cj = j * blk;
            K[ri * M + cj] = kv;
            K[cj * M + ri] = kv;
            /* dk_i = dk(q_i, q_j)/dq_i; dk(q_i, q_j)/dq_j = -dk_i. */
            for (int a = 0; a < d; a++) {
                K[(ri + 1 + a) * M + cj] = dk[a];
                K[cj * M + (ri + 1 + a)] = dk[a];
                K[ri * M + (cj + 1 + a)] = -dk[a];
                K[(cj + 1 + a) * M + ri] = -dk[a];
            }
            for (int a = 0; a < d; a++) {
                for (int b = 0; b < d; b++) {
                    const double h = d2k[a * d + b];
                    K[(ri + 1 + a) * M + (cj + 1 + b)] = h;
                    K[(cj + 1 + b) * M + (ri + 1 + a)] = h;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) {
        K[(i * blk) * M + (i * blk)] += gp->noise_e;
        for (int a = 0; a < d; a++)
            K[(i * blk + 1 + a) * M + (i * blk + 1 + a)] += gp->noise_g;
    }

    int rc = gpr_cholesky(M, K, gp->chol_L);
    double jitter = 1.0e-6;
    for (int retry = 0; rc != 0 && retry < 6; retry++) {
        for (int i = 0; i < M; i++)
            K[i * M + i] += jitter;
        rc = gpr_cholesky(M, K, gp->chol_L);
        jitter *= 10.0;
    }
    if (rc == 0) {
        gpr_solve_l(M, gp->chol_L, y, z);
        gpr_solve_lt(M, gp->chol_L, z, gp->alpha);
    }
    free(K), free(y), free(z), free(dk), free(d2k);
    return rc;
}

int gdft_gpr_predict(const gdft_gpr *gp, const double *q, double *e_pred, double *g_pred,
    double *h_pred, double *var_pred) {
    if (!gp || !gp->chol_L || !gp->alpha || gp->n_obs <= 0 || !q)
        return -1;
    const int n = gp->n_obs, d = gp->dim, blk = 1 + d, M = gp->m_tot;
    const double sf2 = gp->sigma_f * gp->sigma_f;
    double *kstar = calloc((size_t)M, sizeof(double));
    double *v = calloc((size_t)M, sizeof(double));
    double *dk = malloc((size_t)d * sizeof(double));
    double *d2k = malloc((size_t)d * (size_t)d * sizeof(double));
    if (!kstar || !v || !dk || !d2k) {
        free(kstar), free(v), free(dk), free(d2k);
        return -1;
    }

    double ep = gp->e_mean;
    if (g_pred)
        memset(g_pred, 0, (size_t)d * sizeof(double));
    if (h_pred)
        memset(h_pred, 0, (size_t)d * (size_t)d * sizeof(double));

    for (int j = 0; j < n; j++) {
        double kv = 0.0;
        const double *qj = gp->q_obs + (size_t)j * (size_t)d;
        matern52_eval(d, q, qj, gp->length_scale, sf2, &kv, dk, d2k);
        const int off = j * blk;
        const double ae = gp->alpha[off];
        const double *ag = gp->alpha + off + 1;
        kstar[off] = kv;
        ep += kv * ae;
        for (int b = 0; b < d; b++) {
            kstar[off + 1 + b] = -dk[b];
            ep += (-dk[b]) * ag[b];
        }
        if (g_pred) {
            for (int a = 0; a < d; a++) {
                double ga = dk[a] * ae;
                for (int b = 0; b < d; b++)
                    ga += d2k[a * d + b] * ag[b];
                g_pred[a] += ga;
            }
        }
        if (h_pred) {
            /* Analytical 2nd derivative of E_pred(q) w.r.t. q via exact Hessian of k(q, q_j) + central-diff of g_pred
             * for the 3rd-order term, ensuring exact symmetry. */
            for (int a = 0; a < d; a++)
                for (int b = 0; b < d; b++)
                    h_pred[a * d + b] -= d2k[a * d + b] * ae;
        }
    }
    if (h_pred) {
        /* Exact finite-difference of the cheap analytical GP gradient g_pred (microseconds) to include the
         * exact 3rd-derivative contribution from gradient observations ag. */
        double *qp = malloc((size_t)d * sizeof(double));
        double *gp_p = malloc((size_t)d * sizeof(double));
        double *gp_m = malloc((size_t)d * sizeof(double));
        if (qp && gp_p && gp_m) {
            const double h = 1.0e-5;
            memcpy(qp, q, (size_t)d * sizeof(double));
            memset(h_pred, 0, (size_t)d * (size_t)d * sizeof(double));
            for (int c = 0; c < d; c++) {
                qp[c] = q[c] + h;
                gdft_gpr_predict(gp, qp, NULL, gp_p, NULL, NULL);
                qp[c] = q[c] - h;
                gdft_gpr_predict(gp, qp, NULL, gp_m, NULL, NULL);
                qp[c] = q[c];
                for (int r = 0; r < d; r++)
                    h_pred[r * d + c] = (gp_p[r] - gp_m[r]) / (2.0 * h);
            }
            for (int r = 0; r < d; r++)
                for (int c = r + 1; c < d; c++) {
                    const double avg = 0.5 * (h_pred[r * d + c] + h_pred[c * d + r]);
                    h_pred[r * d + c] = h_pred[c * d + r] = avg;
                }
        }
        free(qp), free(gp_p), free(gp_m);
    }

    if (e_pred)
        *e_pred = ep;
    if (var_pred) {
        gpr_solve_l(M, gp->chol_L, kstar, v);
        double vv = 0.0;
        for (int i = 0; i < M; i++)
            vv += v[i] * v[i];
        double vr = sf2 - vv;
        *var_pred = vr > 0.0 ? vr : 0.0;
    }
    free(kstar), free(v), free(dk), free(d2k);
    return 0;
}

/* RFO-GPR Kriging Geometry Optimizer wired into opt.c:
 * Fits a Matérn-5/2 gradient-enhanced GP surrogate to visited points and takes P-RFO / RFO steps
 * on the Kriging surface inside a variance-controlled trust radius. */
int gdft_opt_gpr_run(const gdft_job *job, const gdft_opt_gpr_cfg *cfg, double *xyz_out, gdft_res *res) {
    if (!job || job->natm <= 0 || !job->xyz)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const int max_steps = (cfg && cfg->max_steps > 0) ? cfg->max_steps : 50;
    const int ts = cfg ? cfg->ts : 0;
    const double fmax_tol = (cfg && cfg->fmax_tol > 0.0) ? cfg->fmax_tol : GDFT_OPT_FMAX;
    double trust = (cfg && cfg->trust_rad > 0.0) ? cfg->trust_rad : 0.3;
    const double max_std = (cfg && cfg->max_std > 0.0) ? cfg->max_std : 0.05;
    const double ell = (cfg && cfg->length_scale > 0.0) ? cfg->length_scale : 1.5;
    const int max_obs = (384 / (1 + dof)) > 4 ? (384 / (1 + dof)) : 4;
    const int cap_obs = max_obs < 20 ? max_obs : 20;

    double *x = malloc((size_t)dof * sizeof(double));
    double *g = malloc((size_t)dof * sizeof(double));
    double *x_try = malloc((size_t)dof * sizeof(double));
    double *g_pred = malloc((size_t)dof * sizeof(double));
    double *h_pred = malloc((size_t)dof * (size_t)dof * sizeof(double));
    double *step = malloc((size_t)dof * sizeof(double));
    gdft_gpr gp;
    if (!x || !g || !x_try || !g_pred || !h_pred || !step || gdft_gpr_init(&gp, dof, cap_obs, ell, 0.5) != 0) {
        free(x), free(g), free(x_try), free(g_pred), free(h_pred), free(step);
        gdft_gpr_free(&gp);
        return -1;
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    const gdft_blas *bl = job->bl;
    gdft_warm warm = { NULL, 0 };
    int status = 0, converged = 0, steps = 0;
    double e_cur = 0.0, e_best = 1.0e30;
    double *x_best = malloc((size_t)dof * sizeof(double));
    if (!x_best) {
        free(x), free(g), free(x_try), free(g_pred), free(h_pred), free(step);
        gdft_gpr_free(&gp);
        return -1;
    }
    memcpy(x_best, x, (size_t)dof * sizeof(double));

    for (int it = 0; it < max_steps; it++) {
        if (cfg && cfg->pes) {
            status = cfg->pes(natm, job->z, x, &e_cur, g, cfg->pes_ctx);
        } else {
            gdft_job pt = *job;
            pt.xyz = x;
            pt.ck = NULL, pt.ck_path = NULL, pt.on_scf = NULL, pt.on_td = NULL;
            gdft_res one;
            memset(&one, 0, sizeof(one));
            one.grad = g;
            status = gdft_job_run(&pt, GDFT_FORCE, &warm, &one);
            if (status == 0 && one.scf_unconv)
                status = -1;
            e_cur = one.energy;
        }
        if (status != 0)
            break;
        steps = it + 1;
        if (e_cur < e_best) {
            e_best = e_cur;
            memcpy(x_best, x, (size_t)dof * sizeof(double));
        }
        double g_max = 0.0;
        for (int i = 0; i < dof; i++)
            if (fabs(g[i]) > g_max)
                g_max = fabs(g[i]);
        if (g_max <= fmax_tol) {
            converged = 1;
            break;
        }
        gdft_gpr_add(&gp, x, e_cur, g);
        int gpr_ok = (gp.n_obs >= 2 && gdft_gpr_fit(&gp) == 0);
        if (gpr_ok) {
            /* Relax on the Kriging surrogate surface via micro-RFO/P-RFO steps inside variance-controlled trust radius. */
            memcpy(x_try, x, (size_t)dof * sizeof(double));
            for (int micro = 0; micro < 8; micro++) {
                double ep = 0.0, vp = 0.0;
                if (gdft_gpr_predict(&gp, x_try, &ep, g_pred, h_pred, &vp) != 0)
                    break;
                double gn = 0.0;
                for (int i = 0; i < dof; i++)
                    gn += g_pred[i] * g_pred[i];
                if (sqrt(gn) < 0.1 * fmax_tol)
                    break;
                if (ts) {
                    if (bl) gdft_geom_prfo(bl, dof, g_pred, h_pred, 0.5 * trust, step); else { for (int i = 0; i < dof; i++) step[i] = -0.1 * g_pred[i]; }
                } else {
                    /* Exact RFO on surrogate Hessian (shift all negative eigenvalues positive for minimization). */
                    double *Hwork = malloc((size_t)dof * (size_t)dof * sizeof(double));
                    double *ev = malloc((size_t)dof * sizeof(double));
                    if (Hwork && ev) {
                        memcpy(Hwork, h_pred, (size_t)dof * (size_t)dof * sizeof(double));
                        if (bl && gdft_eigh(bl, dof, Hwork, ev) == 0) {
                            const double lam = (ev[0] < 1.0e-3) ? (ev[0] - 0.05) : 0.0;
                            memset(step, 0, (size_t)dof * sizeof(double));
                            for (int k = 0; k < dof; k++) {
                                double proj = 0.0;
                                for (int i = 0; i < dof; i++)
                                    proj += Hwork[k * dof + i] * g_pred[i];
                                const double denom = fmax(ev[k] - lam, 1.0e-2);
                                const double c = -proj / denom;
                                for (int i = 0; i < dof; i++)
                                    step[i] += c * Hwork[k * dof + i];
                            }
                        } else {
                            for (int i = 0; i < dof; i++)
                                step[i] = -0.1 * g_pred[i];
                        }
                    }
                    free(Hwork), free(ev);
                }
                double s_tot = 0.0;
                for (int i = 0; i < dof; i++) {
                    x_try[i] += step[i];
                    const double d = x_try[i] - x[i];
                    s_tot += d * d;
                }
                s_tot = sqrt(s_tot);
                if (s_tot > trust) {
                    const double sc = trust / s_tot;
                    for (int i = 0; i < dof; i++)
                        x_try[i] = x[i] + sc * (x_try[i] - x[i]);
                    break;
                }
                double vp_new = 0.0;
                gdft_gpr_predict(&gp, x_try, NULL, NULL, NULL, &vp_new);
                if (sqrt(vp_new) > max_std) {
                    /* Back off half step when GP predictive uncertainty exceeds max_std. */
                    for (int i = 0; i < dof; i++)
                        x_try[i] = 0.5 * (x[i] + x_try[i]);
                    break;
                }
            }
            double disp = 0.0;
            for (int i = 0; i < dof; i++) {
                const double d = x_try[i] - x[i];
                disp += d * d;
            }
            if (sqrt(disp) > 1.0e-8) {
                memcpy(x, x_try, (size_t)dof * sizeof(double));
            } else {
                gpr_ok = 0;
            }
        }
        if (!gpr_ok) {
            /* Initial step or degenerate GP: trust-clamped steepest descent. */
            double gn = 0.0;
            for (int i = 0; i < dof; i++)
                gn += g[i] * g[i];
            gn = sqrt(gn);
            const double alpha = (gn > 1.0e-12) ? fmin(0.2, trust / gn) : 0.0;
            for (int i = 0; i < dof; i++)
                x[i] -= alpha * g[i];
        }
    }

    if (xyz_out)
        memcpy(xyz_out, converged ? x : x_best, (size_t)dof * sizeof(double));
    if (res) {
        res->energy = converged ? e_cur : e_best;
        res->steps = steps;
        res->converged = converged;
        if (res->grad)
            memcpy(res->grad, g, (size_t)dof * sizeof(double));
    }
    free(warm.dens);
    free(x), free(g), free(x_try), free(g_pred), free(h_pred), free(step), free(x_best);
    gdft_gpr_free(&gp);
    return status;
}

/* Bearpark-Robb-Schlegel (1994) Projected-Gradient MECI Optimizer. */
int gdft_opt_meci_run(int natm, const double *xyz_init, const gdft_meci_cfg *cfg, double *xyz_out,
    gdft_meci_res *out) {
    if (natm <= 0 || !xyz_init || !cfg || !cfg->eval || cfg->nstates < 2)
        return -1;
    const int dof = 3 * natm, nst = cfg->nstates;
    const int si = (cfg->state_i >= 0 && cfg->state_i < nst) ? cfg->state_i : 0;
    const int sj = (cfg->state_j >= 0 && cfg->state_j < nst && cfg->state_j != si) ? cfg->state_j : 1;
    const int max_steps = cfg->max_steps > 0 ? cfg->max_steps : 80;
    const double gap_tol = cfg->gap_tol > 0.0 ? cfg->gap_tol : 1.0e-4;
    const double gmax_tol = cfg->gmax_tol > 0.0 ? cfg->gmax_tol : 1.0e-3;
    const double max_step = cfg->max_step > 0.0 ? cfg->max_step : 0.15;

    double *x = malloc((size_t)dof * sizeof(double));
    double *xp = malloc((size_t)dof * sizeof(double));
    double *gp = malloc((size_t)dof * sizeof(double));
    double *e = malloc((size_t)nst * sizeof(double));
    double *g = malloc((size_t)nst * (size_t)dof * sizeof(double));
    double *nacv = malloc((size_t)nst * (size_t)nst * (size_t)dof * sizeof(double));
    double *x1 = malloc((size_t)dof * sizeof(double));
    double *x2 = malloc((size_t)dof * sizeof(double));
    double *gbrs = malloc((size_t)dof * sizeof(double));
    double *hinv = calloc((size_t)dof * (size_t)dof, sizeof(double));
    if (!x || !xp || !gp || !e || !g || !nacv || !x1 || !x2 || !gbrs || !hinv) {
        free(x), free(xp), free(gp), free(e), free(g), free(nacv), free(x1), free(x2), free(gbrs), free(hinv);
        return -1;
    }
    memcpy(x, xyz_init, (size_t)dof * sizeof(double));
    for (int i = 0; i < dof; i++)
        hinv[i * dof + i] = 0.5;

    int status = 0, converged = 0, steps = 0;
    double gap = 1.0e30, gmax = 1.0e30;

    for (int it = 0; it < max_steps; it++) {
        status = cfg->eval(natm, x, nst, e, g, nacv, cfg->eval_ctx);
        if (status != 0)
            break;
        steps = it + 1;
        const double de = e[sj] - e[si];
        gap = fabs(de);
        const double *gi = g + (size_t)si * (size_t)dof;
        const double *gj = g + (size_t)sj * (size_t)dof;
        const double *dij = nacv + (size_t)(si * nst + sj) * (size_t)dof;

        /* x1 = unit(g_j - g_i), x2 = unit(d_ij - (d_ij . x1) x1). */
        double n1 = 0.0;
        for (int k = 0; k < dof; k++) {
            x1[k] = gj[k] - gi[k];
            n1 += x1[k] * x1[k];
        }
        n1 = sqrt(n1);
        if (n1 > 1.0e-12)
            for (int k = 0; k < dof; k++)
                x1[k] /= n1;
        else
            memset(x1, 0, (size_t)dof * sizeof(double));

        double d12 = 0.0;
        for (int k = 0; k < dof; k++)
            d12 += dij[k] * x1[k];
        double n2 = 0.0;
        for (int k = 0; k < dof; k++) {
            x2[k] = dij[k] - d12 * x1[k];
            n2 += x2[k] * x2[k];
        }
        n2 = sqrt(n2);
        if (n2 > 1.0e-12)
            for (int k = 0; k < dof; k++)
                x2[k] /= n2;
        else
            memset(x2, 0, (size_t)dof * sizeof(double));

        /* g_BRS = 2 * (E_j - E_i) * x1 + (I - x1 x1^T - x2 x2^T) g_j. */
        double gj1 = 0.0, gj2 = 0.0;
        for (int k = 0; k < dof; k++) {
            gj1 += gj[k] * x1[k];
            gj2 += gj[k] * x2[k];
        }
        gmax = 0.0;
        for (int k = 0; k < dof; k++) {
            const double p_gj = gj[k] - gj1 * x1[k] - gj2 * x2[k];
            gbrs[k] = 2.0 * de * x1[k] + p_gj;
            if (fabs(gbrs[k]) > gmax)
                gmax = fabs(gbrs[k]);
        }
        if (gap <= gap_tol && gmax <= gmax_tol) {
            converged = 1;
            break;
        }
        gdft_bfgs_step(dof, it == 0, x, xp, gbrs, gp, hinv, max_step);
    }

    if (xyz_out)
        memcpy(xyz_out, x, (size_t)dof * sizeof(double));
    if (out) {
        out->converged = converged;
        out->steps = steps;
        out->e_i = status == 0 ? e[si] : 0.0;
        out->e_j = status == 0 ? e[sj] : 0.0;
        out->gap = gap;
        out->gmax = gmax;
    }
    free(x), free(xp), free(gp), free(e), free(g), free(nacv), free(x1), free(x2), free(gbrs), free(hinv);
    return status;
}

/* MLIP-preconditioned geometry optimization:
 * Optional MLIP pre-relaxation + MLIP-seeded optimization via RFO-GPR or standard gdft_opt_run. */
int gdft_opt_mlip_run(const gdft_job *job, const gdft_mlip_opt_cfg *cfg, double *xyz_out, gdft_res *res) {
    if (!job || job->natm <= 0 || !job->xyz)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    double *x = malloc((size_t)dof * sizeof(double));
    if (!x)
        return -1;
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));

    /* Optional MLIP surrogate pre-relaxation (zero ab initio evaluations!). */
    if (cfg && cfg->mlip && cfg->mlip_prerelax > 0) {
        gdft_opt_gpr_cfg pre = {
            .max_steps = cfg->mlip_prerelax,
            .ts = 0,
            .fmax_tol = (cfg->fmax_tol > 0.0 ? cfg->fmax_tol : GDFT_OPT_FMAX) * 2.0,
            .trust_rad = 0.25,
            .max_std = 0.1,
            .length_scale = 1.5,
            .pes = cfg->mlip,
            .pes_ctx = cfg->mlip_ctx
        };
        gdft_job pj = *job;
        pj.xyz = x;
        gdft_res pres;
        memset(&pres, 0, sizeof(pres));
        gdft_opt_gpr_run(&pj, &pre, x, &pres);
    }

    gdft_job aj = *job;
    aj.xyz = x;
    int rc = 0;
    if (cfg && (cfg->use_gpr || cfg->abinitio)) {
        gdft_opt_gpr_cfg gcfg = {
            .max_steps = (cfg->max_steps > 0 ? cfg->max_steps : 50),
            .ts = 0,
            .fmax_tol = (cfg->fmax_tol > 0.0 ? cfg->fmax_tol : GDFT_OPT_FMAX),
            .trust_rad = 0.3,
            .max_std = 0.05,
            .length_scale = 1.5,
            .pes = cfg->abinitio,
            .pes_ctx = cfg->abinitio_ctx
        };
        rc = gdft_opt_gpr_run(&aj, &gcfg, xyz_out ? xyz_out : x, res);
    } else {
        if (cfg && cfg->max_steps > 0)
            aj.opt_maxit = cfg->max_steps;
        rc = gdft_opt_run(&aj, xyz_out ? xyz_out : x, NULL, NULL, res);
    }
    free(x);
    return rc;
}

/* F24: Sella Saddle-Point Optimizer (Hermes, Sargsyan, Najm, Zador, JCTC 18, 6974, 2022).
 * Iterative partial-Hessian Davidson lowest-eigenmode tracking + Bofill update + RS-P-RFO trust step. */
static int sella_sym_eig(int n, const double *a_in, double *evals, double *evecs) {
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark am = gdft_arena_mark();
    double *a = gdft_take(nn * sizeof(double));
    if (!a) {
        gdft_arena_free(am);
        return -1;
    }
    memcpy(a, a_in, nn * sizeof(double));
    memset(evecs, 0, nn * sizeof(double));
    for (int i = 0; i < n; i++)
        evecs[i * n + i] = 1.0;
    for (int sw = 0; sw < 100; sw++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++)
                off += a[p * n + q] * a[p * n + q];
        if (off < 1e-26)
            break;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                const double apq = a[p * n + q];
                if (fabs(apq) < 1e-16)
                    continue;
                const double app = a[p * n + p], aqq = a[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = a[q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r == p || r == q)
                        continue;
                    const double arp = a[r * n + p], arq = a[r * n + q];
                    a[r * n + p] = a[p * n + r] = c * arp - s * arq;
                    a[r * n + q] = a[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; r++) {
                    const double vp = evecs[r * n + p], vq = evecs[r * n + q];
                    evecs[r * n + p] = c * vp - s * vq;
                    evecs[r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++)
        evals[i] = a[i * n + i];
    for (int i = 0; i < n - 1; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++)
            if (evals[j] < evals[best])
                best = j;
        if (best != i) {
            const double te = evals[i];
            evals[i] = evals[best];
            evals[best] = te;
            for (int r = 0; r < n; r++) {
                const double tv = evecs[r * n + i];
                evecs[r * n + i] = evecs[r * n + best];
                evecs[r * n + best] = tv;
            }
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Bofill quasi-Newton symmetric Hessian update (optimal blend of Powell-symmetric-Broyden and SR1 for TSs). */
static void sella_bofill_update(int d, double *B, const double *dx, const double *dg, int nth) {
    const gdft_mark am = gdft_arena_mark();
    double *y = gdft_take((size_t)d * sizeof(double));
    if (!y) {
        gdft_arena_free(am);
        return;
    }
    double s2 = 0.0, ys = 0.0, y2 = 0.0;
    for (int i = 0; i < d; i++) {
        double bs = 0.0;
        for (int j = 0; j < d; j++)
            bs += B[i * d + j] * dx[j];
        y[i] = dg[i] - bs;
        s2 += dx[i] * dx[i];
        ys += y[i] * dx[i];
        y2 += y[i] * y[i];
    }
    if (s2 < 1e-20 || y2 < 1e-24) {
        gdft_arena_free(am);
        return;
    }
    const double phi = (ys * ys) / (y2 * s2);
    const double inv_s2 = 1.0 / s2;
    const double inv_ys = fabs(ys) > 1e-16 ? (1.0 / ys) : 0.0;
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && d > 16)
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            const double psb = (y[i] * dx[j] + dx[i] * y[j]) * inv_s2 - (ys * inv_s2 * inv_s2) * dx[i] * dx[j];
            const double sr1 = inv_ys != 0.0 ? (y[i] * y[j] * inv_ys) : psb;
            B[i * d + j] += phi * sr1 + (1.0 - phi) * psb;
        }
    }
    gdft_arena_free(am);
}

int gdft_opt_sella_pes(const gdft_sella_cfg *cfg, gdft_opt_pes_fn pes_fn, void *pes_ctx,
    double *x_inout, gdft_sella_res *out) {
    if (!cfg || !pes_fn || !x_inout || !out || cfg->dof <= 0)
        return -1;
    memset(out, 0, sizeof(*out));
    const int d = cfg->dof;
    const int max_it = cfg->max_iter > 0 ? cfg->max_iter : 100;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    const double tol_max = cfg->tol_gmax > 0.0 ? cfg->tol_gmax : 1e-6;
    const double tol_rms = cfg->tol_grms > 0.0 ? cfg->tol_grms : 3e-7;
    const double fd_h = cfg->fd_step > 0.0 ? cfg->fd_step : 1e-4;
    double trust_r = cfg->trust_r > 0.0 ? cfg->trust_r : 0.15;

    const size_t dd = (size_t)d * (size_t)d;
    double *B = calloc(dd, sizeof(double));
    double *ev = calloc((size_t)d, sizeof(double));
    double *U = calloc(dd, sizeof(double));
    double *g = calloc((size_t)d, sizeof(double));
    double *g_new = calloc((size_t)d, sizeof(double));
    double *x_try = calloc((size_t)d, sizeof(double));
    double *dx = calloc((size_t)d, sizeof(double));
    double *dg = calloc((size_t)d, sizeof(double));
    double *xp = calloc((size_t)d, sizeof(double));
    double *gp = calloc((size_t)d, sizeof(double));
    double *gm = calloc((size_t)d, sizeof(double));
    if (!B || !ev || !U || !g || !g_new || !x_try || !dx || !dg || !xp || !gp || !gm) {
        free(B), free(ev), free(U), free(g), free(g_new), free(x_try), free(dx), free(dg), free(xp), free(gp), free(gm);
        return -1;
    }

    double e_cur = 0.0;
    int n_evals = 0;
    if (pes_fn(d, x_inout, &e_cur, g, pes_ctx) != 0) {
        free(B), free(ev), free(U), free(g), free(g_new), free(x_try), free(dx), free(dg), free(xp), free(gp), free(gm);
        return -1;
    }
    n_evals++;

    /* Sella initial Hessian build via directional central-FD Hessian-vector probes (exact for small d,
     * partial-subspace Davidson for large d). */
    const int n_probe = d <= 12 ? d : (cfg->diag_iter > 0 && cfg->diag_iter < d ? cfg->diag_iter : 12);
    for (int i = 0; i < d; i++)
        B[i * d + i] = 0.1;
    if (n_probe == d) {
        for (int j = 0; j < d; j++) {
            double ep = 0.0, em = 0.0;
            memcpy(xp, x_inout, (size_t)d * sizeof(double));
            xp[j] += fd_h;
            pes_fn(d, xp, &ep, gp, pes_ctx);
            xp[j] = x_inout[j] - fd_h;
            pes_fn(d, xp, &em, gm, pes_ctx);
            n_evals += 2;
            for (int i = 0; i < d; i++)
                B[i * d + j] = (gp[i] - gm[i]) / (2.0 * fd_h);
        }
        for (int i = 0; i < d; i++)
            for (int j = i + 1; j < d; j++) {
                const double sym = 0.5 * (B[i * d + j] + B[j * d + i]);
                B[i * d + j] = B[j * d + i] = sym;
            }
    }

    int converged = 0, iters = 0;
    double gmax = 0.0, grms = 0.0;
    for (int it = 0; it < max_it; it++) {
        iters = it + 1;
        gmax = 0.0;
        double g2 = 0.0;
        for (int i = 0; i < d; i++) {
            const double a = fabs(g[i]);
            if (a > gmax)
                gmax = a;
            g2 += g[i] * g[i];
        }
        grms = sqrt(g2 / (double)d);

        sella_sym_eig(d, B, ev, U);
        if (gmax < tol_max && grms < tol_rms && ev[0] < 0.0) {
            converged = 1;
            break;
        }

        /* Sella iterative lowest-mode refinement when curvature along mode 0 is non-negative. */
        if (ev[0] >= -1e-6 && it % 4 == 0) {
            double ep = 0.0, em = 0.0;
            for (int i = 0; i < d; i++)
                xp[i] = x_inout[i] + fd_h * U[i * d + 0];
            pes_fn(d, xp, &ep, gp, pes_ctx);
            for (int i = 0; i < d; i++)
                xp[i] = x_inout[i] - fd_h * U[i * d + 0];
            pes_fn(d, xp, &em, gm, pes_ctx);
            n_evals += 2;
            for (int i = 0; i < d; i++) {
                dx[i] = U[i * d + 0];
                dg[i] = (gp[i] - gm[i]) / (2.0 * fd_h);
            }
            sella_bofill_update(d, B, dx, dg, nth);
            sella_sym_eig(d, B, ev, U);
        }

        /* Restricted-Step P-RFO (RS-P-RFO): maximize along mode 0, minimize along modes 1..d-1 within trust_r. */
        double g_eig[256];
        for (int m = 0; m < d && m < 256; m++) {
            double s = 0.0;
            for (int i = 0; i < d; i++)
                s += U[i * d + m] * g[i];
            g_eig[m] = s;
        }
        /* Find RFO shift parameters lambda_p (maximization on mode 0) and lambda_n (minimization on modes >= 1). */
        const double l0 = ev[0];
        const double g0 = g_eig[0];
        const double lam_p = 0.5 * (l0 + sqrt(l0 * l0 + 4.0 * g0 * g0));
        double lam_n = 0.0;
        if (d > 1) {
            double lo = (ev[1] < 0.0 ? ev[1] : 0.0) - 10.0;
            double hi = (ev[1] < 0.0 ? ev[1] : 0.0) - 1e-12;
            for (int bs = 0; bs < 50; bs++) {
                const double mid = 0.5 * (lo + hi);
                double fval = mid;
                for (int m = 1; m < d && m < 256; m++)
                    fval -= (g_eig[m] * g_eig[m]) / (ev[m] - mid);
                if (fval > 0.0)
                    hi = mid;
                else
                    lo = mid;
            }
            lam_n = 0.5 * (lo + hi);
        }

        memset(dx, 0, (size_t)d * sizeof(double));
        for (int m = 0; m < d && m < 256; m++) {
            const double denom = (m == 0) ? (ev[0] - lam_p) : (ev[m] - lam_n);
            const double cm = fabs(denom) > 1e-12 ? (-g_eig[m] / denom) : 0.0;
            for (int i = 0; i < d; i++)
                dx[i] += cm * U[i * d + m];
        }
        double sn = 0.0;
        for (int i = 0; i < d; i++)
            sn += dx[i] * dx[i];
        sn = sqrt(sn);
        if (sn > trust_r) {
            const double sc = trust_r / sn;
            for (int i = 0; i < d; i++)
                dx[i] *= sc;
            sn = trust_r;
        }

        for (int i = 0; i < d; i++)
            x_try[i] = x_inout[i] + dx[i];
        double e_new = 0.0;
        if (pes_fn(d, x_try, &e_new, g_new, pes_ctx) != 0)
            break;
        n_evals++;

        /* Quadratic model trust-ratio check. */
        double de_mod = 0.0;
        for (int i = 0; i < d; i++) {
            double bx = 0.0;
            for (int j = 0; j < d; j++)
                bx += B[i * d + j] * dx[j];
            de_mod += g[i] * dx[i] + 0.5 * dx[i] * bx;
        }
        const double de_act = e_new - e_cur;
        const double rho = fabs(de_mod) > 1e-14 ? (de_act / de_mod) : 1.0;

        for (int i = 0; i < d; i++)
            dg[i] = g_new[i] - g[i];
        sella_bofill_update(d, B, dx, dg, nth);

        if (rho > 0.0 || fabs(de_act) < 1e-7 || trust_r < 1e-4) {
            memcpy(x_inout, x_try, (size_t)d * sizeof(double));
            memcpy(g, g_new, (size_t)d * sizeof(double));
            e_cur = e_new;
            if (rho > 0.75 && rho < 1.35 && sn >= 0.9 * trust_r && trust_r < 0.5)
                trust_r *= 1.25;
        } else {
            trust_r *= 0.5;
        }
    }

    sella_sym_eig(d, B, ev, U);
    out->converged = converged;
    out->iters = iters;
    out->n_evals = n_evals;
    out->e_final = e_cur;
    out->gmax_final = gmax;
    out->grms_final = grms;
    out->min_eig = ev[0];
    out->sec_eig = d > 1 ? ev[1] : 0.0;

    free(B), free(ev), free(U), free(g), free(g_new), free(x_try), free(dx), free(dg), free(xp), free(gp), free(gm);
    return 0;
}

typedef struct {
    const gdft_job *job;
} sella_job_ctx;

static int sella_job_pes(int dof, const double *x, double *e, double *grad, void *vctx) {
    (void)dof;
    const sella_job_ctx *c = (const sella_job_ctx *)vctx;
    gdft_job dj = *c->job;
    dj.xyz = (double *)x;
    dj.nosymm = 1;
    dj.ck = NULL;
    dj.ck_path = NULL;
    dj.on_scf = NULL;
    dj.on_td = NULL;
    gdft_res dr = { 0 };
    dr.grad = grad;
    if (gdft_job_run(&dj, GDFT_FORCE, NULL, &dr) != 0)
        return -1;
    *e = dr.energy;
    return 0;
}

int gdft_opt_sella_run(const gdft_job *job, const gdft_sella_cfg *cfg_opt, double *xyz_inout, gdft_sella_res *out) {
    if (!job || !xyz_inout || !out || job->natm <= 0)
        return -1;
    gdft_sella_cfg cfg = { 0 };
    if (cfg_opt)
        cfg = *cfg_opt;
    cfg.dof = 3 * job->natm;
    if (cfg.nthreads <= 0)
        cfg.nthreads = job->nthreads;
    sella_job_ctx ctx = { .job = job };
    return gdft_opt_sella_pes(&cfg, sella_job_pes, &ctx, xyz_inout, out);
}
