#include "gdft_pg.h"
#include "priv.h"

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
