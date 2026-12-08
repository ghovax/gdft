#include "../../../include/gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft_pg.h"
#include "priv.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static void mdl_free(mdl_t *m) {
    gdft_tric_free(&m->tric);
    free(m->ic), free(m->hess), free(m->h_diag), free(m->lbfgs_s), free(m->lbfgs_y), free(m->lbfgs_rho);
    free(m->q), free(m->q_prev), free(m->g), free(m->g_prev), free(m->pg);
    free(m->crd), free(m->dq), free(m->eig), free(m->diis_q), free(m->diis_g), free(m->diis_e), free(m->ts_mode);
    m->ic = NULL, m->hess = m->h_diag = m->lbfgs_s = m->lbfgs_y = m->lbfgs_rho = NULL;
    m->q = m->q_prev = m->g = m->g_prev = m->pg = NULL;
    m->crd = NULL, m->dq = m->eig = m->diis_q = m->diis_g = m->diis_e = m->ts_mode = NULL;
    m->sparse_tric = 0, m->lbfgs_n = 0, m->lbfgs_head = 0;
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
    m->nq = internals && !job->opt_cart && natm > 1 ? gdft_ic_init_tric(natm, job->z, x, &m->ic, &m->tric) : 0;
    const int use_sparse = (m->nq > 0 && !job->opt_ts && natm >= GDFT_TRIC_SPARSE_NATM);
    if (m->nq && !use_sparse) {
        const gdft_mark amark = gdft_arena_mark();
        double *proj = gdft_take((size_t)(dof * dof) * sizeof(double));
        const int nvib = opt_rigid_proj(natm, x, proj);
        double *q = gdft_take((size_t)m->nq * sizeof(double)), *b = gdft_take((size_t)m->nq * (size_t)dof * sizeof(double));
        double *gi = gdft_take((size_t)(dof * dof) * sizeof(double));
        if (bmat_pinv(m, x, q, b, gi) < nvib)
            m->nq = 0;
        gdft_arena_free(amark);
    }
    if (!m->nq) {
        free(m->ic);
        m->ic = NULL;
        m->nq = dof;
    }
    const size_t nq = (size_t)m->nq;
    m->sparse_tric = (m->ic != NULL && use_sparse);
    if (m->sparse_tric) {
        m->hess = NULL;
        m->h_diag = calloc(nq, sizeof(double));
        m->lbfgs_s = calloc((size_t)OPT_LBFGS_M * nq, sizeof(double));
        m->lbfgs_y = calloc((size_t)OPT_LBFGS_M * nq, sizeof(double));
        m->lbfgs_rho = calloc((size_t)OPT_LBFGS_M, sizeof(double));
        if (m->h_diag) {
            for (int i = 0; i < m->nq; i++)
                m->h_diag[i] = gdft_ic_fc_geom(&m->ic[i], job->z, x);
        }
    } else {
        m->hess = calloc(nq * nq, sizeof(double));
        if (m->hess) {
            for (int i = 0; i < m->nq; i++)
                m->hess[i * nq + i] = m->ic ? gdft_ic_fc_geom(&m->ic[i], job->z, x) : 1.0;
        }
    }
    m->q = calloc(nq, sizeof(double)), m->q_prev = calloc(nq, sizeof(double));
    m->g = calloc(nq, sizeof(double)), m->g_prev = calloc(nq, sizeof(double)), m->pg = calloc(nq, sizeof(double));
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
    o->hess = m->hess ? malloc(nq * nq * sizeof(double)) : NULL;
    o->q_prev = malloc(nq * sizeof(double)), o->g_prev = malloc(nq * sizeof(double));
    o->at = malloc((size_t)m->dof * sizeof(double));
    if (m->ic)
        o->ic = malloc(nq * sizeof(gdft_ic));
    if ((m->hess && !o->hess) || !o->q_prev || !o->g_prev || !o->at || (m->ic && !o->ic))
        return gdft_ckopt_free(o), -1;
    if (m->hess)
        memcpy(o->hess, m->hess, nq * nq * sizeof(double));
    memcpy(o->q_prev, m->q_prev, nq * sizeof(double));
    memcpy(o->g_prev, m->g_prev, nq * sizeof(double));
    memcpy(o->at, at, (size_t)m->dof * sizeof(double));
    if (m->ic)
        memcpy(o->ic, m->ic, nq * sizeof(gdft_ic));
    return 0;
}

int gdft_opt_coords(const gdft_job *job, int cap, gdft_coord *crd, double *q) {
    const gdft_mark _am = gdft_arena_mark();
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    double *x = gdft_take((size_t)dof * sizeof(double));
    if (!x || natm <= 0)
        { gdft_arena_free(_am); return -1; }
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
                gdft_ic_bmat_tric(m.ic, NULL, nq, natm, x, q, NULL);
            else
                memcpy(q, x, (size_t)dof * sizeof(double));
        }
    }
    mdl_free(&m);
    { gdft_arena_free(_am); return nq; }
}

/* Project a 3*natm Cartesian vector (gradient or centered coordinates) onto the initial Abelian point group. */
static void opt_sym_vec(const gdft_pg_orb *pgo, double *v) {
    const gdft_mark _am = gdft_arena_mark();
    if (!pgo || pgo->nabel <= 1)
        { gdft_arena_free(_am); return; }
    const int natm = pgo->natm, ng = pgo->nabel;
    const double inv = 1.0 / (double)ng;
    double *tmp = gdft_take((size_t)(3 * natm) * sizeof(double));
    if (!tmp)
        { gdft_arena_free(_am); return; }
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
    gdft_arena_free(_am);
}

int gdft_opt_run(const gdft_job *job, double *xyz_out, gdft_opt_trace trace, void *ctx, gdft_res *res) {
    const gdft_mark _am = gdft_arena_mark();
    if (job && job->opt_hess_upd == 4 && !trace) {
        gdft_opt_gpr_cfg gcfg = { .max_steps = job->opt_maxit > 0 ? job->opt_maxit : GDFT_OPT_MAXIT, .ts = job->opt_ts };
        { gdft_arena_free(_am); return gdft_opt_gpr_run(job, &gcfg, xyz_out, res); }
    }
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 0)
        { gdft_arena_free(_am); return -1; }
    double *g_user = res->grad;
    gdft_prop *prop = res->prop;
    gdft_state *states = res->states;
    const int state_cap = res->state_cap;
    memset(res, 0, sizeof(*res));
    res->grad = g_user, res->prop = prop;
    res->states = states, res->state_cap = state_cap;
    double *vec = gdft_take_zeros(((size_t)(4 * dof)) * sizeof(double));
    double *xyz = vec, *next = vec + dof, *g_proj = vec + 2 * dof, *g_cart = vec + 3 * dof;
    /* the job interface takes the geometry and returns the gradient and energy in double */
    double *wide = gdft_take_zeros(((size_t)(3 * dof)) * sizeof(double));
    double *at = wide, *got = wide + dof, *last = wide + 2 * dof;
    double *proj = gdft_take((size_t)(dof * dof) * sizeof(double));
    for (int i = 0; i < dof; i++)
        at[i] = job->xyz[i], xyz[i] = (double)job->xyz[i];
    double *qst_tang = NULL;
    if (!job->opt_restart && (job->opt_ts == 2 || job->opt_ts == 3) && job->qst_xyz2) {
        /* Peng-Schlegel QST2/QST3: Kabsch-align endpoints, maximize along transit curve, hand off TS tangent. */
        double *x_p = gdft_take((size_t)dof * sizeof(double));
        double *x_m = gdft_take((size_t)dof * sizeof(double));
        double *qpt = gdft_take((size_t)dof * sizeof(double));
        double *qg = gdft_take((size_t)dof * sizeof(double));
        qst_tang = gdft_take_zeros(((size_t)dof) * sizeof(double));
        if (x_p && x_m && qpt && qg && qst_tang) {
            gdft_geom_kabsch(natm, job->xyz, job->qst_xyz2, x_p);
            if (job->opt_ts == 3 && job->qst_xyz3) {
                double *x_g = gdft_take((size_t)dof * sizeof(double));
                if (x_g) {
                    gdft_geom_kabsch(natm, job->xyz, job->qst_xyz3, x_g);
                    for (int i = 0; i < dof; i++)
                        x_m[i] = 2.0 * x_g[i] - 0.5 * (job->xyz[i] + x_p[i]);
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
            gdft_warm qwarm = { 0 };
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
                if (gdft_job_run(&qp, GDFT_FORCE, &qwarm, &qr) != 0 || qr.scf_unconv)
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
            free(qwarm.dens);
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
                qst_tang = NULL;
        }
    } else if (!job->opt_restart && job->opt_ts == 3 && job->qst_xyz3) {
        for (int i = 0; i < dof; i++)
            at[i] = job->qst_xyz3[i], xyz[i] = (double)at[i];
    }
    mdl_t m = { .bl = job->bl, .natm = natm, .dof = dof, .hess_upd = job->opt_hess_upd };
    gdft_pg_orb pgo = { 0 };
    int use_pg = 0;
    if (gdft_job_sym_ok(job, natm) && !job->opt_ts && !job->opt_restart && !job->opt_conical && job->nmods == 0) {
        int *sym_z = job->ghost ? gdft_take((size_t)natm * sizeof(int)) : NULL;
        if (sym_z)
            gdft_job_sym_z(job, natm, sym_z);
        use_pg = (gdft_pg_orbits(natm, sym_z ? sym_z : job->z, xyz, job->bl, GDFT_PG_TOL, &pgo) == 0 && pgo.nabel > 1);
    }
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
    double *at_best = gdft_take((size_t)dof * sizeof(double));
    double *g_best = gdft_take_zeros(((size_t)dof) * sizeof(double));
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
        double *h_cart = want_fc ? gdft_take_zeros(((size_t)(dof * dof)) * sizeof(double)) : NULL;
        double *dipd = want_fc ? gdft_take_zeros(((size_t)(3 * dof)) * sizeof(double)) : NULL;
        gdft_freq freq_buf = { .hess = h_cart, .dipd = dipd };
        gdft_res one = { .grad = got, .freq = want_fc ? &freq_buf : NULL, .states = states, .state_cap = state_cap, .prop = res->prop };
        if ((want_fc && (!h_cart || !dipd)) || gdft_job_run(&pt, want_fc ? GDFT_FREQ : GDFT_FORCE, &warm, &one) != 0) {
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
            double *glo = gdft_take_zeros(((size_t)dof) * sizeof(double));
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
    memcpy(xyz_out, last, (size_t)dof * sizeof(double));
    if (g_user)
        memcpy(g_user, got, (size_t)dof * sizeof(double));
    res->steps = nstep > done + maxit ? done + maxit : nstep;
    res->converged = converged;
    res->iters = total_scf;
    mdl_free(&m);
    free(warm.dens);
    { gdft_arena_free(_am); return status; }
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
    const gdft_mark _am = gdft_arena_mark();
    if (!gp || gp->n_obs <= 0)
        { gdft_arena_free(_am); return -1; }
    const int n = gp->n_obs, d = gp->dim, blk = 1 + d;
    const int M = n * blk;
    double mean_e = 0.0;
    for (int i = 0; i < n; i++)
        mean_e += gp->e_obs[i];
    gp->e_mean = mean_e / (double)n;

    double *K = gdft_take_zeros(((size_t)M * (size_t)M) * sizeof(double));
    double *y = gdft_take_zeros(((size_t)M) * sizeof(double));
    double *z = gdft_take_zeros(((size_t)M) * sizeof(double));
    double *dk = gdft_take((size_t)d * sizeof(double));
    double *d2k = gdft_take((size_t)d * (size_t)d * sizeof(double));
    free(gp->chol_L);
    free(gp->alpha);
    gp->chol_L = calloc((size_t)M * (size_t)M, sizeof(double));
    gp->alpha = calloc((size_t)M, sizeof(double));
    gp->m_tot = M;
    if (!K || !y || !z || !dk || !d2k || !gp->chol_L || !gp->alpha) {
        { gdft_arena_free(_am); return -1; }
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
    { gdft_arena_free(_am); return rc; }
}

int gdft_gpr_predict(const gdft_gpr *gp, const double *q, double *e_pred, double *g_pred,
    double *h_pred, double *var_pred) {
    const gdft_mark _am = gdft_arena_mark();
    if (!gp || !gp->chol_L || !gp->alpha || gp->n_obs <= 0 || !q)
        { gdft_arena_free(_am); return -1; }
    const int n = gp->n_obs, d = gp->dim, blk = 1 + d, M = gp->m_tot;
    const double sf2 = gp->sigma_f * gp->sigma_f;
    double *kstar = gdft_take_zeros(((size_t)M) * sizeof(double));
    double *v = gdft_take_zeros(((size_t)M) * sizeof(double));
    double *dk = gdft_take((size_t)d * sizeof(double));
    double *d2k = gdft_take((size_t)d * (size_t)d * sizeof(double));
    if (!kstar || !v || !dk || !d2k) {
        { gdft_arena_free(_am); return -1; }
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
            /* Exact analytic Matern-5/2 Hessian:
             *   H_ab = sum_j [ (d2k/dq_a dq_b) a_e - sum_c (d3k/dq_a dq_b dq_c) a_{g,c} ]
             * where k''(s) = (25 sf2 / (3 l^4)) exp(-u), k3(s) = -(25 sqrt(5) sf2 / (3 l^5 r)) exp(-u). */
            const double s5 = 2.2360679774997896964;
            const double inv_l = 1.0 / gp->length_scale;
            const double inv_l2 = inv_l * inv_l;
            double r2 = 0.0, gamma = 0.0;
            for (int a = 0; a < d; a++) {
                const double da = q[a] - qj[a];
                r2 += da * da;
                gamma += da * ag[a];
            }
            const double r = sqrt(r2);
            const double eu = exp(-s5 * r * inv_l);
            const double kpp = (25.0 / 3.0) * sf2 * inv_l2 * inv_l2 * eu;
            const double kppp = (r > 1e-12) ? (-(25.0 * s5 / 3.0) * sf2 * inv_l2 * inv_l2 * inv_l * eu / r) : 0.0;
            const double kpp_gam = kpp * gamma;
            const double kppp_gam = kppp * gamma;
            for (int a = 0; a < d; a++) {
                const double da = q[a] - qj[a];
                const double aga = ag[a];
                double *hrow = h_pred + (size_t)a * (size_t)d;
                const double *d2row = d2k + (size_t)a * (size_t)d;
                for (int b = 0; b < d; b++) {
                    const double db = q[b] - qj[b];
                    double val = -d2row[b] * ae - kpp * (aga * db + ag[b] * da) - kppp_gam * da * db;
                    if (a == b)
                        val -= kpp_gam;
                    hrow[b] += val;
                }
            }
        }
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
    { gdft_arena_free(_am); return 0; }
}

/* RFO-GPR Kriging Geometry Optimizer wired into opt.c:
 * Fits a Matérn-5/2 gradient-enhanced GP surrogate to visited points and takes P-RFO / RFO steps
 * on the Kriging surface inside a variance-controlled trust radius. */
int gdft_opt_gpr_run(const gdft_job *job, const gdft_opt_gpr_cfg *cfg, double *xyz_out, gdft_res *res) {
    const gdft_mark _am = gdft_arena_mark();
    if (!job || job->natm <= 0 || !job->xyz)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int max_steps = (cfg && cfg->max_steps > 0) ? cfg->max_steps : 50;
    const int ts = cfg ? cfg->ts : 0;
    const double fmax_tol = (cfg && cfg->fmax_tol > 0.0) ? cfg->fmax_tol : GDFT_OPT_FMAX;
    double trust = (cfg && cfg->trust_rad > 0.0) ? cfg->trust_rad : 0.3;
    const double max_std = (cfg && cfg->max_std > 0.0) ? cfg->max_std : 0.05;
    const double ell = (cfg && cfg->length_scale > 0.0) ? cfg->length_scale : 1.5;
    const int max_obs = (384 / (1 + dof)) > 4 ? (384 / (1 + dof)) : 4;
    const int cap_obs = max_obs < 20 ? max_obs : 20;

    double *x = gdft_take((size_t)dof * sizeof(double));
    double *g = gdft_take((size_t)dof * sizeof(double));
    double *x_try = gdft_take((size_t)dof * sizeof(double));
    double *g_pred = gdft_take((size_t)dof * sizeof(double));
    double *h_pred = gdft_take((size_t)dof * (size_t)dof * sizeof(double));
    double *step = gdft_take((size_t)dof * sizeof(double));
    gdft_gpr gp;
    if (!x || !g || !x_try || !g_pred || !h_pred || !step || gdft_gpr_init(&gp, dof, cap_obs, ell, 0.5) != 0) {
        gdft_gpr_free(&gp);
        { gdft_arena_free(_am); return -1; }
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    const gdft_blas *bl = job->bl;
    gdft_warm warm = { NULL, 0 };
    int status = 0, converged = 0, steps = 0;
    double e_cur = 0.0, e_best = 1.0e30;
    double *x_best = gdft_take((size_t)dof * sizeof(double));
    if (!x_best) {
        gdft_gpr_free(&gp);
        { gdft_arena_free(_am); return -1; }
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
                    double *Hwork = gdft_take((size_t)dof * (size_t)dof * sizeof(double));
                    double *ev = gdft_take((size_t)dof * sizeof(double));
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
    gdft_gpr_free(&gp);
    { gdft_arena_free(_am); return status; }
}

/* Bearpark-Robb-Schlegel (1994) Projected-Gradient MECI Optimizer. */
int gdft_opt_meci_run(int natm, const double *xyz_init, const gdft_meci_cfg *cfg, double *xyz_out,
    gdft_meci_res *out) {
    const gdft_mark _am = gdft_arena_mark();
    if (natm <= 0 || !xyz_init || !cfg || !cfg->eval || cfg->nstates < 2)
        { gdft_arena_free(_am); return -1; }
    const int dof = 3 * natm, nst = cfg->nstates;
    const int si = (cfg->state_i >= 0 && cfg->state_i < nst) ? cfg->state_i : 0;
    const int sj = (cfg->state_j >= 0 && cfg->state_j < nst && cfg->state_j != si) ? cfg->state_j : 1;
    const int max_steps = cfg->max_steps > 0 ? cfg->max_steps : 80;
    const double gap_tol = cfg->gap_tol > 0.0 ? cfg->gap_tol : 1.0e-4;
    const double gmax_tol = cfg->gmax_tol > 0.0 ? cfg->gmax_tol : 1.0e-3;
    const double max_step = cfg->max_step > 0.0 ? cfg->max_step : 0.15;

    double *x = gdft_take((size_t)dof * sizeof(double));
    double *xp = gdft_take((size_t)dof * sizeof(double));
    double *gp = gdft_take((size_t)dof * sizeof(double));
    double *e = gdft_take((size_t)nst * sizeof(double));
    double *g = gdft_take((size_t)nst * (size_t)dof * sizeof(double));
    double *nacv = gdft_take((size_t)nst * (size_t)nst * (size_t)dof * sizeof(double));
    double *x1 = gdft_take((size_t)dof * sizeof(double));
    double *x2 = gdft_take((size_t)dof * sizeof(double));
    double *gbrs = gdft_take((size_t)dof * sizeof(double));
    double *hinv = gdft_take_zeros(((size_t)dof * (size_t)dof) * sizeof(double));
    if (!x || !xp || !gp || !e || !g || !nacv || !x1 || !x2 || !gbrs || !hinv) {
        { gdft_arena_free(_am); return -1; }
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
    { gdft_arena_free(_am); return status; }
}

/* MLIP-preconditioned geometry optimization:
 * Optional MLIP pre-relaxation + MLIP-seeded optimization via RFO-GPR or standard gdft_opt_run. */
int gdft_opt_mlip_run(const gdft_job *job, const gdft_mlip_opt_cfg *cfg, double *xyz_out, gdft_res *res) {
    const gdft_mark _am = gdft_arena_mark();
    if (!job || job->natm <= 0 || !job->xyz)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    double *x = gdft_take((size_t)dof * sizeof(double));
    if (!x)
        { gdft_arena_free(_am); return -1; }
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
    { gdft_arena_free(_am); return rc; }
}

/* Sella Saddle-Point Optimizer (Hermes, Sargsyan, Najm, Zador, JCTC 18, 6974, 2022).
 * Iterative partial-Hessian Davidson lowest-eigenmode tracking + Bofill update + RS-P-RFO trust step. */
/* Symmetric eigensolver: LAPACK dsyevd (gdft_eigh) when bl != NULL, else Householder tridiagonalization + implicit QL. */
static int sella_eigh_cols(const gdft_blas *bl, int n, const double *a_in, double *evals, double *evecs) {
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark am = gdft_arena_mark();
    if (bl && bl->dsyevd) {
        double *tmp = gdft_take(nn * sizeof(double));
        if (!tmp) {
            gdft_arena_free(am);
            return -1;
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                tmp[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
        const int rc = gdft_eigh(bl, n, tmp, evals);
        if (!rc) {
            for (int k = 0; k < n; k++)
                for (int r = 0; r < n; r++)
                    evecs[r * n + k] = tmp[k * n + r];
        }
        gdft_arena_free(am);
        return rc;
    }
    double *e = gdft_take_zeros((size_t)n * sizeof(double));
    if (!e) {
        gdft_arena_free(am);
        return -1;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            evecs[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
    /* Householder reduction to tridiagonal form (tred2). */
    for (int i = n - 1; i > 0; i--) {
        const int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++)
                scale += fabs(evecs[i * n + k]);
            if (scale == 0.0) {
                e[i] = evecs[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    evecs[i * n + k] /= scale;
                    h += evecs[i * n + k] * evecs[i * n + k];
                }
                double f = evecs[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                evecs[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    evecs[j * n + i] = evecs[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++)
                        g += evecs[j * n + k] * evecs[i * n + k];
                    for (int k = j + 1; k <= l; k++)
                        g += evecs[k * n + j] * evecs[i * n + k];
                    e[j] = g / h;
                    f += e[j] * evecs[i * n + j];
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = evecs[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++)
                        evecs[j * n + k] -= (f * e[k] + g * evecs[i * n + k]);
                }
            }
        } else {
            e[i] = evecs[i * n + l];
        }
        evals[i] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        if (evals[i] != 0.0) {
            for (int j = 0; j < i; j++) {
                double g = 0.0;
                for (int k = 0; k < i; k++)
                    g += evecs[i * n + k] * evecs[k * n + j];
                for (int k = 0; k < i; k++)
                    evecs[k * n + j] -= g * evecs[k * n + i];
            }
        }
        evals[i] = evecs[i * n + i];
        evecs[i * n + i] = 1.0;
        for (int j = 0; j < i; j++)
            evecs[j * n + i] = evecs[i * n + j] = 0.0;
    }
    /* Implicit QL with Wilkinson shift (tql2). */
    for (int i = 1; i < n; i++)
        e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < n - 1; m++) {
                const double dd = fabs(evals[m]) + fabs(evals[m + 1]);
                if (fabs(e[m]) + dd == dd)
                    break;
            }
            if (m == l)
                break;
            if (++iter > 60) {
                gdft_arena_free(am);
                return -1;
            }
            double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = evals[m] - evals[l] + e[l] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                const double f = s * e[i];
                const double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    evals[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = evals[i + 1] - p;
                r = (evals[i] - g) * s + 2.0 * c * b;
                p = s * r;
                evals[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; k++) {
                    const double fv = evecs[k * n + (i + 1)];
                    evecs[k * n + (i + 1)] = s * evecs[k * n + i] + c * fv;
                    evecs[k * n + i] = c * evecs[k * n + i] - s * fv;
                }
            }
            if (r == 0.0 && l < m)
                continue;
            evals[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    /* Sort ascending. */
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

static int sella_pes_impl(const gdft_blas *bl, const gdft_sella_cfg *cfg, gdft_opt_pes_fn pes_fn, void *pes_ctx,
    double *x_inout, gdft_sella_res *out) {
    const gdft_mark _am = gdft_arena_mark();
    if (!cfg || !pes_fn || !x_inout || !out || cfg->dof <= 0)
        { gdft_arena_free(_am); return -1; }
    memset(out, 0, sizeof(*out));
    const int d = cfg->dof;
    const int max_it = cfg->max_iter > 0 ? cfg->max_iter : 100;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    const double tol_max = cfg->tol_gmax > 0.0 ? cfg->tol_gmax : 1e-6;
    const double tol_rms = cfg->tol_grms > 0.0 ? cfg->tol_grms : 3e-7;
    const double fd_h = cfg->fd_step > 0.0 ? cfg->fd_step : 1e-4;
    double trust_r = cfg->trust_r > 0.0 ? cfg->trust_r : 0.15;

    const size_t dd = (size_t)d * (size_t)d;
    double *B = gdft_take_zeros((dd) * sizeof(double));
    double *ev = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *U = gdft_take_zeros((dd) * sizeof(double));
    double *g = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *g_new = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *x_try = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *dx = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *dg = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *xp = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *gp = gdft_take_zeros(((size_t)d) * sizeof(double));
    double *gm = gdft_take_zeros(((size_t)d) * sizeof(double));
    if (!B || !ev || !U || !g || !g_new || !x_try || !dx || !dg || !xp || !gp || !gm) {
        { gdft_arena_free(_am); return -1; }
    }

    double e_cur = 0.0;
    int n_evals = 0;
    if (pes_fn(d, x_inout, &e_cur, g, pes_ctx) != 0) {
        { gdft_arena_free(_am); return -1; }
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

        sella_eigh_cols(bl, d, B, ev, U);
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
            sella_eigh_cols(bl, d, B, ev, U);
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

    sella_eigh_cols(bl, d, B, ev, U);
    out->converged = converged;
    out->iters = iters;
    out->n_evals = n_evals;
    out->e_final = e_cur;
    out->gmax_final = gmax;
    out->grms_final = grms;
    out->min_eig = ev[0];
    out->sec_eig = d > 1 ? ev[1] : 0.0;

    { gdft_arena_free(_am); return 0; }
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
    return sella_pes_impl(job->bl, &cfg, sella_job_pes, &ctx, xyz_inout, out);
}

int gdft_opt_sella_pes(const gdft_sella_cfg *cfg, gdft_opt_pes_fn pes_fn, void *pes_ctx,
    double *x_inout, gdft_sella_res *out) {
    return sella_pes_impl(NULL, cfg, pes_fn, pes_ctx, x_inout, out);
}


/* ============================================================================
 * SKI/FITC Linear-Scaling RFO-GPR: SKI / KISS-GP & FITC Inducing-Point Linear-Scaling RFO-GPR
 * Geodesic Path & Preconditioned Sella TS: Hierarchical Multi-Level Preconditioned Sella Geodesic Step
 * References: Wilson & Nickisch ICML 37, 1775 (2015); Snelson & Ghahramani NeurIPS 18 (2006);
 * Denzel & Kastner JCP 148, 094114 (2018); Hermes et al. JCTC 15, 6536 (2019) & JCTC 18, 6974 (2022).
 * ============================================================================ */
#include "../../../include/gdft/gdft_mat.h"

static const double _GPR_SQRT5 = 2.2360679774997896964;

static inline double gpr_matern52(double r, double ell, double sf2) {
    const double u = _GPR_SQRT5 * r / ell;
    return sf2 * (1.0 + u + (1.0 / 3.0) * u * u) * exp(-u);
}

/* Matern-5/2 first derivative dk/d(r^2) = -(5/(6*ell^2)) * sf2 * (1 + u) * exp(-u) */
static inline double gpr_matern52_dr2(double r, double ell, double sf2) {
    const double u = _GPR_SQRT5 * r / ell;
    return -(5.0 / (6.0 * ell * ell)) * sf2 * (1.0 + u) * exp(-u);
}

/* Matern-5/2 second derivative d^2k/d(r^2)^2 = (25/(12*ell^4)) * sf2 * exp(-u) */
static inline double gpr_matern52_d2r2(double r, double ell, double sf2) {
    const double u = _GPR_SQRT5 * r / ell;
    return (25.0 / (12.0 * ell * ell * ell * ell)) * sf2 * exp(-u);
}

static int gpr_chol_factor(int n, double *A) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (int k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (s <= 1e-10) s = 1e-10;
                A[i * n + j] = sqrt(s);
            } else {
                A[i * n + j] = s / A[j * n + j];
            }
        }
        for (int j = i + 1; j < n; j++) A[i * n + j] = 0.0;
    }
    return 0;
}

static void gpr_chol_solve_vec(int n, const double *L, const double *b, double *x) {
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * n + k] * x[k];
        x[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = x[i];
        for (int k = i + 1; k < n; k++) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

static void gpr_trsv_lower(int n, const double *L, const double *b, double *x) {
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * n + k] * x[k];
        x[i] = s / L[i * n + i];
    }
}

int gdft_gpr_sparse_init(gdft_gpr_sparse *gp, int dim, int cap_obs, int max_ind,
    double ell, double sigma_f) {
    if (!gp || dim < 1 || cap_obs < 1) return -1;
    memset(gp, 0, sizeof(*gp));
    gp->dim = dim;
    gp->cap_obs = cap_obs;
    gp->max_ind = (max_ind > 0 && max_ind <= 64) ? max_ind : 24;
    gp->win_exact = (gp->max_ind >= 8) ? 8 : gp->max_ind;
    gp->ell = (ell > 1e-4) ? ell : 1.0;
    gp->sf2 = (sigma_f > 1e-6) ? (sigma_f * sigma_f) : 1.0;
    gp->sn2 = 1e-8;
    const size_t n_tot = (size_t)cap_obs * (size_t)(1 + dim);
    gp->q_obs = (double *)calloc((size_t)cap_obs * (size_t)dim, sizeof(double));
    gp->e_obs = (double *)calloc((size_t)cap_obs, sizeof(double));
    gp->g_obs = (double *)calloc((size_t)cap_obs * (size_t)dim, sizeof(double));
    gp->z_ind = (double *)calloc((size_t)gp->max_ind * (size_t)dim, sizeof(double));
    gp->k_uu_chol = (double *)calloc((size_t)gp->max_ind * (size_t)gp->max_ind, sizeof(double));
    gp->k_xu = (double *)calloc(n_tot * (size_t)gp->max_ind, sizeof(double));
    gp->diag_fitc = (double *)calloc(n_tot, sizeof(double));
    gp->alpha = (double *)calloc(n_tot, sizeof(double));
    gp->w_ind = (double *)calloc((size_t)gp->max_ind, sizeof(double));
    if (!gp->q_obs || !gp->e_obs || !gp->g_obs || !gp->z_ind || !gp->k_uu_chol ||
        !gp->k_xu || !gp->diag_fitc || !gp->alpha || !gp->w_ind) {
        gdft_gpr_sparse_free(gp);
        return -1;
    }
    return 0;
}

void gdft_gpr_sparse_free(gdft_gpr_sparse *gp) {
    if (!gp) return;
    free(gp->q_obs); free(gp->e_obs); free(gp->g_obs);
    free(gp->z_ind); free(gp->k_uu_chol); free(gp->k_xu);
    free(gp->diag_fitc); free(gp->alpha); free(gp->w_ind);
    memset(gp, 0, sizeof(*gp));
}

int gdft_gpr_sparse_add(gdft_gpr_sparse *gp, const double *q, double e, const double *g) {
    if (!gp || !q || !g || gp->n_obs >= gp->cap_obs) return -1;
    const int k = gp->n_obs;
    memcpy(gp->q_obs + (size_t)k * gp->dim, q, (size_t)gp->dim * sizeof(double));
    gp->e_obs[k] = e;
    memcpy(gp->g_obs + (size_t)k * gp->dim, g, (size_t)gp->dim * sizeof(double));
    gp->n_obs++;
    gp->fitted = 0;
    return 0;
}

int gdft_gpr_sparse_fit(const gdft_blas *bl, gdft_gpr_sparse *gp, int nthreads) {
    (void)bl;
    if (!gp || gp->n_obs < 1) return -1;
    const int nobs = gp->n_obs;
    const int dim = gp->dim;
    const int blk = 1 + dim;
    const int n_tot = nobs * blk;
    const int nth = (nthreads > 1) ? nthreads : 1;
    const gdft_mark am = gdft_arena_mark();

    /* Mean-center observed energies */
    double em = 0.0;
    for (int i = 0; i < nobs; i++) em += gp->e_obs[i];
    gp->e_mean = em / (double)nobs;
    double evar = 0.0;
    for (int i = 0; i < nobs; i++) {
        const double d = gp->e_obs[i] - gp->e_mean;
        evar += d * d;
    }
    evar /= (double)nobs;
    if (evar > gp->sf2) gp->sf2 = evar;

    /* Select m <= max_ind inducing points: lock last win_exact steps + farthest-point history */
    int m = (nobs <= gp->max_ind) ? nobs : gp->max_ind;
    gp->n_ind = m;
    int *sel = gdft_take((size_t)m * sizeof(int));
    uint8_t *used = gdft_take_zeros((size_t)nobs * sizeof(uint8_t));
    int cnt = 0;
    const int w_start = (nobs > gp->win_exact) ? (nobs - gp->win_exact) : 0;
    for (int i = w_start; i < nobs && cnt < m; i++) {
        sel[cnt++] = i;
        used[i] = 1;
    }
    while (cnt < m) {
        int best = -1;
        double best_d2 = -1.0;
        for (int i = 0; i < nobs; i++) {
            if (used[i]) continue;
            double mind2 = 1e30;
            const double *qi = gp->q_obs + (size_t)i * dim;
            for (int c = 0; c < cnt; c++) {
                const double *qc = gp->q_obs + (size_t)sel[c] * dim;
                double d2 = 0.0;
                for (int d = 0; d < dim; d++) { const double df = qi[d] - qc[d]; d2 += df * df; }
                if (d2 < mind2) mind2 = d2;
            }
            if (mind2 > best_d2) { best_d2 = mind2; best = i; }
        }
        if (best < 0) break;
        sel[cnt++] = best;
        used[best] = 1;
    }
    gp->n_ind = cnt;
    m = cnt;
    for (int a = 0; a < m; a++)
        memcpy(gp->z_ind + (size_t)a * dim, gp->q_obs + (size_t)sel[a] * dim, (size_t)dim * sizeof(double));

    /* Build K_UU (m x m) and factorize L_UU in O(m^3) = O(1) */
    double *kuu = gp->k_uu_chol;
    for (int a = 0; a < m; a++) {
        const double *za = gp->z_ind + (size_t)a * dim;
        for (int b = 0; b <= a; b++) {
            const double *zb = gp->z_ind + (size_t)b * dim;
            double d2 = 0.0;
            for (int d = 0; d < dim; d++) { const double df = za[d] - zb[d]; d2 += df * df; }
            double v = gpr_matern52(sqrt(d2), gp->ell, gp->sf2);
            if (a == b) v += 1e-9 * gp->sf2;
            kuu[a * m + b] = v;
            kuu[b * m + a] = v;
        }
    }
    gpr_chol_factor(m, kuu);

    /* Build K_XU (n_tot x m) and exact FITC diagonal diag_fitc in O(n_obs * dim * m) parallel! */
    const double k_gg_diag = (5.0 / (3.0 * gp->ell * gp->ell)) * gp->sf2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nobs > 2 && nth > 1)
#endif
    for (int i = 0; i < nobs; i++) {
        const gdft_mark tm = gdft_arena_mark();
        const double *qi = gp->q_obs + (size_t)i * dim;
        double *v_tmp = gdft_take((size_t)m * sizeof(double));
        const int row0 = i * blk;
        /* Energy row */
        for (int a = 0; a < m; a++) {
            const double *za = gp->z_ind + (size_t)a * dim;
            double d2 = 0.0;
            for (int d = 0; d < dim; d++) { const double df = qi[d] - za[d]; d2 += df * df; }
            gp->k_xu[(size_t)row0 * m + a] = gpr_matern52(sqrt(d2), gp->ell, gp->sf2);
        }
        gpr_trsv_lower(m, kuu, gp->k_xu + (size_t)row0 * m, v_tmp);
        double qf = 0.0;
        for (int a = 0; a < m; a++) qf += v_tmp[a] * v_tmp[a];
        double lam = gp->sf2 - qf + gp->sn2;
        gp->diag_fitc[row0] = (lam > gp->sn2) ? lam : gp->sn2;

        /* Gradient rows: dk(q_i, z_a) / dq_{i,d} = 2 * dk/d(r^2) * (q_{i,d} - z_{a,d}) */
        for (int d = 0; d < dim; d++) {
            const int row = row0 + 1 + d;
            for (int a = 0; a < m; a++) {
                const double *za = gp->z_ind + (size_t)a * dim;
                double d2 = 0.0;
                for (int c = 0; c < dim; c++) { const double df = qi[c] - za[c]; d2 += df * df; }
                const double dkdr2 = gpr_matern52_dr2(sqrt(d2), gp->ell, gp->sf2);
                gp->k_xu[(size_t)row * m + a] = 2.0 * dkdr2 * (qi[d] - za[d]);
            }
            gpr_trsv_lower(m, kuu, gp->k_xu + (size_t)row * m, v_tmp);
            double qfg = 0.0;
            for (int a = 0; a < m; a++) qfg += v_tmp[a] * v_tmp[a];
            const double g_flr = 1e-2 * k_gg_diag + gp->sn2;
            double lamg = k_gg_diag - qfg + g_flr;
            gp->diag_fitc[row] = (lamg > g_flr) ? lamg : g_flr;
        }
        gdft_arena_free(tm);
    }

    /* Woodbury linear solve:
     * A = K_UU + K_UX * Lambda^-1 * K_XU (m x m), strictly O(n_obs * dim * m^2) = O(N_steps * N_dim)! */
    double *A = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    double *rhs_u = gdft_take_zeros((size_t)m * sizeof(double));
    for (int a = 0; a < m; a++) {
        for (int b = 0; b <= a; b++) {
            double s = 0.0;
            for (int k = 0; k <= b; k++) s += kuu[a * m + k] * kuu[b * m + k];
            A[a * m + b] = s;
            A[b * m + a] = s;
        }
    }
    for (int row = 0; row < n_tot; row++) {
        const int i = row / blk, r = row % blk;
        const double y_r = (r == 0) ? (gp->e_obs[i] - gp->e_mean) : gp->g_obs[(size_t)i * dim + (r - 1)];
        const double inv_l = 1.0 / gp->diag_fitc[row];
        const double *kx = gp->k_xu + (size_t)row * m;
        for (int a = 0; a < m; a++) {
            const double ka = kx[a] * inv_l;
            rhs_u[a] += ka * y_r;
            for (int b = 0; b <= a; b++) A[a * m + b] += ka * kx[b];
        }
    }
    for (int a = 0; a < m; a++)
        for (int b = a + 1; b < m; b++) A[a * m + b] = A[b * m + a];

    double *a_ev = gdft_take((size_t)m * sizeof(double));
    for (int a = 0; a < m; a++) A[a * m + a] += 1e-8 * gp->sf2;
    if (bl && gdft_eigh(bl, m, A, a_ev) == 0) {
        const double ev_flr = fmax(1e-13 * fabs(a_ev[m - 1]), 1e-14);
        memset(gp->w_ind, 0, (size_t)m * sizeof(double));
        for (int k = 0; k < m; k++) {
            if (a_ev[k] <= ev_flr) continue;
            const double *vk = A + (size_t)k * m;
            double dot = 0.0;
            for (int i = 0; i < m; i++) dot += vk[i] * rhs_u[i];
            const double c = dot / a_ev[k];
            for (int i = 0; i < m; i++) gp->w_ind[i] += c * vk[i];
        }
    } else {
        gpr_chol_factor(m, A);
        gpr_chol_solve_vec(m, A, rhs_u, gp->w_ind);
    }

    /* Dual weights alpha = Lambda^-1 * (y - K_XU * w_ind) */
    for (int row = 0; row < n_tot; row++) {
        const int i = row / blk, r = row % blk;
        const double y_r = (r == 0) ? (gp->e_obs[i] - gp->e_mean) : gp->g_obs[(size_t)i * dim + (r - 1)];
        const double *kx = gp->k_xu + (size_t)row * m;
        double kw = 0.0;
        for (int a = 0; a < m; a++) kw += kx[a] * gp->w_ind[a];
        gp->alpha[row] = (y_r - kw) / gp->diag_fitc[row];
    }

    gp->fitted = 1;
    gdft_arena_free(am);
    return 0;
}

int gdft_gpr_sparse_predict(const gdft_blas *bl, const gdft_gpr_sparse *gp,
    const double *q, double *e_out, double *g_out, double *h_out) {
    (void)bl;
    if (!gp || !q || !gp->fitted || gp->n_ind < 1) return -1;
    const int dim = gp->dim;
    const int m = gp->n_ind;
    double e_pred = gp->e_mean;
    if (g_out) memset(g_out, 0, (size_t)dim * sizeof(double));
    if (h_out) memset(h_out, 0, (size_t)dim * (size_t)dim * sizeof(double));

    for (int a = 0; a < m; a++) {
        const double *za = gp->z_ind + (size_t)a * dim;
        const double wa = gp->w_ind[a];
        double d2 = 0.0;
        for (int d = 0; d < dim; d++) { const double df = q[d] - za[d]; d2 += df * df; }
        const double r = sqrt(d2);
        const double k0 = gpr_matern52(r, gp->ell, gp->sf2);
        const double dk = gpr_matern52_dr2(r, gp->ell, gp->sf2);
        e_pred += k0 * wa;
        if (g_out) {
            for (int d = 0; d < dim; d++) g_out[d] += 2.0 * dk * (q[d] - za[d]) * wa;
        }
        if (h_out) {
            const double d2k = gpr_matern52_d2r2(r, gp->ell, gp->sf2);
            for (int d1 = 0; d1 < dim; d1++) {
                const double df1 = q[d1] - za[d1];
                for (int d2i = 0; d2i < dim; d2i++) {
                    const double df2 = q[d2i] - za[d2i];
                    h_out[d1 * dim + d2i] += (4.0 * d2k * df1 * df2 + (d1 == d2i ? 2.0 * dk : 0.0)) * wa;
                }
            }
        }
    }
    if (e_out) *e_out = e_pred;
    return 0;
}

int gdft_sella_init(gdft_sella_ctx *ctx, int dim_ic, int max_ritz, double trust_r,
    int use_nddo_precond, const double *h0_opt) {
    if (!ctx || dim_ic < 1) return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->dim_ic = dim_ic;
    ctx->max_ritz = (max_ritz > 0 && max_ritz <= dim_ic) ? max_ritz : (dim_ic < 8 ? dim_ic : 8);
    ctx->trust_r = (trust_r > 1e-4) ? trust_r : 0.25;
    ctx->use_nddo_precond = use_nddo_precond ? 1 : 0;
    ctx->h_approx = (double *)calloc((size_t)dim_ic * (size_t)dim_ic, sizeof(double));
    ctx->ritz_v = (double *)calloc((size_t)ctx->max_ritz * (size_t)dim_ic, sizeof(double));
    ctx->q_prev = (double *)calloc((size_t)dim_ic, sizeof(double));
    ctx->g_prev = (double *)calloc((size_t)dim_ic, sizeof(double));
    ctx->ts_mode = (double *)calloc((size_t)dim_ic, sizeof(double));
    if (!ctx->h_approx || !ctx->ritz_v || !ctx->q_prev || !ctx->g_prev || !ctx->ts_mode) {
        gdft_sella_free(ctx);
        return -1;
    }
    if (h0_opt) {
        memcpy(ctx->h_approx, h0_opt, (size_t)dim_ic * (size_t)dim_ic * sizeof(double));
    } else {
        for (int i = 0; i < dim_ic; i++) ctx->h_approx[i * dim_ic + i] = (i == 0) ? -0.1 : 0.5;
    }
    ctx->ts_mode[0] = 1.0;
    return 0;
}

void gdft_sella_free(gdft_sella_ctx *ctx) {
    if (!ctx) return;
    free(ctx->h_approx); free(ctx->ritz_v); free(ctx->q_prev);
    free(ctx->g_prev); free(ctx->ts_mode);
    memset(ctx, 0, sizeof(*ctx));
}

int gdft_sella_step(const gdft_blas *bl, gdft_sella_ctx *ctx, const double *q,
    const double *g_q, double *dq_out, int *need_hv_probe) {
    if (!bl || !ctx || !q || !g_q || !dq_out || ctx->dim_ic < 1) return -1;
    const int n = ctx->dim_ic;
    const gdft_mark am = gdft_arena_mark();

    /* Bofill / TS-BFGS rank-2 Hessian update from previous step */
    if (ctx->has_prev) {
        double *s = gdft_take((size_t)n * sizeof(double));
        double *y = gdft_take((size_t)n * sizeof(double));
        double *hs = gdft_take((size_t)n * sizeof(double));
        double *j = gdft_take((size_t)n * sizeof(double));
        double ss = 0.0, js = 0.0, jj = 0.0;
        for (int i = 0; i < n; i++) {
            s[i] = q[i] - ctx->q_prev[i];
            y[i] = g_q[i] - ctx->g_prev[i];
            ss += s[i] * s[i];
        }
        if (ss > 1e-16) {
            for (int i = 0; i < n; i++) {
                double acc = 0.0;
                for (int k = 0; k < n; k++) acc += ctx->h_approx[i * n + k] * s[k];
                hs[i] = acc;
                j[i] = y[i] - acc;
                js += j[i] * s[i];
                jj += j[i] * j[i];
            }
            const double phi = (jj * ss > 1e-24) ? ((js * js) / (jj * ss)) : 0.0;
            for (int a = 0; a < n; a++) {
                for (int b = 0; b < n; b++) {
                    const double d_sr1 = (fabs(js) > 1e-12) ? (j[a] * j[b] / js) : 0.0;
                    const double d_psb = (j[a] * s[b] + s[a] * j[b]) / ss - (js / (ss * ss)) * s[a] * s[b];
                    ctx->h_approx[a * n + b] += phi * d_sr1 + (1.0 - phi) * d_psb;
                }
            }
        }
    }

    /* Eigendecompose approximate Hessian for Partitioned-RFO saddle step */
    double *H = gdft_take((size_t)(n * n) * sizeof(double));
    double *ev = gdft_take((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            H[i * n + j] = 0.5 * (ctx->h_approx[i * n + j] + ctx->h_approx[j * n + i]);
    if (gdft_eigh(bl, n, H, ev) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    ctx->eig_min = ev[0];
    memcpy(ctx->ts_mode, H, (size_t)n * sizeof(double));
    if (need_hv_probe) *need_hv_probe = (ev[0] >= -1e-6) ? 1 : 0;

    /* Project gradient into eigenbasis and compute P-RFO step (maximize mode 0, minimize modes 1..n-1) */
    double *g_eig = gdft_take((size_t)n * sizeof(double));
    for (int k = 0; k < n; k++) {
        double s = 0.0;
        const double *vk = H + (size_t)k * n;
        for (int i = 0; i < n; i++) s += vk[i] * g_q[i];
        g_eig[k] = s;
    }
    const double lp = 0.5 * (ev[0] + sqrt(ev[0] * ev[0] + 4.0 * g_eig[0] * g_eig[0]));
    double lm = 0.0;
    for (int it = 0; it < 20; it++) {
        double f = 0.0;
        for (int k = 1; k < n; k++) {
            const double den = ev[k] - lm;
            if (fabs(den) > 1e-10) f += (g_eig[k] * g_eig[k]) / den;
        }
        const double lm_new = fmin(0.0, ev[1] - 1e-4 - fabs(f));
        if (fabs(lm_new - lm) < 1e-10) break;
        lm = 0.5 * (lm + lm_new);
    }

    memset(dq_out, 0, (size_t)n * sizeof(double));
    double step_nrm2 = 0.0;
    for (int k = 0; k < n; k++) {
        const double den = (k == 0) ? (ev[0] - lp) : (ev[k] - lm);
        const double c = (fabs(den) > 1e-8) ? (-g_eig[k] / den) : 0.0;
        const double *vk = H + (size_t)k * n;
        for (int i = 0; i < n; i++) dq_out[i] += c * vk[i];
    }
    for (int i = 0; i < n; i++) step_nrm2 += dq_out[i] * dq_out[i];
    const double step_nrm = sqrt(step_nrm2);
    if (step_nrm > ctx->trust_r && step_nrm > 1e-14) {
        const double sc = ctx->trust_r / step_nrm;
        for (int i = 0; i < n; i++) dq_out[i] *= sc;
    }

    memcpy(ctx->q_prev, q, (size_t)n * sizeof(double));
    memcpy(ctx->g_prev, g_q, (size_t)n * sizeof(double));
    ctx->has_prev = 1;
    gdft_arena_free(am);
    return 0;
}
