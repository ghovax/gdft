/* Subtractive 2-layer and 3-layer ONIOM (QM/QM, QM/SE, EmbedCharge) for SP, Force, and Opt. */
#include "gdft_arena.h"
#include "../priv.h"

/* Staged ONIOM ScaleCharge factor (gdft_job.oniom_scale): 0/unset keeps the neutral default; the route still rejects the option (interim), direct API users may set it. */
static const double _ONIOM_SCALE_CHARGE = 1.0;
static const double _ONIOM_LINK_G = 0.723886;
static const int _ONIOM_OPT_MAXIT = 64;
static const double _ONIOM_OPT_FMAX = 4.5e-4;
static const double _ONIOM_OPT_STEP = 0.1;

enum {
    ONIOM_EVAL_GRAD = 1u,
    ONIOM_EVAL_PROP = 2u,
};

typedef struct {
    gdft_scf_state slot[5]; /* 0: real_low, 1: mod_low, 2: mod_high, 3: mid_low, 4: mid_med */
} oniom_cache_t;

static void oniom_cache_free(oniom_cache_t *c) {
    for (int i = 0; i < 5; i++) {
        free(c->slot[i].dm);
        c->slot[i].dm = NULL, c->slot[i].size = 0;
    }
}

static int eval_layer(const gdft_job *base, const gdft_oniom_spec *sp, int lay, int n_at, const int *z,
    const double *xyz, int nchg, const double *chg_xyz, const double *chg_q, unsigned eval_flags,
    gdft_scf_state *scf_st, double *e_out, double *g_out, double *q_out, int *iters_out) {
    const int want_grad = (eval_flags & ONIOM_EVAL_GRAD) != 0;
    const int want_prop = (eval_flags & ONIOM_EVAL_PROP) != 0;
    gdft_job pt = *base;
    pt.func = sp->funcs[lay];
    pt.basis = sp->bases[lay];
    pt.elems = sp->elems[lay];
    pt.nelem = sp->nelems[lay];
    pt.nddo = sp->nddo[lay];
    pt.natm = n_at;
    pt.z = z;
    pt.xyz = xyz;
    pt.nchg = nchg;
    pt.chg_xyz = chg_xyz;
    pt.chg_q = chg_q;
    pt.ck = NULL;
    pt.ck_path = NULL;
    pt.on_scf = NULL;
    pt.on_td = NULL;
    pt.prop_flags = 0;

    const gdft_mark pm = gdft_arena_mark();
    gdft_prop prop = { 0 };
    if (want_prop) {
        prop.cap = 64 * n_at + 16;
        prop.eps = gdft_take_zeros((size_t)prop.cap * sizeof(double));
        prop.irr = gdft_take_zeros((size_t)prop.cap * sizeof(int));
        prop.cond = gdft_take_zeros((size_t)(n_at * n_at) * sizeof(double));
        if (!prop.eps || !prop.irr || !prop.cond) {
            gdft_arena_free(pm);
            return -1;
        }
    }
    gdft_res r = { .grad = want_grad ? g_out : NULL, .prop = want_prop ? &prop : NULL };
    const int st = gdft_job_run(&pt, want_grad ? GDFT_FORCE : GDFT_SP, scf_st, &r);
    if (st == 0 && !r.scf_unconv) {
        *e_out = r.energy;
        *iters_out += r.iters;
        if (want_prop && q_out) {
            for (int a = 0; a < n_at; a++) {
                double pop = 0.0;
                for (int b = 0; b < n_at; b++)
                    pop += (double)prop.cond[a * n_at + b];
                q_out[a] = (double)z[a] - pop;
            }
        }
    }
    gdft_arena_free(pm);
    return (st != 0 || r.scf_unconv) ? -1 : 0;
}

static void proj_grad(const gdft_oniom_spec *sp, int real_n, int max_lay, const double *g_mod, double sign,
    double *g_real) {
    int idx = 0;
    for (int a = 0; a < real_n; a++) {
        if (sp->layer[a] <= max_lay) {
            for (int c = 0; c < 3; c++)
                g_real[3 * a + c] += sign * g_mod[3 * idx + c];
            idx++;
        }
    }
    for (int a = 0; a < real_n; a++) {
        if (sp->layer[a] > max_lay && sp->link_host[a] >= 0 && sp->layer[sp->link_host[a]] <= max_lay) {
            const int h = sp->link_host[a];
            const double g = sp->link_scale[a] > 0.0 ? sp->link_scale[a] : _ONIOM_LINK_G;
            for (int c = 0; c < 3; c++) {
                g_real[3 * h + c] += sign * (1.0 - g) * g_mod[3 * idx + c];
                g_real[3 * a + c] += sign * g * g_mod[3 * idx + c];
            }
            idx++;
        }
    }
}

static int eval_oniom_pt(const gdft_job *job, const gdft_oniom_spec *sp, const double *xyz, int want_grad,
    oniom_cache_t *cache, double *e_out, double *g_out, int *iters_out) {
    const int n = job->natm, dof = 3 * n;
    const gdft_mark omk = gdft_arena_mark();
    int *mz = gdft_take((size_t)n * sizeof(int));
    double *mxyz = gdft_take((size_t)dof * sizeof(double));
    double *g_real = gdft_take_zeros((size_t)dof * sizeof(double));
    double *g_mod = gdft_take_zeros((size_t)dof * sizeof(double));
    double *q_real = sp->embed ? gdft_take_zeros((size_t)n * sizeof(double)) : NULL;
    double *cxyz = sp->embed ? gdft_take_zeros((size_t)dof * sizeof(double)) : NULL;
    double *cq = sp->embed ? gdft_take_zeros((size_t)n * sizeof(double)) : NULL;
    if (!mz || !mxyz || !g_real || !g_mod || (sp->embed && (!q_real || !cxyz || !cq))) {
        gdft_arena_free(omk);
        return -1;
    }

    const int low_lay = sp->nlayers == 3 ? 2 : 1;
    double e_real_low = 0.0;
    const unsigned grad_flag = want_grad ? ONIOM_EVAL_GRAD : 0u;
    if (eval_layer(job, sp, low_lay, n, job->z, xyz, 0, NULL, NULL, grad_flag | (sp->embed ? ONIOM_EVAL_PROP : 0u), cache ? &cache->slot[0] : NULL, &e_real_low, g_real,
            q_real, iters_out)) {
        gdft_arena_free(omk);
        return -1;
    }
    if (want_grad && g_out)
        memcpy(g_out, g_real, (size_t)dof * sizeof(double));

    int nchg = 0;
    if (sp->embed) {
        const double sc = job->oniom_scale > 0.0 ? job->oniom_scale : _ONIOM_SCALE_CHARGE;
        for (int a = 0; a < n; a++) {
            if (sp->layer[a] > 0 && sp->link_host[a] < 0) {
                cxyz[3 * nchg + 0] = xyz[3 * a + 0];
                cxyz[3 * nchg + 1] = xyz[3 * a + 1];
                cxyz[3 * nchg + 2] = xyz[3 * a + 2];
                cq[nchg++] = sc * q_real[a];
            }
        }
    }

    /* Build Model_H (layer == 0 + link caps) */
    int nm0 = 0;
    for (int a = 0; a < n; a++) {
        if (sp->layer[a] == 0) {
            mz[nm0] = job->z[a];
            for (int c = 0; c < 3; c++)
                mxyz[3 * nm0 + c] = xyz[3 * a + c];
            nm0++;
        }
    }
    for (int a = 0; a < n; a++) {
        if (sp->layer[a] > 0 && sp->link_host[a] >= 0 && sp->layer[sp->link_host[a]] == 0) {
            const int h = sp->link_host[a];
            const double g = sp->link_scale[a] > 0.0 ? sp->link_scale[a] : _ONIOM_LINK_G;
            mz[nm0] = sp->link_z[a] > 0 ? sp->link_z[a] : 1;
            for (int c = 0; c < 3; c++)
                mxyz[3 * nm0 + c] = xyz[3 * h + c] + g * (xyz[3 * a + c] - xyz[3 * h + c]);
            nm0++;
        }
    }

    double e_m0_high = 0.0, e_m0_next = 0.0;
    if (eval_layer(job, sp, 0, nm0, mz, mxyz, nchg, cxyz, cq, grad_flag, cache ? &cache->slot[1] : NULL, &e_m0_high, g_mod, NULL, iters_out)) {
        gdft_arena_free(omk);
        return -1;
    }
    if (want_grad && g_out)
        proj_grad(sp, n, 0, g_mod, 1.0, g_out);

    if (eval_layer(job, sp, 1, nm0, mz, mxyz, 0, NULL, NULL, grad_flag, cache ? &cache->slot[2] : NULL, &e_m0_next, g_mod, NULL, iters_out)) {
        gdft_arena_free(omk);
        return -1;
    }
    if (want_grad && g_out)
        proj_grad(sp, n, 0, g_mod, -1.0, g_out);

    double e_tot = e_real_low + e_m0_high - e_m0_next;
    if (sp->nlayers == 3) {
        /* Build Model_HM (layer <= 1 + link caps) */
        int nm1 = 0;
        for (int a = 0; a < n; a++) {
            if (sp->layer[a] <= 1) {
                mz[nm1] = job->z[a];
                for (int c = 0; c < 3; c++)
                    mxyz[3 * nm1 + c] = xyz[3 * a + c];
                nm1++;
            }
        }
        for (int a = 0; a < n; a++) {
            if (sp->layer[a] > 1 && sp->link_host[a] >= 0 && sp->layer[sp->link_host[a]] <= 1) {
                const int h = sp->link_host[a];
                const double g = sp->link_scale[a] > 0.0 ? sp->link_scale[a] : _ONIOM_LINK_G;
                mz[nm1] = sp->link_z[a] > 0 ? sp->link_z[a] : 1;
                for (int c = 0; c < 3; c++)
                    mxyz[3 * nm1 + c] = xyz[3 * h + c] + g * (xyz[3 * a + c] - xyz[3 * h + c]);
                nm1++;
            }
        }
        double e_m1_med = 0.0, e_m1_low = 0.0;
        if (eval_layer(job, sp, 1, nm1, mz, mxyz, 0, NULL, NULL, grad_flag, cache ? &cache->slot[3] : NULL, &e_m1_med, g_mod, NULL, iters_out)) {
            gdft_arena_free(omk);
            return -1;
        }
        if (want_grad && g_out)
            proj_grad(sp, n, 1, g_mod, 1.0, g_out);
        if (eval_layer(job, sp, 2, nm1, mz, mxyz, 0, NULL, NULL, grad_flag, cache ? &cache->slot[4] : NULL, &e_m1_low, g_mod, NULL, iters_out)) {
            gdft_arena_free(omk);
            return -1;
        }
        if (want_grad && g_out)
            proj_grad(sp, n, 1, g_mod, -1.0, g_out);
        e_tot += e_m1_med - e_m1_low;
    }

    *e_out = e_tot;
    gdft_arena_free(omk);
    return 0;
}

int gdft_oniom_run(const gdft_job *job, const gdft_oniom_spec *sp, gdft_work work, int opt, double *xyz_out, gdft_res *res) {
    if (!job || !sp || sp->nlayers < 2 || sp->nlayers > 3)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const int want_grad = (work == GDFT_FORCE || opt);
    double *x = malloc((size_t)dof * sizeof(double));
    double *g = want_grad ? calloc((size_t)dof, sizeof(double)) : NULL;
    if (!x || (want_grad && !g)) {
        free(x), free(g);
        return -1;
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    int iters = 0, st = 0, conv = 1, steps = 1;
    double e = 0.0;

    oniom_cache_t cache = { 0 };
    if (!opt) {
        st = eval_oniom_pt(job, sp, x, want_grad, &cache, &e, g, &iters);
    } else {
        /* BFGS optimization on subtractive ONIOM surface with per-layer density carry. */
        double *hinv = calloc((size_t)(dof * dof), sizeof(double));
        double *xp = calloc((size_t)dof, sizeof(double));
        double *gp = calloc((size_t)dof, sizeof(double));
        if (!hinv || !xp || !gp) {
            free(hinv), free(xp), free(gp);
            oniom_cache_free(&cache);
            free(x), free(g);
            return -1;
        }
        for (int i = 0; i < dof; i++)
            hinv[i * dof + i] = 1.0;
        const int maxit = job->opt_maxit > 0 ? job->opt_maxit : _ONIOM_OPT_MAXIT;
        conv = 0;
        for (steps = 1; steps <= maxit; steps++) {
            if (eval_oniom_pt(job, sp, x, 1, &cache, &e, g, &iters)) {
                st = -1;
                break;
            }
            double gmax = 0.0;
            for (int i = 0; i < dof; i++)
                if (fabs(g[i]) > gmax)
                    gmax = fabs(g[i]);
            if (gmax < _ONIOM_OPT_FMAX) {
                conv = 1;
                break;
            }
            gdft_bfgs_step(dof, steps == 1, x, xp, g, gp, hinv, _ONIOM_OPT_STEP);
        }
        free(hinv), free(xp), free(gp);
    }

    res->energy = e;
    res->iters = iters;
    res->steps = steps;
    res->converged = conv;
    if (want_grad && res->grad) {
        memcpy(res->grad, g, (size_t)dof * sizeof(double));
        double gmax = 0.0;
        for (int i = 0; i < dof; i++)
            if (fabs(g[i]) > gmax)
                gmax = fabs(g[i]);
        res->grad_max = gmax;
    }
    if (xyz_out)
        memcpy(xyz_out, x, (size_t)dof * sizeof(double));
    oniom_cache_free(&cache);
    free(x), free(g);
    return st;
}
