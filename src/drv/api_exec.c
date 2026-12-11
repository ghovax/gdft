/* Orthogonal, batteries-included C execution and composable workflow engine built on libgdft. */
#include "gdft/gdft_analysis.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_common.h"
#include "gdft/gdft_parallel.h"
#include "priv.h"
#include "mp2/priv.h"
#include "td/td.h"
#include "gdft/gdft_posthf.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double _API_JK_SCHWARZ_TOL = 1e-13;

static int set_diag(gdft_diag *d, int code, const char *field, const char *msg) {
    if (d) {
        d->code = code;
        snprintf(d->field, sizeof(d->field), "%s", field ? field : "");
        snprintf(d->msg, sizeof(d->msg), "%s", msg ? msg : "");
    }
    return code;
}

static double calc_enuc(const gdft_mol_spec *mol) {
    double enuc = 0.0;
    for (int i = 0; i < mol->natm; i++) {
        if (mol->ghost && mol->ghost[i])
            continue;
        for (int j = i + 1; j < mol->natm; j++) {
            if (mol->ghost && mol->ghost[j])
                continue;
            const double dx = mol->xyz[3 * i + 0] - mol->xyz[3 * j + 0];
            const double dy = mol->xyz[3 * i + 1] - mol->xyz[3 * j + 1];
            const double dz = mol->xyz[3 * i + 2] - mol->xyz[3 * j + 2];
            enuc += (double)(mol->z[i] * mol->z[j]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }
    return enuc;
}

typedef struct {
    gdft_func_handle *func;
    int *ncore;
    gdft_job job;
} exec_ctx;

static void exec_ctx_free(exec_ctx *c) {
    if (!c)
        return;
    if (c->func)
        gdft_func_close(c->func);
    free(c->ncore);
    memset(c, 0, sizeof(*c));
}

static int exec_ctx_build(exec_ctx *c, const gdft_mol_spec *mol, const gdft_scf_cfg *scf, int post_hf,
    gdft_diag *diag) {
    memset(c, 0, sizeof(*c));
    const int is_gen = (mol->basis && !strncmp(mol->basis, "gen\n", 4)) ? 1 : 0;
    const char *bkey = is_gen ? "gen" : gdft_basis_key(mol->basis);
    if (!bkey) {
        char buf[256];
        snprintf(buf, sizeof(buf), "unknown basis set '%s'", mol->basis ? mol->basis : "");
        return set_diag(diag, GDFT_ERR_BASIS, "basis", buf);
    }
    gdft_func_id fid = GDFT_FUNC_HF;
    if (scf->method == GDFT_METHOD_RKS || scf->method == GDFT_METHOD_UKS || scf->method == GDFT_METHOD_ROKS) {
        if (!gdft_func_resolve(scf->xc, &fid) || fid == GDFT_FUNC_HF) {
            char buf[256];
            snprintf(buf, sizeof(buf), "unknown or non-DFT xc functional '%s'", scf->xc ? scf->xc : "");
            return set_diag(diag, GDFT_ERR_FUNC, "xc", buf);
        }
    }
    if (post_hf == 1)
        fid = GDFT_FUNC_MP2;
    else if (post_hf == 2)
        fid = GDFT_FUNC_CCSD;
    else if (post_hf == 3)
        fid = GDFT_FUNC_CCSDT;
    else if (post_hf == 4)
        fid = GDFT_FUNC_CASSCF;
    else if (post_hf == 5)
        fid = GDFT_FUNC_MRCI;
    else if (post_hf == 6)
        fid = GDFT_FUNC_MP3;
    else if (post_hf == 7)
        fid = GDFT_FUNC_MP4;
    else if (post_hf == 8)
        fid = GDFT_FUNC_MP4SDQ;
    else if (post_hf == 9)
        fid = GDFT_FUNC_CISD;
    else if (post_hf == 10)
        fid = GDFT_FUNC_QCISD;
    else if (post_hf == 11)
        fid = GDFT_FUNC_QCISDT;
    else if (post_hf == 12)
        fid = GDFT_FUNC_EOMCCSD;

    c->func = gdft_func_open(fid);
    if (!c->func) {
        char buf[256];
        snprintf(buf, sizeof(buf), "failed to initialize functional '%s'", scf->xc ? scf->xc : "hf");
        return set_diag(diag, GDFT_ERR_FUNC, "xc", buf);
    }
    c->ncore = calloc((size_t)(mol->natm > 0 ? mol->natm : 1), sizeof(int));
    if (!c->ncore) {
        exec_ctx_free(c);
        return set_diag(diag, GDFT_ERR_ALLOC, "ncore", "out of memory");
    }
    char ebuf[256] = "";
    const int nthr = scf->nthreads > 0 ? scf->nthreads : 4;
    if (gdft_job_setup(&c->job, mol, scf, c->func, nthr, c->ncore, ebuf, sizeof(ebuf)) != 0) {
        exec_ctx_free(c);
        return set_diag(diag, GDFT_ERR_BASIS, "basis", ebuf[0] ? ebuf : "failed to initialize basis/job");
    }
    c->job.post_hf = post_hf;
    return set_diag(diag, GDFT_OK, "", "");
}

static int fill_mf_ckpt(gdft_mf_res *out, const gdft_mol_spec *mol, const gdft_res *res,
    const gdft_prop *prop, gdft_ckpt *ck, gdft_diag *diag) {
    const int natm = mol->natm;
    const int nao = ck->nao;
    const int nmo = ck->nmo;
    const int unres = (ck->mo_b != NULL) ? 1 : 0;

    int sum_z = 0;
    for (int i = 0; i < natm; i++)
        if (!mol->ghost || !mol->ghost[i])
            sum_z += mol->z[i];
    const int nelec = sum_z - mol->charge;
    const int nalpha = (nelec + mol->spin) / 2;
    const int nbeta = (nelec - mol->spin) / 2;

    out->converged = res->scf_unconv == 0 ? 1 : 0;
    out->iters = res->iters;
    out->nao = nao;
    out->nmo = nmo;
    out->nalpha = nalpha;
    out->nbeta = nbeta;
    out->unres = unres;
    out->natm = natm;
    out->e_tot = res->energy;
    out->e_nuc = calc_enuc(mol);
    out->e_elec = res->energy - out->e_nuc;
    out->e_disp = res->e_disp;
    out->e_solv = res->smd_cds;
    out->s2 = res->s2;
    out->s2a = res->s2a;
    if (prop) {
        out->dip[0] = prop->mom[0];
        out->dip[1] = prop->mom[1];
        out->dip[2] = prop->mom[2];
    }

    const size_t nmo_sz = nmo > 0 ? (size_t)nmo : 1;
    const size_t mo_sz = (nao > 0 && nmo > 0) ? (size_t)nao * (size_t)nmo : 1;
    const size_t dm_sz = nao > 0 ? (size_t)nao * (size_t)nao : 1;

    out->mo_energy = calloc(nmo_sz, sizeof(double));
    out->mo_coeff = calloc(mo_sz, sizeof(double));
    out->mo_occ = calloc(nmo_sz, sizeof(double));
    out->dm = calloc(dm_sz, sizeof(double));
    out->mulliken = calloc((size_t)natm, sizeof(double));
    if (!out->mo_energy || !out->mo_coeff || !out->mo_occ || !out->dm || !out->mulliken)
        return set_diag(diag, GDFT_ERR_ALLOC, "mf", "out of memory allocating mean-field result");

    if (ck->eps && nmo > 0)
        memcpy(out->mo_energy, ck->eps, (size_t)nmo * sizeof(double));
    if (ck->mo && nao > 0 && nmo > 0)
        memcpy(out->mo_coeff, ck->mo, (size_t)nao * (size_t)nmo * sizeof(double));

    if (unres) {
        out->mo_energy_b = calloc(nmo_sz, sizeof(double));
        out->mo_coeff_b = calloc(mo_sz, sizeof(double));
        out->mo_occ_b = calloc(nmo_sz, sizeof(double));
        out->dm_b = calloc(dm_sz, sizeof(double));
        if (!out->mo_energy_b || !out->mo_coeff_b || !out->mo_occ_b || !out->dm_b)
            return set_diag(diag, GDFT_ERR_ALLOC, "mf", "out of memory allocating unrestricted mean-field result");
        if (ck->eps_b && nmo > 0)
            memcpy(out->mo_energy_b, ck->eps_b, (size_t)nmo * sizeof(double));
        if (ck->mo_b && nao > 0 && nmo > 0)
            memcpy(out->mo_coeff_b, ck->mo_b, (size_t)nao * (size_t)nmo * sizeof(double));
        for (int i = 0; i < nmo; i++) {
            out->mo_occ[i] = i < nalpha ? 1.0 : 0.0;
            out->mo_occ_b[i] = i < nbeta ? 1.0 : 0.0;
        }
        if (ck->dens && ck->spin_dens && nao > 0) {
            for (size_t i = 0; i < dm_sz; i++) {
                out->dm[i] = 0.5 * (ck->dens[i] + ck->spin_dens[i]);
                out->dm_b[i] = 0.5 * (ck->dens[i] - ck->spin_dens[i]);
            }
        }
    } else {
        for (int i = 0; i < nmo; i++) {
            if (i < nbeta)
                out->mo_occ[i] = 2.0;
            else if (i < nalpha)
                out->mo_occ[i] = 1.0;
            else
                out->mo_occ[i] = 0.0;
        }
        if (ck->dens && nao > 0)
            memcpy(out->dm, ck->dens, dm_sz * sizeof(double));
    }

    if (prop && prop->cond) {
        for (int a = 0; a < natm; a++) {
            double pop = 0.0;
            for (int b = 0; b < natm; b++)
                pop += prop->cond[a * natm + b];
            const double za = (mol->ghost && mol->ghost[a]) ? 0.0 : (double)mol->z[a];
            out->mulliken[a] = za - pop;
        }
    }

    /* Transfer ownership of in-memory checkpoint into out->ckpt. */
    out->ckpt = *ck;
    memset(ck, 0, sizeof(*ck));
    return set_diag(diag, GDFT_OK, "", "");
}

static int validate_parent_mf(const gdft_mol_spec *mol, const gdft_mf_res *mf, gdft_diag *diag) {
    if (!mf)
        return GDFT_OK;
    if (!mf->converged)
        return set_diag(diag, GDFT_ERR_STATE, "mf", "parent SCF state is not converged");
    if (mf->natm != mol->natm)
        return set_diag(diag, GDFT_ERR_STATE, "mf", "parent SCF state atom count does not match molecule");
    return GDFT_OK;
}

int gdft_exec_scf(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess, gdft_mf_res *out,
    gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_mf_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    gdft_ckpt ck = { 0 };
    ctx.job.ck = &ck;
    ctx.job.ck_path = NULL;
    gdft_warm warm = { 0 };
    if (guess && guess->natm == mol->natm && guess->dens && guess->nao > 0) {
        const int is_u = (scf->method == GDFT_METHOD_UHF || scf->method == GDFT_METHOD_UKS);
        const size_t nn = (size_t)guess->nao * (size_t)guess->nao;
        const size_t ns = is_u ? 2 : 1;
        warm.dens = malloc(ns * nn * sizeof(double));
        if (warm.dens) {
            warm.size = (int64_t)(ns * nn);
            if (is_u && guess->spin_dens) {
                for (size_t i = 0; i < nn; i++) {
                    warm.dens[i] = 0.5 * (guess->dens[i] + guess->spin_dens[i]);
                    warm.dens[nn + i] = 0.5 * (guess->dens[i] - guess->spin_dens[i]);
                }
            } else {
                memcpy(warm.dens, guess->dens, nn * sizeof(double));
                if (is_u)
                    memcpy(warm.dens + nn, guess->dens, nn * sizeof(double));
            }
        }
        ctx.job.guess = guess;
    }

    gdft_prop prop = { 0 };
    const int ncap = 4096;
    const size_t na2 = (size_t)mol->natm * (size_t)mol->natm;
    prop.cap = ncap;
    prop.eps = calloc((size_t)ncap, sizeof(double));
    prop.irr = calloc((size_t)ncap, sizeof(int));
    prop.cond = calloc(na2, sizeof(double));
    prop.eps_b = calloc((size_t)ncap, sizeof(double));
    prop.irr_b = calloc((size_t)ncap, sizeof(int));
    prop.spin = calloc(na2, sizeof(double));

    gdft_res res = { 0 };
    res.prop = (prop.eps && prop.irr && prop.cond && prop.eps_b && prop.irr_b && prop.spin) ? &prop : NULL;

    int jrc = (mol->n_tv > 0) ? gdft_pbc_run(&ctx.job, GDFT_SP, &res) : gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
    free(warm.dens);
    if (jrc != 0) {
        gdft_ckpt_free(&ck);
        free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_RUNTIME, "scf", "SCF execution failed");
    }

    rc = fill_mf_ckpt(out, mol, &res, res.prop, &ck, diag);
    gdft_ckpt_free(&ck);
    free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin);
    exec_ctx_free(&ctx);
    return rc;
}

static int api_compute_schwarz(const gdft_job *job, const gdft_mol *m, double *schwarz);

/* True when a converged parent mf can populate gdft_wfn directly without re-running SCF. */
static int api_mf_reusable(const gdft_job *job, const gdft_mol *m, const gdft_mf_res *mf) {
    if (!job || !m || !mf || !mf->converged || !mf->mo_coeff || !mf->mo_energy || !mf->dm)
        return 0;
    if (mf->nao != m->nao || mf->nmo <= 0 || mf->nmo > m->nao || job->ref != NULL)
        return 0;
    if (m->nspin == 1)
        return !mf->unres;
    return mf->unres && mf->mo_coeff_b && mf->mo_energy_b && mf->dm_b;
}

/* Populate a gdft_warm density guess from a converged parent mf when available. */
static void api_mf_warm(const gdft_mf_res *mf, int nao, int nspin, gdft_warm *warm) {
    memset(warm, 0, sizeof(*warm));
    if (!mf || !mf->converged || !mf->dm || mf->nao != nao)
        return;
    const size_t nn = (size_t)nao * (size_t)nao;
    const size_t ns = (nspin == 2) ? 2 : 1;
    warm->dens = malloc(ns * nn * sizeof(double));
    if (!warm->dens)
        return;
    warm->size = (int64_t)(ns * nn);
    memcpy(warm->dens, mf->dm, nn * sizeof(double));
    if (nspin == 2)
        memcpy(warm->dens + nn, mf->dm_b ? mf->dm_b : mf->dm, nn * sizeof(double));
}

/* Construct a complete gdft_wfn directly from a converged parent mf without re-running SCF. */
static int api_mf_wfn(gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_mf_res *mf,
    int need_df, int need_df_lr, int need_df_ri, gdft_res *res) {
    memset(w, 0, sizeof(*w));
    const int64_t n = m->nao, nn = n * n, nmo = mf->nmo;
    const int ns = m->nspin;
    double *C_d = calloc((size_t)(ns * nn), sizeof(double));
    double *eps_d = calloc((size_t)(ns * n), sizeof(double));
    double *C_f = calloc((size_t)(ns * n * nmo), sizeof(double));
    double *D_d = calloc((size_t)(ns * nn), sizeof(double));
    double *Dt_d = (ns == 2) ? calloc((size_t)nn, sizeof(double)) : D_d;
    double *D_f = calloc((size_t)nn, sizeof(double));
    double *Ds_f = calloc((size_t)(ns * nn), sizeof(double));
    double *C_occ = calloc((size_t)(ns * nn), sizeof(double));
    double *schwarz = calloc((size_t)((int64_t)m->nbas * m->nbas), sizeof(double));
    if (!C_d || !eps_d || !C_f || !D_d || !Dt_d || !D_f || !Ds_f || !C_occ || !schwarz) {
        if (Dt_d != D_d)
            free(Dt_d);
        free(C_d), free(eps_d), free(C_f), free(D_d), free(D_f), free(Ds_f), free(C_occ), free(schwarz);
        return -1;
    }
    for (int s = 0; s < ns; s++) {
        const double *cs = (s == 0) ? mf->mo_coeff : mf->mo_coeff_b;
        const double *es = (s == 0) ? mf->mo_energy : mf->mo_energy_b;
        const double *ds = (s == 0) ? mf->dm : mf->dm_b;
        memcpy(C_f + (int64_t)s * n * nmo, cs, (size_t)(n * nmo) * sizeof(double));
        for (int64_t r = 0; r < n; r++)
            memcpy(C_d + (int64_t)s * nn + r * n, cs + r * nmo, (size_t)nmo * sizeof(double));
        memcpy(eps_d + (int64_t)s * nmo, es, (size_t)nmo * sizeof(double));
        memcpy(D_d + (int64_t)s * nn, ds, (size_t)nn * sizeof(double));
        const int64_t no = m->nel[s];
        double *co = C_occ + (int64_t)s * n * m->nocc;
        for (int64_t r = 0; r < n; r++)
            for (int64_t k = 0; k < no && k < nmo; k++)
                co[r * no + k] = cs[r * nmo + k];
    }
    if (ns == 2) {
        for (int64_t i = 0; i < nn; i++)
            Dt_d[i] = D_d[i] + D_d[nn + i];
    }
    memcpy(D_f, Dt_d, (size_t)nn * sizeof(double));
    memcpy(Ds_f, D_d, (size_t)(ns * nn) * sizeof(double));

    w->n = n;
    w->nmo = nmo;
    w->C = C_d;
    w->eps = eps_d;
    w->D = Dt_d;
    w->schwarz = schwarz;
    w->C_f = C_f;
    w->D_f = D_f;
    w->C_occ = C_occ;
    w->Ds = D_d;
    w->Ds_f = Ds_f;
    w->tbls = (gdft_tbls) { m->natm, m->nbas, n, m->atm, m->bas, m->env, m->ao_offs, m->sh_atm };

    if (api_compute_schwarz(job, m, schwarz) != 0) {
        gdft_wfn_free(w, job);
        memset(w, 0, sizeof(*w));
        return -1;
    }
    const int use_ri = (need_df_ri && job->aux_ri && job->naux_ri > 0);
    if (need_df || !use_ri) {
        w->dfb = gdft_dfit_init(&w->df, job, m, schwarz, NULL);
        if (!w->dfb) {
            gdft_wfn_free(w, job);
            memset(w, 0, sizeof(*w));
            return -1;
        }
    }
    if (need_df_lr && job->func && job->func->hyb_lr != 0.0 && job->func->omega > 0.0) {
        if (!gdft_dfit_init(&w->df_lr, job, m, schwarz, &(gdft_dfit_opts) { .omega = job->func->omega })) {
            gdft_wfn_free(w, job);
            memset(w, 0, sizeof(*w));
            return -1;
        }
    }
    if (use_ri) {
        if (!gdft_dfit_init(&w->df_ri, job, m, schwarz,
                &(gdft_dfit_opts) { .mode = GDFT_DFIT_LAZY_RI, .aux = job->aux_ri, .naux = job->naux_ri })) {
            gdft_wfn_free(w, job);
            memset(w, 0, sizeof(*w));
            return -1;
        }
        if (!w->dfb)
            w->dfb = w->df_ri.store;
    }
    if (job->eps > 1.0) {
        w->solv = gdft_solv_open(job, m);
        const gdft_mark sm = gdft_arena_mark();
        double *v_solv = gdft_take((size_t)nn * sizeof(double));
        double e_solv = 0.0;
        int src_s = (!w->solv || !v_solv) ? -1 : gdft_solv_fock(w->solv, m, Dt_d, v_solv, &e_solv);
        gdft_arena_free(sm);
        if (src_s != 0) {
            gdft_wfn_free(w, job);
            memset(w, 0, sizeof(*w));
            return -1;
        }
    }
    if (res) {
        res->energy = mf->e_tot;
        res->scf_unconv = 0;
        res->nmo = nmo;
    }
    return 0;
}

int gdft_exec_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_grad_cfg *cfg, gdft_grad_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_grad_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_grad(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg) {
        ctx.job.root = cfg->root;
        ctx.job.root_tda = cfg->root_tda;
        ctx.job.td_noneq = cfg->td_noneq;
        if (cfg->root > 0 && ctx.job.nstates < cfg->root)
            ctx.job.nstates = cfg->root;
    }

    out->natm = mol->natm;
    out->grad = calloc((size_t)(3 * mol->natm), sizeof(double));
    if (!out->grad) {
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "grad", "out of memory allocating gradient buffer");
    }
    gdft_res res = { 0 };
    res.grad = out->grad;
    int jrc = 0;
    if (mol->n_tv > 0) {
        jrc = gdft_pbc_run(&ctx.job, GDFT_FORCE, &res);
    } else if (mf && mf->converged && ctx.job.func && ctx.job.func->mp2_wt == 0.0) {
        const gdft_blas *bl_s = ctx.job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx.job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx.job) == 0 && api_mf_reusable(&ctx.job, &m, mf)) {
            gdft_grid grid = { 0 };
            int grid_live = 0;
            if (ctx.job.func->is_dft) {
                gdft_grid_init_job(&grid, &m, &ctx.job, ctx.job.func->level > 0 ? 1 : 0, ctx.job.nthreads);
                grid_live = 1;
            }
            gdft_wfn w = { 0 };
            double mark = 0.0;
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 1, 1, 0, &res);
            if (!jrc)
                jrc = gdft_grad_run(&w, &ctx.job, &m, grid_live ? &grid : NULL, &res, &mark);
            if (!jrc && ctx.job.smd)
                jrc = gdft_smd_cds(&ctx.job, &m, NULL, res.grad);
            if (!jrc && ctx.job.disp)
                jrc = gdft_disp_d3(&ctx.job, &m, NULL, res.grad);
            if (!jrc && ctx.job.root > 0)
                jrc = gdft_td_run(&w, &ctx.job, &m, grid_live ? &grid : NULL, !ctx.job.root_tda, &res);
            if (!jrc && res.grad) {
                res.grad_max = 0.0;
                for (int i = 0; i < 3 * m.natm; i++)
                    res.grad_max = fmax(res.grad_max, fabs(res.grad[i]));
            }
            gdft_wfn_free(&w, &ctx.job);
            if (grid_live)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx.job, GDFT_FORCE, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        gdft_warm warm = { 0 };
        if (mf)
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
        jrc = gdft_job_run(&ctx.job, GDFT_FORCE, warm.dens ? &warm : NULL, &res);
        free(warm.dens);
    }
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        gdft_grad_res_free(out);
        return set_diag(diag, GDFT_ERR_RUNTIME, "grad", "analytic gradient execution failed");
    }
    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = (cfg && cfg->root > 0) ? res.energy_root : res.energy;
    out->grad_max = res.grad_max;
    return set_diag(diag, GDFT_OK, "", "");
}

static int exec_hess_core(exec_ctx *ctx, const gdft_mol_spec *mol, const gdft_mf_res *mf,
    const gdft_hess_cfg *cfg, gdft_hess_res *out, gdft_diag *diag) {
    if (mf && mf->ckpt.dens)
        ctx->job.guess = &mf->ckpt;
    if (cfg && cfg->cphf_maxit > 0)
        ctx->job.cphf_maxit = cfg->cphf_maxit;
    if (cfg && cfg->cphf_tol > 0.0) {
        ctx->job.cphf_tol = cfg->cphf_tol;
        ctx->job.cphf_conv = cfg->cphf_tol;
    }

    const int natm = mol->natm;
    const int nx = 3 * natm;
    out->natm = natm;
    out->grad = calloc((size_t)nx, sizeof(double));
    out->hess = calloc((size_t)(nx * nx), sizeof(double));
    out->dipd = calloc((size_t)(3 * nx), sizeof(double));
    if (!out->grad || !out->hess || !out->dipd) {
        gdft_hess_res_free(out);
        exec_ctx_free(ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "hess", "out of memory allocating Hessian buffers");
    }

    gdft_freq freq = { 0 };
    freq.hess = out->hess;
    freq.dipd = out->dipd;
    gdft_res res = { 0 };
    res.grad = out->grad;
    res.freq = &freq;

    int jrc = 0;
    if (mf && mf->converged && ctx->job.post_hf == 0 && ctx->job.root == 0 && ctx->job.func
        && ctx->job.func->mp2_wt == 0.0) {
        const gdft_blas *bl_s = ctx->job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx->job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx->job) == 0 && api_mf_reusable(&ctx->job, &m, mf)) {
            gdft_grid grid = { 0 };
            int grid_live = 0;
            if (ctx->job.func->is_dft) {
                gdft_grid_init_job(&grid, &m, &ctx->job, ctx->job.func->level > 0 ? 1 : 0, ctx->job.nthreads);
                grid_live = 1;
            }
            gdft_wfn w = { 0 };
            double mark = 0.0;
            jrc = api_mf_wfn(&w, &ctx->job, &m, mf, 1, 1, 0, &res);
            if (!jrc)
                jrc = gdft_grad_run(&w, &ctx->job, &m, grid_live ? &grid : NULL, &res, &mark);
            if (!jrc && ctx->job.smd)
                jrc = gdft_smd_cds(&ctx->job, &m, NULL, res.grad);
            if (!jrc && ctx->job.disp)
                jrc = gdft_disp_d3(&ctx->job, &m, NULL, res.grad);
            if (!jrc)
                jrc = gdft_hess_run(&w, &ctx->job, &m, grid_live ? &grid : NULL, res.freq);
            gdft_wfn_free(&w, &ctx->job);
            if (grid_live)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx->job, GDFT_FREQ, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        gdft_warm warm = { 0 };
        if (mf)
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
        jrc = gdft_job_run(&ctx->job, GDFT_FREQ, warm.dens ? &warm : NULL, &res);
        free(warm.dens);
    }
    if (jrc != 0) {
        gdft_hess_res_free(out);
        exec_ctx_free(ctx);
        return set_diag(diag, GDFT_ERR_RUNTIME, "hess", "analytic Hessian execution failed");
    }

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    memcpy(out->polar, freq.polar, sizeof(out->polar));

    /* Pure C11 harmonic vibrational analysis and thermochemistry. */
    double *mass = malloc((size_t)natm * sizeof(double));
    double *rigid = calloc((size_t)(6 * nx), sizeof(double));
    double *wnum = calloc((size_t)nx, sizeof(double));
    double *modes = calloc((size_t)(nx * nx), sizeof(double));
    double *ir = calloc((size_t)nx, sizeof(double));
    if (!mass || !rigid || !wnum || !modes || !ir) {
        free(mass), free(rigid), free(wnum), free(modes), free(ir);
        gdft_hess_res_free(out);
        exec_ctx_free(ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "hess", "out of memory allocating harmonic analysis buffers");
    }
    for (int a = 0; a < natm; a++)
        mass[a] = gdft_pg_mass(mol->z[a]);

    int64_t rank = 0;
    if (gdft_rigid_modes(ctx->job.bl, natm, mass, mol->xyz, 1e-3, rigid, &rank) == 0) {
        const int nmode = nx - (int)rank;
        const double wfac = sqrt(GDFT_HARTREE_J / (GDFT_DALTON_KG * GDFT_BOHR_M * GDFT_BOHR_M))
            / (2.0 * M_PI * GDFT_LIGHT_CMS);
        const double w_ha = GDFT_PLANCK_JS * GDFT_LIGHT_CMS / GDFT_HARTREE_J;
        const double ir_fac = 974.88011;
        double zpe = 0.0;
        if (nmode > 0
            && gdft_harm(ctx->job.bl, natm, mass, out->hess, rigid, rank, out->dipd, wfac, w_ha, ir_fac, wnum, modes,
                   &zpe, ir)
                == 0) {
            out->freq_cm = malloc((size_t)nmode * sizeof(double));
            out->ir_int = malloc((size_t)nmode * sizeof(double));
            out->modes = malloc((size_t)(nmode * nx) * sizeof(double));
            if (!out->freq_cm || !out->ir_int || !out->modes) {
                free(out->freq_cm), free(out->ir_int), free(out->modes);
                out->freq_cm = NULL, out->ir_int = NULL, out->modes = NULL;
                free(mass), free(rigid), free(wnum), free(modes), free(ir);
                gdft_hess_res_free(out);
                exec_ctx_free(ctx);
                return set_diag(diag, GDFT_ERR_ALLOC, "hess", "out of memory allocating harmonic mode outputs");
            }
            out->nmode = nmode;
            out->zpe = zpe;
            memcpy(out->freq_cm, wnum, (size_t)nmode * sizeof(double));
            memcpy(out->ir_int, ir, (size_t)nmode * sizeof(double));
            memcpy(out->modes, modes, (size_t)(nmode * nx) * sizeof(double));
            int nimag = 0;
            for (int k = 0; k < nmode; k++)
                if (wnum[k] < 0.0)
                    nimag++;
            out->nimag = nimag;
            const double temp = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 298.15;
            const double press_pa = ((cfg && cfg->press_atm > 0.0) ? cfg->press_atm : 1.0) * GDFT_ATM_PA;
            const double kb_ha = GDFT_BOLTZMANN_JK / GDFT_HARTREE_J;
            const double kt_ha = kb_ha * temp;
            double tot_mass = 0.0;
            for (int a = 0; a < natm; a++)
                tot_mass += mass[a];
            const double m_kg = tot_mass * GDFT_DALTON_KG;
            const double q_tr = pow(2.0 * M_PI * m_kg * GDFT_BOLTZMANN_JK * temp / (GDFT_PLANCK_JS * GDFT_PLANCK_JS), 1.5)
                * (GDFT_BOLTZMANN_JK * temp / press_pa);
            const double e_tr = 1.5 * kt_ha;
            const double s_tr = kb_ha * (log(q_tr) + 2.5);
            const double s_el = kb_ha * log((double)(mol->spin + 1));
            double e_rot = 0.0, s_rot = 0.0, e_vib = 0.0, s_vib = 0.0;
            gdft_rot_terms(ctx->job.bl, natm, mass, mol->xyz, temp, 1, 1e-3, &e_rot, &s_rot);
            const double hz_per_eh = GDFT_HARTREE_J / GDFT_PLANCK_JS;
            gdft_vib_terms(nmode, wnum, temp, 0.0, w_ha, hz_per_eh, &e_vib, &s_vib);
            out->e_thermal = e_tr + e_rot + e_vib;
            out->h_thermal = out->e_thermal + kt_ha;
            out->s_tot = s_tr + s_rot + s_vib + s_el;
            out->g_thermal = out->h_thermal - temp * out->s_tot;
        }
    }

    free(mass), free(rigid), free(wnum), free(modes), free(ir);
    exec_ctx_free(ctx);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_hess_cfg *cfg, gdft_hess_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_hess_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_hess(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    return exec_hess_core(&ctx, mol, mf, cfg, out, diag);
}

/* Compute the analytic DF-MP2 nuclear Hessian, harmonic frequencies, and thermochemistry in atomic units.
 * Populates caller-owned out (free with gdft_hess_res_free), setting out->e_tot to the total MP2 energy.
 * Returns GDFT_OK (0) on success or a non-zero gdft_err_code with diag populated on failure. */
int gdft_exec_mp2_hess(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *mcfg, const gdft_hess_cfg *hcfg, gdft_hess_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_hess_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, mcfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = gdft_validate_hess(mol, scf, hcfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mcfg && mcfg->frozen >= 0) {
        ctx.job.nfrozen = mcfg->frozen;
        ctx.job.nzcore = mcfg->frozen;
    }
    return exec_hess_core(&ctx, mol, mf, hcfg, out, diag);
}

int gdft_exec_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_mp2_cfg *cfg,
    gdft_mp2_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_mp2_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg && cfg->frozen >= 0) {
        ctx.job.nfrozen = cfg->frozen;
        ctx.job.nzcore = cfg->frozen;
    }

    gdft_res res = { 0 };
    int jrc = 0;
    if (mf && mf->converged) {
        const gdft_blas *bl_s = ctx.job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx.job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx.job) == 0 && api_mf_reusable(&ctx.job, &m, mf)) {
            gdft_wfn w = { 0 };
            double e_corr = 0.0;
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 0, 0, 1, &res);
            if (!jrc)
                jrc = gdft_mp2_run(&w, &ctx.job, &m, &e_corr);
            if (!jrc) {
                res.e_corr = e_corr;
                res.energy = mf->e_tot + e_corr;
            }
            gdft_wfn_free(&w, &ctx.job);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        jrc = gdft_job_run(&ctx.job, GDFT_SP, NULL, &res);
    }
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "mp2", "MP2 execution failed");

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    out->e_corr = res.e_corr;
    out->e_hf = res.energy - res.e_corr;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_dlpno_mp2(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *cfg, double tcut_pno, double tcut_pairs, gdft_mp2_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_mp2_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg && cfg->frozen >= 0) {
        ctx.job.nfrozen = cfg->frozen;
        ctx.job.nzcore = cfg->frozen;
    }

    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res sres = { 0 };
    double mark_t = 0.0;
    double e_corr = 0.0;
    int jrc = gdft_mol_init(&m, &ctx.job);
    if (!jrc) {
        if (api_mf_reusable(&ctx.job, &m, mf)) {
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 0, 0, 1, &sres);
        } else {
            gdft_warm warm = { 0 };
            if (mf)
                api_mf_warm(mf, m.nao, m.nspin, &warm);
            jrc = gdft_scf_run(&w, &ctx.job, &m, NULL, warm.dens ? &warm : NULL, 0, &sres, &mark_t);
            free(warm.dens);
        }
    }
    if (!jrc && !sres.scf_unconv) {
        gdft_dlpno_mp2_opts opts;
        memset(&opts, 0, sizeof(opts));
        opts.t_cut_pno = tcut_pno;
        opts.t_cut_pairs = tcut_pairs;
        const gdft_dlpno_mp2_opts *opt_ptr = (tcut_pno > 0.0 || tcut_pairs > 0.0) ? &opts : NULL;
        jrc = gdft_dlpno_mp2_run(&w, &ctx.job, &m, opt_ptr, &e_corr, NULL);
    }
    gdft_wfn_free(&w, &ctx.job);
    gdft_mol_free(&m);
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "dlpno_mp2", "DLPNO-MP2 execution failed");

    out->converged = sres.scf_unconv == 0 ? 1 : 0;
    out->e_hf = sres.energy;
    out->e_corr = e_corr;
    out->e_tot = sres.energy + e_corr;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_dlpno_mp2_grad(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf,
    const gdft_mp2_cfg *cfg, double tcut_pno, double tcut_pairs, gdft_grad_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_grad_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_mp2(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 1, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    if (cfg && cfg->frozen >= 0) {
        ctx.job.nfrozen = cfg->frozen;
        ctx.job.nzcore = cfg->frozen;
    }

    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res sres = { 0 };
    double mark_t = 0.0;
    double e_corr = 0.0;
    double *grad = NULL;
    int jrc = gdft_mol_init(&m, &ctx.job);
    if (!jrc) {
        if (api_mf_reusable(&ctx.job, &m, mf)) {
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 1, 0, 1, &sres);
        } else {
            gdft_warm warm = { 0 };
            if (mf)
                api_mf_warm(mf, m.nao, m.nspin, &warm);
            jrc = gdft_scf_run(&w, &ctx.job, &m, NULL, warm.dens ? &warm : NULL, 0, &sres, &mark_t);
            free(warm.dens);
        }
    }
    if (!jrc && !sres.scf_unconv) {
        grad = calloc((size_t)(3 * m.natm), sizeof(double));
        double *g_dlp = calloc((size_t)(3 * m.natm), sizeof(double));
        if (!grad || !g_dlp) {
            free(g_dlp);
            jrc = -1;
        } else {
            sres.grad = grad;
            jrc = gdft_grad_run(&w, &ctx.job, &m, NULL, &sres, &mark_t);
            if (!jrc)
                jrc = gdft_dlpno_mp2_grad(&w, &ctx.job, &m, NULL, tcut_pno, tcut_pairs, &e_corr, g_dlp);
            if (!jrc) {
                for (int i = 0; i < 3 * m.natm; i++)
                    grad[i] += g_dlp[i];
            }
            free(g_dlp);
        }
    }
    const int natm_out = m.natm;
    gdft_wfn_free(&w, &ctx.job);
    gdft_mol_free(&m);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(grad);
        return set_diag(diag, GDFT_ERR_RUNTIME, "dlpno_mp2_grad", "DLPNO-MP2 gradient execution failed");
    }

    double gmax = 0.0;
    if (grad) {
        for (int i = 0; i < 3 * natm_out; i++)
            if (fabs(grad[i]) > gmax)
                gmax = fabs(grad[i]);
    }
    out->converged = sres.scf_unconv == 0 ? 1 : 0;
    out->natm = natm_out;
    out->e_tot = sres.energy + e_corr;
    out->grad_max = gmax;
    out->grad = grad;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_cc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cc_cfg *cfg,
    gdft_cc_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_cc_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_cc(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    static const int KIND_TO_POSTHF[11] = { 2, 3, 12, 9, 10, 11, 6, 7, 8, 14, 15 };
    const int post_hf = KIND_TO_POSTHF[cfg->kind];

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, post_hf, diag);
    if (rc != GDFT_OK)
        return rc;
    ctx.job.post_hf = post_hf;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.nfrozen = cfg->frozen;
    ctx.job.nzcore = cfg->frozen;
    if (cfg->max_cycle > 0)
        ctx.job.cc_maxcyc = cfg->max_cycle;
    if (cfg->conv_tol > 0.0)
        ctx.job.cc_tol = cfg->conv_tol;
    if (cfg->diis_space > 0)
        ctx.job.cc_diis_max = cfg->diis_space;
    if (cfg->schwarz_tol > 0.0)
        ctx.job.cc_schwarz_tol = cfg->schwarz_tol;

    gdft_state *states = NULL;
    gdft_res res = { 0 };
    if (cfg->kind == GDFT_CC_EOM_CCSD || cfg->kind == GDFT_CC_EOM_IP || cfg->kind == GDFT_CC_EOM_EA) {
        const int ns = cfg->nstates > 0 ? cfg->nstates : GDFT_NSTATES;
        ctx.job.nstates = ns;
        states = calloc((size_t)ns, sizeof(gdft_state));
        if (!states) {
            exec_ctx_free(&ctx);
            return set_diag(diag, GDFT_ERR_ALLOC, "cc", "out of memory allocating EOM-CCSD states");
        }
        res.states = states;
        res.state_cap = ns;
    }

    int jrc = 0;
    if (mf && mf->converged && (cfg->kind == GDFT_CC_CCSD || cfg->kind == GDFT_CC_CCSDT)) {
        const gdft_blas *bl_s = ctx.job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx.job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx.job) == 0 && api_mf_reusable(&ctx.job, &m, mf)) {
            gdft_wfn w = { 0 };
            double e_corr = 0.0;
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 0, 0, 1, &res);
            if (!jrc)
                jrc = gdft_cc_run(&w, &ctx.job, &m, cfg->kind == GDFT_CC_CCSDT ? 1 : 0, &e_corr);
            if (!jrc) {
                res.e_corr = e_corr;
                res.energy = mf->e_tot + e_corr;
            }
            gdft_wfn_free(&w, &ctx.job);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        gdft_warm warm = { 0 };
        if (mf)
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
        jrc = gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
        free(warm.dens);
    }
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(states);
        return set_diag(diag, GDFT_ERR_RUNTIME, "cc", "coupled-cluster execution failed");
    }

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    out->e_corr = res.e_corr;
    out->e_hf = res.energy - res.e_corr;
    if (states && res.n_ex > 0) {
        out->nstates = res.n_ex;
        out->exc_ha = malloc((size_t)res.n_ex * sizeof(double));
        if (out->exc_ha) {
            for (int i = 0; i < res.n_ex; i++)
                out->exc_ha[i] = states[i].ha;
        }
    }
    free(states);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_td(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_td_cfg *cfg,
    gdft_td_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_td_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_td(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.nstates = cfg->nstates;
    ctx.job.mult = (gdft_mult)cfg->mult;
    ctx.job.nfrozen = cfg->frozen;
    ctx.job.td_noneq = cfg->noneq_solv;
    if (cfg->conv_tol > 0.0) {
        ctx.job.td_conv = cfg->conv_tol;
        ctx.job.td_tol = cfg->conv_tol;
    }
    if (cfg->max_cycle > 0)
        ctx.job.td_maxit = cfg->max_cycle;

    const int cap = (cfg->mult == GDFT_BOTH) ? (2 * cfg->nstates) : cfg->nstates;
    gdft_state *states = calloc((size_t)cap, sizeof(gdft_state));
    if (!states) {
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "td", "out of memory allocating excited state buffer");
    }

    gdft_res res = { 0 };
    res.states = states;
    res.state_cap = cap;
    const gdft_work work = cfg->tda ? GDFT_TDA : GDFT_RPA;
    int jrc = 0;
    if (mf && mf->converged) {
        const gdft_blas *bl_s = ctx.job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx.job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx.job) == 0 && api_mf_reusable(&ctx.job, &m, mf)) {
            gdft_grid grid = { 0 };
            int grid_live = 0;
            if (ctx.job.func->is_dft) {
                gdft_grid_init_job(&grid, &m, &ctx.job, ctx.job.func->level > 0 ? 1 : 0, ctx.job.nthreads);
                grid_live = 1;
            }
            gdft_wfn w = { 0 };
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 1, 1, 0, &res);
            if (!jrc)
                jrc = gdft_td_run(&w, &ctx.job, &m, grid_live ? &grid : NULL, work == GDFT_RPA, &res);
            gdft_wfn_free(&w, &ctx.job);
            if (grid_live)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx.job, work, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        jrc = gdft_job_run(&ctx.job, work, NULL, &res);
    }
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(states);
        return set_diag(diag, GDFT_ERR_RUNTIME, "td", "TDDFT/TDA execution failed");
    }

    out->converged = (res.scf_unconv == 0 && res.td_unconv == 0) ? 1 : 0;
    out->e_gs = res.energy;
    out->has_osc = res.has_osc;
    out->nstates = res.n_ex;
    if (res.n_ex > 0) {
        out->exc_ha = calloc((size_t)res.n_ex, sizeof(double));
        out->osc = calloc((size_t)res.n_ex, sizeof(double));
        out->trans_dip = calloc((size_t)(3 * res.n_ex), sizeof(double));
        out->mult = calloc((size_t)res.n_ex, sizeof(int));
        if (!out->exc_ha || !out->osc || !out->trans_dip || !out->mult) {
            free(states);
            gdft_td_res_free(out);
            return set_diag(diag, GDFT_ERR_ALLOC, "td", "out of memory allocating TD results");
        }
        for (int i = 0; i < res.n_ex; i++) {
            out->exc_ha[i] = states[i].ha;
            out->osc[i] = states[i].osc;
            out->mult[i] = states[i].mult;
            out->trans_dip[3 * i + 0] = states[i].dip[0];
            out->trans_dip[3 * i + 1] = states[i].dip[1];
            out->trans_dip[3 * i + 2] = states[i].dip[2];
        }
    }
    free(states);
    return set_diag(diag, GDFT_OK, "", "");
}

/* Compute shell-pair Schwarz upper bounds (nbas, nbas) for direct/DF/TD-ris screening. */
static int api_compute_schwarz(const gdft_job *job, const gdft_mol *m, double *schwarz) {
    if (!job || !job->ci || !job->ci->eri || !m || !schwarz)
        return -1;
    const int nbas = m->nbas;
    const int64_t npairs = (int64_t)nbas * (nbas + 1) / 2;
    const gdft_mark am = gdft_arena_mark();
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    if (!sh0 || !sh1) {
        gdft_arena_free(am);
        return -1;
    }
    int64_t idx = 0;
    for (int i = 0; i < nbas; i++)
        for (int j = 0; j <= i; j++, idx++) {
            sh0[idx] = i;
            sh1[idx] = j;
        }
    const int64_t w2 = gdft_query_work(job->ci->eri, 4, (int *)m->atm, m->natm, (int *)m->bas, nbas, (double *)m->env);
    gdft_schwarz(job->ci->eri, 0, w2, schwarz, m->ao_offs, sh0, sh1, npairs, nbas, (int *)m->atm, m->natm,
        (int *)m->bas, nbas, (double *)m->env, job->nthreads);
    gdft_arena_free(am);
    return 0;
}

void gdft_td_xy_res_free(gdft_td_xy_res *res) {
    if (!res)
        return;
    free(res->exc_ha);
    free(res->osc);
    free(res->trans_dip);
    free(res->mult);
    free(res->x);
    free(res->y);
    memset(res, 0, sizeof(*res));
}

int gdft_exec_td_xy(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_td_cfg *cfg,
    int ris, gdft_td_xy_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_td_xy_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_td(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.nstates = cfg->nstates;
    ctx.job.mult = (gdft_mult)cfg->mult;
    ctx.job.nfrozen = cfg->frozen;
    ctx.job.td_noneq = cfg->noneq_solv;
    ctx.job.td_ris = ris ? 1 : 0;
    if (cfg->conv_tol > 0.0) {
        ctx.job.td_conv = cfg->conv_tol;
        ctx.job.td_tol = cfg->conv_tol;
    }
    if (cfg->max_cycle > 0)
        ctx.job.td_maxit = cfg->max_cycle;

    const gdft_blas *bl_saved = ctx.job.bl;
    gdft_blas_clamp_enter(bl_saved);
    gdft_pin_threads(ctx.job.nthreads);

    gdft_mol m;
    if (gdft_mol_init(&m, &ctx.job) != 0) {
        gdft_mol_free(&m);
        gdft_blas_clamp_leave(bl_saved);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_BASIS, "mol", "failed to initialize molecular basis");
    }

    const int use_ris_reuse = (ris != 0 && m.nspin == 1 && mf && mf->converged && mf->mo_coeff && mf->mo_energy
        && !mf->unres && mf->nao == (int)m.nao && mf->nmo > 0);
    const int use_mf_reuse = (!use_ris_reuse && api_mf_reusable(&ctx.job, &m, mf));
    gdft_grid grid = { 0 };
    int grid_live = 0;
    gdft_wfn w = { 0 };
    double *ris_schwarz = NULL;
    gdft_res res = { 0 };
    int jrc = 0;

    if (use_ris_reuse) {
        ris_schwarz = calloc((size_t)((int64_t)m.nbas * m.nbas), sizeof(double));
        if (!ris_schwarz || api_compute_schwarz(&ctx.job, &m, ris_schwarz) != 0)
            jrc = -1;
        if (!jrc) {
            w.n = mf->nao;
            w.nmo = mf->nmo;
            w.C_f = mf->mo_coeff;
            w.eps = mf->mo_energy;
            w.schwarz = ris_schwarz;
            res.energy = mf->e_tot;
            res.scf_unconv = 0;
        }
    } else if (use_mf_reuse) {
        if (ctx.job.func->is_dft) {
            gdft_grid_init_job(&grid, &m, &ctx.job, ctx.job.func->level > 0 ? 1 : 0, ctx.job.nthreads);
            grid_live = 1;
        }
        jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 1, 1, 0, &res);
    } else {
        if (ctx.job.func->is_dft) {
            gdft_grid_init_job(&grid, &m, &ctx.job, ctx.job.func->level > 0 ? 1 : 0, ctx.job.nthreads);
            grid_live = 1;
        }
        gdft_warm td_warm = { 0 };
        if (mf)
            api_mf_warm(mf, m.nao, m.nspin, &td_warm);
        double mark = 0.0;
        jrc = gdft_scf_run(&w, &ctx.job, &m, grid_live ? &grid : NULL, td_warm.dens ? &td_warm : NULL, 0, &res, &mark);
        free(td_warm.dens);
        if (!jrc && res.scf_unconv)
            jrc = -1;
    }

    const int unres = (m.nspin == 2) ? 1 : 0;
    const int nocc_a = unres ? (int)(m.nel[0] - cfg->frozen) : (int)(m.nocc - cfg->frozen);
    const int nvir_a = unres ? (int)(w.nmo - m.nel[0]) : (int)(w.nmo - m.nocc);
    const int nocc_b = unres ? (int)(m.nel[1] - cfg->frozen) : 0;
    const int nvir_b = unres ? (int)(w.nmo - m.nel[1]) : 0;
    const int64_t dim = (int64_t)nocc_a * nvir_a + (int64_t)nocc_b * nvir_b;
    const int cap = (!unres && cfg->mult == GDFT_BOTH) ? (2 * cfg->nstates) : cfg->nstates;

    gdft_state *states = (!jrc && dim > 0) ? calloc((size_t)cap, sizeof(gdft_state)) : NULL;
    double *x_buf = (!jrc && dim > 0) ? calloc((size_t)cap * (size_t)dim, sizeof(double)) : NULL;
    double *y_buf = (!jrc && dim > 0) ? calloc((size_t)cap * (size_t)dim, sizeof(double)) : NULL;
    if (!jrc && (!states || !x_buf || !y_buf))
        jrc = -2;

    if (!jrc) {
        res.states = states;
        res.state_cap = cap;
        jrc = gdft_td_solve_xy(&w, &ctx.job, &m, grid_live ? &grid : NULL, cfg->tda ? 0 : 1, &res, x_buf, y_buf);
    }
    if (!jrc && !use_ris_reuse && !use_mf_reuse && res.n_ex > 0 && mf && mf->converged && mf->mo_coeff
        && mf->nao == (int)m.nao && mf->nmo == (int)w.nmo && ctx.job.ci && ctx.job.ci->ovlp) {
        const gdft_blas *bl = ctx.job.bl;
        const int64_t n = m.nao, nmo = w.nmo;
        const gdft_mark am = gdft_arena_mark();
        double *S = gdft_take_zeros((size_t)(n * n) * sizeof(double));
        const int64_t shs[2] = { 0, m.nbas };
        if (S) {
            const int64_t w_ov = gdft_query_work(ctx.job.ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            gdft_int_mat(ctx.job.ci->ovlp, 0, w_ov, S, m.ao_offs, shs, shs, 1, 1, n, n,
                m.atm, m.natm, m.bas, m.nbas, m.env, ctx.job.nthreads);
            const int nsp_align = (unres && mf->unres && mf->mo_coeff_b) ? 2 : 1;
            for (int sp = 0; sp < nsp_align; sp++) {
                const int64_t no = (sp == 0) ? nocc_a : nocc_b;
                const int64_t nv = (sp == 0) ? nvir_a : nvir_b;
                const int64_t occ0 = cfg->frozen;
                const int64_t vir0 = (sp == 0) ? (unres ? m.nel[0] : m.nocc) : m.nel[1];
                const int64_t blk_off = (sp == 0) ? 0 : (int64_t)nocc_a * nvir_a;
                if (no <= 0 || nv <= 0)
                    continue;
                const double *c_mf = (sp == 0) ? mf->mo_coeff : mf->mo_coeff_b;
                const double *c_td = w.C_f + (int64_t)sp * n * nmo;
                const gdft_mark sm = gdft_arena_mark();
                double *sc = gdft_take((size_t)(n * nmo) * sizeof(double));
                double *uo = gdft_take((size_t)(no * no) * sizeof(double));
                double *uv = gdft_take((size_t)(nv * nv) * sizeof(double));
                double *t_ov = gdft_take((size_t)(no * nv) * sizeof(double));
                if (sc && uo && uv && t_ov) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S, n, c_td, nmo, 0.0, sc, nmo);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, no, n, 1.0, c_mf + occ0, nmo, sc + occ0, nmo, 0.0, uo, no);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, nv, n, 1.0, c_mf + vir0, nmo, sc + vir0, nmo, 0.0, uv, nv);
                    for (int st = 0; st < res.n_ex; st++) {
                        double *xs = x_buf + (int64_t)st * dim + blk_off;
                        double nrm_pre = 0.0, nrm_post = 0.0;
                        for (int64_t k = 0; k < no * nv; k++)
                            nrm_pre += xs[k] * xs[k];
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, nv, no, 1.0, uo, no, xs, nv, 0.0, t_ov, nv);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, nv, 1.0, t_ov, nv, uv, nv, 0.0, xs, nv);
                        for (int64_t k = 0; k < no * nv; k++)
                            nrm_post += xs[k] * xs[k];
                        if (!cfg->tda && y_buf) {
                            double *ys = y_buf + (int64_t)st * dim + blk_off;
                            for (int64_t k = 0; k < no * nv; k++)
                                nrm_pre -= ys[k] * ys[k];
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, nv, no, 1.0, uo, no, ys, nv, 0.0, t_ov, nv);
                            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, nv, 1.0, t_ov, nv, uv, nv, 0.0, ys, nv);
                            for (int64_t k = 0; k < no * nv; k++)
                                nrm_post -= ys[k] * ys[k];
                        }
                        if (nrm_pre > 0.0 && nrm_post > 0.0) {
                            const double scl = sqrt(nrm_pre / nrm_post);
                            for (int64_t k = 0; k < no * nv; k++)
                                xs[k] *= scl;
                            if (!cfg->tda && y_buf) {
                                double *ys = y_buf + (int64_t)st * dim + blk_off;
                                for (int64_t k = 0; k < no * nv; k++)
                                    ys[k] *= scl;
                            }
                        }
                    }
                }
                gdft_arena_free(sm);
            }
        }
        gdft_arena_free(am);
    }

    if (use_ris_reuse)
        free(ris_schwarz);
    else
        gdft_wfn_free(&w, &ctx.job);
    if (grid_live)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    gdft_blas_clamp_leave(bl_saved);
    exec_ctx_free(&ctx);

    if (jrc != 0) {
        free(states);
        free(x_buf);
        free(y_buf);
        return set_diag(diag, jrc == -2 ? GDFT_ERR_ALLOC : GDFT_ERR_RUNTIME, "td", "TDDFT/TDA execution failed");
    }

    out->converged = (res.scf_unconv == 0 && res.td_unconv == 0) ? 1 : 0;
    out->e_gs = res.energy;
    out->has_osc = res.has_osc;
    out->nstates = res.n_ex;
    out->unres = unres;
    out->nocc_a = nocc_a;
    out->nvir_a = nvir_a;
    out->nocc_b = nocc_b;
    out->nvir_b = nvir_b;
    if (res.n_ex > 0) {
        out->exc_ha = calloc((size_t)res.n_ex, sizeof(double));
        out->osc = calloc((size_t)res.n_ex, sizeof(double));
        out->trans_dip = calloc((size_t)(3 * res.n_ex), sizeof(double));
        out->mult = calloc((size_t)res.n_ex, sizeof(int));
        out->x = calloc((size_t)res.n_ex * (size_t)dim, sizeof(double));
        out->y = calloc((size_t)res.n_ex * (size_t)dim, sizeof(double));
        if (!out->exc_ha || !out->osc || !out->trans_dip || !out->mult || !out->x || !out->y) {
            free(states);
            free(x_buf);
            free(y_buf);
            gdft_td_xy_res_free(out);
            return set_diag(diag, GDFT_ERR_ALLOC, "td", "out of memory allocating TD xy results");
        }
        for (int i = 0; i < res.n_ex; i++) {
            out->exc_ha[i] = states[i].ha;
            out->osc[i] = states[i].osc;
            out->mult[i] = states[i].mult;
            out->trans_dip[3 * i + 0] = states[i].dip[0];
            out->trans_dip[3 * i + 1] = states[i].dip[1];
            out->trans_dip[3 * i + 2] = states[i].dip[2];
        }
        memcpy(out->x, x_buf, (size_t)res.n_ex * (size_t)dim * sizeof(double));
        memcpy(out->y, y_buf, (size_t)res.n_ex * (size_t)dim * sizeof(double));
    }
    free(states);
    free(x_buf);
    free(y_buf);
    return set_diag(diag, GDFT_OK, "", "");
}

typedef int (*jk_cint_eri_fn)(double *out, const int *dims, const int *shls, const int *atm, int natm, const int *bas,
    int nbas, const double *env, const void *opt, double *cache);

static int jk_exec_df(const gdft_job *job, const gdft_mol *m, const double *schwarz, int ndm, const double *dm,
    int hermi, int with_j, int with_k, double *vj_out, double *vk_out) {
    const int64_t n = m->nao, nn = n * n;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const gdft_blas *bl = job->bl;
    gdft_dfit df = { 0 };
    gdft_df_store *dfb = gdft_dfit_init(&df, job, m, schwarz, NULL);
    if (!dfb)
        return -1;

    const gdft_mark am = gdft_arena_mark();
    if (with_j) {
        const double *d_use = dm;
        if (!hermi) {
            double *dsym = gdft_take((size_t)ndm * (size_t)nn * sizeof(double));
            if (!dsym) {
                gdft_arena_free(am);
                gdft_dfit_free(&df);
                return -1;
            }
            for (int d = 0; d < ndm; d++) {
                const double *src = dm + (size_t)d * (size_t)nn;
                double *dst = dsym + (size_t)d * (size_t)nn;
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        dst[i * n + j] = 0.5 * (src[i * n + j] + src[j * n + i]);
            }
            d_use = dsym;
        }
        gdft_df_coul_store(bl, dfb, &df.mf, n, df.pack, d_use, ndm, NULL, vj_out, nth);
    }

    int status = 0;
    if (with_k) {
        memset(vk_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));
        const int64_t nfit = df.nfit;
        int pthr = nth < (int)nfit ? nth : (int)nfit;
        if (!bl->set_threads && !gdft_blas_single_thr())
            pthr = 1;
        if (pthr < 1)
            pthr = 1;
        double *k_parts = (pthr > 1) ? gdft_take_zeros((size_t)pthr * (size_t)ndm * (size_t)nn * sizeof(double)) : vk_out;
        if (!k_parts) {
            status = -1;
        } else {
            const int saved = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(pthr > 1 ? 1 : nth);
#pragma omp parallel num_threads(pthr)
            {
#ifdef _OPENMP
                const int tid = (pthr > 1) ? omp_get_thread_num() : 0;
#else
                const int tid = 0;
#endif
                const gdft_mark tm = gdft_arena_mark();
                double *bfull = gdft_take((size_t)nn * sizeof(double));
                double *tmp = gdft_take((size_t)nn * sizeof(double));
                double *kloc = k_parts + (size_t)tid * (size_t)ndm * (size_t)nn;
                const int ok = (bfull != NULL && tmp != NULL);
                if (!ok) {
#pragma omp atomic write
                    status = -1;
                }
#pragma omp for schedule(static)
                for (int64_t q = 0; q < nfit; q++) {
                    if (!ok)
                        continue;
                    const double *bq = gdft_df_slice_ptr(dfb, q, n, bfull);
                    if (!bq)
                        continue;
                    for (int d = 0; d < ndm; d++) {
                        const double *dd = dm + (size_t)d * (size_t)nn;
                        bl->dgemm(101, 111, 111, n, n, n, 1.0, bq, n, dd, n, 0.0, tmp, n);
                        bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, bq, n, 1.0, kloc + (size_t)d * (size_t)nn, n);
                    }
                }
                gdft_arena_free(tm);
            }
            if (bl->set_threads && saved > 0)
                bl->set_threads(saved);
            if (pthr > 1 && !status) {
                const size_t tot = (size_t)ndm * (size_t)nn;
                for (int t = 0; t < pthr; t++) {
                    const double *src = k_parts + (size_t)t * tot;
                    for (size_t e = 0; e < tot; e++)
                        vk_out[e] += src[e];
                }
            }
        }
    }
    gdft_arena_free(am);
    gdft_dfit_free(&df);
    return status;
}

static int jk_exec_direct(const gdft_job *job, const gdft_mol *m, const double *schwarz, int ndm, const double *dm,
    int with_j, int with_k, double *vj_out, double *vk_out) {
    if (!job->ci || !job->ci->eri)
        return -1;
    const jk_cint_eri_fn fn_eri = (jk_cint_eri_fn)(intptr_t)job->ci->eri;
    const int nbas = m->nbas, natm = m->natm;
    const int64_t n = m->nao, nn = n * n;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const double tol = _API_JK_SCHWARZ_TOL;

    double dm_max = 0.0;
    for (int64_t e = 0; e < (int64_t)ndm * nn; e++) {
        const double av = fabs(dm[e]);
        if (av > dm_max)
            dm_max = av;
    }
    if (with_j)
        memset(vj_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));
    if (with_k)
        memset(vk_out, 0, (size_t)ndm * (size_t)nn * sizeof(double));
    if (dm_max == 0.0)
        return 0;

    void *opt = NULL;
    if (job->ci->opt_eri)
        job->ci->opt_eri(&opt, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    int64_t wsize = gdft_query_work(job->ci->eri, 4, (int *)m->atm, natm, (int *)m->bas, nbas, (double *)m->env);
    if (wsize < 4096)
        wsize = 4096;
    int64_t max_sh = 1;
    for (int s = 0; s < nbas; s++) {
        const int64_t d0 = m->ao_offs[s + 1] - m->ao_offs[s];
        if (d0 > max_sh)
            max_sh = d0;
    }
    const int64_t buf_len = max_sh * max_sh * max_sh * max_sh;
    const int64_t nsp = (int64_t)nbas * (nbas + 1) / 2;

    const gdft_mark am = gdft_arena_mark();
    int *sp_i = gdft_take((size_t)nsp * sizeof(int));
    int *sp_j = gdft_take((size_t)nsp * sizeof(int));
    double *sp_q = gdft_take((size_t)nsp * sizeof(double));
    const size_t mat_tot = (size_t)ndm * (size_t)nn;
    double *j_parts = (with_j && nth > 1) ? gdft_take_zeros((size_t)nth * mat_tot * sizeof(double)) : vj_out;
    double *k_parts = (with_k && nth > 1) ? gdft_take_zeros((size_t)nth * mat_tot * sizeof(double)) : vk_out;
    if (!sp_i || !sp_j || !sp_q || (with_j && !j_parts) || (with_k && !k_parts)) {
        if (opt && job->ci->opt_del)
            job->ci->opt_del(&opt);
        gdft_arena_free(am);
        return -1;
    }
    int64_t p_cnt = 0;
    for (int i = 0; i < nbas; i++)
        for (int j = 0; j <= i; j++) {
            const double q = schwarz[i * nbas + j];
            if (q > 0.0) {
                sp_i[p_cnt] = i;
                sp_j[p_cnt] = j;
                sp_q[p_cnt] = q;
                p_cnt++;
            }
        }

    int status = 0;
#pragma omp parallel num_threads(nth)
    {
#ifdef _OPENMP
        const int tid = (nth > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *buf = gdft_take((size_t)buf_len * sizeof(double));
        double *cache = gdft_take((size_t)wsize * sizeof(double));
        double *jloc = with_j ? (j_parts + (size_t)tid * mat_tot) : NULL;
        double *kloc = with_k ? (k_parts + (size_t)tid * mat_tot) : NULL;
        const int ok = (buf != NULL && cache != NULL);
        if (!ok) {
#pragma omp atomic write
            status = -1;
        }
#pragma omp for schedule(dynamic, 4)
        for (int64_t p = 0; p < p_cnt; p++) {
            if (!ok)
                continue;
            const int si = sp_i[p], sj = sp_j[p];
                const int64_t i0 = m->ao_offs[si], ni = m->ao_offs[si + 1] - i0;
                const int64_t j0 = m->ao_offs[sj], nj = m->ao_offs[sj + 1] - j0;
                const double qi = sp_q[p];
                const double fij = (si == sj) ? 0.5 : 1.0;
                for (int64_t q = 0; q <= p; q++) {
                    if (qi * sp_q[q] * dm_max < tol)
                        continue;
                    const int sk = sp_i[q], sl = sp_j[q];
                    const int64_t k0 = m->ao_offs[sk], nk = m->ao_offs[sk + 1] - k0;
                    const int64_t l0 = m->ao_offs[sl], nl = m->ao_offs[sl + 1] - l0;
                    const int shls[4] = { si, sj, sk, sl };
                    if (!fn_eri(buf, NULL, shls, m->atm, natm, m->bas, nbas, m->env, opt, cache))
                        continue;
                    const double scale = fij * ((sk == sl) ? 0.5 : 1.0) * ((p == q) ? 0.5 : 1.0);
                    for (int64_t ll = 0; ll < nl; ll++) {
                        const int64_t d_idx = l0 + ll;
                        for (int64_t kk = 0; kk < nk; kk++) {
                            const int64_t c_idx = k0 + kk;
                            for (int64_t jj = 0; jj < nj; jj++) {
                                const int64_t b_idx = j0 + jj;
                                const double *bptr = buf + ((ll * nk + kk) * nj + jj) * ni;
                                for (int64_t ii = 0; ii < ni; ii++) {
                                    const double val = bptr[ii];
                                    if (fabs(val) <= 1e-16)
                                        continue;
                                    const double sv = scale * val;
                                    const int64_t a_idx = i0 + ii;
                                    for (int m_i = 0; m_i < ndm; m_i++) {
                                        const double *D = dm + (size_t)m_i * (size_t)nn;
                                        if (jloc) {
                                            double *J = jloc + (size_t)m_i * (size_t)nn;
                                            const double dcd = sv * (D[c_idx * n + d_idx] + D[d_idx * n + c_idx]);
                                            const double dab = sv * (D[a_idx * n + b_idx] + D[b_idx * n + a_idx]);
                                            J[a_idx * n + b_idx] += dcd;
                                            J[b_idx * n + a_idx] += dcd;
                                            J[c_idx * n + d_idx] += dab;
                                            J[d_idx * n + c_idx] += dab;
                                        }
                                        if (kloc) {
                                            double *K = kloc + (size_t)m_i * (size_t)nn;
                                            K[a_idx * n + d_idx] += sv * D[b_idx * n + c_idx];
                                            K[b_idx * n + d_idx] += sv * D[a_idx * n + c_idx];
                                            K[a_idx * n + c_idx] += sv * D[b_idx * n + d_idx];
                                            K[b_idx * n + c_idx] += sv * D[a_idx * n + d_idx];
                                            K[c_idx * n + b_idx] += sv * D[d_idx * n + a_idx];
                                            K[d_idx * n + b_idx] += sv * D[c_idx * n + a_idx];
                                            K[c_idx * n + a_idx] += sv * D[d_idx * n + b_idx];
                                            K[d_idx * n + a_idx] += sv * D[c_idx * n + b_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        gdft_arena_free(tm);
    }

    if (nth > 1 && !status) {
        for (int t = 0; t < nth; t++) {
            if (with_j) {
                const double *src = j_parts + (size_t)t * mat_tot;
                for (size_t e = 0; e < mat_tot; e++)
                    vj_out[e] += src[e];
            }
            if (with_k) {
                const double *src = k_parts + (size_t)t * mat_tot;
                for (size_t e = 0; e < mat_tot; e++)
                    vk_out[e] += src[e];
            }
        }
    }
    if (opt && job->ci->opt_del)
        job->ci->opt_del(&opt);
    gdft_arena_free(am);
    return status;
}

int gdft_exec_jk(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, int ndm, const double *dm, int hermi, int with_j,
    int with_k, double *vj_out, double *vk_out, gdft_diag *diag) {
    if (!mol || !scf || !dm)
        return set_diag(diag, GDFT_ERR_NULL, "dm", "mol, scf, or dm is NULL");
    if (ndm <= 0)
        return set_diag(diag, GDFT_ERR_PARAM, "ndm", "ndm must be >= 1");
    if (with_j && !vj_out)
        return set_diag(diag, GDFT_ERR_NULL, "vj_out", "vj_out is NULL when with_j is set");
    if (with_k && !vk_out)
        return set_diag(diag, GDFT_ERR_NULL, "vk_out", "vk_out is NULL when with_k is set");
    gdft_scf_cfg scf_jk = *scf;
    scf_jk.method = (mol->spin != 0) ? GDFT_METHOD_UHF : GDFT_METHOD_RHF;
    scf_jk.xc = NULL;
    const int df_mode = scf->density_fit;
    scf_jk.density_fit = (df_mode == 1) ? 1 : 0;
    int rc = gdft_validate_scf(mol, &scf_jk, diag);
    if (rc != GDFT_OK)
        return rc;
    if (!with_j && !with_k)
        return set_diag(diag, GDFT_OK, "", "");

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, &scf_jk, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    const gdft_blas *bl_saved = ctx.job.bl;
    gdft_blas_clamp_enter(bl_saved);
    gdft_pin_threads(ctx.job.nthreads);

    gdft_mol m;
    if (gdft_mol_init(&m, &ctx.job) != 0) {
        gdft_mol_free(&m);
        gdft_blas_clamp_leave(bl_saved);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_BASIS, "mol", "failed to initialize molecular basis");
    }

    double *schwarz = calloc((size_t)((int64_t)m.nbas * m.nbas), sizeof(double));
    int jrc = (!schwarz || api_compute_schwarz(&ctx.job, &m, schwarz) != 0) ? -1 : 0;
    if (!jrc) {
        jrc = (df_mode != 0) ? jk_exec_df(&ctx.job, &m, schwarz, ndm, dm, hermi, with_j, with_k, vj_out, vk_out)
                             : jk_exec_direct(&ctx.job, &m, schwarz, ndm, dm, with_j, with_k, vj_out, vk_out);
    }
    free(schwarz);
    gdft_mol_free(&m);
    gdft_blas_clamp_leave(bl_saved);
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "jk", "J/K matrix build failed");
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_cas(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_cas_cfg *cfg,
    gdft_cas_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_cas_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_cas(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, cfg->mrci ? 5 : 4, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.cas_elec = cfg->nelecas;
    ctx.job.cas_orb = cfg->ncas;
    if (cfg->max_cycle > 0) {
        ctx.job.cas_maxcyc = cfg->max_cycle;
        ctx.job.cas_maxit = cfg->max_cycle;
    }
    if (cfg->conv_tol > 0.0)
        ctx.job.cas_conv = cfg->conv_tol;

    gdft_res res = { 0 };
    int jrc = 0;
    if (mf && mf->converged) {
        const gdft_blas *bl_s = ctx.job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx.job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx.job) == 0 && api_mf_reusable(&ctx.job, &m, mf)) {
            gdft_wfn w = { 0 };
            double e_post = 0.0, e_corr = 0.0;
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 0, 0, 1, &res);
            if (!jrc)
                jrc = gdft_cas_run_grad(&w, &ctx.job, &m, cfg->mrci ? 1 : 0, &e_post, &e_corr, NULL);
            if (!jrc) {
                res.energy = e_post;
                res.e_corr = e_corr;
            }
            gdft_wfn_free(&w, &ctx.job);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        jrc = gdft_job_run(&ctx.job, GDFT_SP, NULL, &res);
    }
    exec_ctx_free(&ctx);
    if (jrc != 0)
        return set_diag(diag, GDFT_ERR_RUNTIME, "cas", "CASSCF/MRCI execution failed");

    out->converged = res.scf_unconv == 0 ? 1 : 0;
    out->e_tot = res.energy;
    out->e_cas = res.e_corr;
    out->e_hf = res.energy - res.e_corr;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_opt(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_ckpt *guess,
    const gdft_opt_cfg *cfg, gdft_opt_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_opt_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_opt(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    if (cfg) {
        ctx.job.opt_ts = cfg->ts;
        ctx.job.opt_conical = cfg->conical;
        if (cfg->max_steps > 0)
            ctx.job.opt_maxit = cfg->max_steps;
        if (cfg->max_step > 0.0)
            ctx.job.opt_maxstep = cfg->max_step;
        if (cfg->frms > 0.0)
            ctx.job.opt_conv = cfg->frms;
        ctx.job.opt_calcfc = cfg->calcfc;
        ctx.job.root = cfg->root;
        ctx.job.root_tda = cfg->root_tda;
        if (cfg->root > 0 && ctx.job.nstates < cfg->root)
            ctx.job.nstates = cfg->root;
        if (cfg->nmods > 0) {
            ctx.job.mods = cfg->mods;
            ctx.job.nmods = cfg->nmods;
        }
    }

    const int natm = mol->natm;
    out->natm = natm;
    out->xyz_out = calloc((size_t)(3 * natm), sizeof(double));
    out->grad_out = calloc((size_t)(3 * natm), sizeof(double));
    if (!out->xyz_out || !out->grad_out) {
        gdft_opt_res_free(out);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "opt", "out of memory allocating optimization output");
    }

    ctx.job.ck = &out->ckpt;
    ctx.job.ck_path = NULL;
    if (guess && guess->natm == mol->natm && guess->dens)
        ctx.job.guess = guess;
    gdft_res res = { 0 };
    res.grad = out->grad_out;

    int jrc = gdft_opt_run(&ctx.job, out->xyz_out, NULL, NULL, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        gdft_opt_res_free(out);
        return set_diag(diag, GDFT_ERR_RUNTIME, "opt", "geometry optimization failed");
    }
    out->converged = res.converged;
    out->nsteps = res.steps;
    out->e_tot = res.energy;
    out->grad_max = res.grad_max;
    return set_diag(diag, GDFT_OK, "", "");
}

typedef struct {
    int natm;
    int cap;
    int npts;
    double *s_pts;
    double *e_pts;
    double *xyz_pts;
} irc_buf;

static void on_irc_pt(void *vctx, const gdft_irc_pt *pt) {
    irc_buf *b = (irc_buf *)vctx;
    if (!b || !pt || b->npts >= b->cap)
        return;
    const int k = b->npts++;
    b->s_pts[k] = pt->rxcoord;
    b->e_pts[k] = pt->energy;
    if (pt->xyz)
        memcpy(b->xyz_pts + (size_t)k * (size_t)(3 * b->natm), pt->xyz, (size_t)(3 * b->natm) * sizeof(double));
}

int gdft_exec_irc(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_irc_cfg *cfg, int has_ts_hess,
    gdft_irc_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_irc_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_irc(mol, scf, cfg, has_ts_hess, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    const int dir = cfg ? cfg->dir : 0;
    const int maxpts = (cfg && cfg->max_points > 0) ? cfg->max_points : 10;
    const double step = (cfg && cfg->step_size > 0.0) ? cfg->step_size : 0.1;
    const int cap = (dir == 0 ? 2 * maxpts + 4 : maxpts + 4);
    const int natm = mol->natm;

    irc_buf buf = { 0 };
    buf.natm = natm;
    buf.cap = cap;
    buf.s_pts = calloc((size_t)cap, sizeof(double));
    buf.e_pts = calloc((size_t)cap, sizeof(double));
    buf.xyz_pts = calloc((size_t)(cap * 3 * natm), sizeof(double));
    double *xyz_last = calloc((size_t)(3 * natm), sizeof(double));
    if (!buf.s_pts || !buf.e_pts || !buf.xyz_pts || !xyz_last) {
        free(buf.s_pts), free(buf.e_pts), free(buf.xyz_pts), free(xyz_last);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "irc", "out of memory allocating IRC trajectory");
    }

    gdft_res res = { 0 };
    int jrc = gdft_irc_run(&ctx.job, dir, maxpts, step, on_irc_pt, &buf, xyz_last, &res);
    free(xyz_last);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(buf.s_pts), free(buf.e_pts), free(buf.xyz_pts);
        return set_diag(diag, GDFT_ERR_RUNTIME, "irc", "IRC execution failed");
    }
    out->natm = natm;
    out->npts = buf.npts;
    out->converged = 1;
    out->s_pts = buf.s_pts;
    out->e_pts = buf.e_pts;
    out->xyz_pts = buf.xyz_pts;
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_scan(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_scan_cfg *cfg, gdft_scan_res *out,
    gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_scan_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_scan(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;

    int total_pts = 1;
    for (int i = 0; i < cfg->nmods; i++) {
        if (cfg->mods[i].nsteps > 0)
            total_pts *= (cfg->mods[i].nsteps + 1);
    }
    ctx.job.mods = cfg->mods;
    ctx.job.nmods = cfg->nmods;
    ctx.job.scan_mode = cfg->relaxed ? 2 : 1;
    if (cfg->max_cycle > 0)
        ctx.job.scan_maxit = cfg->max_cycle;
    if (cfg->gtol > 0.0)
        ctx.job.scan_gtol = cfg->gtol;

    const int natm = mol->natm;
    out->natm = natm;
    out->npts = total_pts;
    out->coords = calloc((size_t)total_pts, sizeof(double));
    out->energies = calloc((size_t)total_pts, sizeof(double));
    out->xyz_pts = calloc((size_t)(total_pts * 3 * natm), sizeof(double));
    if (!out->coords || !out->energies || !out->xyz_pts) {
        gdft_scan_res_free(out);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "scan", "out of memory allocating scan buffers");
    }

    gdft_res res = { 0 };
    int jrc = gdft_scan_run(&ctx.job, out->coords, out->energies, out->xyz_pts, &res);
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        gdft_scan_res_free(out);
        return set_diag(diag, GDFT_ERR_RUNTIME, "scan", "PES scan execution failed");
    }
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_stab(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_stab_cfg *cfg,
    gdft_stab_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_stab_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_scf(mol, scf, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;

    gdft_ckpt ck = { 0 };
    ctx.job.ck = &ck;
    ctx.job.ck_path = NULL;
    gdft_res res = { 0 };
    const gdft_work work = (cfg && cfg->opt_wfn) ? GDFT_STAB_OPT : GDFT_STAB;
    gdft_warm warm = { 0 };
    if (mf)
        api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
    int jrc = gdft_job_run(&ctx.job, work, warm.dens ? &warm : NULL, &res);
    free(warm.dens);
    if (jrc != 0) {
        gdft_ckpt_free(&ck);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_RUNTIME, "stab", "wavefunction stability analysis failed");
    }
    out->unstable = res.stab_unstable;
    out->lowest_eig = res.stab_eig;
    rc = fill_mf_ckpt(&out->mf, mol, &res, NULL, &ck, diag);
    gdft_ckpt_free(&ck);
    exec_ctx_free(&ctx);
    return rc;
}

int gdft_exec_prop(const gdft_mol_spec *mol, const gdft_scf_cfg *scf, const gdft_mf_res *mf, const gdft_prop_cfg *cfg,
    gdft_prop_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_prop_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_prop(mol, scf, cfg, diag);
    if (rc != GDFT_OK)
        return rc;
    rc = validate_parent_mf(mol, mf, diag);
    if (rc != GDFT_OK)
        return rc;

    exec_ctx ctx;
    rc = exec_ctx_build(&ctx, mol, scf, 0, diag);
    if (rc != GDFT_OK)
        return rc;
    if (mf && mf->ckpt.dens)
        ctx.job.guess = &mf->ckpt;
    ctx.job.prop_flags = cfg->flags;
    if (cfg->nmr_tol > 0.0)
        ctx.job.nmr_tol = cfg->nmr_tol;

    const int natm = mol->natm;
    const size_t na2 = (size_t)natm * (size_t)natm;
    gdft_prop prop = { 0 };
    prop.cap = 4096;
    prop.eps = calloc(4096, sizeof(double));
    prop.irr = calloc(4096, sizeof(int));
    prop.cond = calloc(na2, sizeof(double));
    prop.eps_b = calloc(4096, sizeof(double));
    prop.irr_b = calloc(4096, sizeof(int));
    prop.spin = calloc(na2, sizeof(double));
    gdft_spec *spec = calloc(1, sizeof(*spec));
    if (!prop.eps || !prop.irr || !prop.cond || !prop.eps_b || !prop.irr_b || !prop.spin || !spec) {
        free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin), free(spec);
        exec_ctx_free(&ctx);
        return set_diag(diag, GDFT_ERR_ALLOC, "prop", "out of memory allocating property buffers");
    }

    gdft_res res = { 0 };
    res.prop = &prop;
    res.spec = spec;
    int jrc = 0;
    if (mf && mf->converged && cfg->flags == 0) {
        const gdft_blas *bl_s = ctx.job.bl;
        gdft_blas_clamp_enter(bl_s);
        gdft_pin_threads(ctx.job.nthreads);
        gdft_mol m;
        if (gdft_mol_init(&m, &ctx.job) == 0 && api_mf_reusable(&ctx.job, &m, mf)) {
            gdft_wfn w = { 0 };
            jrc = api_mf_wfn(&w, &ctx.job, &m, mf, 0, 0, 0, &res);
            if (!jrc)
                jrc = gdft_prop_run(&w, &ctx.job, &m, res.prop);
            gdft_wfn_free(&w, &ctx.job);
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
        } else {
            gdft_mol_free(&m);
            gdft_blas_clamp_leave(bl_s);
            gdft_warm warm = { 0 };
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
            jrc = gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
            free(warm.dens);
        }
    } else {
        gdft_warm warm = { 0 };
        if (mf)
            api_mf_warm(mf, mf->nao, mf->unres ? 2 : 1, &warm);
        jrc = gdft_job_run(&ctx.job, GDFT_SP, warm.dens ? &warm : NULL, &res);
        free(warm.dens);
    }
    exec_ctx_free(&ctx);
    if (jrc != 0) {
        free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin), free(spec);
        return set_diag(diag, GDFT_ERR_RUNTIME, "prop", "property calculation failed");
    }

    out->natm = natm;
    out->flags = cfg->flags;
    out->dip[0] = prop.mom[0];
    out->dip[1] = prop.mom[1];
    out->dip[2] = prop.mom[2];
    out->mulliken = calloc((size_t)natm, sizeof(double));
    if (out->mulliken) {
        for (int a = 0; a < natm; a++) {
            double pop = 0.0;
            for (int b = 0; b < natm; b++)
                pop += prop.cond[a * natm + b];
            out->mulliken[a] = ((mol->ghost && mol->ghost[a]) ? 0.0 : (double)mol->z[a]) - pop;
        }
    }
    if (cfg->flags & GDFT_PROP_NMR) {
        out->nmr_iso = malloc((size_t)natm * sizeof(double));
        out->nmr_aniso = malloc((size_t)natm * sizeof(double));
        if (out->nmr_iso && out->nmr_aniso) {
            memcpy(out->nmr_iso, spec->nmr_iso, (size_t)natm * sizeof(double));
            memcpy(out->nmr_aniso, spec->nmr_aniso, (size_t)natm * sizeof(double));
        }
    }
    if (cfg->flags & (GDFT_PROP_CHELPG | GDFT_PROP_MK | GDFT_PROP_HIRSH | GDFT_PROP_CM5 | GDFT_PROP_AIM)) {
        out->esp_q = malloc((size_t)natm * sizeof(double));
        if (out->esp_q)
            memcpy(out->esp_q, spec->pop_chg, (size_t)natm * sizeof(double));
    }
    free(prop.eps), free(prop.irr), free(prop.cond), free(prop.eps_b), free(prop.irr_b), free(prop.spin), free(spec);
    return set_diag(diag, GDFT_OK, "", "");
}

int gdft_exec_workflow(const gdft_wf_plan *plan, gdft_wf_res *out, gdft_diag *diag) {
    if (!out)
        return set_diag(diag, GDFT_ERR_NULL, "out", "output gdft_wf_res is NULL");
    memset(out, 0, sizeof(*out));
    int rc = gdft_validate_workflow(plan, diag);
    if (rc != GDFT_OK)
        return rc;

    const int nsteps = plan->nsteps;
    const int natm = plan->mol->natm;
    out->nsteps = nsteps;
    out->natm = natm;
    out->steps = calloc((size_t)nsteps, sizeof(gdft_wf_step_out));
    out->final_xyz = calloc((size_t)(3 * natm), sizeof(double));
    if (!out->steps || !out->final_xyz) {
        gdft_wf_res_free(out);
        return set_diag(diag, GDFT_ERR_ALLOC, "workflow", "out of memory allocating workflow results");
    }
    memcpy(out->final_xyz, plan->mol->xyz, (size_t)(3 * natm) * sizeof(double));

    int deps[GDFT_WF_MAX_STEPS];
    int done[GDFT_WF_MAX_STEPS];
    for (int i = 0; i < nsteps; i++) {
        int d = plan->steps[i].depends_on;
        if (d == GDFT_DEP_PREV)
            d = (i > 0) ? (i - 1) : GDFT_DEP_NONE;
        deps[i] = d;
        done[i] = 0;
    }

    int executed = 0;
    while (executed < nsteps) {
        int progressed = 0;
        for (int i = 0; i < nsteps; i++) {
            if (done[i])
                continue;
            const int dep = deps[i];
            if (dep != GDFT_DEP_NONE && !done[dep])
                continue;

            const gdft_wf_step *st = &plan->steps[i];
            gdft_wf_step_out *so = &out->steps[i];
            so->kind = st->kind;

            /* Resolve effective geometry (from upstream Opt/TS if pass_geom, else latest/initial). */
            gdft_mol_spec cur_mol = *plan->mol;
            const double *xyz_ptr = plan->mol->xyz;
            if (st->pass_geom && dep != GDFT_DEP_NONE) {
                int anc = dep;
                while (anc != GDFT_DEP_NONE) {
                    if ((out->steps[anc].kind == GDFT_STEP_OPT || out->steps[anc].kind == GDFT_STEP_TS)
                        && out->steps[anc].opt.xyz_out) {
                        xyz_ptr = out->steps[anc].opt.xyz_out;
                        break;
                    }
                    anc = deps[anc];
                }
            }
            cur_mol.xyz = xyz_ptr;

            /* Resolve effective SCF config. */
            const gdft_scf_cfg *scf = st->scf;
            int anc = dep;
            while (!scf && anc != GDFT_DEP_NONE) {
                scf = plan->steps[anc].scf;
                anc = deps[anc];
            }
            if (!scf)
                scf = plan->default_scf;

            /* Resolve upstream in-memory wavefunction if pass_wfn. */
            const gdft_mf_res *parent_mf = NULL;
            const gdft_ckpt *parent_ck = NULL;
            if (st->pass_wfn && dep != GDFT_DEP_NONE) {
                int wanc = dep;
                while (wanc != GDFT_DEP_NONE) {
                    if (out->steps[wanc].kind == GDFT_STEP_SCF && out->steps[wanc].mf.converged) {
                        parent_mf = &out->steps[wanc].mf;
                        parent_ck = &out->steps[wanc].mf.ckpt;
                        break;
                    }
                    if (out->steps[wanc].kind == GDFT_STEP_STAB && out->steps[wanc].stab.mf.converged) {
                        parent_mf = &out->steps[wanc].stab.mf;
                        parent_ck = &out->steps[wanc].stab.mf.ckpt;
                        break;
                    }
                    if ((out->steps[wanc].kind == GDFT_STEP_OPT || out->steps[wanc].kind == GDFT_STEP_TS)
                        && out->steps[wanc].opt.ckpt.dens) {
                        parent_ck = &out->steps[wanc].opt.ckpt;
                        break;
                    }
                    wanc = deps[wanc];
                }
            }

            switch (st->kind) {
            case GDFT_STEP_SCF:
                rc = gdft_exec_scf(&cur_mol, scf, parent_ck, &so->mf, diag);
                so->e_tot = so->mf.e_tot;
                so->converged = so->mf.converged;
                break;
            case GDFT_STEP_GRAD:
                rc = gdft_exec_grad(&cur_mol, scf, parent_mf, st->grad, &so->grad, diag);
                so->e_tot = so->grad.e_tot;
                so->converged = so->grad.converged;
                break;
            case GDFT_STEP_HESS:
                rc = gdft_exec_hess(&cur_mol, scf, parent_mf, st->hess, &so->hess, diag);
                so->e_tot = so->hess.e_tot;
                so->converged = so->hess.converged;
                break;
            case GDFT_STEP_MP2:
                rc = gdft_exec_mp2(&cur_mol, scf, parent_mf, st->mp2, &so->mp2, diag);
                so->e_tot = so->mp2.e_tot;
                so->e_corr = so->mp2.e_corr;
                so->converged = so->mp2.converged;
                break;
            case GDFT_STEP_CC:
                rc = gdft_exec_cc(&cur_mol, scf, parent_mf, st->cc, &so->cc, diag);
                so->e_tot = so->cc.e_tot;
                so->e_corr = so->cc.e_corr;
                so->converged = so->cc.converged;
                break;
            case GDFT_STEP_TD:
                rc = gdft_exec_td(&cur_mol, scf, parent_mf, st->td, &so->td, diag);
                so->e_tot = so->td.e_gs;
                so->converged = so->td.converged;
                break;
            case GDFT_STEP_CAS:
                rc = gdft_exec_cas(&cur_mol, scf, parent_mf, st->cas, &so->cas, diag);
                so->e_tot = so->cas.e_tot;
                so->e_corr = so->cas.e_cas;
                so->converged = so->cas.converged;
                break;
            case GDFT_STEP_OPT:
            case GDFT_STEP_TS: {
                gdft_opt_cfg ocfg;
                if (st->opt)
                    ocfg = *st->opt;
                else
                    gdft_opt_cfg_default(&ocfg);
                if (st->kind == GDFT_STEP_TS)
                    ocfg.ts = 1;
                rc = gdft_exec_opt(&cur_mol, scf, parent_ck, &ocfg, &so->opt, diag);
                so->e_tot = so->opt.e_tot;
                so->converged = so->opt.converged;
                if (rc == GDFT_OK && so->opt.xyz_out)
                    memcpy(out->final_xyz, so->opt.xyz_out, (size_t)(3 * natm) * sizeof(double));
                break;
            }
            case GDFT_STEP_IRC:
                rc = gdft_exec_irc(&cur_mol, scf, st->irc, 1, &so->irc, diag);
                so->converged = so->irc.converged;
                if (rc == GDFT_OK && so->irc.npts > 0)
                    so->e_tot = so->irc.e_pts[so->irc.npts - 1];
                break;
            case GDFT_STEP_SCAN:
                rc = gdft_exec_scan(&cur_mol, scf, st->scan, &so->scan, diag);
                so->converged = (rc == GDFT_OK) ? 1 : 0;
                if (rc == GDFT_OK && so->scan.npts > 0)
                    so->e_tot = so->scan.energies[so->scan.npts - 1];
                break;
            case GDFT_STEP_STAB:
                rc = gdft_exec_stab(&cur_mol, scf, parent_mf, st->stab, &so->stab, diag);
                so->e_tot = so->stab.mf.e_tot;
                so->converged = so->stab.mf.converged;
                break;
            case GDFT_STEP_PROP:
                rc = gdft_exec_prop(&cur_mol, scf, parent_mf, st->prop, &so->prop, diag);
                so->converged = (rc == GDFT_OK) ? 1 : 0;
                break;
            default:
                rc = set_diag(diag, GDFT_ERR_WORKFLOW, "kind", "unknown step kind");
                break;
            }
            so->status = rc;
            if (rc != GDFT_OK)
                return rc;
            done[i] = 1;
            out->completed++;
            executed++;
            progressed = 1;
        }
        if (!progressed)
            return set_diag(diag, GDFT_ERR_WORKFLOW, "depends_on", "workflow scheduling deadlock");
    }

    return set_diag(diag, GDFT_OK, "", "");
}
