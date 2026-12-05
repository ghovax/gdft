#include "gdft_arena.h"
/* DensityFit thresholds: three-center screening (job->dfit_tol, the Convergence leg; non-positive keeps
 * _DFIT_TOL), the metric relative-eigenvalue cutoff (job->dfit_metric_tol, the InvToler leg; non-positive keeps
 * _DFIT_METRIC_TOL), and the derivative screening of the fitted gradient (_DFIT_GRAD_TOL). Tightening any of them
 * refines the fit at higher integral cost; loosening past the defaults degrades the fitted Coulomb/exchange the
 * SCF, gradient, and correlated legs consume. */
static const double _DFIT_TOL = 1e-11, _DFIT_METRIC_TOL = 1e-10, _DFIT_GRAD_TOL = 1e-11;
/* Density-fitting setup and gradient over a caller-supplied auxiliary basis. */
#include "gdft_gbs.h"
#include "priv.h"

void gdft_dfit_free(gdft_dfit *d) {
    gdft_big_free(d->store);
    gdft_metfac_free(&d->mf);
    free(d->env), free(d->bas), free(d->offs);
    memset(d, 0, sizeof(*d));
}

static double *dfit_init_impl(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, double omega, int force_pack) {
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    const double tol = job->dfit_tol > 0.0 ? job->dfit_tol : _DFIT_TOL;
    const double metric_tol = job->dfit_metric_tol > 0.0 ? job->dfit_metric_tol : _DFIT_METRIC_TOL;
    const gdft_elem *eb[128] = { 0 };
    const gdft_elem *ob[128] = { 0 };
    gdft_elem gen_aux[128];
    uint8_t gen_used[128] = { 0 };
    memset(gen_aux, 0, sizeof(gen_aux));
    int64_t nsh = m->nbas, nprim = 0, env_len = PTR_ENV_START;
    for (int k = 0; k < job->naux; k++)
        eb[job->aux[k].z] = &job->aux[k];
    for (int k = 0; k < job->nelem; k++)
        ob[job->elems[k].z] = &job->elems[k];
    for (int a = 0; a < m->natm; a++) {
        const int z = m->z[a];
        if (!eb[z]) {
            if (!ob[z] || gdft_autoaux_build(ob[z], &gen_aux[z])) {
                for (int g = 0; g < 128; g++)
                    if (gen_used[g])
                        gdft_autoaux_free(&gen_aux[g]);
                return NULL;
            }
            gen_used[z] = 1;
            eb[z] = &gen_aux[z];
        }
        nsh += eb[z]->nshell;
        for (int s = 0; s < eb[z]->nshell; s++)
            nprim += eb[z]->shs[s].nprim;
    }
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        const int64_t end = b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF];
        if (end > env_len)
            env_len = end;
    }
    double *env = calloc((size_t)(env_len + 2 * nprim), sizeof(double));
    int *bas = calloc((size_t)(nsh * BAS_SLOTS), sizeof(int));
    int64_t *offs = calloc((size_t)(nsh + 1), sizeof(int64_t));
    memcpy(env, m->env, (size_t)env_len * sizeof(double));
    if (omega > 0.0)
        env[8] = omega;
    memcpy(bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    offs[m->nbas] = m->nao;
    int64_t sh = m->nbas;
    for (int a = 0; a < m->natm; a++)
        for (int s = 0; s < eb[m->z[a]]->nshell; s++, sh++) {
            const gdft_sh *x = &eb[m->z[a]]->shs[s];
            int *b = bas + sh * BAS_SLOTS;
            b[ATOM_OF] = a, b[ANG_OF] = x->l, b[NPRIM_OF] = x->nprim, b[NCTR_OF] = 1;
            b[PTR_EXP] = (int)env_len;
            for (int i = 0; i < x->nprim; i++)
                env[env_len++] = x->expn[i];
            b[PTR_COEFF] = (int)env_len;
            for (int i = 0; i < x->nprim; i++)
                env[env_len++] = x->coeffs[i];
            offs[sh + 1] = offs[sh] + gdft_nfn(x->l, 0);
        }
    const int64_t n = m->nao, naux = offs[nsh] - n;
    const int pack = omega > 0.0 ? 0 : (force_pack || job->func->hyb_x == 0.0);
    double *store = NULL;
    gdft_metfac mf = { 0 };
    void *opt = NULL;
    ci->opt_eri3c(&opt, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w2 = gdft_query_work(ci->eri2c, 2, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t kept = gdft_df_make(job->bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
        schwarz, tol, metric_tol, (int *)m->atm, m->natm, bas, nsh, env, pack, &mf, &store, nthreads);
    ci->opt_del(&opt);
    for (int g = 0; g < 128; g++)
        if (gen_used[g])
            gdft_autoaux_free(&gen_aux[g]);
    *ctx = (gdft_dfit) { store, pack, mf, env, bas, offs, naux, kept, nsh };
    return store;
}

double *gdft_dfit_init_omega(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, double omega) {
    return dfit_init_impl(ctx, job, m, schwarz, omega, 0);
}

double *gdft_dfit_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz) {
    return dfit_init_impl(ctx, job, m, schwarz, 0.0, 0);
}

double *gdft_dfit_init_pack(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz) {
    return dfit_init_impl(ctx, job, m, schwarz, 0.0, 1);
}

/* adds the fitted two-electron gradient of the total density; occ holds L_s with D_s = L_s L_s^T of nset orbital
 * sets, D itself for one set and the two spin densities for two */
int gdft_dfit_grad(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *dens, const double *const *occ, const int64_t *no, int nset, double *grad) {
    const gdft_cint *ci = job->ci;
    /* the kernel takes hyb_x / 4 sum_s tr(D_s K_s), and unrestricted exchange is twice that */
    const double hyb_x = (double)nset * job->func->hyb_x;
    const int nthreads = job->nthreads;
    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int bad = gdft_df_grad(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->store,
        &d->mf, d->pack, d->offs, m->nbas, schwarz, dens, occ, no, nset, hyb_x, _DFIT_GRAD_TOL, (int *)m->atm,
        m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    ci->opt_del(&opt);
    return bad;
}

int gdft_dfit_grad_lr(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *const *occ, const int64_t *no, int nset, double hyb_lr, double *grad) {
    const gdft_cint *ci = job->ci;
    const double hyb_x = (double)nset * hyb_lr;
    const int nthreads = job->nthreads;
    double *zero_d = calloc((size_t)(m->nao * m->nao), sizeof(double));
    if (!zero_d)
        return -1;
    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int bad = gdft_df_grad(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->store,
        &d->mf, d->pack, d->offs, m->nbas, schwarz, zero_d, occ, no, nset, hyb_x, _DFIT_GRAD_TOL,
        (int *)m->atm, m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    ci->opt_del(&opt);
    free(zero_d);
    return bad;
}

void gdft_df_bpq(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t m,
    const double *store, const double *C, double *bpq) {
    const gdft_mark amark = gdft_arena_mark();
    double *ca = gdft_take((size_t)(n * m) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * m) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t p = 0; p < m; p++)
            ca[mu * m + p] = C[mu * nmo + core + p];
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, store + P * n * n, n, ca, m, 0.0, tmp, m);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, ca, m, tmp, m, 0.0, bpq + P * m * m, m);
    }
    gdft_arena_free(amark);
}
