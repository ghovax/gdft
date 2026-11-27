/* Density-fitting setup and gradient over a caller-supplied auxiliary basis. */
#include "priv.h"

void gdft_dfit_free(gdft_dfit *d) {
    free(d->facs), free(d->rm12), free(d->env), free(d->bas), free(d->offs);
    memset(d, 0, sizeof(*d));
}

float *gdft_dfit_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz) {
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    const gdft_elem *eb[128] = {0};
    int64_t nsh = m->nbas, nprim = 0, env_len = PTR_ENV_START;
    for (int k = 0; k < job->naux; k++) eb[job->aux[k].z] = &job->aux[k];
    for (int a = 0; a < m->natm; a++) {
        if (!eb[m->z[a]]) return NULL;
        nsh += eb[m->z[a]]->nshell;
        for (int s = 0; s < eb[m->z[a]]->nshell; s++) nprim += eb[m->z[a]]->shells[s].nprim;
    }
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        const int64_t end = b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF];
        if (end > env_len) env_len = end;
    }
    double *env = calloc((size_t)(env_len + 2 * nprim), sizeof(double));
    int *bas = calloc((size_t)(nsh * BAS_SLOTS), sizeof(int));
    int64_t *offs = calloc((size_t)(nsh + 1), sizeof(int64_t));
    memcpy(env, m->env, (size_t)env_len * sizeof(double));
    memcpy(bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    offs[m->nbas] = m->nao;
    int64_t sh = m->nbas;
    for (int a = 0; a < m->natm; a++)
        for (int s = 0; s < eb[m->z[a]]->nshell; s++, sh++) {
            const gdft_shell *x = &eb[m->z[a]]->shells[s];
            int *b = bas + sh * BAS_SLOTS;
            b[ATOM_OF] = a, b[ANG_OF] = x->l, b[NPRIM_OF] = x->nprim, b[NCTR_OF] = 1;
            b[PTR_EXP] = (int)env_len;
            for (int i = 0; i < x->nprim; i++) env[env_len++] = x->exps[i];
            b[PTR_COEFF] = (int)env_len;
            for (int i = 0; i < x->nprim; i++) env[env_len++] = x->coeffs[i];
            offs[sh + 1] = offs[sh] + 2 * x->l + 1;
        }
    const int64_t n = m->nao, naux = offs[nsh] - n;
    float *rm12 = calloc((size_t)(naux * naux), sizeof(float));
    float *facs = gdft_big_alloc((size_t)(naux * n * n) * sizeof(float));
    void *opt = NULL;
    ci->opt_eri3c(&opt, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w2 = gdft_query_work(ci->eri2c, 2, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, bas, nsh, env);
    const int64_t kept = gdft_df_make(job->bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
                                      schwarz, 1e-10, 1e-10, (int *)m->atm, m->natm, bas, nsh, env, rm12, facs, nthreads);
    ci->opt_del(&opt);
    if (kept <= 0) free(facs), facs = NULL;
    *ctx = (gdft_dfit){facs, rm12, env, bas, offs, naux, kept, nsh};
    return facs;
}

/* adds the fitted two-electron gradient; occ holds L with D = L L^T */
int gdft_dfit_grad(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
                   const double *dens, const float *occ, int64_t no, double *grad) {
    const gdft_cint *ci = job->ci;
    const double hyb_x = job->func->hyb_x;
    const int nthreads = job->nthreads;
    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int bad = gdft_df_grad(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->facs,
                                 d->rm12, d->nfit, d->offs, m->nbas, schwarz, dens, occ, no, hyb_x, 1e-10, (int *)m->atm,
                                 m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    ci->opt_del(&opt);
    return bad;
}
