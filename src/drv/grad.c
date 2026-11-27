/* Analytic nuclear gradient of a converged restricted wave function. */
#include "priv.h"

int gdft_grad_1e(const gdft_job *job, const gdft_mol *m, const float *dens, const float *wdens, int nthreads,
                 float *grad) {
    const gdft_cint *ci = job->ci;
    const int64_t n = m->nao, nn = n * n, shs[2] = {0, m->nbas}, fns[3] = {ci->ipovlp, ci->ipkin, ci->ipnuc};
    /* the integrals are libcint doubles; kinetic and attraction are summed before the contraction in float32 */
    double *wide = malloc((size_t)(9 * nn) * sizeof(double));
    float *core = calloc((size_t)(6 * nn), sizeof(float)), *part = calloc((size_t)(3 * m->natm), sizeof(float));
    int64_t *atom = malloc((size_t)n * sizeof(int64_t));
    int status = !wide || !core || !part || !atom;
    if (!status) {
        float *ovlp = core + 3 * nn;
        memset(wide, 0, (size_t)(9 * nn) * sizeof(double));
        for (int t = 0; t < 3; t++)
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, m->bas, m->nbas, m->env),
                         wide + t * 3 * nn, m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env,
                         nthreads);
        for (int64_t e = 0; e < 3 * nn; e++) {
            ovlp[e] = (float)wide[e];
            core[e] = (float)(wide[3 * nn + e] + wide[6 * nn + e]);
        }
        for (int64_t mu = 0; mu < n; mu++) atom[mu] = m->sh_atm[m->ao_sh[mu]];
        status = gdft_exg_1e(n, m->natm, nthreads, core, ovlp, dens, wdens, atom, part);
        for (int e = 0; e < 3 * m->natm; e++) grad[e] += part[e];
        gdft_nuc_grad(ci->iprinv, 0, gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, m->env), part,
                      m->ao_offs, dens, shs, n, m->env_len, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
        for (int e = 0; e < 3 * m->natm; e++) grad[e] += part[e];
        status |= gdft_ecp_force(m, job->bl, dens, nthreads, grad);
    }
    free(wide), free(core), free(part), free(atom);
    return status ? -1 : 0;
}

int gdft_grad_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_res *res,
                  double *mark) {
    const double run0 = *mark;
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    gdft_grid grid = {0};
    if (gp) grid = *gp;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t bra_sh[2] = {0, m.nbas};
    double *C_d = w->C, *eps_d = w->eps, *D_d = w->D, *schwarz = w->schwarz;
    float *C_f = w->C_f, *D_f = w->D_f, *C_occ = w->C_occ, *dfb = w->dfb;
    int status = 0;
    float *W = calloc((size_t)nn, sizeof(float));
    if (m.nocc > 0) {
        float *C_eps = malloc((size_t)(n * m.nocc) * sizeof(float));
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < m.nocc; k++) {
                const float c = C_f[mu * nmo + k];
                C_occ[mu * m.nocc + k] = c;
                C_eps[mu * m.nocc + k] = 2.0f * (float)eps_d[k] * c;
            }
        bl.sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, m.nocc, 1.0f, C_eps, m.nocc, C_occ, m.nocc, 0.0f, W, n);
        free(C_eps);
    }
    double *grad = calloc((size_t)(3 * m.natm), sizeof(double));

    /* Nuclear repulsion gradient */
    for (int a = 0; a < m.natm; a++) {
        for (int b = a + 1; b < m.natm; b++) {
            double dx = m.xyz_d[3 * a + 0] - m.xyz_d[3 * b + 0];
            double dy = m.xyz_d[3 * a + 1] - m.xyz_d[3 * b + 1];
            double dz = m.xyz_d[3 * a + 2] - m.xyz_d[3 * b + 2];
            double r2 = dx * dx + dy * dy + dz * dz;
            double r3 = r2 * sqrt(r2);
            double zza = (double)(m.zval[a] * m.zval[b]) / r3;
            grad[3 * a + 0] -= zza * dx; grad[3 * a + 1] -= zza * dy; grad[3 * a + 2] -= zza * dz;
            grad[3 * b + 0] += zza * dx; grad[3 * b + 1] += zza * dy; grad[3 * b + 2] += zza * dz;
        }
    }

    float *one = calloc((size_t)(3 * m.natm), sizeof(float));
    status = !W || !grad || !one || gdft_grad_1e(job, &m, D_f, W, nthreads, one);
    for (int e = 0; !status && e < 3 * m.natm; e++) grad[e] += (double)one[e];
    free(one);

    lap_stage(res->stage_ms, GDFT_ST_GRAD1, mark);
    if (dfb) {
        float *occ_l = malloc((size_t)(n * m.nocc) * sizeof(float));
        for (int64_t r = 0; r < n; r++)
            for (int64_t k = 0; k < m.nocc; k++) occ_l[r * m.nocc + k] = (float)(sqrt(2.0) * C_d[r * nmo + k]);
        double *two = calloc((size_t)(3 * m.natm), sizeof(double));
        status |= gdft_dfit_grad(&w->df, job, &m, schwarz, D_d, occ_l, m.nocc, two);
        if (job->chk) {
            double *ref = calloc((size_t)(3 * m.natm), sizeof(double)), worst = 0.0;
            void *state = job->chk->open(&w->tbls, ci, schwarz, fs.is_dft, nthreads);
            job->chk->grad(state, D_d, fs.hyb_x, 1, ref);
            job->chk->close(state);
            for (int i = 0; i < 3 * m.natm; i++) worst = fmax(worst, fabs(ref[i] - two[i]));
            res->gradchk_err = worst;
            free(ref);
        }
        for (int i = 0; i < 3 * m.natm; i++) grad[i] += two[i];
        free(two); free(occ_l);
    } else {
        job->ref->grad(w->ref, D_d, fs.hyb_x, 0, grad);
    }
    lap_stage(res->stage_ms, GDFT_ST_GRAD2, mark);
    /* XC gradient */
    if (fs.is_dft) {
        for (int64_t r = 0; r < n; r++)
            for (int64_t col = 0; col < m.nocc; col++)
                C_occ[r * m.nocc + col] = sqrtf(2.0f) * C_f[r * nmo + col];
        const float *occ_ptrs[1] = {C_occ};
        int64_t nocc64[1] = {m.nocc};
        float *xgrad = calloc((size_t)(3 * n), sizeof(float));
        gdft_xc_grad(&m.xc_basis, &grid.xc_grid, &fs.xc, &bl, 1, fs.level, D_f, occ_ptrs, nocc64, nthreads, xgrad);
        for (int64_t mu = 0; mu < n; mu++) {
            int64_t a = m.sh_atm[m.ao_sh[mu]];
            for (int ax = 0; ax < 3; ax++) grad[3 * a + ax] -= 2.0 * (double)xgrad[3 * mu + ax];
        }
        free(xgrad);
    }

    lap_stage(res->stage_ms, GDFT_ST_GRADXC, mark);
    double gmax = 0.0;
    for (int i = 0; i < 3 * m.natm; i++) {
        double ag = fabs(grad[i]);
        if (ag > gmax) gmax = ag;
    }
    res->grad_max = gmax;
    if (res->grad) memcpy(res->grad, grad, (size_t)(3 * m.natm) * sizeof(double));
    free(grad); free(W);
    GDFT_INTERVAL("drv", "gdft_grad_run", run0, *mark);
    return status;
}
