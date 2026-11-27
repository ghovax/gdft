/* Analytic nuclear gradient of a converged restricted wave function. */
#include "priv.h"

int gdft_grad_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_res *res,
                  double *mark) {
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
    double *W_d = calloc((size_t)nn, sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t nu = 0; nu < n; nu++) {
            double s = 0.0;
            for (int64_t k = 0; k < m.nocc; k++) s += 2.0 * eps_d[k] * C_d[mu * nmo + k] * C_d[nu * nmo + k];
            W_d[mu * n + nu] = s;
        }
    }
    double *grad = calloc((size_t)(3 * m.natm), sizeof(double));

    /* Nuclear repulsion gradient */
    for (int a = 0; a < m.natm; a++) {
        for (int b = a + 1; b < m.natm; b++) {
            double dx = m.coords_d[3 * a + 0] - m.coords_d[3 * b + 0];
            double dy = m.coords_d[3 * a + 1] - m.coords_d[3 * b + 1];
            double dz = m.coords_d[3 * a + 2] - m.coords_d[3 * b + 2];
            double r2 = dx * dx + dy * dy + dz * dz;
            double r3 = r2 * sqrt(r2);
            double zza = (double)(m.z[a] * m.z[b]) / r3;
            grad[3 * a + 0] -= zza * dx; grad[3 * a + 1] -= zza * dy; grad[3 * a + 2] -= zza * dz;
            grad[3 * b + 0] += zza * dx; grad[3 * b + 1] += zza * dy; grad[3 * b + 2] += zza * dz;
        }
    }

    /* 1e Pulay + Kinetic + Nuclear attraction */
    double *ipS = calloc((size_t)(3 * nn), sizeof(double));
    double *ipT = calloc((size_t)(3 * nn), sizeof(double));
    double *ipV = calloc((size_t)(3 * nn), sizeof(double));
    int64_t wip1 = gdft_query_work(ci->ipovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wip2 = gdft_query_work(ci->ipkin,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wip3 = gdft_query_work(ci->ipnuc,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
    gdft_int_mat(ci->ipovlp, 0, wip1, ipS, m.ao_offs, bra_sh, bra_sh, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->ipkin,  0, wip2, ipT, m.ao_offs, bra_sh, bra_sh, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->ipnuc,  0, wip3, ipV, m.ao_offs, bra_sh, bra_sh, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    for (int64_t mu = 0; mu < n; mu++) {
        int64_t a = m.sh_atm[m.ao_sh[mu]];
        for (int ax = 0; ax < 3; ax++) {
            double s_pulay = 0.0, s_core = 0.0;
            for (int64_t nu = 0; nu < n; nu++) {
                int64_t idx = (ax * n + mu) * n + nu;
                s_pulay += ipS[idx] * W_d[mu * n + nu];
                s_core  += (ipT[idx] + ipV[idx]) * D_d[mu * n + nu];
            }
            grad[3 * a + ax] += 2.0 * s_pulay - 2.0 * s_core;
        }
    }
    free(ipS); free(ipT); free(ipV);

    float *ngrad = calloc((size_t)(3 * m.natm), sizeof(float));
    int64_t wip_rinv = gdft_query_work(ci->iprinv, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
   
    gdft_nuc_grad(ci->iprinv, 0, wip_rinv, ngrad, m.ao_offs, D_f, bra_sh, n, m.env_len, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    for (int a = 0; a < m.natm; a++)
        for (int ax = 0; ax < 3; ax++)
            grad[3 * a + ax] += (double)ngrad[3 * a + ax];
    free(ngrad);

    lap_stage(res->stage_ms, GDFT_ST_GRAD1, mark);
    if (dfb) {
        float *occ_l = malloc((size_t)(n * m.nocc) * sizeof(float));
        for (int64_t r = 0; r < n; r++)
            for (int64_t k = 0; k < m.nocc; k++) occ_l[r * m.nocc + k] = (float)(sqrt(2.0) * C_d[r * nmo + k]);
        double *two = calloc((size_t)(3 * m.natm), sizeof(double));
        status = gdft_dfit_grad(&w->df, job, &m, schwarz, D_d, occ_l, m.nocc, two);
        if (job->gradchk) {
            double *ref = calloc((size_t)(3 * m.natm), sizeof(double)), worst = 0.0;
            gdft_2e_grad(ci->iperi, 0, gdft_query_work(ci->iperi, 4, m.atm, m.natm, m.bas, m.nbas, m.env), D_d, fs.hyb_x, n, m.ao_offs, m.sh_atm, schwarz, m.nbas, 1e-11, m.atm, m.natm, m.bas, m.nbas, m.env, ref, nthreads);
            for (int i = 0; i < 3 * m.natm; i++) worst = fmax(worst, fabs(ref[i] - two[i]));
            res->gradchk_err = worst;
            free(ref);
        }
        for (int i = 0; i < 3 * m.natm; i++) grad[i] += two[i];
        free(two); free(occ_l);
    } else {
    /* 2e gradient via libgdft core kernel gdft_2e_grad */
    int64_t wip2e = gdft_query_work(ci->iperi, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
    void *opt_ip1 = NULL;
    ci->opt_iperi(&opt_ip1, m.atm, m.natm, m.bas, m.nbas, m.env);
    gdft_2e_grad(ci->iperi, (int64_t)opt_ip1, wip2e, D_d, fs.hyb_x, n, m.ao_offs, m.sh_atm, schwarz, m.nbas, 1e-9, m.atm, m.natm, m.bas, m.nbas, m.env, grad, nthreads);
    if (opt_ip1) ci->opt_del(&opt_ip1);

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
    free(grad); free(W_d);
    return status;
}
