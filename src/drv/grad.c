/* Analytic nuclear gradient of a converged restricted or unrestricted wave function. */
#include "gdft_arena.h"
#include "gdft_hint.h"
#include "gdft_trc.h"
#include "priv.h"

int gdft_grad_1e(const gdft_job *job, const gdft_mol *m, const double *dens, const double *wdens, int nthreads,
    double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_mark mark = gdft_arena_mark();
    const gdft_cint *ci = job->ci;
    const int64_t n = m->nao, nn = n * n, shs[2] = { 0, m->nbas }, fns[3] = { ci->ipovlp, ci->ipkin, ci->ipnuc };
    double *wide = gdft_take_zeros((size_t)(9 * nn) * sizeof(double));
    double *core = gdft_take_zeros((size_t)(6 * nn) * sizeof(double));
    double *part = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
    int64_t *atom = gdft_take((size_t)n * sizeof(int64_t));
    double *ovlp = core + 3 * nn;

    for (int t = 0; t < 3; t++)
        gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, m->bas, m->nbas, m->env),
            wide + t * 3 * nn, m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    for (int64_t e = 0; e < 3 * nn; e++) {
        ovlp[e] = wide[e];
        core[e] = wide[3 * nn + e] + wide[6 * nn + e];
    }
    const int64_t *restrict ao_sh = m->ao_sh, *restrict sh_atm = m->sh_atm;
    int64_t *restrict at = atom;
#pragma omp simd
    for (int64_t mu = 0; mu < n; mu++)
        at[mu] = sh_atm[ao_sh[mu]];

    int status = gdft_exg_1e(n, m->natm, nthreads, core, ovlp, dens, wdens, atom, part);
    for (int e = 0; e < 3 * m->natm; e++)
        grad[e] += part[e];
    gdft_nuc_grad(ci->iprinv, 0, gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, m->env), part,
        m->ao_offs, dens, shs, n, m->env_len, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    for (int e = 0; e < 3 * m->natm; e++)
        grad[e] += part[e];
    status |= gdft_ecp_force(m, job->bl, dens, nthreads, grad);

    if (!status && job->nchg > 0 && ci->iprinv) {
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        double *cw = gdft_take((size_t)(3 * nn) * sizeof(double));
        memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
        const int64_t wi = gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
        for (int k = 0; k < job->nchg; k++) {
            cenv[4] = job->chg_xyz[3 * k + 0];
            cenv[5] = job->chg_xyz[3 * k + 1];
            cenv[6] = job->chg_xyz[3 * k + 2];
            memset(cw, 0, (size_t)(3 * nn) * sizeof(double));
            gdft_int_mat(ci->iprinv, 0, wi, cw, m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas,
                cenv, nthreads);
            const double qk = job->chg_q[k];
            for (int c = 0; c < 3; c++)
                for (int64_t mu = 0; mu < n; mu++) {
                    const int64_t a = atom[mu];
                    double s = 0.0;
                    for (int64_t nu = 0; nu < n; nu++)
                        s += dens[mu * n + nu] * cw[c * nn + mu * n + nu];
                    grad[3 * a + c] -= 2.0 * qk * s;
                }
        }
    }
    gdft_arena_free(mark);
    return status ? -1 : 0;
}

static void grad_nuc_repulsion(const gdft_job *job, const gdft_mol *m, gdft_res *res, double *grad) {
    for (int a = 0; a < m->natm; a++) {
        const double ax = m->xyz_d[3 * a + 0], ay = m->xyz_d[3 * a + 1], az = m->xyz_d[3 * a + 2];
        const double za = (double)m->zval[a];
        double gx = 0.0, gy = 0.0, gz = 0.0;
#pragma omp simd reduction(+ : gx, gy, gz)
        for (int b = 0; b < m->natm; b++) {
            const double dx = ax - m->xyz_d[3 * b + 0], dy = ay - m->xyz_d[3 * b + 1], dz = az - m->xyz_d[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_r3 = b != a ? (za * (double)m->zval[b]) / (r2 * sqrt(r2)) : 0.0;
            gx -= inv_r3 * dx;
            gy -= inv_r3 * dy;
            gz -= inv_r3 * dz;
        }
        grad[3 * a + 0] += gx;
        grad[3 * a + 1] += gy;
        grad[3 * a + 2] += gz;
        for (int k = 0; k < job->nchg; k++) {
            const double dx = ax - job->chg_xyz[3 * k + 0];
            const double dy = ay - job->chg_xyz[3 * k + 1];
            const double dz = az - job->chg_xyz[3 * k + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double zqk = za * job->chg_q[k] / (r2 * sqrt(r2));
            grad[3 * a + 0] -= zqk * dx;
            grad[3 * a + 1] -= zqk * dy;
            grad[3 * a + 2] -= zqk * dz;
            if (res->chg_grad) {
                res->chg_grad[3 * k + 0] += zqk * dx;
                res->chg_grad[3 * k + 1] += zqk * dy;
                res->chg_grad[3 * k + 2] += zqk * dz;
            }
        }
        for (int c = 0; c < 3; c++)
            grad[3 * a + c] -= za * job->efield[c];
    }
}

static int grad_2e(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const double *const *occ_ptrs,
    const int64_t *nel, int ns, gdft_res *res, double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_func fs = *job->func;
    int status = 0;
    if (w->dfb) {
        const gdft_mark mark = gdft_arena_mark();
        double *two = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
        status |= gdft_dfit_grad(&w->df, job, m, w->schwarz, w->D, occ_ptrs, nel, ns, two);
        if (w->df_lr.store && fs.hyb_lr != 0.0)
            status |= gdft_dfit_grad_lr(&w->df_lr, job, m, w->schwarz, occ_ptrs, nel, ns, fs.hyb_lr, two);
        if (job->chk) {
            double *ref = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
            double worst = 0.0;
            void *state = job->chk->open(&w->tbls, job->ci, w->schwarz, fs.is_dft, job->nthreads);
            job->chk->grad(state, w->D, fs.hyb_x, 1, ref);
            job->chk->close(state);
            for (int i = 0; i < 3 * m->natm; i++)
                worst = fmax(worst, fabs(ref[i] - two[i]));
            res->gradchk_err = worst;
        }
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += two[i];
        gdft_arena_free(mark);
    } else {
        job->ref->grad(w->ref, w->D, fs.hyb_x, 0, grad);
    }
    return status;
}

static int grad_xc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *const *occ_ptrs, const int64_t *nel, int ns, double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_mark mark = gdft_arena_mark();
    const gdft_func fs = *job->func;
    const int nthreads = job->nthreads;
    const int64_t n = w->n;
    int64_t *fn_atm = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t mu = 0; mu < n; mu++)
        fn_atm[mu] = m->sh_atm[m->ao_sh[mu]];

    const int64_t *own_g = grid->blks + grid->nblk + 1;
    int status = gdft_xc_grad_mol(&m->xc_basis, &grid->xc_grid, &fs.xc, job->bl, ns, fs.level, m->natm, fn_atm, own_g,
        w->Ds_f, NULL, nel[ns - 1] ? occ_ptrs : NULL, nel, nthreads, grad);

    if (!status && m->natm > 1 && grid->npt > 0) {
        const int64_t np = grid->npt, nn_atm = (int64_t)m->natm * (int64_t)m->natm;
        const double *rad_wts = grid->wts + np, *inv_dist = grid->wts + 2 * np, *adj = inv_dist + nn_atm;
        const int nsig = ns == 1 ? 1 : 3;
        double *fields = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
        double *rho = gdft_take((size_t)(ns * np) * sizeof(double));
        double *sig = gdft_take_zeros((size_t)(nsig * np) * sizeof(double));
        double *tau = gdft_take_zeros((size_t)(ns * np) * sizeof(double));
        double *exc = gdft_take_zeros((size_t)np * sizeof(double));
        double *vr = gdft_take_zeros((size_t)(ns * np) * sizeof(double));
        double *vs = gdft_take_zeros((size_t)(nsig * np) * sizeof(double));
        double *vt = gdft_take_zeros((size_t)(ns * np) * sizeof(double));
        status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, ns, fs.level, w->Ds_f, nthreads, fields);
        if (!status) {
            for (int64_t p = 0; p < np; p++) {
                if (ns == 1) {
                    rho[p] = fields[p] > 0.0 ? fields[p] : 0.0;
                    if (fs.level) {
                        const double gx = fields[np + p], gy = fields[2 * np + p], gz = fields[3 * np + p];
                        sig[p] = gx * gx + gy * gy + gz * gz;
                    }
                    if (fs.level == 2)
                        tau[p] = fields[4 * np + p] > 0.0 ? fields[4 * np + p] : 0.0;
                } else {
                    rho[2 * p] = fields[p] > 0.0 ? fields[p] : 0.0;
                    rho[2 * p + 1] = fields[5 * np + p] > 0.0 ? fields[5 * np + p] : 0.0;
                    if (fs.level) {
                        const double gax = fields[np + p], gay = fields[2 * np + p], gaz = fields[3 * np + p];
                        const double gbx = fields[6 * np + p], gby = fields[7 * np + p], gbz = fields[8 * np + p];
                        sig[3 * p] = gax * gax + gay * gay + gaz * gaz;
                        sig[3 * p + 1] = gax * gbx + gay * gby + gaz * gbz;
                        sig[3 * p + 2] = gbx * gbx + gby * gby + gbz * gbz;
                    }
                    if (fs.level == 2) {
                        tau[2 * p] = fields[4 * np + p] > 0.0 ? fields[4 * np + p] : 0.0;
                        tau[2 * p + 1] = fields[9 * np + p] > 0.0 ? fields[9 * np + p] : 0.0;
                    }
                }
            }
            gdft_xc_eval(&fs.xc, ns, np, rho, sig, tau, exc, vr, vs, vt, nthreads);
            for (int64_t p = 0; p < np; p++)
                exc[p] *= ns == 1 ? rho[p] : (rho[2 * p] + rho[2 * p + 1]);
            gdft_becke_grad(grid->pts, own_g, rad_wts, np, m->xyz_f, m->natm, inv_dist, adj, 3, exc, grad, nthreads);
        }
    }
    gdft_arena_free(mark);
    return status;
}

int gdft_grad_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_res *res,
    double *mark) {
    GDFT_SPAN_FN("drv");
    const double run0 = *mark;
    const gdft_mark amark = gdft_arena_mark();
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const int nthreads = job->nthreads;
    const gdft_blas bl = *job->bl;
    gdft_grid grid = { 0 };
    if (gp)
        grid = *gp;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int ns = m.nspin;
    GDFT_ASSUME(ns >= 1 && ns <= 2);
    const double occ = ns == 1 ? 2.0 : 1.0;
    const double s_occ = sqrt(occ);
    const int64_t nel[2] = { m.nel[0], m.nel[1] };

    double *occ_l = gdft_take((size_t)(ns * n * m.nocc + 1) * sizeof(double));
    const double *occ_ptrs[2] = { occ_l, occ_l + n * m.nocc };
    double *W = gdft_take_zeros((size_t)nn * sizeof(double));
    double *C_eps = gdft_take((size_t)(n * m.nocc + 1) * sizeof(double));
    double *grad = gdft_take_zeros((size_t)(3 * m.natm) * sizeof(double));

    for (int s = 0; s < ns; s++) {
        double *one = occ_l + s * n * m.nocc;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < nel[s]; k++) {
                const double c = w->C_f[(s * n + mu) * nmo + k];
                w->C_occ[mu * nel[s] + k] = c;
                C_eps[mu * nel[s] + k] = occ * w->eps[s * n + k] * c;
                one[mu * nel[s] + k] = s_occ * w->C[(s * n + mu) * nmo + k];
            }
        if (nel[s])
            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nel[s], 1.0, C_eps, nel[s], w->C_occ, nel[s], 1.0, W, n);
    }

    grad_nuc_repulsion(job, &m, res, grad);
    int status = gdft_grad_1e(job, &m, w->D_f, W, nthreads, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRAD1, mark);

    if (!status)
        status = grad_2e(w, job, &m, occ_ptrs, nel, ns, res, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRAD2, mark);

    if (fs.is_dft && !status)
        status = grad_xc(w, job, &m, &grid, occ_ptrs, nel, ns, grad);
    if (w->solv && !status)
        status = gdft_solv_grad(w->solv, &m, w->D_f, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRADXC, mark);

    double gmax = 0.0;
    GDFT_SIMD_GCC(omp simd reduction(max : gmax))
    for (int i = 0; i < 3 * m.natm; i++) {
        const double ag = fabs(grad[i]);
        if (ag > gmax)
            gmax = ag;
    }
    res->grad_max = gmax;
    if (res->grad)
        memcpy(res->grad, grad, (size_t)(3 * m.natm) * sizeof(double));

    gdft_arena_free(amark);
    GDFT_INTERVAL("drv", "gdft_grad_run", run0, *mark);
    return status;
}
