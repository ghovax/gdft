#include "gdft_arena.h"
/* Analytic nuclear gradient of a converged restricted or unrestricted wave function. */
#include "gdft_hint.h"
#include "priv.h"

int gdft_grad_1e(const gdft_job *job, const gdft_mol *m, const double *dens, const double *wdens, int nthreads,
    double *grad) {
    const gdft_cint *ci = job->ci;
    const int64_t n = m->nao, nn = n * n, shs[2] = { 0, m->nbas }, fns[3] = { ci->ipovlp, ci->ipkin, ci->ipnuc };
    /* the integrals are libcint doubles; kinetic and attraction are summed before the contraction in float32 */
    double *wide = malloc((size_t)(9 * nn) * sizeof(double));
    double *core = calloc((size_t)(6 * nn), sizeof(double)), *part = calloc((size_t)(3 * m->natm), sizeof(double));
    int64_t *atom = malloc((size_t)n * sizeof(int64_t));
    int status = !wide || !core || !part || !atom;
    if (!status) {
        double *ovlp = core + 3 * nn;
        memset(wide, 0, (size_t)(9 * nn) * sizeof(double));
        for (int t = 0; t < 3; t++)
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, m->bas, m->nbas, m->env),
                wide + t * 3 * nn, m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env,
                nthreads);
        for (int64_t e = 0; e < 3 * nn; e++) {
            ovlp[e] = (double)wide[e];
            core[e] = (double)(wide[3 * nn + e] + wide[6 * nn + e]);
        }
        const int64_t *restrict ao_sh = m->ao_sh, *restrict sh_atm = m->sh_atm;
        int64_t *restrict at = atom;
#pragma omp simd
        for (int64_t mu = 0; mu < n; mu++)
            at[mu] = sh_atm[ao_sh[mu]];
        status = gdft_exg_1e(n, m->natm, nthreads, core, ovlp, dens, wdens, atom, part);
        for (int e = 0; e < 3 * m->natm; e++)
            grad[e] += part[e];
        gdft_nuc_grad(ci->iprinv, 0, gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, m->env), part,
            m->ao_offs, dens, shs, n, m->env_len, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
        for (int e = 0; e < 3 * m->natm; e++)
            grad[e] += part[e];
        status |= gdft_ecp_force(m, job->bl, dens, nthreads, grad);
        if (job->nchg > 0 && ci->iprinv) {
            double *cenv = malloc((size_t)m->env_len * sizeof(double));
            double *cw = malloc((size_t)(3 * nn) * sizeof(double));
            if (!cenv || !cw)
                status = -1;
            else {
                memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
                const int64_t wi = gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
                for (int k = 0; k < job->nchg; k++) {
                    cenv[4] = job->chg_xyz[3 * k + 0];
                    cenv[5] = job->chg_xyz[3 * k + 1];
                    cenv[6] = job->chg_xyz[3 * k + 2];
                    memset(cw, 0, (size_t)(3 * nn) * sizeof(double));
                    gdft_int_mat(ci->iprinv, 0, wi, cw, m->ao_offs, shs, shs, 0, 3, n, n,
                        m->atm, m->natm, m->bas, m->nbas, cenv, nthreads);
                    const double qk = (double)job->chg_q[k];
                    for (int c = 0; c < 3; c++)
                        for (int64_t mu = 0; mu < n; mu++) {
                            const int64_t a = atom[mu];
                            double s = 0.0;
                            for (int64_t nu = 0; nu < n; nu++)
                                s += dens[mu * n + nu] * (double)cw[c * nn + mu * n + nu];
                            grad[3 * a + c] -= 2.0 * qk * s;
                        }
                }
            }
            free(cenv), free(cw);
        }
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
    gdft_grid grid = { 0 };
    if (gp)
        grid = *gp;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    double *eps_d = w->eps, *D_d = w->D, *schwarz = w->schwarz;
    double *C_f = w->C_f, *D_f = w->D_f, *C_occ = w->C_occ, *dfb = w->dfb;
    const int ns = m.nspin;
    GDFT_ASSUME(ns >= 1 && ns <= 2);
    const double occ = ns == 1 ? 2.0 : 1.0; /* electrons per occupied orbital */
    const int64_t nel[2] = { m.nel[0], m.nel[1] };
    /* occupied orbitals of every set times the root of their occupation, one set after the other */
    double *occ_l = malloc((size_t)(ns * n * m.nocc + 1) * sizeof(double));
    const double *occ_ptrs[2] = { occ_l, occ_l + n * m.nocc };
    int status = 0;
    double *W = calloc((size_t)nn, sizeof(double));
    double *C_eps = malloc((size_t)(n * m.nocc + 1) * sizeof(double));
    for (int s = 0; s < ns && W && occ_l && C_eps; s++) {
        double *one = occ_l + s * n * m.nocc;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < nel[s]; k++) {
                const double c = C_f[(s * n + mu) * nmo + k];
                C_occ[mu * nel[s] + k] = c;
                C_eps[mu * nel[s] + k] = (double)(occ * eps_d[s * n + k]) * c;
                one[mu * nel[s] + k] = (double)(sqrt(occ) * w->C[(s * n + mu) * nmo + k]);
            }
        if (nel[s])
            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nel[s], 1.0, C_eps, nel[s], C_occ, nel[s], 1.0, W, n);
    }
    free(C_eps);
    double *grad = calloc((size_t)(3 * m.natm), sizeof(double));
    if (!grad || !W || !occ_l)
        return free(grad), free(W), free(occ_l), -1;

    /* Nuclear repulsion gradient */
    for (int a = 0; a < m.natm; a++) {
        const double ax = m.xyz_d[3 * a + 0], ay = m.xyz_d[3 * a + 1], az = m.xyz_d[3 * a + 2];
        const double za = (double)m.zval[a];
        double gx = 0.0, gy = 0.0, gz = 0.0;
#pragma omp simd reduction(+ : gx, gy, gz)
        for (int b = 0; b < m.natm; b++) {
            const double dx = ax - m.xyz_d[3 * b + 0], dy = ay - m.xyz_d[3 * b + 1], dz = az - m.xyz_d[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_r3 = b != a ? (za * (double)m.zval[b]) / (r2 * sqrt(r2)) : 0.0;
            gx -= inv_r3 * dx;
            gy -= inv_r3 * dy;
            gz -= inv_r3 * dz;
        }
        grad[3 * a + 0] += gx;
        grad[3 * a + 1] += gy;
        grad[3 * a + 2] += gz;
        for (int k = 0; k < job->nchg; k++) {
            double dx = m.xyz_d[3 * a + 0] - job->chg_xyz[3 * k + 0];
            double dy = m.xyz_d[3 * a + 1] - job->chg_xyz[3 * k + 1];
            double dz = m.xyz_d[3 * a + 2] - job->chg_xyz[3 * k + 2];
            double r2 = dx * dx + dy * dy + dz * dz;
            double r3 = r2 * sqrt(r2);
            double zqk = (double)m.zval[a] * job->chg_q[k] / r3;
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
            grad[3 * a + c] -= (double)m.zval[a] * job->efield[c];
    }

    double *one = calloc((size_t)(3 * m.natm), sizeof(double));
    status = !W || !occ_l || !grad || !one || gdft_grad_1e(job, &m, D_f, W, nthreads, one);
    for (int e = 0; !status && e < 3 * m.natm; e++)
        grad[e] += (double)one[e];
    free(one);

    lap_stage(res->stage_ms, GDFT_ST_GRAD1, mark);
    if (dfb) {
        const char *env_cxg = getenv("GDFT_COSX_GRAD");
        const int use_cosx_grad = (fs.hyb_x != 0.0
            && ((env_cxg && env_cxg[0] != '0') || (!env_cxg && w->cosx != NULL && w->cosx_grid != NULL))
            && (w->cosx_grid != NULL || grid.npt > 0));
        double *two = calloc((size_t)(3 * m.natm), sizeof(double));
        status |= gdft_dfit_grad(&w->df, job, &m, schwarz, D_d, use_cosx_grad ? NULL : occ_ptrs, nel,
            use_cosx_grad ? 0 : ns, two);
        if (!status && m.natm >= 200 && gdft_fmm_marij_should_use(m.natm, m.xyz_f)) {
            gdft_marij mj = { 0 };
            if (!gdft_fmm_marij_init(&mj, m.natm, m.xyz_f, NULL, 8) && mj.n_far_pairs > 0) {
                const gdft_mark mjm = gdft_arena_mark();
                int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
                double *g_far = gdft_take_zeros((size_t)(3 * m.natm) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++)
                    ao_atm[mu] = m.sh_atm[m.ao_sh[mu]];
                if (!gdft_fmm_marij_grad_apply(&mj, n, ao_atm, NULL, D_d, nthreads, g_far))
                    for (int i = 0; i < 3 * m.natm; i++)
                        two[i] += g_far[i];
                gdft_arena_free(mjm);
            }
            gdft_fmm_marij_free(&mj);
        }
        if (!status && use_cosx_grad) {
            const int reuse_cx = (w->cosx != NULL && w->cosx_grid != NULL);
            gdft_cosx cx_g = { 0 };
            const gdft_grid *cg_u = reuse_cx ? w->cosx_grid : &grid;
            const gdft_cosx *cx_u = reuse_cx ? (const gdft_cosx *)w->cosx : &cx_g;
            const int cx_ok = reuse_cx
                ? 1
                : (gdft_cosx_init(&cx_g, &bl, ci, &m.xc_basis, &cg_u->xc_grid, m.atm, m.natm, m.bas, m.nbas, m.env,
                       m.ao_offs, schwarz, NULL, nthreads, gdft_cosx_pair_tol(job)) == 0);
            if (cx_ok) {
                const gdft_mark cxm = gdft_arena_mark();
                int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
                double *g_cx = gdft_take_zeros((size_t)(3 * m.natm) * sizeof(double));
                for (int64_t mu = 0; mu < n; mu++)
                    ao_atm[mu] = m.sh_atm[m.ao_sh[mu]];
                const int64_t *own_g = cg_u->blks + cg_u->nblk + 1;
                const double *rad_w = cg_u->wts + cg_u->npt;
                const double *inv_d = cg_u->wts + 2 * cg_u->npt;
                const double *adj_g = inv_d + (int64_t)m.natm * (int64_t)m.natm;
                if (!gdft_cosx_grad(cx_u, &bl, ci, &m.xc_basis, &cg_u->xc_grid, m.atm, m.natm, m.bas, m.nbas, m.env,
                        (int)m.env_len, ao_atm, own_g, rad_w, inv_d, adj_g, NULL, w->Ds_f, ns, fs.hyb_x, nthreads, g_cx))
                    for (int i = 0; i < 3 * m.natm; i++)
                        two[i] += g_cx[i];
                gdft_arena_free(cxm);
                if (!reuse_cx) gdft_cosx_free(&cx_g);
            }
        }

        if (w->df_lr.store && fs.hyb_lr != 0.0)
            status |= gdft_dfit_grad_lr(&w->df_lr, job, &m, schwarz, occ_ptrs, nel, ns, fs.hyb_lr, two);
        if (job->chk) {
            double *ref = calloc((size_t)(3 * m.natm), sizeof(double)), worst = 0.0;
            void *state = job->chk->open(&w->tbls, ci, schwarz, fs.is_dft, nthreads);
            job->chk->grad(state, D_d, fs.hyb_x, 1, ref);
            job->chk->close(state);
            for (int i = 0; i < 3 * m.natm; i++)
                worst = fmax(worst, fabs(ref[i] - two[i]));
            res->gradchk_err = worst;
            free(ref);
        }
        for (int i = 0; i < 3 * m.natm; i++)
            grad[i] += two[i];
        free(two);
    } else {
        job->ref->grad(w->ref, D_d, fs.hyb_x, 0, grad); /* restricted only */
    }
    lap_stage(res->stage_ms, GDFT_ST_GRAD2, mark);
    /* XC gradient (with exact Johnson-Gill-Pople owner-atom grid-point motion) */
    if (fs.is_dft && !status) {
        int64_t *fn_atm = malloc((size_t)n * sizeof(int64_t));
        status = !fn_atm;
        if (!status) {
            for (int64_t mu = 0; mu < n; mu++)
                fn_atm[mu] = m.sh_atm[m.ao_sh[mu]];
            const int64_t *own_g = grid.blks + grid.nblk + 1;
            status = gdft_xc_grad_mol(&m.xc_basis, &grid.xc_grid, &fs.xc, &bl, ns, fs.level, m.natm,
                fn_atm, own_g, w->Ds_f, NULL, nel[ns - 1] ? occ_ptrs : NULL, nel, nthreads, grad);
            free(fn_atm);
        }
        /* Becke quadrature weight gradient: sum_i (dw_i / dR_A) * eps_xc_i */
        if (!status && m.natm > 1 && grid.npt > 0) {
            const int64_t np = grid.npt, nn_atm = (int64_t)m.natm * (int64_t)m.natm;
            const int64_t *own = grid.blks + grid.nblk + 1;
            const double *rad_wts = grid.wts + np, *inv_dist = grid.wts + 2 * np, *adj = inv_dist + nn_atm;
            const int nsig = ns == 1 ? 1 : 3;
            double *fields = malloc((size_t)(ns * 5 * np) * sizeof(double));
            double *rho = malloc((size_t)(ns * np) * sizeof(double));
            double *sig = calloc((size_t)(nsig * np), sizeof(double));
            double *tau = calloc((size_t)(ns * np), sizeof(double));
            double *exc = calloc((size_t)np, sizeof(double));
            double *vr = calloc((size_t)(ns * np), sizeof(double));
            double *vs = calloc((size_t)(nsig * np), sizeof(double));
            double *vt = calloc((size_t)(ns * np), sizeof(double));
            status = !fields || !rho || !sig || !tau || !exc || !vr || !vs || !vt
                || gdft_xc_dens(&m.xc_basis, &grid.xc_grid, &bl, ns, fs.level, w->Ds_f, nthreads, fields);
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
                        const double ra = fields[p] > 0.0 ? fields[p] : 0.0;
                        const double rb = fields[5 * np + p] > 0.0 ? fields[5 * np + p] : 0.0;
                        rho[2 * p] = ra, rho[2 * p + 1] = rb;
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
                for (int64_t p = 0; p < np; p++) {
                    const double rtot = ns == 1 ? rho[p] : (rho[2 * p] + rho[2 * p + 1]);
                    exc[p] *= rtot;
                }
                gdft_becke_grad(grid.pts, own, rad_wts, np, m.xyz_f, m.natm, inv_dist, adj, 3, exc, grad, nthreads);
            }
            free(fields), free(rho), free(sig), free(tau), free(exc), free(vr), free(vs), free(vt);
        }
    }

    if (w->solv && !status)
        status = gdft_solv_grad(w->solv, &m, D_f, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRADXC, mark);
    double gmax = 0.0;
    GDFT_SIMD_GCC(omp simd reduction(max : gmax))
    for (int i = 0; i < 3 * m.natm; i++) {
        double ag = fabs(grad[i]);
        if (ag > gmax)
            gmax = ag;
    }
    res->grad_max = gmax;
    if (res->grad)
        memcpy(res->grad, grad, (size_t)(3 * m.natm) * sizeof(double));
    free(grad);
    free(W);
    free(occ_l);
    GDFT_INTERVAL("drv", "gdft_grad_run", run0, *mark);
    return status;
}
