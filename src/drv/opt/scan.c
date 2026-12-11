#include "../../../include/gdft/gdft_api.h"
/* Rigid and relaxed (ModRedundant) potential energy surface scans. */
#include "../priv.h"
#include "gdft_arena.h"

#include "gdft/gdft_gic.h"

/* value (and Cartesian gradient into g when not null) of mods[idx] at x */
static double eval_ic(const double *x, const gdft_mod *mods, int nmods, int idx, double *g, int dof, int natm) {
    const gdft_mod *m = &mods[idx];
    if (m->kind == 'B' || m->kind == 'A' || m->kind == 'D' || m->kind == 'L')
        return gdft_gic_prim(m->kind, m->atm, x, natm, g);
    if (m->kind == 'X')
        return gdft_mex_eval(m->x, m->nx, x, natm, mods, nmods, idx, g);
    if (g)
        memset(g, 0, (size_t)dof * sizeof(double));
    return NAN;
}

/* move x so that mods[idx] takes the value target; expression coordinates follow their own gradient */
static void shift_ic(double *x, const gdft_mod *mods, int nmods, int idx, double target, double *tmp, int dof,
    int natm) {
    const gdft_mod *m = &mods[idx];
    if (m->kind == 'B') {
        const int a = m->atm[0], b = m->atm[1];
        double u[3];
        for (int k = 0; k < 3; k++)
            u[k] = x[3 * b + k] - x[3 * a + k];
        const double r = sqrt(dot3(u, u));
        if (r > 1e-12)
            for (int k = 0; k < 3; k++)
                x[3 * b + k] = x[3 * a + k] + target * (u[k] / r);
    } else if (m->kind == 'A' || m->kind == 'L') {
        const int a = m->atm[0], b = m->atm[1], c = m->atm[2];
        double u[3], v[3], ax[3];
        for (int k = 0; k < 3; k++)
            u[k] = x[3 * a + k] - x[3 * b + k], v[k] = x[3 * c + k] - x[3 * b + k];
        const double ru = sqrt(dot3(u, u)), rv = sqrt(dot3(v, v));
        if (ru < 1e-12 || rv < 1e-12)
            return;
        double uu[3] = { u[0] / ru, u[1] / ru, u[2] / ru };
        cross3(uu, v, ax);
        const double rax = sqrt(dot3(ax, ax));
        double w[3];
        if (rax > 1e-12) {
            double kax[3] = { ax[0] / rax, ax[1] / rax, ax[2] / rax };
            cross3(kax, uu, w);
        } else {
            w[0] = 0.0;
            w[1] = 1.0;
            w[2] = 0.0;
        }
        const double ct = cos(target), st = sin(target);
        for (int k = 0; k < 3; k++)
            x[3 * c + k] = x[3 * b + k] + rv * (ct * uu[k] + st * w[k]);
    } else if (m->kind == 'D') {
        const double cur = gdft_gic_prim('D', m->atm, x, natm, NULL);
        const double dphi = target - cur;
        const int b = m->atm[1], c = m->atm[2], d = m->atm[3];
        double axis[3], pp[3], cprod[3];
        for (int k = 0; k < 3; k++)
            axis[k] = x[3 * c + k] - x[3 * b + k], pp[k] = x[3 * d + k] - x[3 * c + k];
        const double rax = sqrt(dot3(axis, axis));
        if (rax < 1e-12)
            return;
        for (int k = 0; k < 3; k++)
            axis[k] /= rax;
        cross3(axis, pp, cprod);
        const double ct = cos(dphi), st = sin(dphi), dp = dot3(axis, pp);
        for (int k = 0; k < 3; k++)
            x[3 * d + k] = x[3 * c + k] + pp[k] * ct + cprod[k] * st + axis[k] * dp * (1.0 - ct);
    } else if (m->kind == 'X') {
        if (!tmp)
            return;
        const double qv = gdft_mex_eval(m->x, m->nx, x, natm, mods, nmods, idx, tmp);
        if (!isfinite(qv))
            return;
        double n2 = 0.0;
        for (int i = 0; i < dof; i++)
            n2 += tmp[i] * tmp[i];
        if (!(n2 > 0.0) || !isfinite(n2))
            return;
        const double s = (target - qv) / n2;
        if (!isfinite(s))
            return;
        for (int i = 0; i < dof; i++)
            x[i] += s * tmp[i];
    }
}

int gdft_scan_run(const gdft_job *job, double *coords_out, double *e_out, double *xyz_out, gdft_res *res) {
    const gdft_mark _am = gdft_arena_mark();
    if (!job || job->natm <= 0 || job->nmods <= 0 || !job->mods)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int npts = job->mods[0].nsteps + 1;
    double *x = gdft_take((size_t)dof * sizeof(double));
    double *g = gdft_take((size_t)dof * sizeof(double));
    double *gic = gdft_take((size_t)dof * sizeof(double));
    double *targets = gdft_take((size_t)job->nmods * sizeof(double));
    if (!x || !g || !gic || !targets) {
        { gdft_arena_free(_am); return -1; }
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    for (int m = 0; m < job->nmods; m++) {
        targets[m] = eval_ic(x, job->mods, job->nmods, m, NULL, dof, natm);
        if (!isfinite(targets[m])) {
            { gdft_arena_free(_am); return -1; }
        }
    }
    const double q0 = targets[0];
    gdft_scf_state scf_st = { 0 };

    double *hinv = NULL, *gp = NULL, *xp = NULL;
    if (job->scan_mode == 2) {
        hinv = gdft_take_zeros(((size_t)(dof * dof)) * sizeof(double));
        gp = gdft_take_zeros(((size_t)dof) * sizeof(double));
        xp = gdft_take_zeros(((size_t)dof) * sizeof(double));
    }

    int status = 0;
    if (job->scan_mode == 1 && npts > 1) {
        double *x_all = gdft_take_zeros(((size_t)npts * (size_t)dof + 1) * sizeof(double));
        gdft_job *j_all = gdft_take_zeros(((size_t)npts + 1) * sizeof(gdft_job));
        gdft_res *r_all = gdft_take_zeros(((size_t)npts + 1) * sizeof(gdft_res));
        if (!x_all || !j_all || !r_all) {
            status = -1;
        } else {
            for (int step = 0; step < npts; step++) {
                const double q_tgt = q0 + (double)step * job->mods[0].step;
                shift_ic(x, job->mods, job->nmods, 0, q_tgt, gic, dof, natm);
                memcpy(x_all + (size_t)step * (size_t)dof, x, (size_t)dof * sizeof(double));
                coords_out[step] = eval_ic(x, job->mods, job->nmods, 0, NULL, dof, natm);
                if (!isfinite(coords_out[step])) {
                    status = -1;
                    break;
                }
                j_all[step] = *job;
                j_all[step].xyz = x_all + (size_t)step * (size_t)dof;
            }
            int all_conv = 1;
            if (!status) {
                const int tot_thr = job->nthreads > 0 ? job->nthreads : 1;
                if (gdft_api_batch_run(j_all, npts, GDFT_SP, tot_thr, r_all) != GDFT_OK)
                    status = -1;
                for (int step = 0; !status && step < npts; step++) {
                    e_out[step] = r_all[step].energy;
                    res->energy = r_all[step].energy;
                    res->iters += r_all[step].iters;
                    if (r_all[step].scf_unconv)
                        all_conv = 0;
                }
            }
            if (!all_conv)
                res->scf_unconv = 1;
            if (xyz_out)
                memcpy(xyz_out, x, (size_t)dof * sizeof(double));
            res->steps = npts;
            res->converged = (status == 0 && all_conv);
            free(scf_st.dm);
            { gdft_arena_free(_am); return status; }
        }
        if (xyz_out)
            memcpy(xyz_out, x, (size_t)dof * sizeof(double));
        res->steps = npts;
        res->converged = 0;
        free(scf_st.dm);
        { gdft_arena_free(_am); return status; }
    }
    int all_conv = 1;
    for (int step = 0; step < npts; step++) {
        const double q_tgt = q0 + (double)step * job->mods[0].step;
        targets[0] = q_tgt;
        shift_ic(x, job->mods, job->nmods, 0, q_tgt, gic, dof, natm);
        if (job->scan_mode == 1) {
            gdft_job pt = *job;
            pt.xyz = x;
            gdft_res one = { .states = res->states, .state_cap = res->state_cap, .prop = res->prop };
            if (gdft_job_run(&pt, GDFT_SP, &scf_st, &one) != 0 || one.scf_unconv) {
                if (one.scf_unconv)
                    res->scf_unconv = 1;
                all_conv = 0;
                status = -1;
                break;
            }
            coords_out[step] = eval_ic(x, job->mods, job->nmods, 0, NULL, dof, natm);
            if (!isfinite(coords_out[step])) {
                status = -1;
                break;
            }
            e_out[step] = one.energy;
            res->energy = one.energy;
            res->iters += one.iters;
        } else {
            /* Relaxed scan: exact KKT projected tangent-space BFGS on the constraint manifold q_m(x) = target_m */
            const int nm = job->nmods;
            double *u_basis = gdft_take((size_t)(nm * dof) * sizeof(double));
            double *x_best = gdft_take((size_t)dof * sizeof(double));
            double *g_best = gdft_take((size_t)dof * sizeof(double));
            if (!u_basis || !x_best || !g_best) {
                status = -1;
                break;
            }
            for (int i = 0; i < dof * dof; i++)
                hinv[i] = 0.0;
            for (int i = 0; i < dof; i++)
                hinv[i * dof + i] = 0.5;
            double e_true = 0.0, e_best = 1e300;
            int reset_h = 1;
            const int scan_maxit = job->scan_maxit > 0 ? job->scan_maxit : 32;
            const double scan_gtol = job->scan_gtol > 0.0 ? job->scan_gtol : 5e-4;
            int pt_conv = 0;
            for (int it = 0; it < scan_maxit; it++) {
                /* Enforce exact constraint manifold before every energy/gradient evaluation */
                for (int proj_it = 0; proj_it < 4; proj_it++)
                    for (int m = 0; m < nm; m++)
                        shift_ic(x, job->mods, nm, m, targets[m], gic, dof, natm);
                gdft_job pt = *job;
                pt.xyz = x;
                gdft_res one = { .grad = g, .states = res->states, .state_cap = res->state_cap, .prop = res->prop };
                if (gdft_job_run(&pt, GDFT_FORCE, &scf_st, &one) != 0 || one.scf_unconv) {
                    if (one.scf_unconv)
                        res->scf_unconv = 1;
                    status = -1;
                    break;
                }
                e_true = one.energy;
                res->iters += one.iters;
                /* Backtrack if step increased energy */
                if (it > 0 && e_true > e_best + 1e-6) {
                    for (int i = 0; i < dof; i++)
                        x[i] = 0.5 * (x_best[i] + x[i]);
                    for (int i = 0; i < dof * dof; i++)
                        hinv[i] = 0.0;
                    for (int i = 0; i < dof; i++)
                        hinv[i * dof + i] = 0.25;
                    reset_h = 1;
                    continue;
                }
                /* Build orthonormal constraint normal basis {u_k} via modified Gram-Schmidt */
                int n_orth = 0;
                for (int m = 0; m < nm; m++) {
                    const double qv = eval_ic(x, job->mods, nm, m, gic, dof, natm);
                    if (!isfinite(qv)) {
                        status = -1;
                        break;
                    }
                    for (int k = 0; k < n_orth; k++) {
                        const double *uk = u_basis + (size_t)k * (size_t)dof;
                        double dp = 0.0;
                        for (int i = 0; i < dof; i++)
                            dp += gic[i] * uk[i];
                        for (int i = 0; i < dof; i++)
                            gic[i] -= dp * uk[i];
                    }
                    double nrm2 = 0.0;
                    for (int i = 0; i < dof; i++)
                        nrm2 += gic[i] * gic[i];
                    if (nrm2 > 1e-16) {
                        const double inv = 1.0 / sqrt(nrm2);
                        double *uk = u_basis + (size_t)n_orth * (size_t)dof;
                        for (int i = 0; i < dof; i++)
                            uk[i] = gic[i] * inv;
                        n_orth++;
                    }
                }
                if (status)
                    break;
                /* Project gradient onto constraint tangent space: g_tan = g - sum_k (g . u_k) u_k */
                for (int k = 0; k < n_orth; k++) {
                    const double *uk = u_basis + (size_t)k * (size_t)dof;
                    double dp = 0.0;
                    for (int i = 0; i < dof; i++)
                        dp += g[i] * uk[i];
                    for (int i = 0; i < dof; i++)
                        g[i] -= dp * uk[i];
                }
                e_best = e_true;
                memcpy(x_best, x, (size_t)dof * sizeof(double));
                memcpy(g_best, g, (size_t)dof * sizeof(double));
                double gmax = 0.0;
                for (int i = 0; i < dof; i++)
                    if (fabs(g[i]) > gmax)
                        gmax = fabs(g[i]);
                if (gmax < scan_gtol) {
                    pt_conv = 1;
                    break;
                }
                gdft_bfgs_step(dof, reset_h, x, xp, g, gp, hinv, 0.15);
                reset_h = 0;
            }
            if (!pt_conv)
                all_conv = 0;
            if (status)
                break;
            if (e_best < e_true) {
                memcpy(x, x_best, (size_t)dof * sizeof(double));
                e_true = e_best;
            }
            coords_out[step] = eval_ic(x, job->mods, job->nmods, 0, NULL, dof, natm);
            if (!isfinite(coords_out[step])) {
                status = -1;
                break;
            }
            e_out[step] = e_true;
            res->energy = e_true;
        }
    }
    if (xyz_out)
        memcpy(xyz_out, x, (size_t)dof * sizeof(double));
    res->steps = npts;
    res->converged = (status == 0 && all_conv);
    free(scf_st.dm);
    { gdft_arena_free(_am); return status; }
}
