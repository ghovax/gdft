/* Intrinsic reaction coordinate (IRC) path following in mass-weighted Cartesians. */
#include "../priv.h"
#include "gdft_analysis.h"
#include "gdft_linalg.h"
#include "gdft_pg.h"

static const double IRC_DEF_STEP = 0.10;
static const double IRC_GTOL = 5e-4;
enum { IRC_DEF_PTS = 10 };

static void proj_mw(int natm, const double *rigid, int64_t rank, double *v) {
    const int dof = 3 * natm;
    for (int64_t r = 0; r < rank; r++) {
        double dot = 0.0;
        for (int i = 0; i < dof; i++)
            dot += (double)rigid[r * dof + i] * v[i];
        for (int i = 0; i < dof; i++)
            v[i] -= dot * (double)rigid[r * dof + i];
    }
}

int gdft_irc_run(const gdft_job *job, int dir, int maxpoints, double stepsize, gdft_irc_trace trace, void *ctx,
    double *xyz_out, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 0)
        return -1;
    const int maxpts = maxpoints > 0 ? maxpoints : IRC_DEF_PTS;
    const double step = stepsize > 0.0 ? stepsize : IRC_DEF_STEP;
    double *g_user = res->grad;
    gdft_prop *prop = res->prop;
    memset(res, 0, sizeof(*res));
    res->grad = g_user, res->prop = prop;

    const gdft_mark am = gdft_arena_mark();
    double *masses = gdft_take((size_t)natm * sizeof(double));
    double *xyz_f = gdft_take((size_t)dof * sizeof(double));
    double *rigid = gdft_take_zeros((size_t)(6 * dof) * sizeof(double));
    double *sqrt_m = gdft_take((size_t)dof * sizeof(double));
    double *q0 = gdft_take((size_t)dof * sizeof(double));
    double *q = gdft_take((size_t)dof * sizeof(double));
    double *at = gdft_take((size_t)dof * sizeof(double));
    double *grad = gdft_take((size_t)dof * sizeof(double));
    double *g_mw = gdft_take((size_t)dof * sizeof(double));
    double *hess = gdft_take_zeros((size_t)(dof * dof) * sizeof(double));
    double *dipd = gdft_take_zeros((size_t)(3 * dof) * sizeof(double));
    double *evals = gdft_take((size_t)dof * sizeof(double));
    double *ts_vec = gdft_take((size_t)dof * sizeof(double));
    if (!masses || !xyz_f || !rigid || !sqrt_m || !q0 || !q || !at || !grad || !g_mw || !hess || !dipd || !evals || !ts_vec) {
        gdft_arena_free(am);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        masses[a] = gdft_pg_mass(job->z[a]);
        const double sm = sqrt(masses[a] > 0.0 ? (double)masses[a] : 1.0);
        for (int k = 0; k < 3; k++) {
            const int i = 3 * a + k;
            sqrt_m[i] = sm;
            q0[i] = job->xyz[i] * sm;
            xyz_f[i] = (double)job->xyz[i];
        }
    }
    int64_t rank = 0;
    gdft_rigid_modes(job->bl, natm, masses, xyz_f, 1e-6, rigid, &rank);

    gdft_warm warm = { NULL, 0 };
    gdft_freq freq_buf = { .hess = hess, .dipd = dipd };
    gdft_res one = { .grad = grad, .freq = &freq_buf, .prop = prop };
    int status = gdft_job_run(job, GDFT_FREQ, &warm, &one);
    if (!status && one.scf_unconv)
        status = -1;
    if (!status) {
        res->energy = one.energy, res->s2 = one.s2, res->s2a = one.s2a;
        res->nmo = one.nmo, res->s_kept = one.s_kept, res->s_dropped = one.s_dropped;
        res->grad_max = one.grad_max, res->iters += one.iters;
        if (trace) {
            const gdft_irc_pt pt = { 0, 0, 1, one.energy, 0.0, one.grad_max, job->xyz };
            trace(ctx, &pt);
        }
        /* mass-weight Hessian and project rigid modes */
        for (int i = 0; i < dof; i++)
            for (int j = 0; j < dof; j++)
                hess[i * dof + j] /= sqrt_m[i] * sqrt_m[j];
        if (rank > 0) {
            const gdft_mark rm = gdft_arena_mark();
            double *rd = gdft_take((size_t)(rank * dof) * sizeof(double));
            double *ht = gdft_take((size_t)(rank * dof) * sizeof(double));
            if (rd && ht) {
                for (int64_t i = 0; i < rank * dof; i++)
                    rd[i] = (double)rigid[i];
                job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rank, dof, dof, 1.0, rd, dof, hess, dof, 0.0, ht, dof);
                job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dof, dof, rank, -1.0, rd, dof, ht, dof, 1.0, hess, dof);
                job->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, dof, rank, dof, 1.0, hess, dof, rd, dof, 0.0, ht, rank);
                job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dof, dof, rank, -1.0, ht, rank, rd, dof, 1.0, hess, dof);
            }
            gdft_arena_free(rm);
        }
        for (int i = 0; i < dof; i++)
            for (int j = 0; j <= i; j++) {
                const double v = 0.5 * (hess[i * dof + j] + hess[j * dof + i]);
                hess[i * dof + j] = hess[j * dof + i] = v;
            }
        if (gdft_eigh(job->bl, dof, hess, evals))
            status = -1;
        else
            memcpy(ts_vec, hess, (size_t)dof * sizeof(double));
    }

    /* Snapshot TS density so backward branch and curved-valley backtracks reuse the exact local SCF density. */
    double *d_ts = (warm.dens && warm.size > 0) ? malloc((size_t)warm.size * sizeof(double)) : NULL;
    double *d_prev = (warm.dens && warm.size > 0) ? malloc((size_t)warm.size * sizeof(double)) : NULL;
    if (d_ts)
        memcpy(d_ts, warm.dens, (size_t)warm.size * sizeof(double));
    const int dirs[2] = { 1, -1 };
    int tot_pts = 0;
    for (int di = 0; di < 2 && !status; di++) {
        const int d = dirs[di];
        if ((dir > 0 && d < 0) || (dir < 0 && d > 0))
            continue;
        if (d_ts && warm.dens)
            memcpy(warm.dens, d_ts, (size_t)warm.size * sizeof(double));
        if (d_prev && d_ts)
            memcpy(d_prev, d_ts, (size_t)warm.size * sizeof(double));
        const gdft_mark pm = gdft_arena_mark();
        double *q_prev = gdft_take((size_t)dof * sizeof(double));
        double *g_prev = gdft_take_zeros((size_t)dof * sizeof(double));
        if (!q_prev || !g_prev) {
            gdft_arena_free(pm);
            status = -1;
            break;
        }
        memcpy(q_prev, q0, (size_t)dof * sizeof(double));
        for (int i = 0; i < dof; i++)
            q[i] = q0[i] + (double)d * step * ts_vec[i];
        double e_prev = res->energy, cur_step = step, arc = 0.0;
        int has_prev = 0;
        for (int p = 1; p <= maxpts && !status; p++) {
            for (int i = 0; i < dof; i++) {
                at[i] = q[i] / sqrt_m[i];
                xyz_f[i] = (double)at[i];
            }
            gdft_job pt_job = *job;
            pt_job.xyz = at;
            gdft_res pt_res = { .grad = grad, .prop = prop };
            status = gdft_job_run(&pt_job, GDFT_FORCE, &warm, &pt_res);
            if (status || pt_res.scf_unconv) {
                status = -1;
                break;
            }
            res->iters += pt_res.iters;
            if (p > 1 && pt_res.energy > e_prev + 1e-5 && cur_step > 0.05 * step) {
                /* Backtrack and halve step on curved-valley overshoot, restoring previous accepted density */
                if (d_prev && warm.dens)
                    memcpy(warm.dens, d_prev, (size_t)warm.size * sizeof(double));
                cur_step *= 0.5;
                for (int i = 0; i < dof; i++)
                    q[i] = q_prev[i] - cur_step * g_prev[i];
                p--;
                continue;
            }
            if (d_prev && warm.dens)
                memcpy(d_prev, warm.dens, (size_t)warm.size * sizeof(double));
            arc += cur_step;
            res->energy = pt_res.energy, res->grad_max = pt_res.grad_max;
            tot_pts++;
            if (trace) {
                const gdft_irc_pt pt = { p, d, d > 0 ? 1 : 2, pt_res.energy, (double)d * arc, pt_res.grad_max, at };
                trace(ctx, &pt);
            }
            gdft_rigid_modes(job->bl, natm, masses, xyz_f, 1e-6, rigid, &rank);
            for (int i = 0; i < dof; i++)
                g_mw[i] = grad[i] / sqrt_m[i];
            proj_mw(natm, rigid, rank, g_mw);
            double gnorm = 0.0;
            for (int i = 0; i < dof; i++)
                gnorm += g_mw[i] * g_mw[i];
            gnorm = sqrt(gnorm);
            if (gnorm < IRC_GTOL || (p > 1 && pt_res.energy > e_prev + 1e-5))
                break;
            /* Bisector damping when gradient flips across valley wall (g . g_prev < 0) */
            double gdot = 0.0, dir_n = 0.0;
            for (int i = 0; i < dof; i++)
                g_mw[i] /= gnorm, gdot += g_mw[i] * g_prev[i];
            if (has_prev && gdot < 0.0) {
                for (int i = 0; i < dof; i++) {
                    g_mw[i] += 0.5 * g_prev[i];
                    dir_n += g_mw[i] * g_mw[i];
                }
                dir_n = sqrt(dir_n);
                if (dir_n > 1e-12)
                    for (int i = 0; i < dof; i++)
                        g_mw[i] /= dir_n;
            }
            if (has_prev && gdot > 0.85 && cur_step < step) {
                cur_step *= 1.25;
                if (cur_step > step)
                    cur_step = step;
            }
            memcpy(q_prev, q, (size_t)dof * sizeof(double));
            memcpy(g_prev, g_mw, (size_t)dof * sizeof(double));
            has_prev = 1;
            e_prev = pt_res.energy;
            for (int i = 0; i < dof; i++)
                q[i] -= cur_step * g_mw[i];
        }
        gdft_arena_free(pm);
    }
    if (!status) {
        if (xyz_out)
            memcpy(xyz_out, at, (size_t)dof * sizeof(double));
        if (g_user)
            memcpy(g_user, grad, (size_t)dof * sizeof(double));
        res->steps = tot_pts;
        res->converged = 1;
    }
    free(d_ts), free(d_prev), free(warm.dens);
    gdft_arena_free(am);
    return status;
}
