/* Intrinsic reaction coordinate (IRC) path following via Hratchian-Schlegel HPC (LQA + DWI + Bulirsch-Stoer). */
#include "../priv.h"
#include "gdft/gdft_arena.h"
#include "gdft_analysis.h"
#include "gdft_linalg.h"
#include "gdft_pg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double IRC_DEF_STEP = 0.10;
static const double IRC_GTOL = 5e-4;
enum { IRC_DEF_PTS = 10,
    HPC_LQA_SUB = 32,
    HPC_BS_LEVELS = 4 };

static void proj_mw(int natm, const double *rigid, int64_t rank, double *v) {
    const int dof = 3 * natm;
    for (int64_t r = 0; r < rank; r++) {
        double dot = 0.0;
        for (int i = 0; i < dof; i++)
            dot += rigid[r * dof + i] * v[i];
        for (int i = 0; i < dof; i++)
            v[i] -= dot * rigid[r * dof + i];
    }
}

static double vec_norm(const double *v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += v[i] * v[i];
    return sqrt(s);
}

/* Bofill update of mass-weighted Hessian H (dof, dof) from dq and dg. */
static void hpc_bofill(int dof, double *H, const double *dq, const double *dg) {
    const gdft_mark am = gdft_arena_mark();
    double *hs = gdft_take_zeros((size_t)dof * sizeof(double));
    double *j = gdft_take((size_t)dof * sizeof(double));
    if (!hs || !j) {
        gdft_arena_free(am);
        return;
    }
    double ss = 0.0, jj = 0.0, js = 0.0;
    for (int r = 0; r < dof; r++) {
        double sum = 0.0;
        const double *hr = H + (size_t)r * (size_t)dof;
        for (int c = 0; c < dof; c++)
            sum += hr[c] * dq[c];
        hs[r] = sum;
        j[r] = dg[r] - sum;
        ss += dq[r] * dq[r];
        jj += j[r] * j[r];
        js += j[r] * dq[r];
    }
    if (ss > 1e-12 && jj > 1e-12) {
        double phi_sr1 = (js * js) / (jj * ss);
        if (phi_sr1 > 1.0)
            phi_sr1 = 1.0;
        const double phi_psb = 1.0 - phi_sr1;
        const double inv_js = fabs(js) > 1e-12 ? phi_sr1 / js : 0.0;
        const double c_psb = phi_psb / ss, c_ss = phi_psb * js / (ss * ss);
        for (int r = 0; r < dof; r++) {
            double *hr = H + (size_t)r * (size_t)dof;
            const double jr = j[r], sr = dq[r];
            for (int c = 0; c < dof; c++)
                hr[c] += inv_js * jr * j[c] + c_psb * (jr * dq[c] + sr * j[c]) - c_ss * sr * dq[c];
        }
    }
    gdft_arena_free(am);
}

/* Evaluate normalized steepest-descent direction -g_LQA / ||g_LQA|| on local quadratic surface at q. */
static void lqa_dir(int dof, const double *q0, const double *g0, const double *H0, const double *q, double *dir) {
    for (int r = 0; r < dof; r++) {
        double g = g0[r];
        const double *hr = H0 + (size_t)r * (size_t)dof;
        for (int c = 0; c < dof; c++)
            g += hr[c] * (q[c] - q0[c]);
        dir[r] = -g;
    }
    const double nrm = vec_norm(dir, dof);
    if (nrm > 1e-14)
        for (int i = 0; i < dof; i++)
            dir[i] /= nrm;
    else
        memset(dir, 0, (size_t)dof * sizeof(double));
}

/* RK4 predictor on the local quadratic surface (LQA) for arc length ds. */
static void hpc_lqa_predict(int dof, const double *q0, const double *g0, const double *H0, double ds, double *q_out) {
    const gdft_mark am = gdft_arena_mark();
    double *k1 = gdft_take((size_t)dof * sizeof(double));
    double *k2 = gdft_take((size_t)dof * sizeof(double));
    double *k3 = gdft_take((size_t)dof * sizeof(double));
    double *k4 = gdft_take((size_t)dof * sizeof(double));
    double *qt = gdft_take((size_t)dof * sizeof(double));
    memcpy(q_out, q0, (size_t)dof * sizeof(double));
    if (!k1 || !k2 || !k3 || !k4 || !qt) {
        gdft_arena_free(am);
        return;
    }
    const double h = ds / (double)HPC_LQA_SUB;
    for (int s = 0; s < HPC_LQA_SUB; s++) {
        lqa_dir(dof, q0, g0, H0, q_out, k1);
        for (int i = 0; i < dof; i++)
            qt[i] = q_out[i] + 0.5 * h * k1[i];
        lqa_dir(dof, q0, g0, H0, qt, k2);
        for (int i = 0; i < dof; i++)
            qt[i] = q_out[i] + 0.5 * h * k2[i];
        lqa_dir(dof, q0, g0, H0, qt, k3);
        for (int i = 0; i < dof; i++)
            qt[i] = q_out[i] + h * k3[i];
        lqa_dir(dof, q0, g0, H0, qt, k4);
        for (int i = 0; i < dof; i++)
            q_out[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    gdft_arena_free(am);
}

typedef struct {
    int dof;
    double e1, e2;
    const double *q1, *g1, *H1;
    const double *q2, *g2, *H2;
} dwi_ctx_t;

/* Hratchian-Schlegel Distance-Weighted Interpolant (DWI) normalized steepest-descent direction at q. */
static void dwi_dir(const dwi_ctx_t *ctx, const double *q, double *dir) {
    const int dof = ctx->dof;
    double d1_2 = 0.0, d2_2 = 0.0;
    for (int i = 0; i < dof; i++) {
        const double a = q[i] - ctx->q1[i], b = q[i] - ctx->q2[i];
        d1_2 += a * a, d2_2 += b * b;
    }
    const double denom = d1_2 + d2_2;
    if (d1_2 < 1e-20) {
        lqa_dir(dof, ctx->q1, ctx->g1, ctx->H1, q, dir);
        return;
    }
    if (d2_2 < 1e-20) {
        lqa_dir(dof, ctx->q2, ctx->g2, ctx->H2, q, dir);
        return;
    }
    const double w1 = d2_2 / denom, w2 = d1_2 / denom;
    double t1 = ctx->e1, t2 = ctx->e2;
    const gdft_mark am = gdft_arena_mark();
    double *gt1 = gdft_take((size_t)dof * sizeof(double));
    double *gt2 = gdft_take((size_t)dof * sizeof(double));
    for (int r = 0; r < dof; r++) {
        double h1dq = 0.0, h2dq = 0.0;
        const double *h1r = ctx->H1 + (size_t)r * (size_t)dof;
        const double *h2r = ctx->H2 + (size_t)r * (size_t)dof;
        for (int c = 0; c < dof; c++) {
            h1dq += h1r[c] * (q[c] - ctx->q1[c]);
            h2dq += h2r[c] * (q[c] - ctx->q2[c]);
        }
        const double dq1 = q[r] - ctx->q1[r], dq2 = q[r] - ctx->q2[r];
        t1 += ctx->g1[r] * dq1 + 0.5 * dq1 * h1dq;
        t2 += ctx->g2[r] * dq2 + 0.5 * dq2 * h2dq;
        gt1[r] = ctx->g1[r] + h1dq;
        gt2[r] = ctx->g2[r] + h2dq;
    }
    const double inv_den2 = 2.0 / (denom * denom);
    for (int i = 0; i < dof; i++) {
        const double dq1 = q[i] - ctx->q1[i], dq2 = q[i] - ctx->q2[i];
        const double dw1 = (dq2 * d1_2 - dq1 * d2_2) * inv_den2;
        const double g_dwi = w1 * gt1[i] + w2 * gt2[i] + dw1 * (t1 - t2);
        dir[i] = -g_dwi;
    }
    gdft_arena_free(am);
    const double nrm = vec_norm(dir, dof);
    if (nrm > 1e-14)
        for (int i = 0; i < dof; i++)
            dir[i] /= nrm;
    else
        memset(dir, 0, (size_t)dof * sizeof(double));
}

/* Modified Bulirsch-Stoer (Gragg modified midpoint + Neville Richardson extrapolation) corrector on DWI surface. */
static void hpc_dwi_correct(const dwi_ctx_t *ctx, double ds, double *q_corr) {
    static const int NSUB[HPC_BS_LEVELS] = { 4, 8, 12, 16 };
    const int dof = ctx->dof;
    const gdft_mark am = gdft_arena_mark();
    double *tab = gdft_take((size_t)(HPC_BS_LEVELS * dof) * sizeof(double));
    double *z0 = gdft_take((size_t)dof * sizeof(double));
    double *z1 = gdft_take((size_t)dof * sizeof(double));
    double *z2 = gdft_take((size_t)dof * sizeof(double));
    double *f = gdft_take((size_t)dof * sizeof(double));
    if (!tab || !z0 || !z1 || !z2 || !f) {
        memcpy(q_corr, ctx->q2, (size_t)dof * sizeof(double));
        gdft_arena_free(am);
        return;
    }
    double h2[HPC_BS_LEVELS];
    for (int lv = 0; lv < HPC_BS_LEVELS; lv++) {
        const int n = NSUB[lv];
        const double h = ds / (double)n;
        h2[lv] = h * h;
        memcpy(z0, ctx->q1, (size_t)dof * sizeof(double));
        dwi_dir(ctx, z0, f);
        for (int i = 0; i < dof; i++)
            z1[i] = z0[i] + h * f[i];
        for (int k = 1; k < n; k++) {
            dwi_dir(ctx, z1, f);
            for (int i = 0; i < dof; i++)
                z2[i] = z0[i] + 2.0 * h * f[i];
            memcpy(z0, z1, (size_t)dof * sizeof(double));
            memcpy(z1, z2, (size_t)dof * sizeof(double));
        }
        dwi_dir(ctx, z1, f);
        double *row = tab + (size_t)lv * (size_t)dof;
        for (int i = 0; i < dof; i++)
            row[i] = 0.5 * (z1[i] + z0[i] + h * f[i]);
        /* Neville polynomial extrapolation in h^2 -> 0 */
        for (int j = lv - 1; j >= 0; j--) {
            const double fac = h2[lv] / (h2[j] - h2[lv]);
            double *rj = tab + (size_t)j * (size_t)dof;
            const double *rj1 = tab + (size_t)(j + 1) * (size_t)dof;
            for (int i = 0; i < dof; i++)
                rj[i] = rj1[i] + fac * (rj1[i] - rj[i]);
        }
    }
    memcpy(q_corr, tab, (size_t)dof * sizeof(double));
    gdft_arena_free(am);
}

static int irc_ts_mode(const gdft_job *job, int natm, int dof, const double *sqrt_m, const double *rigid, int64_t rank,
    gdft_irc_trace trace, void *ctx, gdft_scf_state *scf_st, gdft_prop *prop, double *grad, double *hess, double *h_ts,
    double *dipd, double *evals, double *ts_vec, gdft_res *res) {
    gdft_freq freq_buf = { .hess = hess, .dipd = dipd };
    gdft_res one = { .grad = grad, .freq = &freq_buf, .prop = prop };
    int status = gdft_job_run(job, GDFT_FREQ, scf_st, &one);
    if (!status && one.scf_unconv)
        status = -1;
    if (status)
        return status;
    res->energy = one.energy, res->s2 = one.s2, res->s2a = one.s2a;
    res->nmo = one.nmo, res->s_kept = one.s_kept, res->s_dropped = one.s_dropped;
    res->grad_max = one.grad_max, res->iters += one.iters;
    if (trace) {
        const gdft_irc_pt pt = { 0, 0, 1, one.energy, 0.0, one.grad_max, job->xyz };
        trace(ctx, &pt);
    }
    for (int i = 0; i < dof; i++)
        for (int j = 0; j < dof; j++)
            hess[i * dof + j] /= sqrt_m[i] * sqrt_m[j];
    if (rank > 0) {
        const gdft_mark rm = gdft_arena_mark();
        double *ht = gdft_take((size_t)(rank * dof) * sizeof(double));
        if (ht) {
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rank, dof, dof, 1.0, rigid, dof, hess, dof, 0.0, ht, dof);
            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dof, dof, rank, -1.0, rigid, dof, ht, dof, 1.0, hess, dof);
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, dof, rank, dof, 1.0, hess, dof, rigid, dof, 0.0, ht, rank);
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dof, dof, rank, -1.0, ht, rank, rigid, dof, 1.0, hess, dof);
        }
        gdft_arena_free(rm);
    }
    gdft_symz(dof, hess, 0.5, 1.0, 0, hess, 1);
    memcpy(h_ts, hess, (size_t)(dof * dof) * sizeof(double));
    if (gdft_eigh(job->bl, dof, hess, evals))
        return -1;
    for (int k = 0; k < dof; k++) {
        for (int i = 0; i < dof; i++)
            ts_vec[i] = hess[(size_t)k * (size_t)dof + (size_t)i];
        proj_mw(natm, rigid, rank, ts_vec);
        const double nrm = vec_norm(ts_vec, dof);
        if (nrm > 1e-6) {
            for (int i = 0; i < dof; i++)
                ts_vec[i] /= nrm;
            return 0;
        }
    }
    return -1;
}

int gdft_irc_run(const gdft_job *job, int dir, int maxpoints, double stepsize, gdft_irc_trace trace, void *ctx,
    double *xyz_out, gdft_res *res) {
    const gdft_mark _am = gdft_arena_mark();
    GDFT_SPAN_FN("drv");
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 0)
        { gdft_arena_free(_am); return -1; }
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
    double *h_ts = gdft_take_zeros((size_t)(dof * dof) * sizeof(double));
    double *dipd = gdft_take_zeros((size_t)(3 * dof) * sizeof(double));
    double *evals = gdft_take((size_t)dof * sizeof(double));
    double *ts_vec = gdft_take((size_t)dof * sizeof(double));
    if (!masses || !xyz_f || !rigid || !sqrt_m || !q0 || !q || !at || !grad || !g_mw || !hess || !h_ts || !dipd || !evals || !ts_vec) {
        gdft_arena_free(am);
        { gdft_arena_free(_am); return -1; }
    }
    for (int a = 0; a < natm; a++) {
        masses[a] = gdft_pg_mass(job->z[a]);
        const double sm = sqrt(masses[a] > 0.0 ? masses[a] : 1.0);
        for (int k = 0; k < 3; k++) {
            const int i = 3 * a + k;
            sqrt_m[i] = sm;
            q0[i] = job->xyz[i] * sm;
            xyz_f[i] = job->xyz[i];
        }
    }
    int64_t rank = 0;
    gdft_rigid_modes(job->bl, natm, masses, xyz_f, 1e-6, rigid, &rank);

    gdft_scf_state scf_st = { 0 };
    int status = irc_ts_mode(job, natm, dof, sqrt_m, rigid, rank, trace, ctx, &scf_st, prop,
        grad, hess, h_ts, dipd, evals, ts_vec, res);

    double *d_ts = NULL, *d_prev = NULL;
    if (!status && scf_st.dm && scf_st.size > 0) {
        d_ts = gdft_take((size_t)scf_st.size * sizeof(double));
        d_prev = gdft_take((size_t)scf_st.size * sizeof(double));
        if (d_ts)
            memcpy(d_ts, scf_st.dm, (size_t)scf_st.size * sizeof(double));
    }
    const double e_ts = res->energy;
    int tot_pts = 0, ran_dir = 0, all_conv = 1;
    const int dirs[2] = { 1, -1 };
    for (int di = 0; di < 2 && !status; di++) {
        const int d = dirs[di];
        if ((dir > 0 && d < 0) || (dir < 0 && d > 0))
            continue;
        ran_dir = 1;
        int dir_conv = 0;
        if (d_ts && scf_st.dm)
            memcpy(scf_st.dm, d_ts, (size_t)scf_st.size * sizeof(double));
        if (d_prev && d_ts)
            memcpy(d_prev, d_ts, (size_t)scf_st.size * sizeof(double));
        const gdft_mark pm = gdft_arena_mark();
        double *q_prev = gdft_take((size_t)dof * sizeof(double));
        double *g_prev = gdft_take_zeros((size_t)dof * sizeof(double));
        double *q_corr = gdft_take((size_t)dof * sizeof(double));
        double *dq = gdft_take((size_t)dof * sizeof(double));
        double *dg = gdft_take((size_t)dof * sizeof(double));
        double *H_prev = gdft_take((size_t)(dof * dof) * sizeof(double));
        double *H_cur = gdft_take((size_t)(dof * dof) * sizeof(double));
        if (!q_prev || !g_prev || !q_corr || !dq || !dg || !H_prev || !H_cur) {
            gdft_arena_free(pm);
            status = -1;
            break;
        }
        memcpy(q_prev, q0, (size_t)dof * sizeof(double));
        memcpy(H_prev, h_ts, (size_t)(dof * dof) * sizeof(double));
        memcpy(H_cur, h_ts, (size_t)(dof * dof) * sizeof(double));
        for (int i = 0; i < dof; i++)
            q[i] = q0[i] + (double)d * step * ts_vec[i];
        double e_prev = e_ts, cur_step = step, arc = 0.0;
        int has_prev = 0;
        for (int p = 1; p <= maxpts && !status; p++) {
            for (int i = 0; i < dof; i++) {
                at[i] = q[i] / sqrt_m[i];
                xyz_f[i] = at[i];
            }
            gdft_job pt_job = *job;
            pt_job.xyz = at;
            gdft_res pt_res = { .grad = grad, .prop = prop };
            status = gdft_job_run(&pt_job, GDFT_FORCE, &scf_st, &pt_res);
            if (status || pt_res.scf_unconv) {
                status = -1;
                break;
            }
            res->iters += pt_res.iters;
            if (p > 1 && pt_res.energy > e_prev + 1e-5 && cur_step > 0.05 * step) {
                /* Backtrack and halve step on overshoot, restoring previous accepted density */
                if (d_prev && scf_st.dm)
                    memcpy(scf_st.dm, d_prev, (size_t)scf_st.size * sizeof(double));
                cur_step *= 0.5;
                hpc_lqa_predict(dof, q_prev, g_prev, H_prev, cur_step, q);
                p--;
                continue;
            }
            if (d_prev && scf_st.dm)
                memcpy(d_prev, scf_st.dm, (size_t)scf_st.size * sizeof(double));
            gdft_rigid_modes(job->bl, natm, masses, xyz_f, 1e-6, rigid, &rank);
            for (int i = 0; i < dof; i++)
                g_mw[i] = grad[i] / sqrt_m[i];
            proj_mw(natm, rigid, rank, g_mw);
            const double gnorm = vec_norm(g_mw, dof);

            /* Update mass-weighted Hessian via Bofill and apply HPC DWI Bulirsch-Stoer corrector. */
            if (has_prev) {
                for (int i = 0; i < dof; i++) {
                    dq[i] = q[i] - q_prev[i];
                    dg[i] = g_mw[i] - g_prev[i];
                }
                memcpy(H_cur, H_prev, (size_t)(dof * dof) * sizeof(double));
                hpc_bofill(dof, H_cur, dq, dg);
                const dwi_ctx_t dwi = { dof, e_prev, pt_res.energy, q_prev, g_prev, H_prev, q, g_mw, H_cur };
                hpc_dwi_correct(&dwi, cur_step, q_corr);
                /* Safeguard corrector displacement and extrapolate gradient to corrected point without extra SCF. */
                double corr_d = 0.0;
                for (int i = 0; i < dof; i++) {
                    const double cd = q_corr[i] - q[i];
                    corr_d += cd * cd;
                }
                corr_d = sqrt(corr_d);
                const double max_cd = 0.4 * cur_step;
                if (corr_d > max_cd && corr_d > 1e-12) {
                    const double scl = max_cd / corr_d;
                    for (int i = 0; i < dof; i++)
                        q_corr[i] = q[i] + scl * (q_corr[i] - q[i]);
                }
                for (int r = 0; r < dof; r++) {
                    double dg_c = 0.0;
                    const double *hr = H_cur + (size_t)r * (size_t)dof;
                    for (int c = 0; c < dof; c++)
                        dg_c += hr[c] * (q_corr[c] - q[c]);
                    g_mw[r] += dg_c;
                }
                proj_mw(natm, rigid, rank, g_mw);
                memcpy(q, q_corr, (size_t)dof * sizeof(double));
                for (int i = 0; i < dof; i++)
                    at[i] = q[i] / sqrt_m[i];
            }

            arc += cur_step;
            res->energy = pt_res.energy, res->grad_max = pt_res.grad_max;
            tot_pts++;
            if (trace) {
                const gdft_irc_pt pt = { p, d, d > 0 ? 1 : 2, pt_res.energy, (double)d * arc, pt_res.grad_max, at };
                trace(ctx, &pt);
            }
            if (gnorm < IRC_GTOL) {
                dir_conv = 1;
                break;
            }
            if (p > 1 && pt_res.energy > e_prev + 1e-5)
                break;
            if (has_prev && cur_step < step) {
                const double gn_cur = vec_norm(g_mw, dof), gn_prv = vec_norm(g_prev, dof);
                double gdot = 0.0;
                if (gn_cur > 1e-12 && gn_prv > 1e-12) {
                    for (int i = 0; i < dof; i++)
                        gdot += (g_mw[i] / gn_cur) * (g_prev[i] / gn_prv);
                }
                if (gdot > 0.85) {
                    cur_step *= 1.25;
                    if (cur_step > step)
                        cur_step = step;
                }
            }
            memcpy(q_prev, q, (size_t)dof * sizeof(double));
            memcpy(g_prev, g_mw, (size_t)dof * sizeof(double));
            memcpy(H_prev, H_cur, (size_t)(dof * dof) * sizeof(double));
            has_prev = 1;
            e_prev = pt_res.energy;
            /* LQA predictor for the next IRC point */
            hpc_lqa_predict(dof, q_prev, g_prev, H_prev, cur_step, q);
        }
        if (!dir_conv)
            all_conv = 0;
        gdft_arena_free(pm);
    }
    if (!status) {
        if (xyz_out)
            memcpy(xyz_out, at, (size_t)dof * sizeof(double));
        if (g_user)
            memcpy(g_user, grad, (size_t)dof * sizeof(double));
        res->steps = tot_pts;
        res->converged = (ran_dir && all_conv) ? 1 : 0;
    }
    free(scf_st.dm);
    gdft_arena_free(am);
    { gdft_arena_free(_am); return status; }
}
