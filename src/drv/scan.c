/* Rigid and relaxed (ModRedundant) potential energy surface scans. */
#include "priv.h"
#include "gdft_arena.h"

static double ic_bond(const double *x, int a, int b, double *g, int dof) {
    const double dx = x[3 * a + 0] - x[3 * b + 0];
    const double dy = x[3 * a + 1] - x[3 * b + 1];
    const double dz = x[3 * a + 2] - x[3 * b + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (g) {
        memset(g, 0, (size_t)dof * sizeof(double));
        if (r > 1e-12) {
            const double inv = 1.0 / r;
            g[3 * a + 0] = dx * inv; g[3 * a + 1] = dy * inv; g[3 * a + 2] = dz * inv;
            g[3 * b + 0] = -dx * inv; g[3 * b + 1] = -dy * inv; g[3 * b + 2] = -dz * inv;
        }
    }
    return r;
}

static double ic_angle(const double *x, int a, int b, int c, double *g, int dof) {
    double u[3], v[3];
    for (int k = 0; k < 3; k++) u[k] = x[3 * a + k] - x[3 * b + k], v[k] = x[3 * c + k] - x[3 * b + k];
    const double ru = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const double rv = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (ru < 1e-12 || rv < 1e-12) {
        if (g) memset(g, 0, (size_t)dof * sizeof(double));
        return 0.0;
    }
    for (int k = 0; k < 3; k++) u[k] /= ru, v[k] /= rv;
    double ct = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    if (ct > 1.0) ct = 1.0;
    if (ct < -1.0) ct = -1.0;
    const double th = acos(ct);
    if (g) {
        memset(g, 0, (size_t)dof * sizeof(double));
        const double st = sin(th);
        if (st > 1e-8) {
            for (int k = 0; k < 3; k++) {
                const double ga = (ct * u[k] - v[k]) / (ru * st);
                const double gc = (ct * v[k] - u[k]) / (rv * st);
                g[3 * a + k] = ga;
                g[3 * c + k] = gc;
                g[3 * b + k] = -(ga + gc);
            }
        }
    }
    return th;
}

static void cross3(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
}

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static double ic_dihedral(const double *x, int a, int b, int c, int d, double *g, int dof) {
    double b1[3], b2[3], b3[3], n1[3], n2[3], m1[3];
    for (int k = 0; k < 3; k++) {
        b1[k] = x[3 * b + k] - x[3 * a + k];
        b2[k] = x[3 * c + k] - x[3 * b + k];
        b3[k] = x[3 * d + k] - x[3 * c + k];
    }
    const double rb2 = sqrt(dot3(b2, b2));
    if (rb2 < 1e-12) {
        if (g) memset(g, 0, (size_t)dof * sizeof(double));
        return 0.0;
    }
    double b2u[3] = {b2[0] / rb2, b2[1] / rb2, b2[2] / rb2};
    cross3(b1, b2u, n1);
    cross3(b2u, b3, n2);
    cross3(n1, b2u, m1);
    const double phi = atan2(dot3(m1, n2), dot3(n1, n2));
    if (g) {
        /* Numerical gradient in 1e-5 bohr for robustness across collinear edge cases */
        memset(g, 0, (size_t)dof * sizeof(double));
        const int idx[4] = {a, b, c, d};
        double tmp[4 * 3];
        for (int n = 0; n < 4; n++) {
            for (int k = 0; k < 3; k++) {
                double xp[12], xm[12];
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 3; j++) xp[3 * i + j] = xm[3 * i + j] = x[3 * idx[i] + j];
                xp[3 * n + k] += 1e-5;
                xm[3 * n + k] -= 1e-5;
                const double vp = ic_dihedral(xp, 0, 1, 2, 3, NULL, 12);
                const double vm = ic_dihedral(xm, 0, 1, 2, 3, NULL, 12);
                double dv = vp - vm;
                if (dv > M_PI) dv -= 2.0 * M_PI;
                if (dv < -M_PI) dv += 2.0 * M_PI;
                tmp[3 * n + k] = dv / 2e-5;
            }
        }
        for (int n = 0; n < 4; n++)
            for (int k = 0; k < 3; k++) g[3 * idx[n] + k] += tmp[3 * n + k];
    }
    return phi;
}

static double eval_ic(const double *x, const gdft_mod *m, double *g, int dof) {
    if (m->kind == 'B') return ic_bond(x, m->atm[0], m->atm[1], g, dof);
    if (m->kind == 'A') return ic_angle(x, m->atm[0], m->atm[1], m->atm[2], g, dof);
    return ic_dihedral(x, m->atm[0], m->atm[1], m->atm[2], m->atm[3], g, dof);
}

static void shift_ic(double *x, const gdft_mod *m, double target) {
    if (m->kind == 'B') {
        const int a = m->atm[0], b = m->atm[1];
        double u[3];
        for (int k = 0; k < 3; k++) u[k] = x[3 * b + k] - x[3 * a + k];
        const double r = sqrt(dot3(u, u));
        if (r > 1e-12)
            for (int k = 0; k < 3; k++) x[3 * b + k] = x[3 * a + k] + target * (u[k] / r);
    } else if (m->kind == 'A') {
        const int a = m->atm[0], b = m->atm[1], c = m->atm[2];
        double u[3], v[3], ax[3];
        for (int k = 0; k < 3; k++) u[k] = x[3 * a + k] - x[3 * b + k], v[k] = x[3 * c + k] - x[3 * b + k];
        const double ru = sqrt(dot3(u, u)), rv = sqrt(dot3(v, v));
        if (ru < 1e-12 || rv < 1e-12) return;
        double uu[3] = {u[0] / ru, u[1] / ru, u[2] / ru};
        cross3(uu, v, ax);
        const double rax = sqrt(dot3(ax, ax));
        double w[3];
        if (rax > 1e-12) {
            double kax[3] = {ax[0] / rax, ax[1] / rax, ax[2] / rax};
            cross3(kax, uu, w);
        } else {
            w[0] = 0.0; w[1] = 1.0; w[2] = 0.0;
        }
        const double ct = cos(target), st = sin(target);
        for (int k = 0; k < 3; k++) x[3 * c + k] = x[3 * b + k] + rv * (ct * uu[k] + st * w[k]);
    } else if (m->kind == 'D') {
        const double cur = ic_dihedral(x, m->atm[0], m->atm[1], m->atm[2], m->atm[3], NULL, 0);
        const double dphi = target - cur;
        const int b = m->atm[1], c = m->atm[2], d = m->atm[3];
        double axis[3], p[3], cprod[3];
        for (int k = 0; k < 3; k++) axis[k] = x[3 * c + k] - x[3 * b + k], p[k] = x[3 * d + k] - x[3 * c + k];
        const double rax = sqrt(dot3(axis, axis));
        if (rax < 1e-12) return;
        for (int k = 0; k < 3; k++) axis[k] /= rax;
        cross3(axis, p, cprod);
        const double ct = cos(dphi), st = sin(dphi), dp = dot3(axis, p);
        for (int k = 0; k < 3; k++)
            x[3 * d + k] = x[3 * c + k] + p[k] * ct + cprod[k] * st + axis[k] * dp * (1.0 - ct);
    }
}

int gdft_scan_run(const gdft_job *job, double *coords_out, double *e_out, double *xyz_out, gdft_res *res) {
    if (!job || job->natm <= 0 || job->nmods <= 0 || !job->mods) return -1;
    const int natm = job->natm, dof = 3 * natm;
    const gdft_mod *scan_m = &job->mods[0];
    const int npts = scan_m->nsteps + 1;
    double *x = malloc((size_t)dof * sizeof(double));
    double *g = malloc((size_t)dof * sizeof(double));
    double *gic = malloc((size_t)dof * sizeof(double));
    double *targets = malloc((size_t)job->nmods * sizeof(double));
    if (!x || !g || !gic || !targets) {
        free(x), free(g), free(gic), free(targets);
        return -1;
    }
    memcpy(x, job->xyz, (size_t)dof * sizeof(double));
    for (int m = 0; m < job->nmods; m++) targets[m] = eval_ic(x, &job->mods[m], NULL, dof);
    const double q0 = targets[0];
    gdft_warm warm = {NULL, 0};

    double *hinv = NULL, *s = NULL, *y = NULL, *gp = NULL, *xp = NULL;
    if (job->scan_mode == 2) {
        hinv = calloc((size_t)(dof * dof), sizeof(double));
        s = calloc((size_t)dof, sizeof(double));
        y = calloc((size_t)dof, sizeof(double));
        gp = calloc((size_t)dof, sizeof(double));
        xp = calloc((size_t)dof, sizeof(double));
    }

    int status = 0;
    for (int step = 0; step < npts; step++) {
        const double q_tgt = q0 + (double)step * scan_m->step;
        targets[0] = q_tgt;
        shift_ic(x, scan_m, q_tgt);
        if (job->scan_mode == 1) {
            gdft_job pt = *job;
            pt.xyz = x;
            gdft_res one = {.states = res->states, .state_cap = res->state_cap, .prop = res->prop};
            if (gdft_job_run(&pt, GDFT_SP, &warm, &one) != 0 || one.scf_unconv) { status = -1; break; }
            coords_out[step] = eval_ic(x, scan_m, NULL, dof);
            e_out[step] = one.energy;
            res->energy = one.energy;
            res->iters += one.iters;
        } else {
            /* Relaxed scan: BFGS on E(x) + 0.5 * K_C * sum_m (q_m(x) - target_m)^2 */
            const double kc = 10.0;
            for (int i = 0; i < dof * dof; i++) hinv[i] = 0.0;
            for (int i = 0; i < dof; i++) hinv[i * dof + i] = 1.0;
            double e_true = 0.0;
            for (int it = 0; it < 30; it++) {
                gdft_job pt = *job;
                pt.xyz = x;
                gdft_res one = {.grad = g, .states = res->states, .state_cap = res->state_cap, .prop = res->prop};
                if (gdft_job_run(&pt, GDFT_FORCE, &warm, &one) != 0 || one.scf_unconv) { status = -1; break; }
                e_true = one.energy;
                res->iters += one.iters;
                for (int m = 0; m < job->nmods; m++) {
                    const double qv = eval_ic(x, &job->mods[m], gic, dof);
                    const double diff = qv - targets[m];
                    for (int i = 0; i < dof; i++) g[i] += kc * diff * gic[i];
                }
                double gmax = 0.0;
                for (int i = 0; i < dof; i++)
                    if (fabs(g[i]) > gmax) gmax = fabs(g[i]);
                if (gmax < 5e-4) break;
                if (it > 0) {
                    double sy = 0.0, yhy = 0.0;
                    for (int i = 0; i < dof; i++) s[i] = x[i] - xp[i], y[i] = g[i] - gp[i], sy += s[i] * y[i];
                    if (sy > 1e-10) {
                        for (int i = 0; i < dof; i++) {
                            double hy = 0.0;
                            for (int j = 0; j < dof; j++) hy += hinv[i * dof + j] * y[j];
                            yhy += y[i] * hy;
                        }
                        const double f1 = (sy + yhy) / (sy * sy);
                        for (int i = 0; i < dof; i++) {
                            double hy_i = 0.0;
                            for (int j = 0; j < dof; j++) hy_i += hinv[i * dof + j] * y[j];
                            for (int j = 0; j < dof; j++) {
                                double hy_j = 0.0;
                                for (int k = 0; k < dof; k++) hy_j += hinv[j * dof + k] * y[k];
                                hinv[i * dof + j] += f1 * s[i] * s[j] - (hy_i * s[j] + s[i] * hy_j) / sy;
                            }
                        }
                    }
                }
                memcpy(xp, x, (size_t)dof * sizeof(double));
                memcpy(gp, g, (size_t)dof * sizeof(double));
                double step_len = 0.0;
                for (int i = 0; i < dof; i++) {
                    double d = 0.0;
                    for (int j = 0; j < dof; j++) d -= hinv[i * dof + j] * g[j];
                    s[i] = d;
                    step_len += d * d;
                }
                step_len = sqrt(step_len);
                const double scale = step_len > 0.2 ? (0.2 / step_len) : 1.0;
                for (int i = 0; i < dof; i++) x[i] += scale * s[i];
            }
            if (status) break;
            coords_out[step] = eval_ic(x, scan_m, NULL, dof);
            e_out[step] = e_true;
            res->energy = e_true;
        }
    }
    if (xyz_out) memcpy(xyz_out, x, (size_t)dof * sizeof(double));
    res->steps = npts;
    res->converged = (status == 0);
    free(x), free(g), free(gic), free(targets), free(warm.dens);
    free(hinv), free(s), free(y), free(gp), free(xp);
    return status;
}
