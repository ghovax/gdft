/* BFGS minimization on analytic gradients, stopping at Gaussian's default force and displacement thresholds. */
#include "priv.h"

/* Projector onto internal motions, P = I - R^T R over the orthonormal rigid-body modes R. */
static void rigid_proj(const gdft_blas *bl, int natm, const float *xyz, float *proj) {
    int dof = 3 * natm;
    float *mass = malloc((size_t)natm * sizeof(float)), *modes = malloc((size_t)(6 * dof) * sizeof(float));
    for (int a = 0; a < natm; a++) mass[a] = 1.0f;
    int64_t rank = 0;
    gdft_rigid_modes(bl, natm, mass, xyz, 1e-4f, modes, &rank);
    memset(proj, 0, (size_t)(dof * dof) * sizeof(float));
    bl->sgemm(101, 112, 111, dof, dof, rank, -1.0f, modes, dof, modes, dof, 0.0f, proj, dof);
    for (int i = 0; i < dof; i++) proj[i * dof + i] += 1.0f;
    free(mass), free(modes);
}

int gdft_opt_run(const gdft_job *job, double *xyz_out, gdft_opt_trace trace, void *ctx, gdft_res *res) {
    const int natm = job->natm, dof = 3 * natm;
    if (natm <= 0) return -1;
    double *g_user = res->grad;
    memset(res, 0, sizeof(*res));
    res->grad = g_user;
    const gdft_blas *bl = job->bl;
    double *xyz = malloc((size_t)dof * sizeof(double)), *g_cart = calloc((size_t)dof, sizeof(double));
    float *vec = malloc((size_t)(5 * dof) * sizeof(float));
    float *pos = vec, *prev_pos = vec + dof, *grad = vec + 2 * dof, *prev_grad = vec + 3 * dof, *step = vec + 4 * dof;
    float *inv = malloc((size_t)(dof * dof) * sizeof(float));
    float *proj = malloc((size_t)(dof * dof) * sizeof(float));
    float *rad = malloc((size_t)natm * sizeof(float));
    memcpy(xyz, job->xyz, (size_t)dof * sizeof(double));
    for (int i = 0; i < dof; i++) pos[i] = (float)xyz[i];
    for (int a = 0; a < natm; a++)
        rad[a] = (float)(BOHR_PER_ANG * (job->z[a] == 1 ? 0.31 : job->z[a] == 6 ? 0.76 : job->z[a] == 7 ? 0.71 : 0.66));
    gdft_geom_hinv(natm, pos, rad, 1.3f, 0.45f, 0.15f, 0.03f, 1e-6f, inv);
    gdft_warm warm = {NULL, 0};
    float trust = 0.3f;
    double e_last = 0.0;
    int total_scf = 0, converged = 0, nstep = 0, status = 0;
    for (nstep = 1; nstep <= 100; nstep++) {
        gdft_job point = *job;
        point.xyz = xyz;
        gdft_res one = {.grad = g_cart};
        if (gdft_job_run(&point, GDFT_FORCE, &warm, &one) != 0) { status = -1; break; }
        total_scf += one.iters;
        for (int s = 0; s < GDFT_ST_COUNT; s++) res->stage_ms[s] += one.stage_ms[s];
        res->energy = one.energy;
        res->grad_max = one.grad_max;
        for (int i = 0; i < dof; i++) pos[i] = (float)xyz[i];
        rigid_proj(bl, natm, pos, proj);
        double fmax = 0.0, frms = 0.0, dmax = 0.0, drms = 0.0;
        for (int i = 0; i < dof; i++) {
            double g = 0.0;
            for (int j = 0; j < dof; j++) g += proj[i * dof + j] * g_cart[j];
            grad[i] = (float)g;
            fmax = fabs(g) > fmax ? fabs(g) : fmax;
            frms += g * g / dof;
        }
        if (nstep > 1) trust = res->energy > e_last + 5e-5 ? 0.5f * trust : fminf(0.3f, 1.5f * trust);
        e_last = res->energy;
        gdft_geom_pbfgs(bl, dof, inv, proj, pos, grad, prev_pos, prev_grad, nstep > 1, trust, step);
        for (int i = 0; i < dof; i++) {
            dmax = fabs(step[i]) > dmax ? fabs(step[i]) : dmax;
            drms += (double)step[i] * step[i] / dof;
        }
        if (trace) trace(ctx, nstep, res->energy, fmax, dmax, one.iters);
        if (fmax < 4.5e-4 && sqrt(frms) < 3.0e-4 && dmax < 1.8e-3 && sqrt(drms) < 1.2e-3) { converged = 1; break; }
        memcpy(prev_pos, pos, (size_t)dof * sizeof(float));
        memcpy(prev_grad, grad, (size_t)dof * sizeof(float));
        for (int i = 0; i < dof; i++) xyz[i] += step[i];
    }
    for (int i = 0; i < dof; i++) xyz_out[i] = (double)pos[i];
    if (g_user) memcpy(g_user, g_cart, (size_t)dof * sizeof(double));
    res->steps = nstep > 100 ? 100 : nstep;
    res->converged = converged;
    res->iters = total_scf;
    free(inv); free(proj); free(warm.dens); free(vec); free(rad); free(xyz); free(g_cart);
    return status;
}
