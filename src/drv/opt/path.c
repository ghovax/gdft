/* Double-Ended Growing String Method (GSM) and Climbing-Image NEB (CI-NEB) in TRIC + L-BFGS + OpenMP batch. */
#include "../../../include/gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define PATH_LBFGS_M 7
#define PATH_MIN_CURV 1.0e-10
#define PATH_PI 3.14159265358979323846

static double path_dot(const double *a, const double *b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

static double path_norm(const double *a, int n) {
    return sqrt(path_dot(a, a, n));
}

/* Evaluate energy & gradient for a batch of M geometries concurrently via OpenMP teams or custom PES callback. */
static int path_eval_batch(const gdft_job *job, const gdft_path_cfg *cfg, int n_img, const int *active,
    const double *xyz_all, double *e_all, double *g_all) {
    const gdft_mark _am = gdft_arena_mark();
    const int natm = job->natm, dof = 3 * natm;
    int n_act = 0;
    for (int i = 0; i < n_img; i++)
        if (!active || active[i])
            n_act++;
    if (n_act == 0)
        { gdft_arena_free(_am); return 0; }
    const int tot_thr = (cfg && cfg->nthreads > 0) ? cfg->nthreads : (job->nthreads > 0 ? job->nthreads : 1);
    if (!cfg || !cfg->pes) {
        gdft_job *j_all = gdft_take_zeros(((size_t)n_act + 1) * sizeof(gdft_job));
        gdft_res *r_all = gdft_take_zeros(((size_t)n_act + 1) * sizeof(gdft_res));
        int *idx_map = gdft_take_zeros(((size_t)n_act + 1) * sizeof(int));
        if (!j_all || !r_all || !idx_map) {
            { gdft_arena_free(_am); return -1; }
        }
        int k = 0;
        for (int i = 0; i < n_img; i++) {
            if (active && !active[i])
                continue;
            j_all[k] = *job;
            j_all[k].xyz = xyz_all + (size_t)i * (size_t)dof;
            r_all[k].grad = g_all + (size_t)i * (size_t)dof;
            idx_map[k++] = i;
        }
        const int rc = gdft_api_batch_run(j_all, n_act, GDFT_FORCE, tot_thr, r_all);
        for (int j = 0; j < n_act; j++)
            e_all[idx_map[j]] = r_all[j].energy;
        { gdft_arena_free(_am); return rc == GDFT_OK ? 0 : -1; }
    }
    const int n_teams = n_act < tot_thr ? n_act : tot_thr;
    int fail = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_teams) reduction(| : fail)
    for (int i = 0; i < n_img; i++) {
        if (active && !active[i])
            continue;
        if (cfg->pes(natm, job->z, xyz_all + (size_t)i * (size_t)dof, &e_all[i],
                g_all + (size_t)i * (size_t)dof, cfg->pes_ctx)
            != 0)
            fail = 1;
    }
    { gdft_arena_free(_am); return fail ? -1 : 0; }
}

/* Compute Henkelman-Jonsson improved NEB tangents & forces (optionally projected in TRIC tangent subspace). */
static void path_neb_forces(const gdft_job *job, int n_img, const double *xyz, const double *e, const double *g,
    double k_spr, int climb_idx, int use_tric, double *frc, double *max_frc_out) {
    const gdft_mark _am = gdft_arena_mark();
    const int natm = job->natm, dof = 3 * natm;
    gdft_geom_nebf(n_img, dof, xyz, e, g, k_spr, climb_idx, frc, max_frc_out);
    if (!use_tric || natm < 2 || !job->z)
        { gdft_arena_free(_am); return; }
    /* Project each interior image force into the internal-coordinate range (B^+ B) using sparse TRIC CSR PCG,
     * removing rigid-body translation/rotation contamination from the band forces. */
    gdft_ic *ic = NULL;
    gdft_tric tr;
    memset(&tr, 0, sizeof(tr));
    const int nq = gdft_ic_init_tric(natm, job->z, xyz, &ic, &tr);
    if (nq <= 0 || !ic) {
        free(ic);
        gdft_tric_free(&tr);
        { gdft_arena_free(_am); return; }
    }
    double *qtmp = gdft_take((size_t)nq * sizeof(double));
    double *fq = gdft_take((size_t)nq * sizeof(double));
    double *fproj = gdft_take((size_t)dof * sizeof(double));
    if (qtmp && fq && fproj) {
        double mf = 0.0;
        for (int i = 1; i < n_img - 1; i++) {
            const double *xi = xyz + (size_t)i * (size_t)dof;
            double *fi = frc + (size_t)(i - 1) * (size_t)dof;
            gdft_csr B_csr;
            if (gdft_ic_bmat_tric_csr(ic, &tr, nq, natm, xi, qtmp, &B_csr) == 0) {
                /* Project fi into row-space of B: fi_proj = B^T (B^+)^T fi = B^+ (B fi). */
                gdft_csr_matvec(&B_csr, fi, fq);
                gdft_tric_solve_step(&B_csr, xi, fq, 1.0e-10, 400, fproj);
                gdft_csr_free(&B_csr);
                memcpy(fi, fproj, (size_t)dof * sizeof(double));
            }
            for (int k = 0; k < dof; k++) {
                const double a = fabs(fi[k]);
                if (a > mf)
                    mf = a;
            }
        }
        *max_frc_out = mf;
    }
    free(ic);
    gdft_tric_free(&tr);
    gdft_arena_free(_am);
}

/* L-BFGS two-loop recursion for maximizing progress along force f (= -grad) with anti-oscillation safeguard. */
typedef struct {
    int n;
    int m;
    int count;
    int head;
    double *s;   /* (m, n) */
    double *y;   /* (m, n) */
    double *rho; /* (m,) */
    double *x_prev;
    double *g_prev;
    int has_prev;
} path_lbfgs_t;

static int path_lbfgs_init(path_lbfgs_t *lb, int n, int m) {
    const gdft_mark _am = gdft_arena_mark();
    memset(lb, 0, sizeof(*lb));
    lb->n = n;
    lb->m = m;
    lb->s = calloc((size_t)m * (size_t)n + 1, sizeof(double));
    lb->y = calloc((size_t)m * (size_t)n + 1, sizeof(double));
    lb->rho = calloc((size_t)m + 1, sizeof(double));
    lb->x_prev = calloc((size_t)n + 1, sizeof(double));
    lb->g_prev = calloc((size_t)n + 1, sizeof(double));
    { gdft_arena_free(_am); return (lb->s && lb->y && lb->rho && lb->x_prev && lb->g_prev) ? 0 : -1; }
}

static void path_lbfgs_free(path_lbfgs_t *lb) {
    free(lb->s), free(lb->y), free(lb->rho), free(lb->x_prev), free(lb->g_prev);
    memset(lb, 0, sizeof(*lb));
}

static void path_lbfgs_reset(path_lbfgs_t *lb) {
    lb->count = 0;
    lb->head = 0;
    lb->has_prev = 0;
}

static void path_lbfgs_step(path_lbfgs_t *lb, const double *x, const double *frc, double max_step_per_img,
    int n_img_int, int dof, double *step_out) {
    const gdft_mark _am = gdft_arena_mark();
    const int n = lb->n;
    double *g = gdft_take((size_t)n * sizeof(double));
    double *q = gdft_take((size_t)n * sizeof(double));
    double alpha[PATH_LBFGS_M];
    if (!g || !q) {
        for (int i = 0; i < n; i++)
            step_out[i] = 0.05 * frc[i];
        { gdft_arena_free(_am); return; }
    }
    for (int i = 0; i < n; i++)
        g[i] = -frc[i];
    if (lb->has_prev) {
        double *sk = lb->s + (size_t)lb->head * (size_t)n;
        double *yk = lb->y + (size_t)lb->head * (size_t)n;
        for (int i = 0; i < n; i++) {
            sk[i] = x[i] - lb->x_prev[i];
            yk[i] = g[i] - lb->g_prev[i];
        }
        const double sy = path_dot(sk, yk, n);
        if (sy > PATH_MIN_CURV) {
            lb->rho[lb->head] = 1.0 / sy;
            lb->head = (lb->head + 1) % lb->m;
            if (lb->count < lb->m)
                lb->count++;
        }
    }
    memcpy(lb->x_prev, x, (size_t)n * sizeof(double));
    memcpy(lb->g_prev, g, (size_t)n * sizeof(double));
    lb->has_prev = 1;

    memcpy(q, g, (size_t)n * sizeof(double));
    for (int k = 0; k < lb->count; k++) {
        const int idx = (lb->head - 1 - k + lb->m) % lb->m;
        const double *sk = lb->s + (size_t)idx * (size_t)n;
        const double *yk = lb->y + (size_t)idx * (size_t)n;
        alpha[k] = lb->rho[idx] * path_dot(sk, q, n);
        for (int i = 0; i < n; i++)
            q[i] -= alpha[k] * yk[i];
    }
    double gamma = 0.1;
    if (lb->count > 0) {
        const int last = (lb->head - 1 + lb->m) % lb->m;
        const double *sk = lb->s + (size_t)last * (size_t)n;
        const double *yk = lb->y + (size_t)last * (size_t)n;
        const double yy = path_dot(yk, yk, n);
        if (yy > 1.0e-20)
            gamma = path_dot(sk, yk, n) / yy;
        if (gamma < 1.0e-3)
            gamma = 1.0e-3;
        if (gamma > 10.0)
            gamma = 10.0;
    }
    for (int i = 0; i < n; i++)
        step_out[i] = gamma * q[i];
    for (int k = lb->count - 1; k >= 0; k--) {
        const int idx = (lb->head - 1 - k + lb->m) % lb->m;
        const double *sk = lb->s + (size_t)idx * (size_t)n;
        const double *yk = lb->y + (size_t)idx * (size_t)n;
        const double beta = lb->rho[idx] * path_dot(yk, step_out, n);
        for (int i = 0; i < n; i++)
            step_out[i] += sk[i] * (alpha[k] - beta);
    }
    for (int i = 0; i < n; i++)
        step_out[i] = -step_out[i];
    /* Anti-oscillation safeguard: if direction opposes force, reset to scaled steepest descent. */
    if (path_dot(step_out, frc, n) <= 0.0) {
        path_lbfgs_reset(lb);
        for (int i = 0; i < n; i++)
            step_out[i] = 0.1 * frc[i];
    }
    /* Per-image trust-radius clamp. */
    for (int img = 0; img < n_img_int; img++) {
        double *si = step_out + (size_t)img * (size_t)dof;
        const double nrm = path_norm(si, dof);
        if (nrm > max_step_per_img && nrm > 1.0e-30) {
            const double sc = max_step_per_img / nrm;
            for (int k = 0; k < dof; k++)
                si[k] *= sc;
        }
    }
    gdft_arena_free(_am);
}

/* Climbing-Image Nudged Elastic Band (CI-NEB) in TRIC + L-BFGS + OpenMP batch evaluation. */
int gdft_neb_run(const gdft_job *job, const double *xyz_react, const double *xyz_prod,
    const gdft_path_cfg *cfg, double *path_xyz, double *path_e, gdft_path_res *out) {
    const gdft_mark _am = gdft_arena_mark();
    if (!job || !xyz_react || !xyz_prod || !path_xyz || !path_e)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int n_img = (cfg && cfg->n_images >= 3) ? cfg->n_images : 7;
    const int max_it = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 60;
    const int ci_start = cfg ? cfg->ci_start : 5;
    const int use_tric = cfg ? cfg->use_tric : 1;
    const double k_spr = (cfg && cfg->k_spring > 0.0) ? cfg->k_spring : 0.05;
    const double fmax_tol = (cfg && cfg->fmax_tol > 0.0) ? cfg->fmax_tol : 1.0e-3;
    const double max_step = (cfg && cfg->max_step > 0.0) ? cfg->max_step : 0.2;
    const int n_int = n_img - 2;

    /* Linear interpolation initial band. */
    for (int i = 0; i < n_img; i++) {
        const double t = (double)i / (double)(n_img - 1);
        double *xi = path_xyz + (size_t)i * (size_t)dof;
        for (int k = 0; k < dof; k++)
            xi[k] = (1.0 - t) * xyz_react[k] + t * xyz_prod[k];
    }

    double *grads = gdft_take_zeros(((size_t)n_img * (size_t)dof + 1) * sizeof(double));
    double *frc = gdft_take_zeros(((size_t)n_int * (size_t)dof + 1) * sizeof(double));
    double *step = gdft_take_zeros(((size_t)n_int * (size_t)dof + 1) * sizeof(double));
    int *active = gdft_take_zeros(((size_t)n_img + 1) * sizeof(int));
    path_lbfgs_t lb;
    if (!grads || !frc || !step || !active || path_lbfgs_init(&lb, n_int * dof, PATH_LBFGS_M) != 0) {
        path_lbfgs_free(&lb);
        { gdft_arena_free(_am); return -1; }
    }

    /* Evaluate all images on step 0 (including endpoints). */
    for (int i = 0; i < n_img; i++)
        active[i] = 1;
    int status = path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads);
    active[0] = 0;
    active[n_img - 1] = 0;

    int converged = 0, iters = 0, ts_idx = 1;
    double max_frc = 1.0e30;

    for (int it = 0; !status && it < max_it; it++) {
        ts_idx = 1;
        for (int i = 2; i < n_img - 1; i++)
            if (path_e[i] > path_e[ts_idx])
                ts_idx = i;
        const int climb = (ci_start >= 0 && it >= ci_start) ? ts_idx : -1;
        path_neb_forces(job, n_img, path_xyz, path_e, grads, k_spr, climb, use_tric, frc, &max_frc);
        iters = it + 1;
        if (max_frc <= fmax_tol && (ci_start < 0 || it >= ci_start)) {
            converged = 1;
            break;
        }
        path_lbfgs_step(&lb, path_xyz + dof, frc, max_step, n_int, dof, step);
        for (int i = 0; i < n_int * dof; i++)
            path_xyz[dof + i] += step[i];
        if (path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads) != 0) {
            status = -1;
            break;
        }
    }
    if (!status) {
        ts_idx = 1;
        for (int i = 2; i < n_img - 1; i++)
            if (path_e[i] > path_e[ts_idx])
                ts_idx = i;
    }
    if (out) {
        out->converged = converged;
        out->iters = iters;
        out->ts_idx = ts_idx;
        out->e_ts = path_e[ts_idx];
        out->max_force = max_frc;
    }
    path_lbfgs_free(&lb);
    { gdft_arena_free(_am); return status; }
}

/* Double-Ended Growing String Method (GSM, Zimmerman 2013):
 * Grows reactant & product frontiers inward with perpendicular L-BFGS optimization and arc-length
 * reparameterization, then refines the full string with climbing-image NEB L-BFGS to the exact saddle point. */
int gdft_gsm_run(const gdft_job *job, const double *xyz_react, const double *xyz_prod,
    const gdft_path_cfg *cfg, double *path_xyz, double *path_e, gdft_path_res *out) {
    const gdft_mark _am = gdft_arena_mark();
    if (!job || !xyz_react || !xyz_prod || !path_xyz || !path_e)
        { gdft_arena_free(_am); return -1; }
    const int natm = job->natm, dof = 3 * natm;
    const int n_img = (cfg && cfg->n_images >= 5) ? cfg->n_images : 7;
    const int max_it = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 60;
    const int use_tric = cfg ? cfg->use_tric : 1;
    const double fmax_tol = (cfg && cfg->fmax_tol > 0.0) ? cfg->fmax_tol : 1.0e-3;
    const double max_step = (cfg && cfg->max_step > 0.0) ? cfg->max_step : 0.2;
    const double add_tol = fmax(5.0 * fmax_tol, 0.01);

    memcpy(path_xyz, xyz_react, (size_t)dof * sizeof(double));
    memcpy(path_xyz + (size_t)(n_img - 1) * (size_t)dof, xyz_prod, (size_t)dof * sizeof(double));

    double *grads = gdft_take_zeros(((size_t)n_img * (size_t)dof + 1) * sizeof(double));
    double *frc = gdft_take_zeros(((size_t)(n_img - 2) * (size_t)dof + 1) * sizeof(double));
    double *step = gdft_take_zeros(((size_t)(n_img - 2) * (size_t)dof + 1) * sizeof(double));
    int *active = gdft_take_zeros(((size_t)n_img + 1) * sizeof(int));
    if (!grads || !frc || !step || !active) {
        { gdft_arena_free(_am); return -1; }
    }

    /* Evaluate endpoints. */
    active[0] = 1;
    active[n_img - 1] = 1;
    int status = path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads);
    active[0] = 0;
    active[n_img - 1] = 0;

    /* Phase 1: Double-ended growth from left (nL) and right (nR) frontiers. */
    int nL = 1, nR = 1; /* number of nodes including endpoints on each side */
    int iters = 0;
    while (!status && (nL + nR) < n_img && iters < max_it / 2) {
        const int idxL = nL - 1;
        const int idxR = n_img - nR;
        const int rem = n_img - (nL + nR);
        const double frac = 1.0 / (double)(rem + 1);
        const double *xL = path_xyz + (size_t)idxL * (size_t)dof;
        const double *xR = path_xyz + (size_t)idxR * (size_t)dof;
        /* Add one node on the left frontier and (if room) one on the right frontier. */
        double *newL = path_xyz + (size_t)nL * (size_t)dof;
        for (int k = 0; k < dof; k++)
            newL[k] = (1.0 - frac) * xL[k] + frac * xR[k];
        active[nL] = 1;
        nL++;
        if (nL + nR < n_img) {
            const int newR_idx = n_img - nR - 1;
            double *newR = path_xyz + (size_t)newR_idx * (size_t)dof;
            for (int k = 0; k < dof; k++)
                newR[k] = (1.0 - frac) * xR[k] + frac * xL[k];
            active[newR_idx] = 1;
            nR++;
        }
        if (path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads) != 0) {
            status = -1;
            break;
        }
        /* Relax active interior frontier nodes perpendicular to the local string tangent. */
        for (int sub = 0; sub < 3 && iters < max_it / 2; sub++) {
            iters++;
            double max_pf = 0.0;
            for (int i = 1; i < n_img - 1; i++) {
                if (!active[i])
                    continue;
                const double *xi = path_xyz + (size_t)i * (size_t)dof;
                const double *gi = grads + (size_t)i * (size_t)dof;
                const int prev_i = (i < nL) ? (i - 1) : ((i == n_img - nR) ? (nL - 1) : (i - 1));
                const int next_i = (i == nL - 1) ? (n_img - nR) : (i + 1);
                const double *xp = path_xyz + (size_t)prev_i * (size_t)dof;
                const double *xn = path_xyz + (size_t)next_i * (size_t)dof;
                double tang_nrm2 = 0.0, gdot = 0.0;
                for (int k = 0; k < dof; k++) {
                    const double tk = xn[k] - xp[k];
                    tang_nrm2 += tk * tk;
                    gdot += gi[k] * tk;
                }
                const double inv_t2 = tang_nrm2 > 1.0e-20 ? (1.0 / tang_nrm2) : 0.0;
                double s_nrm2 = 0.0;
                for (int k = 0; k < dof; k++) {
                    const double tk = xn[k] - xp[k];
                    const double pf = -(gi[k] - (gdot * inv_t2) * tk);
                    if (fabs(pf) > max_pf)
                        max_pf = fabs(pf);
                    step[k] = 0.15 * pf;
                    s_nrm2 += step[k] * step[k];
                }
                const double s_nrm = sqrt(s_nrm2);
                const double sc = (s_nrm > max_step && s_nrm > 1.0e-30) ? (max_step / s_nrm) : 1.0;
                double *xi_mut = path_xyz + (size_t)i * (size_t)dof;
                for (int k = 0; k < dof; k++)
                    xi_mut[k] += sc * step[k];
                (void)xi;
            }
            if (path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads) != 0) {
                status = -1;
                break;
            }
            if (max_pf < add_tol)
                break;
        }
    }

    /* Phase 2: Reparameterize grown string uniformly by arc length & refine with Climbing-Image L-BFGS! */
    int converged = 0, ts_idx = 1;
    double max_frc = 1.0e30;
    if (!status) {
        gdft_geom_reparam(n_img, dof, path_xyz);
        for (int i = 1; i < n_img - 1; i++)
            active[i] = 1;
        status = path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads);

        const int n_int = n_img - 2;
        const double k_spr = (cfg && cfg->k_spring > 0.0) ? cfg->k_spring : 0.05;
        path_lbfgs_t lb;
        if (!status && path_lbfgs_init(&lb, n_int * dof, PATH_LBFGS_M) == 0) {
            for (int it = iters; it < max_it; it++) {
                ts_idx = 1;
                for (int i = 2; i < n_img - 1; i++)
                    if (path_e[i] > path_e[ts_idx])
                        ts_idx = i;
                path_neb_forces(job, n_img, path_xyz, path_e, grads, k_spr, ts_idx, use_tric, frc, &max_frc);
                iters = it + 1;
                if (max_frc <= fmax_tol) {
                    converged = 1;
                    break;
                }
                path_lbfgs_step(&lb, path_xyz + dof, frc, max_step, n_int, dof, step);
                for (int i = 0; i < n_int * dof; i++)
                    path_xyz[dof + i] += step[i];
                if (path_eval_batch(job, cfg, n_img, active, path_xyz, path_e, grads) != 0) {
                    status = -1;
                    break;
                }
            }
            path_lbfgs_free(&lb);
        }
    }
    if (!status) {
        ts_idx = 1;
        for (int i = 2; i < n_img - 1; i++)
            if (path_e[i] > path_e[ts_idx])
                ts_idx = i;
    }
    if (out) {
        out->converged = converged;
        out->iters = iters;
        out->ts_idx = ts_idx;
        out->e_ts = path_e[ts_idx];
        out->max_force = max_frc;
    }
    { gdft_arena_free(_am); return status; }
}

/* Riemannian Geodesic Interpolation in Morse-scaled redundant pairwise internal coordinates
 * (Zhu, Thompson, Martinez, JCP 150, 164103, 2019). Eliminates atom clashes on reaction paths. */
static double geo_cov_rad(int z) {
    static const double r[19] = {
        0.70, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57,
        0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06
    };
    const double ang = (z >= 1 && z <= 18) ? r[z] : 1.10;
    return ang / 0.529177210903; /* bohr */
}

static void geo_eval_morse(int natm, const double *r0_pair, const double *xyz, double *q_out) {
    const double alpha = 1.7, beta = 0.01;
    int p = 0;
    for (int i = 0; i < natm; i++) {
        for (int j = i + 1; j < natm; j++, p++) {
            const double dx = xyz[3 * i + 0] - xyz[3 * j + 0];
            const double dy = xyz[3 * i + 1] - xyz[3 * j + 1];
            const double dz = xyz[3 * i + 2] - xyz[3 * j + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
            const double rr = r0_pair[p];
            q_out[p] = exp(-alpha * (r / rr - 1.0)) + beta * (rr / r);
        }
    }
}

int gdft_path_geodesic(int natm, const int *zval, const double *xyz_a, const double *xyz_b,
    int n_img, int max_iter, int nthreads, double *path_out) {
    const gdft_mark _am = gdft_arena_mark();
    if (natm < 2 || !xyz_a || !xyz_b || !path_out || n_img < 3)
        { gdft_arena_free(_am); return -1; }
    const int dof = 3 * natm;
    const int np = natm * (natm - 1) / 2;
    const int mit = max_iter > 0 ? max_iter : 80;
    const int nth = nthreads > 0 ? nthreads : 1;

    /* Initial linear interpolation between endpoints. */
    for (int k = 0; k < n_img; k++) {
        const double t = (double)k / (double)(n_img - 1);
        for (int i = 0; i < dof; i++)
            path_out[(size_t)k * (size_t)dof + (size_t)i] = (1.0 - t) * xyz_a[i] + t * xyz_b[i];
    }

    double *r0_pair = gdft_take_zeros(((size_t)np) * sizeof(double));
    double *q_all = gdft_take_zeros(((size_t)n_img * (size_t)np) * sizeof(double));
    double *grad = gdft_take_zeros(((size_t)n_img * (size_t)dof) * sizeof(double));
    if (!r0_pair || !q_all || !grad) {
        { gdft_arena_free(_am); return -1; }
    }
    int p_idx = 0;
    for (int i = 0; i < natm; i++)
        for (int j = i + 1; j < natm; j++, p_idx++) {
            const double ri = zval ? geo_cov_rad(zval[i]) : 1.4;
            const double rj = zval ? geo_cov_rad(zval[j]) : 1.4;
            r0_pair[p_idx] = ri + rj;
        }

    const double alpha = 1.7, beta = 0.01;
    double step_sz = 0.15;
    for (int it = 0; it < mit; it++) {
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && n_img > 4)
        for (int k = 0; k < n_img; k++)
            geo_eval_morse(natm, r0_pair, path_out + (size_t)k * (size_t)dof, q_all + (size_t)k * (size_t)np);

        /* Compute exact geodesic path-length gradient d/dR_k sum_m ||q_{m+1} - q_m||^2 for interior images. */
        double gmax = 0.0;
#pragma omp parallel for schedule(static) reduction(max : gmax) num_threads(nth) if (nth > 1 && n_img > 4)
        for (int k = 1; k < n_img - 1; k++) {
            const double *xk = path_out + (size_t)k * (size_t)dof;
            const double *qk = q_all + (size_t)k * (size_t)np;
            const double *qm = q_all + (size_t)(k - 1) * (size_t)np;
            const double *qp = q_all + (size_t)(k + 1) * (size_t)np;
            double *gk = grad + (size_t)k * (size_t)dof;
            memset(gk, 0, (size_t)dof * sizeof(double));
            int p = 0;
            for (int i = 0; i < natm; i++) {
                for (int j = i + 1; j < natm; j++, p++) {
                    const double dx = xk[3 * i + 0] - xk[3 * j + 0];
                    const double dy = xk[3 * i + 1] - xk[3 * j + 1];
                    const double dz = xk[3 * i + 2] - xk[3 * j + 2];
                    const double r = sqrt(dx * dx + dy * dy + dz * dz + 1e-12);
                    const double rr = r0_pair[p];
                    const double dq_dr = -(alpha / rr) * exp(-alpha * (r / rr - 1.0)) - beta * rr / (r * r);
                    const double dL_dq = 2.0 * (2.0 * qk[p] - qm[p] - qp[p]);
                    const double fac = dL_dq * dq_dr / r;
                    gk[3 * i + 0] += fac * dx;
                    gk[3 * i + 1] += fac * dy;
                    gk[3 * i + 2] += fac * dz;
                    gk[3 * j + 0] -= fac * dx;
                    gk[3 * j + 1] -= fac * dy;
                    gk[3 * j + 2] -= fac * dz;
                }
            }
            for (int c = 0; c < dof; c++) {
                const double a = fabs(gk[c]);
                if (a > gmax)
                    gmax = a;
            }
        }
        if (gmax < 1e-6)
            break;
        /* Trust-capped damped gradient descent along geodesic manifold. */
        const double cap = 0.1;
        for (int k = 1; k < n_img - 1; k++) {
            double *xk = path_out + (size_t)k * (size_t)dof;
            const double *gk = grad + (size_t)k * (size_t)dof;
            double gn = 0.0;
            for (int c = 0; c < dof; c++)
                gn += gk[c] * gk[c];
            gn = sqrt(gn);
            const double sc = (step_sz * gn > cap && gn > 1e-16) ? (cap / gn) : step_sz;
            for (int c = 0; c < dof; c++)
                xk[c] -= sc * gk[c];
        }
    }

    { gdft_arena_free(_am); return 0; }
}


/* ============================================================================
 * Geodesic Path & Preconditioned Sella TS: Geodesic Path Initialization Wrapper for GSM / CI-NEB
 * Reference: Zhu, Thompson, Martinez JCP 150, 164103 (2019).
 * ============================================================================ */
#include "../../../include/gdft/gdft_mat.h"

int gdft_path_geodesic_init(int natm, int n_img, const double *xyz_r,
    const double *xyz_p, double *xyz_path_out) {
    if (natm < 1 || n_img < 2 || !xyz_r || !xyz_p || !xyz_path_out) return -1;
    const gdft_mark am = gdft_arena_mark();
    int *z_def = gdft_take((size_t)natm * sizeof(int));
    for (int a = 0; a < natm; a++) z_def[a] = 6;
    const int rc = gdft_path_geodesic(natm, z_def, xyz_r, xyz_p, n_img, 30, 1, xyz_path_out);
    gdft_arena_free(am);
    return rc;
}
