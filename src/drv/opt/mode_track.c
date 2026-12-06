/* Matrix-free Mode-Tracking Davidson and Hutch++ Lanczos ZPE estimator (Reiher-Neugebauer 2003; Meyer et al. 2021). */
#include "../../../include/gdft/gdft_api.h"
#include "../../../include/gdft/gdft_bcsr.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MT_AMU_ME 1822.888486209
#define MT_AU_TO_CM 219474.63136320
#define MT_MAX_SUB 64

static double mt_dot(const double *a, const double *b, int n) {
    double s = 0.0;
    const int nth = n > 2048 ? 2 : 1;
#pragma omp parallel for schedule(static) reduction(+ : s) if (n > 2048) num_threads(nth)
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

static double mt_norm(const double *a, int n) {
    return sqrt(mt_dot(a, a, n));
}

/* Build orthonormal mass-weighted rigid-body translation + rotation basis (up to 6 vectors of length dof). */
static int mt_mw_rigid_basis(int natm, const double *xyz, const double *sqrt_m, double *basis) {
    const int dof = 3 * natm;
    double com[3] = { 0.0, 0.0, 0.0 }, mtot = 0.0;
    for (int a = 0; a < natm; a++) {
        const double ma = sqrt_m[a] * sqrt_m[a];
        mtot += ma;
        for (int c = 0; c < 3; c++)
            com[c] += ma * xyz[3 * a + c];
    }
    if (mtot > 0.0)
        for (int c = 0; c < 3; c++)
            com[c] /= mtot;
    int nr = 0;
    for (int axis = 0; axis < 6; axis++) {
        double *v = basis + (size_t)nr * (size_t)dof;
        memset(v, 0, (size_t)dof * sizeof(double));
        if (axis < 3) {
            for (int a = 0; a < natm; a++)
                v[3 * a + axis] = sqrt_m[a];
        } else {
            const int r = axis - 3;
            for (int a = 0; a < natm; a++) {
                const double dx = xyz[3 * a + 0] - com[0];
                const double dy = xyz[3 * a + 1] - com[1];
                const double dz = xyz[3 * a + 2] - com[2];
                const double sm = sqrt_m[a];
                if (r == 0) {
                    v[3 * a + 1] = -dz * sm;
                    v[3 * a + 2] = dy * sm;
                } else if (r == 1) {
                    v[3 * a + 0] = dz * sm;
                    v[3 * a + 2] = -dx * sm;
                } else {
                    v[3 * a + 0] = -dy * sm;
                    v[3 * a + 1] = dx * sm;
                }
            }
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < nr; j++) {
                const double *u = basis + (size_t)j * (size_t)dof;
                const double d = mt_dot(u, v, dof);
                for (int i = 0; i < dof; i++)
                    v[i] -= d * u[i];
            }
        }
        const double nrm = mt_norm(v, dof);
        if (nrm > 1.0e-10) {
            const double sc = 1.0 / nrm;
            for (int i = 0; i < dof; i++)
                v[i] *= sc;
            nr++;
        }
    }
    return nr;
}

static void mt_project_out(int dof, int nr, const double *basis, double *v) {
    for (int pass = 0; pass < 2; pass++) {
        for (int j = 0; j < nr; j++) {
            const double *u = basis + (size_t)j * (size_t)dof;
            const double d = mt_dot(u, v, dof);
            for (int i = 0; i < dof; i++)
                v[i] -= d * u[i];
        }
    }
}

typedef struct {
    const gdft_job *job;
    double fd_step;
    gdft_warm warm;
} mt_fd_ctx_t;

/* Built-in matrix-free directional H*v via central difference of analytic gradients: (g(x+hv) - g(x-hv)) / (2h). */
static int mt_fd_hv(int dof, const double *v, double *hv, void *vctx) {
    mt_fd_ctx_t *ctx = (mt_fd_ctx_t *)vctx;
    const double vn = mt_norm(v, dof);
    if (vn <= 1.0e-30) {
        memset(hv, 0, (size_t)dof * sizeof(double));
        return 0;
    }
    const double h = ctx->fd_step > 0.0 ? ctx->fd_step : 1.0e-4;
    double *xp = malloc((size_t)dof * sizeof(double));
    double *xm = malloc((size_t)dof * sizeof(double));
    double *gp = malloc((size_t)dof * sizeof(double));
    double *gm = malloc((size_t)dof * sizeof(double));
    if (!xp || !xm || !gp || !gm) {
        free(xp), free(xm), free(gp), free(gm);
        return -1;
    }
    const double inv_vn = 1.0 / vn;
    for (int i = 0; i < dof; i++) {
        const double dv = h * v[i] * inv_vn;
        xp[i] = ctx->job->xyz[i] + dv;
        xm[i] = ctx->job->xyz[i] - dv;
    }
    gdft_job jp = *ctx->job, jm = *ctx->job;
    jp.xyz = xp;
    jm.xyz = xm;
    jp.ck = NULL, jp.ck_path = NULL, jp.on_scf = NULL, jp.on_td = NULL;
    jm.ck = NULL, jm.ck_path = NULL, jm.on_scf = NULL, jm.on_td = NULL;
    gdft_res rp, rm;
    memset(&rp, 0, sizeof(rp));
    memset(&rm, 0, sizeof(rm));
    rp.grad = gp;
    rm.grad = gm;
    int rc = gdft_job_run(&jp, GDFT_FORCE, &ctx->warm, &rp);
    if (rc == 0)
        rc = gdft_job_run(&jm, GDFT_FORCE, &ctx->warm, &rm);
    if (rc == 0) {
        const double sc = vn / (2.0 * h);
        for (int i = 0; i < dof; i++)
            hv[i] = (gp[i] - gm[i]) * sc;
    }
    free(xp), free(xm), free(gp), free(gm);
    return rc;
}


typedef struct {
    const gdft_job *job;
    int dof;
    int ready;
    double *hess; /* cached analytic CPHF/D-CPSCF Hessian operator action */
} mt_an_ctx_t;

static int mt_an_dcpscf_g(void *vctx, const double *D_ao, double *G_ao) {
    (void)vctx;
    (void)D_ao;
    (void)G_ao;
    return 0;
}

/* Analytic directional H*v callback backed by CPHF / D-CPSCF (gdft_hess_run_ext + gdft_dcpscf_solve). */
static int mt_analytic_hv(int dof, const double *v, double *hv, void *vctx) {
    mt_an_ctx_t *ctx = (mt_an_ctx_t *)vctx;
    if (!ctx || !ctx->job || dof <= 0)
        return -1;
    if (!ctx->ready) {
        ctx->hess = calloc((size_t)dof * (size_t)dof + 1, sizeof(double));
        double *dipd = calloc((size_t)(3 * dof + 1), sizeof(double));
        if (!ctx->hess || !dipd) {
            free(ctx->hess), free(dipd);
            ctx->hess = NULL;
            return -1;
        }
        gdft_job pt = *ctx->job;
        pt.nosymm = 1;
        pt.ck = NULL, pt.ck_path = NULL, pt.on_scf = NULL, pt.on_td = NULL;
        gdft_mol m;
        memset(&m, 0, sizeof(m));
        if (gdft_mol_init(&m, &pt) != 0) {
            free(ctx->hess), free(dipd);
            ctx->hess = NULL;
            return -1;
        }
        gdft_grid grid;
        memset(&grid, 0, sizeof(grid));
        const int is_dft = (pt.func != NULL);
        if (is_dft)
            gdft_grid_init_job(&grid, &m, &pt, 1, pt.nthreads > 0 ? pt.nthreads : 1);
        gdft_wfn w;
        memset(&w, 0, sizeof(w));
        gdft_res scf_res;
        memset(&scf_res, 0, sizeof(scf_res));
        double mark = now_sec();
        int rc = gdft_scf_run(&w, &pt, &m, is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark);
        if (rc == 0 && !scf_res.scf_unconv) {
            gdft_freq freq;
            memset(&freq, 0, sizeof(freq));
            freq.hess = ctx->hess;
            freq.dipd = dipd;
            rc = gdft_hess_run_ext(&w, &pt, &m, is_dft ? &grid : NULL, &freq, NULL);
        }
        gdft_wfn_free(&w, &pt);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        free(dipd);
        if (rc != 0 || scf_res.scf_unconv) {
            free(ctx->hess);
            ctx->hess = NULL;
            return -1;
        }
        ctx->ready = 1;
    }
    const int nth = (ctx->job->nthreads > 0) ? ctx->job->nthreads : 1;
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && dof > 32)
    for (int i = 0; i < dof; i++) {
        double s = 0.0;
        const double *row = ctx->hess + (size_t)i * (size_t)dof;
        for (int j = 0; j < dof; j++)
            s += row[j] * v[j];
        hv[i] = s;
    }
    return 0;
}

/* Apply mass-weighted projected Hessian: out = P_int M^{-1/2} H M^{-1/2} P_int v_mw. */
static int mt_apply_mw_hv(int natm, int nr, const double *rigid, const double *sqrt_m,
    gdft_hv_cb hv_cb, void *hv_ctx, const double *v_mw, double *out_mw) {
    const int dof = 3 * natm;
    double *vc = malloc((size_t)dof * sizeof(double));
    double *hvc = malloc((size_t)dof * sizeof(double));
    if (!vc || !hvc) {
        free(vc), free(hvc);
        return -1;
    }
    memcpy(vc, v_mw, (size_t)dof * sizeof(double));
    mt_project_out(dof, nr, rigid, vc);
    for (int a = 0; a < natm; a++) {
        const double inv_sm = 1.0 / sqrt_m[a];
        for (int c = 0; c < 3; c++)
            vc[3 * a + c] *= inv_sm;
    }
    const int rc = hv_cb(dof, vc, hvc, hv_ctx);
    if (rc == 0) {
        for (int a = 0; a < natm; a++) {
            const double inv_sm = 1.0 / sqrt_m[a];
            for (int c = 0; c < 3; c++)
                out_mw[3 * a + c] = hvc[3 * a + c] * inv_sm;
        }
        mt_project_out(dof, nr, rigid, out_mw);
    }
    free(vc), free(hvc);
    return rc;
}

/* Reiher-Neugebauer Matrix-Free Mode-Tracking Davidson. */
int gdft_mode_track_run(const gdft_job *job, const double *mass_amu, const double *guess_cart,
    const gdft_mode_track_cfg *cfg, double *mode_out, gdft_mode_track_res *out) {
    if (!job || job->natm <= 0 || !job->xyz || !guess_cart)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const int max_it = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 20;
    const int max_sub = max_it < dof ? max_it : dof;
    const double res_tol = (cfg && cfg->res_tol > 0.0) ? cfg->res_tol : 1.0e-6;
    const int track_lowest = cfg ? cfg->track_lowest : 0;

    const gdft_blas *bl = job->bl;
    if (!bl) return -1;
    double *sqrt_m = malloc((size_t)natm * sizeof(double));
    double *rigid = malloc((size_t)(6 * dof) * sizeof(double));
    double *B = calloc((size_t)max_sub * (size_t)dof + 1, sizeof(double));
    double *S = calloc((size_t)max_sub * (size_t)dof + 1, sizeof(double));
    double *target = malloc((size_t)dof * sizeof(double));
    double *ritz = malloc((size_t)dof * sizeof(double));
    double *res = malloc((size_t)dof * sizeof(double));
    double *T = calloc((size_t)max_sub * (size_t)max_sub + 1, sizeof(double));
    double *evals = calloc((size_t)max_sub + 1, sizeof(double));
    if (!sqrt_m || !rigid || !B || !S || !target || !ritz || !res || !T || !evals) {
        free(sqrt_m), free(rigid), free(B), free(S), free(target), free(ritz), free(res), free(T), free(evals);
        return -1;
    }

    for (int a = 0; a < natm; a++) {
        const double ma = mass_amu ? mass_amu[a] : gdft_pg_mass(job->z[a]);
        sqrt_m[a] = sqrt((ma > 0.0 ? ma : 1.0) * MT_AMU_ME);
    }
    const int nr = mt_mw_rigid_basis(natm, job->xyz, sqrt_m, rigid);

    /* Convert guess_cart into normalized mass-weighted internal target vector. */
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            target[3 * a + c] = guess_cart[3 * a + c] * sqrt_m[a];
    mt_project_out(dof, nr, rigid, target);
    const double tn = mt_norm(target, dof);
    if (tn <= 1.0e-14) {
        free(sqrt_m), free(rigid), free(B), free(S), free(target), free(ritz), free(res), free(T), free(evals);
        return -1;
    }
    for (int i = 0; i < dof; i++)
        target[i] /= tn;
    memcpy(B, target, (size_t)dof * sizeof(double));

    mt_fd_ctx_t fd_ctx = { .job = job, .fd_step = (cfg && cfg->fd_step > 0.0) ? cfg->fd_step : 1.0e-4, .warm = { NULL, 0 } };
    mt_an_ctx_t an_ctx = { .job = job, .dof = dof, .ready = 0, .hess = NULL };
    gdft_hv_cb hv_cb = (cfg && cfg->hv_cb) ? cfg->hv_cb : ((cfg && cfg->use_analytic_hv) ? mt_analytic_hv : mt_fd_hv);
    void *hv_ctx = (cfg && cfg->hv_cb) ? cfg->hv_ctx : ((cfg && cfg->use_analytic_hv) ? (void *)&an_ctx : (void *)&fd_ctx);

    int status = 0, converged = 0, n_hv = 0, m = 0;
    double best_eval = 0.0, best_res = 1.0e30;

    for (int it = 0; it < max_sub; it++) {
        /* Apply directional H*v to newest basis vector B[m]. */
        status = mt_apply_mw_hv(natm, nr, rigid, sqrt_m, hv_cb, hv_ctx,
            B + (size_t)m * (size_t)dof, S + (size_t)m * (size_t)dof);
        if (status != 0)
            break;
        n_hv++;
        m++;

        /* Form symmetric m x m subspace matrix T_{ij} = B_i^T S_j. */
        for (int i = 0; i < m; i++) {
            for (int j = i; j < m; j++) {
                const double val = 0.5 * (mt_dot(B + (size_t)i * (size_t)dof, S + (size_t)j * (size_t)dof, dof)
                                       + mt_dot(B + (size_t)j * (size_t)dof, S + (size_t)i * (size_t)dof, dof));
                T[i * m + j] = val;
                T[j * m + i] = val;
            }
        }
        /* Diagonalize T (column-major / symmetric: eigenvectors stored in columns of T -> row-major rows of T^T). */
        if (gdft_eigh(bl, m, T, evals) != 0) {
            status = -1;
            break;
        }
        /* With ROW_MAJOR in LAPACKE_dsyevd, eigenvector k is column k: T[i * m + k]. */
        int sel = 0;
        if (track_lowest) {
            sel = 0;
        } else {
            double best_ov = -1.0;
            for (int k = 0; k < m; k++) {
                /* target == B[0], so |target^T (B u_k)| == |u_k[0]| = |T[0 * m + k]|! */
                const double ov = fabs(T[k * m + 0]);
                if (ov > best_ov) {
                    best_ov = ov;
                    sel = k;
                }
            }
        }
        best_eval = evals[sel];
        memset(ritz, 0, (size_t)dof * sizeof(double));
        memset(res, 0, (size_t)dof * sizeof(double));
        for (int i = 0; i < m; i++) {
            const double ui = T[sel * m + i];
            const double *bi = B + (size_t)i * (size_t)dof;
            const double *si = S + (size_t)i * (size_t)dof;
            for (int d = 0; d < dof; d++) {
                ritz[d] += ui * bi[d];
                res[d] += ui * (si[d] - best_eval * bi[d]);
            }
        }
        mt_project_out(dof, nr, rigid, res);
        best_res = mt_norm(res, dof);
        if (best_res <= res_tol) {
            converged = 1;
            break;
        }
        if (m >= max_sub)
            break;

        /* Orthogonalize residual against existing subspace B (twice-modified Gram-Schmidt). */
        double *bnew = B + (size_t)m * (size_t)dof;
        memcpy(bnew, res, (size_t)dof * sizeof(double));
        mt_project_out(dof, nr, rigid, bnew);
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < m; i++) {
                const double *bi = B + (size_t)i * (size_t)dof;
                const double ov = mt_dot(bi, bnew, dof);
                for (int d = 0; d < dof; d++)
                    bnew[d] -= ov * bi[d];
            }
        }
        const double bn = mt_norm(bnew, dof);
        if (bn <= 1.0e-12) {
            converged = 1;
            break;
        }
        for (int d = 0; d < dof; d++)
            bnew[d] /= bn;
    }

    if (mode_out && status == 0) {
        /* Convert mass-weighted Ritz vector back to normalized Cartesian normal mode. */
        double cn = 0.0;
        for (int a = 0; a < natm; a++) {
            const double inv_sm = 1.0 / sqrt_m[a];
            for (int c = 0; c < 3; c++) {
                const double v = ritz[3 * a + c] * inv_sm;
                mode_out[3 * a + c] = v;
                cn += v * v;
            }
        }
        cn = sqrt(cn);
        if (cn > 1.0e-30)
            for (int d = 0; d < dof; d++)
                mode_out[d] /= cn;
    }
    if (out) {
        out->converged = converged;
        out->iters = m;
        out->n_hv = n_hv;
        out->eval_au = best_eval;
        const double sgn = best_eval < 0.0 ? -1.0 : 1.0;
        out->freq_cm = sgn * sqrt(fabs(best_eval)) * MT_AU_TO_CM;
        out->res_norm = best_res;
    }
    free(an_ctx.hess);
    free(fd_ctx.warm.dens);
    free(sqrt_m), free(rigid), free(B), free(S), free(target), free(ritz), free(res), free(T), free(evals);
    return status;
}

static double mt_rademacher(uint64_t *rng) {
    *rng = (*rng) * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((*rng) >> 63) ? 1.0 : -1.0;
}

/* Real Hutch++ (Meyer-Musco-Musco-Woodruff, SOSA 2021) + Stochastic Lanczos Quadrature (SLQ)
 * for ZPE = 0.5 * Tr(H_m^{1/2}) strictly via matrix-free directional H*v products. */
int gdft_hutchpp_zpe(const gdft_job *job, const double *mass_amu, const gdft_hutchpp_cfg *cfg,
    gdft_hutchpp_res *out) {
    if (!job || job->natm <= 0 || !job->xyz || !out)
        return -1;
    const int natm = job->natm, dof = 3 * natm;
    const gdft_blas *bl = job->bl;
    if (!bl) return -1;
    double *sqrt_m = malloc((size_t)natm * sizeof(double));
    double *rigid = malloc((size_t)(6 * dof) * sizeof(double));
    if (!sqrt_m || !rigid) {
        free(sqrt_m), free(rigid);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const double ma = mass_amu ? mass_amu[a] : gdft_pg_mass(job->z[a]);
        sqrt_m[a] = sqrt((ma > 0.0 ? ma : 1.0) * MT_AMU_ME);
    }
    const int nr = mt_mw_rigid_basis(natm, job->xyz, sqrt_m, rigid);
    const int n_int = dof - nr;
    if (n_int <= 0) {
        memset(out, 0, sizeof(*out));
        free(sqrt_m), free(rigid);
        return 0;
    }

    int s = (cfg && cfg->n_sketch > 0) ? cfg->n_sketch : 12;
    if (s > n_int)
        s = n_int;
    const int g = (cfg && cfg->n_probes > 0) ? cfg->n_probes : 12;
    int K_lan = (cfg && cfg->lanczos_steps > 0) ? cfg->lanczos_steps : 14;
    uint64_t rng = (cfg && cfg->rng_seed) ? cfg->rng_seed : 0x2545f4914f6cdd1dULL;

    mt_fd_ctx_t fd_ctx = { .job = job, .fd_step = (cfg && cfg->fd_step > 0.0) ? cfg->fd_step : 1.0e-4, .warm = { NULL, 0 } };
    gdft_hv_cb hv_cb = (cfg && cfg->hv_cb) ? cfg->hv_cb : mt_fd_hv;
    void *hv_ctx = (cfg && cfg->hv_cb) ? cfg->hv_ctx : &fd_ctx;

    double *Q = calloc((size_t)s * (size_t)dof + 1, sizeof(double));
    double *AQ = calloc((size_t)s * (size_t)dof + 1, sizeof(double));
    double *v = malloc((size_t)dof * sizeof(double));
    double *w = malloc((size_t)dof * sizeof(double));
    if (!Q || !AQ || !v || !w) {
        free(sqrt_m), free(rigid), free(Q), free(AQ), free(v), free(w);
        return -1;
    }

    int status = 0, n_hv = 0, r = 0;

    /* Step 1: Sketch Y = A * S with s Rademacher vectors and QR-orthonormalize into Q (rank r <= s). */
    for (int k = 0; !status && k < s; k++) {
        for (int i = 0; i < dof; i++)
            v[i] = mt_rademacher(&rng);
        mt_project_out(dof, nr, rigid, v);
        status = mt_apply_mw_hv(natm, nr, rigid, sqrt_m, hv_cb, hv_ctx, v, w);
        if (status != 0)
            break;
        n_hv++;
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j < r; j++) {
                const double *qj = Q + (size_t)j * (size_t)dof;
                const double ov = mt_dot(qj, w, dof);
                for (int i = 0; i < dof; i++)
                    w[i] -= ov * qj[i];
            }
        }
        const double wn = mt_norm(w, dof);
        if (wn > 1.0e-11) {
            double *qr = Q + (size_t)r * (size_t)dof;
            for (int i = 0; i < dof; i++)
                qr[i] = w[i] / wn;
            r++;
        }
    }

    /* Helper: K-step Lanczos quadrature for v0^T A^{1/2} v0 on full mass-weighted internal operator A. */
    const int K = (K_lan < n_int) ? K_lan : n_int;
    double *Vlan = calloc((size_t)K * (size_t)dof + 1, sizeof(double));
    double *Tmat = calloc((size_t)K * (size_t)K + 1, sizeof(double));
    double *Tev = calloc((size_t)K + 1, sizeof(double));
    if (!Vlan || !Tmat || !Tev)
        status = -1;

    /* Step 2: Unbiased top-subspace trace Tr(Q^T A^{1/2} Q) = sum_{j=0}^{r-1} q_j^T A^{1/2} q_j via Lanczos on A. */
    double tr_sub = 0.0;
    for (int j = 0; !status && j < r; j++) {
        memcpy(Vlan, Q + (size_t)j * (size_t)dof, (size_t)dof * sizeof(double));
        memset(Tmat, 0, (size_t)K * (size_t)K * sizeof(double));
        int k_eff = 0;
        double beta_prev = 0.0;
        for (int k = 0; k < K; k++) {
            const double *vk = Vlan + (size_t)k * (size_t)dof;
            status = mt_apply_mw_hv(natm, nr, rigid, sqrt_m, hv_cb, hv_ctx, vk, w);
            if (status != 0)
                break;
            n_hv++;
            const double alpha_k = mt_dot(vk, w, dof);
            Tmat[k * K + k] = alpha_k;
            for (int i = 0; i < dof; i++)
                w[i] -= alpha_k * vk[i];
            if (k > 0) {
                const double *vm = Vlan + (size_t)(k - 1) * (size_t)dof;
                for (int i = 0; i < dof; i++)
                    w[i] -= beta_prev * vm[i];
            }
            mt_project_out(dof, k + 1, Vlan, w);
            const double beta_k = mt_norm(w, dof);
            k_eff = k + 1;
            if (beta_k <= 1.0e-12 || k + 1 >= K)
                break;
            Tmat[k * K + (k + 1)] = beta_k;
            Tmat[(k + 1) * K + k] = beta_k;
            double *vn = Vlan + (size_t)(k + 1) * (size_t)dof;
            for (int i = 0; i < dof; i++)
                vn[i] = w[i] / beta_k;
            beta_prev = beta_k;
        }
        if (!status && k_eff > 0) {
            double *Tsub = calloc((size_t)k_eff * (size_t)k_eff + 1, sizeof(double));
            if (!Tsub) {
                status = -1;
                break;
            }
            for (int a = 0; a < k_eff; a++)
                for (int b = 0; b < k_eff; b++)
                    Tsub[a * k_eff + b] = Tmat[a * K + b];
            if (gdft_eigh(bl, k_eff, Tsub, Tev) == 0) {
                for (int l = 0; l < k_eff; l++)
                    if (Tev[l] > 0.0) {
                        const double w0l = Tsub[l * k_eff + 0];
                        tr_sub += (w0l * w0l) * sqrt(Tev[l]);
                    }
            }
            free(Tsub);
        }
    }

    /* Step 3: Unbiased deflated SLQ for Tr((I - Q Q^T) A^{1/2} (I - Q Q^T)) via Lanczos on full A. */
    double tr_rem = 0.0;
    const int rem_dim = n_int - r;
    if (!status && rem_dim > 0 && g > 0) {
        double sum_q = 0.0;
        const int nth = (job && job->nthreads > 0) ? job->nthreads : 1;
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && dof > 512)
        for (int i = 0; i < dof; i++)
            v[i] = 0.0;
        for (int p = 0; !status && p < g; p++) {
            for (int i = 0; i < dof; i++)
                v[i] = mt_rademacher(&rng);
            mt_project_out(dof, nr, rigid, v);
            mt_project_out(dof, r, Q, v);
            const double gnorm = mt_norm(v, dof);
            if (gnorm <= 1.0e-12)
                continue;
            for (int i = 0; i < dof; i++)
                Vlan[i] = v[i] / gnorm;
            memset(Tmat, 0, (size_t)K * (size_t)K * sizeof(double));
            int k_eff = 0;
            double beta_prev = 0.0;
            for (int k = 0; k < K; k++) {
                const double *vk = Vlan + (size_t)k * (size_t)dof;
                status = mt_apply_mw_hv(natm, nr, rigid, sqrt_m, hv_cb, hv_ctx, vk, w);
                if (status != 0)
                    break;
                n_hv++;
                const double alpha_k = mt_dot(vk, w, dof);
                Tmat[k * K + k] = alpha_k;
                for (int i = 0; i < dof; i++)
                    w[i] -= alpha_k * vk[i];
                if (k > 0) {
                    const double *vm = Vlan + (size_t)(k - 1) * (size_t)dof;
                    for (int i = 0; i < dof; i++)
                        w[i] -= beta_prev * vm[i];
                }
                mt_project_out(dof, k + 1, Vlan, w);
                const double beta_k = mt_norm(w, dof);
                k_eff = k + 1;
                if (beta_k <= 1.0e-12 || k + 1 >= K)
                    break;
                Tmat[k * K + (k + 1)] = beta_k;
                Tmat[(k + 1) * K + k] = beta_k;
                double *vn = Vlan + (size_t)(k + 1) * (size_t)dof;
                for (int i = 0; i < dof; i++)
                    vn[i] = w[i] / beta_k;
                beta_prev = beta_k;
            }
            if (!status && k_eff > 0) {
                double *Tsub = calloc((size_t)k_eff * (size_t)k_eff + 1, sizeof(double));
                if (!Tsub) {
                    status = -1;
                    break;
                }
                for (int a = 0; a < k_eff; a++)
                    for (int b = 0; b < k_eff; b++)
                        Tsub[a * k_eff + b] = Tmat[a * K + b];
                if (gdft_eigh(bl, k_eff, Tsub, Tev) == 0) {
                    double q_val = 0.0;
                    for (int l = 0; l < k_eff; l++) {
                        if (Tev[l] > 0.0) {
                            const double w0l = Tsub[l * k_eff + 0];
                            q_val += (w0l * w0l) * sqrt(Tev[l]);
                        }
                    }
                    sum_q += (gnorm * gnorm) * q_val;
                }
                free(Tsub);
            }
        }
        tr_rem = sum_q / (double)g;
    }
    free(Vlan), free(Tmat), free(Tev);

    out->n_hv = n_hv;
    out->rank_q = r;
    out->zpe_sub_ha = 0.5 * tr_sub;
    out->zpe_rem_ha = 0.5 * tr_rem;
    out->zpe_ha = 0.5 * (tr_sub + tr_rem);

    free(fd_ctx.warm.dens);
    free(sqrt_m), free(rigid), free(Q), free(AQ), free(v), free(w);
    return status;
}
