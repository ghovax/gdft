/* Ring-Polymer Instanton (RP-Instanton) Quantum Tunneling Rates & Splittings
 * (Richardson, JCP 144, 114106, 2016; Int. Rev. Phys. Chem. 37, 171, 2018). */
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "gdft_arena.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _INST_PI = 3.14159265358979323846;
static const double _INST_KB_HA = 3.1668115634556e-6; /* Boltzmann constant in Ha/K */
static const double _INST_AU_S = 2.4188843265857e-17; /* 1 atomic unit of time in seconds */
static const double _INST_HA_CM = 219474.63136320;

/* Householder tridiagonalization + implicit QL with Wilkinson shift (ascending eigenvalues, eigenvector columns). */
static int inst_tridiag_ql(int n, const double *a_in, double *evals, double *evecs) {
    const gdft_mark am = gdft_arena_mark();
    double *e = gdft_take_zeros((size_t)n * sizeof(double));
    if (!e) {
        gdft_arena_free(am);
        return -1;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            evecs[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
    for (int i = n - 1; i > 0; i--) {
        const int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++)
                scale += fabs(evecs[i * n + k]);
            if (scale == 0.0) {
                e[i] = evecs[i * n + l];
            } else {
                for (int k = 0; k <= l; k++) {
                    evecs[i * n + k] /= scale;
                    h += evecs[i * n + k] * evecs[i * n + k];
                }
                double f = evecs[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                evecs[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    evecs[j * n + i] = evecs[i * n + j] / h;
                    g = 0.0;
                    for (int k = 0; k <= j; k++)
                        g += evecs[j * n + k] * evecs[i * n + k];
                    for (int k = j + 1; k <= l; k++)
                        g += evecs[k * n + j] * evecs[i * n + k];
                    e[j] = g / h;
                    f += e[j] * evecs[i * n + j];
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = evecs[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++)
                        evecs[j * n + k] -= (f * e[k] + g * evecs[i * n + k]);
                }
            }
        } else {
            e[i] = evecs[i * n + l];
        }
        evals[i] = h;
    }
    evals[0] = 0.0;
    e[0] = 0.0;
    for (int i = 0; i < n; i++) {
        if (evals[i] != 0.0) {
            for (int j = 0; j < i; j++) {
                double g = 0.0;
                for (int k = 0; k < i; k++)
                    g += evecs[i * n + k] * evecs[k * n + j];
                for (int k = 0; k < i; k++)
                    evecs[k * n + j] -= g * evecs[k * n + i];
            }
        }
        evals[i] = evecs[i * n + i];
        evecs[i * n + i] = 1.0;
        for (int j = 0; j < i; j++)
            evecs[j * n + i] = evecs[i * n + j] = 0.0;
    }
    for (int i = 1; i < n; i++)
        e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < n - 1; m++) {
                const double dd = fabs(evals[m]) + fabs(evals[m + 1]);
                if (fabs(e[m]) + dd == dd)
                    break;
            }
            if (m == l)
                break;
            if (++iter > 60) {
                gdft_arena_free(am);
                return -1;
            }
            double g = (evals[l + 1] - evals[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = evals[m] - evals[l] + e[l] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                const double f = s * e[i];
                const double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    evals[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = evals[i + 1] - p;
                r = (evals[i] - g) * s + 2.0 * c * b;
                p = s * r;
                evals[i + 1] = g + p;
                g = c * r - b;
                for (int k = 0; k < n; k++) {
                    const double fv = evecs[k * n + (i + 1)];
                    evecs[k * n + (i + 1)] = s * evecs[k * n + i] + c * fv;
                    evecs[k * n + i] = c * evecs[k * n + i] - s * fv;
                }
            }
            if (r == 0.0 && l < m)
                continue;
            evals[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    for (int i = 0; i < n - 1; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++)
            if (evals[j] < evals[best])
                best = j;
        if (best != i) {
            const double te = evals[i];
            evals[i] = evals[best];
            evals[best] = te;
            for (int r = 0; r < n; r++) {
                const double tv = evecs[r * n + i];
                evecs[r * n + i] = evecs[r * n + best];
                evecs[r * n + best] = tv;
            }
        }
    }
    gdft_arena_free(am);
    return 0;
}

void gdft_inst_res_free(gdft_inst_res *res) {
    if (!res)
        return;
    free(res->beads);
    memset(res, 0, sizeof(*res));
}

int gdft_instanton_run(const gdft_inst_cfg *cfg, gdft_inst_pes_fn pes_fn, void *pes_ctx, gdft_inst_res *out) {
    if (!cfg || !pes_fn || !out || cfg->dof <= 0 || cfg->n_beads < 4 || !cfg->mass || !cfg->x_ts
        || cfg->temp_k <= 0.0)
        return -1;
    memset(out, 0, sizeof(*out));
    const int d = cfg->dof;
    const int P = (cfg->n_beads % 2 == 0) ? cfg->n_beads : (cfg->n_beads + 1);
    const int N = P * d;
    const int max_iter = cfg->max_iter > 0 ? cfg->max_iter : 120;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    const double tol = cfg->tol > 0.0 ? cfg->tol : 1e-8;
    const double beta = 1.0 / (_INST_KB_HA * cfg->temp_k);
    const double beta_p = beta / (double)P;
    const double k_spr = 1.0 / (beta_p * beta_p);

    /* Evaluate barrier TS energy and unstable mode frequency to determine crossover temperature T_c. */
    double v_ts = 0.0;
    double *g_ts = calloc((size_t)d, sizeof(double));
    double *h_ts = calloc((size_t)(d * d), sizeof(double));
    double *h_mw = calloc((size_t)(d * d), sizeof(double));
    double *ev_ts = calloc((size_t)d, sizeof(double));
    double *vec_ts = calloc((size_t)(d * d), sizeof(double));
    double *sqrt_m = calloc((size_t)d, sizeof(double));
    double *inv_sm = calloc((size_t)d, sizeof(double));
    if (!g_ts || !h_ts || !h_mw || !ev_ts || !vec_ts || !sqrt_m || !inv_sm) {
        free(g_ts), free(h_ts), free(h_mw), free(ev_ts), free(vec_ts), free(sqrt_m), free(inv_sm);
        return -1;
    }
    for (int j = 0; j < d; j++) {
        sqrt_m[j] = sqrt(cfg->mass[j]);
        inv_sm[j] = 1.0 / sqrt_m[j];
    }
    if (pes_fn(d, cfg->x_ts, &v_ts, g_ts, h_ts, pes_ctx) != 0) {
        free(g_ts), free(h_ts), free(h_mw), free(ev_ts), free(vec_ts), free(sqrt_m), free(inv_sm);
        return -1;
    }
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++)
            h_mw[i * d + j] = h_ts[i * d + j] * inv_sm[i] * inv_sm[j];
    inst_tridiag_ql(d, h_mw, ev_ts, vec_ts);
    const double w_ts = ev_ts[0] < 0.0 ? sqrt(-ev_ts[0]) : 1e-4;
    const double t_cross = w_ts / (2.0 * _INST_PI * _INST_KB_HA);

    /* Classical harmonic TST rate at temperature T. */
    const double dv_ts = v_ts - cfg->v_react;
    double k_cl_au = (1.0 / (2.0 * _INST_PI * beta)) * exp(-beta * dv_ts);
    if (cfg->w_react_prod > 0.0) {
        double prod_pos = 1.0;
        for (int j = 1; j < d; j++)
            if (ev_ts[j] > 1e-12)
                prod_pos *= sqrt(ev_ts[j]);
        k_cl_au = (cfg->w_react_prod / (2.0 * _INST_PI * prod_pos)) * exp(-beta * dv_ts);
    }

    /* Initialize closed ring polymer spread along the unstable TS mode: x_k = x_ts + amp * cos(2*pi*k/P) * mode. */
    double *y = calloc((size_t)N, sizeof(double));
    double *x_all = calloc((size_t)N, sizeof(double));
    double *v_all = calloc((size_t)P, sizeof(double));
    double *g_all = calloc((size_t)N, sizeof(double));
    double *h_all = calloc((size_t)(P * d * d), sizeof(double));
    double *grad_u = calloc((size_t)N, sizeof(double));
    double *hess_u = calloc((size_t)N * (size_t)N, sizeof(double));
    double *evals = calloc((size_t)N, sizeof(double));
    double *evecs = calloc((size_t)N * (size_t)N, sizeof(double));
    double *step_y = calloc((size_t)N, sizeof(double));
    if (!y || !x_all || !v_all || !g_all || !h_all || !grad_u || !hess_u || !evals || !evecs || !step_y) {
        free(g_ts), free(h_ts), free(h_mw), free(ev_ts), free(vec_ts), free(sqrt_m), free(inv_sm);
        free(y), free(x_all), free(v_all), free(g_all), free(h_all), free(grad_u), free(hess_u), free(evals), free(evecs), free(step_y);
        return -1;
    }

    const double amp = cfg->init_spread > 0.0 ? cfg->init_spread : 0.5;
    for (int k = 0; k < P; k++) {
        const double phase = cos(2.0 * _INST_PI * (double)k / (double)P);
        for (int j = 0; j < d; j++) {
            const double dir = cfg->ts_mode ? cfg->ts_mode[j] : (vec_ts[j * d + 0] * inv_sm[j]);
            const double xkj = cfg->x_ts[j] + amp * phase * dir;
            y[k * d + j] = sqrt_m[j] * xkj;
        }
    }

    /* First-order saddle optimization of ring-polymer potential U_P(y) via exact eigenmode-following Newton-Raphson. */
    int converged = 0, iters = 0;
    double action_s = 0.0, b_norm = 0.0;
    double sm_avg = 0.0;
    for (int j = 0; j < d; j++)
        sm_avg += sqrt_m[j];
    sm_avg /= (double)d;
    const double max_step = 0.35 * sm_avg * sqrt((double)P);
    int status = 0;

    for (int it = 0; it < max_iter; it++) {
        iters = it + 1;
        for (int k = 0; k < P; k++)
            for (int j = 0; j < d; j++)
                x_all[k * d + j] = y[k * d + j] * inv_sm[j];

        /* Evaluate all P beads in parallel. */
        int err_flag = 0;
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && P > 2)
        for (int k = 0; k < P; k++) {
            if (pes_fn(d, x_all + k * d, &v_all[k], g_all + k * d, h_all + (size_t)k * (size_t)(d * d), pes_ctx) != 0)
                err_flag = 1;
        }
        if (err_flag) {
            status = -1;
            break;
        }

        /* Compute Euclidean action S_P, cyclic norm B_P, mass-weighted gradient grad_u, and Hessian hess_u. */
        b_norm = 0.0;
        double sum_v = 0.0;
        memset(hess_u, 0, (size_t)N * (size_t)N * sizeof(double));
        for (int k = 0; k < P; k++) {
            const int km = (k + P - 1) % P;
            const int kp = (k + 1) % P;
            sum_v += (v_all[k] - cfg->v_react);
            for (int j = 0; j < d; j++) {
                const double yk = y[k * d + j];
                const double ym = y[km * d + j];
                const double yp = y[kp * d + j];
                const double dy = yk - ym;
                b_norm += dy * dy;
                grad_u[k * d + j] = k_spr * (2.0 * yk - ym - yp) + g_all[k * d + j] * inv_sm[j];
                /* Spring Hessian contributions. */
                hess_u[(k * d + j) * N + (k * d + j)] += 2.0 * k_spr;
                hess_u[(k * d + j) * N + (km * d + j)] -= k_spr;
                hess_u[(k * d + j) * N + (kp * d + j)] -= k_spr;
            }
            const double *hk = h_all + (size_t)k * (size_t)(d * d);
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                    hess_u[(k * d + i) * N + (k * d + j)] += hk[i * d + j] * inv_sm[i] * inv_sm[j];
        }
        action_s = 0.5 * b_norm / beta_p + beta_p * sum_v;

        double gmax = 0.0;
        for (int i = 0; i < N; i++) {
            const double a = fabs(grad_u[i]);
            if (a > gmax)
                gmax = a;
        }

        if (inst_tridiag_ql(N, hess_u, evals, evecs) != 0) {
            status = -1;
            break;
        }

        if (gmax < tol && evals[0] < 0.0) {
            converged = 1;
            break;
        }

        /* Identify the cyclic permutation mode (largest overlap with y_k - y_{k-1}) so Newton step skips it. */
        int cyc_idx = -1;
        if (b_norm > 1e-8) {
            double best_ov = 0.0;
            const double inv_sb = 1.0 / sqrt(b_norm);
            for (int m = 1; m < N; m++) {
                double ov = 0.0;
                for (int k = 0; k < P; k++) {
                    const int km = (k + P - 1) % P;
                    for (int j = 0; j < d; j++)
                        ov += evecs[(k * d + j) * N + m] * (y[k * d + j] - y[km * d + j]) * inv_sb;
                }
                if (fabs(ov) > best_ov) {
                    best_ov = fabs(ov);
                    cyc_idx = m;
                }
            }
            if (best_ov < 0.5)
                cyc_idx = -1;
        }

        /* Exact P-RFO eigenmode-following step: maximize along mode 0, minimize along modes >= 1, skip cyc_idx. */
        memset(step_y, 0, (size_t)N * sizeof(double));
        for (int m = 0; m < N; m++) {
            if (m == cyc_idx && fabs(evals[m]) < 1e-4)
                continue;
            double proj = 0.0;
            for (int i = 0; i < N; i++)
                proj += evecs[i * N + m] * grad_u[i];
            const double lam = evals[m];
            double denom;
            if (m == 0) {
                const double lam_p = 0.5 * (lam + sqrt(lam * lam + 4.0 * proj * proj));
                denom = lam - lam_p;
                if (fabs(denom) < 1e-12)
                    denom = -1e-6;
            } else {
                const double lam_n = 0.5 * (lam - sqrt(lam * lam + 4.0 * proj * proj));
                denom = (lam > 1e-8) ? lam : (lam - lam_n + 1e-6);
            }
            const double coef = -proj / denom;
            for (int i = 0; i < N; i++)
                step_y[i] += coef * evecs[i * N + m];
        }
        double snorm = 0.0;
        for (int i = 0; i < N; i++)
            snorm += step_y[i] * step_y[i];
        snorm = sqrt(snorm);
        if (snorm > max_step) {
            const double sc = max_step / snorm;
            for (int i = 0; i < N; i++)
                step_y[i] *= sc;
        }
        for (int i = 0; i < N; i++)
            y[i] += step_y[i];
    }

    if (!status) {
        /* Identify the cyclic permutation zero mode (mode with largest overlap with y_k - y_{k-1}). */
        double *u_cyc = calloc((size_t)N, sizeof(double));
        int zero_idx = 1;
        if (u_cyc && b_norm > 1e-14) {
            const double inv_sb = 1.0 / sqrt(b_norm);
            for (int k = 0; k < P; k++) {
                const int km = (k + P - 1) % P;
                for (int j = 0; j < d; j++)
                    u_cyc[k * d + j] = (y[k * d + j] - y[km * d + j]) * inv_sb;
            }
            double best_ov = -1.0;
            for (int m = 1; m < N; m++) {
                double ov = 0.0;
                for (int i = 0; i < N; i++)
                    ov += evecs[i * N + m] * u_cyc[i];
                if (fabs(ov) > best_ov) {
                    best_ov = fabs(ov);
                    zero_idx = m;
                }
            }
        }
        free(u_cyc);

        /* Exact ring-polymer instanton fluctuation determinant:
         * k_inst * Q_r = (1 / beta_P) * sqrt(B_P / (2*pi*beta_P)) / prod_{m != zero} (beta_P * sqrt(|eta_m|)) * exp(-S_P). */
        double log_det = 0.0;
        for (int m = 0; m < N; m++) {
            if (m == zero_idx)
                continue;
            const double am = fabs(evals[m]);
            if (am > 1e-14)
                log_det += log(beta_p * sqrt(am));
        }
        double k_inst_au = 0.0;
        if (b_norm > 1e-14 && evals[0] < 0.0) {
            double log_k = -log(beta_p) + 0.5 * log(b_norm / (2.0 * _INST_PI * beta_p)) - log_det - action_s;
            if (cfg->w_react_prod > 0.0) {
                /* Divide by harmonic reactant partition function Q_r = prod_j (1 / (2 sinh(beta w_j / 2)))
                 * -> in low-T limit Q_r ~ exp(-beta*ZPE) / 1, here scale by w_react_prod * beta for 1D-like consistency. */
                log_k += log(cfg->w_react_prod * beta);
            }
            k_inst_au = exp(log_k);
        }

        out->converged = converged;
        out->iters = iters;
        out->n_beads = P;
        out->t_cross_k = t_cross;
        out->action_s = action_s;
        out->b_norm = b_norm;
        out->k_inst_au = k_inst_au;
        out->k_inst_s = k_inst_au / _INST_AU_S;
        out->k_cl_s = k_cl_au / _INST_AU_S;
        out->kappa_tun = k_cl_au > 1e-300 ? (k_inst_au / k_cl_au) : 0.0;
        /* Semiclassical double-well tunneling splitting estimate Delta_0 = (2/beta) * sqrt(S_E / (2*pi)) * exp(-S_E/2). */
        out->split_cm = (action_s > 0.0) ? (2.0 / beta) * sqrt(action_s / (2.0 * _INST_PI)) * exp(-0.5 * action_s) * _INST_HA_CM : 0.0;
        out->beads = calloc((size_t)N, sizeof(double));
        if (out->beads) {
            for (int k = 0; k < P; k++)
                for (int j = 0; j < d; j++)
                    out->beads[k * d + j] = y[k * d + j] * inv_sm[j];
        }
    }

    free(g_ts), free(h_ts), free(h_mw), free(ev_ts), free(vec_ts), free(sqrt_m), free(inv_sm);
    free(y), free(x_all), free(v_all), free(g_all), free(h_all), free(grad_u), free(hess_u), free(evals), free(evecs), free(step_y);
    return status;
}


/* ============================================================================
 * Ring-Polymer Contraction (RPC) & Banded O(P) Instanton: Banded Cyclic Block-Tridiagonal O(P) RP-Instanton Fluctuation Determinant
 * Reference: Richardson JCP 144, 114106 (2016); Int. Rev. Phys. Chem. 37, 171 (2018).
 * ============================================================================ */
#include "../../../include/gdft/gdft_mat.h"
#include "gdft_linalg.h"

/* Invert symmetric (possibly indefinite) d x d block via eigendecomposition with zero-mode guard,
 * accumulating log|det'| and negative eigenvalue count. */
static int inst_block_eig_inv(const gdft_blas *bl, int d, const double *A, double *A_inv,
    double *logdet_acc, int *n_neg_acc) {
    const gdft_mark am = gdft_arena_mark();
    double *V = gdft_take((size_t)(d * d) * sizeof(double));
    double *ev = gdft_take((size_t)d * sizeof(double));
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++)
            V[i * d + j] = 0.5 * (A[i * d + j] + A[j * d + i]);
    if (gdft_eigh(bl, d, V, ev) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    if (A_inv) memset(A_inv, 0, (size_t)(d * d) * sizeof(double));
    for (int k = 0; k < d; k++) {
        const double lam = ev[k];
        if (fabs(lam) > 1e-10) {
            *logdet_acc += log(fabs(lam));
            if (lam < 0.0) (*n_neg_acc)++;
            if (A_inv) {
                const double inv_l = 1.0 / lam;
                const double *vk = V + (size_t)k * d;
                for (int i = 0; i < d; i++)
                    for (int j = 0; j < d; j++)
                        A_inv[i * d + j] += inv_l * vk[i] * vk[j];
            }
        }
    }
    gdft_arena_free(am);
    return 0;
}

int gdft_instanton_logdet_banded(const gdft_blas *bl, int n_beads, int dim_bead,
    const double *hess_beads, double spring_k, double *logdet_out, int *n_neg_out) {
    if (!bl || !hess_beads || !logdet_out || n_beads < 2 || dim_bead < 1) return -1;
    const int P = n_beads;
    const int d = dim_bead;
    const size_t d2 = (size_t)d * (size_t)d;
    const gdft_mark am = gdft_arena_mark();

    /* Cyclic block-tridiagonal Gaussian/Schur elimination in strictly O(P * d^3) time and O(d^2) RAM!
     * Matrix H has diagonal blocks D_k = hess_beads[k] + 2*k*I, off-diagonals B = -k*I,
     * and cyclic corner C_0 = -k*I connecting bead 0 to bead P-1. */
    double *S = gdft_take(d2 * sizeof(double));       /* current Schur diagonal block D_k' */
    double *S_inv = gdft_take(d2 * sizeof(double));   /* inverse of D_k' */
    double *C_cur = gdft_take(d2 * sizeof(double));   /* cyclic border column coupling k to P-1 */
    double *C_next = gdft_take(d2 * sizeof(double));
    double *S_last = gdft_take(d2 * sizeof(double));  /* accumulated Schur complement at bead P-1 */
    double *tmp = gdft_take(d2 * sizeof(double));

    double logdet = 0.0;
    int n_neg = 0;

    /* Initialize bead 0 and bead P-1 */
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            const double diag_add = (i == j) ? (2.0 * spring_k) : 0.0;
            S[i * d + j] = hess_beads[i * d + j] + diag_add;
            S_last[i * d + j] = hess_beads[(size_t)(P - 1) * d2 + i * d + j] + diag_add;
            C_cur[i * d + j] = (i == j) ? (-spring_k) : 0.0;
        }
    }

    for (int k = 0; k < P - 1; k++) {
        if (inst_block_eig_inv(bl, d, S, S_inv, &logdet, &n_neg) != 0) {
            gdft_arena_free(am);
            return -1;
        }
        /* Update S_last -= C_cur^T * S_inv * C_cur */
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                double acc = 0.0;
                for (int m = 0; m < d; m++) {
                    acc += S_inv[i * d + m] * C_cur[m * d + j];
                }
                tmp[i * d + j] = acc;
            }
        }
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) {
                double acc = 0.0;
                for (int m = 0; m < d; m++) {
                    acc += C_cur[m * d + i] * tmp[m * d + j];
                }
                S_last[i * d + j] -= acc;
            }
        }

        if (k < P - 2) {
            /* Update next diagonal block S_{k+1} = D_{k+1} - B^T S_inv B = D_{k+1} - k^2 S_inv */
            const double k2 = spring_k * spring_k;
            const double *hk1 = hess_beads + (size_t)(k + 1) * d2;
            for (int i = 0; i < d; i++) {
                for (int j = 0; j < d; j++) {
                    S[i * d + j] = hk1[i * d + j] + (i == j ? 2.0 * spring_k : 0.0) - k2 * S_inv[i * d + j];
                    /* Update cyclic border C_{k+1} = (k+1==P-2 ? -k*I : 0) - B^T S_inv C_cur = +k * S_inv * C_cur */
                    C_next[i * d + j] = ((k + 1 == P - 2 && i == j) ? (-spring_k) : 0.0) + spring_k * tmp[i * d + j];
                }
            }
            memcpy(C_cur, C_next, d2 * sizeof(double));
        }
    }

    /* Final Schur complement block S_last at bead P-1 */
    if (inst_block_eig_inv(bl, d, S_last, NULL, &logdet, &n_neg) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    *logdet_out = logdet;
    if (n_neg_out) *n_neg_out = n_neg;
    gdft_arena_free(am);
    return 0;
}
