#include "priv.h"

int scf_skew_exp_d(gdft_blas bl, int64_t n, const double *K, double *R) {
    const int64_t nn = n * n;
    double kmax = 0.0;
    for (int64_t i = 0; i < nn; i++) {
        const double v = fabs(K[i]);
        if (v > kmax)
            kmax = v;
    }
    const double norm_est = kmax * (double)n;
    int sq = 0;
    double scale = 1.0;
    while (norm_est * scale > 0.25 && sq < 16) {
        scale *= 0.5;
        sq++;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *S = gdft_take((size_t)nn * sizeof(double));
    double *T = gdft_take((size_t)nn * sizeof(double));
    double *U = gdft_take((size_t)nn * sizeof(double));
    if (!S || !T || !U) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < nn; i++)
        S[i] = K[i] * scale;
    memset(R, 0, (size_t)nn * sizeof(double));
    memset(T, 0, (size_t)nn * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        R[i * n + i] = 1.0;
        T[i * n + i] = 1.0;
    }
    for (int term = 1; term <= 10; term++) {
        bl.dgemm(101, 111, 111, n, n, n, 1.0 / (double)term, T, n, S, n, 0.0, U, n);
        memcpy(T, U, (size_t)nn * sizeof(double));
        for (int64_t i = 0; i < nn; i++)
            R[i] += T[i];
    }
    for (int k = 0; k < sq; k++) {
        bl.dgemm(101, 111, 111, n, n, n, 1.0, R, n, R, n, 0.0, U, n);
        memcpy(R, U, (size_t)nn * sizeof(double));
    }
    gdft_arena_free(mark);
    return 0;
}

/* Double precision is used for SCF fixed-point L-BFGS state (documented AGENTS.md exception). */
void scf_lbfgs_free(scf_lbfgs_t *lb) {
    for (int k = 0; k < SCF_LBFGS_M; k++) {
        free(lb->s[k]);
        free(lb->y[k]);
        lb->s[k] = lb->y[k] = NULL;
    }
    free(lb->g_prev);
    free(lb->s_prev);
    lb->g_prev = lb->s_prev = NULL;
    lb->cnt = lb->head = lb->has_prev = lb->prev_clipped = 0;
    lb->gp_prev = 0.0;
    lb->nov = 0;
}

void scf_lbfgs_reset(scf_lbfgs_t *lb) {
    lb->cnt = 0;
    lb->head = 0;
    lb->has_prev = 0;
    lb->prev_clipped = 0;
    lb->gp_prev = 0.0;
    lb->tr_rad = 0.05;
}

/* Parallel-transport stored no x nv L-BFGS vectors under (Uo, Uv): M <- Uo^T M Uv = Foo * M * Fvv^T. */
void scf_lbfgs_transport_mat(gdft_blas bl, int64_t no, int64_t nv, const double *Foo, const double *Fvv,
    double *M, double *tmp) {
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, no, nv, no, 1.0, Foo, no, M, nv, 0.0, tmp, nv);
    bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, no, nv, nv, 1.0, tmp, nv, Fvv, nv, 0.0, M, nv);
}

void scf_lbfgs_transport(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nv, const double *Foo,
    const double *Fvv, double *tmp) {
    if (!lb->has_prev || lb->nov != no * nv || no <= 0 || nv <= 0)
        return;
    scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->g_prev, tmp);
    scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->s_prev, tmp);
    for (int k = 0; k < lb->cnt; k++) {
        const int idx = (lb->head - 1 - k + SCF_LBFGS_M) % SCF_LBFGS_M;
        if (lb->s[idx] && lb->y[idx]) {
            scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->s[idx], tmp);
            scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, lb->y[idx], tmp);
        }
    }
}

/* Preconditioned Fletcher trust-region L-BFGS step in occupied-virtual MO rotation space. */
void scf_lbfgs_step_d(scf_lbfgs_t *lb, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, double *p_out) {
    const int64_t nv = nmo - no;
    const int64_t nov = no * nv;
    if (nov <= 0)
        return;
    if (lb->nov != nov) {
        scf_lbfgs_free(lb);
        lb->nov = nov;
        lb->tr_rad = 0.05;
        lb->g_prev = malloc((size_t)nov * sizeof(double));
        lb->s_prev = malloc((size_t)nov * sizeof(double));
        for (int k = 0; k < SCF_LBFGS_M; k++) {
            lb->s[k] = malloc((size_t)nov * sizeof(double));
            lb->y[k] = malloc((size_t)nov * sizeof(double));
        }
    }
    const gdft_mark mark = gdft_arena_mark();
    double *g = gdft_take((size_t)nov * sizeof(double));
    double *q = gdft_take((size_t)nov * sizeof(double));
    if (!g || !q || !lb->g_prev || !lb->s_prev) {
        gdft_arena_free(mark);
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = no; a < nmo; a++) {
                const double gap = fmax(eps[a] - eps[i], 0.05);
                p_out[i * nv + (a - no)] = (double)fmax(fmin(-F_mo[i * nmo + a] / gap, 0.30), -0.30);
            }
        return;
    }
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = no; a < nmo; a++) {
            const double gi = F_mo[i * nmo + a];
            g[i * nv + (a - no)] = gi;
            q[i * nv + (a - no)] = gi;
        }
    if (lb->has_prev) {
        double sy = 0.0, ss = 0.0, yy = 0.0;
        const int slot = lb->head;
        double *sk = lb->s[slot], *yk = lb->y[slot];
        if (sk && yk) {
            for (int64_t idx = 0; idx < nov; idx++) {
                const double sv = lb->s_prev[idx];
                const double yv = g[idx] - lb->g_prev[idx];
                sk[idx] = sv;
                yk[idx] = yv;
                sy += sv * yv;
                ss += sv * sv;
                yy += yv * yv;
            }
            if (sy > 1e-4 * sqrt(ss * yy) && sy > 1e-14) {
                lb->rho[slot] = 1.0 / sy;
                lb->head = (lb->head + 1) % SCF_LBFGS_M;
                if (lb->cnt < SCF_LBFGS_M)
                    lb->cnt++;
            }
        }
    }
    double alpha[SCF_LBFGS_M] = { 0 };
    const int m = lb->cnt;
    for (int k = 0; k < m; k++) {
        const int idx = (lb->head - 1 - k + SCF_LBFGS_M) % SCF_LBFGS_M;
        double sq = 0.0;
        const double *sk = lb->s[idx];
        _Pragma("omp simd reduction(+:sq)") for (int64_t j = 0; j < nov; j++) sq += sk[j] * q[j];
        alpha[k] = lb->rho[idx] * sq;
        const double ak = alpha[k];
        const double *yk = lb->y[idx];
        _Pragma("omp simd") for (int64_t j = 0; j < nov; j++) q[j] -= ak * yk[j];
    }
    double min_gap = 1e30;
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = no; a < nmo; a++) {
            const double d = eps[a] - eps[i];
            if (d < min_gap)
                min_gap = d;
        }
    double gss = 0.0;
    for (int64_t j = 0; j < nov; j++)
        gss += g[j] * g[j];
    const double gnorm = sqrt(gss);
    const double lm_floor = (gnorm < 0.05) ? 0.01 : 0.03;
    const double lm_mu = 0.0; /* spectral floor per mode avoids over-damping positive-gap modes when min_gap < 0 */
    double sp_gamma = 1.0;
    if (m > 0) {
        const int last = (lb->head - 1 + SCF_LBFGS_M) % SCF_LBFGS_M;
        const double *yl = lb->y[last];
        double yhy = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = no; a < nmo; a++) {
                const double gap = fmax((eps[a] - eps[i]) + lm_mu, lm_floor);
                const double yv = yl[i * nv + (a - no)];
                yhy += (yv * yv) / gap;
            }
        if (yhy > 1e-18 && lb->rho[last] > 0.0) {
            const double sy_last = 1.0 / lb->rho[last];
            sp_gamma = fmax(0.2, fmin(2.5, sy_last / yhy));
        }
    }
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = no; a < nmo; a++) {
            const double gap = fmax((eps[a] - eps[i]) + lm_mu, lm_floor);
            q[i * nv + (a - no)] *= sp_gamma / gap;
        }
    for (int k = m - 1; k >= 0; k--) {
        const int idx = (lb->head - 1 - k + SCF_LBFGS_M) % SCF_LBFGS_M;
        double yq = 0.0;
        const double *yk = lb->y[idx];
        _Pragma("omp simd reduction(+:yq)") for (int64_t j = 0; j < nov; j++) yq += yk[j] * q[j];
        const double diff = alpha[k] - lb->rho[idx] * yq;
        const double *sk = lb->s[idx];
        _Pragma("omp simd") for (int64_t j = 0; j < nov; j++) q[j] += diff * sk[j];
    }
    double pg = 0.0;
    double *p_d = gdft_take((size_t)nov * sizeof(double));
    if (!p_d) {
        gdft_arena_free(mark);
        return;
    }
    for (int64_t j = 0; j < nov; j++) {
        p_d[j] = -q[j];
        pg += p_d[j] * g[j];
    }
    if (pg >= 0.0) {
        scf_lbfgs_reset(lb);
        pg = 0.0;
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = no; a < nmo; a++) {
                const double gap = fmax((eps[a] - eps[i]) + lm_mu, lm_floor);
                const double pv = -g[i * nv + (a - no)] / gap;
                p_d[i * nv + (a - no)] = pv;
                pg += pv * g[i * nv + (a - no)];
            }
    }
    double pss = 0.0;
    for (int64_t j = 0; j < nov; j++)
        pss += p_d[j] * p_d[j];
    if (lb->tr_rad <= 0.0)
        lb->tr_rad = 0.05;
    if (e_up) {
        lb->tr_rad = fmax(2e-3, lb->tr_rad * 0.5);
    } else if (lb->has_prev && lb->gp_prev < -1e-12) {
        const double rho_tr = de_step / (0.5 * lb->gp_prev);
        if (rho_tr < 0.01)
            lb->tr_rad = fmax(2e-3, lb->tr_rad * 0.5);
        else if (rho_tr > 0.75 && lb->prev_clipped)
            lb->tr_rad = fmin(0.60, lb->tr_rad * 2.0);
        else
            lb->tr_rad = fmin(0.45, lb->tr_rad * 1.25);
    } else {
        lb->tr_rad = fmin(0.45, lb->tr_rad * 1.3);
    }
    /* Scale-invariant Frobenius-norm trust region bounded by the dynamic trust radius lb->tr_rad. */
    const double max_newton_tr = (gnorm < 0.02) ? fmax(1e-3, 2.5 * gnorm / fmax(min_gap, lm_floor)) : lb->tr_rad;
    const double eff_tr = fmin(lb->tr_rad, max_newton_tr);
    const double pnorm = sqrt(pss);
    const double scale = fmin(1.0, eff_tr / fmax(pnorm, 1e-12));
    lb->prev_clipped = (scale < 1.0 - 1e-9);
    lb->gp_prev = gfac * pg * scale;
    for (int64_t j = 0; j < nov; j++) {
        const double ps = p_d[j] * scale;
        p_out[j] = (double)ps;
        lb->g_prev[j] = g[j];
        lb->s_prev[j] = ps;
    }
    lb->has_prev = 1;
    gdft_arena_free(mark);
}

/* Compact limited-memory BFGS orbital Hessian-vector product H * v using exact diagonal h0
 * and stored curvature pairs (s_k, y_k). Handles indefinite h0 natively for TRAH. */
static void trah_hess_apply(const scf_lbfgs_t *lb, int64_t nov, const double *h0, const double *v, double *hv) {
    for (int64_t e = 0; e < nov; e++)
        hv[e] = h0[e] * v[e];
    if (lb->cnt <= 0)
        return;
    const int m = lb->cnt;
    double *hs[SCF_LBFGS_M];
    double s_hs[SCF_LBFGS_M];
    const gdft_mark mark = gdft_arena_mark();
    for (int k = 0; k < m; k++) {
        hs[k] = gdft_take((size_t)nov * sizeof(double));
        s_hs[k] = 0.0;
    }
    for (int k = 0; k < m; k++) {
        const int idx = (lb->head - m + k + SCF_LBFGS_M) % SCF_LBFGS_M;
        const double *sk = lb->s[idx];
        const double *yk = lb->y[idx];
        if (!sk || !yk || !hs[k] || lb->rho[idx] <= 0.0)
            continue;
        for (int64_t e = 0; e < nov; e++)
            hs[k][e] = h0[e] * sk[e];
        for (int j = 0; j < k; j++) {
            const int jdx = (lb->head - m + j + SCF_LBFGS_M) % SCF_LBFGS_M;
            const double *yj = lb->y[jdx];
            if (!yj || !hs[j] || lb->rho[jdx] <= 0.0 || s_hs[j] <= 1e-14)
                continue;
            double ys = 0.0, hs_s = 0.0;
            for (int64_t e = 0; e < nov; e++) {
                ys += yj[e] * sk[e];
                hs_s += hs[j][e] * sk[e];
            }
            const double a = ys * lb->rho[jdx], b = hs_s / s_hs[j];
            for (int64_t e = 0; e < nov; e++)
                hs[k][e] += a * yj[e] - b * hs[j][e];
        }
        double shs = 0.0;
        for (int64_t e = 0; e < nov; e++)
            shs += sk[e] * hs[k][e];
        s_hs[k] = shs;
        if (shs > 1e-14) {
            double yv = 0.0, hsv = 0.0;
            for (int64_t e = 0; e < nov; e++) {
                yv += yk[e] * v[e];
                hsv += hs[k][e] * v[e];
            }
            const double a = yv * lb->rho[idx], b = hsv / shs;
            for (int64_t e = 0; e < nov; e++)
                hv[e] += a * yk[e] - b * hs[k][e];
        }
    }
    gdft_arena_free(mark);
}

/* Solve (k+1)x(k+1) symmetric Augmented Hessian [0, alpha*g_r^T; alpha*g_r, H_r] for lowest eigenpair. */
static int trah_solve_red(gdft_blas bl, int k, double alpha, const double *g_r, const double *H_r,
    double *mu_out, double *c_out, double *knorm_out) {
    const int d = k + 1;
    double A[16 * 16], I_d[16 * 16], V_d[16 * 16], evals[16];
    memset(A, 0, (size_t)(d * d) * sizeof(double));
    memset(I_d, 0, (size_t)(d * d) * sizeof(double));
    for (int i = 0; i < d; i++)
        I_d[i * d + i] = 1.0;
    for (int i = 0; i < k; i++) {
        A[0 * d + (i + 1)] = alpha * g_r[i];
        A[(i + 1) * d + 0] = alpha * g_r[i];
        for (int j = 0; j < k; j++)
            A[(i + 1) * d + (j + 1)] = H_r[i * k + j];
    }
    if (gdft_scf_diag_d(&bl, 1, d, d, A, I_d, V_d, evals) != 0)
        return -1;
    double c0 = V_d[0 * d + 0];
    if (fabs(c0) < 1e-12)
        c0 = c0 >= 0.0 ? 1e-12 : -1e-12;
    double n2 = 0.0;
    for (int i = 0; i < k; i++) {
        c_out[i] = V_d[(i + 1) * d + 0] / c0;
        n2 += c_out[i] * c_out[i];
    }
    *mu_out = evals[0];
    *knorm_out = sqrt(n2);
    return 0;
}

/* Trust-Region Augmented Hessian (TRAH) second-order SCF orbital step (Host 2008; Helmich-Paris 2021). */
void scf_trah_step_exact_d(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, scf_trah_sigma_fn sigma_fn, void *sigma_ctx,
    double *p_out) {
    const int64_t nv = nmo - no, nov = no * nv;
    if (nov <= 0)
        return;
    if (lb->nov != nov) {
        scf_lbfgs_free(lb);
        lb->nov = nov;
        lb->tr_rad = 0.25;
        lb->g_prev = malloc((size_t)nov * sizeof(double));
        lb->s_prev = malloc((size_t)nov * sizeof(double));
        for (int k = 0; k < SCF_LBFGS_M; k++) {
            lb->s[k] = malloc((size_t)nov * sizeof(double));
            lb->y[k] = malloc((size_t)nov * sizeof(double));
        }
    }
    const gdft_mark mark = gdft_arena_mark();
    double *g = gdft_take((size_t)nov * sizeof(double));
    double *h0 = gdft_take((size_t)nov * sizeof(double));
    if (!g || !h0 || !lb->g_prev || !lb->s_prev) {
        gdft_arena_free(mark);
        scf_lbfgs_step_d(lb, no, nmo, F_mo, eps, e_up, de_step, gfac, p_out);
        return;
    }
    double gnorm2 = 0.0;
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = 0; a < nv; a++) {
            const int64_t e = i * nv + a;
            g[e] = gfac * F_mo[i * nmo + no + a];
            h0[e] = gfac * (eps[no + a] - eps[i]);
            gnorm2 += g[e] * g[e];
        }
    const double gnorm = sqrt(gnorm2);
    if (gnorm < 1e-14) {
        memset(p_out, 0, (size_t)nov * sizeof(double));
        gdft_arena_free(mark);
        return;
    }

    if (lb->has_prev) {
        double sy = 0.0, ss = 0.0, sh0s = 0.0;
        for (int64_t e = 0; e < nov; e++) {
            const double sk = lb->s_prev[e], yk = g[e] - lb->g_prev[e];
            sy += sk * yk;
            ss += sk * sk;
            sh0s += sk * fabs(h0[e]) * sk;
        }
        if (lb->gp_prev < -1e-16) {
            const double ratio = de_step / lb->gp_prev;
            if (e_up || ratio < 0.25)
                lb->tr_rad = fmax(0.01, lb->tr_rad * 0.5);
            else if (ratio > 0.75 && lb->prev_clipped)
                lb->tr_rad = fmin(0.60, lb->tr_rad * 1.5);
        } else if (e_up) {
            lb->tr_rad = fmax(0.01, lb->tr_rad * 0.5);
        }
        if (sy > 1e-12 * sqrt(ss) && sy > 1e-14) {
            const int idx = lb->head;
            if (lb->s[idx] && lb->y[idx]) {
                for (int64_t e = 0; e < nov; e++) {
                    lb->s[idx][e] = lb->s_prev[e];
                    lb->y[idx][e] = g[e] - lb->g_prev[e];
                }
                lb->rho[idx] = 1.0 / sy;
                lb->head = (lb->head + 1) % SCF_LBFGS_M;
                if (lb->cnt < SCF_LBFGS_M)
                    lb->cnt++;
            }
        } else if (sh0s > 1e-14 && ss > 1e-20) {
            const double theta = (0.8 * sh0s) / (sh0s - sy);
            if (theta > 0.0 && theta < 1.0) {
                const int idx = lb->head;
                if (lb->s[idx] && lb->y[idx]) {
                    double sy_d = 0.0;
                    for (int64_t e = 0; e < nov; e++) {
                        const double sk = lb->s_prev[e];
                        const double yk = theta * (g[e] - lb->g_prev[e]) + (1.0 - theta) * fabs(h0[e]) * sk;
                        lb->s[idx][e] = sk;
                        lb->y[idx][e] = yk;
                        sy_d += sk * yk;
                    }
                    if (sy_d > 1e-14) {
                        lb->rho[idx] = 1.0 / sy_d;
                        lb->head = (lb->head + 1) % SCF_LBFGS_M;
                        if (lb->cnt < SCF_LBFGS_M)
                            lb->cnt++;
                    }
                }
            }
        }
    }

    enum { _TRAH_MAXK = 12 };
    const int maxk = (int)(nov < _TRAH_MAXK ? nov : _TRAH_MAXK);
    double *V = gdft_take((size_t)(maxk * nov) * sizeof(double));
    double *HV = gdft_take((size_t)(maxk * nov) * sizeof(double));
    double *res = gdft_take((size_t)nov * sizeof(double));
    if (!V || !HV || !res) {
        gdft_arena_free(mark);
        scf_lbfgs_step_d(lb, no, nmo, F_mo, eps, e_up, de_step, gfac, p_out);
        return;
    }
    for (int64_t e = 0; e < nov; e++)
        V[e] = g[e] / gnorm;
    double g_r[_TRAH_MAXK] = { 0 }, H_r[_TRAH_MAXK * _TRAH_MAXK] = { 0 }, c_r[_TRAH_MAXK] = { 0 };
    double alpha = 1.0, mu = 0.0, knorm = 0.0;
    int k = 0;
    for (; k < maxk; k++) {
        const double *vk = V + (int64_t)k * nov;
        double *hvk = HV + (int64_t)k * nov;
        if (sigma_fn)
            sigma_fn(sigma_ctx, vk, hvk);
        else
            trah_hess_apply(lb, nov, h0, vk, hvk);
        double gv = 0.0;
        for (int64_t e = 0; e < nov; e++)
            gv += g[e] * vk[e];
        g_r[k] = gv;
        for (int j = 0; j <= k; j++) {
            const double *vj = V + (int64_t)j * nov;
            double vhv = 0.0;
            for (int64_t e = 0; e < nov; e++)
                vhv += vj[e] * hvk[e];
            H_r[j * _TRAH_MAXK + k] = vhv;
            H_r[k * _TRAH_MAXK + j] = vhv;
        }
        double H_pack[_TRAH_MAXK * _TRAH_MAXK];
        for (int i = 0; i <= k; i++)
            for (int j = 0; j <= k; j++)
                H_pack[i * (k + 1) + j] = H_r[i * _TRAH_MAXK + j];
        alpha = 1.0;
        if (trah_solve_red(bl, k + 1, alpha, g_r, H_pack, &mu, c_r, &knorm) != 0)
            break;
        if (knorm > lb->tr_rad) {
            double lo = 1e-6, hi = 1.0;
            for (int bi = 0; bi < 14; bi++) {
                const double mid = 0.5 * (lo + hi);
                double mu_m = 0.0, kn_m = 0.0, c_m[_TRAH_MAXK];
                if (trah_solve_red(bl, k + 1, mid, g_r, H_pack, &mu_m, c_m, &kn_m) != 0)
                    break;
                if (kn_m > lb->tr_rad)
                    hi = mid;
                else {
                    lo = mid;
                    alpha = mid;
                    mu = mu_m;
                    knorm = kn_m;
                    memcpy(c_r, c_m, (size_t)(k + 1) * sizeof(double));
                }
            }
        }
        double rnorm2 = 0.0;
        for (int64_t e = 0; e < nov; e++) {
            double kap_e = 0.0, hkap_e = 0.0;
            for (int j = 0; j <= k; j++) {
                kap_e += c_r[j] * V[(int64_t)j * nov + e];
                hkap_e += c_r[j] * HV[(int64_t)j * nov + e];
            }
            const double re = hkap_e - mu * kap_e + alpha * g[e];
            res[e] = re;
            rnorm2 += re * re;
        }
        if (sqrt(rnorm2) < 1e-6 * gnorm || k + 1 == maxk) {
            k++;
            break;
        }
        double *vnext = V + (int64_t)(k + 1) * nov;
        for (int64_t e = 0; e < nov; e++) {
            double denom = h0[e] - mu;
            if (fabs(denom) < 0.05)
                denom = denom >= 0.0 ? 0.05 : -0.05;
            vnext[e] = res[e] / denom;
        }
        for (int pass = 0; pass < 2; pass++)
            for (int j = 0; j <= k; j++) {
                const double *vj = V + (int64_t)j * nov;
                double dot = 0.0;
                for (int64_t e = 0; e < nov; e++)
                    dot += vj[e] * vnext[e];
                for (int64_t e = 0; e < nov; e++)
                    vnext[e] -= dot * vj[e];
            }
        double vn2 = 0.0;
        for (int64_t e = 0; e < nov; e++)
            vn2 += vnext[e] * vnext[e];
        const double vn = sqrt(vn2);
        if (vn < 1e-12) {
            k++;
            break;
        }
        for (int64_t e = 0; e < nov; e++)
            vnext[e] /= vn;
    }

    memset(p_out, 0, (size_t)nov * sizeof(double));
    for (int j = 0; j < k; j++)
        for (int64_t e = 0; e < nov; e++)
            p_out[e] += c_r[j] * V[(int64_t)j * nov + e];
    double gp = 0.0, p2 = 0.0;
    for (int64_t e = 0; e < nov; e++) {
        gp += g[e] * p_out[e];
        p2 += p_out[e] * p_out[e];
    }
    if (gp >= 0.0) {
        for (int64_t e = 0; e < nov; e++) {
            const double d = fabs(h0[e]) > 0.1 ? fabs(h0[e]) : 0.1;
            p_out[e] = -g[e] / d;
        }
        gp = 0.0;
        p2 = 0.0;
        for (int64_t e = 0; e < nov; e++) {
            gp += g[e] * p_out[e];
            p2 += p_out[e] * p_out[e];
        }
    }
    const double pn = sqrt(p2);
    lb->prev_clipped = 0;
    if (pn > lb->tr_rad && pn > 0.0) {
        const double scl = lb->tr_rad / pn;
        for (int64_t e = 0; e < nov; e++)
            p_out[e] *= scl;
        gp *= scl;
        lb->prev_clipped = 1;
    }
    memcpy(lb->g_prev, g, (size_t)nov * sizeof(double));
    memcpy(lb->s_prev, p_out, (size_t)nov * sizeof(double));
    lb->gp_prev = gp;
    lb->has_prev = 1;
    gdft_arena_free(mark);
}

void scf_trah_step_d(scf_lbfgs_t *lb, gdft_blas bl, int64_t no, int64_t nmo, const double *F_mo,
    const double *eps, int e_up, double de_step, double gfac, double *p_out) {
    scf_trah_step_exact_d(lb, bl, no, nmo, F_mo, eps, e_up, de_step, gfac, NULL, NULL, p_out);
}
