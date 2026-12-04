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
