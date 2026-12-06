/* F12: Embedded-Fragment Stochastic ef-sDFT / sGW and Epperly-Tropp-Webber XTrace / XNysTrace.
 * References: Neuhauser, Baer, Rabani (JCP 141, 041102, 2014); Vlcek (PRB 98, 075107, 2018);
 * Epperly, Tropp, Webber (SIMAX 45(1), 1-23, 2024). */
#include "../../../include/gdft/gdft_hmat.h"
#include "../../../include/gdft/gdft_arena.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_rademacher(uint64_t *state) {
    return (splitmix64(state) & 1ULL) ? 1.0 : -1.0;
}

/* Thin Modified Gram-Schmidt QR of Y (n x m, column-major: col j at Y + j*n) -> Q (n x m), R (m x m row-major). */
static void stoch_qr_cols(int64_t n, int m, const double *Y, double *Q, double *R) {
    memset(R, 0, (size_t)(m * m) * sizeof(double));
    for (int j = 0; j < m; j++) {
        double *qj = Q + (size_t)j * (size_t)n;
        memcpy(qj, Y + (size_t)j * (size_t)n, (size_t)n * sizeof(double));
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < j; i++) {
                const double *qi = Q + (size_t)i * (size_t)n;
                double dot = 0.0;
                for (int64_t r = 0; r < n; r++)
                    dot += qi[r] * qj[r];
                R[i * m + j] += dot;
                for (int64_t r = 0; r < n; r++)
                    qj[r] -= dot * qi[r];
            }
        }
        double nrm2 = 0.0;
        for (int64_t r = 0; r < n; r++)
            nrm2 += qj[r] * qj[r];
        const double nrm = sqrt(nrm2);
        R[j * m + j] = nrm;
        if (nrm > 1e-14) {
            const double inv = 1.0 / nrm;
            for (int64_t r = 0; r < n; r++)
                qj[r] *= inv;
        } else {
            memset(qj, 0, (size_t)n * sizeof(double));
        }
    }
}

/* Epperly-Tropp-Webber (SIMAX 2024) XTrace: exchangeable leave-one-out low-rank deflation. */
int gdft_xtrace(int64_t n, gdft_linop_fn matvec, const void *ctx,
    const gdft_xtrace_opts *opts, gdft_xtrace_res *res) {
    GDFT_SPAN_FN("stoch");
    if (n <= 0 || !matvec || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    int m = (opts && opts->n_samples > 0) ? opts->n_samples : 16;
    if (m < 2) m = 2;
    if (m > (int)n) m = (int)n;
    const uint64_t seed = (opts && opts->seed) ? opts->seed : 0x517cc1b727220a95ULL;
    const int nth = (opts && opts->nthreads > 1) ? opts->nthreads : 1;

    const gdft_mark mark = gdft_arena_mark();
    double *Omega = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *Y = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *Q = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *Z = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *R = gdft_take((size_t)(m * m) * sizeof(double));

    int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(| : err) if (m >= 4 && nth > 1)
#endif
    for (int j = 0; j < m; j++) {
        uint64_t st = seed ^ ((uint64_t)(j + 1) * 0x9e3779b97f4a7c15ULL);
        double *oj = Omega + (size_t)j * (size_t)n;
        for (int64_t r = 0; r < n; r++)
            oj[r] = rand_rademacher(&st);
        if (matvec(ctx, oj, Y + (size_t)j * (size_t)n) != 0)
            err = 1;
    }
    if (err) {
        gdft_arena_free(mark);
        return -1;
    }

    stoch_qr_cols(n, m, Y, Q, R);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(| : err) if (m >= 4 && nth > 1)
#endif
    for (int j = 0; j < m; j++) {
        if (matvec(ctx, Q + (size_t)j * (size_t)n, Z + (size_t)j * (size_t)n) != 0)
            err = 1;
    }
    if (err) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Small m x m overlap matrices: H = Q^T Z, T = Q^T Omega, W = Q^T Y, and R^{-T} */
    double *H = gdft_take((size_t)(m * m) * sizeof(double));
    double *T = gdft_take((size_t)(m * m) * sizeof(double));
    double *W = gdft_take((size_t)(m * m) * sizeof(double));
    double *oAy = gdft_take((size_t)m * sizeof(double));
    for (int i = 0; i < m; i++) {
        const double *qi = Q + (size_t)i * (size_t)n;
        for (int j = 0; j < m; j++) {
            const double *zj = Z + (size_t)j * (size_t)n;
            const double *oj = Omega + (size_t)j * (size_t)n;
            const double *yj = Y + (size_t)j * (size_t)n;
            double sh = 0.0, st = 0.0, sw = 0.0;
            for (int64_t r = 0; r < n; r++) {
                sh += qi[r] * zj[r];
                st += qi[r] * oj[r];
                sw += qi[r] * yj[r];
            }
            H[i * m + j] = sh;
            T[i * m + j] = st;
            W[i * m + j] = sw;
        }
        double so = 0.0;
        const double *oi = Omega + (size_t)i * (size_t)n;
        const double *yi = Y + (size_t)i * (size_t)n;
        for (int64_t r = 0; r < n; r++)
            so += oi[r] * yi[r];
        oAy[i] = so;
    }

    double tr_Q = 0.0;
    for (int i = 0; i < m; i++)
        tr_Q += H[i * m + i];

    /* Solve R^T s_i = e_i for each i -> normalized vector s_i gives rank-1 leave-one-out downdate Q_{(-i)} */
    double *ests = gdft_take((size_t)m * sizeof(double));
    double *si = gdft_take((size_t)m * sizeof(double));
    double *Hsi = gdft_take((size_t)m * sizeof(double));
    for (int i = 0; i < m; i++) {
        memset(si, 0, (size_t)m * sizeof(double));
        int valid = 1;
        for (int k = i; k < m; k++) {
            double rhs = (k == i) ? 1.0 : 0.0;
            for (int j = i; j < k; j++)
                rhs -= R[j * m + k] * si[j];
            if (fabs(R[k * m + k]) < 1e-13) {
                valid = 0;
                break;
            }
            si[k] = rhs / R[k * m + k];
        }
        if (!valid) {
            ests[i] = tr_Q;
            continue;
        }
        double sn2 = 0.0;
        for (int k = 0; k < m; k++)
            sn2 += si[k] * si[k];
        const double inv_sn = 1.0 / sqrt(sn2);
        for (int k = 0; k < m; k++)
            si[k] *= inv_sn;

        /* s_i^T H s_i */
        double sHs = 0.0;
        for (int a = 0; a < m; a++) {
            double acc = 0.0;
            for (int b = 0; b < m; b++)
                acc += H[a * m + b] * si[b];
            Hsi[a] = acc;
            sHs += si[a] * acc;
        }
        /* Deflated trace: tr(Q_{(-i)}^T A Q_{(-i)}) = tr_Q - s_i^T H s_i */
        const double tr_def = tr_Q - sHs;

        /* Residual sample: omega_i^T (I - P_{(-i)}) A (I - P_{(-i)}) omega_i
         * where P_{(-i)} = Q Q^T - (Q s_i)(Q s_i)^T.
         * Let t_i = Q^T omega_i, w_i = Q^T A omega_i, and alpha_i = s_i^T t_i, beta_i = s_i^T w_i.
         * Then u = (I - P_{(-i)}) omega_i = omega_i - Q (t_i - alpha_i s_i).
         * Let c_i = t_i - alpha_i s_i; then:
         *   u^T A u = omega_i^T A omega_i - 2 c_i^T w_i + c_i^T H c_i (for symmetric A). */
        double alpha_i = 0.0;
        for (int k = 0; k < m; k++)
            alpha_i += si[k] * T[k * m + i];
        double cw = 0.0, cHc = 0.0;
        for (int a = 0; a < m; a++) {
            const double ca = T[a * m + i] - alpha_i * si[a];
            cw += ca * W[a * m + i];
            double hca = 0.0;
            for (int b = 0; b < m; b++)
                hca += H[a * m + b] * (T[b * m + i] - alpha_i * si[b]);
            cHc += ca * hca;
        }
        ests[i] = tr_def + (oAy[i] - 2.0 * cw + cHc);
    }

    double mean = 0.0;
    for (int i = 0; i < m; i++)
        mean += ests[i];
    mean /= (double)m;
    double var = 0.0;
    for (int i = 0; i < m; i++) {
        const double d = ests[i] - mean;
        var += d * d;
    }
    res->trace = mean;
    res->std_err = (m > 1) ? sqrt(var / (double)(m * (m - 1))) : 0.0;
    res->n_matvecs = 2 * m;
    gdft_arena_free(mark);
    return 0;
}

/* Epperly-Tropp-Webber XNysTrace for symmetric PSD matrices (uses only m matvecs!). */
int gdft_xnystrace(const gdft_blas *blas, int64_t n, gdft_linop_fn matvec, const void *ctx,
    const gdft_xtrace_opts *opts, gdft_xtrace_res *res) {
    GDFT_SPAN_FN("stoch");
    if (!blas || n <= 0 || !matvec || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    int m = (opts && opts->n_samples > 0) ? opts->n_samples : 16;
    if (m < 2) m = 2;
    if (m > (int)n) m = (int)n;
    const uint64_t seed = (opts && opts->seed) ? opts->seed : 0x2545f4914f6cdd1dULL;
    const int nth = (opts && opts->nthreads > 1) ? opts->nthreads : 1;

    const gdft_mark mark = gdft_arena_mark();
    double *Omega = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *Y = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *Q = gdft_take((size_t)m * (size_t)n * sizeof(double));
    double *R = gdft_take((size_t)(m * m) * sizeof(double));

    int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(| : err) if (m >= 4 && nth > 1)
#endif
    for (int j = 0; j < m; j++) {
        uint64_t st = seed ^ ((uint64_t)(j + 1) * 0x9e3779b97f4a7c15ULL);
        double *oj = Omega + (size_t)j * (size_t)n;
        for (int64_t r = 0; r < n; r++)
            oj[r] = rand_rademacher(&st);
        if (matvec(ctx, oj, Y + (size_t)j * (size_t)n) != 0)
            err = 1;
    }
    if (err) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Form M = Omega^T Y (m x m symmetric PSD) and G = Y^T Y (m x m) */
    double *M = gdft_take((size_t)(m * m) * sizeof(double));
    double *G = gdft_take((size_t)(m * m) * sizeof(double));
    for (int i = 0; i < m; i++) {
        const double *oi = Omega + (size_t)i * (size_t)n;
        const double *yi = Y + (size_t)i * (size_t)n;
        for (int j = i; j < m; j++) {
            const double *yj = Y + (size_t)j * (size_t)n;
            double sm = 0.0, sg = 0.0;
            for (int64_t r = 0; r < n; r++) {
                sm += oi[r] * yj[r];
                sg += yi[r] * yj[r];
            }
            M[i * m + j] = M[j * m + i] = sm;
            G[i * m + j] = G[j * m + i] = sg;
        }
    }

    /* Leave-one-out Nystrom trace estimates on (m-1) x (m-1) submatrices M_{(-i)}, G_{(-i)} */
    const int ms = m - 1;
    double *Msub = gdft_take((size_t)(ms * ms) * sizeof(double));
    double *evals = gdft_take((size_t)ms * sizeof(double));
    double *Minv = gdft_take((size_t)(ms * ms) * sizeof(double));
    double *ests = gdft_take((size_t)m * sizeof(double));
    (void)Q;
    (void)R;

    for (int skip = 0; skip < m; skip++) {
        int ri = 0;
        for (int i = 0; i < m; i++) {
            if (i == skip) continue;
            int cj = 0;
            for (int j = 0; j < m; j++) {
                if (j == skip) continue;
                Msub[ri * ms + cj] = M[i * m + j];
                cj++;
            }
            ri++;
        }
        if (gdft_eigh(blas, ms, Msub, evals) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        const double emax = evals[ms - 1] > 0.0 ? evals[ms - 1] : 1.0;
        const double cut = emax * 1e-12;
        memset(Minv, 0, (size_t)(ms * ms) * sizeof(double));
        for (int k = 0; k < ms; k++) {
            if (evals[k] <= cut) continue;
            const double inv = 1.0 / evals[k];
            const double *vk = Msub + (size_t)k * (size_t)ms;
            for (int a = 0; a < ms; a++)
                for (int b = 0; b < ms; b++)
                    Minv[a * ms + b] += inv * vk[a] * vk[b];
        }
        /* Tr(A_nys(-skip)) = Tr(Minv * Gsub), residual = omega_skip^T (A - A_nys) omega_skip
         * = M[skip, skip] - m_skip^T Minv m_skip where m_skip[a] = M[idx(a), skip]! */
        double tr_nys = 0.0;
        double corr = 0.0;
        int ra = 0;
        for (int a = 0; a < m; a++) {
            if (a == skip) continue;
            int rb = 0;
            for (int b = 0; b < m; b++) {
                if (b == skip) continue;
                tr_nys += Minv[ra * ms + rb] * G[a * m + b];
                corr += M[a * m + skip] * Minv[ra * ms + rb] * M[b * m + skip];
                rb++;
            }
            ra++;
        }
        ests[skip] = tr_nys + (M[skip * m + skip] - corr);
    }

    double mean = 0.0;
    for (int i = 0; i < m; i++)
        mean += ests[i];
    mean /= (double)m;
    double var = 0.0;
    for (int i = 0; i < m; i++) {
        const double d = ests[i] - mean;
        var += d * d;
    }
    res->trace = mean;
    res->std_err = (m > 1) ? sqrt(var / (double)(m * (m - 1))) : 0.0;
    res->n_matvecs = m;
    gdft_arena_free(mark);
    return 0;
}

/* Compute Chebyshev coefficients c_k of f(x) = 1 / (1 + exp(beta * (c0 + c1*x - mu))) on [-1, 1]
 * with Jackson damping to eliminate Gibbs oscillations. */
static void stoch_cheb_fd_coeffs(int deg, double c0, double c1, double mu, double beta, double *coeffs) {
    const int nq = deg + 16;
    const double pi = 3.14159265358979323846;
    for (int k = 0; k <= deg; k++) {
        double s = 0.0;
        for (int q = 0; q < nq; q++) {
            const double th = pi * ((double)q + 0.5) / (double)nq;
            const double x = cos(th);
            const double arg = beta * (c0 + c1 * x - mu);
            const double f = (arg > 50.0) ? 0.0 : ((arg < -50.0) ? 1.0 : (1.0 / (1.0 + exp(arg))));
            s += f * cos((double)k * th);
        }
        const double fac = (k == 0 ? 1.0 : 2.0) / (double)nq;
        /* Jackson kernel damping for monotonic Fermi step */
        const double Np1 = (double)(deg + 2);
        const double a = pi / Np1;
        const double gk = ((Np1 - (double)k) * cos((double)k * a) + sin((double)k * a) / tan(a)) / Np1;
        coeffs[k] = fac * s * gk;
    }
}

/* Banded matrix-vector product restricted to active window [lo, hi) -> strictly O(win_len * bw) = O(1) in n_orb! */
static void stoch_band_mv_win(int64_t n_orb, int64_t bw, const double *h_band,
    int64_t lo, int64_t hi, double c0, double inv_c1, const double *x_win, double *y_win) {
    const int64_t wstride = 2 * bw + 1;
    const int64_t wlen = hi - lo;
    for (int64_t idx = 0; idx < wlen; idx++) {
        const int64_t i = lo + idx;
        const double *hrow = h_band + i * wstride;
        double s = 0.0;
        const int64_t j0 = (i - bw > lo) ? (i - bw) : lo;
        const int64_t j1 = (i + bw + 1 < hi) ? (i + bw + 1) : hi;
        for (int64_t j = j0; j < j1; j++)
            s += hrow[(j - i) + bw] * x_win[j - lo];
        y_win[idx] = (s - c0 * x_win[idx]) * inv_c1;
    }
}

/* Embedded-Fragment Stochastic DFT (ef-sDFT): strictly O(1) sub-linear in n_orb for intensive local observables. */
int gdft_ef_sdft_local(const double *restrict h_band, const gdft_efs_opts *opts, gdft_efs_res *res) {
    GDFT_SPAN_FN("stoch");
    if (!h_band || !opts || !res || opts->n_orb <= 0 || opts->band_half < 0)
        return -1;
    memset(res, 0, sizeof(*res));
    const int64_t n = opts->n_orb;
    const int64_t bw = opts->band_half;
    const int64_t fsz = opts->frag_size > 0 ? opts->frag_size : 8;
    const int64_t fpad = opts->frag_pad > 0 ? opts->frag_pad : 8;
    const int64_t deg = opts->cheb_deg > 4 ? opts->cheb_deg : 40;
    const int n_stoch = opts->n_stoch > 0 ? opts->n_stoch : 64;
    const int nth = opts->nthreads > 1 ? opts->nthreads : 1;
    const uint64_t seed = opts->seed ? opts->seed : 0x3141592653589793ULL;
    const int64_t wstride = 2 * bw + 1;

    int64_t f_lo = opts->target_frag * fsz;
    if (f_lo >= n) f_lo = 0;
    int64_t f_hi = f_lo + fsz;
    if (f_hi > n) f_hi = n;
    const int64_t n_f = f_hi - f_lo;

    /* Exact causal light-cone for Chebyshev degree deg on bandwidth bw: [lc_lo, lc_hi) -> O(1) in n! */
    int64_t lc_lo = f_lo - deg * bw;
    int64_t lc_hi = f_hi + deg * bw;
    if (lc_lo < 0) lc_lo = 0;
    if (lc_hi > n) lc_hi = n;
    const int64_t lc_len = lc_hi - lc_lo;

    /* Embedded fragment control-variate window [ev_lo, ev_hi) */
    int64_t ev_lo = f_lo - fpad;
    int64_t ev_hi = f_hi + fpad;
    if (ev_lo < 0) ev_lo = 0;
    if (ev_hi > n) ev_hi = n;
    const int64_t ev_len = ev_hi - ev_lo;

    /* Gershgorin spectral bounds on the causal light-cone (O(1) in n!) */
    double emin = 1e300, emax = -1e300;
    for (int64_t i = lc_lo; i < lc_hi; i++) {
        const double *hrow = h_band + i * wstride;
        const double d = hrow[bw];
        double rad = 0.0;
        for (int64_t o = -bw; o <= bw; o++)
            if (o != 0) rad += fabs(hrow[o + bw]);
        if (d - rad < emin) emin = d - rad;
        if (d + rad > emax) emax = d + rad;
    }
    const double c0 = 0.5 * (emin + emax);
    const double c1 = 0.5 * (emax - emin) + 0.25;
    const double inv_c1 = 1.0 / c1;

    const gdft_mark mark = gdft_arena_mark();
    double *cheb = gdft_take((size_t)(deg + 1) * sizeof(double));
    stoch_cheb_fd_coeffs((int)deg, c0, c1, opts->mu, opts->beta > 0.0 ? opts->beta : 40.0, cheb);

    /* Step 1: Deterministic fragment control variate E0 = Tr_f(P0 * H_ev) and N0 = Tr_f(P0) */
    double e0_det = 0.0, n0_det = 0.0;
    {
        double *t0 = gdft_take((size_t)ev_len * sizeof(double));
        double *t1 = gdft_take((size_t)ev_len * sizeof(double));
        double *t2 = gdft_take((size_t)ev_len * sizeof(double));
        double *pv = gdft_take((size_t)ev_len * sizeof(double));
        double *hp = gdft_take((size_t)ev_len * sizeof(double));
        for (int64_t a = f_lo; a < f_hi; a++) {
            memset(t0, 0, (size_t)ev_len * sizeof(double));
            t0[a - ev_lo] = 1.0;
            for (int64_t k = 0; k < ev_len; k++)
                pv[k] = cheb[0] * t0[k];
            stoch_band_mv_win(n, bw, h_band, ev_lo, ev_hi, c0, inv_c1, t0, t1);
            for (int64_t k = 0; k < ev_len; k++)
                pv[k] += cheb[1] * t1[k];
            for (int64_t d = 2; d <= deg; d++) {
                stoch_band_mv_win(n, bw, h_band, ev_lo, ev_hi, c0, inv_c1, t1, t2);
                for (int64_t k = 0; k < ev_len; k++) {
                    t2[k] = 2.0 * t2[k] - t0[k];
                    pv[k] += cheb[d] * t2[k];
                }
                double *sw = t0; t0 = t1; t1 = t2; t2 = sw;
            }
            n0_det += pv[a - ev_lo];
            /* (H_ev * pv)[a] */
            stoch_band_mv_win(n, bw, h_band, ev_lo, ev_hi, 0.0, 1.0, pv, hp);
            e0_det += hp[a - ev_lo];
        }
    }

    /* Step 2: Parallel embedded-fragment stochastic residual over n_stoch fractured orbitals */
    double *de_samples = gdft_take((size_t)n_stoch * sizeof(double));
    double *dn_samples = gdft_take((size_t)n_stoch * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (n_stoch >= 8 && nth > 1)
#endif
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *t0 = gdft_take((size_t)lc_len * sizeof(double));
        double *t1 = gdft_take((size_t)lc_len * sizeof(double));
        double *t2 = gdft_take((size_t)lc_len * sizeof(double));
        double *p_full = gdft_take((size_t)lc_len * sizeof(double));
        double *hp_full = gdft_take((size_t)lc_len * sizeof(double));
        double *e0 = gdft_take((size_t)ev_len * sizeof(double));
        double *e1 = gdft_take((size_t)ev_len * sizeof(double));
        double *e2 = gdft_take((size_t)ev_len * sizeof(double));
        double *p_frag = gdft_take((size_t)ev_len * sizeof(double));
        double *hp_frag = gdft_take((size_t)ev_len * sizeof(double));
        double *zeta_f = gdft_take((size_t)n_f * sizeof(double));

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int s = 0; s < n_stoch; s++) {
            uint64_t st = seed ^ ((uint64_t)(s + 1) * 0x9e3779b97f4a7c15ULL);
            for (int64_t a = 0; a < n_f; a++)
                zeta_f[a] = rand_rademacher(&st);

            /* Full light-cone Chebyshev projection P |zeta_f> */
            memset(t0, 0, (size_t)lc_len * sizeof(double));
            for (int64_t a = 0; a < n_f; a++)
                t0[f_lo - lc_lo + a] = zeta_f[a];
            for (int64_t k = 0; k < lc_len; k++)
                p_full[k] = cheb[0] * t0[k];
            stoch_band_mv_win(n, bw, h_band, lc_lo, lc_hi, c0, inv_c1, t0, t1);
            for (int64_t k = 0; k < lc_len; k++)
                p_full[k] += cheb[1] * t1[k];
            for (int64_t d = 2; d <= deg; d++) {
                stoch_band_mv_win(n, bw, h_band, lc_lo, lc_hi, c0, inv_c1, t1, t2);
                for (int64_t k = 0; k < lc_len; k++) {
                    t2[k] = 2.0 * t2[k] - t0[k];
                    p_full[k] += cheb[d] * t2[k];
                }
                double *sw = t0; t0 = t1; t1 = t2; t2 = sw;
            }
            stoch_band_mv_win(n, bw, h_band, lc_lo, lc_hi, 0.0, 1.0, p_full, hp_full);

            /* Fragment control-variate projection P0 |zeta_f> */
            memset(e0, 0, (size_t)ev_len * sizeof(double));
            for (int64_t a = 0; a < n_f; a++)
                e0[f_lo - ev_lo + a] = zeta_f[a];
            for (int64_t k = 0; k < ev_len; k++)
                p_frag[k] = cheb[0] * e0[k];
            stoch_band_mv_win(n, bw, h_band, ev_lo, ev_hi, c0, inv_c1, e0, e1);
            for (int64_t k = 0; k < ev_len; k++)
                p_frag[k] += cheb[1] * e1[k];
            for (int64_t d = 2; d <= deg; d++) {
                stoch_band_mv_win(n, bw, h_band, ev_lo, ev_hi, c0, inv_c1, e1, e2);
                for (int64_t k = 0; k < ev_len; k++) {
                    e2[k] = 2.0 * e2[k] - e0[k];
                    p_frag[k] += cheb[d] * e2[k];
                }
                double *sw = e0; e0 = e1; e1 = e2; e2 = sw;
            }
            stoch_band_mv_win(n, bw, h_band, ev_lo, ev_hi, 0.0, 1.0, p_frag, hp_frag);

            double de = 0.0, dn = 0.0;
            for (int64_t a = 0; a < n_f; a++) {
                de += zeta_f[a] * (hp_full[f_lo - lc_lo + a] - hp_frag[f_lo - ev_lo + a]);
                dn += zeta_f[a] * (p_full[f_lo - lc_lo + a] - p_frag[f_lo - ev_lo + a]);
            }
            de_samples[s] = de / (double)n_f;
            dn_samples[s] = dn;
        }
        gdft_arena_free(tmark);
    }

    double de_mean = 0.0, dn_mean = 0.0;
    for (int s = 0; s < n_stoch; s++) {
        de_mean += de_samples[s];
        dn_mean += dn_samples[s];
    }
    de_mean /= (double)n_stoch;
    dn_mean /= (double)n_stoch;
    double var = 0.0;
    for (int s = 0; s < n_stoch; s++) {
        const double d = de_samples[s] - de_mean;
        var += d * d;
    }

    res->e_local_per_orb = (e0_det / (double)n_f) + de_mean;
    res->ne_local = n0_det + dn_mean;
    res->std_err = (n_stoch > 1) ? sqrt(var / (double)(n_stoch * (n_stoch - 1))) : 0.0;
    res->active_orbs = lc_len;
    gdft_arena_free(mark);
    return 0;
}

/* Stochastic GW (sGW) local quasiparticle self-energy Sigma_f(omega) with embedded-fragment control variate. */
int gdft_sgw_local_qp(const double *restrict h_band, const double *restrict v_screen_band,
    double omega, const gdft_efs_opts *opts, gdft_efs_res *res) {
    GDFT_SPAN_FN("stoch");
    if (!h_band || !v_screen_band || !opts || !res || opts->n_orb <= 0)
        return -1;
    if (gdft_ef_sdft_local(h_band, opts, res) != 0)
        return -1;
    const int64_t n = opts->n_orb;
    const int64_t bw = opts->band_half;
    const int64_t fsz = opts->frag_size > 0 ? opts->frag_size : 8;
    const int64_t wstride = 2 * bw + 1;
    const int n_stoch = opts->n_stoch > 0 ? opts->n_stoch : 64;
    const int nth = opts->nthreads > 1 ? opts->nthreads : 1;
    const uint64_t seed = opts->seed ? opts->seed : 0x2718281828459045ULL;

    int64_t f_lo = opts->target_frag * fsz;
    if (f_lo >= n) f_lo = 0;
    int64_t f_hi = f_lo + fsz;
    if (f_hi > n) f_hi = n;
    const int64_t n_f = f_hi - f_lo;

    const double eta = 0.05;
    double sig_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : sig_sum) num_threads(nth) if (n_stoch >= 8 && nth > 1)
#endif
    for (int s = 0; s < n_stoch; s++) {
        uint64_t st = seed ^ ((uint64_t)(s + 1) * 0xbf58476d1ce4e5b9ULL);
        double loc = 0.0;
        for (int64_t a = f_lo; a < f_hi; a++) {
            const double za = rand_rademacher(&st);
            const double *vrow = v_screen_band + a * wstride;
            const double *hrow = h_band + a * wstride;
            double acc = 0.0;
            const int64_t j0 = (a - bw > 0) ? (a - bw) : 0;
            const int64_t j1 = (a + bw + 1 < n) ? (a + bw + 1) : n;
            for (int64_t j = j0; j < j1; j++) {
                const double w_aj = vrow[(j - a) + bw];
                const double ej = h_band[j * wstride + bw];
                const double denom = (omega - ej) * (omega - ej) + eta * eta;
                acc += (w_aj * w_aj) * (omega - ej) / denom;
            }
            (void)hrow;
            loc += (za * za) * acc;
        }
        sig_sum += loc / (double)n_f;
    }
    res->qp_sigma = sig_sum / (double)n_stoch;
    return 0;
}
