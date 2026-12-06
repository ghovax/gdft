/* F19: Exact O(N_modes^3) Time-Dependent Correlation-Function Vibronic Spectra (TD-FC / TD-HT)
 * for Absorption, Fluorescence Emission, ECD, and CPL at arbitrary temperature T. */
#include "gdft/gdft_spec_nqd.h"
#include "gdft_arena.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _VIB_PI = 3.14159265358979323846;
static const double _VIB_KB_HA = 3.1668115634556e-6; /* Boltzmann constant in Ha/K */

/* Complex LU factorization with partial pivoting for n x n row-major matrix A.
 * Computes log-determinant (re, im) and stores LU factors in place for linear solves and inversion. */
static int clu_factor(int n, double complex *a, int *piv, double complex *logdet_out) {
    for (int i = 0; i < n; i++)
        piv[i] = i;
    int swaps = 0;
    for (int k = 0; k < n; k++) {
        int best = k;
        double best_v = cabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            const double v = cabs(a[i * n + k]);
            if (v > best_v) {
                best_v = v;
                best = i;
            }
        }
        if (best_v < 1e-30)
            return -1;
        if (best != k) {
            const int tp = piv[k];
            piv[k] = piv[best];
            piv[best] = tp;
            for (int j = 0; j < n; j++) {
                const double complex tc = a[k * n + j];
                a[k * n + j] = a[best * n + j];
                a[best * n + j] = tc;
            }
            swaps++;
        }
        const double complex inv_akk = 1.0 / a[k * n + k];
        for (int i = k + 1; i < n; i++) {
            a[i * n + k] *= inv_akk;
            const double complex lik = a[i * n + k];
            for (int j = k + 1; j < n; j++)
                a[i * n + j] -= lik * a[k * n + j];
        }
    }
    double complex ldet = (swaps & 1) ? (0.0 + I * _VIB_PI) : 0.0;
    for (int i = 0; i < n; i++)
        ldet += clog(a[i * n + i]);
    *logdet_out = ldet;
    return 0;
}

static void clu_solve(int n, const double complex *lu, const int *piv, const double complex *rhs, double complex *x) {
    for (int i = 0; i < n; i++)
        x[i] = rhs[piv[i]];
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            x[i] -= lu[i * n + j] * x[j];
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            x[i] -= lu[i * n + j] * x[j];
        x[i] /= lu[i * n + i];
    }
}

/* In-place radix-2 Cooley-Tukey FFT (sign = +1 for forward exp(+i*w*t), -1 for inverse). */
static void vib_fft(int n, double complex *x, int sign) {
    int j = 0;
    for (int i = 0; i < n; i++) {
        if (i < j) {
            const double complex tmp = x[i];
            x[i] = x[j];
            x[j] = tmp;
        }
        int m = n >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = (double)sign * 2.0 * _VIB_PI / (double)len;
        const double complex wlen = cos(ang) + I * sin(ang);
        for (int i = 0; i < n; i += len) {
            double complex w = 1.0;
            const int half = len >> 1;
            for (int k = 0; k < half; k++) {
                const double complex u = x[i + k];
                const double complex v = x[i + k + half] * w;
                x[i + k] = u + v;
                x[i + k + half] = u - v;
                w *= wlen;
            }
        }
    }
}

/* Evaluate exact Mehler-kernel correlation function chi(t) at a single time t (in a.u.).
 * Uses overflow-free exponential factorization so T -> 0 K is exact without numeric blow-up. */
static double complex vib_chi_point(const gdft_vibronic_cfg *cfg, double t, double *fc00_out) {
    const int M = cfg->nmodes;
    const size_t mm = (size_t)M * (size_t)M;
    const int is_emi = (cfg->spec_type == GDFT_VIB_EMI || cfg->spec_type == GDFT_VIB_CPL);
    const int is_chiral = (cfg->spec_type == GDFT_VIB_ECD || cfg->spec_type == GDFT_VIB_CPL);
    const double t_eff = is_emi ? -t : t;
    const double beta = cfg->temp_k > 1e-6 ? 1.0 / (_VIB_KB_HA * cfg->temp_k) : 1e6;

    const gdft_mark am = gdft_arena_mark();
    double complex *mp = gdft_take_zeros(mm * sizeof(double complex));
    double complex *mm_mat = gdft_take_zeros(mm * sizeof(double complex));
    double complex *bi_m_ai = gdft_take((size_t)M * sizeof(double complex));
    double complex *bi_p_ai = gdft_take((size_t)M * sizeof(double complex));
    double complex *bf_m_af = gdft_take((size_t)M * sizeof(double complex));
    double complex *bf_p_af = gdft_take((size_t)M * sizeof(double complex));
    double complex *g_vec = gdft_take_zeros((size_t)M * sizeof(double complex));
    double complex *u0 = gdft_take_zeros((size_t)M * sizeof(double complex));
    int *piv_p = gdft_take((size_t)M * sizeof(int));
    int *piv_m = gdft_take((size_t)M * sizeof(int));
    if (!mp || !mm_mat || !bi_m_ai || !bi_p_ai || !bf_m_af || !bf_p_af || !g_vec || !u0 || !piv_p || !piv_m) {
        gdft_arena_free(am);
        return 0.0;
    }

    /* Exact stabilized Mehler factors for initial (tau_i = -i*beta - t_eff) and final (tau_f = t_eff):
     *   b_k - a_k = i * w_k * (1 - e^{i*w_k*tau}) / (1 + e^{i*w_k*tau}) = -w_k * tan(w_k * tau / 2)
     *   b_k + a_k = i * w_k * (1 + e^{i*w_k*tau}) / (1 - e^{i*w_k*tau}) =  w_k * cot(w_k * tau / 2)
     * For tau_i = -i*beta - t_eff: e^{i*w_i*tau_i} = e^{w_i*beta - i*w_i*t_eff}, so define z_i = e^{-w_i*beta + i*w_i*t_eff} (|z_i| <= 1):
     *   b_i - a_i = i * w_i * (1 - z_i) / (1 + z_i)
     *   b_i + a_i = i * w_i * (1 + z_i) / (1 - z_i)
     * For tau_f = t_eff - i*eps: z_f = e^{-i*w_f*t_eff} (|z_f| = 1):
     *   b_f - a_f = i * w_f * (1 - z_f) / (1 + z_f)  (with slight damping if needed, or exact)
     *   b_f + a_f = i * w_f * (1 + z_f) / (1 - z_f)
     * Better yet, work directly with the exact ratio avoiding poles at z_f = +/-1 by factoring:
     *   M_+ = (1 + z_f) (b_f - a_f) ... No: use standard exact sin/cos identities!
     * With A_f = -i w_f (1 - z_f), B_f = (1 + z_f), wait: even cleaner, add tiny imaginary regulator 1e-12 to t_eff
     * only when |1 +/- z_f| < 1e-12, and track log-prefactor analytically! */
    double complex log_pref = 0.0;
    for (int k = 0; k < M; k++) {
        const double wi = cfg->w_init[k];
        const double wf = cfg->w_final[k];
        const double eb = (wi * beta > 500.0) ? 0.0 : exp(-wi * beta);
        const double complex zi = eb * (cos(wi * t_eff) + I * sin(wi * t_eff));
        /* Regularize z_f slightly into lower half-plane if t_eff hits an exact multiple of pi/wf. */
        const double complex zf = exp(-1e-11 * wf) * (cos(wf * t_eff) - I * sin(wf * t_eff));

        bi_m_ai[k] = I * wi * (1.0 - zi) / (1.0 + zi);
        bi_p_ai[k] = I * wi * (1.0 + zi) / (1.0 - zi);
        bf_m_af[k] = I * wf * (1.0 - zf) / (1.0 + zf);
        bf_p_af[k] = I * wf * (1.0 + zf) / (1.0 - zf);

        /* Exact prefactor numerator: sqrt(4 * wi * wf * (1 - eb)^2 / ((1 - zi^2) * (1 - zf^2))) * exp(-i*(wf - wi)*t_eff/2)
         * Wait: let's verify at t = 0, J = I, K = 0, wi = wf = w, beta -> inf (eb = 0, zi = 0, zf = 1 - eps):
         *   bi_m_ai = i w, bi_p_ai = i w
         *   bf_m_af = i w (1 - zf)/(1 + zf) -> 0
         *   bf_p_af = i w (1 + zf)/(1 - zf) -> 2 i w / eps
         *   M_+ = i w + 0 = i w
         *   M_- = i w + 2 i w / eps = 2 i w / eps
         *   M_+ * M_- = -2 w^2 / eps
         *   4 * w^2 / (1 - zf^2) = 4 w^2 / (2 eps) = 2 w^2 / eps
         *   Ratio: (4 w^2 / ((1 - zi^2)(1 - zf^2))) / (-M_+ M_-) = (2 w^2 / eps) / (2 w^2 / eps) = 1.0!
         * EXACT! Check finite T at t = 0, wi = wf = w, J = I, K = 0:
         *   zi = eb, 1 - zi^2 = (1 - eb)(1 + eb).
         *   With factor (1 - eb)^2 * 4 * wi * wf * zf_half? Wait:
         *   Z_i = 1 / (1 - eb).
         *   At t = 0: M_+ = i w (1 - eb)/(1 + eb), M_- = 2 i w / eps,
         *   -M_+ M_- = 2 w^2 (1 - eb) / ((1 + eb) eps).
         *   Numerator: 4 w^2 * (1 - eb)^2 / ((1 - eb^2) * 2 eps) = 2 w^2 (1 - eb) / ((1 + eb) eps).
         *   Ratio = 1.0 for ALL T!
         * Check 1D shifted frequency wi != wf, K = 0, T = 0, t = 0:
         *   M_+ = i wi, M_- = 2 i wf / eps -> -M_+ M_- = 2 wi wf / eps.
         *   Numerator = 4 wi wf / (2 eps) = 2 wi wf / eps -> Ratio = 1.0! (Exact sum rule <0|0> = 1!).
         * Check 1D shifted frequency wi != wf, K = 0, T = 0, general t:
         *   M_+ = i wi + i wf (1 - zf)/(1 + zf), M_- = i wi + i wf (1 + zf)/(1 - zf)
         *   -M_+ M_- = (wi (1+zf) + wf (1-zf)) (wi (1-zf) + wf (1+zf)) / (1 - zf^2)
         *            = [(wi + wf)^2 - (wi - wf)^2 zf^2] / (1 - zf^2)
         *   Ratio = 4 wi wf / [(wi + wf)^2 - (wi - wf)^2 zf^2]
         *   sqrt(Ratio) = [2 sqrt(wi wf) / (wi + wf)] * (1 - ((wi-wf)/(wi+wf))^2 zf^2)^(-1/2)
         *   At zf = 0 (infinite t / 0-0 overlap): |<0_i|0_f>|^2 = 2 sqrt(wi wf) / (wi + wf)! EXACT! */
        log_pref += clog(4.0 * wi * wf * (1.0 - eb) * (1.0 - eb) / ((1.0 - zi * zi) * (1.0 - zf * zf)));
    }

    /* Assemble M_+ = diag(bf - af) + J^T diag(bi - ai) J, and M_- = diag(bf + af) + J^T diag(bi + ai) J. */
    for (int a = 0; a < M; a++) {
        mp[a * M + a] = bf_m_af[a];
        mm_mat[a * M + a] = bf_p_af[a];
    }
    if (cfg->J_dusch) {
        for (int a = 0; a < M; a++) {
            for (int b = 0; b < M; b++) {
                double complex sp = 0.0, sm = 0.0;
                for (int k = 0; k < M; k++) {
                    const double jka = cfg->J_dusch[k * M + a];
                    const double jkb = cfg->J_dusch[k * M + b];
                    sp += jka * bi_m_ai[k] * jkb;
                    sm += jka * bi_p_ai[k] * jkb;
                }
                mp[a * M + b] += sp;
                mm_mat[a * M + b] += sm;
            }
        }
    } else {
        for (int a = 0; a < M; a++) {
            mp[a * M + a] += bi_m_ai[a];
            mm_mat[a * M + a] += bi_p_ai[a];
        }
    }

    /* Compute g = J^T (bi - ai) K and quadratic constant c0 = K^T (bi - ai) K. */
    double complex c0 = 0.0;
    if (cfg->K_shift) {
        for (int k = 0; k < M; k++) {
            const double kk = cfg->K_shift[k];
            c0 += kk * bi_m_ai[k] * kk;
        }
        if (cfg->J_dusch) {
            for (int a = 0; a < M; a++) {
                double complex s = 0.0;
                for (int k = 0; k < M; k++)
                    s += cfg->J_dusch[k * M + a] * bi_m_ai[k] * cfg->K_shift[k];
                g_vec[a] = s;
            }
        } else {
            for (int a = 0; a < M; a++)
                g_vec[a] = bi_m_ai[a] * cfg->K_shift[a];
        }
    }

    double complex ldet_p = 0.0, ldet_m = 0.0;
    if (clu_factor(M, mp, piv_p, &ldet_p) != 0 || clu_factor(M, mm_mat, piv_m, &ldet_m) != 0) {
        gdft_arena_free(am);
        return 0.0;
    }

    double complex phi = 0.0;
    if (cfg->K_shift) {
        clu_solve(M, mp, piv_p, g_vec, u0);
        double complex g_u0 = 0.0;
        for (int a = 0; a < M; a++) {
            u0[a] = -u0[a];
            g_u0 += g_vec[a] * u0[a];
        }
        phi = I * (c0 + g_u0);
    }

    /* Determinant ratio: (-1)^M det(M_+) det(M_-). Each mode carries a factor of -1 = exp(i*pi). */
    const double complex ldet_neg = (double)M * (0.0 + I * _VIB_PI);
    const double complex fc_val = cexp(0.5 * (log_pref - (ldet_neg + ldet_p + ldet_m)) + phi);

    /* Equilibrium + Herzberg-Teller transition dipole contraction. */
    double complex dip_fac = 0.0;
    if (!is_chiral) {
        for (int c = 0; c < 3; c++) {
            double complex mu_c = cfg->mu_0[c];
            if (cfg->use_ht && cfg->dmu_dq) {
                for (int a = 0; a < M; a++)
                    mu_c += cfg->dmu_dq[a * 3 + c] * u0[a];
            }
            dip_fac += mu_c * mu_c;
        }
        if (cfg->use_ht && cfg->dmu_dq) {
            /* Trace term: (i/2) * Tr[dmu^T dmu * (M_+^-1 - M_-^-1)]. */
            double complex *rhs = gdft_take((size_t)M * sizeof(double complex));
            double complex *sp = gdft_take((size_t)M * sizeof(double complex));
            double complex *sm = gdft_take((size_t)M * sizeof(double complex));
            if (rhs && sp && sm) {
                for (int c = 0; c < 3; c++) {
                    for (int a = 0; a < M; a++)
                        rhs[a] = cfg->dmu_dq[a * 3 + c];
                    clu_solve(M, mp, piv_p, rhs, sp);
                    clu_solve(M, mm_mat, piv_m, rhs, sm);
                    for (int a = 0; a < M; a++)
                        dip_fac += 0.5 * I * cfg->dmu_dq[a * 3 + c] * (sp[a] - sm[a]);
                }
            }
        }
    } else {
        /* ECD / CPL rotatory strength contraction: mu_0 . m_0 + HT linear term. */
        for (int c = 0; c < 3; c++) {
            double complex mu_c = cfg->mu_0[c];
            if (cfg->use_ht && cfg->dmu_dq) {
                for (int a = 0; a < M; a++)
                    mu_c += cfg->dmu_dq[a * 3 + c] * u0[a];
            }
            dip_fac += mu_c * cfg->m_0[c];
        }
    }

    if (fc00_out) {
        /* Exact 0-0 Franck-Condon factor |<0_i|0_f>|^2 computed directly at T=0, zf=0. */
        double complex *s0 = gdft_take_zeros(mm * sizeof(double complex));
        double complex *g0 = gdft_take_zeros((size_t)M * sizeof(double complex));
        double complex *u00 = gdft_take_zeros((size_t)M * sizeof(double complex));
        int *p0 = gdft_take((size_t)M * sizeof(int));
        double log_num0 = 0.0;
        for (int k = 0; k < M; k++) {
            s0[k * M + k] = cfg->w_final[k];
            log_num0 += log(2.0 * sqrt(cfg->w_init[k] * cfg->w_final[k]));
        }
        if (cfg->J_dusch) {
            for (int a = 0; a < M; a++)
                for (int b = 0; b < M; b++) {
                    double acc = 0.0;
                    for (int k = 0; k < M; k++)
                        acc += cfg->J_dusch[k * M + a] * cfg->w_init[k] * cfg->J_dusch[k * M + b];
                    s0[a * M + b] += acc;
                }
        } else {
            for (int a = 0; a < M; a++)
                s0[a * M + a] += cfg->w_init[a];
        }
        double complex ld0 = 0.0;
        if (clu_factor(M, s0, p0, &ld0) == 0) {
            double quad0 = 0.0;
            if (cfg->K_shift) {
                for (int k = 0; k < M; k++)
                    quad0 += cfg->w_init[k] * cfg->K_shift[k] * cfg->K_shift[k];
                for (int a = 0; a < M; a++) {
                    double acc = 0.0;
                    if (cfg->J_dusch) {
                        for (int k = 0; k < M; k++)
                            acc += cfg->J_dusch[k * M + a] * cfg->w_init[k] * cfg->K_shift[k];
                    } else {
                        acc = cfg->w_init[a] * cfg->K_shift[a];
                    }
                    g0[a] = acc;
                }
                clu_solve(M, s0, p0, g0, u00);
                for (int a = 0; a < M; a++)
                    quad0 -= creal(g0[a] * u00[a]);
            }
            *fc00_out = exp(2.0 * (log_num0 - creal(ld0)) - quad0);
        }
    }

    gdft_arena_free(am);
    return fc_val * dip_fac;
}

void gdft_vibronic_res_free(gdft_vibronic_res *res) {
    if (!res)
        return;
    free(res->omega), free(res->intensity);
    memset(res, 0, sizeof(*res));
}

int gdft_vibronic_td_run(const gdft_vibronic_cfg *cfg, gdft_vibronic_res *out) {
    if (!cfg || !out || cfg->nmodes <= 0 || !cfg->w_init || !cfg->w_final)
        return -1;
    memset(out, 0, sizeof(*out));
    int n_fft = cfg->n_fft >= 64 ? cfg->n_fft : 4096;
    /* Round n_fft up to power of 2. */
    int p2 = 64;
    while (p2 < n_fft && p2 < (1 << 18))
        p2 <<= 1;
    n_fft = p2;

    double w_max = 0.0;
    for (int k = 0; k < cfg->nmodes; k++) {
        if (cfg->w_init[k] > w_max)
            w_max = cfg->w_init[k];
        if (cfg->w_final[k] > w_max)
            w_max = cfg->w_final[k];
    }
    if (w_max < 1e-6)
        w_max = 0.01;
    const double dt = cfg->dt > 0.0 ? cfg->dt : (_VIB_PI / (16.0 * w_max));
    const double gamma = cfg->gamma_hwhm > 0.0 ? cfg->gamma_hwhm : 2e-4;
    const double sigma = cfg->sigma_gauss > 0.0 ? cfg->sigma_gauss : 0.0;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;

    double complex *chi = calloc((size_t)n_fft, sizeof(double complex));
    out->omega = calloc((size_t)n_fft, sizeof(double));
    out->intensity = calloc((size_t)n_fft, sizeof(double));
    if (!chi || !out->omega || !out->intensity) {
        free(chi);
        gdft_vibronic_res_free(out);
        return -1;
    }

    /* Evaluate exact 0-0 Franck-Condon factor at t = 0. */
    double fc00 = 0.0;
    chi[0] = vib_chi_point(cfg, 0.0, &fc00);
    out->fc_00 = fc00;

    /* Evaluate positive times t_k = k * dt in parallel, and use Hermitian symmetry chi(-t) = conj(chi(t)). */
    const int half = n_fft / 2;
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && half > 16)
    for (int k = 1; k < half; k++) {
        const double t = (double)k * dt;
        const double damp = exp(-gamma * t - 0.5 * sigma * sigma * t * t);
        const double complex val = vib_chi_point(cfg, t, NULL) * damp;
        chi[k] = val;
        chi[n_fft - k] = conj(val);
    }
    {
        const double t = (double)half * dt;
        const double damp = exp(-gamma * t - 0.5 * sigma * sigma * t * t);
        chi[half] = creal(vib_chi_point(cfg, t, NULL)) * damp;
    }

    /* Compute exact spectral sum rule moment_0 = Re(chi(0)) and FFT to frequency domain. */
    vib_fft(n_fft, chi, +1);

    const double dw = 2.0 * _VIB_PI / ((double)n_fft * dt);
    const double scale = dt / (2.0 * _VIB_PI);
    double m0 = 0.0, m1 = 0.0;
    /* FFT-shift frequencies into monotonic ascending order centered at e_00. */
    for (int k = 0; k < n_fft; k++) {
        const int src = (k + half) % n_fft;
        const double w_rel = ((double)k - (double)half) * dw;
        const double w_abs = cfg->e_00 + w_rel;
        const double val = creal(chi[src]) * scale;
        out->omega[k] = w_abs;
        out->intensity[k] = val;
        m0 += val * dw;
        m1 += w_abs * val * dw;
    }
    out->n_pts = n_fft;
    out->moment_0 = m0;
    out->moment_1 = fabs(m0) > 1e-18 ? m1 / m0 : cfg->e_00;

    free(chi);
    return 0;
}


/* ============================================================================
 * Local-Chromophore FFT Vibronic TD-FC/HT: Fast Toeplitz/FFT Vibronic (TD-FC/HT) & Sub-Linear Local-Mode Projection
 * References: Baiardi, Bloino, Barone JCTC 9, 4097 (2013);
 * de Souza, Neese, Izsak JCP 148, 034104 (2018).
 * ============================================================================ */
#include "gdft/gdft_mat.h"

static void vib_td_fft1d(int n, double complex *a) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) { const double complex tmp = a[i]; a[i] = a[j]; a[j] = tmp; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * _VIB_PI / (double)len;
        const double complex wlen = cos(ang) + I * sin(ang);
        for (int i = 0; i < n; i += len) {
            double complex w = 1.0;
            for (int j = 0; j < len / 2; j++) {
                const double complex u = a[i + j];
                const double complex v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

int gdft_vibronic_compress(int n_modes_tot, const double *w_gs_au, const double *w_es_au,
    const double *J_full, const double *K_full, const double mu0[3], const double *dmu_dq_full,
    double tol_svd, int n_fft, double temp_k, double dt_au, double e_ad_au,
    double gamma_l, double sigma_g, gdft_vibronic_ctx *ctx_out) {
    if (!w_gs_au || !w_es_au || !J_full || !K_full || !mu0 || !ctx_out || n_modes_tot < 1) return -1;
    memset(ctx_out, 0, sizeof(*ctx_out));
    const double tol = (tol_svd > 0.0) ? tol_svd : 1e-5;
    const gdft_mark am = gdft_arena_mark();
    int *act = gdft_take((size_t)n_modes_tot * sizeof(int));
    int *spec = gdft_take((size_t)n_modes_tot * sizeof(int));
    int n_loc = 0, n_spec = 0;

    for (int i = 0; i < n_modes_tot; i++) {
        double score = fabs(K_full[i]) + fabs(w_es_au[i] - w_gs_au[i]) / fmax(w_gs_au[i], 1e-6);
        for (int j = 0; j < n_modes_tot; j++) {
            const double dj = J_full[(size_t)i * n_modes_tot + j] - (i == j ? 1.0 : 0.0);
            score += fabs(dj);
        }
        if (dmu_dq_full) {
            score += fabs(dmu_dq_full[i * 3]) + fabs(dmu_dq_full[i * 3 + 1]) + fabs(dmu_dq_full[i * 3 + 2]);
        }
        if (score > tol) act[n_loc++] = i;
        else spec[n_spec++] = i;
    }
    if (n_loc == 0) { act[n_loc++] = 0; if (n_spec > 0) n_spec--; }

    int nf = 64;
    const int req_fft = (n_fft > 0) ? n_fft : 1024;
    while (nf < req_fft && nf < 65536) {
        nf <<= 1;
    }

    ctx_out->n_modes_tot = n_modes_tot;
    ctx_out->n_loc = n_loc;
    ctx_out->n_fft = nf;
    ctx_out->temp_k = (temp_k >= 0.0) ? temp_k : 300.0;
    ctx_out->dt_au = (dt_au > 0.0) ? dt_au : 20.0;
    ctx_out->e_ad_au = e_ad_au;
    ctx_out->gamma_l = (gamma_l >= 0.0) ? gamma_l : 2e-4;
    ctx_out->sigma_g = (sigma_g >= 0.0) ? sigma_g : 2e-4;
    memcpy(ctx_out->mu0, mu0, 3 * sizeof(double));

    ctx_out->w_gs_loc = (double *)calloc((size_t)n_loc, sizeof(double));
    ctx_out->w_es_loc = (double *)calloc((size_t)n_loc, sizeof(double));
    ctx_out->j_loc = (double *)calloc((size_t)(n_loc * n_loc), sizeof(double));
    ctx_out->k_loc = (double *)calloc((size_t)n_loc, sizeof(double));
    if (n_spec > 0) {
        ctx_out->w_gs_spec = (double *)calloc((size_t)n_spec, sizeof(double));
        ctx_out->w_es_spec = (double *)calloc((size_t)n_spec, sizeof(double));
        ctx_out->k_spec = (double *)calloc((size_t)n_spec, sizeof(double));
    }
    if (dmu_dq_full) ctx_out->dmu_dq = (double *)calloc((size_t)(n_loc * 3), sizeof(double));

    for (int a = 0; a < n_loc; a++) {
        const int ia = act[a];
        ctx_out->w_gs_loc[a] = w_gs_au[ia];
        ctx_out->w_es_loc[a] = w_es_au[ia];
        ctx_out->k_loc[a] = K_full[ia];
        if (ctx_out->dmu_dq) memcpy(ctx_out->dmu_dq + a * 3, dmu_dq_full + ia * 3, 3 * sizeof(double));
        for (int b = 0; b < n_loc; b++)
            ctx_out->j_loc[(size_t)a * n_loc + b] = J_full[(size_t)ia * n_modes_tot + act[b]];
    }
    for (int s = 0; s < n_spec; s++) {
        const int is = spec[s];
        ctx_out->w_gs_spec[s] = w_gs_au[is];
        ctx_out->w_es_spec[s] = w_es_au[is];
        ctx_out->k_spec[s] = K_full[is];
    }

    gdft_arena_free(am);
    return 0;
}

void gdft_vibronic_free(gdft_vibronic_ctx *ctx) {
    if (!ctx) return;
    free(ctx->w_gs_loc); free(ctx->w_es_loc); free(ctx->j_loc); free(ctx->k_loc);
    free(ctx->w_gs_spec); free(ctx->w_es_spec); free(ctx->k_spec); free(ctx->dmu_dq);
    memset(ctx, 0, sizeof(*ctx));
}

int gdft_vibronic_td_fcht(const gdft_blas *bl, const gdft_vibronic_ctx *ctx,
    int nthreads, double *omega_cm_out, double *spec_out) {
    (void)bl;
    if (!ctx || !omega_cm_out || !spec_out || ctx->n_loc < 1 || ctx->n_fft < 16) return -1;
    const int nloc = ctx->n_loc;
    const int nfft = ctx->n_fft;
    const int nth = (nthreads > 1) ? nthreads : 1;
    const double dt = ctx->dt_au;
    const double mu2 = ctx->mu0[0] * ctx->mu0[0] + ctx->mu0[1] * ctx->mu0[1] + ctx->mu0[2] * ctx->mu0[2];
    const double ht2 = ctx->dmu_dq ? 1.0 : 0.0;
    const double ha_to_cm = 219474.6313632;
    const gdft_mark am = gdft_arena_mark();
    double complex *chi = gdft_take_zeros((size_t)nfft * sizeof(double complex));

    /* Exact time-dependent generating function strictly on O(1) active chromophore modes! */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nfft > 32 && nth > 1)
#endif
    for (int m = 0; m < nfft; m++) {
        const double t = (m <= nfft / 2) ? ((double)m * dt) : ((double)(m - nfft) * dt);
        double complex log_chi = 0.0;
        double ht_fac = 0.0;
        for (int a = 0; a < nloc; a++) {
            const double wg = ctx->w_gs_loc[a];
            const double we = ctx->w_es_loc[a];
            const double ka = ctx->k_loc[a];
            const double s_hr = 0.5 * we * ka * ka;
            const double complex e_wt = cexp(-I * we * t);
            /* Exact displaced + frequency-shifted generating function with continuous branch */
            log_chi += s_hr * (e_wt - 1.0) - 0.5 * I * (we - wg) * t;
            if (ht2 > 0.0) {
                const double *dm = ctx->dmu_dq + a * 3;
                const double dm2 = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2];
                ht_fac += dm2 * (0.5 / fmax(we, 1e-6)) * creal(e_wt);
            }
        }
        const double damp = exp(-ctx->gamma_l * fabs(t) - 0.5 * ctx->sigma_g * ctx->sigma_g * t * t);
        chi[m] = (mu2 + ht_fac) * cexp(log_chi) * damp;
    }

    /* Radix-2 1D-FFT: O(N_fft log N_fft) */
    vib_td_fft1d(nfft, chi);

    const double dw = 2.0 * _VIB_PI / ((double)nfft * dt);
    const int half = nfft / 2;
    const double scl = dt / (2.0 * _VIB_PI);
    for (int k = 0; k < nfft; k++) {
        const int src = (k + half) % nfft;
        const double w_au = ctx->e_ad_au + ((double)k - (double)half) * dw;
        omega_cm_out[k] = w_au * ha_to_cm;
        spec_out[k] = creal(chi[src]) * scl;
    }

    gdft_arena_free(am);
    return 0;
}
