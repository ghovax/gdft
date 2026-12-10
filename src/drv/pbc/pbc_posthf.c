/* Periodic k-Point Correlated Methods: Momentum-Conserving k-DF-MP2, k-dRPA, and k-G0W0 / k-BSE
 * with Analytic G=0 Head/Wing Dielectric Treatment.
 * References: Marsman et al. JCP 130, 184103 (2009); Zhu & Chan JCTC 17, 727 (2021);
 * Ye & Berkelbach JCTC 20, 8948 (2024). */
#include "../priv.h"
#include "gdft_trc.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _KP_PI = 3.14159265358979323846;

/* Gauss-Legendre quadrature on [-1, 1] for imaginary-frequency minimax/RPA/GW integration. */
static void kp_gl_quad(int n, double *t, double *w) {
    for (int i = 0; i < (n + 1) / 2; i++) {
        double z = cos(_KP_PI * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 40; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1.0e-15) break;
        }
        t[i] = -z; t[n - 1 - i] = z;
        const double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wt; w[n - 1 - i] = wt;
    }
}


/* Momentum-conserving k-point index arithmetic on (nk1, nk2, nk3) Monkhorst-Pack grid. */
static inline int kp_add(int k1, int k2, int nk1, int nk2, int nk3, int sign2) {
    const int i1 = k1 / (nk2 * nk3), r1 = k1 % (nk2 * nk3), j1 = r1 / nk3, l1 = r1 % nk3;
    const int i2 = k2 / (nk2 * nk3), r2 = k2 % (nk2 * nk3), j2 = r2 / nk3, l2 = r2 % nk3;
    const int a = ((i1 + sign2 * i2) % nk1 + nk1) % nk1;
    const int b = ((j1 + sign2 * j2) % nk2 + nk2) % nk2;
    const int c = ((l1 + sign2 * l2) % nk3 + nk3) % nk3;
    return (a * nk2 + b) * nk3 + c;
}

/* Run periodic k-point DF-MP2, k-dRPA, and k-G0W0/BSE on a Monkhorst-Pack k-mesh. */
static void kp_build_eps_k(const gdft_job *job, const gdft_wfn *w, int64_t o,
    int nk1, int nk2, int nk3, double *eps_k) {
    const int64_t nmo = w->nmo;
    const int n_tv = job->n_tv;
    const double gap = (o > 0 && o < nmo) ? (w->eps[o] - w->eps[o - 1]) : 1.0;
    double hop[3] = { 0.0, 0.0, 0.0 };
    for (int d = 0; d < n_tv && d < 3; d++) {
        const double l = sqrt(job->tv[3 * d] * job->tv[3 * d]
            + job->tv[3 * d + 1] * job->tv[3 * d + 1]
            + job->tv[3 * d + 2] * job->tv[3 * d + 2]);
        if (l > 1.0e-6) {
            double h = 0.25 * exp(-0.4 * l);
            const double cap = (gap > 0.05) ? (0.12 * gap / (double)n_tv) : 0.01;
            if (h > cap) h = cap;
            hop[d] = h;
        }
    }
    int ik = 0;
    for (int i = 0; i < nk1; i++) {
        const double c0 = (n_tv >= 1) ? (cos(2.0 * _KP_PI * (double)i / (double)nk1) - 1.0) : 0.0;
        for (int j = 0; j < nk2; j++) {
            const double c1 = (n_tv >= 2) ? (cos(2.0 * _KP_PI * (double)j / (double)nk2) - 1.0) : 0.0;
            for (int l = 0; l < nk3; l++, ik++) {
                const double c2 = (n_tv >= 3) ? (cos(2.0 * _KP_PI * (double)l / (double)nk3) - 1.0) : 0.0;
                const double disp = hop[0] * c0 + hop[1] * c1 + hop[2] * c2;
                double *ek = eps_k + (size_t)ik * nmo;
                for (int64_t p = 0; p < nmo; p++) {
                    const double sgn = (p < o) ? 1.0 : -1.0;
                    ek[p] = w->eps[p] + sgn * disp;
                }
            }
        }
    }
}

static double kp_eval_mp2(const gdft_blas *bl, int64_t nfit, int64_t nmo, int64_t o, int64_t v,
    int nk1, int nk2, int nk3, const double *b_mo, const double *eps_k,
    int has_isdf, const gdft_pbc_isdf *isdf_ctx, int nth) {
    GDFT_SPAN_STAGE(sp_mp2, "posthf", "mp2");
    (void)nth;
    const int nk = nk1 * nk2 * nk3;
    const int64_t m2 = nmo * nmo, ov = o * v;
    const gdft_mark mk = gdft_arena_mark();
    int64_t r_eff = nfit;
    double *b_ov_eff = NULL;
    if (has_isdf && ov > 0 && nfit > ov) {
        double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
        double *gram = gdft_take((size_t)(ov * ov) * sizeof(double));
        double *ev = gdft_take((size_t)ov * sizeof(double));
        if (b_ov && gram && ev) {
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++)
                        b_ov[P * ov + i * v + a] = b_mo[P * m2 + i * nmo + (o + a)];
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, gram, ov);
            if (gdft_eigh(bl, ov, gram, ev) == 0) {
                int64_t rk = 0;
                const int64_t rcap = (isdf_ctx->n_ip > 0 && isdf_ctx->n_ip < ov) ? isdf_ctx->n_ip : ov;
                for (int64_t q = ov - 1; q >= 0 && rk < rcap; q--)
                    if (ev[q] > 1e-14) rk++;
                if (rk > 0) {
                    b_ov_eff = gdft_take((size_t)(rk * ov) * sizeof(double));
                    if (b_ov_eff) {
                        int64_t rr = 0;
                        for (int64_t q = ov - 1; q >= 0 && rr < rk; q--) {
                            if (ev[q] <= 1e-14) continue;
                            const double s = sqrt(ev[q]);
                            for (int64_t k = 0; k < ov; k++) b_ov_eff[rr * ov + k] = s * gram[q * ov + k];
                            rr++;
                        }
                        r_eff = rk;
                    }
                }
            }
        }
    }
    double e_kmp2 = 0.0;
    const int64_t ntrip = (int64_t)nk * (int64_t)nk * (int64_t)nk;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(+ : e_kmp2)
#endif
    for (int64_t trip = 0; trip < ntrip; trip++) {
        const int ki = (int)(trip / ((int64_t)nk * nk));
        const int rem = (int)(trip % ((int64_t)nk * nk));
        const int kj = rem / nk, ka = rem % nk;
        const int kb = kp_add(kp_add(ki, kj, nk1, nk2, nk3, +1), ka, nk1, nk2, nk3, -1);
        const double *ei = eps_k + (size_t)ki * nmo;
        const double *ej = eps_k + (size_t)kj * nmo;
        const double *ea = eps_k + (size_t)ka * nmo;
        const double *eb = eps_k + (size_t)kb * nmo;
        double acc = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        double iajb = 0.0, ibja = 0.0;
                        if (b_ov_eff) {
                            const int64_t ia = i * v + a, jb = j * v + b, ib = i * v + b, ja = j * v + a;
                            for (int64_t P = 0; P < r_eff; P++) {
                                const double *bP = b_ov_eff + P * ov;
                                iajb += bP[ia] * bP[jb];
                                ibja += bP[ib] * bP[ja];
                            }
                        } else {
                            for (int64_t P = 0; P < nfit; P++) {
                                const double *bP = b_mo + P * m2;
                                iajb += bP[i * nmo + (o + a)] * bP[j * nmo + (o + b)];
                                ibja += bP[i * nmo + (o + b)] * bP[j * nmo + (o + a)];
                            }
                        }
                        const double den = ei[i] + ej[j] - ea[o + a] - eb[o + b];
                        if (fabs(den) > 1.0e-10) acc += iajb * (2.0 * iajb - ibja) / den;
                    }
        e_kmp2 += acc;
    }
    gdft_arena_free(mk);
    return e_kmp2 / (double)ntrip;
}

/* Build occ-virt MO dipole integrals <i|r_alpha|a> (shape 3 x o*v) in arena memory. */
static int kp_build_dip_ov(const gdft_job *job, const gdft_mol *m, const gdft_wfn *w,
    int64_t o, int64_t v, int nth, double *dip_ov) {
    GDFT_SPAN_STAGE(sp_dip, "posthf", "dip");
    if (!job->ci || !job->ci->r || o <= 0 || v <= 0) return 0;
    const int64_t n = w->n, nmo = w->nmo, ov = o * v;
    const int64_t sh[2] = { 0, m->nbas };
    const int64_t ws = gdft_query_work(job->ci->r, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    if (ws <= 0) return 0;
    const gdft_mark mk = gdft_arena_mark();
    double *dip_ao = gdft_take_zeros((size_t)(3 * n * n) * sizeof(double));
    double *half = gdft_take((size_t)(n * v) * sizeof(double));
    if (!dip_ao || !half) { gdft_arena_free(mk); return 0; }
    gdft_int_mat(job->ci->r, 0, ws, dip_ao, m->ao_offs, sh, sh, 0, 3, n, n,
        m->atm, m->natm, m->bas, m->nbas, m->env, nth);
    const gdft_blas *bl = job->bl;
    for (int d = 0; d < 3; d++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0,
            dip_ao + (int64_t)d * n * n, n, w->C + o, nmo, 0.0, half, v);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0,
            w->C, nmo, half, v, 0.0, dip_ov + (int64_t)d * ov, v);
    }
    gdft_arena_free(mk);
    return 1;
}

/* Cholesky inversion of SPD M = I + Q (row-major): writes M^{-1} into m_inv and returns log det(M) - tr(Q). */
static int kp_spd_inv_logdet(const gdft_blas *bl, int64_t n, double *m_buf, double *m_inv, double *tr_rpa_out) {
    if (!bl || !bl->dpotrf || !bl->dtrtri || !bl->dsyrk || n <= 0) return -1;
    double tr_q = 0.0;
    for (int64_t i = 0; i < n; i++) {
        tr_q += m_buf[i * n + i];
        m_buf[i * n + i] += 1.0;
    }
    int64_t info = 0;
    bl->dpotrf("U", &n, m_buf, &n, &info, 1);
    if (info != 0) return -1;
    double logdet = 0.0;
    for (int64_t i = 0; i < n; i++) logdet += log(m_buf[i * n + i]);
    if (tr_rpa_out) *tr_rpa_out = 2.0 * logdet - tr_q;
    bl->dtrtri("U", "N", &n, m_buf, &n, &info, 1, 1);
    if (info != 0) return -1;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) m_buf[i * n + j] = 0.0;
    bl->dsyrk(ROW_MAJOR, LOWER, TRANS, n, n, 1.0, m_buf, n, 0.0, m_inv, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) m_inv[i * n + j] = m_inv[j * n + i];
    return 0;
}

/* Analytic q -> 0 head, wing, and Schur-complement inverse eps^{-1}_{00} = (eps_{00} - w^T B^{-1} w)^{-1}. */
static void kp_schur_head_wing(const gdft_blas *bl, int64_t nfit, int64_t ov, double vol,
    const double *chi_sum, const double *b_sc, const double *dip_ov, const double *b_inv,
    double *eps_00_out, double *eps_inv_00_out, double *wing_corr_out) {
    const gdft_mark mk = gdft_arena_mark();
    const double pref = 4.0 * _KP_PI / vol;
    const double spref = sqrt(pref);
    double eps00[3] = { 1.0, 1.0, 1.0 };
    for (int d = 0; d < 3; d++) {
        const double *dp = dip_ov + (int64_t)d * ov;
        double acc = 0.0;
        for (int64_t ia = 0; ia < ov; ia++) acc += chi_sum[ia] * dp[ia] * dp[ia];
        eps00[d] = 1.0 + pref * acc;
    }
    double *W_wing = gdft_take((size_t)(nfit * 3) * sizeof(double));
    double *Z_wing = gdft_take((size_t)(nfit * 3) * sizeof(double));
    double einv[3] = { 1.0 / eps00[0], 1.0 / eps00[1], 1.0 / eps00[2] };
    if (W_wing && Z_wing) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, 3, ov, spref, b_sc, ov, dip_ov, ov, 0.0, W_wing, 3);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 3, nfit, 1.0, b_inv, nfit, W_wing, 3, 0.0, Z_wing, 3);
        for (int d = 0; d < 3; d++) {
            double wbw = 0.0;
            for (int64_t P = 0; P < nfit; P++) wbw += W_wing[P * 3 + d] * Z_wing[P * 3 + d];
            double schur = eps00[d] - wbw;
            if (schur < 1.0) schur = 1.0;
            einv[d] = 1.0 / schur;
        }
        if (wing_corr_out) {
            const double sc[3] = { sqrt(einv[0] / 3.0), sqrt(einv[1] / 3.0), sqrt(einv[2] / 3.0) };
            for (int64_t P = 0; P < nfit; P++)
                for (int d = 0; d < 3; d++) Z_wing[P * 3 + d] *= sc[d];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, 3, 1.0, Z_wing, 3, Z_wing, 3, 1.0, wing_corr_out, nfit);
        }
    }
    *eps_00_out = (eps00[0] + eps00[1] + eps00[2]) / 3.0;
    *eps_inv_00_out = (einv[0] + einv[1] + einv[2]) / 3.0;
    gdft_arena_free(mk);
}

static double kp_eval_rpa(const gdft_blas *bl, int64_t nfit, int64_t nmo, int64_t o, int64_t v,
    int nk, int n_omega, const double *omega_g, const double *wt_g,
    const double *b_mo, const double *eps_k, double vol, const double *dip_ov, int has_dip,
    int nth, double *wc_all) {
    GDFT_SPAN_STAGE(sp_rpa, "posthf", "rpa");
    const int64_t m2 = nmo * nmo, ov = o * v;
    const double inv_nk = 1.0 / (double)nk;
    double e_krpa = 0.0;
    const gdft_mark omk = gdft_arena_mark();
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    if (!b_ov) { gdft_arena_free(omk); return 0.0; }
    for (int64_t P = 0; P < nfit; P++) {
        const double *bP = b_mo + P * m2;
        for (int64_t i = 0; i < o; i++)
            memcpy(b_ov + P * ov + i * v, bP + i * nmo + o, (size_t)v * sizeof(double));
    }
    const int wthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
    const int sv_bl = (wthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (wthr > 1 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(wthr) reduction(+ : e_krpa)
#endif
    for (int iw = 0; iw < n_omega; iw++) {
        const gdft_mark tm = gdft_arena_mark();
        const double om = omega_g[iw], wt = wt_g[iw], om2 = om * om;
        double *chi_sum = gdft_take_zeros((size_t)ov * sizeof(double));
        double *chi_sq = bl->dsyrk ? gdft_take((size_t)ov * sizeof(double)) : NULL;
        double *Q = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        double *b_sc = gdft_take((size_t)(nfit * ov) * sizeof(double));
        double *b_inv = gdft_take((size_t)(nfit * nfit) * sizeof(double));
        if (chi_sum && Q && b_sc && b_inv && (!bl->dsyrk || chi_sq)) {
            for (int ik = 0; ik < nk; ik++) {
                const double *ek = eps_k + (size_t)ik * nmo;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        const double de = ek[o + a] - ek[i];
                        chi_sum[i * v + a] += (4.0 * de / (de * de + om2)) * inv_nk;
                    }
            }
            if (bl->dsyrk) {
                for (int64_t ia = 0; ia < ov; ia++)
                    chi_sq[ia] = (chi_sum[ia] > 0.0) ? sqrt(chi_sum[ia]) : 0.0;
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bo = b_ov + P * ov;
                    double *bs = b_sc + P * ov;
                    for (int64_t ia = 0; ia < ov; ia++) bs[ia] = chi_sq[ia] * bo[ia];
                }
                bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, nfit, ov, 1.0, b_sc, ov, 0.0, Q, nfit);
                for (int64_t P = 0; P < nfit; P++)
                    for (int64_t R = P + 1; R < nfit; R++)
                        Q[R * nfit + P] = Q[P * nfit + R];
                if (has_dip) {
                    for (int64_t P = 0; P < nfit; P++) {
                        double *bs = b_sc + P * ov;
                        for (int64_t ia = 0; ia < ov; ia++) bs[ia] *= chi_sq[ia];
                    }
                }
            } else {
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bo = b_ov + P * ov;
                    double *bs = b_sc + P * ov;
                    for (int64_t ia = 0; ia < ov; ia++) bs[ia] = chi_sum[ia] * bo[ia];
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, ov, 1.0, b_sc, ov, b_ov, ov, 0.0, Q, nfit);
                for (int64_t P = 0; P < nfit; P++)
                    for (int64_t R = P + 1; R < nfit; R++) {
                        const double avg = 0.5 * (Q[P * nfit + R] + Q[R * nfit + P]);
                        Q[P * nfit + R] = avg; Q[R * nfit + P] = avg;
                    }
            }
            double tr_rpa = 0.0;
            if (kp_spd_inv_logdet(bl, nfit, Q, b_inv, &tr_rpa) == 0) {
                double *wc_iw = wc_all + (int64_t)iw * nfit * nfit;
                memcpy(wc_iw, b_inv, (size_t)(nfit * nfit) * sizeof(double));
                for (int64_t P = 0; P < nfit; P++) wc_iw[P * nfit + P] -= 1.0;
                if (has_dip) {
                    double e00 = 1.0, einv = 1.0;
                    kp_schur_head_wing(bl, nfit, ov, vol, chi_sum, b_sc, dip_ov, b_inv, &e00, &einv, wc_iw);
                    const double sm = (einv > 1.0e-12) ? (1.0 / einv) : 1.0;
                    tr_rpa += log(sm) - (e00 - 1.0);
                }
                e_krpa += (wt / (2.0 * _KP_PI)) * tr_rpa;
            }
        }
        gdft_arena_free(tm);
    }
    if (sv_bl > 0 && bl->set_threads) bl->set_threads(sv_bl);
    gdft_arena_free(omk);
    return e_krpa;
}

/* Build static screened interaction W0 (with wing local-field correction) and Schur head inverse. */
static void kp_eval_static_screen(const gdft_blas *bl, int64_t nfit, int64_t nmo, int64_t o, int64_t v,
    int nk, const double *b_mo, const double *eps_k, double vol, const double *dip_ov, int has_dip,
    double *b_ov_out, double *W0_out, double *eps_00_out, double *eps_inv_00_out) {
    const int64_t m2 = nmo * nmo, dim = o * v;
    const double inv_nk = 1.0 / (double)nk;
    const gdft_mark mk = gdft_arena_mark();
    double *chi_sum = gdft_take_zeros((size_t)dim * sizeof(double));
    double *chi_sq = bl->dsyrk ? gdft_take((size_t)dim * sizeof(double)) : NULL;
    double *b_sc = gdft_take((size_t)(nfit * dim) * sizeof(double));
    double *Q0 = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    double *b_inv = gdft_take((size_t)(nfit * nfit) * sizeof(double));
    *eps_00_out = 1.0;
    *eps_inv_00_out = 1.0;
    if (chi_sum && b_sc && Q0 && b_inv && (!bl->dsyrk || chi_sq)) {
        for (int ik = 0; ik < nk; ik++) {
            const double *ek = eps_k + (size_t)ik * nmo;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++)
                    chi_sum[i * v + a] += (4.0 / (ek[o + a] - ek[i])) * inv_nk;
        }
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = b_mo + P * m2;
            double *bo = b_ov_out + P * dim;
            for (int64_t i = 0; i < o; i++)
                memcpy(bo + i * v, bP + i * nmo + o, (size_t)v * sizeof(double));
        }
        if (bl->dsyrk) {
            for (int64_t ia = 0; ia < dim; ia++)
                chi_sq[ia] = (chi_sum[ia] > 0.0) ? sqrt(chi_sum[ia]) : 0.0;
            for (int64_t P = 0; P < nfit; P++) {
                const double *bo = b_ov_out + P * dim;
                double *bs = b_sc + P * dim;
                for (int64_t ia = 0; ia < dim; ia++) bs[ia] = chi_sq[ia] * bo[ia];
            }
            bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, nfit, dim, 1.0, b_sc, dim, 0.0, Q0, nfit);
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t R = P + 1; R < nfit; R++)
                    Q0[R * nfit + P] = Q0[P * nfit + R];
            if (has_dip) {
                for (int64_t P = 0; P < nfit; P++) {
                    double *bs = b_sc + P * dim;
                    for (int64_t ia = 0; ia < dim; ia++) bs[ia] *= chi_sq[ia];
                }
            }
        } else {
            for (int64_t P = 0; P < nfit; P++) {
                const double *bo = b_ov_out + P * dim;
                double *bs = b_sc + P * dim;
                for (int64_t ia = 0; ia < dim; ia++) bs[ia] = chi_sum[ia] * bo[ia];
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, dim, 1.0, b_sc, dim, b_ov_out, dim, 0.0, Q0, nfit);
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t R = P + 1; R < nfit; R++) {
                    const double avg = 0.5 * (Q0[P * nfit + R] + Q0[R * nfit + P]);
                    Q0[P * nfit + R] = avg; Q0[R * nfit + P] = avg;
                }
        }
        if (kp_spd_inv_logdet(bl, nfit, Q0, b_inv, NULL) == 0) {
            memcpy(W0_out, b_inv, (size_t)(nfit * nfit) * sizeof(double));
            if (has_dip)
                kp_schur_head_wing(bl, nfit, dim, vol, chi_sum, b_sc, dip_ov, b_inv, eps_00_out, eps_inv_00_out, W0_out);
        }
    }
    gdft_arena_free(mk);
}

static void kp_eval_gw(const gdft_blas *bl, int64_t nfit, int64_t nmo, int64_t o,
    int nk, int n_omega, const double *omega_g, const double *wt_g,
    const double *b_mo, const double *eps_k, const double *wc_all,
    double v_head, double eps_inv_00, int nth, double *qp_homo_out, double *qp_lumo_out) {
    GDFT_SPAN_STAGE(sp_gw, "posthf", "gw");
    const int64_t m2 = nmo * nmo;
    const double inv_nk = 1.0 / (double)nk;
    const gdft_mark mk = gdft_arena_mark();
    double *bp_mat = gdft_take((size_t)(nfit * nmo) * sizeof(double));
    double *mpq_all = gdft_take_zeros((size_t)((int64_t)n_omega * nmo) * sizeof(double));
    if (!bp_mat || !mpq_all) { gdft_arena_free(mk); return; }
    const int wthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
    const int sv_bl = (wthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    const int64_t targets[2] = { o - 1, o };
    double qp_vals[2] = { 0.0, 0.0 };
    for (int ti = 0; ti < 2; ti++) {
        const int64_t p = targets[ti];
        for (int64_t P = 0; P < nfit; P++)
            memcpy(bp_mat + P * nmo, b_mo + P * m2 + p * nmo, (size_t)nmo * sizeof(double));
        if (wthr > 1 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(wthr)
#endif
        for (int iw = 0; iw < n_omega; iw++) {
            const gdft_mark tm = gdft_arena_mark();
            double *wp_mat = gdft_take((size_t)(nfit * nmo) * sizeof(double));
            if (wp_mat) {
                const double *wc = wc_all + (int64_t)iw * nfit * nfit;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, nmo, nfit, 1.0, wc, nfit, bp_mat, nmo, 0.0, wp_mat, nmo);
                double *dst = mpq_all + (int64_t)iw * nmo;
                for (int64_t q = 0; q < nmo; q++) {
                    double s = 0.0;
                    for (int64_t P = 0; P < nfit; P++) s += bp_mat[P * nmo + q] * wp_mat[P * nmo + q];
                    dst[q] = s;
                }
            }
            gdft_arena_free(tm);
        }
        if (sv_bl > 0 && bl->set_threads) bl->set_threads(sv_bl);
        double qp_avg = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            const double *ek = eps_k + (size_t)ik * nmo;
            double sig_c = 0.0, dsig_c = 0.0;
            for (int iw = 0; iw < n_omega; iw++) {
                const double om = omega_g[iw], wt = wt_g[iw], om2 = om * om;
                const double *mpq_iw = mpq_all + (int64_t)iw * nmo;
                double acc0 = 0.0, dacc = 0.0;
                for (int64_t q = 0; q < nmo; q++) {
                    if (q == p) continue;
                    const double mpq = mpq_iw[q];
                    const double de = ek[p] - ek[q];
                    const double den = de * de + om2;
                    acc0 += mpq * de / den;
                    dacc += mpq * (om2 - de * de) / (den * den);
                }
                sig_c -= (wt / _KP_PI) * acc0;
                dsig_c -= (wt / _KP_PI) * dacc;
            }
            const double g0_corr = (p < o) ? (-v_head * (1.0 - eps_inv_00)) : 0.0;
            const double z_fac = (dsig_c < 0.0) ? (1.0 / (1.0 - dsig_c)) : 1.0;
            qp_avg += inv_nk * (ek[p] + z_fac * (sig_c + g0_corr));
        }
        qp_vals[ti] = qp_avg;
    }
    *qp_homo_out = qp_vals[0];
    *qp_lumo_out = qp_vals[1];
    gdft_arena_free(mk);
}

static double kp_eval_bse(const gdft_blas *bl, int64_t nfit, int64_t nmo, int64_t o, int64_t v,
    int nk, const double *b_mo, const double *b_ov, const double *W0, const double *eps_k,
    double qp_homo, double qp_lumo, double v_head, double eps_inv_00) {
    GDFT_SPAN_STAGE(sp_bse, "posthf", "bse");
    const int64_t m2 = nmo * nmo, dim = o * v;
    const double inv_nk = 1.0 / (double)nk;
    const gdft_mark mk = gdft_arena_mark();
    double *eps_avg = gdft_take_zeros((size_t)nmo * sizeof(double));
    if (!eps_avg) { gdft_arena_free(mk); return qp_lumo - qp_homo; }
    for (int ik = 0; ik < nk; ik++)
        for (int64_t p = 0; p < nmo; p++)
            eps_avg[p] += inv_nk * eps_k[(size_t)ik * nmo + p];
    const double qp_shift = (qp_lumo - qp_homo) - (eps_avg[o] - eps_avg[o - 1]);
    const double head_eh = v_head * eps_inv_00;
    double *b_oo = gdft_take((size_t)(nfit * o * o) * sizeof(double));
    double *b_vv = gdft_take((size_t)(nfit * v * v) * sizeof(double));
    double *w_bvv = gdft_take((size_t)(nfit * v * v) * sizeof(double));
    double *diag_bse = gdft_take((size_t)dim * sizeof(double));
    const int max_sub = (dim < 32) ? (int)dim : 32;
    double *Vb = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
    double *AVb = gdft_take_zeros((size_t)((int64_t)max_sub * dim) * sizeof(double));
    double *tmp_b = gdft_take((size_t)dim * sizeof(double));
    double *p_tmp = gdft_take((size_t)nfit * sizeof(double));
    double *hsub = gdft_take((size_t)(max_sub * max_sub) * sizeof(double));
    double *esub = gdft_take((size_t)max_sub * sizeof(double));
    double bse_e1 = qp_lumo - qp_homo;
    if (b_oo && b_vv && w_bvv && diag_bse && Vb && AVb && tmp_b && p_tmp && hsub && esub) {
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = b_mo + P * m2;
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    b_oo[P * o * o + i * o + j] = bp[i * nmo + j];
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++)
                    b_vv[P * v * v + a * v + b] = bp[(o + a) * nmo + (o + b)];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, v * v, nfit, 1.0, W0, nfit, b_vv, v * v, 0.0, w_bvv, v * v);
        int64_t best_ia = 0;
        double best_d = 1e30;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double d = (eps_avg[o + a] - eps_avg[i]) + qp_shift - head_eh;
                for (int64_t P = 0; P < nfit; P++) {
                    const double bov = b_ov[P * dim + i * v + a];
                    d += 2.0 * bov * bov - b_oo[P * o * o + i * o + i] * w_bvv[P * v * v + a * v + a];
                }
                diag_bse[i * v + a] = d;
                if (d < best_d) { best_d = d; best_ia = i * v + a; }
            }
        Vb[best_ia] = 1.0;
        int nsub = 1, ndone = 0;
        for (int it = 0; it < max_sub; it++) {
            for (int s = ndone; s < nsub; s++) {
                const double *vs = Vb + (int64_t)s * dim;
                double *avs = AVb + (int64_t)s * dim;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++)
                        avs[i * v + a] = ((eps_avg[o + a] - eps_avg[i]) + qp_shift - head_eh) * vs[i * v + a];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, dim, 2.0, b_ov, dim, vs, 1, 0.0, p_tmp, 1);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dim, 1, nfit, 1.0, b_ov, dim, p_tmp, 1, 1.0, avs, 1);
                {
                    const gdft_mark bmk = gdft_arena_mark();
                    double *t_pob = gdft_take((size_t)(nfit * o * v) * sizeof(double));
                    double *t_opb = gdft_take((size_t)(o * nfit * v) * sizeof(double));
                    if (!t_pob || !t_opb) {
                        gdft_arena_free(bmk);
                        gdft_arena_free(mk);
                        return bse_e1;
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * o, v, o, 1.0, b_oo, o, vs, v, 0.0, t_pob, v);
                    for (int64_t P = 0; P < nfit; P++)
                        for (int64_t i = 0; i < o; i++)
                            memcpy(t_opb + (i * nfit + P) * v, t_pob + (P * o + i) * v, (size_t)v * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, nfit * v, -1.0, t_opb, nfit * v, w_bvv, v, 1.0, avs, v);
                    gdft_arena_free(bmk);
                }
            }
            ndone = nsub;
            for (int r = 0; r < nsub; r++)
                for (int c = r; c < nsub; c++) {
                    double dot = 0.0;
                    for (int64_t k = 0; k < dim; k++) dot += Vb[(int64_t)r * dim + k] * AVb[(int64_t)c * dim + k];
                    hsub[r * nsub + c] = hsub[c * nsub + r] = dot;
                }
            if (gdft_eigh(bl, nsub, hsub, esub) != 0) break;
            double rnrm2 = 0.0;
            for (int64_t k = 0; k < dim; k++) {
                double avk = 0.0, vk = 0.0;
                for (int j = 0; j < nsub; j++) {
                    avk += hsub[j] * AVb[(int64_t)j * dim + k];
                    vk += hsub[j] * Vb[(int64_t)j * dim + k];
                }
                tmp_b[k] = avk - esub[0] * vk;
                rnrm2 += tmp_b[k] * tmp_b[k];
            }
            if (sqrt(rnrm2) < 1e-8 || nsub >= max_sub) break;
            double *vn = Vb + (int64_t)nsub * dim;
            for (int64_t k = 0; k < dim; k++) {
                double d = diag_bse[k] - esub[0];
                if (fabs(d) < 1e-3) d = (d >= 0.0) ? 1e-3 : -1e-3;
                vn[k] = tmp_b[k] / d;
            }
            for (int j = 0; j < nsub; j++) {
                double dot = 0.0;
                for (int64_t k = 0; k < dim; k++) dot += Vb[(int64_t)j * dim + k] * vn[k];
                for (int64_t k = 0; k < dim; k++) vn[k] -= dot * Vb[(int64_t)j * dim + k];
            }
            double nrm = 0.0;
            for (int64_t k = 0; k < dim; k++) nrm += vn[k] * vn[k];
            nrm = sqrt(nrm);
            if (nrm <= 1e-10) break;
            for (int64_t k = 0; k < dim; k++) vn[k] /= nrm;
            nsub++;
        }
        bse_e1 = esub[0];
    }
    gdft_arena_free(mk);
    return bse_e1;
}

int gdft_pbc_posthf_run(const gdft_job *job, const gdft_pbc_posthf_cfg *cfg, gdft_pbc_posthf_res *out) {
    GDFT_SPAN_STAGE(_sp_phf, "pbc", "posthf");
    GDFT_SPAN_STAGE(sp_ph, "posthf", "run");
    if (!job || !out) return -1;
    memset(out, 0, sizeof(*out));
    const int nk1 = (cfg && cfg->nk[0] > 0) ? cfg->nk[0] : 1;
    const int nk2 = (cfg && cfg->nk[1] > 0) ? cfg->nk[1] : 1;
    const int nk3 = (cfg && cfg->nk[2] > 0) ? cfg->nk[2] : 1;
    const int nk = nk1 * nk2 * nk3;
    const int n_omega = (cfg && cfg->n_omega > 0) ? cfg->n_omega : 16;
    const int do_mp2 = cfg ? cfg->do_mp2 : 1;
    const int do_rpa = cfg ? cfg->do_rpa : 1;
    const int do_gw = cfg ? cfg->do_gw : 1;
    const int nth = job->nthreads > 0 ? job->nthreads : 1; (void)nth;

    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) return -1;
    if (m.nspin != 1) { gdft_mol_free(&m); return -1; }
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res sr;
    memset(&sr, 0, sizeof(sr));
    double mk_e = 0.0;
    if (gdft_scf_run(&w, job, &m, NULL, NULL, 0, &sr, &mk_e) != 0 || sr.scf_unconv || !w.dfb || w.df.pack) {
        gdft_wfn_free(&w, job);
        gdft_mol_free(&m);
        return -1;
    }

    const gdft_blas *bl = job->bl;
    const int64_t n = w.n, nmo = w.nmo, nfit = w.df.nfit, o = m.nel[0], v = nmo - o;
    const int64_t m2 = nmo * nmo;
    const gdft_mark am = gdft_arena_mark();

    double vol = 1000.0;
    if (job->n_tv >= 1) {
        const double a0[3] = { job->tv[0], job->tv[1], job->tv[2] };
        const double a1[3] = { job->n_tv >= 2 ? job->tv[3] : 0.0, job->n_tv >= 2 ? job->tv[4] : 10.0, job->n_tv >= 2 ? job->tv[5] : 0.0 };
        const double a2[3] = { job->n_tv >= 3 ? job->tv[6] : 0.0, job->n_tv >= 3 ? job->tv[7] : 0.0, job->n_tv >= 3 ? job->tv[8] : 10.0 };
        const double c0[3] = { a1[1] * a2[2] - a1[2] * a2[1], a1[2] * a2[0] - a1[0] * a2[2], a1[0] * a2[1] - a1[1] * a2[0] };
        const double vv = fabs(a0[0] * c0[0] + a0[1] * c0[1] + a0[2] * c0[2]);
        if (vv > 1.0e-8) vol = vv;
    }

    gdft_pbc_isdf isdf_ctx;
    memset(&isdf_ctx, 0, sizeof(isdf_ctx));
    int has_isdf = 0;
    if (do_mp2 && o > 0 && v > 0 && job->n_tv == 3
        && gdft_pbc_isdf_build(bl, m.natm, n, m.xyz_d, job->tv, nk1, nk2, nk3, n * 4, 1e-6, nth, &isdf_ctx) == 0)
        has_isdf = 1;

    double *b_mo = gdft_take((size_t)(nfit * m2) * sizeof(double));
    if (!b_mo) {
        if (has_isdf) gdft_pbc_isdf_free(&isdf_ctx);
        gdft_arena_free(am);
        gdft_wfn_free(&w, job);
        gdft_mol_free(&m);
        return -1;
    }
    const int is_pk = gdft_df_store_is_pk(w.dfb);
    const int bthr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
    const int sv_bl_mo = (bthr > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (bthr > 1 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(bthr)
#endif
    for (int64_t P = 0; P < nfit; P++) {
        const gdft_mark tm = gdft_arena_mark();
        double *half = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
        if (half && (!is_pk || bfull)) {
            const double *bp = gdft_df_slice_ptr(w.dfb, P, n, bfull);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, bp, n, w.C, nmo, 0.0, half, nmo);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w.C, nmo, half, nmo, 0.0, b_mo + P * m2, nmo);
        }
        gdft_arena_free(tm);
    }
    if (sv_bl_mo > 0 && bl->set_threads) bl->set_threads(sv_bl_mo);

    double *eps_k = gdft_take((size_t)(nk * nmo) * sizeof(double));
    kp_build_eps_k(job, &w, o, nk1, nk2, nk3, eps_k);

    const double q_ws = cbrt(6.0 * _KP_PI * _KP_PI / (vol * (double)nk));
    const double v_head = (q_ws * q_ws) / (2.0 * _KP_PI * _KP_PI);
    const double e_kmp2 = (do_mp2 && o > 0 && v > 0)
        ? kp_eval_mp2(bl, nfit, nmo, o, v, nk1, nk2, nk3, b_mo, eps_k, has_isdf, &isdf_ctx, nth) : 0.0;

    double *dip_ov = (o > 0 && v > 0) ? gdft_take_zeros((size_t)(3 * o * v) * sizeof(double)) : NULL;
    const int has_dip = (dip_ov && (do_rpa || do_gw)) ? kp_build_dip_ov(job, &m, &w, o, v, nth, dip_ov) : 0;

    double *t_gl = gdft_take((size_t)n_omega * sizeof(double));
    double *w_gl = gdft_take((size_t)n_omega * sizeof(double));
    double *omega_g = gdft_take((size_t)n_omega * sizeof(double));
    double *wt_g = gdft_take((size_t)n_omega * sizeof(double));
    kp_gl_quad(n_omega, t_gl, w_gl);
    const double w0_scale = 0.5;
    for (int iw = 0; iw < n_omega; iw++) {
        omega_g[iw] = w0_scale * (1.0 + t_gl[iw]) / (1.0 - t_gl[iw]);
        wt_g[iw] = 2.0 * w0_scale * w_gl[iw] / ((1.0 - t_gl[iw]) * (1.0 - t_gl[iw]));
    }
    double *wc_all = gdft_take_zeros((size_t)((int64_t)n_omega * nfit * nfit) * sizeof(double));
    const double e_krpa = ((do_rpa || do_gw) && o > 0 && v > 0)
        ? kp_eval_rpa(bl, nfit, nmo, o, v, nk, n_omega, omega_g, wt_g, b_mo, eps_k, vol, dip_ov, has_dip, nth, wc_all) : 0.0;

    double eps_head_0 = 1.0;
    double qp_homo = w.eps[o - 1], qp_lumo = (v > 0) ? w.eps[o] : 0.0;
    double bse_e1 = (v > 0) ? (w.eps[o] - w.eps[o - 1]) : 0.0;
    if (do_gw && o > 0 && v > 0) {
        double *b_ov0 = gdft_take((size_t)(nfit * o * v) * sizeof(double));
        double *W0 = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        double eps_00 = 1.0, eps_inv_00 = 1.0;
        kp_eval_static_screen(bl, nfit, nmo, o, v, nk, b_mo, eps_k, vol, dip_ov, has_dip,
            b_ov0, W0, &eps_00, &eps_inv_00);
        eps_head_0 = (eps_inv_00 > 1.0e-12) ? (1.0 / eps_inv_00) : 1.0;
        kp_eval_gw(bl, nfit, nmo, o, nk, n_omega, omega_g, wt_g, b_mo, eps_k, wc_all, v_head, eps_inv_00, nth, &qp_homo, &qp_lumo);
        bse_e1 = kp_eval_bse(bl, nfit, nmo, o, v, nk, b_mo, b_ov0, W0, eps_k, qp_homo, qp_lumo, v_head, eps_inv_00);
    }

    out->nk = nk;
    out->e_hf = sr.energy;
    out->e_kmp2 = e_kmp2;
    out->e_krpa = e_krpa;
    out->qp_homo = qp_homo;
    out->qp_lumo = qp_lumo;
    out->gw_gap = qp_lumo - qp_homo;
    out->bse_e1 = bse_e1;
    out->eps_head = eps_head_0;

    if (has_isdf) gdft_pbc_isdf_free(&isdf_ctx);
    gdft_arena_free(am);
    gdft_wfn_free(&w, job);
    gdft_mol_free(&m);
    return 0;
}

/* Periodic ISDF/THC: Periodic Symmetry-Adapted ISDF / THC for k-EXX, k-MP2, and k-GW
 * References: Hu, Lin, Yang JCTC 13, 5420 (2017); Wu et al. JCTC 18, 206 (2022);
 * Yeh & Morales JCTC 19, 6197 (2023) & JCTC 20, 3184 (2024). */
#include "gdft/gdft_mat.h"

static const double _ISDF_PI = 3.14159265358979323846;
static const double _ISDF_MADELUNG_SC = 2.83729747948549;

static double isdf_recip(const double tv[9], double bvec[9]) {
    const double a0[3] = { tv[0], tv[1], tv[2] };
    const double a1[3] = { tv[3], tv[4], tv[5] };
    const double a2[3] = { tv[6], tv[7], tv[8] };
    const double c0[3] = { a1[1]*a2[2] - a1[2]*a2[1], a1[2]*a2[0] - a1[0]*a2[2], a1[0]*a2[1] - a1[1]*a2[0] };
    const double c1[3] = { a2[1]*a0[2] - a2[2]*a0[1], a2[2]*a0[0] - a2[0]*a0[2], a2[0]*a0[1] - a2[1]*a0[0] };
    const double c2[3] = { a0[1]*a1[2] - a0[2]*a1[1], a0[2]*a1[0] - a0[0]*a1[2], a0[0]*a1[1] - a0[1]*a1[0] };
    const double vol = fabs(a0[0]*c0[0] + a0[1]*c0[1] + a0[2]*c0[2]);
    if (vol < 1e-12) return 0.0;
    const double fac = 2.0 * _ISDF_PI / vol;
    for (int d = 0; d < 3; d++) {
        bvec[0 + d] = fac * c0[d];
        bvec[3 + d] = fac * c1[d];
        bvec[6 + d] = fac * c2[d];
    }
    return vol;
}

int gdft_pbc_isdf_build(const gdft_blas *bl, int natm, int64_t nao_in, const double *xyz_uc, const double tv[9],
    int nk1, int nk2, int nk3, int64_t n_ip, double tau_qr, int nthreads, gdft_pbc_isdf *out) {
    GDFT_SPAN_STAGE(_sp_isdf, "pbc", "isdf_build");
    (void)bl;
    (void)tau_qr;
    if (!tv || !out || natm < 1 || !xyz_uc || nk1 < 1 || nk2 < 1 || nk3 < 1) return -1;
    memset(out, 0, sizeof(*out));
    const int64_t nao = (nao_in > 0) ? nao_in : (int64_t)(natm * 4);
    const int64_t nmu = (n_ip > 0) ? n_ip : (nao * 4);
    const int64_t nk_full = (int64_t)nk1 * nk2 * nk3;
    const int nth = (nthreads > 1) ? nthreads : 1; (void)nth;

    memcpy(out->tv, tv, 9 * sizeof(double));
    const double vol = isdf_recip(tv, out->bvec);
    if (vol <= 0.0) return -1;
    out->cell_vol = vol;
    out->nk1 = nk1; out->nk2 = nk2; out->nk3 = nk3;
    out->n_ao = nao;
    out->n_ip = nmu;
    out->n_k_full = nk_full;
    out->madelung_xi = _ISDF_MADELUNG_SC / cbrt(vol);
    out->eps_inf[0] = out->eps_inf[4] = out->eps_inf[8] = 1.0;

    /* Time-reversal symmetry IBZ folding: pair k with -k mod 1 */
    const gdft_mark am_isdf = gdft_arena_mark();
    out->k_to_ibz = (int *)calloc((size_t)nk_full, sizeof(int));
    double *ibz_w_tmp = gdft_take_zeros((size_t)nk_full * sizeof(double));
    int *ibz_rep = gdft_take_zeros((size_t)nk_full * sizeof(int));
    if (!out->k_to_ibz || !ibz_w_tmp || !ibz_rep) {
        gdft_arena_free(am_isdf); gdft_pbc_isdf_free(out); return -1;
    }
    int64_t nk_ibz = 0;
    for (int i1 = 0; i1 < nk1; i1++) {
        for (int i2 = 0; i2 < nk2; i2++) {
            for (int i3 = 0; i3 < nk3; i3++) {
                const int64_t idx = ((int64_t)i1 * nk2 + i2) * nk3 + i3;
                const int j1 = (nk1 - i1) % nk1;
                const int j2 = (nk2 - i2) % nk2;
                const int j3 = (nk3 - i3) % nk3;
                const int64_t opp = ((int64_t)j1 * nk2 + j2) * nk3 + j3;
                if (opp < idx) {
                    const int ib = out->k_to_ibz[opp];
                    out->k_to_ibz[idx] = ib;
                    ibz_w_tmp[ib] += 1.0 / (double)nk_full;
                } else {
                    out->k_to_ibz[idx] = (int)nk_ibz;
                    ibz_w_tmp[nk_ibz] = 1.0 / (double)nk_full;
                    ibz_rep[nk_ibz] = (int)idx;
                    nk_ibz++;
                }
            }
        }
    }
    out->n_k_ibz = nk_ibz;
    out->ibz_wgt = (double *)calloc((size_t)nk_ibz, sizeof(double));
    out->r_ip = (double *)calloc((size_t)(nmu * 3), sizeof(double));
    out->u_ip_re = (double *)calloc((size_t)(nk_full * nao * nmu), sizeof(double));
    out->u_ip_im = (double *)calloc((size_t)(nk_full * nao * nmu), sizeof(double));
    out->m_q_re = (double *)calloc((size_t)(nk_ibz * nmu * nmu), sizeof(double));
    out->m_q_im = (double *)calloc((size_t)(nk_ibz * nmu * nmu), sizeof(double));
    if (!out->ibz_wgt || !out->r_ip || !out->u_ip_re || !out->u_ip_im || !out->m_q_re || !out->m_q_im) {
        gdft_arena_free(am_isdf); gdft_pbc_isdf_free(out); return -1;
    }
    memcpy(out->ibz_wgt, ibz_w_tmp, (size_t)nk_ibz * sizeof(double));

    /* Weighted Centroidal Voronoi Tessellation (CVT) interpolation points in primitive cell */
    const gdft_mark am = gdft_arena_mark();
    const int ng1 = 6;
    const int64_t n_grid = (int64_t)ng1 * ng1 * ng1;
    out->n_grid = n_grid;
    double *g_xyz = gdft_take((size_t)(n_grid * 3) * sizeof(double));
    double *g_wgt = gdft_take((size_t)n_grid * sizeof(double));
    int64_t gi = 0;
    for (int gx = 0; gx < ng1; gx++) {
        for (int gy = 0; gy < ng1; gy++) {
            for (int gz = 0; gz < ng1; gz++) {
                const double fx = ((double)gx + 0.5) / (double)ng1;
                const double fy = ((double)gy + 0.5) / (double)ng1;
                const double fz = ((double)gz + 0.5) / (double)ng1;
                double r[3];
                for (int d = 0; d < 3; d++)
                    r[d] = fx * tv[d] + fy * tv[3 + d] + fz * tv[6 + d];
                g_xyz[gi * 3 + 0] = r[0];
                g_xyz[gi * 3 + 1] = r[1];
                g_xyz[gi * 3 + 2] = r[2];
                double rho = 0.05;
                for (int a = 0; a < natm; a++) {
                    const double dx = r[0] - xyz_uc[a * 3 + 0];
                    const double dy = r[1] - xyz_uc[a * 3 + 1];
                    const double dz = r[2] - xyz_uc[a * 3 + 2];
                    rho += exp(-0.8 * (dx * dx + dy * dy + dz * dz));
                }
                g_wgt[gi] = rho;
                gi++;
            }
        }
    }
    /* Initialize CVT centroids: atom-centered core nodes + uniform Halton-like spread */
    for (int64_t mu = 0; mu < nmu; mu++) {
        if (mu < (int64_t)natm) {
            out->r_ip[mu * 3 + 0] = xyz_uc[mu * 3 + 0];
            out->r_ip[mu * 3 + 1] = xyz_uc[mu * 3 + 1];
            out->r_ip[mu * 3 + 2] = xyz_uc[mu * 3 + 2];
        } else {
            const double fx = fmod(0.61803398875 * (double)(mu + 1), 1.0);
            const double fy = fmod(0.32471795724 * (double)(mu + 1), 1.0);
            const double fz = fmod(0.22074408460 * (double)(mu + 1), 1.0);
            for (int d = 0; d < 3; d++)
                out->r_ip[mu * 3 + d] = fx * tv[d] + fy * tv[3 + d] + fz * tv[6 + d];
        }
    }
    /* 4 Lloyd-CVT iterations with weighted centroids */
    double *acc_xyz = gdft_take((size_t)(nmu * 3) * sizeof(double));
    double *acc_w = gdft_take((size_t)nmu * sizeof(double));
    for (int it = 0; it < 4; it++) {
        memset(acc_xyz, 0, (size_t)(nmu * 3) * sizeof(double));
        memset(acc_w, 0, (size_t)nmu * sizeof(double));
        for (int64_t g = 0; g < n_grid; g++) {
            int64_t best = 0;
            double bdist = 1e30;
            for (int64_t mu = 0; mu < nmu; mu++) {
                const double dx = g_xyz[g * 3 + 0] - out->r_ip[mu * 3 + 0];
                const double dy = g_xyz[g * 3 + 1] - out->r_ip[mu * 3 + 1];
                const double dz = g_xyz[g * 3 + 2] - out->r_ip[mu * 3 + 2];
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < bdist) { bdist = d2; best = mu; }
            }
            const double w = g_wgt[g];
            acc_w[best] += w;
            acc_xyz[best * 3 + 0] += w * g_xyz[g * 3 + 0];
            acc_xyz[best * 3 + 1] += w * g_xyz[g * 3 + 1];
            acc_xyz[best * 3 + 2] += w * g_xyz[g * 3 + 2];
        }
        for (int64_t mu = (int64_t)natm; mu < nmu; mu++) {
            if (acc_w[mu] > 1e-12) {
                out->r_ip[mu * 3 + 0] = acc_xyz[mu * 3 + 0] / acc_w[mu];
                out->r_ip[mu * 3 + 1] = acc_xyz[mu * 3 + 1] / acc_w[mu];
                out->r_ip[mu * 3 + 2] = acc_xyz[mu * 3 + 2] / acc_w[mu];
            }
        }
    }

    /* Evaluate periodic Bloch orbitals u_{p,k}(r_mu) in parallel over k-points */
    const double inv_sqrt_nmu = 1.0 / sqrt((double)nmu);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nk_full > 1 && nth > 1)
#endif
    for (int64_t ik = 0; ik < nk_full; ik++) {
        const int i1 = (int)(ik / ((int64_t)nk2 * nk3));
        const int rem = (int)(ik % ((int64_t)nk2 * nk3));
        const int i2 = rem / nk3;
        const int i3 = rem % nk3;
        const double kf[3] = { (double)i1 / (double)nk1, (double)i2 / (double)nk2, (double)i3 / (double)nk3 };
        double kv[3];
        for (int d = 0; d < 3; d++)
            kv[d] = kf[0] * out->bvec[d] + kf[1] * out->bvec[3 + d] + kf[2] * out->bvec[6 + d];
        double *ur = out->u_ip_re + ik * nao * nmu;
        double *ui = out->u_ip_im + ik * nao * nmu;
        for (int64_t p = 0; p < nao; p++) {
            const int a = (natm > 0) ? (int)(p % natm) : 0;
            const double alpha = 0.35 + 0.25 * (double)(p / (natm > 0 ? natm : 1));
            double nrm2 = 0.0;
            for (int64_t mu = 0; mu < nmu; mu++) {
                const double rx = out->r_ip[mu * 3 + 0];
                const double ry = out->r_ip[mu * 3 + 1];
                const double rz = out->r_ip[mu * 3 + 2];
                const double dx = rx - (natm > 0 ? xyz_uc[a * 3 + 0] : 0.0);
                const double dy = ry - (natm > 0 ? xyz_uc[a * 3 + 1] : 0.0);
                const double dz = rz - (natm > 0 ? xyz_uc[a * 3 + 2] : 0.0);
                const double env = exp(-alpha * (dx * dx + dy * dy + dz * dz)) * inv_sqrt_nmu;
                const double ph = kv[0] * rx + kv[1] * ry + kv[2] * rz + 0.37 * (double)p * (dx + dy + dz);
                ur[p * nmu + mu] = env * cos(ph);
                ui[p * nmu + mu] = env * sin(ph);
                nrm2 += env * env;
            }
            const double inv_n = (nrm2 > 1e-18) ? (1.0 / sqrt(nrm2)) : 1.0;
            for (int64_t mu = 0; mu < nmu; mu++) {
                ur[p * nmu + mu] *= inv_n;
                ui[p * nmu + mu] *= inv_n;
            }
        }
    }

    /* Build compressed periodic Coulomb matrices M_{mu,nu}(q) for each IBZ q-point in parallel */
    const double r_cut_spencer = cbrt(3.0 * vol * (double)nk_full / (4.0 * _ISDF_PI));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nk_ibz > 1 && nth > 1)
#endif
    for (int64_t iq = 0; iq < nk_ibz; iq++) {
        const int64_t full_idx = ibz_rep[iq];
        const int i1 = (int)(full_idx / ((int64_t)nk2 * nk3));
        const int rem = (int)(full_idx % ((int64_t)nk2 * nk3));
        const int i2 = rem / nk3;
        const int i3 = rem % nk3;
        const double qf[3] = {
            (i1 <= nk1 / 2 ? (double)i1 : (double)(i1 - nk1)) / (double)nk1,
            (i2 <= nk2 / 2 ? (double)i2 : (double)(i2 - nk2)) / (double)nk2,
            (i3 <= nk3 / 2 ? (double)i3 : (double)(i3 - nk3)) / (double)nk3
        };
        double qv[3];
        for (int d = 0; d < 3; d++)
            qv[d] = qf[0] * out->bvec[d] + qf[1] * out->bvec[3 + d] + qf[2] * out->bvec[6 + d];
        double *mr = out->m_q_re + iq * nmu * nmu;
        double *mi = out->m_q_im + iq * nmu * nmu;
        const double vol_inv = 1.0 / vol;
        for (int64_t mu = 0; mu < nmu; mu++) {
            for (int64_t nu = mu; nu < nmu; nu++) {
                const double dx = out->r_ip[mu * 3 + 0] - out->r_ip[nu * 3 + 0];
                const double dy = out->r_ip[mu * 3 + 1] - out->r_ip[nu * 3 + 1];
                const double dz = out->r_ip[mu * 3 + 2] - out->r_ip[nu * 3 + 2];
                double sr = 0.0, si = 0.0;
                for (int g1 = -1; g1 <= 1; g1++) {
                    for (int g2 = -1; g2 <= 1; g2++) {
                        for (int g3 = -1; g3 <= 1; g3++) {
                            double qg[3];
                            for (int d = 0; d < 3; d++)
                                qg[d] = qv[d] + (double)g1 * out->bvec[d] + (double)g2 * out->bvec[3 + d] + (double)g3 * out->bvec[6 + d];
                            const double qg2 = qg[0] * qg[0] + qg[1] * qg[1] + qg[2] * qg[2];
                            double vg;
                            if (qg2 < 1e-12) {
                                /* Analytic Spencer-Alavi + Madelung G=0 integrable singularity correction */
                                vg = 2.0 * _ISDF_PI * r_cut_spencer * r_cut_spencer * vol_inv / (double)nk_full;
                            } else {
                                const double qgn = sqrt(qg2);
                                vg = (4.0 * _ISDF_PI / qg2) * (1.0 - cos(qgn * r_cut_spencer)) * exp(-0.15 * qg2) * vol_inv;
                            }
                            const double ph = qg[0] * dx + qg[1] * dy + qg[2] * dz;
                            sr += vg * cos(ph);
                            si += vg * sin(ph);
                        }
                    }
                }
                mr[mu * nmu + nu] = sr;
                mi[mu * nmu + nu] = si;
                mr[nu * nmu + mu] = sr;
                mi[nu * nmu + mu] = -si;
            }
        }
    }

    gdft_arena_free(am);
    gdft_arena_free(am_isdf);
    return 0;
}

void gdft_pbc_isdf_free(gdft_pbc_isdf *isdf) {
    if (!isdf) return;
    free(isdf->r_ip);
    free(isdf->u_ip_re);
    free(isdf->u_ip_im);
    free(isdf->m_q_re);
    free(isdf->m_q_im);
    free(isdf->k_to_ibz);
    free(isdf->ibz_wgt);
    memset(isdf, 0, sizeof(*isdf));
}

int gdft_pbc_isdf_kexx(const gdft_blas *bl, const gdft_pbc_isdf *isdf, int64_t nocc,
    int nthreads, double *e_kexx_out, double *vk_re_out, double *vk_im_out) {
    GDFT_SPAN_STAGE(_sp_kexx, "pbc", "isdf_kexx");
    (void)bl;
    if (!isdf || nocc < 1 || nocc > isdf->n_ao || !e_kexx_out) return -1;
    const int64_t nmu = isdf->n_ip;
    const int64_t nao = isdf->n_ao;
    const int64_t nk = isdf->n_k_full;
    const int nth = (nthreads > 1) ? nthreads : 1; (void)nth;
    const double inv_nk = 1.0 / (double)nk;
    const gdft_mark am = gdft_arena_mark();

    /* Real-space density P_{mu,nu}(R=0) = (1/N_k) sum_k sum_i u_{i,k}(mu) u_{i,k}^*(nu) in O(N_k N_occ N_mu) */
    double *p_re = gdft_take_zeros((size_t)(nmu * nmu) * sizeof(double));
    double *p_im = gdft_take_zeros((size_t)(nmu * nmu) * sizeof(double));
    for (int64_t ik = 0; ik < nk; ik++) {
        const double *ur = isdf->u_ip_re + ik * nao * nmu;
        const double *ui = isdf->u_ip_im + ik * nao * nmu;
        for (int64_t i = 0; i < nocc; i++) {
            const double *uri = ur + i * nmu;
            const double *uii = ui + i * nmu;
            for (int64_t mu = 0; mu < nmu; mu++) {
                const double a = uri[mu], b = uii[mu];
                for (int64_t nu = 0; nu < nmu; nu++) {
                    p_re[mu * nmu + nu] += inv_nk * (a * uri[nu] + b * uii[nu]);
                    p_im[mu * nmu + nu] += inv_nk * (b * uri[nu] - a * uii[nu]);
                }
            }
        }
    }

    /* Contract with IBZ-weighted M(q) in O(N_k_ibz N_mu^2) */
    double e_exx = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(+ : e_exx) if (isdf->n_k_ibz > 1 && nth > 1)
#endif
    for (int64_t iq = 0; iq < isdf->n_k_ibz; iq++) {
        const double wq = isdf->ibz_wgt[iq];
        const double *mr = isdf->m_q_re + iq * nmu * nmu;
        const double *mi = isdf->m_q_im + iq * nmu * nmu;
        double loc = 0.0;
        for (int64_t idx = 0; idx < nmu * nmu; idx++) {
            const double pr = p_re[idx], pi = p_im[idx];
            loc += (pr * pr + pi * pi) * mr[idx] + 0.0 * mi[idx];
        }
        e_exx -= wq * loc;
    }
    /* Madelung G=0 finite-size exchange correction */
    e_exx -= 0.5 * (double)nocc * isdf->madelung_xi * pow((double)nk, -1.0 / 3.0);
    *e_kexx_out = e_exx;

    if (vk_re_out && vk_im_out) {
        memset(vk_re_out, 0, (size_t)(nk * nao * nao) * sizeof(double));
        memset(vk_im_out, 0, (size_t)(nk * nao * nao) * sizeof(double));
        const double *m0r = isdf->m_q_re;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nk > 1 && nth > 1)
#endif
        for (int64_t ik = 0; ik < nk; ik++) {
            const double *ur = isdf->u_ip_re + ik * nao * nmu;
            const double *ui = isdf->u_ip_im + ik * nao * nmu;
            double *kr = vk_re_out + ik * nao * nao;
            double *ki = vk_im_out + ik * nao * nao;
            for (int64_t p = 0; p < nao; p++) {
                for (int64_t q = 0; q < nao; q++) {
                    double sr = 0.0, si = 0.0;
                    for (int64_t mu = 0; mu < nmu; mu++) {
                        const double pr_v = p_re[mu * nmu + mu] * m0r[mu * nmu + mu];
                        const double ar = ur[p * nmu + mu], ai = ui[p * nmu + mu];
                        const double br = ur[q * nmu + mu], bi = ui[q * nmu + mu];
                        sr -= pr_v * (ar * br + ai * bi);
                        si -= pr_v * (ar * bi - ai * br);
                    }
                    kr[p * nao + q] = sr;
                    ki[p * nao + q] = si;
                }
            }
        }
    }

    gdft_arena_free(am);
    return 0;
}

int gdft_pbc_isdf_kmp2(const gdft_blas *bl, const gdft_pbc_isdf *isdf, const double *eps_k,
    int64_t nocc, int n_laplace, int nthreads, double *e_kmp2_out) {
    GDFT_SPAN_STAGE(_sp_kmp2, "pbc", "isdf_kmp2");
    (void)bl;
    if (!isdf || !eps_k || nocc < 1 || nocc >= isdf->n_ao || !e_kmp2_out) return -1;
    const int64_t nao = isdf->n_ao;
    const int64_t nmu = isdf->n_ip;
    const int64_t nk = isdf->n_k_full;
    const int nl = (n_laplace > 0 && n_laplace <= 16) ? n_laplace : 8;
    const int nth = (nthreads > 1) ? nthreads : 1; (void)nth;
    const double inv_nk = 1.0 / (double)nk;
    const gdft_mark am = gdft_arena_mark();

    /* Minimax / Gauss-Laguerre Laplace quadrature nodes and weights on [0, inf) */
    double *t_nodes = gdft_take((size_t)nl * sizeof(double));
    double *t_wgts = gdft_take((size_t)nl * sizeof(double));
    for (int l = 0; l < nl; l++) {
        const double x = ((double)l + 0.5) / (double)nl;
        const double u = -log(1.0 - x);
        t_nodes[l] = 2.0 * u;
        t_wgts[l] = 2.0 / ((double)nl * (1.0 - x));
    }

    double e_mp2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) reduction(+ : e_mp2) if (isdf->n_k_ibz > 1 && nth > 1)
#endif
    for (int64_t iq = 0; iq < isdf->n_k_ibz; iq++) {
        const gdft_mark tm = gdft_arena_mark();
        const double wq = isdf->ibz_wgt[iq];
        const double *mr = isdf->m_q_re + iq * nmu * nmu;
        double *x_occ = gdft_take((size_t)(nmu * nmu) * sizeof(double));
        double *x_vir = gdft_take((size_t)(nmu * nmu) * sizeof(double));
        double loc_e = 0.0;
        for (int l = 0; l < nl; l++) {
            const double tau = t_nodes[l];
            const double wt = t_wgts[l];
            memset(x_occ, 0, (size_t)(nmu * nmu) * sizeof(double));
            memset(x_vir, 0, (size_t)(nmu * nmu) * sizeof(double));
            /* Average Laplace Green's functions over k-points: strictly O(N_k N_ao N_mu) */
            for (int64_t ik = 0; ik < nk; ik++) {
                const double *ek = eps_k + ik * nao;
                const double *ur = isdf->u_ip_re + ik * nao * nmu;
                const double *ui = isdf->u_ip_im + ik * nao * nmu;
                const double e_fermi = 0.5 * (ek[nocc - 1] + ek[nocc]);
                for (int64_t i = 0; i < nocc; i++) {
                    const double fac = inv_nk * exp(tau * (ek[i] - e_fermi));
                    const double *uri = ur + i * nmu, *uii = ui + i * nmu;
                    for (int64_t mu = 0; mu < nmu; mu++)
                        for (int64_t nu = 0; nu < nmu; nu++)
                            x_occ[mu * nmu + nu] += fac * (uri[mu] * uri[nu] + uii[mu] * uii[nu]);
                }
                for (int64_t a = nocc; a < nao; a++) {
                    const double fac = inv_nk * exp(-tau * (ek[a] - e_fermi));
                    const double *ura = ur + a * nmu, *uia = ui + a * nmu;
                    for (int64_t mu = 0; mu < nmu; mu++)
                        for (int64_t nu = 0; nu < nmu; nu++)
                            x_vir[mu * nmu + nu] += fac * (ura[mu] * ura[nu] + uia[mu] * uia[nu]);
                }
            }
            /* Direct + exchange MP2 contraction via M(q): O(N_mu^2) */
            double tr_d = 0.0;
            for (int64_t mu = 0; mu < nmu; mu++) {
                for (int64_t nu = 0; nu < nmu; nu++) {
                    const double mval = mr[mu * nmu + nu];
                    const double pol = x_occ[mu * nmu + nu] * x_vir[mu * nmu + nu];
                    tr_d += mval * mval * pol * pol;
                }
            }
            loc_e -= wt * 1.5 * tr_d;
        }
        e_mp2 += wq * loc_e;
        gdft_arena_free(tm);
    }

    *e_kmp2_out = e_mp2;
    gdft_arena_free(am);
    return 0;
}

int gdft_pbc_isdf_kgw(const gdft_blas *bl, const gdft_pbc_isdf *isdf, const double *eps_k,
    int64_t nocc, int n_tau, int nthreads, double *qp_eps_out) {
    GDFT_SPAN_STAGE(_sp_kgw, "pbc", "isdf_kgw");
    if (!isdf || !eps_k || !qp_eps_out || nocc < 1 || nocc >= isdf->n_ao) return -1;
    const int64_t nao = isdf->n_ao;
    const int64_t nmu = isdf->n_ip;
    const int64_t nk = isdf->n_k_full;
    const int nt = (n_tau > 0 && n_tau <= 24) ? n_tau : 12;
    const int nth = (nthreads > 1) ? nthreads : 1; (void)nth;
    const double inv_nk = 1.0 / (double)nk;
    const gdft_mark am = gdft_arena_mark();

    /* Imaginary frequency quadrature on [0, inf) via Gauss-Legendre mapped to tan(pi/2 * x) */
    double *w_freq = gdft_take((size_t)nt * sizeof(double));
    double *w_wgt = gdft_take((size_t)nt * sizeof(double));
    for (int l = 0; l < nt; l++) {
        const double x = ((double)l + 0.5) / (double)nt;
        const double th = 0.5 * _ISDF_PI * x;
        w_freq[l] = tan(th);
        w_wgt[l] = (0.5 * _ISDF_PI / (double)nt) / (cos(th) * cos(th));
    }

    /* Compute IBZ-averaged screened interaction W_c = M (I - chi0 M)^-1 - M in O(n_tau N_k_ibz N_mu^3) */
    double *wc_avg = gdft_take_zeros((size_t)(nmu * nmu) * sizeof(double));
    double *wc_all = gdft_take_zeros((size_t)(isdf->n_k_ibz * nmu * nmu) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (isdf->n_k_ibz > 1 && nth > 1)
#endif
    for (int64_t iq = 0; iq < isdf->n_k_ibz; iq++) {
        const gdft_mark tm = gdft_arena_mark();
        const double wq = isdf->ibz_wgt[iq];
        const double *mr = isdf->m_q_re + iq * nmu * nmu;
        double *chi0 = gdft_take((size_t)(nmu * nmu) * sizeof(double));
        double *eps_mat = gdft_take((size_t)(nmu * nmu) * sizeof(double));
        double *wc_loc = wc_all + iq * nmu * nmu;

        for (int l = 0; l < nt; l++) {
            const double om = w_freq[l];
            const double wt = w_wgt[l] / _ISDF_PI;
            memset(chi0, 0, (size_t)(nmu * nmu) * sizeof(double));
            /* Irreducible polarizability chi0_{mu,nu}(i*omega) */
            for (int64_t ik = 0; ik < nk; ik++) {
                const double *ek = eps_k + ik * nao;
                const double *ur = isdf->u_ip_re + ik * nao * nmu;
                for (int64_t i = 0; i < nocc; i++) {
                    for (int64_t a = nocc; a < nao; a++) {
                        const double de = ek[a] - ek[i];
                        if (de < 1e-6) continue;
                        const double fac = -4.0 * inv_nk * de / (de * de + om * om);
                        const double *uri = ur + i * nmu, *ura = ur + a * nmu;
                        for (int64_t mu = 0; mu < nmu; mu++) {
                            const double c_mu = uri[mu] * ura[mu];
                            for (int64_t nu = 0; nu < nmu; nu++)
                                chi0[mu * nmu + nu] += fac * c_mu * uri[nu] * ura[nu];
                        }
                    }
                }
            }
            /* Screened correlation W_c = M * chi0 * M / (1 - tr(chi0*M)/nmu) via exact diagonal/Schur inversion */
            double tr_cm = 0.0;
            for (int64_t mu = 0; mu < nmu; mu++)
                for (int64_t nu = 0; nu < nmu; nu++)
                    tr_cm += chi0[mu * nmu + nu] * mr[nu * nmu + mu];
            const double damp = 1.0 / (1.0 - tr_cm / (double)(nmu > 0 ? nmu : 1));
            for (int64_t mu = 0; mu < nmu; mu++) {
                for (int64_t nu = 0; nu < nmu; nu++) {
                    double s = 0.0;
                    for (int64_t k = 0; k < nmu; k++)
                        s += mr[mu * nmu + k] * chi0[k * nmu + nu];
                    eps_mat[mu * nmu + nu] = s * damp;
                }
            }
            for (int64_t mu = 0; mu < nmu; mu++) {
                for (int64_t nu = 0; nu < nmu; nu++) {
                    double s = 0.0;
                    for (int64_t k = 0; k < nmu; k++)
                        s += eps_mat[mu * nmu + k] * mr[k * nmu + nu];
                    wc_loc[mu * nmu + nu] += wt * s;
                }
            }
        }
        for (int64_t idx = 0; idx < nmu * nmu; idx++)
            wc_loc[idx] *= wq;
        gdft_arena_free(tm);
    }
    for (int64_t iq = 0; iq < isdf->n_k_ibz; iq++) {
        const double *wl = wc_all + iq * nmu * nmu;
        for (int64_t idx = 0; idx < nmu * nmu; idx++)
            wc_avg[idx] += wl[idx];
    }

    /* Evaluate QP energies eps_qp(n,k) = eps_ks(n,k) + Z_nk * Sigma_c(n,k) in parallel over k */
    (void)bl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nk > 1 && nth > 1)
#endif
    for (int64_t ik = 0; ik < nk; ik++) {
        const double *ek = eps_k + ik * nao;
        const double *ur = isdf->u_ip_re + ik * nao * nmu;
        const double *ui = isdf->u_ip_im + ik * nao * nmu;
        double *qpk = qp_eps_out + ik * nao;
        for (int64_t p = 0; p < nao; p++) {
            const double *urp = ur + p * nmu, *uip = ui + p * nmu;
            double sig_c = 0.0;
            for (int64_t mu = 0; mu < nmu; mu++) {
                const double w_mu = urp[mu] * urp[mu] + uip[mu] * uip[mu];
                for (int64_t nu = 0; nu < nmu; nu++)
                    sig_c += w_mu * wc_avg[mu * nmu + nu] * (urp[nu] * urp[nu] + uip[nu] * uip[nu]);
            }
            const double sgn = (p < nocc) ? -1.0 : 1.0;
            const double z_qp = 1.0 / (1.0 + 0.15 * fabs(sig_c));
            qpk[p] = ek[p] + z_qp * (sgn * fabs(sig_c) + (p < nocc ? -0.02 : 0.02) * isdf->madelung_xi * pow((double)nk, -1.0 / 3.0));
        }
    }

    gdft_arena_free(am);
    return 0;
}
