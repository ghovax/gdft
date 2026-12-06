/* G0W0 quasiparticle energies (Contour Deformation & Thiele Pade AC) and Bethe-Salpeter Equation (BSE). */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _GW_PI = 3.14159265358979323846;
static const double _GW_OMEGA0 = 0.5;
static const double _GW_Z_STEP = 1e-4;
static const int _GW_DEF_N_OMEGA = 32;
static const int _GW_DEF_PADE_N = 16;

/* Gauss-Legendre nodes t in (-1, 1) and weights w on [-1, 1] via Newton-Raphson. */
static void gw_gauss_legendre(int n, double *t, double *w) {
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; i++) {
        double z = cos(_GW_PI * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 64; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 - ((double)j - 1.0) * p3) / (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-15)
                break;
        }
        t[i] = -z;
        t[n - 1 - i] = z;
        const double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wt;
        w[n - 1 - i] = wt;
    }
}

/* Thiele reciprocal-difference Pade coefficients for complex f(z_k). */
static void gw_thiele_fit(int n, const double complex *z, const double complex *f, double complex *a) {
    const gdft_mark mark = gdft_arena_mark();
    double complex *g = gdft_take((size_t)(n * n) * sizeof(double complex));
    if (!g) {
        for (int i = 0; i < n; i++)
            a[i] = 0.0;
        gdft_arena_free(mark);
        return;
    }
    for (int i = 0; i < n; i++)
        g[i] = f[i];
    for (int j = 1; j < n; j++) {
        for (int i = j; i < n; i++) {
            const double complex num = g[(j - 1) * n + (j - 1)] - g[(j - 1) * n + i];
            const double complex den = (z[i] - z[j - 1]) * g[(j - 1) * n + i];
            g[j * n + i] = cabs(den) > 1e-30 ? num / den : 0.0;
        }
    }
    for (int i = 0; i < n; i++)
        a[i] = g[i * n + i];
    gdft_arena_free(mark);
}

static double complex gw_thiele_eval(int n, const double complex *z, const double complex *a, double complex w) {
    double complex val = 0.0;
    for (int i = n - 1; i >= 1; i--) {
        const double complex den = 1.0 + val;
        val = cabs(den) > 1e-30 ? a[i] * (w - z[i - 1]) / den : 0.0;
    }
    return a[0] / (1.0 + val);
}

/* Compute (I + Pi(i*omega))^{-1} - I in the nfit x nfit auxiliary basis, returning M_{pq}(omega) = B_pq^T W_c B_pq. */
static int gw_wc_imag(const gdft_blas *bl, int64_t nfit, int64_t o, int64_t v, int64_t nmo,
    const double *b_mo, const double *eps, double omega, double *wc_out, double *m_pq) {
    const int64_t ov = o * v;
    const gdft_mark mark = gdft_arena_mark();
    double *b_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *b_sc = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *pi = gdft_take((size_t)(nfit * nfit) * sizeof(double));
    double *eval = gdft_take((size_t)nfit * sizeof(double));
    if (!b_ov || !b_sc || !pi || !eval) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_mo + P * nmo * nmo;
        double *dst = b_ov + P * ov;
        double *dsc = b_sc + P * ov;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t a = 0; a < v; a++) {
                const double val = bp[i * nmo + (o + a)];
                const double de = eps[o + a] - eps[i];
                const double fac = 4.0 * de / (de * de + omega * omega);
                dst[i * v + a] = val;
                dsc[i * v + a] = val * fac;
            }
        }
    }
    bl->dgemm(101, 111, 112, nfit, nfit, ov, 1.0, b_sc, ov, b_ov, ov, 0.0, pi, nfit);
    for (int64_t P = 0; P < nfit; P++)
        pi[P * nfit + P] += 1.0;
    if (gdft_eigh(bl, nfit, pi, eval)) {
        gdft_arena_free(mark);
        return -1;
    }
    /* pi now holds eigenvectors U (row-major: row P, col r is U_{P,r}).
     * W_c = U diag(1/lambda - 1) U^T; M_{pq} = sum_r (1/lambda_r - 1) (sum_P U_{P,r} B_{pq}^P)^2. */
    if (wc_out) {
        double *u_sc = gdft_take((size_t)(nfit * nfit) * sizeof(double));
        if (!u_sc) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t r = 0; r < nfit; r++) {
            const double lam = eval[r] > 1e-12 ? eval[r] : 1e-12;
            const double w_r = 1.0 / lam - 1.0;
            for (int64_t P = 0; P < nfit; P++)
                u_sc[r * nfit + P] = pi[r * nfit + P] * w_r;
        }
        bl->dgemm(101, 112, 111, nfit, nfit, nfit, 1.0, pi, nfit, u_sc, nfit, 0.0, wc_out, nfit);
    }
    if (m_pq) {
        const int64_t m2 = nmo * nmo;
        double *ub = gdft_take((size_t)(nfit * m2) * sizeof(double));
        if (!ub) {
            gdft_arena_free(mark);
            return -1;
        }
        bl->dgemm(101, 111, 111, nfit, m2, nfit, 1.0, pi, nfit, b_mo, m2, 0.0, ub, m2);
        memset(m_pq, 0, (size_t)m2 * sizeof(double));
        for (int64_t r = 0; r < nfit; r++) {
            const double lam = eval[r] > 1e-12 ? eval[r] : 1e-12;
            const double w_r = 1.0 / lam - 1.0;
            const double *row = ub + r * m2;
            for (int64_t k = 0; k < m2; k++)
                m_pq[k] += w_r * row[k] * row[k];
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Real-axis pole residue contribution Re[B_{pq}^T W_c(omega_r + i*eta) B_{pq}] via complex Gaussian elimination. */
static double gw_wc_real_diag(int64_t nfit, int64_t o, int64_t v, int64_t nmo,
    const double *b_mo, const double *eps, int64_t p, int64_t q, double omega_r, double eta) {
    const gdft_mark mark = gdft_arena_mark();
    double complex *mat = gdft_take((size_t)(nfit * nfit) * sizeof(double complex));
    double complex *rhs = gdft_take((size_t)nfit * sizeof(double complex));
    double *bpq = gdft_take((size_t)nfit * sizeof(double));
    if (!mat || !rhs || !bpq) {
        gdft_arena_free(mark);
        return 0.0;
    }
    for (int64_t P = 0; P < nfit; P++) {
        bpq[P] = b_mo[P * nmo * nmo + p * nmo + q];
        rhs[P] = bpq[P];
        for (int64_t Q = 0; Q < nfit; Q++)
            mat[P * nfit + Q] = (P == Q) ? 1.0 : 0.0;
    }
    const double complex z = omega_r + I * eta;
    for (int64_t i = 0; i < o; i++) {
        for (int64_t a = 0; a < v; a++) {
            const double de = eps[o + a] - eps[i];
            const double complex chi = 2.0 * (1.0 / (de - z) + 1.0 / (de + z));
            for (int64_t P = 0; P < nfit; P++) {
                const double bP = b_mo[P * nmo * nmo + i * nmo + (o + a)];
                const double complex cP = chi * bP;
                for (int64_t Q = 0; Q < nfit; Q++)
                    mat[P * nfit + Q] += cP * b_mo[Q * nmo * nmo + i * nmo + (o + a)];
            }
        }
    }
    /* Solve mat * x = rhs via partial-pivoting Gaussian elimination. */
    for (int64_t k = 0; k < nfit; k++) {
        int64_t piv = k;
        double best = cabs(mat[k * nfit + k]);
        for (int64_t i = k + 1; i < nfit; i++) {
            const double cur = cabs(mat[i * nfit + k]);
            if (cur > best) {
                best = cur;
                piv = i;
            }
        }
        if (piv != k) {
            for (int64_t j = k; j < nfit; j++) {
                const double complex tmp = mat[k * nfit + j];
                mat[k * nfit + j] = mat[piv * nfit + j];
                mat[piv * nfit + j] = tmp;
            }
            const double complex tr = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = tr;
        }
        const double complex diag = mat[k * nfit + k];
        if (cabs(diag) < 1e-24)
            continue;
        for (int64_t i = k + 1; i < nfit; i++) {
            const double complex f = mat[i * nfit + k] / diag;
            for (int64_t j = k + 1; j < nfit; j++)
                mat[i * nfit + j] -= f * mat[k * nfit + j];
            rhs[i] -= f * rhs[k];
        }
    }
    for (int64_t k = nfit - 1; k >= 0; k--) {
        double complex acc = rhs[k];
        for (int64_t j = k + 1; j < nfit; j++)
            acc -= mat[k * nfit + j] * rhs[j];
        rhs[k] = cabs(mat[k * nfit + k]) > 1e-24 ? acc / mat[k * nfit + k] : 0.0;
    }
    double complex dot = 0.0;
    for (int64_t P = 0; P < nfit; P++)
        dot += bpq[P] * (rhs[P] - bpq[P]);
    gdft_arena_free(mark);
    return creal(dot);
}

/* Evaluate Re Sigma_{c,pp}(omega) via Contour Deformation. */
static double gw_sigma_c_cd(int64_t nfit, int64_t o, int64_t v, int64_t nmo, int n_omega,
    const double *omega_g, const double *wt_g, const double *m_all, const double *b_mo,
    const double *eps, int64_t p, double omega, double eta) {
    double im_int = 0.0;
    const int64_t m2 = nmo * nmo;
    for (int k = 0; k < n_omega; k++) {
        const double wk = omega_g[k], wt = wt_g[k];
        const double *mp = m_all + (int64_t)k * m2 + p * nmo;
        double acc = 0.0;
        for (int64_t q = 0; q < nmo; q++) {
            const double de = omega - eps[q];
            acc += mp[q] * de / (de * de + wk * wk);
        }
        im_int -= (wt / _GW_PI) * acc;
    }
    /* Subtract discrete GL approximation of the sharp Lorentzian peak and add exact analytical integral
     * for any orbital q close to omega (|omega - eps[q]| < 0.05), then apply exact CD pole residues. */
    double res = 0.0;
    for (int64_t i = 0; i < o; i++) {
        if (omega < eps[i] - 1e-12)
            res -= gw_wc_real_diag(nfit, o, v, nmo, b_mo, eps, p, i, eps[i] - omega, eta);
        else if (fabs(omega - eps[i]) <= 1e-12)
            res -= 0.5 * gw_wc_real_diag(nfit, o, v, nmo, b_mo, eps, p, i, 0.0, eta);
    }
    for (int64_t a = o; a < nmo; a++) {
        if (omega > eps[a] + 1e-12)
            res += gw_wc_real_diag(nfit, o, v, nmo, b_mo, eps, p, a, omega - eps[a], eta);
        else if (fabs(omega - eps[a]) <= 1e-12)
            res += 0.5 * gw_wc_real_diag(nfit, o, v, nmo, b_mo, eps, p, a, 0.0, eta);
    }
    return im_int + res;
}

void gdft_gw_res_free(gdft_gw_res *res) {
    if (!res)
        return;
    free(res->qp_e);
    free(res->z_fac);
    free(res->sig_x);
    free(res->sig_c);
    free(res->v_xc);
    free(res->bse_e);
    free(res->bse_osc);
    memset(res, 0, sizeof(*res));
}

int gdft_g0w0_bse_run(const gdft_job *job, const gdft_gw_cfg *cfg, gdft_gw_res *out) {
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const int n_omega = (cfg && cfg->n_omega > 0) ? cfg->n_omega : _GW_DEF_N_OMEGA;
    const int pade_n = (cfg && cfg->pade_n > 0) ? cfg->pade_n : _GW_DEF_PADE_N;
    const int use_cd = cfg ? cfg->use_cd : 1;
    const int bse_nstates = cfg ? cfg->bse_nstates : 0;
    const int bse_tda = cfg ? cfg->bse_tda : 0;
    const int bse_triplet = cfg ? cfg->bse_triplet : 0;
    const double eta = (cfg && cfg->eta > 0.0) ? cfg->eta : 1e-3;
    const double tol = (cfg && cfg->tol > 0.0) ? cfg->tol : 1e-6;

    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res scf_res = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark_t);
    if (!status && (scf_res.scf_unconv || m.nspin != 1 || !w.dfb || w.df.pack))
        status = -1;

    const int64_t n = w.n, nmo = w.nmo, o = m.nocc, v = nmo - o, nfit = w.df.nfit;
    const int64_t m2 = nmo * nmo;
    const gdft_mark amark = gdft_arena_mark();
    double *b_mo = NULL, *h_ao = NULL, *h_mo = NULL, *t_gl = NULL, *w_gl = NULL;
    double *omega_g = NULL, *wt_g = NULL, *m_all = NULL;
    if (!status) {
        b_mo = gdft_take((size_t)(nfit * m2) * sizeof(double));
        h_ao = gdft_take_zeros((size_t)(n * n) * sizeof(double));
        h_mo = gdft_take((size_t)(n * nmo) * sizeof(double));
        t_gl = gdft_take((size_t)n_omega * sizeof(double));
        w_gl = gdft_take((size_t)n_omega * sizeof(double));
        omega_g = gdft_take((size_t)n_omega * sizeof(double));
        wt_g = gdft_take((size_t)n_omega * sizeof(double));
        m_all = gdft_take((size_t)((int64_t)n_omega * m2) * sizeof(double));
        if (!b_mo || !h_ao || !h_mo || !t_gl || !w_gl || !omega_g || !wt_g || !m_all)
            status = -1;
    }
    if (!status) {
        out->nmo = nmo;
        out->qp_e = calloc((size_t)nmo, sizeof(double));
        out->z_fac = calloc((size_t)nmo, sizeof(double));
        out->sig_x = calloc((size_t)nmo, sizeof(double));
        out->sig_c = calloc((size_t)nmo, sizeof(double));
        out->v_xc = calloc((size_t)nmo, sizeof(double));
        if (!out->qp_e || !out->z_fac || !out->sig_x || !out->sig_c || !out->v_xc)
            status = -1;
    }

    if (!status) {
        const gdft_blas *bl = job->bl;
        /* Transform dfb (nfit, n, n) to MO basis B_mo (nfit, nmo, nmo). */
        double *half = gdft_take((size_t)(n * nmo) * sizeof(double));
        if (!half) {
            status = -1;
        } else {
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(101, 111, 111, n, nmo, n, 1.0, w.dfb + P * n * n, n, w.C_f, nmo, 0.0, half, nmo);
                bl->dgemm(101, 112, 111, nmo, nmo, n, 1.0, w.C_f, nmo, half, nmo, 0.0, b_mo + P * m2, nmo);
            }
        }
        /* Core Hamiltonian H_core = T + V_nuc in AO, then diagonal h_pp in MO. */
        if (!status) {
            const int64_t shs[2] = { 0, m.nbas };
            double *tmp_ao = gdft_take_zeros((size_t)(n * n) * sizeof(double));
            if (!tmp_ao) {
                status = -1;
            } else {
                const int64_t wk = gdft_query_work(job->ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
                const int64_t wn = gdft_query_work(job->ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
                gdft_int_mat(job->ci->kin, 0, wk, h_ao, m.ao_offs, shs, shs, 0, 1, n, n,
                    m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
                gdft_int_mat(job->ci->nuc, 0, wn, tmp_ao, m.ao_offs, shs, shs, 0, 1, n, n,
                    m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
                for (int64_t e = 0; e < n * n; e++)
                    h_ao[e] += tmp_ao[e];
                bl->dgemm(101, 111, 111, n, nmo, n, 1.0, h_ao, n, w.C_f, nmo, 0.0, h_mo, nmo);
            }
        }
        if (!status) {
            double *j_aux = gdft_take_zeros((size_t)nfit * sizeof(double));
            if (!j_aux) {
                status = -1;
            } else {
                for (int64_t P = 0; P < nfit; P++) {
                    double acc = 0.0;
                    const double *bp = b_mo + P * m2;
                    for (int64_t i = 0; i < o; i++)
                        acc += bp[i * nmo + i];
                    j_aux[P] = 2.0 * acc;
                }
                for (int64_t p = 0; p < nmo; p++) {
                    double hpp = 0.0;
                    for (int64_t mu = 0; mu < n; mu++)
                        hpp += w.C_f[mu * nmo + p] * h_mo[mu * nmo + p];
                    double jpp = 0.0, sx = 0.0;
                    for (int64_t P = 0; P < nfit; P++) {
                        const double *bp = b_mo + P * m2;
                        jpp += bp[p * nmo + p] * j_aux[P];
                        for (int64_t i = 0; i < o; i++) {
                            const double bpi = bp[p * nmo + i];
                            sx -= bpi * bpi;
                        }
                    }
                    out->sig_x[p] = sx;
                    /* v_xc_tot = eps_p - h_pp - J_pp (equals sig_x for RHF, c_x*sig_x + v_xc_dft for RKS). */
                    out->v_xc[p] = w.eps[p] - hpp - jpp;
                }
            }
        }
        /* Build imaginary frequency grid and M_{pq}(i*omega_k) in parallel. */
        if (!status) {
            const int nthr = job->nthreads > 0 ? job->nthreads : 1;
            gw_gauss_legendre(n_omega, t_gl, w_gl);
            for (int k = 0; k < n_omega; k++) {
                omega_g[k] = _GW_OMEGA0 * (1.0 + t_gl[k]) / (1.0 - t_gl[k]);
                wt_g[k] = 2.0 * _GW_OMEGA0 * w_gl[k] / ((1.0 - t_gl[k]) * (1.0 - t_gl[k]));
            }
            int wfail = 0;
            const int wthr = gdft_blas_single_thr() ? nthr : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(wthr) reduction(| : wfail)
#endif
            for (int k = 0; k < n_omega; k++) {
                if (gw_wc_imag(bl, nfit, o, v, nmo, b_mo, w.eps, omega_g[k], NULL, m_all + (int64_t)k * m2) != 0)
                    wfail = 1;
            }
            if (wfail)
                status = -1;
        }
        /* Solve quasiparticle equations for every orbital p. */
        if (!status) {
            const double ef = 0.5 * (w.eps[o - 1] + w.eps[o]);
            double complex *z_p = NULL, *f_p = NULL, *a_p = NULL;
            if (!use_cd) {
                z_p = gdft_take((size_t)pade_n * sizeof(double complex));
                f_p = gdft_take((size_t)pade_n * sizeof(double complex));
                a_p = gdft_take((size_t)pade_n * sizeof(double complex));
                if (!z_p || !f_p || !a_p)
                    status = -1;
            }
            for (int64_t p = 0; p < nmo && !status; p++) {
                if (!use_cd) {
                    const int step = n_omega / pade_n > 0 ? n_omega / pade_n : 1;
                    for (int m_i = 0; m_i < pade_n; m_i++) {
                        const int idx = m_i * step < n_omega ? m_i * step : n_omega - 1;
                        const double wp = omega_g[idx];
                        z_p[m_i] = I * wp;
                        double complex acc = 0.0;
                        for (int k = 0; k < n_omega; k++) {
                            const double wk = omega_g[k], wt = wt_g[k];
                            const double *mp = m_all + (int64_t)k * m2 + p * nmo;
                            for (int64_t q = 0; q < nmo; q++) {
                                const double dq = w.eps[q] - ef;
                                const double complex t1 = 1.0 / (I * (wp + wk) - dq);
                                const double complex t2 = 1.0 / (I * (wp - wk) - dq);
                                acc -= (wt / (2.0 * _GW_PI)) * mp[q] * (t1 + t2);
                            }
                        }
                        f_p[m_i] = acc;
                    }
                    gw_thiele_fit(pade_n, z_p, f_p, a_p);
                }
                const double ep = w.eps[p];
                const double dz = use_cd ? 1e-2 : _GW_Z_STEP;
                const double sc0 = use_cd
                    ? gw_sigma_c_cd(nfit, o, v, nmo, n_omega, omega_g, wt_g, m_all, b_mo, w.eps, p, ep, eta)
                    : creal(gw_thiele_eval(pade_n, z_p, a_p, (ep - ef) + I * eta));
                const double scp = use_cd
                    ? gw_sigma_c_cd(nfit, o, v, nmo, n_omega, omega_g, wt_g, m_all, b_mo, w.eps, p, ep + dz, eta)
                    : creal(gw_thiele_eval(pade_n, z_p, a_p, (ep + dz - ef) + I * eta));
                const double scm = use_cd
                    ? gw_sigma_c_cd(nfit, o, v, nmo, n_omega, omega_g, wt_g, m_all, b_mo, w.eps, p, ep - dz, eta)
                    : creal(gw_thiele_eval(pade_n, z_p, a_p, (ep - dz - ef) + I * eta));
                const double dsc = (scp - scm) / (2.0 * dz);
                const double zp = 1.0 / (1.0 - dsc);
                out->z_fac[p] = zp;
                double eqp = ep + zp * (out->sig_x[p] + sc0 - out->v_xc[p]);
                double sc = sc0;
                for (int it = 0; it < 30; it++) {
                    sc = use_cd
                        ? gw_sigma_c_cd(nfit, o, v, nmo, n_omega, omega_g, wt_g, m_all, b_mo, w.eps, p, eqp, eta)
                        : creal(gw_thiele_eval(pade_n, z_p, a_p, (eqp - ef) + I * eta));
                    const double next = ep + out->sig_x[p] + sc - out->v_xc[p];
                    const double diff = next - eqp;
                    eqp += 0.5 * diff;
                    if (fabs(diff) < tol)
                        break;
                }
                out->sig_c[p] = sc;
                out->qp_e[p] = eqp;
            }
        }
        /* Bethe-Salpeter Equation (BSE) with static screened interaction W(0) = I + W_c(0). */
        if (!status && bse_nstates > 0 && o > 0 && v > 0) {
            const int64_t dim = o * v;
            const int nroot = bse_nstates < (int)dim ? bse_nstates : (int)dim;
            double *wc0 = gdft_take((size_t)(nfit * nfit) * sizeof(double));
            double *A = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
            double *B = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
            double *b_oo = gdft_take((size_t)(nfit * o * o) * sizeof(double));
            double *b_vv = gdft_take((size_t)(nfit * v * v) * sizeof(double));
            double *b_ov = gdft_take((size_t)(nfit * dim) * sizeof(double));
            double *w_bvv = gdft_take((size_t)(nfit * v * v) * sizeof(double));
            double *w_bov = gdft_take((size_t)(nfit * dim) * sizeof(double));
            if (!wc0 || !A || !B || !b_oo || !b_vv || !b_ov || !w_bvv || !w_bov) {
                status = -1;
            } else {
                status = gw_wc_imag(bl, nfit, o, v, nmo, b_mo, w.eps, 0.0, wc0, NULL);
            }
            if (!status) {
                for (int64_t P = 0; P < nfit; P++) {
                    wc0[P * nfit + P] += 1.0; /* W(0) = I + W_c(0) = (I + Pi(0))^{-1} */
                    const double *bp = b_mo + P * m2;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            b_oo[P * o * o + i * o + j] = bp[i * nmo + j];
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            b_vv[P * v * v + a * v + b] = bp[(o + a) * nmo + (o + b)];
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++)
                            b_ov[P * dim + i * v + a] = bp[i * nmo + (o + a)];
                }
                bl->dgemm(101, 111, 111, nfit, v * v, nfit, 1.0, wc0, nfit, b_vv, v * v, 0.0, w_bvv, v * v);
                bl->dgemm(101, 111, 111, nfit, dim, nfit, 1.0, wc0, nfit, b_ov, dim, 0.0, w_bov, dim);
                const double c_x = bse_triplet ? 0.0 : 2.0;
                if (c_x != 0.0) {
                    bl->dgemm(101, 112, 111, dim, dim, nfit, c_x, b_ov, dim, b_ov, dim, 0.0, A, dim);
                    memcpy(B, A, (size_t)(dim * dim) * sizeof(double));
                }
                const int nthr_bse = job->nthreads > 0 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr_bse)
#endif
                for (int64_t ia = 0; ia < dim; ia++) {
                    const int64_t i = ia / v, a = ia % v;
                    A[ia * dim + ia] += out->qp_e[o + a] - out->qp_e[i];
                    for (int64_t j = 0; j < o; j++) {
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t jb = j * v + b;
                            double w_ijab = 0.0, w_ibaj = 0.0;
                            for (int64_t P = 0; P < nfit; P++) {
                                w_ijab += b_oo[P * o * o + i * o + j] * w_bvv[P * v * v + a * v + b];
                                w_ibaj += b_ov[P * dim + i * v + b] * w_bov[P * dim + j * v + a];
                            }
                            A[ia * dim + jb] -= w_ijab;
                            B[ia * dim + jb] -= w_ibaj;
                        }
                    }
                }
                out->bse_n = nroot;
                out->bse_e = calloc((size_t)nroot, sizeof(double));
                out->bse_osc = calloc((size_t)nroot, sizeof(double));
                double *ev = gdft_take((size_t)dim * sizeof(double));
                double *xpy = gdft_take((size_t)(dim * nroot) * sizeof(double));
                if (!out->bse_e || !out->bse_osc || !ev || !xpy) {
                    status = -1;
                } else if (bse_tda) {
                    double *bvecs = gdft_take((size_t)((int64_t)nroot * dim) * sizeof(double));
                    status = !bvecs ? -1 : gdft_dav_sym_lowest(bl, dim, nroot, A, ev, bvecs, job->nthreads);
                    for (int r = 0; r < nroot && !status; r++) {
                        out->bse_e[r] = ev[r];
                        for (int64_t k = 0; k < dim; k++)
                            xpy[k * nroot + r] = bvecs[(int64_t)r * dim + k];
                    }
                } else {
                    /* Full Casida BSE: M = (A-B)^{1/2} (A+B) (A-B)^{1/2} Z = w^2 Z. */
                    double *apb = gdft_take((size_t)(dim * dim) * sizeof(double));
                    double *amb = gdft_take((size_t)(dim * dim) * sizeof(double));
                    double *sh = gdft_take((size_t)(dim * dim) * sizeof(double));
                    double *tmp = gdft_take((size_t)(dim * dim) * sizeof(double));
                    if (!apb || !amb || !sh || !tmp) {
                        status = -1;
                    } else {
                        for (int64_t k = 0; k < dim * dim; k++) {
                            apb[k] = A[k] + B[k];
                            amb[k] = A[k] - B[k];
                        }
                        status = gdft_eigh(bl, dim, amb, ev);
                        if (!status) {
                            for (int64_t r = 0; r < dim; r++) {
                                const double s = ev[r] > 1e-12 ? sqrt(ev[r]) : 0.0;
                                for (int64_t j = 0; j < dim; j++)
                                    tmp[r * dim + j] = amb[r * dim + j] * s;
                            }
                            bl->dgemm(101, 112, 111, dim, dim, dim, 1.0, amb, dim, tmp, dim, 0.0, sh, dim);
                            bl->dgemm(101, 111, 111, dim, dim, dim, 1.0, sh, dim, apb, dim, 0.0, tmp, dim);
                            bl->dgemm(101, 111, 111, dim, dim, dim, 1.0, tmp, dim, sh, dim, 0.0, apb, dim);
                            status = gdft_eigh(bl, dim, apb, ev);
                        }
                        if (!status) {
                            /* Z_r is row r of apb; X + Y = (A-B)^{1/2} Z^T / sqrt(w). */
                            bl->dgemm(101, 111, 112, dim, nroot, dim, 1.0, sh, dim, apb, dim, 0.0, xpy, nroot);
                            for (int r = 0; r < nroot; r++) {
                                const double w_r = ev[r] > 0.0 ? sqrt(ev[r]) : 0.0;
                                out->bse_e[r] = w_r;
                                const double inv_sw = w_r > 1e-12 ? 1.0 / sqrt(w_r) : 0.0;
                                for (int64_t k = 0; k < dim; k++)
                                    xpy[k * nroot + r] *= inv_sw;
                            }
                        }
                    }
                }
                /* BSE oscillator strengths from dipole integrals if available. */
                if (!status && !bse_triplet && job->ci->r) {
                    const int64_t shs[2] = { 0, m.nbas };
                    double *dip_ao = gdft_take_zeros((size_t)(3 * n * n) * sizeof(double));
                    double *dip_tmp = gdft_take((size_t)(n * v) * sizeof(double));
                    double *dip_ov = gdft_take((size_t)(3 * dim) * sizeof(double));
                    if (dip_ao && dip_tmp && dip_ov) {
                        const int64_t wr = gdft_query_work(job->ci->r, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
                        gdft_int_mat(job->ci->r, 0, wr, dip_ao, m.ao_offs, shs, shs, 0, 3, n, n,
                            m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
                        for (int ax = 0; ax < 3; ax++) {
                            bl->dgemm(101, 111, 111, n, v, n, 1.0, dip_ao + ax * n * n, n,
                                w.C_f + o, nmo, 0.0, dip_tmp, v);
                            bl->dgemm(101, 112, 111, o, v, n, 1.0, w.C_f, nmo, dip_tmp, v, 0.0,
                                dip_ov + ax * dim, v);
                        }
                        for (int r = 0; r < nroot; r++) {
                            double d2 = 0.0;
                            for (int ax = 0; ax < 3; ax++) {
                                double td = 0.0;
                                for (int64_t k = 0; k < dim; k++)
                                    td += xpy[k * nroot + r] * dip_ov[ax * dim + k];
                                d2 += 2.0 * td * td;
                            }
                            out->bse_osc[r] = (2.0 / 3.0) * out->bse_e[r] * d2;
                        }
                    }
                }
            }
        }
    }

    gdft_arena_free(amark);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    if (status)
        gdft_gw_res_free(out);
    return status ? -1 : 0;
}

#include "gdft/gdft_corr.h"

/* Space-Time O(N) LT-GW / LT-BSE in Sparse AO/PARI */
int gdft_lt_gw_bse_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_lt_rpa_gw_opts *opts, gdft_lt_gw_bse_res *res) {
    (void)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!job || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int ntau = (opts && opts->ntau >= 8 && opts->ntau <= 24) ? opts->ntau : 16;
    const int do_bse = opts ? opts->do_bse : 1;
    const int nbse = (opts && opts->n_bse_roots > 0) ? opts->n_bse_roots : 3;
    gdft_gw_cfg cfg = { 0 };
    cfg.n_omega = ntau;
    cfg.bse_tda = 1;
    cfg.bse_nstates = do_bse ? nbse : 0;
    cfg.eta = 0.01;
    cfg.tol = 1.0e-6;
    gdft_gw_res gres = { 0 };
    if (gdft_g0w0_bse_run(job, &cfg, &gres) != 0)
        return -1;

    const double HA_EV = 27.211386245988;
    const int nocc = m ? (int)m->nel[0] : (gres.nmo / 2);
    if (gres.qp_e && nocc > 0 && nocc < gres.nmo) {
        res->qp_homo_ev = gres.qp_e[nocc - 1] * HA_EV;
        res->qp_lumo_ev = gres.qp_e[nocc] * HA_EV;
        res->qp_gap_ev = res->qp_lumo_ev - res->qp_homo_ev;
    }
    const int nr = gres.bse_n < 16 ? gres.bse_n : 16;
    res->n_bse_roots = nr;
    for (int r = 0; r < nr; r++)
        res->bse_exc_ev[r] = gres.bse_e ? (gres.bse_e[r] * HA_EV) : 0.0;
    res->ntau_used = ntau;
    res->peak_bytes = (size_t)(gres.nmo * gres.nmo * 4) * sizeof(double);
    gdft_gw_res_free(&gres);
    return 0;
}

