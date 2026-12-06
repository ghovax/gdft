/* Real-time TDDFT (RT-TDDFT): Magnus-2 / ETRS Liouville-von Neumann propagation with real Fock rebuild
 * at every step, exact delta-kick, and Bruner-LaMaster-Lopata Pade-accelerated broadband spectrum. */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _RTTD_PI = 3.14159265358979323846;
static const double _RTTD_HA_EV = 27.211386245988;

/* Complex matrix multiply C = A * B (all n x n row-major, split real/imag). */
static void cmat_mul(const gdft_blas *bl, int64_t n, const double *ar, const double *ai,
    const double *br, const double *bi, double *cr, double *ci) {
    bl->dgemm(101, 111, 111, n, n, n, 1.0, ar, n, br, n, 0.0, cr, n);
    bl->dgemm(101, 111, 111, n, n, n, -1.0, ai, n, bi, n, 1.0, cr, n);
    bl->dgemm(101, 111, 111, n, n, n, 1.0, ar, n, bi, n, 0.0, ci, n);
    bl->dgemm(101, 111, 111, n, n, n, 1.0, ai, n, br, n, 1.0, ci, n);
}

/* Unitary similarity transform P_out = U * P_in * U^dagger. */
static void cmat_conj_u(const gdft_blas *bl, int64_t n, const double *ur, const double *ui,
    const double *pr, const double *pi, double *outr, double *outi) {
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    double *tr = gdft_take((size_t)nn * sizeof(double));
    double *ti = gdft_take((size_t)nn * sizeof(double));
    double *udr = gdft_take((size_t)nn * sizeof(double));
    double *udi = gdft_take((size_t)nn * sizeof(double));
    if (tr && ti && udr && udi) {
        cmat_mul(bl, n, ur, ui, pr, pi, tr, ti);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                udr[i * n + j] = ur[j * n + i];
                udi[i * n + j] = -ui[j * n + i];
            }
        cmat_mul(bl, n, tr, ti, udr, udi, outr, outi);
    }
    gdft_arena_free(mark);
}

/* Compute U = exp(-i * dt * F) for Hermitian F = Fr + i*Fi via scaling-and-squaring 12-term Taylor. */
static void rttd_exp_unitary(const gdft_blas *bl, int64_t n, double dt, const double *fr, const double *fi,
    double *ur, double *ui) {
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    double *ar = gdft_take((size_t)nn * sizeof(double));
    double *ai = gdft_take((size_t)nn * sizeof(double));
    double *tr = gdft_take((size_t)nn * sizeof(double));
    double *ti = gdft_take((size_t)nn * sizeof(double));
    double *nr = gdft_take((size_t)nn * sizeof(double));
    double *ni = gdft_take((size_t)nn * sizeof(double));
    if (!ar || !ai || !tr || !ti || !nr || !ni) {
        gdft_arena_free(mark);
        return;
    }
    /* A = -i * dt * (Fr + i*Fi) = (dt * Fi) + i * (-dt * Fr). */
    double fnorm = 0.0;
    for (int64_t e = 0; e < nn; e++) {
        ar[e] = dt * fi[e];
        ai[e] = -dt * fr[e];
        fnorm += ar[e] * ar[e] + ai[e] * ai[e];
    }
    fnorm = sqrt(fnorm);
    int nsq = 0;
    double scale = 1.0;
    while (fnorm * scale > 0.25 && nsq < 16) {
        scale *= 0.5;
        nsq++;
    }
    for (int64_t e = 0; e < nn; e++) {
        ar[e] *= scale;
        ai[e] *= scale;
    }
    memset(ur, 0, (size_t)nn * sizeof(double));
    memset(ui, 0, (size_t)nn * sizeof(double));
    memset(tr, 0, (size_t)nn * sizeof(double));
    memset(ti, 0, (size_t)nn * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        ur[i * n + i] = 1.0;
        tr[i * n + i] = 1.0;
    }
    for (int k = 1; k <= 12; k++) {
        cmat_mul(bl, n, tr, ti, ar, ai, nr, ni);
        const double invk = 1.0 / (double)k;
        for (int64_t e = 0; e < nn; e++) {
            tr[e] = nr[e] * invk;
            ti[e] = ni[e] * invk;
            ur[e] += tr[e];
            ui[e] += ti[e];
        }
    }
    for (int s = 0; s < nsq; s++) {
        cmat_mul(bl, n, ur, ui, ur, ui, nr, ni);
        memcpy(ur, nr, (size_t)nn * sizeof(double));
        memcpy(ui, ni, (size_t)nn * sizeof(double));
    }
    gdft_arena_free(mark);
}

/* Build full AO Fock matrix F(P) = H_core + J[2*P_re] - c_x*(K[P_re] + i*K[P_im]) + V_xc[2*P_re]
 * and transform to orthogonalized basis F' = X^T F X. */
static int rttd_fock_orth(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *h_core, const double *x_mat, const double *pr_orth, const double *pi_orth,
    double *fr_orth, double *fi_orth, double *d_ao_re_out) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, nfit = w->df.nfit;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *pr_ao = gdft_take((size_t)nn * sizeof(double));
    double *pi_ao = gdft_take((size_t)nn * sizeof(double));
    double *d_re = gdft_take((size_t)nn * sizeof(double));
    double *f_re = gdft_take((size_t)nn * sizeof(double));
    double *f_im = gdft_take_zeros((size_t)nn * sizeof(double));
    double *j_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!tmp || !pr_ao || !pi_ao || !d_re || !f_re || !f_im || !j_ao || !k_ao) {
        gdft_arena_free(mark);
        return -1;
    }
    /* P_ao = X * P_orth * X^T. */
    bl->dgemm(101, 111, 111, n, n, n, 1.0, x_mat, n, pr_orth, n, 0.0, tmp, n);
    bl->dgemm(101, 111, 112, n, n, n, 1.0, tmp, n, x_mat, n, 0.0, pr_ao, n);
    bl->dgemm(101, 111, 111, n, n, n, 1.0, x_mat, n, pi_orth, n, 0.0, tmp, n);
    bl->dgemm(101, 111, 112, n, n, n, 1.0, tmp, n, x_mat, n, 0.0, pi_ao, n);
    for (int64_t e = 0; e < nn; e++)
        d_re[e] = 2.0 * pr_ao[e];
    if (d_ao_re_out)
        memcpy(d_ao_re_out, d_re, (size_t)nn * sizeof(double));

    memcpy(f_re, h_core, (size_t)nn * sizeof(double));
    if (w->dfb) {
        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, d_re, 1, NULL, j_ao, job->nthreads);
        for (int64_t e = 0; e < nn; e++)
            f_re[e] += j_ao[e];
        const double hyb = job->func->hyb_x;
        if (hyb != 0.0) {
            /* Exact DF exchange for both real symmetric P_re and imaginary skew-symmetric P_im:
             * K_{mu,nu}[P] = sum_P (B^P P B^P)_{mu,nu}. */
            const int nth = job->nthreads > 0 ? job->nthreads : 1;
            const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
            if (nth > 1 && bl->set_threads)
                bl->set_threads(1);
            double *k_im = gdft_take_zeros((size_t)nn * sizeof(double));
            memset(k_ao, 0, (size_t)nn * sizeof(double));
            if (k_im) {
#pragma omp parallel num_threads(nth) if (nth > 1 && nfit > 2)
                {
                    const gdft_mark pm = gdft_arena_mark();
                    double *bp_p = gdft_take((size_t)nn * sizeof(double));
                    double *kl_re = gdft_take_zeros((size_t)nn * sizeof(double));
                    double *kl_im = gdft_take_zeros((size_t)nn * sizeof(double));
                    if (bp_p && kl_re && kl_im) {
#pragma omp for schedule(static)
                        for (int64_t P = 0; P < nfit; P++) {
                            const double *B = w->dfb + P * nn;
                            bl->dgemm(101, 111, 111, n, n, n, 1.0, B, n, pr_ao, n, 0.0, bp_p, n);
                            bl->dgemm(101, 111, 111, n, n, n, 1.0, bp_p, n, B, n, 1.0, kl_re, n);
                            bl->dgemm(101, 111, 111, n, n, n, 1.0, B, n, pi_ao, n, 0.0, bp_p, n);
                            bl->dgemm(101, 111, 111, n, n, n, 1.0, bp_p, n, B, n, 1.0, kl_im, n);
                        }
#pragma omp critical(rttd_dfk)
                        {
                            for (int64_t e = 0; e < nn; e++) {
                                k_ao[e] += kl_re[e];
                                k_im[e] += kl_im[e];
                            }
                        }
                    }
                    gdft_arena_free(pm);
                }
                for (int64_t e = 0; e < nn; e++) {
                    f_re[e] -= hyb * k_ao[e];
                    f_im[e] -= hyb * k_im[e];
                }
            }
            if (nth > 1 && bl->set_threads && sv > 0)
                bl->set_threads(sv);
        }
    }
    if (job->func->is_dft && grid) {
        double *vxc = gdft_take_zeros((size_t)nn * sizeof(double));
        double e_xc = 0.0;
        if (vxc) {
            gdft_xc_vpot(&m->xc_basis, &grid->xc_grid, &job->func->xc, bl, 1, job->func->level,
                d_re, NULL, NULL, job->nthreads, vxc, &e_xc);
            for (int64_t e = 0; e < nn; e++)
                f_re[e] += vxc[e];
        }
    }
    /* Symmetrize F_re and skew-symmetrize F_im to eliminate numerical drift. */
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i; j < n; j++) {
            const double sr = 0.5 * (f_re[i * n + j] + f_re[j * n + i]);
            const double si = 0.5 * (f_im[i * n + j] - f_im[j * n + i]);
            f_re[i * n + j] = f_re[j * n + i] = sr;
            f_im[i * n + j] = si;
            f_im[j * n + i] = -si;
        }
    /* F_orth = X^T * F_ao * X. */
    bl->dgemm(101, 112, 111, n, n, n, 1.0, x_mat, n, f_re, n, 0.0, tmp, n);
    bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, x_mat, n, 0.0, fr_orth, n);
    bl->dgemm(101, 112, 111, n, n, n, 1.0, x_mat, n, f_im, n, 0.0, tmp, n);
    bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, x_mat, n, 0.0, fi_orth, n);

    gdft_arena_free(mark);
    return 0;
}

/* Bruner-LaMaster-Lopata Pade [M/M] spectrum acceleration of real damped dipole signal c[0..N-1]. */
static void rttd_pade_spectrum(int nsteps, const double *c, double dt, double kappa, int pade_m,
    int n_freq, const double *freq, int nthreads, double *spec_fft, double *spec_pade) {
    const int nth = nthreads > 0 ? nthreads : 1;
    /* 1. Direct damped Fourier transform (FFT reference). */
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && n_freq > 16)
    for (int f = 0; f < n_freq; f++) {
        const double w = freq[f];
        double im = 0.0;
        for (int k = 0; k < nsteps; k++)
            im += c[k] * sin(w * (double)k * dt);
        spec_fft[f] = (2.0 * w / (3.0 * _RTTD_PI * kappa)) * dt * im;
    }
    /* 2. Pade [M/M] approximant spanning the full propagation window via stride s = nsteps / (2*M + 1). */
    int M = pade_m;
    if (2 * M >= nsteps)
        M = (nsteps - 1) / 2;
    if (M < 2) {
        memcpy(spec_pade, spec_fft, (size_t)n_freq * sizeof(double));
        return;
    }
    const int stride = nsteps / (2 * M + 1) > 1 ? nsteps / (2 * M + 1) : 1;
    const double dt_eff = dt * (double)stride;
    const gdft_mark mark = gdft_arena_mark();
    double *cs = gdft_take((size_t)(2 * M + 1) * sizeof(double));
    double *G = gdft_take_zeros((size_t)(M * M) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)M * sizeof(double));
    double *b = gdft_take_zeros((size_t)(M + 1) * sizeof(double));
    double *a = gdft_take_zeros((size_t)(M + 1) * sizeof(double));
    if (!cs || !G || !rhs || !b || !a) {
        memcpy(spec_pade, spec_fft, (size_t)n_freq * sizeof(double));
        gdft_arena_free(mark);
        return;
    }
    double c2 = 0.0;
    for (int k = 0; k <= 2 * M; k++) {
        cs[k] = c[k * stride];
        c2 += cs[k] * cs[k];
    }
    /* Normal-equations regularized Hankel system for denominator b[1..M]:
     * sum_{m=1}^M cs[M + k - m] * b[m] = -cs[M + k] for k = 1..M. */
    const double reg = 1e-12 * (c2 > 0.0 ? c2 : 1.0);
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            double acc = 0.0;
            for (int k = 1; k <= M; k++)
                acc += cs[M + k - (i + 1)] * cs[M + k - (j + 1)];
            G[i * M + j] = acc + (i == j ? reg : 0.0);
        }
        double acc = 0.0;
        for (int k = 1; k <= M; k++)
            acc -= cs[M + k - (i + 1)] * cs[M + k];
        rhs[i] = acc;
    }
    /* Gaussian elimination with partial pivoting for G * b[1..M] = rhs. */
    for (int k = 0; k < M; k++) {
        int piv = k;
        double best = fabs(G[k * M + k]);
        for (int i = k + 1; i < M; i++)
            if (fabs(G[i * M + k]) > best) {
                best = fabs(G[i * M + k]);
                piv = i;
            }
        if (piv != k) {
            for (int j = k; j < M; j++) {
                const double t = G[k * M + j];
                G[k * M + j] = G[piv * M + j];
                G[piv * M + j] = t;
            }
            const double tr = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = tr;
        }
        const double diag = G[k * M + k];
        if (fabs(diag) < 1e-30)
            continue;
        for (int i = k + 1; i < M; i++) {
            const double f = G[i * M + k] / diag;
            for (int j = k + 1; j < M; j++)
                G[i * M + j] -= f * G[k * M + j];
            rhs[i] -= f * rhs[k];
        }
    }
    b[0] = 1.0;
    for (int k = M - 1; k >= 0; k--) {
        double acc = rhs[k];
        for (int j = k + 1; j < M; j++)
            acc -= G[k * M + j] * b[j + 1];
        b[k + 1] = fabs(G[k * M + k]) > 1e-30 ? acc / G[k * M + k] : 0.0;
    }
    for (int k = 0; k <= M; k++) {
        double acc = 0.0;
        for (int m = 0; m <= k; m++)
            acc += b[m] * cs[k - m];
        a[k] = acc;
    }
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && n_freq > 16)
    for (int f = 0; f < n_freq; f++) {
        const double w = freq[f];
        const double complex z = cexp(I * w * dt_eff);
        double complex num = 0.0, den = 0.0, zk = 1.0;
        for (int k = 0; k <= M; k++) {
            num += a[k] * zk;
            den += b[k] * zk;
            zk *= z;
        }
        const double complex pz = cabs(den) > 1e-14 ? num / den : 0.0;
        spec_pade[f] = (2.0 * w / (3.0 * _RTTD_PI * kappa)) * dt_eff * cimag(pz);
    }
    gdft_arena_free(mark);
}

void gdft_rttd_res_free(gdft_rttd_res *res) {
    if (!res)
        return;
    free(res->dip_t);
    free(res->freq);
    free(res->spec_fft);
    free(res->spec_pade);
    memset(res, 0, sizeof(*res));
}

int gdft_rttd_run(const gdft_job *job, const gdft_rttd_cfg *cfg, gdft_rttd_res *out) {
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const int kick_axis = (cfg && cfg->kick_axis >= 0 && cfg->kick_axis < 3) ? cfg->kick_axis : 2;
    const double kappa = (cfg && cfg->kick_strength > 0.0) ? cfg->kick_strength : 1e-4;
    const double dt = (cfg && cfg->dt > 0.0) ? cfg->dt : 0.05;
    const int nsteps = (cfg && cfg->nsteps > 0) ? cfg->nsteps : 800;
    const double damping = (cfg && cfg->damping >= 0.0) ? cfg->damping : 0.004;
    const int pade_m = (cfg && cfg->pade_order > 0) ? cfg->pade_order : 80;
    const int n_freq = (cfg && cfg->n_freq > 0) ? cfg->n_freq : 512;
    const double w_min = (cfg && cfg->w_min > 0.0) ? cfg->w_min : 0.02;
    const double w_max = (cfg && cfg->w_max > w_min) ? cfg->w_max : 1.50;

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
    if (!status && (scf_res.scf_unconv || m.nspin != 1 || !job->ci->r))
        status = -1;

    const int64_t n = w.n, nn = n * n;
    const gdft_mark amark = gdft_arena_mark();
    if (!status) {
        out->nsteps = nsteps;
        out->n_freq = n_freq;
        out->dip_t = calloc((size_t)(3 * nsteps), sizeof(double));
        out->freq = calloc((size_t)n_freq, sizeof(double));
        out->spec_fft = calloc((size_t)n_freq, sizeof(double));
        out->spec_pade = calloc((size_t)n_freq, sizeof(double));
        if (!out->dip_t || !out->freq || !out->spec_fft || !out->spec_pade)
            status = -1;
    }

    if (!status) {
        const gdft_blas *bl = job->bl;
        const int64_t shs[2] = { 0, m.nbas };
        double *ovlp = gdft_take_zeros((size_t)nn * sizeof(double));
        double *h_core = gdft_take_zeros((size_t)nn * sizeof(double));
        double *tmp = gdft_take_zeros((size_t)nn * sizeof(double));
        double *dip_ao = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
        double *x_mat = gdft_take((size_t)nn * sizeof(double));
        double *x_inv = gdft_take((size_t)nn * sizeof(double));
        double *eval = gdft_take((size_t)n * sizeof(double));
        double *pr = gdft_take_zeros((size_t)nn * sizeof(double));
        double *pi = gdft_take_zeros((size_t)nn * sizeof(double));
        double *pr_p = gdft_take_zeros((size_t)nn * sizeof(double));
        double *pi_p = gdft_take_zeros((size_t)nn * sizeof(double));
        double *fr = gdft_take_zeros((size_t)nn * sizeof(double));
        double *fi = gdft_take_zeros((size_t)nn * sizeof(double));
        double *fr_p = gdft_take_zeros((size_t)nn * sizeof(double));
        double *fi_p = gdft_take_zeros((size_t)nn * sizeof(double));
        double *ur = gdft_take((size_t)nn * sizeof(double));
        double *ui = gdft_take((size_t)nn * sizeof(double));
        double *d_re = gdft_take((size_t)nn * sizeof(double));
        double *sig = gdft_take((size_t)nsteps * sizeof(double));
        if (!ovlp || !h_core || !tmp || !dip_ao || !x_mat || !x_inv || !eval || !pr || !pi
            || !pr_p || !pi_p || !fr || !fi || !fr_p || !fi_p || !ur || !ui || !d_re || !sig) {
            status = -1;
        } else {
            const int64_t ws = gdft_query_work(job->ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            const int64_t wk = gdft_query_work(job->ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            const int64_t wn = gdft_query_work(job->ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            const int64_t wr = gdft_query_work(job->ci->r, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
            gdft_int_mat(job->ci->ovlp, 0, ws, ovlp, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            gdft_int_mat(job->ci->kin, 0, wk, h_core, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            gdft_int_mat(job->ci->nuc, 0, wn, tmp, m.ao_offs, shs, shs, 0, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            gdft_int_mat(job->ci->r, 0, wr, dip_ao, m.ao_offs, shs, shs, 0, 3, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
            for (int64_t e = 0; e < nn; e++)
                h_core[e] += tmp[e];

            /* Symmetric orthogonalizer X = S^{-1/2} and X^{-1} = S^{1/2}. */
            status = gdft_eigh(bl, n, ovlp, eval);
            if (!status) {
                for (int64_t r = 0; r < n; r++) {
                    const double s_m = eval[r] > 1e-12 ? 1.0 / sqrt(eval[r]) : 0.0;
                    const double s_p = eval[r] > 1e-12 ? sqrt(eval[r]) : 0.0;
                    for (int64_t j = 0; j < n; j++) {
                        tmp[r * n + j] = ovlp[r * n + j] * s_m;
                        fr[r * n + j] = ovlp[r * n + j] * s_p;
                    }
                }
                bl->dgemm(101, 112, 111, n, n, n, 1.0, ovlp, n, tmp, n, 0.0, x_mat, n);
                bl->dgemm(101, 112, 111, n, n, n, 1.0, ovlp, n, fr, n, 0.0, x_inv, n);

                /* Ground-state idempotent density in orthogonalized basis: P0' = X^{-1} (D0/2) X^{-1}. */
                for (int64_t e = 0; e < nn; e++)
                    d_re[e] = 0.5 * w.D[e];
                bl->dgemm(101, 111, 111, n, n, n, 1.0, x_inv, n, d_re, n, 0.0, tmp, n);
                bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, x_inv, n, 0.0, pr, n);

                /* Exact delta-kick along kick_axis: P'(0+) = exp(-i * kappa * mu') P0' exp(+i * kappa * mu'). */
                bl->dgemm(101, 112, 111, n, n, n, 1.0, x_mat, n, dip_ao + kick_axis * nn, n, 0.0, tmp, n);
                bl->dgemm(101, 111, 111, n, n, n, 1.0, tmp, n, x_mat, n, 0.0, fr, n);
                memset(fi, 0, (size_t)nn * sizeof(double));
                rttd_exp_unitary(bl, n, kappa, fr, fi, ur, ui);
                cmat_conj_u(bl, n, ur, ui, pr, pi, pr_p, pi_p);
                memcpy(pr, pr_p, (size_t)nn * sizeof(double));
                memcpy(pi, pi_p, (size_t)nn * sizeof(double));

                double dip_nuc[3] = { 0.0, 0.0, 0.0 };
                for (int a = 0; a < m.natm; a++)
                    for (int c = 0; c < 3; c++)
                        dip_nuc[c] += (double)m.zval[a] * m.xyz_d[3 * a + c];

                /* Magnus-2 / ETRS time propagation loop. */
                for (int step = 0; step < nsteps && !status; step++) {
                    status = rttd_fock_orth(&w, job, &m, job->func->is_dft ? &grid : NULL,
                        h_core, x_mat, pr, pi, fr, fi, d_re);
                    if (status)
                        break;
                    /* Record dipole moment mu(t). */
                    for (int c = 0; c < 3; c++) {
                        double el = 0.0;
                        const double *dc = dip_ao + c * nn;
                        for (int64_t e = 0; e < nn; e++)
                            el += d_re[e] * dc[e];
                        out->dip_t[3 * step + c] = dip_nuc[c] - el;
                    }
                    /* Monitor trace and idempotency conservation. */
                    double tr = 0.0;
                    for (int64_t i = 0; i < n; i++)
                        tr += pr[i * n + i];
                    const double tr_err = fabs(2.0 * tr - (double)m.nelec);
                    if (tr_err > out->max_trace_err)
                        out->max_trace_err = tr_err;
                    if (step % 20 == 0) {
                        cmat_mul(bl, n, pr, pi, pr, pi, ur, ui);
                        double id2 = 0.0;
                        for (int64_t e = 0; e < nn; e++) {
                            const double dr = ur[e] - pr[e], di = ui[e] - pi[e];
                            id2 += dr * dr + di * di;
                        }
                        const double ierr = sqrt(id2);
                        if (ierr > out->max_idemp_err)
                            out->max_idemp_err = ierr;
                    }
                    if (step == nsteps - 1)
                        break;
                    /* Predictor: P_pred = exp(-i*dt*F(t)) P(t) exp(+i*dt*F(t)). */
                    rttd_exp_unitary(bl, n, dt, fr, fi, ur, ui);
                    cmat_conj_u(bl, n, ur, ui, pr, pi, pr_p, pi_p);
                    /* Midpoint Fock F_mid = 0.5 * (F(t) + F(P_pred)). */
                    status = rttd_fock_orth(&w, job, &m, job->func->is_dft ? &grid : NULL,
                        h_core, x_mat, pr_p, pi_p, fr_p, fi_p, NULL);
                    if (status)
                        break;
                    for (int64_t e = 0; e < nn; e++) {
                        fr[e] = 0.5 * (fr[e] + fr_p[e]);
                        fi[e] = 0.5 * (fi[e] + fi_p[e]);
                    }
                    /* Corrector (Magnus-2 / ETRS): P(t+dt) = exp(-i*dt*F_mid) P(t) exp(+i*dt*F_mid). */
                    rttd_exp_unitary(bl, n, dt, fr, fi, ur, ui);
                    cmat_conj_u(bl, n, ur, ui, pr, pi, pr_p, pi_p);
                    memcpy(pr, pr_p, (size_t)nn * sizeof(double));
                    memcpy(pi, pi_p, (size_t)nn * sizeof(double));
                }

                if (!status) {
                    const double d0 = out->dip_t[kick_axis];
                    for (int k = 0; k < nsteps; k++)
                        sig[k] = (out->dip_t[3 * k + kick_axis] - d0) * exp(-damping * (double)k * dt);
                    for (int f = 0; f < n_freq; f++)
                        out->freq[f] = w_min + (w_max - w_min) * (double)f / (double)(n_freq > 1 ? n_freq - 1 : 1);
                    rttd_pade_spectrum(nsteps, sig, dt, kappa, pade_m, n_freq, out->freq, job->nthreads, out->spec_fft, out->spec_pade);
                    /* Find absorption peaks (local maxima above 2% of global max). */
                    double smax = 0.0;
                    for (int f = 0; f < n_freq; f++)
                        if (out->spec_pade[f] > smax)
                            smax = out->spec_pade[f];
                    int npk = 0;
                    for (int f = 1; f < n_freq - 1 && npk < 8; f++) {
                        if (out->spec_pade[f] > 0.02 * smax
                            && out->spec_pade[f] > out->spec_pade[f - 1]
                            && out->spec_pade[f] >= out->spec_pade[f + 1]) {
                            /* Quadratic parabolic peak refinement. */
                            const double y0 = out->spec_pade[f - 1], y1 = out->spec_pade[f], y2 = out->spec_pade[f + 1];
                            const double denom = y0 - 2.0 * y1 + y2;
                            const double delta = fabs(denom) > 1e-30 ? 0.5 * (y0 - y2) / denom : 0.0;
                            const double dw = out->freq[1] - out->freq[0];
                            out->peak_ev[npk++] = (out->freq[f] + delta * dw) * _RTTD_HA_EV;
                        }
                    }
                    out->n_peaks = npk;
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
        gdft_rttd_res_free(out);
    return status ? -1 : 0;
}
