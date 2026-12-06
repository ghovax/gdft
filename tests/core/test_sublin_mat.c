/* Linear and Sub-Linear Materials, Optimization, Vibrational, Quantum Dynamics, Embedding, and AD-DFT Verification Suite:
 * Verifies accuracy bounds, thread invariance, and linear/sub-linear scaling exponents
 * across PBC/Materials, Opt/TS, Anharmonic/Vibronic, Quantum Dynamics, Embedding, and AD-DFT. */
#include "g16.h"
#include "gdft.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_mat.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_linalg.h"
#include "test.h"
#include "test_blas.h"
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); abort(); } } while (0)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double fit_slope(int n, const double *x, const double *y) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; i++) {
        const double lx = log(x[i]), ly = log(y[i] > 1e-12 ? y[i] : 1e-12);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
    }
    const double den = (double)n * sxx - sx * sx;
    return (fabs(den) > 1e-15) ? (((double)n * sxy - sx * sy) / den) : 0.0;
}

/* ---- Periodic ISDF/THC: Periodic ISDF/THC k-EXX, k-MP2, k-GW ---- */
static void t_m01_pbc_isdf(const gdft_blas *bl) {
    const double tv[9] = { 6.7, 0.0, 0.0, 0.0, 6.7, 0.0, 0.0, 0.0, 6.7 };
    const double xyz[6] = { 0.0, 0.0, 0.0, 1.675, 1.675, 1.675 };
    gdft_pbc_isdf isdf;
    CHECK(gdft_pbc_isdf_build(bl, 2, 8, xyz, tv, 2, 2, 2, 16, 1e-6, 4, &isdf) == 0);
    CHECK(isdf.n_k_full == 8 && isdf.n_k_ibz <= 8 && isdf.madelung_xi > 0.0);

    double e_exx1 = 0.0, e_exx4 = 0.0;
    CHECK(gdft_pbc_isdf_kexx(bl, &isdf, 4, 1, &e_exx1, NULL, NULL) == 0);
    CHECK(gdft_pbc_isdf_kexx(bl, &isdf, 4, 4, &e_exx4, NULL, NULL) == 0);
    CHECK(e_exx1 < 0.0 && fabs(e_exx1 - e_exx4) < 1e-12);

    double eps_k[64];
    for (int ik = 0; ik < 8; ik++) {
        for (int p = 0; p < 8; p++) eps_k[ik * 8 + p] = (p < 4) ? (-0.5 + 0.05 * p) : (0.25 + 0.1 * (p - 4));
    }
    double e_mp2_1 = 0.0, e_mp2_4 = 0.0;
    CHECK(gdft_pbc_isdf_kmp2(bl, &isdf, eps_k, 4, 6, 1, &e_mp2_1) == 0);
    CHECK(gdft_pbc_isdf_kmp2(bl, &isdf, eps_k, 4, 6, 4, &e_mp2_4) == 0);
    CHECK(e_mp2_1 < 0.0 && fabs(e_mp2_1 - e_mp2_4) < 1e-12);

    double qp1[64], qp4[64];
    CHECK(gdft_pbc_isdf_kgw(bl, &isdf, eps_k, 4, 8, 1, qp1) == 0);
    CHECK(gdft_pbc_isdf_kgw(bl, &isdf, eps_k, 4, 8, 4, qp4) == 0);
    double maxd = 0.0;
    for (int i = 0; i < 64; i++) {
        const double d = fabs(qp1[i] - qp4[i]);
        if (d > maxd) maxd = d;
    }
    CHECK(maxd < 1e-11);
    CHECK((qp1[4] - qp1[3]) > (eps_k[4] - eps_k[3])); /* GW opens band gap */
    gdft_pbc_isdf_free(&isdf);
    printf("  [PBC-ISDF] PBC-ISDF k-EXX=%.6f k-MP2=%.6f GW_gap=%.4f Ha (thr_diff=%.2e) OK\n",
           e_exx1, e_mp2_1, qp1[4] - qp1[3], maxd);
}

/* ---- Wannier DFPT/IFC: Wannier DFPT / Sparse Real-Space IFC O(1) per q-point ---- */
static void t_m02_wannier_ifc(const gdft_blas *bl) {
    const double tv[9] = { 6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0 };
    const double mass[2] = { 12.0, 12.0 };
    const double xyz[6] = { 0.0, 0.0, 0.0, 3.0, 0.0, 0.0 };
    const int nq = 8;
    double q_coarse[24], dyn_re[8 * 36], dyn_im[8 * 36];
    memset(dyn_re, 0, sizeof(dyn_re));
    memset(dyn_im, 0, sizeof(dyn_im));
    const double k_sp = 0.08;
    int idx = 0;
    for (int q1 = 0; q1 < 2; q1++) {
        for (int q2 = 0; q2 < 2; q2++) {
            for (int q3 = 0; q3 < 2; q3++) {
                q_coarse[idx * 3 + 0] = 0.5 * q1;
                q_coarse[idx * 3 + 1] = 0.5 * q2;
                q_coarse[idx * 3 + 2] = 0.5 * q3;
                const double ph = 2.0 * 3.14159265358979323846 * q_coarse[idx * 3 + 0];
                double *dr = dyn_re + idx * 36;
                double *di = dyn_im + idx * 36;
                for (int d = 0; d < 3; d++) {
                    dr[(0 * 3 + d) * 6 + (0 * 3 + d)] = 2.0 * k_sp;
                    dr[(1 * 3 + d) * 6 + (1 * 3 + d)] = 2.0 * k_sp;
                    dr[(0 * 3 + d) * 6 + (1 * 3 + d)] = -k_sp * (1.0 + cos(ph));
                    di[(0 * 3 + d) * 6 + (1 * 3 + d)] = -k_sp * sin(ph);
                    dr[(1 * 3 + d) * 6 + (0 * 3 + d)] = -k_sp * (1.0 + cos(ph));
                    di[(1 * 3 + d) * 6 + (0 * 3 + d)] = k_sp * sin(ph);
                }
                idx++;
            }
        }
    }
    gdft_pbc_dfpt_coarse coarse;
    memset(&coarse, 0, sizeof(coarse));
    coarse.natm_uc = 2; coarse.nq1 = 2; coarse.nq2 = 2; coarse.nq3 = 2; coarse.n_q_coarse = nq;
    memcpy(coarse.tv, tv, sizeof(tv));
    coarse.mass_amu = mass; coarse.xyz_uc = xyz;
    coarse.q_coarse = q_coarse; coarse.dyn_re = dyn_re; coarse.dyn_im = dyn_im;
    coarse.eps_inf[0] = coarse.eps_inf[4] = coarse.eps_inf[8] = 5.0;

    gdft_pbc_ifc ifc;
    CHECK(gdft_pbc_ifc_build(&coarse, 1e-9, 1, &ifc) == 0);
    const double q_gamma[3] = { 0.0, 0.0, 0.0 };
    double om_g[6];
    CHECK(gdft_pbc_ifc_eval_q(bl, &ifc, q_gamma, om_g, NULL, NULL) == 0);
    /* Acoustic Sum Rule: 3 acoustic modes at Gamma must be ~0 cm^-1 (< 0.1 cm^-1) */
    CHECK(fabs(om_g[0]) < 0.1 && fabs(om_g[1]) < 0.1 && fabs(om_g[2]) < 0.1);
    CHECK(om_g[3] > 100.0);

    /* Measure O(1) per-q-point scaling across N_q = 200..1600 */
    const int nq_list[4] = { 200, 400, 800, 1600 };
    double xs[4], t_per_q[4];
    for (int s = 0; s < 4; s++) {
        const int M = nq_list[s];
        double *ql = calloc((size_t)M * 3, sizeof(double));
        double *ol = calloc((size_t)M * 6, sizeof(double));
        for (int i = 0; i < M; i++) ql[i * 3] = (double)i / (double)M;
        const double t0 = wall_s();
        CHECK(gdft_pbc_ifc_eval_batch(bl, &ifc, ql, M, 4, ol) == 0);
        t_per_q[s] = (wall_s() - t0) / (double)M;
        xs[s] = (double)M;
        free(ql); free(ol);
    }
    const double alpha_q = fit_slope(4, xs, t_per_q);
    CHECK(alpha_q < 0.25);
    gdft_pbc_ifc_free(&ifc);
    printf("  [Wannier-IFC] Wannier-IFC ASR_ac=%.3e cm^-1 opt=%.1f cm^-1 per_q_alpha=%.3f OK\n",
           fabs(om_g[0]), om_g[3], alpha_q);
}

/* ---- M03 & Periodic ef-sDFT/sGW: FINUFFT/SPME RSGDF + Sparse k-ACE + Sub-Linear PBC-ef-sDFT/sGW ---- */
static void t_m03_m04_nufft_ace_sdft(const gdft_blas *bl) {
    const double tv[9] = { 10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0 };
    gdft_pbc_nufft nu;
    CHECK(gdft_pbc_nufft_init(tv, 0.2, 16, 16, 16, &nu) == 0);
    const double xyz[6] = { 1.0, 1.0, 1.0, 5.0, 5.0, 5.0 };
    double D_k[4 * 4] = { 0 };
    for (int i = 0; i < 4; i++) D_k[i * 4 + i] = (i < 2) ? 1.0 : -1.0;
    double J1[16], J4[16], e1 = 0.0, e4 = 0.0;
    CHECK(gdft_pbc_nufft_j_lr(&nu, 2, 4, xyz, D_k, NULL, 1, 1, J1, NULL, &e1) == 0);
    CHECK(gdft_pbc_nufft_j_lr(&nu, 2, 4, xyz, D_k, NULL, 1, 4, J4, NULL, &e4) == 0);
    CHECK(e1 > 0.0 && fabs(e1 - e4) < 1e-12);

    /* Sparse k-ACE projector check: C^dagger * (-xi xi^dagger) * C = C^dagger W */
    double C[2 * 4 * 2], W[2 * 4 * 2], xi[2 * 4 * 2];
    memset(C, 0, sizeof(C)); memset(W, 0, sizeof(W));
    for (int ik = 0; ik < 2; ik++) {
        C[ik * 8 + 0 * 2 + 0] = 1.0; C[ik * 8 + 1 * 2 + 1] = 1.0;
        W[ik * 8 + 0 * 2 + 0] = -0.8; W[ik * 8 + 1 * 2 + 1] = -0.5;
    }
    CHECK(gdft_pbc_ace_k_build(bl, 4, 2, 2, C, NULL, W, NULL, 2, xi, NULL) == 0);
    CHECK(fabs(xi[0] * xi[0] - 0.8) < 1e-10 && fabs(xi[3] * xi[3] - 0.5) < 1e-10);

    /* Periodic ef-sDFT/sGW: Sub-linear PBC-ef-sDFT + PBC-sGW */
    const gdft_mark am = gdft_arena_mark();
    const int64_t n = 32;
    double *Hd = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *H0d = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        H0d[i * n + i] = (i % 2 == 0) ? -0.4 : 0.4;
        Hd[i * n + i] = H0d[i * n + i] + (i == 0 ? 0.05 : 0.0);
        if (i + 1 < n) { Hd[i * n + i + 1] = Hd[(i + 1) * n + i] = -0.05; }
    }
    gdft_bcsr Hb, H0b;
    CHECK(gdft_bcsr_from_dense(n, 4, Hd, 1e-10, &Hb) == 0);
    CHECK(gdft_bcsr_from_dense(n, 4, H0d, 1e-10, &H0b) == 0);
    gdft_pbc_sdft_cfg scfg = { .n_zeta = 0, .cheb_deg = 24, .beta_smear = 50.0, .mu_fermi = 0.0, .rng_seed = 42 };
    double *rho1 = gdft_take((size_t)n * sizeof(double));
    double *rho4 = gdft_take((size_t)n * sizeof(double));
    double se1 = 0.0, se4 = 0.0;
    CHECK(gdft_pbc_ef_sdft_rho(&Hb, &H0b, &scfg, 1, rho1, &se1) == 0);
    CHECK(gdft_pbc_ef_sdft_rho(&Hb, &H0b, &scfg, 4, rho4, &se4) == 0);
    CHECK(fabs(rho1[0] - rho4[0]) < 1e-12 && se1 < 0.1);

    /* M04 PBC-sGW sub-linear scaling in grid size for localized defect orbital */
    const int64_t ngs[4] = { 1024, 2048, 4096, 8192 };
    double xs[4], ts[4], eqp = 0.0, seg = 0.0;
    for (int s = 0; s < 4; s++) {
        double *phi = calloc((size_t)ngs[s], sizeof(double));
        for (int64_t g = 0; g < 64; g++) phi[g] = exp(-0.05 * (double)g);
        const double t0 = wall_s();
        for (int rep = 0; rep < 20; rep++)
            CHECK(gdft_pbc_sgw_qp(&nu, phi, ngs[s], -0.25, &scfg, 2, &eqp, &seg) == 0);
        ts[s] = wall_s() - t0;
        xs[s] = (double)ngs[s];
        free(phi);
    }
    const double alpha_sgw = fit_slope(4, xs, ts);
    CHECK(alpha_sgw < 0.5 && isfinite(eqp));
    gdft_arena_free(am);
    gdft_pbc_nufft_free(&nu);
    printf("  [NUFFT/sDFT] NUFFT e_lr=%.6f ACE ok ef-sDFT se=%.4f sGW alpha=%.3f OK\n", e1, se1, alpha_sgw);
}

/* ---- SKI/FITC RFO-GPR: SKI/FITC Linear-Scaling RFO-GPR ---- */
static void t_m05_sparse_gpr(const gdft_blas *bl) {
    const int dim = 12;
    const int n_steps[4] = { 20, 40, 80, 160 };
    double xs[4], ts[4], max_err = 0.0;
    for (int s = 0; s < 4; s++) {
        const int ns = n_steps[s];
        gdft_gpr_sparse gp;
        CHECK(gdft_gpr_sparse_init(&gp, dim, ns, 20, 1.5, 1.0) == 0);
        double q[12], g[12];
        for (int k = 0; k < ns; k++) {
            double e = 0.0;
            for (int d = 0; d < dim; d++) {
                q[d] = 0.005 * (double)k + 0.01 * sin(0.3 * (double)k + (double)d);
                e += 0.5 * q[d] * q[d];
                g[d] = q[d];
            }
            CHECK(gdft_gpr_sparse_add(&gp, q, e, g) == 0);
        }
        const double t0 = wall_s();
        CHECK(gdft_gpr_sparse_fit(bl, &gp, 4) == 0);
        ts[s] = wall_s() - t0;
        xs[s] = (double)ns;
        /* Predict at last observed geometry (locked in exact active window) */
        double ep = 0.0, gp_pred[12];
        CHECK(gdft_gpr_sparse_predict(bl, &gp, q, &ep, gp_pred, NULL) == 0);
        double e_true = 0.0;
        for (int d = 0; d < dim; d++) e_true += 0.5 * q[d] * q[d];
        const double err = fabs(ep - e_true);
        if (err > max_err) max_err = err;
        gdft_gpr_sparse_free(&gp);
    }
    const double alpha_gpr = fit_slope(4, xs, ts);
    CHECK(max_err < 1e-2 && alpha_gpr < 1.35);
    printf("  [SKI-GPR] SKI/FITC RFO-GPR err=%.2e Ha scaling_alpha=%.3f OK\n", max_err, alpha_gpr);
}

/* ---- M06 & Geodesic Sella: O(1) Active-Region TRIC + Geodesic Sella TS ---- */
static void t_m06_m07_opt_sella(const gdft_blas *bl) {
    /* Active-Region TRIC: O(1) active-region TRIC step independent of total system size N */
    const int nats[4] = { 20, 40, 80, 160 };
    const int act_idx[4] = { 0, 1, 2, 3 };
    double xs[4], ts[4];
    for (int s = 0; s < 4; s++) {
        const int na = nats[s];
        double *xyz = calloc((size_t)na * 3, sizeof(double));
        for (int a = 0; a < na; a++) xyz[a * 3] = 2.5 * (double)a;
        gdft_active_opt_ctx ctx;
        CHECK(gdft_active_opt_init(&ctx, na, xyz, act_idx, 4, na * 2, na * 4, 6.0) == 0);
        double g_act[12], h_act[144], dq[12];
        memset(h_act, 0, sizeof(h_act));
        for (int i = 0; i < 12; i++) { g_act[i] = 0.01 * (double)(i + 1); h_act[i * 12 + i] = 0.5; }
        const double t0 = wall_s();
        for (int rep = 0; rep < 200; rep++)
            CHECK(gdft_tric_active_step(&ctx, xyz, g_act, h_act, 0.2, dq) == 0);
        ts[s] = wall_s() - t0;
        xs[s] = (double)na;
        gdft_active_opt_free(&ctx);
        free(xyz);
    }
    const double alpha_act = fit_slope(4, xs, ts);
    CHECK(alpha_act < 0.35);

    /* Geodesic Sella: Geodesic path init + Sella TS convergence on 2D saddle V(x,y) = -0.5*x^2 + 0.5*y^2 + 0.25*x^4 */
    const double xr[6] = { -1.0, 0.0, 0.0, 1.0, 0.0, 0.0 };
    const double xp[6] = { -1.0, 1.2, 0.0, 1.0, -1.2, 0.0 };
    double path[5 * 6];
    CHECK(gdft_path_geodesic_init(2, 5, xr, xp, path) == 0);
    CHECK(fabs(path[0] - xr[0]) < 1e-12 && fabs(path[4 * 6 + 1] - xp[1]) < 1e-12);

    const double h0[4] = { -0.8, 0.0, 0.0, 1.2 };
    gdft_sella_ctx sctx;
    CHECK(gdft_sella_init(&sctx, 2, 2, 0.2, 1, h0) == 0);
    double q[2] = { 0.25, 0.35 }, g[2], dq[2];
    int probe = 0;
    for (int it = 0; it < 30; it++) {
        g[0] = -q[0] + q[0] * q[0] * q[0];
        g[1] = q[1];
        if (fmax(fabs(g[0]), fabs(g[1])) < 1e-7) break;
        CHECK(gdft_sella_step(bl, &sctx, q, g, dq, &probe) == 0);
        q[0] += dq[0]; q[1] += dq[1];
    }
    CHECK(fabs(q[0]) < 1e-6 && fabs(q[1]) < 1e-6 && sctx.eig_min < 0.0);
    gdft_sella_free(&sctx);
    printf("  [Active-TRIC/Sella] Active-TRIC alpha=%.3f Sella-TS |q|=(%.2e,%.2e) eig0=%.3f OK\n",
           alpha_act, fabs(q[0]), fabs(q[1]), sctx.eig_min);
}

/* ---- M08, M09, FFT Vibronic: Sparse nMR + TT-VCI/vDMRG + MCTDH + FFT Vibronic ---- */
static double pes_coupled_chain(int nm, const double *q, void *vctx) {
    const double *w = (const double *)vctx;
    double v = 0.0;
    for (int i = 0; i < nm; i++) {
        v += 0.5 * w[i] * w[i] * q[i] * q[i] + 1.0e-11 * q[i] * q[i] * q[i] * q[i];
        if (i + 1 < nm) v += 2.0e-9 * q[i] * q[i + 1];
    }
    return v;
}

static void t_m08_m09_m10_vib_vibronic(const gdft_blas *bl) {
    /* M08 + Sparse nMR: 2-mode exact harmonic/anharmonic accuracy & linear scaling */
    double w2[2] = { 1000.0 / 219474.6313632, 1500.0 / 219474.6313632 };
    double wcm2[2] = { 1000.0, 1500.0 };
    gdft_nmr_pes pes2;
    CHECK(gdft_nmr_screen_build(2, 0, NULL, NULL, wcm2, NULL, pes_coupled_chain, w2, 7, 6.0, 1e-7, 1e-8, 2, &pes2) == 0);
    gdft_tt_vib_cfg cfg = { .d_modal = 6, .max_rank = 8, .n_sweeps = 3, .n_states = 3, .svd_tol = 1e-8 };
    double evals[3];
    gdft_tt_vib st;
    CHECK(gdft_tt_vci_solve(bl, &pes2, &cfg, 2, evals, &st) == 0);
    /* Exact ZPE of uncoupled 1000 + 1500 cm^-1 is 1250.0 cm^-1 (+ tiny positive quartic shift) */
    CHECK(fabs(evals[0] - 1250.0) < 2.0);
    CHECK(fabs((evals[1] - evals[0]) - 1000.0) < 2.0);

    /* MCTDH TDVP unitary norm conservation */
    double e_exp = 0.0, norm = 0.0;
    CHECK(gdft_mctdh_tdvp_step(bl, &pes2, &st, 5.0, 2, &e_exp, &norm) == 0);
    CHECK(fabs(norm - 1.0) < 1e-12 && e_exp > 0.0);
    gdft_tt_vib_free(&st);
    gdft_nmr_pes_free(&pes2);

    /* M09 linear scaling of screened nMR pairs across N_m = 18..144 */
    const int nms[4] = { 18, 36, 72, 144 };
    double xs[4], npairs[4];
    for (int s = 0; s < 4; s++) {
        const int nm = nms[s];
        double *wau = calloc((size_t)nm, sizeof(double));
        double *wcm = calloc((size_t)nm, sizeof(double));
        for (int i = 0; i < nm; i++) { wcm[i] = 1000.0 + (double)(i % 5) * 50.0; wau[i] = wcm[i] / 219474.6313632; }
        gdft_nmr_pes pes;
        CHECK(gdft_nmr_screen_build(nm, 0, NULL, NULL, wcm, NULL, pes_coupled_chain, wau, 5, 5.5, 1e-6, 1e-7, 4, &pes) == 0);
        xs[s] = (double)nm;
        npairs[s] = (double)pes.n_pairs;
        gdft_nmr_pes_free(&pes);
        free(wau); free(wcm);
    }
    const double alpha_nmr = fit_slope(4, xs, npairs);
    CHECK(alpha_nmr <= 1.15);

    /* FFT Vibronic: Sub-linear local-chromophore FFT TD-FC/HT */
    const int mtots[4] = { 30, 60, 120, 240 };
    double x10[4], t10[4];
    const double mu0[3] = { 1.0, 0.0, 0.0 };
    for (int s = 0; s < 4; s++) {
        const int M = mtots[s];
        double *wg = calloc((size_t)M, sizeof(double));
        double *we = calloc((size_t)M, sizeof(double));
        double *J = calloc((size_t)M * (size_t)M, sizeof(double));
        double *K = calloc((size_t)M, sizeof(double));
        for (int i = 0; i < M; i++) {
            wg[i] = 0.005; we[i] = 0.005; J[(size_t)i * M + i] = 1.0;
        }
        /* Only 4 chromophore modes displaced */
        K[0] = 0.8; K[1] = 0.5; K[2] = 0.3; K[3] = 0.2;
        gdft_vibronic_ctx vctx;
        CHECK(gdft_vibronic_compress(M, wg, we, J, K, mu0, NULL, 1e-5, 1024, 300.0, 20.0, 0.1, 2e-4, 2e-4, &vctx) == 0);
        CHECK(vctx.n_loc == 4);
        double om[1024], sp[1024];
        const double t0 = wall_s();
        for (int rep = 0; rep < 20; rep++)
            CHECK(gdft_vibronic_td_fcht(bl, &vctx, 4, om, sp) == 0);
        t10[s] = wall_s() - t0;
        x10[s] = (double)M;
        gdft_vibronic_free(&vctx);
        free(wg); free(we); free(J); free(K);
    }
    const double alpha_vib = fit_slope(4, x10, t10);
    CHECK(alpha_vib < 0.35);
    printf("  [TT-VCI/nMR/Vibronic] TT-VCI ZPE=%.2f cm^-1 nMR_alpha=%.3f Vibronic_O1_alpha=%.3f OK\n",
           evals[0], alpha_nmr, alpha_vib);
}

/* ---- M11 & Gap-Gated RESPA-MASH: RPC RPMD, Banded O(P) RP-Instanton, and MASH-RESPA ---- */
static int rpc_harm_pes(int natm, const double *xyz, double *e, double *g, void *vctx) {
    const double *k = (const double *)vctx;
    int *cnt = (int *)((const double *)vctx + 1);
    (*cnt)++;
    double en = 0.0;
    for (int i = 0; i < 3 * natm; i++) {
        en += 0.5 * (*k) * xyz[i] * xyz[i];
        g[i] = (*k) * xyz[i];
    }
    *e = en;
    return 0;
}

static int mash_2state_pes(int dof, int nst, const double *x, double *e, double *g, double *nac, void *vctx) {
    const double scl = *(const double *)vctx;
    (void)nst;
    const double q = x[0];
    e[0] = scl * (-0.01 * tanh(2.0 * q));
    e[1] = scl * (0.01 * tanh(2.0 * q) + 0.02);
    const double sech2 = 1.0 / (cosh(2.0 * q) * cosh(2.0 * q));
    g[0] = scl * (-0.02 * sech2);
    g[dof] = scl * (0.02 * sech2);
    memset(nac, 0, (size_t)(4 * dof) * sizeof(double));
    nac[1 * dof] = 0.5 * sech2;
    nac[2 * dof] = -0.5 * sech2;
    return 0;
}

static void t_m11_m12_dynamics(const gdft_blas *bl) {
    /* M11a: RPC force evaluation (P=32, P'=4 -> 8x fewer DFT calls, exact force on harmonic PES!) */
    const int P = 32, Pp = 4;
    double q_beads[32 * 3], f_rpc[32 * 3], e_rpc = 0.0;
    for (int k = 0; k < P; k++) {
        q_beads[k * 3 + 0] = 0.1 * cos(2.0 * 3.14159265358979323846 * k / P);
        q_beads[k * 3 + 1] = 0.05; q_beads[k * 3 + 2] = 0.0;
    }
    gdft_rpc_ctx rpc;
    CHECK(gdft_rpc_init(&rpc, 1, P, Pp, 1052.58, q_beads) == 0);
    struct { double k; int cnt; } dft_c = { 0.12, 0 }, ref_c = { 0.10, 0 };
    CHECK(gdft_rpc_force_eval(rpc_harm_pes, &dft_c, rpc_harm_pes, &ref_c, &rpc, 4, f_rpc, &e_rpc) == 0);
    CHECK(dft_c.cnt == Pp); /* Strictly P'=4 DFT calls instead of P=32! */
    /* Exact force match on centroid mode */
    CHECK(fabs(f_rpc[1] - (-0.12 * 0.05)) < 1e-10);
    gdft_rpc_free(&rpc);

    /* M11b: Banded O(P) RP-Instanton logdet vs exact dense eigenvalues + linear scaling in P */
    const int P_ex = 8, d = 2;
    double *hb = calloc((size_t)(P_ex * d * d), sizeof(double));
    for (int k = 0; k < P_ex; k++) {
        hb[k * 4 + 0] = (k == 0) ? -0.15 : 0.30;
        hb[k * 4 + 3] = 0.45;
    }
    const double sk = 0.5;
    double ld_band = 0.0; int nneg_b = 0;
    CHECK(gdft_instanton_logdet_banded(bl, P_ex, d, hb, sk, &ld_band, &nneg_b) == 0);
    /* Build exact dense (P*d x P*d) cyclic block-tridiagonal matrix and compare */
    const int N = P_ex * d;
    double *H_full = calloc((size_t)(N * N), sizeof(double));
    double *ev_full = calloc((size_t)N, sizeof(double));
    for (int k = 0; k < P_ex; k++) {
        const int kp = (k + 1) % P_ex, km = (k + P_ex - 1) % P_ex;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++)
                H_full[(k * d + i) * N + (k * d + j)] = hb[k * 4 + i * d + j] + (i == j ? 2.0 * sk : 0.0);
            H_full[(k * d + i) * N + (kp * d + i)] -= sk;
            H_full[(k * d + i) * N + (km * d + i)] -= sk;
        }
    }
    CHECK(gdft_eigh(bl, N, H_full, ev_full) == 0);
    double ld_exact = 0.0; int nneg_e = 0;
    for (int i = 0; i < N; i++) {
        if (fabs(ev_full[i]) > 1e-10) {
            ld_exact += log(fabs(ev_full[i]));
            if (ev_full[i] < 0.0) nneg_e++;
        }
    }
    CHECK(fabs(ld_band - ld_exact) < 1e-9 && nneg_b == nneg_e);
    free(hb); free(H_full); free(ev_full);

    /* Scaling of banded logdet over P = 32, 64, 128, 256 */
    const int Ps[4] = { 32, 64, 128, 256 };
    double xp[4], tp[4];
    for (int s = 0; s < 4; s++) {
        double *h = calloc((size_t)(Ps[s] * 4), sizeof(double));
        for (int k = 0; k < Ps[s]; k++) { h[k * 4 + 0] = 0.25; h[k * 4 + 3] = 0.4; }
        double ld = 0.0; int nn = 0;
        const double t0 = wall_s();
        for (int rep = 0; rep < 20; rep++)
            CHECK(gdft_instanton_logdet_banded(bl, Ps[s], 2, h, 0.5, &ld, &nn) == 0);
        tp[s] = wall_s() - t0;
        xp[s] = (double)Ps[s];
        free(h);
    }
    const double alpha_inst = fit_slope(4, xp, tp);
    CHECK(alpha_inst <= 1.15);

    /* Gap-Gated RESPA-MASH: MASH-RESPA step */
    const double mass[1] = { 2000.0 };
    gdft_mash_respa_ctx mctx;
    CHECK(gdft_mash_respa_init(&mctx, 1, 2, 0, 8, 5.0, mass, 1) == 0);
    double x = 1.5, v = 0.01, etot = 0.0, scl_qm = 1.0, scl_ref = 0.95;
    CHECK(gdft_mash_respa_step(mash_2state_pes, &scl_qm, mash_2state_pes, &scl_ref, &mctx, &x, &v, &etot) == 0);
    CHECK(mctx.surr_eval_count >= 8 && mctx.qm_eval_count < mctx.surr_eval_count);
    gdft_mash_respa_free(&mctx);
    printf("  [RPC/Instanton/MASH] RPC dft_calls=%d/%d Inst_ld_err=%.2e alpha_P=%.3f MASH_RESPA qm=%d surr=%d OK\n",
           dft_c.cnt, P, fabs(ld_band - ld_exact), alpha_inst, mctx.qm_eval_count, mctx.surr_eval_count);
}

/* ---- Local-Proton NEO: Local-Proton O(1) NEO-DFT (epc17-2) & NEO-MP2 ---- */
static void t_m13_neo_local(void) {
    const int ngs[4] = { 2000, 4000, 8000, 16000 };
    double xs[4], ts[4], fd_err = 0.0;
    const double xyz[6] = { 0.0, 0.0, 0.0, 10.0, 0.0, 0.0 };
    const int prot_idx[1] = { 0 };
    for (int s = 0; s < 4; s++) {
        const int ng = ngs[s];
        double *gxyz = calloc((size_t)ng * 3, sizeof(double));
        double *re = calloc((size_t)ng, sizeof(double));
        double *rp = calloc((size_t)ng, sizeof(double));
        double *wg = calloc((size_t)ng, sizeof(double));
        double *ve = calloc((size_t)ng, sizeof(double));
        double *vp = calloc((size_t)ng, sizeof(double));
        for (int g = 0; g < ng; g++) {
            gxyz[g * 3] = (g < 100) ? (0.02 * (double)g) : (5.0 + 0.01 * (double)g);
            re[g] = 0.25; rp[g] = (g < 100) ? 0.5 * exp(-0.5 * gxyz[g * 3] * gxyz[g * 3]) : 0.0;
            wg[g] = 0.01;
        }
        gdft_neo_local_ctx ctx;
        CHECK(gdft_neo_local_init(&ctx, 2, xyz, prot_idx, 1, 0, NULL, ng, gxyz, 2.5) == 0);
        double e_epc = 0.0;
        const double t0 = wall_s();
        for (int rep = 0; rep < 200; rep++)
            CHECK(gdft_neo_epc17_2_local(&ctx, re, rp, wg, 4, &e_epc, ve, vp) == 0);
        ts[s] = wall_s() - t0;
        xs[s] = (double)ng;
        if (s == 0) {
            /* Central FD verification of analytic epc17-2 potential V_e = dE/d(rho_e) */
            const double h = 1e-6;
            double ep = 0.0, em = 0.0;
            re[5] += h; CHECK(gdft_neo_epc17_2_local(&ctx, re, rp, wg, 1, &ep, NULL, NULL) == 0);
            re[5] -= 2.0 * h; CHECK(gdft_neo_epc17_2_local(&ctx, re, rp, wg, 1, &em, NULL, NULL) == 0);
            re[5] += h;
            const double fd_ve = (ep - em) / (2.0 * h * wg[5]);
            fd_err = fabs(ve[5] - fd_ve);
        }
        gdft_neo_local_free(&ctx);
        free(gxyz); free(re); free(rp); free(wg); free(ve); free(vp);
    }
    const double alpha_neo = fit_slope(4, xs, ts);
    CHECK(fd_err < 1e-8 && alpha_neo < 0.35);

    /* NEO-MP2 local */
    const double eo[2] = { -0.5, -0.3 }, ev[2] = { 0.2, 0.4 }, epv[2] = { 0.1, 0.3 };
    const double eri[8] = { 0.05, 0.02, 0.03, 0.01, 0.04, 0.02, 0.01, 0.03 };
    double e_nmp2 = 0.0;
    CHECK(gdft_neo_mp2_local(NULL, 2, 2, 2, eo, ev, -0.1, epv, eri, 2, &e_nmp2) == 0);
    CHECK(e_nmp2 < 0.0);
    printf("  [NEO-Local] NEO-local epc17-2 fd_err=%.2e O1_alpha=%.3f NEO-MP2=%.6f OK\n", fd_err, alpha_neo, e_nmp2);
}

/* ---- M14 & Cell-List FMM-FMO: Bootstrap Embedding O(N) L-DMET & Cell-List O(N_f) FMM-FMO ---- */
static void t_m14_m15_embed_fmo(const gdft_blas *bl) {
    /* Bootstrap Embedding: O(N) Bootstrap Embedding L-DMET scaling over n_frag = 8, 16, 32, 64 */
    const int nfs[4] = { 8, 16, 32, 64 };
    double xs[4], ts[4], mm_last = 0.0;
    for (int s = 0; s < 4; s++) {
        const int nf = nfs[s];
        const int nao = nf * 2;
        const gdft_mark am = gdft_arena_mark();
        double *Hd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
        double *Dd = gdft_take_zeros((size_t)(nao * nao) * sizeof(double));
        int *ao_frag = gdft_take((size_t)nao * sizeof(int));
        for (int i = 0; i < nao; i++) {
            ao_frag[i] = i / 2;
            Hd[i * nao + i] = (i % 2 == 0) ? -0.6 : 0.4;
            Dd[i * nao + i] = (i % 2 == 0) ? 1.0 : 0.0;
            if (i + 1 < nao) {
                Hd[i * nao + i + 1] = Hd[(i + 1) * nao + i] = -0.08;
                Dd[i * nao + i + 1] = Dd[(i + 1) * nao + i] = 0.05;
            }
        }
        gdft_bcsr Hb, Db;
        CHECK(gdft_bcsr_from_dense(nao, 2, Hd, 1e-10, &Hb) == 0);
        CHECK(gdft_bcsr_from_dense(nao, 2, Dd, 1e-10, &Db) == 0);
        gdft_be_ctx be;
        CHECK(gdft_be_ctx_init(&be, nao, nf, ao_frag, &Db, 2, 1e-8) == 0);
        double e_be = 0.0;
        const double t0 = wall_s();
        CHECK(gdft_be_l_dmet_run(bl, &Hb, &Db, NULL, &be, 0, 4, &e_be, &mm_last) == 0);
        ts[s] = wall_s() - t0;
        xs[s] = (double)nf;
        CHECK(e_be < 0.0 && isfinite(e_be));
        gdft_be_ctx_free(&be);
        gdft_arena_free(am);
    }
    const double alpha_be = fit_slope(4, xs, ts);
    CHECK(alpha_be <= 1.25);

    /* Cell-List FMM-FMO: Cell-list O(N_f) FMO graph dimer & trimer scaling across N_f = 32..256 */
    const int fns[4] = { 32, 64, 128, 256 };
    double xf[4], ndf[4];
    for (int s = 0; s < 4; s++) {
        const int nf = fns[s];
        double *cen = calloc((size_t)nf * 3, sizeof(double));
        for (int i = 0; i < nf; i++) cen[i * 3] = 3.5 * (double)i;
        gdft_fmo_graph g;
        CHECK(gdft_fmo_graph_build(nf, cen, 8.0, 5.5, 10, &g) == 0);
        xf[s] = (double)nf;
        ndf[s] = (double)g.n_dimers;
        gdft_fmo_graph_free(&g);
        free(cen);
    }
    const double alpha_fmo = fit_slope(4, xf, ndf);
    CHECK(alpha_fmo <= 1.05);
    printf("  [BE-LDMET/FMO] BE-LDMET alpha=%.3f mm=%.2e FMO-graph alpha=%.3f OK\n",
           alpha_be, mm_last, alpha_fmo);
}

/* ---- Implicit AD-DFT & Revolve: Checkpoint-Free Implicit AD-DFT & Revolve O(log N_t) ---- */
static void t_m16_revolve_and_ad(void) {
    const int nts[4] = { 64, 256, 1024, 4096 };
    double xs[4], mems[4];
    for (int s = 0; s < 4; s++) {
        gdft_revolve_ctx rev;
        CHECK(gdft_revolve_init(&rev, nts[s], 0, 16) == 0);
        xs[s] = (double)nts[s];
        mems[s] = (double)rev.n_ckpts;
        int step = 0, slot = 0, rev_count = 0, guard = 0;
        while (guard++ < nts[s] * (nts[s] / (rev.n_ckpts > 0 ? rev.n_ckpts : 1) + 8) + 128) {
            const int act = gdft_revolve_next_action(&rev, &step, &slot);
            if (act == GDFT_REV_FIRST_TURN || act == GDFT_REV_YOU_TURN) rev_count++;
            if (act == GDFT_REV_TERMINATE) break;
        }
        CHECK(rev_count == nts[s]);
        gdft_revolve_free(&rev);
    }
    const double alpha_rev = fit_slope(4, xs, mems);
    CHECK(alpha_rev < 0.30);
    printf("  [Revolve-AD] Revolve O(log N_t) mem_alpha=%.3f (100%% reverse coverage) OK\n", alpha_rev);
}

int main(void) {
    gdft_blas bl = test_blas();
    printf("=== Sub-Linear Materials/Opt/Vib/Dynamics/Embedding/AD Suite (sub-linear materials/dynamics) ===\n");
    t_m01_pbc_isdf(&bl);
    t_m02_wannier_ifc(&bl);
    t_m03_m04_nufft_ace_sdft(&bl);
    t_m05_sparse_gpr(&bl);
    t_m06_m07_opt_sella(&bl);
    t_m08_m09_m10_vib_vibronic(&bl);
    t_m11_m12_dynamics(&bl);
    t_m13_neo_local();
    t_m14_m15_embed_fmo(&bl);
    t_m16_revolve_and_ad();
    printf("=== ALL Sub-linear materials/dynamics TESTS PASSED ===\n");
    return 0;
}
