/* Comprehensive V4 Track 3 verification suite (F17-F24):
 * F17 CVS-TDDFT (XAS/XPS/RIXS), F18 VSCF/VMP2/VCI, F19 TD-FC/TD-HT Vibronic Spectra,
 * F20 EPR g-Tensor / D-Tensor ZFS / Faraday MCD, F21 MASH & AIMS, F22 NEO-DFT/MP2 + Analytic Grad,
 * F23 RP-Instanton vs Exact Eckart Barrier, F24 Geodesic Interpolation, Sella TS, & WT-MetaD. */
#include "g16.h"
#include "gdft.h"
#include "gdft/gdft_resp.h"
#include "gdft/gdft_spec_nqd.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double _HA_TO_EV = 27.211386245988;
static const double _HA_TO_CM = 219474.63136320;
static const double _KB_HA = 3.1668115634556e-6;

static int make_job(const char *gjf_text, gjf_job *jin, g16_func **fn_out, gdft_job *job, int nthreads) {
    char err[256] = "";
    const char *cur = gjf_text;
    if (gjf_next(&cur, jin, err, sizeof(err)) != 1)
        return -1;
    *fn_out = g16_func_open(jin->func);
    if (!*fn_out)
        return -1;
    if (g16_job_init(job, jin, *fn_out, nthreads, err, sizeof(err)) != 0)
        return -1;
    return 0;
}

static void free_job(g16_func *fn) {
    if (fn)
        g16_func_close(fn);
}

/* 1. F17: Core-Valence Separation (CVS-TDDFT / CVS-TDA) XAS, XPS, & Kramers-Heisenberg RIXS. */
static void t_f17_cvs_xas_xps_rixs(void) {
    static const char H2O[] = "#p hf/sto-3g nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job, 2), 0);

    /* Explicit O 1s core window [0, 1) with CVS-TDA + RIXS. */
    gdft_cvs_cfg cfg = { .core_lo = 0, .core_hi = 1, .atom_idx = -1, .shell_l = 0, .nstates = 2,
        .paired = 0, .triplet = 0, .use_rel_shift = 0, .n_rixs_out = 64, .rixs_w_in = 0.0,
        .rixs_w_min = 0.0, .rixs_w_max = 1.0, .rixs_gamma = 0.005 };
    gdft_cvs_res r_tda = { 0 };
    ASSERT_EQ(gdft_cvs_tddft_run(&job, &cfg, &r_tda), 0);
    ASSERT_EQ(r_tda.nstates, 2);
    ASSERT_EQ(r_tda.n_core, 1);
    const double e1_ev = r_tda.exc_e[0] * _HA_TO_EV;
    const double e2_ev = r_tda.exc_e[1] * _HA_TO_EV;
    const double xps_ev = r_tda.xps_ip[0] * _HA_TO_EV;
    printf("  [F17 CVS-TDA]  O 1s XAS: %.4f eV (f=%.4f), %.4f eV (f=%.4f)  XPS=%.2f eV\n",
        e1_ev, r_tda.osc[0], e2_ev, r_tda.osc[1], xps_ev);
    /* O 1s K-edge XAS in H2O/STO-3G lies around 550-565 eV. */
    ASSERT_TRUE(e1_ev > 530.0 && e1_ev < 580.0);
    ASSERT_TRUE(e2_ev > e1_ev);
    ASSERT_TRUE(r_tda.osc[0] >= 0.0 && r_tda.osc[1] >= 0.0 && (r_tda.osc[0] + r_tda.osc[1]) > 0.01);
    ASSERT_TRUE(xps_ev > 540.0 && xps_ev < 580.0);
    ASSERT_EQ(r_tda.n_rixs_out, 64);
    double rixs_max = 0.0;
    for (int g = 0; g < r_tda.n_rixs_out; g++)
        if (r_tda.rixs_sigma[g] > rixs_max)
            rixs_max = r_tda.rixs_sigma[g];
    ASSERT_TRUE(rixs_max > 0.0);

    /* Auto core selection by atom_idx=0, shell_l=0 must match explicit [0, 1) bit-for-bit. */
    gdft_cvs_cfg cfg_auto = cfg;
    cfg_auto.core_lo = 0;
    cfg_auto.core_hi = 0;
    cfg_auto.atom_idx = 0;
    cfg_auto.shell_l = 0;
    cfg_auto.n_rixs_out = 0;
    gdft_cvs_res r_auto = { 0 };
    ASSERT_EQ(gdft_cvs_tddft_run(&job, &cfg_auto, &r_auto), 0);
    ASSERT_NEAR(r_auto.exc_e[0] * _HA_TO_EV, e1_ev, 1e-8);
    gdft_cvs_res_free(&r_auto);

    /* Scalar relativistic X2C core shift must shift O 1s K-edge upward by ~0.3-0.5 eV. */
    gdft_cvs_cfg cfg_rel = cfg;
    cfg_rel.use_rel_shift = 1;
    cfg_rel.n_rixs_out = 0;
    gdft_cvs_res r_rel = { 0 };
    ASSERT_EQ(gdft_cvs_tddft_run(&job, &cfg_rel, &r_rel), 0);
    const double shift_ev = r_rel.rel_shift * _HA_TO_EV;
    printf("  [F17 RelShift] O 1s X2C-SF shift = +%.4f eV\n", shift_ev);
    ASSERT_TRUE(shift_ev > 0.1 && shift_ev < 2.0);
    ASSERT_NEAR((r_rel.exc_e[0] - r_tda.exc_e[0]) * _HA_TO_EV, shift_ev, 1e-8);
    gdft_cvs_res_free(&r_rel);

    /* Full CVS-TDDFT (RPA, paired=1) must agree closely with CVS-TDA (< 0.2 eV for deep core). */
    gdft_cvs_cfg cfg_rpa = cfg;
    cfg_rpa.paired = 1;
    cfg_rpa.n_rixs_out = 0;
    gdft_cvs_res r_rpa = { 0 };
    ASSERT_EQ(gdft_cvs_tddft_run(&job, &cfg_rpa, &r_rpa), 0);
    ASSERT_TRUE(fabs(r_rpa.exc_e[0] - r_tda.exc_e[0]) * _HA_TO_EV < 0.2);
    gdft_cvs_res_free(&r_rpa);

    gdft_cvs_res_free(&r_tda);
    free_job(fn);
}

/* 2. F18: Variational Anharmonic VSCF / VMP2 / VCI vs Exact 1D Morse & Coupled 2D Quartic Benchmarks. */
typedef struct {
    double de;
    double a;
} morse_ctx;

static double pes_morse_1d(int nmodes, const double *q, void *vctx) {
    (void)nmodes;
    const morse_ctx *c = (const morse_ctx *)vctx;
    const double e = 1.0 - exp(-c->a * q[0]);
    return c->de * e * e;
}

static double pes_coupled_2d(int nmodes, const double *q, void *vctx) {
    (void)nmodes;
    (void)vctx;
    const double w0 = 0.015, w1 = 0.008;
    const double q0 = q[0], q1 = q[1];
    return 0.5 * w0 * w0 * q0 * q0 + 0.5 * w1 * w1 * q1 * q1
        + 2.0e-6 * q0 * q0 * q0 + 2.0e-7 * q0 * q0 * q0 * q0
        + 1.5e-6 * q0 * q1 * q1 + 1.5e-7 * q0 * q0 * q1 * q1;
}

static void t_f18_vscf_vmp2_vci(void) {
    /* Exact 1D Morse oscillator: w_e = a * sqrt(2 * D_e), w_e * x_e = a^2 / 2.
     * Exact eigenvalues: E_n = w_e*(n + 0.5) - w_e*x_e*(n + 0.5)^2.
     * Exact fundamental: nu_01 = w_e - 2 * w_e * x_e. */
    morse_ctx mc = { .de = 0.18, .a = 0.025 };
    const double we = mc.a * sqrt(2.0 * mc.de);
    const double wexe = 0.5 * mc.a * mc.a;
    const double exact_zpe = 0.5 * we - 0.25 * wexe;
    const double exact_nu01_cm = (we - 2.0 * wexe) * _HA_TO_CM;

    gdft_vscf_cfg cfg1 = { .nmodes = 1, .n_grid = 17, .n_modals = 8, .max_exc = 1, .max_sum = 6,
        .n_states = 4, .mr_order = 1, .max_iter = 40, .nthreads = 2, .tol = 1e-12, .omega = &we };
    gdft_vscf_res res1 = { 0 };
    ASSERT_EQ(gdft_vscf_vci_run(&cfg1, pes_morse_1d, &mc, &res1), 0);
    const double err_cm = fabs(res1.fund_vci[0] - exact_nu01_cm);
    const double err_zpe_cm = fabs(res1.zpe_vci - exact_zpe) * _HA_TO_CM;
    printf("  [F18 Morse 1D] nu01=%.4f cm^-1 (exact %.4f, err=%.5f cm^-1)  ZPE err=%.5f cm^-1\n",
        res1.fund_vci[0], exact_nu01_cm, err_cm, err_zpe_cm);
    ASSERT_TRUE(err_cm < 0.5);
    ASSERT_TRUE(err_zpe_cm < 0.5);
    gdft_vscf_res_free(&res1);

    /* Coupled 2D anharmonic oscillator: verify VCI variational bound zpe_vci <= zpe_vscf and finite VMP2/VCI. */
    const double w2[2] = { 0.015, 0.008 };
    gdft_vscf_cfg cfg2 = { .nmodes = 2, .n_grid = 13, .n_modals = 6, .max_exc = 2, .max_sum = 5,
        .n_states = 5, .mr_order = 2, .max_iter = 60, .nthreads = 2, .tol = 1e-11, .omega = w2 };
    gdft_vscf_res res2 = { 0 };
    ASSERT_EQ(gdft_vscf_vci_run(&cfg2, pes_coupled_2d, NULL, &res2), 0);
    printf("  [F18 2D VCI]   ZPE: harm=%.6f VSCF=%.6f VMP2=%.6f VCI=%.6f  nu_vci=(%.2f, %.2f) cm^-1\n",
        res2.zpe_harm, res2.zpe_vscf, res2.zpe_vmp2, res2.zpe_vci, res2.fund_vci[0], res2.fund_vci[1]);
    ASSERT_TRUE(res2.zpe_vci <= res2.zpe_vscf + 1e-12);
    ASSERT_TRUE(res2.zpe_vmp2 <= res2.zpe_vscf + 1e-12);
    ASSERT_TRUE(res2.fund_vci[0] > 3000.0 && res2.fund_vci[0] < 4200.0);
    ASSERT_TRUE(res2.fund_vci[1] > 1500.0 && res2.fund_vci[1] < 2200.0);
    gdft_vscf_res_free(&res2);
}

/* 3. F19: Exact O(N^3) Time-Dependent Correlation-Function Vibronic Spectra (TD-FC / TD-HT). */
static void t_f19_vibronic_td_fc_ht(void) {
    /* 2D displaced harmonic oscillator with exact analytical 0-0 FC factor exp(-(S1+S2)) and sum rule |mu_0|^2. */
    const double wi[2] = { 0.005, 0.008 };
    const double wf[2] = { 0.005, 0.008 };
    const double K[2] = { 12.0, 10.0 };
    const double S1 = 0.5 * wi[0] * K[0] * K[0];
    const double S2 = 0.5 * wi[1] * K[1] * K[1];
    const double fc00_exact = exp(-(S1 + S2));
    const double e00 = 0.15;

    gdft_vibronic_cfg cfg = { .nmodes = 2, .spec_type = GDFT_VIB_ABS, .n_fft = 4096, .nthreads = 2,
        .use_ht = 0, .temp_k = 0.0, .e_00 = e00, .gamma_hwhm = 2e-4, .sigma_gauss = 0.0, .dt = 0.0,
        .w_init = wi, .w_final = wf, .J_dusch = NULL, .K_shift = K, .mu_0 = { 1.2, 0.0, 0.0 },
        .m_0 = { 0.0, 0.0, 0.0 }, .dmu_dq = NULL };
    gdft_vibronic_res res = { 0 };
    ASSERT_EQ(gdft_vibronic_td_run(&cfg, &res), 0);
    const double fc_err = fabs(res.fc_00 - fc00_exact);
    const double m0_exact = 1.2 * 1.2;
    const double m0_err = fabs(res.moment_0 - m0_exact);
    const double m1_exact = e00 + S1 * wf[0] + S2 * wf[1];
    printf("  [F19 TD-FC]    FC_00=%.12f (exact %.12f, err=%.2e)  M0=%.6f (exact %.6f)  M1=%.6f (exact %.6f)\n",
        res.fc_00, fc00_exact, fc_err, res.moment_0, m0_exact, res.moment_1, m1_exact);
    ASSERT_TRUE(fc_err < 1e-10);
    ASSERT_TRUE(m0_err < 1e-3);
    ASSERT_TRUE(fabs(res.moment_1 - m1_exact) < 5e-4);
    gdft_vibronic_res_free(&res);

    /* Duschinsky-rotated + Herzberg-Teller + Finite-T (300 K) test (K = 0: pure HT variance adds > 0). */
    const double theta = 0.35;
    const double J[4] = { cos(theta), -sin(theta), sin(theta), cos(theta) };
    const double wf_rot[2] = { 0.0055, 0.0074 };
    const double dmu[6] = { 0.05, 0.0, 0.0, 0.0, 0.04, 0.0 };
    gdft_vibronic_cfg cfg_ht = cfg;
    cfg_ht.w_final = wf_rot;
    cfg_ht.J_dusch = J;
    cfg_ht.K_shift = NULL;
    cfg_ht.use_ht = 1;
    cfg_ht.temp_k = 300.0;
    cfg_ht.dmu_dq = dmu;
    gdft_vibronic_res res_ht = { 0 };
    ASSERT_EQ(gdft_vibronic_td_run(&cfg_ht, &res_ht), 0);
    ASSERT_TRUE(res_ht.fc_00 > 0.0 && res_ht.fc_00 <= 1.0);
    ASSERT_TRUE(res_ht.moment_0 > m0_exact); /* HT variance adds positive oscillator strength */
    gdft_vibronic_res_free(&res_ht);
}

/* 4. F20: Relativistic EPR g-Tensor, D-Tensor ZFS, & Faraday MCD. */
static void t_f20_epr_gtensor_zfs_mcd(void) {
    /* OH radical doublet (0 2): coupled-perturbed g-tensor (RMC + GC + OZ/SOC). */
    static const char OH[] = "#p uhf/sto-3g nosymm\n\noh\n\n0 2\nO 0 0 0\nH 0 0 0.97\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(OH, &jin, &fn, &job, 2), 0);
    gdft_epr_gtensor_res gres = { 0 };
    ASSERT_EQ(gdft_epr_gtensor_run(&job, &gres), 0);
    printf("  [F20 g-Tensor] OH dg_ppm = (%.1f, %.1f, %.1f)  dg_iso = %.1f ppm  RMC=%.1f ppm\n",
        gres.dg_ppm[0], gres.dg_ppm[1], gres.dg_ppm[2], gres.dg_iso_ppm, gres.g_rmc[0] * 1e6);
    ASSERT_TRUE(isfinite(gres.dg_iso_ppm));
    ASSERT_TRUE(gres.g_rmc[0] < 0.0); /* Relativistic mass correction is strictly negative */
    ASSERT_TRUE(gres.g_princ[0] > 1.9 && gres.g_princ[2] < 2.2);
    free_job(fn);

    /* Triplet O2 (0 3): D-tensor zero-field splitting (Pederson-Khanna and Neese CP). */
    static const char O2[] = "#p uhf/sto-3g nosymm\n\no2\n\n0 3\nO 0 0 0\nO 0 0 1.21\n\n";
    memset(&jin, 0, sizeof(jin));
    fn = NULL;
    memset(&job, 0, sizeof(job));
    ASSERT_EQ(make_job(O2, &jin, &fn, &job, 2), 0);
    gdft_epr_zfs_res zres = { 0 };
    ASSERT_EQ(gdft_epr_zfs_run(&job, 1, &zres), 0);
    const double tr_d = zres.d_tot[0] + zres.d_tot[4] + zres.d_tot[8];
    printf("  [F20 ZFS]      O2 triplet D = %.4f cm^-1  E = %.4f cm^-1  |E/D| = %.4f\n",
        zres.D_cm, zres.E_cm, zres.e_over_d);
    ASSERT_TRUE(isfinite(zres.D_cm) && fabs(zres.D_cm) > 1e-4);
    ASSERT_NEAR(tr_d, 0.0, 1e-10);
    ASSERT_TRUE(zres.e_over_d >= 0.0 && zres.e_over_d <= (1.0 / 3.0) + 1e-6);
    free_job(fn);

    /* Closed-shell H2O: Faraday A/B/C-term MCD. */
    static const char H2O[] = "#p hf/sto-3g nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    memset(&jin, 0, sizeof(jin));
    fn = NULL;
    memset(&job, 0, sizeof(job));
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job, 2), 0);
    gdft_mcd_res mres = { 0 };
    ASSERT_EQ(gdft_mcd_run(&job, 3, 0, &mres), 0);
    ASSERT_EQ(mres.nstates, 3);
    printf("  [F20 MCD]      H2O S1=%.3f eV  B1=%.4f  S2=%.3f eV  B2=%.4f\n",
        mres.exc_e[0] * _HA_TO_EV, mres.B_term[0], mres.exc_e[1] * _HA_TO_EV, mres.B_term[1]);
    ASSERT_TRUE(isfinite(mres.B_term[0]) && isfinite(mres.B_term[1]));
    ASSERT_NEAR(mres.C_term[0], 0.0, 1e-14);
    gdft_mcd_res_free(&mres);
    free_job(fn);
}

/* 5. F21: MASH (Mannouch & Richardson 2023) & AIMS on Tully Model 1 (Single Avoided Crossing). */
static int pes_tully1(int dof, int nstates, const double *x_in, double *e, double *grad, double *nacv, void *ctx) {
    (void)dof;
    (void)nstates;
    (void)ctx;
    const double A = 0.01, B = 1.6, C = 0.005, D = 1.0;
    const double x = x_in[0];
    double v11, dv11;
    if (x >= 0.0) {
        const double ex = exp(-B * x);
        v11 = A * (1.0 - ex);
        dv11 = A * B * ex;
    } else {
        const double ex = exp(B * x);
        v11 = -A * (1.0 - ex);
        dv11 = A * B * ex;
    }
    const double v22 = -v11, dv22 = -dv11;
    const double ex2 = exp(-D * x * x);
    const double v12 = C * ex2;
    const double dv12 = -2.0 * C * D * x * ex2;

    const double diff = 0.5 * (v11 - v22);
    const double ddiff = 0.5 * (dv11 - dv22);
    const double R = sqrt(diff * diff + v12 * v12);
    e[0] = -R;
    e[1] = R;
    const double dR = (diff * ddiff + v12 * dv12) / R;
    grad[0] = -dR;
    grad[1] = dR;
    /* Exact 2-state adiabatic NACV: d_01 = (v12 * ddiff - diff * dv12) / (2 * R^2) = -d_10. */
    const double d01 = (diff * dv12 - v12 * ddiff) / (2.0 * R * R);
    nacv[0] = 0.0;
    nacv[1] = d01;
    nacv[2] = -d01;
    nacv[3] = 0.0;
    return 0;
}

static void t_f21_mash_aims_tully(void) {
    const double mass[1] = { 2000.0 };
    const double x0[1] = { -6.0 };

    /* High-momentum non-adiabatic regime (p = 20 a.u., v = 0.01): strong upper-state transmission. */
    const double v_hi[1] = { 20.0 / 2000.0 };
    gdft_mash_cfg mcfg = { .dof = 1, .nstates = 2, .init_state = 0, .nsteps = 1600, .elec_substeps = 10,
        .n_traj = 64, .nthreads = 2, .seed = 12345, .dt = 1.0, .mass = mass, .x0 = x0, .v0 = v_hi };
    gdft_mash_res mres = { 0 };
    ASSERT_EQ(gdft_mash_run(&mcfg, pes_tully1, NULL, &mres), 0);
    printf("  [F21 MASH p=20] P_trans(0)=%.3f  P_trans(1)=%.3f  hops=%d  max_edrift=%.2e Ha\n",
        mres.trans_prob[0], mres.trans_prob[1], mres.total_hops, mres.max_edrift);
    ASSERT_NEAR(mres.pop_final[0] + mres.pop_final[1], 1.0, 1e-12);
    ASSERT_TRUE(mres.max_edrift < 1e-4);
    /* Exact quantum Tully 1 at p = 20 a.u.: P_trans(1) ~ 0.40 (and ~0.70 at p = 30). */
    ASSERT_TRUE(mres.trans_prob[1] > 0.30 && mres.trans_prob[1] < 0.55);
    gdft_mash_res_free(&mres);

    /* AIMS on Tully Model 1 (p = 20 a.u.): verify spawning and norm conservation. */
    const double alpha[1] = { 1.0 };
    const double p0[1] = { 20.0 };
    gdft_aims_cfg acfg = { .dof = 1, .nstates = 2, .init_state = 0, .nsteps = 1400, .max_tbf = 16,
        .nthreads = 2, .dt = 1.0, .spawn_thresh = 0.002, .min_overlap = 0.6,
        .mass = mass, .alpha = alpha, .x0 = x0, .p0 = p0 };
    gdft_aims_res ares = { 0 };
    ASSERT_EQ(gdft_aims_run(&acfg, pes_tully1, NULL, &ares), 0);
    printf("  [F21 AIMS p=20] TBFs=%d  spawns=%d  norm=%.6f  pop=(%.3f, %.3f)\n",
        ares.n_tbf_final, ares.n_spawns, ares.norm_final, ares.pop_final[0], ares.pop_final[1]);
    ASSERT_TRUE(ares.n_spawns >= 1 && ares.n_tbf_final >= 2);
    ASSERT_NEAR(ares.norm_final, 1.0, 5e-2);
    ASSERT_TRUE(ares.pop_final[1] > 0.05);
    gdft_aims_res_free(&ares);
}

/* 6. F22: Nuclear-Electronic Orbital (NEO-HF / NEO-DFT(epc17-2) / NEO-MP2 / NEO-TDDFT) + Analytic Grad (< 1e-7 Ha/bohr). */
static void t_f22_neo_dft_mp2_grad(void) {
    static const char HF_GJF[] = "#p hf/sto-3g nosymm\n\nhf\n\n0 1\nF 0 0 0\nH 0 0 0.92\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(HF_GJF, &jin, &fn, &job, 2), 0);

    const int qprot[1] = { 1 }; /* Treat H (atom 1) as a quantum proton. */

    /* (a) NEO-HF + NEO-MP2 + NEO-TDDFT + Analytic Gradient vs Central FD (< 1e-7 Ha/bohr). */
    gdft_neo_cfg cfg = { .n_qprot = 1, .qprot_idx = qprot, .p_basis = GDFT_NEO_BAS_PB4S,
        .use_epc17_2 = 0, .do_mp2 = 1, .do_tddft = 1, .tddft_nstates = 3, .do_grad = 1,
        .max_iter = 100, .nthreads = 2, .tol = 1e-12, .p_mass = 0.0 };
    gdft_neo_res res = { 0 };
    ASSERT_EQ(gdft_neo_run(&job, &cfg, &res), 0);
    ASSERT_EQ(res.converged, 1);
    ASSERT_TRUE(res.p_kin > 0.005); /* Quantum proton ZPE kinetic energy > 0 */
    ASSERT_TRUE(res.e_mp2_ee < 0.0 && res.e_mp2_ep < 0.0);
    ASSERT_TRUE(res.tddft_n > 0 && res.tddft_e[0] > 0.0);

    const double h_fd = 1e-4;
    double xyz_mut[6];
    memcpy(xyz_mut, job.xyz, sizeof(xyz_mut));
    gdft_job job_fd = job;
    job_fd.xyz = xyz_mut;
    double max_err_hf = 0.0;
    gdft_neo_cfg cfg_sp = cfg;
    cfg_sp.do_mp2 = 0;
    cfg_sp.do_tddft = 0;
    cfg_sp.do_grad = 0;
    for (int c = 0; c < 6; c++) {
        const double orig = xyz_mut[c];
        gdft_neo_res rp = { 0 }, rm = { 0 };
        xyz_mut[c] = orig + h_fd;
        ASSERT_EQ(gdft_neo_run(&job_fd, &cfg_sp, &rp), 0);
        xyz_mut[c] = orig - h_fd;
        ASSERT_EQ(gdft_neo_run(&job_fd, &cfg_sp, &rm), 0);
        xyz_mut[c] = orig;
        const double g_fd = (rp.e_neo - rm.e_neo) / (2.0 * h_fd);
        const double err = fabs(res.grad[c] - g_fd);
        if (err > max_err_hf)
            max_err_hf = err;
        gdft_neo_res_free(&rp);
        gdft_neo_res_free(&rm);
    }
    printf("  [F22 NEO-HF]   E=%.8f Ha  T_p=%.5f  MP2_ep=%.5f  max|g_an-g_fd|=%.2e Ha/bohr\n",
        res.e_neo, res.p_kin, res.e_mp2_ep, max_err_hf);
    ASSERT_TRUE(max_err_hf < 1e-7);
    gdft_neo_res_free(&res);

    /* (b) NEO-DFT(epc17-2) + Analytic Gradient vs Central FD (< 1e-7 Ha/bohr). */
    cfg.use_epc17_2 = 1;
    cfg.do_mp2 = 0;
    cfg.do_tddft = 0;
    cfg.do_grad = 1;
    gdft_neo_res res_epc = { 0 };
    ASSERT_EQ(gdft_neo_run(&job, &cfg, &res_epc), 0);
    ASSERT_EQ(res_epc.converged, 1);
    ASSERT_TRUE(res_epc.e_epc < -1e-4);

    double max_err_epc = 0.0;
    cfg_sp.use_epc17_2 = 1;
    for (int c = 0; c < 6; c++) {
        const double orig = xyz_mut[c];
        gdft_neo_res rp = { 0 }, rm = { 0 };
        xyz_mut[c] = orig + h_fd;
        ASSERT_EQ(gdft_neo_run(&job_fd, &cfg_sp, &rp), 0);
        xyz_mut[c] = orig - h_fd;
        ASSERT_EQ(gdft_neo_run(&job_fd, &cfg_sp, &rm), 0);
        xyz_mut[c] = orig;
        const double g_fd = (rp.e_neo - rm.e_neo) / (2.0 * h_fd);
        const double err = fabs(res_epc.grad[c] - g_fd);
        if (err > max_err_epc)
            max_err_epc = err;
        gdft_neo_res_free(&rp);
        gdft_neo_res_free(&rm);
    }
    printf("  [F22 NEO-EPC]  E=%.8f Ha  E_epc=%.6f  max|g_an-g_fd|=%.2e Ha/bohr\n",
        res_epc.e_neo, res_epc.e_epc, max_err_epc);
    ASSERT_TRUE(max_err_epc < 1e-7);
    gdft_neo_res_free(&res_epc);

    free_job(fn);
}

/* 7. F23: Ring-Polymer Instanton (RP-Instanton) vs Exact 1D Symmetric Eckart Barrier. */
typedef struct {
    double v0;
    double a;
} eckart_ctx;

static int pes_eckart_1d(int dof, const double *x_in, double *e, double *grad, double *hess, void *vctx) {
    (void)dof;
    const eckart_ctx *c = (const eckart_ctx *)vctx;
    const double u = x_in[0] / c->a;
    const double ch = cosh(u);
    const double sech2 = 1.0 / (ch * ch);
    const double th = tanh(u);
    *e = c->v0 * sech2;
    grad[0] = -2.0 * (c->v0 / c->a) * sech2 * th;
    hess[0] = (2.0 * c->v0 / (c->a * c->a)) * sech2 * (3.0 * th * th - 1.0);
    return 0;
}

static void t_f23_rp_instanton_eckart(void) {
    /* Standard symmetric Eckart barrier (Richardson benchmark): V0 = 0.015625 Ha, a = 0.66047 bohr, m = 1836.15. */
    eckart_ctx ec = { .v0 = 0.015625, .a = 0.66047 };
    const double mass[1] = { 1836.15267343 };
    const double x_ts[1] = { 0.0 };
    const double w_b = sqrt(2.0 * ec.v0 / mass[0]) / ec.a;
    const double t_cross_exact = w_b / (2.0 * M_PI * _KB_HA);
    const double temp_k = 0.6 * t_cross_exact; /* Deep tunneling regime T = 0.6 * T_c */
    const double beta = 1.0 / (_KB_HA * temp_k);
    /* Exact analytical semiclassical instanton Euclidean action for symmetric Eckart barrier:
     * S_exact = beta * V0 * (T/T_c) * (2 - T/T_c). */
    const double r = temp_k / t_cross_exact;
    const double s_exact = beta * ec.v0 * r * (2.0 - r);

    gdft_inst_cfg cfg = { .dof = 1, .n_beads = 32, .max_iter = 120, .nthreads = 2, .temp_k = temp_k,
        .tol = 1e-10, .v_react = 0.0, .w_react_prod = 0.0, .mass = mass, .x_ts = x_ts, .ts_mode = NULL,
        .init_spread = 0.6 };
    gdft_inst_res res = { 0 };
    ASSERT_EQ(gdft_instanton_run(&cfg, pes_eckart_1d, &ec, &res), 0);
    const double s_rel_err = fabs(res.action_s - s_exact) / s_exact;
    printf("  [F23 Eckart]   T_c=%.1f K  T=%.1f K  S_inst=%.6f (exact %.6f, rel_err=%.4f%%)  kappa=%.2f\n",
        res.t_cross_k, temp_k, res.action_s, s_exact, 100.0 * s_rel_err, res.kappa_tun);
    ASSERT_EQ(res.converged, 1);
    ASSERT_NEAR(res.t_cross_k, t_cross_exact, 1e-6);
    ASSERT_TRUE(s_rel_err < 0.01); /* < 1% vs exact analytical Eckart instanton action */
    ASSERT_TRUE(res.kappa_tun > 1.5); /* Substantial quantum tunneling enhancement below T_c */
    ASSERT_TRUE(res.k_inst_s > res.k_cl_s);
    gdft_inst_res_free(&res);
}

/* 8. F24: Geodesic Path Interpolation, Sella Saddle-Point Optimizer, & Well-Tempered Metadynamics. */
static int pes_2d_saddle(int dof, const double *x, double *e, double *g, void *ctx) {
    (void)dof;
    (void)ctx;
    /* Analytic 2D double-well saddle at (0, 0): V(x,y) = 0.02*(x^2 - 1)^2 + 0.05*y^2 + 0.005*x*y^2. */
    const double xx = x[0], yy = x[1];
    const double u = xx * xx - 1.0;
    *e = 0.02 * u * u + 0.05 * yy * yy + 0.005 * xx * yy * yy;
    g[0] = 0.08 * xx * u + 0.005 * yy * yy;
    g[1] = 0.10 * yy + 0.010 * xx * yy;
    return 0;
}

static int pes_1d_dw(int dof, const double *x, double *e, double *g, void *ctx) {
    (void)dof;
    (void)ctx;
    const double xx = x[0], u = xx * xx - 1.0;
    *e = 0.005 * u * u;
    g[0] = 0.02 * xx * u;
    return 0;
}

static void cv_1d_x(int dof, int n_cv, const double *x, double *s, double *ds_dx, void *ctx) {
    (void)dof;
    (void)n_cv;
    (void)ctx;
    s[0] = x[0];
    ds_dx[0] = 1.0;
}

static void t_f24_geodesic_sella_wtmetad(void) {
    /* (a) Geodesic path interpolation for HCN <-> CNH (avoids linear H-through-CN clash). */
    const int z[3] = { 6, 7, 1 };
    const double hcn[9] = { 0.0, 0.0, 0.0, 2.18, 0.0, 0.0, -2.01, 0.05, 0.0 };
    const double cnh[9] = { 0.0, 0.0, 0.0, 2.21, 0.0, 0.0, 4.10, 0.05, 0.0 };
    const int n_img = 9;
    double *path = calloc((size_t)(n_img * 9), sizeof(double));
    ASSERT_TRUE(path != NULL);
    ASSERT_EQ(gdft_path_geodesic(3, z, hcn, cnh, n_img, 80, 2, path), 0);
    /* Compute minimum pairwise distance at midpoint image (index 4) vs linear interpolation. */
    double min_r_geo = 1e9, min_r_lin = 1e9;
    const double *mid = path + 4 * 9;
    double lin[9];
    for (int i = 0; i < 9; i++)
        lin[i] = 0.5 * (hcn[i] + cnh[i]);
    for (int a = 0; a < 3; a++)
        for (int b = a + 1; b < 3; b++) {
            double rg = 0.0, rl = 0.0;
            for (int c = 0; c < 3; c++) {
                const double dg = mid[3 * a + c] - mid[3 * b + c];
                const double dl = lin[3 * a + c] - lin[3 * b + c];
                rg += dg * dg;
                rl += dl * dl;
            }
            rg = sqrt(rg);
            rl = sqrt(rl);
            if (rg < min_r_geo)
                min_r_geo = rg;
            if (rl < min_r_lin)
                min_r_lin = rl;
        }
    printf("  [F24 Geodesic] HCN->CNH midpoint min_r: linear=%.3f bohr -> geodesic=%.3f bohr\n", min_r_lin, min_r_geo);
    ASSERT_TRUE(min_r_geo > min_r_lin + 0.1);
    free(path);

    /* (b) Sella saddle-point optimizer converging onto exact (0, 0) first-order saddle from displaced start. */
    double x_ts[2] = { 0.35, 0.40 };
    gdft_sella_cfg scfg = { .dof = 2, .max_iter = 60, .diag_iter = 2, .nthreads = 2,
        .tol_gmax = 1e-7, .tol_grms = 1e-7, .trust_r = 0.2, .fd_step = 1e-4 };
    gdft_sella_res sres = { 0 };
    ASSERT_EQ(gdft_opt_sella_pes(&scfg, pes_2d_saddle, NULL, x_ts, &sres), 0);
    printf("  [F24 Sella]    conv=%d  iters=%d  x=(%.6f, %.6f)  eigs=(%.4f, %.4f)  gmax=%.2e\n",
        sres.converged, sres.iters, x_ts[0], x_ts[1], sres.min_eig, sres.sec_eig, sres.gmax_final);
    ASSERT_EQ(sres.converged, 1);
    ASSERT_NEAR(x_ts[0], 0.0, 1e-5);
    ASSERT_NEAR(x_ts[1], 0.0, 1e-5);
    ASSERT_TRUE(sres.min_eig < -0.05 && sres.sec_eig > 0.05);

    /* (c) Well-Tempered Metadynamics (WT-MetaD) on 1D double well. */
    const double mass1[1] = { 1836.15 };
    const double x0_md[1] = { -1.0 };
    const double sig[1] = { 0.25 };
    gdft_wtmetad_cfg wcfg = { .dof = 1, .n_cv = 1, .nsteps = 400, .deposit_stride = 20, .nthreads = 2,
        .dt = 20.0, .temp_k = 300.0, .delta_t_k = 900.0, .hill_h0 = 0.001, .hill_sigma = sig,
        .gamma_langevin = 0.01, .seed = 777, .mass = mass1, .x0 = x0_md, .v0 = NULL };
    gdft_wtmetad_res wres = { 0 };
    ASSERT_EQ(gdft_wtmetad_run(&wcfg, pes_1d_dw, NULL, cv_1d_x, NULL, &wres), 0);
    const double s_probe[1] = { -1.0 };
    const double fes_min = gdft_wtmetad_eval_fes(&wcfg, &wres, s_probe);
    printf("  [F24 WT-MetaD] hills=%d  w_0=%.6f -> w_last=%.6f  FES(-1)=%.6f Ha\n",
        wres.n_hills, wres.hill_heights[0], wres.hill_heights[wres.n_hills - 1], fes_min);
    ASSERT_TRUE(wres.n_hills >= 15);
    ASSERT_TRUE(wres.hill_heights[wres.n_hills - 1] < wres.hill_heights[0]); /* Well-tempered height decay */
    ASSERT_TRUE(isfinite(fes_min) && fes_min < 0.0);
    gdft_wtmetad_res_free(&wres);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    t_f17_cvs_xas_xps_rixs();
    t_f18_vscf_vmp2_vci();
    t_f19_vibronic_td_fc_ht();
    t_f20_epr_gtensor_zfs_mcd();
    t_f21_mash_aims_tully();
    t_f22_neo_dft_mp2_grad();
    t_f23_rp_instanton_eckart();
    t_f24_geodesic_sella_wtmetad();
    printf("test_v4_spec_nqd: %d failures\n", _gdft_nfail);
    return _gdft_nfail ? 1 : 0;
}
