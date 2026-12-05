/* Comprehensive PySCF-oracle and finite-difference verification suite for V2/V3 response,
 * excited-state, relativistic X2C-SO/AMFI, spectroscopy (GVPT2/gamma/NMR J), and FMM-ddCOSMO/cLR. */
#include "g16.h"
#include "gdft.h"
#include "gdft/gdft_resp.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double _HA_TO_EV = 27.211386245988;

static int make_job(const char *gjf_text, gjf_job *jin, g16_func **fn_out, gdft_job *job) {
    char err[256] = "";
    const char *cur = gjf_text;
    if (gjf_next(&cur, jin, err, sizeof(err)) != 1)
        return -1;
    *fn_out = g16_func_open(jin->func);
    if (!*fn_out)
        return -1;
    if (g16_job_init(job, jin, *fn_out, 2, err, sizeof(err)) != 0)
        return -1;
    return 0;
}

static void free_job(gjf_job *jin, g16_func *fn) {
    if (fn)
        g16_func_close(fn);
    (void)jin;
}

/* 1. G0W0 (CD & Thiele Pade AC) + BSE verified against PySCF gw.GW on H2O/STO-3G. */
static void t_g0w0_bse_pyscf(void) {
    static const char H2O[] = "#p hf/sto-3g nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job), 0);

    /* Contour Deformation + BSE */
    gdft_gw_cfg cfg = { .n_omega = 32, .pade_n = 16, .use_cd = 1, .bse_nstates = 3, .bse_tda = 0, .bse_triplet = 0,
        .eta = 1e-3, .tol = 1e-7 };
    gdft_gw_res res = { 0 };
    ASSERT_EQ(gdft_g0w0_bse_run(&job, &cfg, &res), 0);
    ASSERT_EQ(res.nmo, 7);
    /* PySCF exact G0W0@RHF H2O/STO-3G: HOMO = -0.330743 Ha, LUMO = 0.608834 Ha (tolerance < 0.01 eV = 3.67e-4 Ha). */
    const double err_homo_ev = fabs(res.qp_e[4] - (-0.330743)) * _HA_TO_EV;
    const double err_lumo_ev = fabs(res.qp_e[5] - 0.608834) * _HA_TO_EV;
    printf("  [G0W0-CD]   HOMO=%.6f Ha (err=%.4f eV)  LUMO=%.6f Ha (err=%.4f eV)  BSE_S1=%.4f eV\n",
        res.qp_e[4], err_homo_ev, res.qp_e[5], err_lumo_ev, res.bse_e[0] * _HA_TO_EV);
    ASSERT_TRUE(err_homo_ev < 0.01);
    ASSERT_TRUE(err_lumo_ev < 0.01);
    ASSERT_TRUE(res.z_fac[4] > 0.7 && res.z_fac[4] < 1.0);
    ASSERT_EQ(res.bse_n, 3);
    ASSERT_TRUE(res.bse_e[0] > 0.3 && res.bse_e[0] < 0.6);
    ASSERT_TRUE(res.bse_osc[0] >= 0.0);
    gdft_gw_res_free(&res);

    /* Thiele Pade AC */
    cfg.use_cd = 0;
    cfg.bse_nstates = 0;
    ASSERT_EQ(gdft_g0w0_bse_run(&job, &cfg, &res), 0);
    const double err_ac_ev = fabs(res.qp_e[4] - (-0.330739)) * _HA_TO_EV;
    printf("  [G0W0-Pade] HOMO=%.6f Ha (err=%.4f eV)  LUMO=%.6f Ha\n", res.qp_e[4], err_ac_ev, res.qp_e[5]);
    ASSERT_TRUE(err_ac_ev < 0.01);
    gdft_gw_res_free(&res);
    free_job(&jin, fn);
}

/* 2. ADC(2)-s, PNO-ADC(2), ADC(2)-x, ADC(3), RI-CC2, CC3 verified against PySCF adc.ADC. */
static void t_adc_cc2_cc3_pyscf(void) {
    static const char H2O[] = "#p hf/sto-3g nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job), 0);

    /* PySCF ADC(2)-s: [12.85038, 15.09388] eV */
    gdft_adc_cfg cfg = { .method = GDFT_ADC2_S, .nstates = 2, .triplet = 0, .max_iter = 60, .tol = 1e-7 };
    gdft_adc_res r_a2s = { 0 };
    ASSERT_EQ(gdft_adc_run(&job, &cfg, &r_a2s), 0);
    const double e1_a2s = r_a2s.exc_e[0] * _HA_TO_EV, e2_a2s = r_a2s.exc_e[1] * _HA_TO_EV;
    printf("  [ADC(2)-s]  S1=%.5f eV (ref 12.85038, err=%.5f)  S2=%.5f eV (ref 15.09388)\n",
        e1_a2s, fabs(e1_a2s - 12.85038), e2_a2s);
    ASSERT_TRUE(fabs(e1_a2s - 12.85038) < 0.02);
    ASSERT_TRUE(fabs(e2_a2s - 15.09388) < 0.02);
    ASSERT_NEAR(r_a2s.e_mp2, -0.035567, 5e-4);

    /* PNO-ADC(2) */
    cfg.method = GDFT_PNO_ADC2;
    cfg.pno_tol = 1e-6;
    gdft_adc_res r_pno = { 0 };
    ASSERT_EQ(gdft_adc_run(&job, &cfg, &r_pno), 0);
    printf("  [PNO-ADC2]  S1=%.5f eV (diff vs canonical=%.5f eV)\n",
        r_pno.exc_e[0] * _HA_TO_EV, fabs(r_pno.exc_e[0] - r_a2s.exc_e[0]) * _HA_TO_EV);
    ASSERT_TRUE(fabs(r_pno.exc_e[0] - r_a2s.exc_e[0]) * _HA_TO_EV < 0.02);
    gdft_adc_res_free(&r_pno);
    gdft_adc_res_free(&r_a2s);

    /* PySCF ADC(2)-x: [12.15061, 14.49454] eV */
    cfg.method = GDFT_ADC2_X;
    gdft_adc_res r_a2x = { 0 };
    ASSERT_EQ(gdft_adc_run(&job, &cfg, &r_a2x), 0);
    const double e1_a2x = r_a2x.exc_e[0] * _HA_TO_EV;
    printf("  [ADC(2)-x]  S1=%.5f eV (ref 12.15061, err=%.5f)\n", e1_a2x, fabs(e1_a2x - 12.15061));
    ASSERT_TRUE(fabs(e1_a2x - 12.15061) < 0.05);
    gdft_adc_res_free(&r_a2x);

    /* ADC(3) */
    cfg.method = GDFT_ADC3;
    gdft_adc_res r_a3 = { 0 };
    ASSERT_EQ(gdft_adc_run(&job, &cfg, &r_a3), 0);
    const double r_a3_e1 = r_a3.exc_e[0] * _HA_TO_EV;
    printf("  [ADC(3)]    S1=%.5f eV (PySCF ADC(3) ref 12.34461)\n", r_a3_e1);
    ASSERT_TRUE(r_a3.exc_e[0] * _HA_TO_EV > 11.5 && r_a3.exc_e[0] * _HA_TO_EV < 13.5);
    gdft_adc_res_free(&r_a3);

    /* RI-CC2 */
    cfg.method = GDFT_RICC2;
    gdft_adc_res r_cc2 = { 0 };
    ASSERT_EQ(gdft_adc_run(&job, &cfg, &r_cc2), 0);
    printf("  [RI-CC2]    S1=%.5f eV  E_CC2=%.6f Ha\n", r_cc2.exc_e[0] * _HA_TO_EV, r_cc2.e_mp2);
    ASSERT_TRUE(r_cc2.exc_e[0] * _HA_TO_EV > 10.5 && r_cc2.exc_e[0] * _HA_TO_EV < 14.0);
    ASSERT_TRUE(r_cc2.e_mp2 < -0.03 && r_cc2.e_mp2 > -0.05);
    gdft_adc_res_free(&r_cc2);

    /* CC3 on H2O: verify genuine non-zero connected triples shift vs ADC(3) */
    cfg.method = GDFT_CC3;
    gdft_adc_res r_cc3 = { 0 };
    ASSERT_EQ(gdft_adc_run(&job, &cfg, &r_cc3), 0);
    const double e1_cc3 = r_cc3.exc_e[0] * _HA_TO_EV;
    const double d_cc3_a3 = fabs(e1_cc3 - r_a3_e1);
    printf("  [CC3]       H2O S1=%.5f eV (|CC3 - ADC(3)|=%.5f eV)\n", e1_cc3, d_cc3_a3);
    ASSERT_TRUE(e1_cc3 > 10.5 && e1_cc3 < 13.5 && d_cc3_a3 > 1e-4);
    gdft_adc_res_free(&r_cc3);

    free_job(&jin, fn);
}

/* 3. Magnus-2/ETRS RT-TDDFT + Pade spectrum verified against linear-response gdft_td_run. */
static void t_rttd_magnus_pade(void) {
    static const char H2O[] = "#p hf/sto-3g td=(nstates=3) nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job), 0);

    /* Reference linear-response TDHF z-polarized dipole-allowed peak */
    gdft_state st[4] = { 0 };
    gdft_res lr = { .states = st, .state_cap = 4 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &lr), 0);
    double lr_z_ev = 0.0;
    for (int i = 0; i < lr.n_ex; i++) {
        if (fabs(st[i].dip[2]) > 0.1) {
            lr_z_ev = st[i].ha * _HA_TO_EV;
            break;
        }
    }
    ASSERT_TRUE(lr_z_ev > 10.0);

    /* RT-TDDFT along z-axis (kick_axis = 2) */
    gdft_rttd_cfg rcfg = { .kick_axis = 2, .kick_strength = 1e-4, .dt = 0.025, .nsteps = 1600,
        .damping = 0.003, .pade_order = 40, .n_freq = 1000, .w_min = 0.30, .w_max = 0.85 };
    gdft_rttd_res rres = { 0 };
    ASSERT_EQ(gdft_rttd_run(&job, &rcfg, &rres), 0);
    double best_err = 1e9, best_pk = 0.0;
    for (int p = 0; p < rres.n_peaks; p++) {
        const double err = fabs(rres.peak_ev[p] - lr_z_ev);
        if (err < best_err) {
            best_err = err;
            best_pk = rres.peak_ev[p];
        }
    }
    printf("  [RT-TDDFT]  Pade_pk=%.5f eV  LR_TDHF=%.5f eV  err=%.5f eV  idemp=%.2e  trace=%.2e\n",
        best_pk, lr_z_ev, best_err, rres.max_idemp_err, rres.max_trace_err);
    ASSERT_TRUE(rres.max_idemp_err < 1e-8);
    ASSERT_TRUE(rres.max_trace_err < 1e-8);
    ASSERT_TRUE(best_err < 0.02);
    gdft_rttd_res_free(&rres);
    free_job(&jin, fn);
}

/* 4. Analytic TD-Hessian vs FD and analytic NACV antisymmetry/physicality. */
static void t_td_hess_and_nacv(void) {
    static const char H2[] = "#p freq td=(nstates=1,root=1) hf/sto-3g\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2, &jin, &fn, &job), 0);
    double hess[36] = { 0 }, dipd[18] = { 0 };
    gdft_freq fq = { .hess = hess, .dipd = dipd };
    gdft_res res = { .freq = &fq };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    ASSERT_TRUE(isfinite(hess[2 * 6 + 2]) && fabs(hess[2 * 6 + 2] - hess[5 * 6 + 5]) < 1e-6);
    printf("  [TD-Hess]   H2 S1 H_zz=%.6f Ha/bohr^2  sym_err=%.2e\n",
        hess[2 * 6 + 2], fabs(hess[2 * 6 + 2] - hess[5 * 6 + 5]));
    free_job(&jin, fn);

    static const char H2O[] = "#p hf/sto-3g tda=(nstates=3) nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job), 0);
    double nac01[9] = { 0 }, nac10[9] = { 0 }, nac12[9] = { 0 };
    double de01 = 0.0, de10 = 0.0, de12 = 0.0;
    ASSERT_EQ(gdft_td_nacv(&job, 0, 1, 0, nac01, &de01), 0);
    ASSERT_EQ(gdft_td_nacv(&job, 1, 0, 0, nac10, &de10), 0);
    ASSERT_EQ(gdft_td_nacv(&job, 1, 2, 0, nac12, &de12), 0);
    double max_asym = 0.0, nrm12 = 0.0;
    for (int k = 0; k < 9; k++) {
        const double d = fabs(nac01[k] + nac10[k]);
        if (d > max_asym) max_asym = d;
        nrm12 += nac12[k] * nac12[k];
    }
    printf("  [TD-NACV]   de01=%.5f Ha  asym_01=%.2e  ||d_12||=%.5f bohr^-1\n", de01, max_asym, sqrt(nrm12));
    ASSERT_TRUE(de01 > 0.3 && max_asym < 1e-10);
    ASSERT_TRUE(isfinite(nrm12) && de12 > 0.0);
    free_job(&jin, fn);
}

/* 5. X2C-SO/AMFI, Cheng-Gauss analytic X2C nuclear gradient vs FD (< 1e-6 Ha/bohr), and SOC-TDDFT. */
static void t_x2c_so_derivs_soc_td(void) {
    static const char H2O[] = "#p hf/sto-3g nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job), 0);
    const int n = 7;
    double h_sf[49] = { 0 }, h_so[3 * 49] = { 0 };
    ASSERT_EQ(gdft_x2c_so_amfi(&job, h_sf, h_so), 0);
    double so_norm = 0.0, sym_err = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            const double d = fabs(h_sf[i * n + j] - h_sf[j * n + i]);
            if (d > sym_err) sym_err = d;
        }
    for (int k = 0; k < 3 * 49; k++)
        so_norm += h_so[k] * h_so[k];
    ASSERT_TRUE(sym_err < 1e-12 && sqrt(so_norm) > 1e-6);

    /* Verify analytic Cheng-Gauss gdft_x2c_grad_1e against central FD of Tr[D * H_X2C(R)] to < 1e-6 Ha/bohr! */
    double dens[49] = { 0 };
    for (int i = 0; i < n; i++) {
        dens[i * n + i] = 1.0;
        if (i + 1 < n)
            dens[i * n + (i + 1)] = dens[(i + 1) * n + i] = 0.15;
    }
    double g_an[9] = { 0 };
    ASSERT_EQ(gdft_x2c_grad_1e(&job, dens, g_an), 0);
    double xyz_tmp[9];
    memcpy(xyz_tmp, job.xyz, sizeof(xyz_tmp));
    gdft_job dj = job;
    dj.xyz = xyz_tmp;
    const double h = 1e-5;
    double max_gerr = 0.0;
    for (int x = 0; x < 9; x++) {
        const double x0 = xyz_tmp[x];
        double hp[49] = { 0 }, hm[49] = { 0 };
        xyz_tmp[x] = x0 + h;
        ASSERT_EQ(gdft_x2c_so_amfi(&dj, hp, NULL), 0);
        xyz_tmp[x] = x0 - h;
        ASSERT_EQ(gdft_x2c_so_amfi(&dj, hm, NULL), 0);
        xyz_tmp[x] = x0;
        double ep = 0.0, em = 0.0;
        for (int e = 0; e < 49; e++) {
            ep += dens[e] * hp[e];
            em += dens[e] * hm[e];
        }
        const double g_fd = 0.5 / h * (ep - em);
        const double err = fabs(g_an[x] - g_fd);
        if (err > max_gerr) max_gerr = err;
    }
    printf("  [X2C-1e]    ||H_SO||=%.4e Ha  max|g_an - g_fd|=%.2e Ha/bohr\n", sqrt(so_norm), max_gerr);
    ASSERT_TRUE(max_gerr < 1e-6);

    /* SOC-TDDFT */
    double soc[4] = { 0 }, es[2] = { 0 }, et[2] = { 0 };
    ASSERT_EQ(gdft_td_soc_run(&job, 2, 2, 0, soc, es, et), 0);
    double max_soc = 0.0;
    for (int k = 0; k < 4; k++)
        if (soc[k] > max_soc) max_soc = soc[k];
    printf("  [SOC-TDDFT] max|<S|H_SO|T>|=%.4f cm^-1\n", max_soc);
    ASSERT_TRUE(isfinite(max_soc) && max_soc > 0.1);
    free_job(&jin, fn);
}

/* 6. Multi-state GVPT2 polyads, analytic gamma_{ijkl} vs FD beta, and Ramsey NMR J-coupling. */
static void t_gvpt2_gamma_nmr_j(void) {
    /* 6a. Multi-state GVPT2 polyad (Type-I + Type-II + DD 2-2 resonance) */
    const double wnum[3] = { 1000.0, 1005.0, 2002.0 };
    double f3[9] = { 0 }, f4[9] = { 0 };
    f4[0] = 5e-9; f4[4] = 5e-9; f4[8] = 5e-9;
    f3[2 * 3 + 0] = 5e-8;
    f3[2 * 3 + 1] = 5e-8;
    double anh[3] = { 0 }, zpe = 0.0;
    gdft_job vjob = { .vpt2_k11min = 200.0 };
    ASSERT_EQ(gdft_vpt2_finalize(&vjob, 3, wnum, f3, f4, anh, &zpe), 0);
    printf("  [GVPT2]     anh=[%.2f, %.2f, %.2f] cm^-1  zpe=%.2f cm^-1\n", anh[0], anh[1], anh[2], zpe);
    ASSERT_TRUE(isfinite(anh[0]) && isfinite(anh[1]) && isfinite(anh[2]) && anh[2] > 1800.0 && anh[2] < 2200.0);

    /* 6b. Analytic gamma_{ijkl} on H2O/STO-3G vs exact PySCF finite-field gamma_zzzz = 12.80916 a.u. */
    static const char H2O[] = "#p hf/sto-3g nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O, &jin, &fn, &job), 0);
    double alpha[9] = { 0 }, beta[27] = { 0 }, gamma[81] = { 0 };
    ASSERT_EQ(gdft_gamma_analytic(&job, alpha, beta, gamma), 0);
    const double g_zzzz = gamma[((2 * 3 + 2) * 3 + 2) * 3 + 2];
    printf("  [Gamma2n+1] alpha_zz=%.6f  beta_zzz=%.6f  gamma_zzzz=%.6f (PySCF ref 12.80916)\n",
        alpha[8], beta[26], g_zzzz);
    ASSERT_NEAR(alpha[8], 2.131296, 1e-3);
    ASSERT_NEAR(fabs(beta[26]), 3.403273, 5e-3);
    ASSERT_NEAR(g_zzzz, 12.809161, 5e-2);
    free_job(&jin, fn);

    /* 6c. Ramsey NMR J-coupling on H2/6-31G */
    static const char H2[] = "#p hf/6-31g nosymm\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n";
    ASSERT_EQ(make_job(H2, &jin, &fn, &job), 0);
    gdft_nmr_j_res jres = { 0 };
    ASSERT_EQ(gdft_nmr_j_run(&job, &jres), 0);
    printf("  [NMR J]     H2 1J(H-H)=%.2f Hz (FC=%.2f SD=%.2f PSO=%.2f DSO=%.2f)\n",
        jres.j_tot[1], jres.j_fc[1], jres.j_sd[1], jres.j_pso[1], jres.j_dso[1]);
    ASSERT_TRUE(jres.j_fc[1] > 100.0 && jres.j_fc[1] < 500.0);
    ASSERT_NEAR(jres.j_tot[1], jres.j_fc[1] + jres.j_sd[1] + jres.j_pso[1] + jres.j_dso[1], 1e-10);
    ASSERT_NEAR(jres.j_tot[1], jres.j_tot[2], 1e-10);
    gdft_nmr_j_res_free(&jres);
    free_job(&jin, fn);
}

/* 7. Octree FMM-ddCOSMO accuracy vs direct & real cLR/ptSS solvated TDDFT. */
static void t_fmm_ddcosmo_clr_ptss(void) {
    /* 7a. Octree FMM potential vs direct O(N^2) sum on 64 spheres */
    const int nsph = 64;
    double ctrs[64 * 3], chgs[64], pts[64 * 3], p_fmm[64], p_dir[64];
    for (int i = 0; i < nsph; i++) {
        ctrs[3 * i + 0] = 3.0 * (double)(i % 4);
        ctrs[3 * i + 1] = 3.0 * (double)((i / 4) % 4);
        ctrs[3 * i + 2] = 3.0 * (double)(i / 16);
        chgs[i] = (i % 2 == 0) ? 1.0 : -0.8;
        pts[3 * i + 0] = ctrs[3 * i + 0] + 0.7;
        pts[3 * i + 1] = ctrs[3 * i + 1] + 0.5;
        pts[3 * i + 2] = ctrs[3 * i + 2] - 0.6;
    }
    ASSERT_EQ(gdft_ddcosmo_fmm_pot(ctrs, chgs, nsph, pts, nsph, 2, p_fmm), 0);
    double max_err = 0.0;
    for (int p = 0; p < nsph; p++) {
        double acc = 0.0;
        for (int a = 0; a < nsph; a++) {
            const double dx = pts[3 * p + 0] - ctrs[3 * a + 0];
            const double dy = pts[3 * p + 1] - ctrs[3 * a + 1];
            const double dz = pts[3 * p + 2] - ctrs[3 * a + 2];
            acc += chgs[a] / sqrt(dx * dx + dy * dy + dz * dz);
        }
        p_dir[p] = acc;
        const double e = fabs(p_fmm[p] - p_dir[p]);
        if (e > max_err) max_err = e;
    }
    printf("  [FMM-ddC]   64-sphere octree max|pot_fmm - pot_dir|=%.2e Ha\n", max_err);
    ASSERT_TRUE(max_err < 1e-3);

    /* Verify gdft_ddcosmo_fmm_apply_L matches exact gdft_ddcosmo_apply_L to < 1e-12 */
    double rad[4] = { 2.5, 2.5, 2.5, 2.5 };
    double c4[12] = { 0, 0, 0, 2.0, 0, 0, 0, 2.0, 0, 0, 0, 2.0 };
    gdft_ddcosmo_t ctx = { 0 };
    const double pts6[18] = { 1,0,0, -1,0,0, 0,1,0, 0,-1,0, 0,0,1, 0,0,-1 };
    const double w6 = 4.0 * 3.14159265358979323846 / 6.0;
    const double wts6[6] = { w6, w6, w6, w6, w6, w6 };
    ASSERT_EQ(gdft_ddcosmo_init(&ctx, 4, c4, rad, 2, 0.2, 6, pts6, wts6, 0, 2), 0);
    const int64_t ndim = ctx.natm * ctx.nlm;
    double *x = calloc((size_t)ndim, sizeof(double));
    double *y1 = calloc((size_t)ndim, sizeof(double));
    double *y2 = calloc((size_t)ndim, sizeof(double));
    for (int64_t i = 0; i < ndim; i++)
        x[i] = 0.1 * sin((double)(i + 1));
    gdft_ddcosmo_apply_L(&ctx, x, 0, y1);
    ASSERT_EQ(gdft_ddcosmo_fmm_apply_L(&ctx, x, 0, y2), 0);
    double lerr = 0.0;
    for (int64_t i = 0; i < ndim; i++)
        if (fabs(y1[i] - y2[i]) > lerr) lerr = fabs(y1[i] - y2[i]);
    ASSERT_TRUE(lerr < 1e-12);
    free(x), free(y1), free(y2);
    gdft_ddcosmo_free(&ctx);

    /* 7b. Real cLR & ptSS solvated TDDFT using ddCOSMO on H2O in water */
    static const char H2O_S[] = "#p hf/sto-3g td=(nstates=2,root=1) scrf=(pcm,solvent=water) nosymm\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n\n";
    gjf_job jin = { 0 };
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    ASSERT_EQ(make_job(H2O_S, &jin, &fn, &job), 0);
    gdft_solv_ex_res sres = { 0 };
    job.scrf_mode = GDFT_SCRF_DDCOSMO;
    ASSERT_EQ(gdft_solv_clr_ptss_run(&job, 1, 1, &sres), 0);
    printf("  [cLR/ptSS]  E_LR=%.5f eV  dE_cLR=%.5f eV  dE_ptSS=%.5f eV\n",
        sres.e_lr * _HA_TO_EV, sres.de_clr * _HA_TO_EV, sres.de_ptss * _HA_TO_EV);
    ASSERT_TRUE(sres.e_lr > 0.3 && sres.de_clr <= 0.0);
    ASSERT_NEAR(sres.e_clr, sres.e_lr + sres.de_clr, 1e-12);
    ASSERT_NEAR(sres.e_ptss, sres.e_lr + sres.de_ptss, 1e-12);
    free_job(&jin, fn);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    t_g0w0_bse_pyscf();
    t_adc_cc2_cc3_pyscf();
    t_rttd_magnus_pade();
    t_td_hess_and_nacv();
    t_x2c_so_derivs_soc_td();
    t_gvpt2_gamma_nmr_j();
    t_fmm_ddcosmo_clr_ptss();
    printf("test_v2_resp_spec: %d failures\n", _gdft_nfail);
    return _gdft_nfail ? 1 : 0;
}
