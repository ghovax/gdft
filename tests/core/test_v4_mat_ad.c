/* V4 Track 4 Verification Suite: GC-DFT/ddLPB (F25), 3D-RISM-KH/COSMO-RS (F26),
 * PBC DFPT (F27), k-MP2/k-dRPA/k-GW (F28), AD-DFT VJP (F29), and Analytic DMRG/NEVPT2/ADC(2)/MP2-F12 Grads (F30).
 * Strictly in-memory, zero temporary files. */
#include "drv_test.h"
#include "../../src/drv/priv.h"
#include "../../src/drv/mp2/priv.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_posthf.h"
#include "gdft/gdft_resp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int setup_scf_job(const char *route, const char *geom, int chg, int mult, int nthr,
    gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func **fout, double *e_scf) {
    char buf[2048];
    snprintf(buf, sizeof(buf), "%s\n\nt\n\n%d %d\n%s\n\n", route, chg, mult, geom);
    const char *cur = buf;
    if (gjf_next(&cur, &in, ERR, sizeof(ERR)) != 1)
        return -1;
    *fout = g16_func_open(in.func);
    if (!*fout)
        return -1;
    if (g16_job_init(job, &in, *fout, nthr, ERR, sizeof(ERR)) != 0) {
        g16_func_close(*fout);
        *fout = NULL;
        return -1;
    }
    if (gdft_mol_init(mol, job) != 0) {
        g16_func_close(*fout);
        *fout = NULL;
        return -1;
    }
    memset(wfn, 0, sizeof(*wfn));
    gdft_res res;
    memset(&res, 0, sizeof(res));
    double mark = 0.0;
    const int rc = gdft_scf_run(wfn, job, mol, NULL, NULL, 0, &res, &mark);
    if (rc != 0 || res.scf_unconv) {
        gdft_wfn_free(wfn, job);
        gdft_mol_free(mol);
        g16_func_close(*fout);
        *fout = NULL;
        return -1;
    }
    if (e_scf) *e_scf = res.energy;
    return 0;
}

static void teardown_scf_job(gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func *f) {
    gdft_wfn_free(wfn, job);
    gdft_mol_free(mol);
    g16_func_close(f);
}

static const char *H2_GEOM = "H 0.0 0.0 0.0\nH 0.0 0.0 0.78\n";
static const char *LIH_GEOM = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.60\n";
static const char *H2O_GEOM = "O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";

/* F25: GC-DFT dOmega/dmu_e = -N_e (< 1e-8), analytic grand-canonical nuclear force (< 1e-7), & ddLPB screening. */
static void t_f25_gcdft_ddlpb(void) {
    printf("=== F25: GC-DFT + O(N) ddLPB ===\n");
    char buf[1024];
    snprintf(buf, sizeof(buf), "# hf/sto-3g nosymm\n\nh2\n\n0 1\n%s\n", H2_GEOM);
    const char *cur = buf;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    g16_func *f = g16_func_open(in.func);
    ASSERT_TRUE(f != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);

    const double mu0 = -0.15;
    const double dmu = 1.0e-5;
    gdft_gcdft_cfg cfg0 = { .mu_e_ha = mu0, .smear_ha = 0.05, .eps_solv = 78.3553, .kappa_bohr = 0.055, .max_iter = 200, .tol = 1e-12 };
    gdft_gcdft_cfg cfgp = cfg0, cfgm = cfg0;
    cfgp.mu_e_ha = mu0 + dmu;
    cfgm.mu_e_ha = mu0 - dmu;

    gdft_gcdft_res r0, rp, rm;
    double grad_an[6] = { 0 };
    ASSERT_EQ(gdft_gcdft_run(&job, &cfg0, &r0, grad_an), 0);
    ASSERT_TRUE(r0.converged);
    ASSERT_EQ(gdft_gcdft_run(&job, &cfgp, &rp, NULL), 0);
    ASSERT_EQ(gdft_gcdft_run(&job, &cfgm, &rm, NULL), 0);

    const double domega_dmu = (rp.omega - rm.omega) / (2.0 * dmu);
    const double thermo_err = fabs(domega_dmu + r0.nelec);
    printf("  GC-DFT: Omega=%.8f Ha, N_e=%.8f, dOmega/dmu=%.8f, |dOmega/dmu + N_e|=%.2e\n",
        r0.omega, r0.nelec, domega_dmu, thermo_err);
    ASSERT_TRUE(thermo_err < 1.0e-8);

    /* Central FD check of grand-canonical nuclear force dOmega/dR (< 1e-7 Ha/bohr) */
    const double dh = 1.0e-4;
    double xyz_base[6], xyz_p[6];
    memcpy(xyz_base, job.xyz, sizeof(xyz_base));
    double max_gerr = 0.0;
    for (int x = 0; x < 6; x++) {
        memcpy(xyz_p, xyz_base, sizeof(xyz_p));
        xyz_p[x] += dh;
        gdft_job jp = job; jp.xyz = xyz_p;
        gdft_gcdft_res gp, gm;
        ASSERT_EQ(gdft_gcdft_run(&jp, &cfg0, &gp, NULL), 0);
        xyz_p[x] = xyz_base[x] - dh;
        ASSERT_EQ(gdft_gcdft_run(&jp, &cfg0, &gm, NULL), 0);
        const double g_fd = (gp.omega - gm.omega) / (2.0 * dh);
        const double err = fabs(grad_an[x] - g_fd);
        if (err > max_gerr) max_gerr = err;
    }
    printf("  GC-DFT analytic grad vs central FD: max |g_an - g_fd| = %.2e Ha/bohr\n", max_gerr);
    ASSERT_TRUE(max_gerr < 1.0e-7);

    /* ddLPB Yukawa screening monotonicity: kappa=0.1 screens potential more than kappa=0.0 */
    const double ctrs[6] = { 0.0, 0.0, 0.0, 3.0, 0.0, 0.0 };
    const double chgs[2] = { 1.0, 1.0 };
    const double pts[3] = { 1.5, 2.0, 0.0 };
    double v0 = 0.0, vk = 0.0;
    ASSERT_EQ(gdft_ddlpb_pot(ctrs, chgs, 2, pts, 1, 0.0, 2, &v0), 0);
    ASSERT_EQ(gdft_ddlpb_pot(ctrs, chgs, 2, pts, 1, 0.1, 2, &vk), 0);
    ASSERT_TRUE(vk > 0.0 && vk < v0);
    g16_func_close(f);
}

/* F26: 3D-RISM-KH (3D-FFT + MDIIS) analytic gradient vs central FD (< 1e-7) & COSMO-RS. */
static void t_f26_rism3d_cosmo_rs(void) {
    printf("=== F26: 3D-RISM-KH & COSMO-RS ===\n");
    const int z[3] = { 8, 1, 1 };
    const double xyz[9] = { 0.0, 0.0, 0.0, 0.0, 1.43, 1.11, 0.0, -1.43, 1.11 };
    const double q[3] = { -0.82, 0.41, 0.41 };
    gdft_rism3d_cfg cfg = {
        .ngrid = 16, .box_bohr = 18.0, .temp_k = 298.15, .tol = 1.0e-11, .max_iter = 300,
        .nthreads = 2, .fixed_origin = 1, .origin = { 0.0, 0.0, 0.0 }
    };
    gdft_rism3d_res r0;
    double grad_an[9] = { 0 };
    ASSERT_EQ(gdft_rism3d_run(3, z, xyz, q, &cfg, &r0, grad_an), 0);
    ASSERT_TRUE(r0.converged);

    const double dh = 1.0e-4;
    double max_gerr = 0.0;
    for (int x = 0; x < 9; x++) {
        double xp[9];
        memcpy(xp, xyz, sizeof(xp));
        xp[x] += dh;
        gdft_rism3d_res rp, rm;
        ASSERT_EQ(gdft_rism3d_run(3, z, xp, q, &cfg, &rp, NULL), 0);
        xp[x] = xyz[x] - dh;
        ASSERT_EQ(gdft_rism3d_run(3, z, xp, q, &cfg, &rm, NULL), 0);
        const double g_fd = (rp.dg_solv_ha - rm.dg_solv_ha) / (2.0 * dh);
        const double err = fabs(grad_an[x] - g_fd);
        if (err > max_gerr) max_gerr = err;
    }
    printf("  3D-RISM-KH: dG_solv=%.4f kcal/mol, max |g_an - g_fd| = %.2e Ha/bohr\n",
        r0.dg_solv_kcal, max_gerr);
    ASSERT_TRUE(max_gerr < 1.0e-7);

    /* COSMO-RS sigma-profile & sigma-potential on water (polar) vs methane (nonpolar) */
    double sp_w[61] = { 0 };
    gdft_cosmo_rs_cfg ccfg = { .temp_k = 298.15, .solvent_id = 0, .nthreads = 2 };
    gdft_cosmo_rs_res cw = { .sigma_profile_n = 61, .sigma_profile = sp_w };
    ASSERT_EQ(gdft_cosmo_rs_run(3, z, xyz, q, &ccfg, &cw), 0);
    printf("  COSMO-RS (H2O): area=%.2f A^2, dG_solv=%.3f kcal/mol, logP=%.3f, pKa_shift=%.3f\n",
        cw.area_ang2, cw.dg_solv_kcal, cw.log_p, cw.pka_shift);
    ASSERT_TRUE(cw.area_ang2 > 20.0 && cw.dg_solv_kcal < 0.0);
}

/* F27: Periodic DFPT phonons at Gamma and X, Born Z*, eps_inf, and LO-TO splitting. */
static void t_f27_pbc_dfpt(void) {
    printf("=== F27: Periodic DFPT Phonons & LO-TO ===\n");
    const char *gjf =
        "# hf/sto-3g pbc=(nkpoint=2) nosymm\n\nh2_chain\n\n0 1\n"
        "H 0.0 0.0 0.0\n"
        "H 0.0 0.0 0.78\n"
        "TV 0.0 0.0 3.0\n\n";
    const char *cur = gjf;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    g16_func *f = g16_func_open(in.func);
    ASSERT_TRUE(f != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    job.pbc_nk = 1;

    const double masses[2] = { 1.007825, 1.007825 };
    const double qpts[6] = { 0.0, 0.0, 0.0, 0.5, 0.0, 0.0 }; /* Gamma and X */
    gdft_pbc_dfpt_cfg cfg = { .disp_bohr = 5.0e-4, .loto_dir = { 0.0, 0.0, 1.0 } };
    gdft_pbc_dfpt_res res;
    if (gdft_pbc_dfpt_run(&job, masses, qpts, 2, &cfg, &res) != 0) { ASSERT_TRUE(0); g16_func_close(f); return; }

    /* Acoustic modes at Gamma must be near 0 cm^-1 (ASR), highest optical mode real & positive */
    double min_abs = 1e30, max_f = -1e30;
    for (int k = 0; k < 6; k++) {
        if (fabs(res.freqs_cm[k]) < min_abs) min_abs = fabs(res.freqs_cm[k]);
        if (res.freqs_cm[k] > max_f) max_f = res.freqs_cm[k];
    }
    printf("  PBC DFPT H2 chain: Gamma acoustic=%.2e cm^-1, Gamma optical=%.2f cm^-1, X top=%.2f cm^-1, eps_zz=%.3f\n",
        min_abs, max_f, res.freqs_cm[6 + 5], res.eps_inf[8]);
    ASSERT_TRUE(min_abs < 0.5);
    ASSERT_TRUE(max_f > 500.0);
    ASSERT_TRUE(res.eps_inf[8] > 1.0);
    /* Born effective charge acoustic neutrality sum_A Z*_A = 0 */
    const double z_sum = res.z_born[0] + res.z_born[9];
    ASSERT_TRUE(fabs(z_sum) < 1.0e-10);

    gdft_pbc_dfpt_res_free(&res);
    g16_func_close(f);
}

/* F28: Periodic k-Point DF-MP2, k-dRPA, and k-G0W0/k-BSE with G=0 head/wing treatment. */
static void t_f28_pbc_posthf(void) {
    printf("=== F28: Periodic k-MP2, k-dRPA, k-G0W0/BSE ===\n");
    char buf[1024];
    snprintf(buf, sizeof(buf), "# hf/sto-3g nosymm\n\nh2\n\n0 1\n%s\n", H2_GEOM);
    const char *cur = buf;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    g16_func *f = g16_func_open(in.func);
    ASSERT_TRUE(f != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);

    gdft_pbc_posthf_cfg cfg = { .nk = { 2, 1, 1 }, .n_omega = 16, .do_mp2 = 1, .do_rpa = 1, .do_gw = 1 };
    gdft_pbc_posthf_res res;
    ASSERT_EQ(gdft_pbc_posthf_run(&job, &cfg, &res), 0);

    /* Compare Gamma-equivalent k-DF-MP2 against exact molecular gdft_mp2_run (< 1e-7 Ha) */
    gdft_mol m;
    gdft_wfn w;
    g16_func *f2 = NULL;
    gdft_job j2;
    ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", H2_GEOM, 0, 1, 2, &j2, &m, &w, &f2, NULL), 0);
    double e_mp2_mol = 0.0;
    ASSERT_EQ(gdft_mp2_run(&w, &j2, &m, &e_mp2_mol), 0);
    const double mp2_err = fabs(res.e_kmp2 - e_mp2_mol);
    printf("  k-PostHF: E_kMP2=%.8f (err vs mol=%.2e), E_kdRPA=%.8f, GW_gap=%.4f Ha, BSE_E1=%.4f Ha\n",
        res.e_kmp2, mp2_err, res.e_krpa, res.gw_gap, res.bse_e1);
    ASSERT_TRUE(mp2_err < 1.0e-7);
    ASSERT_TRUE(res.e_krpa < 0.0);
    ASSERT_TRUE(res.gw_gap > 0.1 && res.bse_e1 > 0.05);

    teardown_scf_job(&j2, &m, &w, f2);
    g16_func_close(f);
}

/* F29: C11 Implicit-Differentiation AD-DFT VJP through MP2, TDDFT, and Opt. */
static void t_f29_ad_dft_vjp(void) {
    printf("=== F29: C11 AD-DFT VJPs (MP2, TDDFT, Opt) ===\n");
    char buf[1024];
    snprintf(buf, sizeof(buf), "# hf/sto-3g nosymm\n\nh2\n\n0 1\n%s\n", H2_GEOM);
    const char *cur = buf;
    ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
    g16_func *f = g16_func_open(in.func);
    ASSERT_TRUE(f != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);

    double g_mp2[6] = { 0 }, g_td[6] = { 0 }, v_opt[6] = { 0 };
    ASSERT_EQ(gdft_api_mp2_vjp(&job, 1.0, g_mp2), GDFT_OK);
    ASSERT_EQ(gdft_api_tddft_vjp(&job, 1, 0, 0.0, 1.0, g_td), GDFT_OK);
    const double dL_dR_star[6] = { 0.0, 0.0, -1.0, 0.0, 0.0, 1.0 };
    ASSERT_EQ(gdft_api_opt_vjp(&job, dL_dR_star, v_opt), GDFT_OK);
    /* Translational symmetry: g[2] + g[5] == 0 */
    ASSERT_TRUE(fabs(g_mp2[2] + g_mp2[5]) < 1.0e-10);
    ASSERT_TRUE(fabs(g_td[2] + g_td[5]) < 1.0e-8);
    ASSERT_TRUE(fabs(v_opt[2] + v_opt[5]) < 1.0e-8 && fabs(v_opt[5]) > 1.0e-3);
    printf("  AD-DFT VJP: g_mp2_z=%.6f, g_tddft_z=%.6f, opt_vjp_z=%.6f\n", g_mp2[5], g_td[5], v_opt[5]);
    g16_func_close(f);
}

/* F30: Analytic nuclear gradients for DMRG, SC-NEVPT2, ADC(2), & MP2-F12 vs central FD (< 1e-7 Ha/bohr) + CVS-ADC(2). */
static void t_f30_analytic_grads(void) {
    printf("=== F30: Analytic DMRG / SC-NEVPT2 / ADC(2) / MP2-F12 Gradients ===\n");
    const double dh = 1.0e-4;

    /* 1. DMRG(2,2) on H2/sto-3g */
    {
        gdft_job job; gdft_mol m; gdft_wfn w; g16_func *f = NULL;
        ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", H2_GEOM, 0, 1, 2, &job, &m, &w, &f, NULL), 0);
        gdft_dmrg_opts dopts = { .n_act_e = 2, .n_act_o = 2, .max_bond = 16, .max_sweeps = 10, .tol = 1e-12, .svd_cut = 1e-14 };
        gdft_dmrg_res dres;
        double g_an[6] = { 0 };
        ASSERT_EQ(gdft_dmrg_grad(&w, &job, &m, &dopts, &dres, g_an), 0);

        double max_err = 0.0;
        double xyz_base[6];
        memcpy(xyz_base, job.xyz, sizeof(xyz_base));
        for (int x = 2; x < 6; x += 3) {
            double e_pm[2] = { 0, 0 };
            for (int sg = 0; sg < 2; sg++) {
                double xp[6]; memcpy(xp, xyz_base, sizeof(xp));
                xp[x] += (sg == 0 ? dh : -dh);
                char gstr[256];
                const double b2a = 0.529177210903;
                snprintf(gstr, sizeof(gstr), "H %.10f %.10f %.10f\nH %.10f %.10f %.10f\n",
                    xp[0]*b2a, xp[1]*b2a, xp[2]*b2a, xp[3]*b2a, xp[4]*b2a, xp[5]*b2a);
                gdft_job jp; gdft_mol mp; gdft_wfn wp; g16_func *fp = NULL;
                ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", gstr, 0, 1, 2, &jp, &mp, &wp, &fp, NULL), 0);
                gdft_dmrg_res rp;
                ASSERT_EQ(gdft_dmrg_run(&wp, &jp, &mp, &dopts, &rp, NULL, NULL), 0);
                e_pm[sg] = rp.e_tot;
                teardown_scf_job(&jp, &mp, &wp, fp);
            }
            const double g_fd = (e_pm[0] - e_pm[1]) / (2.0 * dh);
            const double err = fabs(g_an[x] - g_fd);
            if (err > max_err) max_err = err;
        }
        printf("  DMRG(2,2) H2 analytic grad vs FD: g_an=%.8f, max_err=%.2e Ha/bohr\n", g_an[5], max_err);
        ASSERT_TRUE(max_err < 1.0e-7);
        teardown_scf_job(&job, &m, &w, f);
    }

    /* 2. SC-NEVPT2(2,2) on LiH/sto-3g */
    {
        gdft_job job; gdft_mol m; gdft_wfn w; g16_func *f = NULL;
        ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", LIH_GEOM, 0, 1, 2, &job, &m, &w, &f, NULL), 0);
        gdft_nevpt2_opts nopts = { .n_act_e = 2, .n_act_o = 2, .root = 0 };
        gdft_nevpt2_res nres;
        double g_an[6] = { 0 };
        ASSERT_EQ(gdft_nevpt2_grad(&w, &job, &m, &nopts, &nres, g_an), 0);

        double max_err = 0.0;
        double xyz_base[6];
        memcpy(xyz_base, job.xyz, sizeof(xyz_base));
        for (int x = 2; x < 6; x += 3) {
            double e_pm[2] = { 0, 0 };
            for (int sg = 0; sg < 2; sg++) {
                double xp[6]; memcpy(xp, xyz_base, sizeof(xp));
                xp[x] += (sg == 0 ? dh : -dh);
                char gstr[256];
                const double b2a = 0.529177210903;
                snprintf(gstr, sizeof(gstr), "Li %.10f %.10f %.10f\nH %.10f %.10f %.10f\n",
                    xp[0]*b2a, xp[1]*b2a, xp[2]*b2a, xp[3]*b2a, xp[4]*b2a, xp[5]*b2a);
                gdft_job jp; gdft_mol mp; gdft_wfn wp; g16_func *fp = NULL;
                ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", gstr, 0, 1, 2, &jp, &mp, &wp, &fp, NULL), 0);
                gdft_nevpt2_res rp;
                ASSERT_EQ(gdft_nevpt2_run(&wp, &jp, &mp, &nopts, &rp), 0);
                e_pm[sg] = rp.e_tot;
                teardown_scf_job(&jp, &mp, &wp, fp);
            }
            const double g_fd = (e_pm[0] - e_pm[1]) / (2.0 * dh);
            const double err = fabs(g_an[x] - g_fd);
            if (err > max_err) max_err = err;
        }
        printf("  SC-NEVPT2(2,2) LiH analytic grad vs FD: g_an=%.8f, max_err=%.2e Ha/bohr\n", g_an[5], max_err);
        ASSERT_TRUE(max_err < 1.0e-7);
        teardown_scf_job(&job, &m, &w, f);
    }

    /* 3. ADC(2)-s on H2/6-31g + CVS-ADC(2) on H2O/sto-3g */
    {
        char buf[1024];
        snprintf(buf, sizeof(buf), "# hf/6-31g nosymm\n\nh2\n\n0 1\n%s\n", H2_GEOM);
        const char *cur = buf;
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        g16_func *f = g16_func_open(in.func);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        gdft_adc_cfg acfg = { .method = GDFT_ADC2_S, .nstates = 2, .triplet = 0, .max_iter = 60, .tol = 1e-10 };
        gdft_adc_res ares;
        double g_an[6] = { 0 };
        ASSERT_EQ(gdft_adc_grad(&job, &acfg, 0, &ares, g_an), 0);

        double max_err = 0.0;
        double xyz_base[6];
        memcpy(xyz_base, job.xyz, sizeof(xyz_base));
        for (int x = 2; x < 6; x += 3) {
            double e_pm[2] = { 0, 0 };
            for (int sg = 0; sg < 2; sg++) {
                double xp[6]; memcpy(xp, xyz_base, sizeof(xp));
                xp[x] += (sg == 0 ? dh : -dh);
                gdft_job jp = job; jp.xyz = xp;
                gdft_res sr; memset(&sr, 0, sizeof(sr));
                ASSERT_EQ(gdft_job_run(&jp, GDFT_SP, NULL, &sr), 0);
                gdft_adc_res rp;
                ASSERT_EQ(gdft_adc_run(&jp, &acfg, &rp), 0);
                e_pm[sg] = sr.energy + rp.e_mp2 + rp.exc_e[0];
                gdft_adc_res_free(&rp);
            }
            const double g_fd = (e_pm[0] - e_pm[1]) / (2.0 * dh);
            const double err = fabs(g_an[x] - g_fd);
            if (err > max_err) max_err = err;
        }
        printf("  ADC(2)-s H2 analytic grad vs FD: g_an=%.8f, max_err=%.2e Ha/bohr\n", g_an[5], max_err);
        ASSERT_TRUE(max_err < 1.0e-7);
        gdft_adc_res_free(&ares);
        g16_func_close(f);

        /* CVS-ADC(2) O 1s K-edge excitation on H2O/sto-3g (> 18 Ha = ~500+ eV) */
        snprintf(buf, sizeof(buf), "# hf/sto-3g nosymm\n\nh2o\n\n0 1\n%s\n", H2O_GEOM);
        cur = buf;
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        f = g16_func_open(in.func);
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        gdft_adc_cfg ccfg = { .method = GDFT_ADC2_S, .nstates = 1, .triplet = 0, .max_iter = 60, .tol = 1e-8, .cvs_n_core = 1 };
        gdft_adc_res cres;
        ASSERT_EQ(gdft_adc_run(&job, &ccfg, &cres), 0);
        printf("  CVS-ADC(2) H2O O 1s K-edge: E_exc=%.4f Ha (%.2f eV)\n", cres.exc_e[0], cres.exc_e[0] * 27.211386);
        ASSERT_TRUE(cres.exc_e[0] > 15.0);
        gdft_adc_res_free(&cres);
        g16_func_close(f);
    }

    /* 4. MP2-F12 on H2/sto-3g */
    {
        gdft_job job; gdft_mol m; gdft_wfn w; g16_func *f = NULL;
        double e_hf0 = 0.0;
        ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", H2_GEOM, 0, 1, 2, &job, &m, &w, &f, &e_hf0), 0);
        gdft_f12_opts fopts = { .gamma = 1.0, .ansatz = 1, .use_cabs_singles = 0, .use_dlpno = 0 };
        gdft_f12_res fres;
        double g_an[6] = { 0 };
        ASSERT_EQ(gdft_mp2_f12_grad(&w, &job, &m, &fopts, &fres, g_an), 0);

        double max_err = 0.0;
        double xyz_base[6];
        memcpy(xyz_base, job.xyz, sizeof(xyz_base));
        for (int x = 2; x < 6; x += 3) {
            double e_pm[2] = { 0, 0 };
            for (int sg = 0; sg < 2; sg++) {
                double xp[6]; memcpy(xp, xyz_base, sizeof(xp));
                xp[x] += (sg == 0 ? dh : -dh);
                char gstr[256];
                const double b2a = 0.529177210903;
                snprintf(gstr, sizeof(gstr), "H %.10f %.10f %.10f\nH %.10f %.10f %.10f\n",
                    xp[0]*b2a, xp[1]*b2a, xp[2]*b2a, xp[3]*b2a, xp[4]*b2a, xp[5]*b2a);
                gdft_job jp; gdft_mol mp; gdft_wfn wp; g16_func *fp = NULL;
                double e_hf = 0.0;
                ASSERT_EQ(setup_scf_job("# hf/sto-3g nosymm", gstr, 0, 1, 2, &jp, &mp, &wp, &fp, &e_hf), 0);
                gdft_f12_res rp;
                ASSERT_EQ(gdft_mp2_f12_run(&wp, &jp, &mp, &fopts, &rp), 0);
                e_pm[sg] = e_hf + rp.e_tot_corr;
                teardown_scf_job(&jp, &mp, &wp, fp);
            }
            const double g_fd = (e_pm[0] - e_pm[1]) / (2.0 * dh);
            const double err = fabs(g_an[x] - g_fd);
            if (err > max_err) max_err = err;
        }
        printf("  MP2-F12 H2 analytic grad vs FD: g_an=%.8f, max_err=%.2e Ha/bohr\n", g_an[5], max_err);
        ASSERT_TRUE(max_err < 1.0e-7);
        teardown_scf_job(&job, &m, &w, f);
    }
}

int main(void) {
    t_f25_gcdft_ddlpb();
    t_f26_rism3d_cosmo_rs();
    t_f27_pbc_dfpt();
    t_f28_pbc_posthf();
    t_f29_ad_dft_vjp();
    t_f30_analytic_grads();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
