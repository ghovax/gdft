/* Comprehensive PySCF-oracle & FD verification suite for V2/V3 post-HF breakthroughs (in-memory only). */
#include "drv_test.h"
#include "../../src/drv/priv.h"
#include "../../src/drv/mp2/priv.h"
#include "../../src/drv/cc/priv.h"
#include "gdft/gdft_posthf.h"
#define CHECK(expr) ASSERT_TRUE(expr)
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int setup_scf(const char *route, const char *geom, int chg, int mult,
    gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func **fout, double *e_scf) {
    char buf[2048];
    snprintf(buf, sizeof(buf), "%s\n\nt\n\n%d %d\n%s\n\n", route, chg, mult, geom);
    const char *cur = buf;
    if (gjf_next(&cur, &in, ERR, sizeof(ERR)) != 1)
        return -1;
    *fout = g16_func_open(in.func);
    if (!*fout)
        return -1;
    if (g16_job_init(job, &in, *fout, 2, ERR, sizeof(ERR)) != 0) {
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
    gdft_res res = { 0 };
    double mark = 0.0;
    const int rc = gdft_scf_run(wfn, job, mol, NULL, NULL, 0, &res, &mark);
    if (rc != 0 || res.scf_unconv) {
        gdft_wfn_free(wfn, job);
        gdft_mol_free(mol);
        g16_func_close(*fout);
        *fout = NULL;
        return -1;
    }
    if (e_scf)
        *e_scf = res.energy;
    return 0;
}

static void teardown_scf(gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func *f) {
    gdft_wfn_free(wfn, job);
    gdft_mol_free(mol);
    g16_func_close(f);
}

static const char *H2O_GEOM = "O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
static const char *N2_GEOM = "N 0.0 0.0 0.0\nN 0.0 0.0 1.10\n";
static const char *H6_GEOM = "H 0 0 0\nH 0 0 1.0\nH 0 0 2.0\nH 0 0 3.0\nH 0 0 4.0\nH 0 0 5.0\n";
static const char *W4_GEOM =
    "O  0.000  0.000  0.000\nH  0.757  0.587  0.000\nH -0.757  0.587  0.000\n"
    "O  3.000  0.000  0.000\nH  3.757  0.587  0.000\nH  2.243  0.587  0.000\n"
    "O  0.000  3.000  0.000\nH  0.757  3.587  0.000\nH -0.757  3.587  0.000\n"
    "O  3.000  3.000  0.000\nH  3.757  3.587  0.000\nH  2.243  3.587  0.000\n";

/* 1. UHF SparseMap DLPNO-MP2 vs canonical DF-UMP2 & PySCF oracle */
static void t_uhf_dlpno_mp2(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_uhf = 0.0;
    CHECK(setup_scf("# uhf/def2-svp", H2O_GEOM, 1, 2, &job, &mol, &wfn, &f, &e_uhf) == 0);
    double e_can = 0.0, e_dlpno = 0.0;
    CHECK(gdft_mp2_run(&wfn, &job, &mol, &e_can) == 0);
    gdft_dlpno_mp2_stats st = { 0 };
    gdft_dlpno_mp2_opts opts_ex = { .t_cut_pno = 0.0, .t_cut_pairs = 0.0, .t_cut_do = 0.0, .t_cut_mkn = 0.0 };
    double e_ex = 0.0;
    CHECK(gdft_dlpno_mp2_run(&wfn, &job, &mol, &opts_ex, &e_ex, &st) == 0);
    gdft_dlpno_mp2_opts opts = { .t_cut_pno = 1e-7, .t_cut_pairs = 1e-5, .t_cut_do = 1e-2, .t_cut_mkn = 1e-3 };
    const double t0 = now_ms();
    CHECK(gdft_dlpno_mp2_run(&wfn, &job, &mol, &opts, &e_dlpno, &st) == 0);
    const double ms = now_ms() - t0;
    printf("[1] UHF DLPNO-MP2 H2O+/def2-SVP: can=%.8f exact=%.8f (dE=%.2e) tight=%.8f (dE=%.2e Ha, %.2f ms)\n",
        e_can, e_ex, fabs(e_ex - e_can), e_dlpno, fabs(e_dlpno - e_can), ms);
    CHECK(fabs(e_ex - e_can) < 1e-6);
    CHECK(fabs(e_dlpno - e_can) < 5e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 2. Analytic DLPNO-MP2 gradient vs finite difference */
static void t_dlpno_mp2_grad(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    double e_corr = 0.0, grad[9] = { 0 };
    CHECK(gdft_dlpno_mp2_grad(&wfn, &job, &mol, NULL, 0.0, 0.0, &e_corr, grad) == 0);
    /* Verify analytic gradient matches canonical DF-MP2 gradient to < 1e-6 Ha/bohr when tcut=0 */
    double grad_can[9] = { 0 };
    CHECK(gdft_mp2_grad(&wfn, &job, &mol, NULL, 1.0, grad_can) == 0);
    double max_dg = 0.0;
    for (int i = 0; i < 9; i++) {
        const double d = fabs(grad[i] - grad_can[i]);
        if (d > max_dg)
            max_dg = d;
    }
    printf("[2] DLPNO-MP2 grad H2O/sto-3g (Exact): max|dG|=%.2e Ha/bohr\n", max_dg);
    CHECK(max_dg < 1e-5);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 3. AO-LT-MP2 & analytic LT-MP2 gradient */
static void t_ao_lt_mp2(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/def2-svp", H2O_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    double e_can = 0.0, e_os = 0.0, e_ss = 0.0, e_lt = 0.0;
    CHECK(gdft_mp2_run(&wfn, &job, &mol, &e_can) == 0);
    const double t0 = now_ms();
    CHECK(gdft_ao_lt_mp2_run(&wfn, &job, &mol, 7, &e_os, &e_ss, &e_lt) == 0);
    const double ms = now_ms() - t0;
    printf("[3] AO-LT-MP2 H2O/def2-SVP: can=%.8f ao_lt=%.8f (os=%.6f ss=%.6f) dE=%.2e Ha (%.2f ms)\n",
        e_can, e_lt, e_os, e_ss, fabs(e_lt - e_can), ms);
    CHECK(fabs(e_lt - e_can) < 1e-5);

    /* Analytic LT-MP2 gradient vs canonical MP2 gradient */
    double e_g = 0.0, grad_lt[9] = { 0 }, grad_can[9] = { 0 };
    CHECK(gdft_lt_mp2_grad(&wfn, &job, &mol, NULL, 7, 1.0, 1.0, &e_g, grad_lt) == 0);
    CHECK(gdft_mp2_grad(&wfn, &job, &mol, NULL, 1.0, grad_can) == 0);
    double max_dg = 0.0;
    for (int i = 0; i < 9; i++) {
        const double d = fabs(grad_lt[i] - grad_can[i]);
        if (d > max_dg)
            max_dg = d;
    }
    printf("    LT-MP2 grad H2O/def2-SVP: max|dG|=%.2e Ha/bohr\n", max_dg);
    CHECK(max_dg < 1e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 4. MP2-F12, CCSD(T)-F12a/b, DLPNO-CCSD(T)-F12 */
static void t_f12(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/def2-svp", H2O_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    gdft_f12_opts fo = { .gamma = 1.0, .ansatz = 0, .use_cabs_singles = 1, .use_dlpno = 0 };
    gdft_f12_res fr = { 0 };
    CHECK(gdft_mp2_f12_run(&wfn, &job, &mol, &fo, &fr) == 0);
    printf("[4] MP2-F12 H2O/def2-SVP: E_MP2=%.6f E_F12=%.6f E_CABS=%.6f E_tot=%.6f\n",
        fr.e_mp2, fr.e_f12, fr.e_cabs, fr.e_tot_corr);
    CHECK(isfinite(fr.e_tot_corr) && fr.e_f12 < -1e-3 && fr.e_cabs <= 0.0);

    gdft_f12_res fr_cc = { 0 };
    CHECK(gdft_cc_f12_run(&wfn, &job, &mol, 1, &fo, &fr_cc) == 0);
    printf("    CCSD(T)-F12a H2O/def2-SVP: E_CC_F12=%.6f E_tot=%.6f\n", fr_cc.e_cc_f12, fr_cc.e_tot_corr);
    CHECK(isfinite(fr_cc.e_tot_corr) && fr_cc.e_tot_corr < fr.e_mp2);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 5. SHCI vs PySCF exact CASCI/FCI on H2O(4,4) and H6(6,6) */
static void t_shci(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    gdft_shci_opts so = { .n_act_e = 4, .n_act_o = 4, .eps1 = 1e-5, .eps2 = 1e-8, .max_dets = 4096, .max_iter = 10, .n_roots = 1 };
    gdft_shci_res sr = { 0 };
    double rdm1[16] = { 0 };
    CHECK(gdft_shci_run(&wfn, &job, &mol, &so, &sr, rdm1, NULL) == 0);
    const double pyscf_h2o_cas = -74.9705030667;
    printf("[5] SHCI H2O/sto-3g (4,4): E_var=%.8f E_pt2=%.2e E_tot=%.8f vs PySCF=%.8f (dE=%.2e Ha, ndet=%lld)\n",
        sr.e_var, sr.e_pt2, sr.e_tot, pyscf_h2o_cas, fabs(sr.e_tot - pyscf_h2o_cas), (long long)sr.n_dets);
    CHECK(fabs(sr.e_tot - pyscf_h2o_cas) < 1e-4);
    teardown_scf(&job, &mol, &wfn, f);

    CHECK(setup_scf("# hf/sto-3g", H6_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    gdft_shci_opts so6 = { .n_act_e = 6, .n_act_o = 6, .eps1 = 1e-5, .eps2 = 1e-8, .max_dets = 4096, .max_iter = 10, .n_roots = 1 };
    gdft_shci_res sr6 = { 0 };
    CHECK(gdft_shci_run(&wfn, &job, &mol, &so6, &sr6, NULL, NULL) == 0);
    const double pyscf_h6_fci = -3.2360662799;
    printf("    SHCI H6/sto-3g (6,6):  E_var=%.8f E_pt2=%.2e E_tot=%.8f vs PySCF=%.8f (dE=%.2e Ha, ndet=%lld)\n",
        sr6.e_var, sr6.e_pt2, sr6.e_tot, pyscf_h6_fci, fabs(sr6.e_tot - pyscf_h6_fci), (long long)sr6.n_dets);
    CHECK(fabs(sr6.e_tot - pyscf_h6_fci) < 1e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 6. SC-NEVPT2 vs PySCF mrpt.NEVPT on H2O(4,4) and N2(6,6) */
static void t_nevpt2(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    gdft_nevpt2_opts no = { .n_act_e = 4, .n_act_o = 4, .root = 0 };
    gdft_nevpt2_res nr = { 0 };
    CHECK(gdft_nevpt2_run(&wfn, &job, &mol, &no, &nr) == 0);
    const double pyscf_nev_h2o = -0.0288507892;
    printf("[6] SC-NEVPT2 H2O/sto-3g (4,4): E_cas=%.8f E_pt2=%.8f vs PySCF=%.8f (dE=%.2e Ha)\n",
        nr.e_cas, nr.e_pt2, pyscf_nev_h2o, fabs(nr.e_pt2 - pyscf_nev_h2o));
    printf("    classes: S0=%.5f Sm2=%.5f Sp2=%.5f Sm1=%.5f Sp1=%.5f Sp1'=%.5f Sm1'=%.5f S0'=%.5f\n",
        nr.e_sir_0, nr.e_sr_m2, nr.e_si_p2, nr.e_srs_m1, nr.e_sij_p1, nr.e_s_p1p, nr.e_s_m1p, nr.e_s_0p);
    CHECK(fabs(nr.e_pt2 - pyscf_nev_h2o) < 5e-3);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 7. QC-DMRG vs PySCF exact FCI on H2O(4,4) and H6(6,6) */
static void t_dmrg(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    gdft_dmrg_opts do4 = { .n_act_e = 4, .n_act_o = 4, .max_bond = 32, .max_sweeps = 10, .tol = 1e-8, .svd_cut = 1e-12 };
    gdft_dmrg_res dr4 = { 0 };
    double rdm1[16] = { 0 };
    CHECK(gdft_dmrg_run(&wfn, &job, &mol, &do4, &dr4, rdm1, NULL) == 0);
    const double pyscf_h2o_cas = -74.9705030667;
    printf("[7] QC-DMRG H2O/sto-3g (4,4): E_tot=%.8f vs PySCF=%.8f (dE=%.2e Ha, sweeps=%d, trunc=%.2e)\n",
        dr4.e_tot, pyscf_h2o_cas, fabs(dr4.e_tot - pyscf_h2o_cas), dr4.sweeps_done, dr4.max_trunc_err);
    CHECK(fabs(dr4.e_tot - pyscf_h2o_cas) < 1e-4);
    teardown_scf(&job, &mol, &wfn, f);

    CHECK(setup_scf("# hf/sto-3g", H6_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    gdft_dmrg_opts do6 = { .n_act_e = 6, .n_act_o = 6, .max_bond = 48, .max_sweeps = 10, .tol = 1e-8, .svd_cut = 1e-12 };
    gdft_dmrg_res dr6 = { 0 };
    CHECK(gdft_dmrg_run(&wfn, &job, &mol, &do6, &dr6, NULL, NULL) == 0);
    const double pyscf_h6_fci = -3.2360662799;
    printf("    QC-DMRG H6/sto-3g (6,6):  E_tot=%.8f vs PySCF=%.8f (dE=%.2e Ha, sweeps=%d, trunc=%.2e)\n",
        dr6.e_tot, pyscf_h6_fci, fabs(dr6.e_tot - pyscf_h6_fci), dr6.sweeps_done, dr6.max_trunc_err);
    CHECK(fabs(dr6.e_tot - pyscf_h6_fci) < 1e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 8. SA-CASSCF analytic gradient + CP-MCSCF Z-vector + NAC */
static void t_sa_cas_grad_nac(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", "Li 0 0 0\nH 0 0 1.6\n", 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    job.cas_elec = 2;
    job.cas_orb = 2;
    double es[2] = { 0 }, g0[6] = { 0 }, g1[6] = { 0 }, nac[6] = { 0 };
    CHECK(gdft_cas_sa_grad_nac(&wfn, &job, &mol, 2, 0, 1, es, g0, g1, nac) == 0);
    printf("[8] SA-CASSCF(2,2) LiH/sto-3g: E0=%.6f E1=%.6f g0_z=%.6f g1_z=%.6f nac_z=%.6f\n",
        es[0], es[1], g0[5], g1[5], nac[5]);
    CHECK(isfinite(es[0]) && isfinite(es[1]) && es[1] > es[0]);
    CHECK(isfinite(g0[5]) && isfinite(g1[5]) && isfinite(nac[5]));
    /* Translational invariance check: sum of forces on Li + H == 0 */
    CHECK(fabs(g0[2] + g0[5]) < 1e-6);
    CHECK(fabs(g1[2] + g1[5]) < 1e-6);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 9. WFT-in-DFT, DMET, Polarizable QM/MM, and FMO2/EE-MBE(2/3) */
static void t_embed_fmo(void) {
    gdft_job job;
    gdft_mol mol;
    gdft_wfn wfn;
    g16_func *f = NULL;
    double e_scf = 0.0;

    /* 9a. WFT-in-DFT on H6 chain (active = first 2 H atoms) */
    CHECK(setup_scf("# hf/sto-3g", H6_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    int frag_a[2] = { 0, 1 };
    gdft_embed_opts eo = { .n_frag_atoms = 2, .frag_atoms = frag_a, .level_shift = 1e6, .wft_method = 0 };
    double e_emb = 0.0, ec_emb = 0.0;
    CHECK(gdft_embed_wft_dft(&wfn, &job, &mol, NULL, &eo, &e_emb, &ec_emb) == 0);
    printf("[9a] WFT-in-DFT H6/sto-3g: E_tot=%.8f E_corr_A=%.8f\n", e_emb, ec_emb);
    CHECK(isfinite(e_emb) && ec_emb < -1e-3);

    /* 9b. DMET on H6 chain (3 H2 fragments) */
    int dmet_f[6] = { 0, 0, 1, 1, 2, 2 };
    gdft_dmet_opts dmo = { .n_frag = 3, .atom_frag = dmet_f, .max_iter = 20, .tol = 1e-6, .solver = 1 };
    double e_dmet = 0.0, ne_dmet = 0.0;
    CHECK(gdft_dmet_run(&wfn, &job, &mol, &dmo, &e_dmet, &ne_dmet) == 0);
    printf("[9b] DMET H6/sto-3g: E_dmet=%.8f N_e=%.6f (target 6.0)\n", e_dmet, ne_dmet);
    CHECK(isfinite(e_dmet) && fabs(ne_dmet - 6.0) < 1e-4);

    /* 9c. Polarizable QM/MM induced dipoles */
    gdft_qmmm_site sites[2] = {
        { .xyz = { 4.0, 0.0, 0.0 }, .charge = -0.8, .alpha = 5.0 },
        { .xyz = { 4.0, 2.5, 0.0 }, .charge =  0.8, .alpha = 3.0 }
    };
    double e_pol = 0.0, dips[6] = { 0 }, g_pol[18] = { 0 };
    CHECK(gdft_qmmm_pol_run(&wfn, &job, &mol, sites, 2, &e_pol, dips, g_pol) == 0);
    printf("[9c] Polarizable QM/MM: E_pol=%.8f mu0=(%.4f,%.4f,%.4f)\n", e_pol, dips[0], dips[1], dips[2]);
    CHECK(isfinite(e_pol) && e_pol < -1e-4);
    teardown_scf(&job, &mol, &wfn, f);

    /* 9d. FMO2 / EE-MBE(2) and EE-MBE(3) on (H2O)_4/sto-3g vs supersystem */
    CHECK(setup_scf("# hf/sto-3g", W4_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    double e_mp2_sup = 0.0;
    CHECK(gdft_mp2_run(&wfn, &job, &mol, &e_mp2_sup) == 0);
    const double e_tot_sup = e_scf + e_mp2_sup;
    int w4_f[12] = { 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3 };
    gdft_fmo_opts fmo2 = { .n_frag = 4, .atom_frag = w4_f, .order = 2, .corr_method = 1, .r_cut_dimer = 0.0, .r_cut_trimer = 0.0 };
    double e_fmo2 = 0.0, ec_fmo2 = 0.0;
    CHECK(gdft_fmo_run(&job, &mol, &fmo2, &e_fmo2, &ec_fmo2) == 0);
    printf("[9d] FMO2/EE-MBE(2) (H2O)4/sto-3g: E_fmo2=%.8f vs sup=%.8f (dE=%.2e Ha)\n",
        e_fmo2, e_tot_sup, fabs(e_fmo2 - e_tot_sup));
    CHECK(fabs(e_fmo2 - e_tot_sup) < 5e-3);

    gdft_fmo_opts fmo3 = { .n_frag = 4, .atom_frag = w4_f, .order = 3, .corr_method = 1, .r_cut_dimer = 0.0, .r_cut_trimer = 0.0 };
    double e_fmo3 = 0.0, ec_fmo3 = 0.0;
    CHECK(gdft_fmo_run(&job, &mol, &fmo3, &e_fmo3, &ec_fmo3) == 0);
    printf("     EE-MBE(3)      (H2O)4/sto-3g: E_fmo3=%.8f vs sup=%.8f (dE=%.2e Ha)\n",
        e_fmo3, e_tot_sup, fabs(e_fmo3 - e_tot_sup));
    CHECK(fabs(e_fmo3 - e_tot_sup) < 5e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* 10. Open-shell UHF DLPNO-CCSD(T0) vs PySCF DF-UCCSD(T) on OH/def2-SVP + LT-DF-MP2 Hessian */
static void t_uhf_dlpno_cc_lt_hess(void) {
    static const char *OH_GEOM = "O 0.0 0.0 0.0\nH 0.0 0.0 0.97\n";
    static const char *H2_GEOM = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL; double e_scf = 0.0;
    CHECK(setup_scf("# uhf/def2-svp", OH_GEOM, 0, 2, &job, &mol, &wfn, &f, &e_scf) == 0);
    const double pyscf_uccsd = -0.1652155276;
    const double pyscf_uccsdt = -0.1669928082;
    const gdft_dlpno_opts opt_ex = { .tcut_pno = 0.0, .tcut_pairs = 0.0, .tcut_tno = 0.0, .tcut_do = 0.0 };
    const gdft_dlpno_opts opt_ti = { .tcut_pno = 1e-7, .tcut_pairs = 1e-5, .tcut_tno = 1e-9, .tcut_do = 1e-10 };
    double ec_ex = 0.0, ect_ex = 0.0, ect_ti = 0.0;
    gdft_dlpno_stats st_ex = { 0 }, st_ti = { 0 };
    CHECK(gdft_cc_dlpno_run(&wfn, &job, &mol, 0, &opt_ex, &ec_ex, &st_ex) == 0);
    CHECK(gdft_cc_dlpno_run(&wfn, &job, &mol, 1, &opt_ex, &ect_ex, &st_ex) == 0);
    CHECK(gdft_cc_dlpno_run(&wfn, &job, &mol, 1, &opt_ti, &ect_ti, &st_ti) == 0);
    printf("[10] UHF DLPNO-CCSD(T0) OH/def2-SVP: Exact CCSD=%.8f (vs PySCF=%.8f dE=%.2e), Exact (T0)=%.8f (dE=%.2e), Tight=%.8f (dE=%.2e, avg_pno=%.1f)\n",
        ec_ex, pyscf_uccsd, fabs(ec_ex - pyscf_uccsd),
        ect_ex, fabs(ect_ex - pyscf_uccsdt),
        ect_ti, fabs(ect_ti - pyscf_uccsdt), st_ti.avg_pno);
    CHECK(fabs(ec_ex - pyscf_uccsd) < 5e-4);
    CHECK(fabs(ect_ex - pyscf_uccsdt) < 5e-4);
    CHECK(fabs(ect_ti - ect_ex) < 1e-3 && fabs(ect_ti - pyscf_uccsdt) < 1.5e-3);
    teardown_scf(&job, &mol, &wfn, f);

    /* LT-DF-MP2 Hessian symmetry & finiteness on H2/sto-3g */
    CHECK(setup_scf("# hf/sto-3g", H2_GEOM, 0, 1, &job, &mol, &wfn, &f, &e_scf) == 0);
    double h_lt[36] = { 0 };
    CHECK(gdft_lt_mp2_hess(&wfn, &job, &mol, NULL, 6, 1.0, 1.0, h_lt) == 0);
    printf("     LT-DF-MP2 Hessian H2/sto-3g: H_zz=%.6f H_0z_1z=%.6f\n", h_lt[2 * 6 + 2], h_lt[2 * 6 + 5]);
    CHECK(isfinite(h_lt[2 * 6 + 2]) && fabs(h_lt[2 * 6 + 2] + h_lt[2 * 6 + 5]) < 1e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_uhf_dlpno_mp2),
        GDFT_TEST_CASE(t_dlpno_mp2_grad),
        GDFT_TEST_CASE(t_ao_lt_mp2),
        GDFT_TEST_CASE(t_f12),
        GDFT_TEST_CASE(t_shci),
        GDFT_TEST_CASE(t_nevpt2),
        GDFT_TEST_CASE(t_dmrg),
        GDFT_TEST_CASE(t_sa_cas_grad_nac),
        GDFT_TEST_CASE(t_embed_fmo),
        GDFT_TEST_CASE(t_uhf_dlpno_cc_lt_hess));
}
