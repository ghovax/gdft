/* Comprehensive V4 Track 1 (F01-F08 + x2c OpenMP) oracle & analytic-gradient test suite (in-memory only). */
#include "drv_test.h"
#include "../../src/drv/priv.h"
#include "../../src/drv/cc/priv.h"
#include "gdft/gdft_corr_qed.h"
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

static int setup_scf(const char *route, const char *geom, int chg, int mult, int nth,
    gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func **fout, double *e_scf) {
    char buf[2048];
    snprintf(buf, sizeof(buf), "%s\n\nt\n\n%d %d\n%s\n\n", route, chg, mult, geom);
    const char *cur = buf;
    if (gjf_next(&cur, &in, ERR, sizeof(ERR)) != 1) return -1;
    *fout = g16_func_open(in.func);
    if (!*fout) return -1;
    if (g16_job_init(job, &in, *fout, nth, ERR, sizeof(ERR)) != 0) {
        g16_func_close(*fout); *fout = NULL; return -1;
    }
    if (gdft_mol_init(mol, job) != 0) {
        g16_func_close(*fout); *fout = NULL; return -1;
    }
    memset(wfn, 0, sizeof(*wfn));
    gdft_res res = { 0 };
    double mark = 0.0;
    const int rc = gdft_scf_run(wfn, job, mol, NULL, NULL, 0, &res, &mark);
    if (rc != 0 || res.scf_unconv) {
        gdft_wfn_free(wfn, job); gdft_mol_free(mol);
        g16_func_close(*fout); *fout = NULL; return -1;
    }
    if (e_scf) *e_scf = res.energy;
    return 0;
}

static void teardown_scf(gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func *f) {
    gdft_wfn_free(wfn, job);
    gdft_mol_free(mol);
    g16_func_close(f);
}

static const char *H2_GEOM = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
static const char *H2O_GEOM = "O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
static const char *LIH_GEOM = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.60\n";
static const char *HCL_GEOM = "H 0.0 0.0 0.0\nCl 0.0 0.0 1.275\n";

/* F01: Phaseless AFQMC (single-Slater & multi-Slater) vs exact CCSD/FCI */
static void t_f01_afqmc(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    double e_cc = 0.0;
    CHECK(gdft_cc_run(&wfn, &job, &mol, 0, &e_cc) == 0);
    const double e_fci = e_hf + e_cc;

    gdft_afqmc_opts opts = {
        .nwalkers = 256, .nsteps_eq = 80, .nsteps_meas = 200, .nblk = 8,
        .pop_ctrl_freq = 10, .dt = 0.01, .seed = 0x123456789abcdefULL,
        .multi_slater = 1, .ms_thresh = 0.02
    };
    gdft_afqmc_res res = { 0 };
    const double t0 = now_ms();
    CHECK(gdft_afqmc_run(&wfn, &job, &mol, &opts, &res) == 0);
    const double ms = now_ms() - t0;
    printf("[F01] ph-AFQMC H2/sto-3g: E_hf=%.8f E_fci=%.8f E_afqmc=%.8f +/- %.5f (dE=%.2e Ha, dets=%d, %.1f ms)\n",
        res.e_hf, e_fci, res.e_tot, res.err_bar, fabs(res.e_tot - e_fci), res.n_trial_dets, ms);
    CHECK(fabs(res.e_hf - e_hf) < 1e-8);
    CHECK(res.e_corr < 0.0);
    CHECK(fabs(res.e_tot - e_fci) < 3.0e-3);
    CHECK(res.n_trial_dets >= 1);
    teardown_scf(&job, &mol, &wfn, f);
}

/* F02a: UHF DLPNO-CCSD(T1) tightened to < 1e-5 Ha vs canonical UHF CCSD(T) */
static void t_f02_uhf_dlpno_t1(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_uhf = 0.0;
    CHECK(setup_scf("# uhf/sto-3g", H2O_GEOM, 1, 2, 4, &job, &mol, &wfn, &f, &e_uhf) == 0);
    double e_dlpno_ex = 0.0, e_dlpno_tight = 0.0;
    gdft_dlpno_opts opt_ex = { .tcut_pno = 0.0, .tcut_pairs = 0.0, .tcut_do = 0.0 };
    gdft_dlpno_stats st_ex = { 0 }, st_ti = { 0 };
    CHECK(gdft_cc_dlpno_run(&wfn, &job, &mol, 1, &opt_ex, &e_dlpno_ex, &st_ex) == 0);
    CHECK(gdft_cc_dlpno_run(&wfn, &job, &mol, 1, NULL, &e_dlpno_tight, &st_ti) == 0);
    printf("[F02a] UHF DLPNO-CCSD(T1) H2O+/sto-3g: exact=%.8f tight=%.8f (dE=%.2e Ha, E_T1=%.8f, str=%lld/%lld, pno=%.1f, epno=%.2e, ewk=%.2e)\n",
        e_dlpno_ex, e_dlpno_tight, fabs(e_dlpno_tight - e_dlpno_ex), st_ti.e_t0,
        (long long)st_ti.n_pairs_strong, (long long)st_ti.n_pairs_total, st_ti.avg_pno, st_ti.e_pno_corr, st_ti.e_mp2_weak);
    CHECK(fabs(e_dlpno_tight - e_dlpno_ex) < 1e-5);
    CHECK(e_dlpno_tight < 0.0);
    teardown_scf(&job, &mol, &wfn, f);
}

/* F02b: CC(P;Q), IP/EA/SF-EOM-CCSD, and GFCCSD */
static void t_f02_ccpq_eom_gf(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    double e_ccsdt = 0.0;
    CHECK(gdft_cc_run(&wfn, &job, &mol, 1, &e_ccsdt) == 0);
    gdft_ccpq_res pq = { 0 };
    CHECK(gdft_ccpq_run(&wfn, &job, &mol, 1e-3, &pq) == 0);
    printf("[F02b] CC(P;Q) H2O/sto-3g: CCSD(T)=%.8f CC(P;Q)=%.8f (dE=%.2e Ha, nP=%lld, nQ=%lld)\n",
        e_ccsdt, pq.e_ccpq, fabs(pq.e_ccpq - e_ccsdt), (long long)pq.n_p_triples, (long long)pq.n_q_triples);
    CHECK(fabs(pq.e_ccpq - e_ccsdt) < 1e-5);
    CHECK(pq.n_p_triples + pq.n_q_triples > 0);

    double ip_ev[2] = { 0 }, ea_ev[2] = { 0 };
    CHECK(gdft_eom_ipeasf_run(&wfn, &job, &mol, GDFT_EOM_IP, 2, ip_ev, NULL) == 0);
    CHECK(gdft_eom_ipeasf_run(&wfn, &job, &mol, GDFT_EOM_EA, 2, ea_ev, NULL) == 0);
    const double ha_ev = 27.211386245988;
    printf("[F02b] IP-EOM=%.4f eV (Koopmans=%.4f eV), EA-EOM=%.4f eV\n",
        ip_ev[0] * ha_ev, -wfn.eps[mol.nocc - 1] * ha_ev, ea_ev[0] * ha_ev);
    CHECK(ip_ev[0] > 0.1 && ip_ev[0] < 1.0);
    CHECK(isfinite(ea_ev[0]));

    /* GFCCSD spectral function peaked at -IP_0 */
    double om[3] = { -ip_ev[0] - 0.15, -ip_ev[0], -ip_ev[0] + 0.15 };
    double spec[3] = { 0 };
    CHECK(gdft_gfccsd_run(&wfn, &job, &mol, 3, om, 0.02, spec, NULL, NULL) == 0);
    printf("[F02b] GFCCSD A(-IP-0.15)=%.3f A(-IP)=%.3f A(-IP+0.15)=%.3f\n", spec[0], spec[1], spec[2]);
    CHECK(spec[1] > spec[0] && spec[1] > spec[2] && spec[1] > 1.0);
    teardown_scf(&job, &mol, &wfn, f);

    /* SF-EOM-CCSD on triplet H2 (high-spin UHF mult=3) */
    CHECK(setup_scf("# uhf/sto-3g", "H 0 0 0\nH 0 0 1.4\n", 0, 3, 2, &job, &mol, &wfn, &f, &e_hf) == 0);
    double sf_ev[2] = { 0 };
    CHECK(gdft_eom_ipeasf_run(&wfn, &job, &mol, GDFT_EOM_SF, 2, sf_ev, NULL) == 0);
    printf("[F02b] SF-EOM-CCSD triplet H2 (1.4 A): dE0=%.6f Ha, dE1=%.6f Ha\n", sf_ev[0], sf_ev[1]);
    CHECK(isfinite(sf_ev[0]) && sf_ev[0] < 0.0); /* Singlet ground state lies below triplet */
    teardown_scf(&job, &mol, &wfn, f);
}

/* F03: Space-time O(N^3) dRPA, SOSEX, Goerling sigma-functional + exact analytic gradient vs central FD */
static void t_f03_rpa_and_grad(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_rpa_res r_drpa = { 0 }, r_sosex = { 0 }, r_sig = { 0 };
    double g_an[6] = { 0 }, g_sig[6] = { 0 };
    CHECK(gdft_rpa_run(&wfn, &job, &mol, GDFT_RPA_SOSEX, 24, &r_sosex) == 0);
    CHECK(gdft_rpa_grad(&wfn, &job, &mol, NULL, GDFT_RPA_DRPA, 24, &r_drpa, g_an) == 0);
    CHECK(gdft_rpa_grad(&wfn, &job, &mol, NULL, GDFT_RPA_SIGMA, 24, &r_sig, g_sig) == 0);
    CHECK(r_drpa.e_c_drpa < 0.0);
    CHECK(r_sosex.e_c_sosex > 0.0);
    CHECK(fabs(r_sig.e_c_sigma) < fabs(r_drpa.e_c_drpa));

    /* Central FD verification of analytic dRPA and sigma-functional gradients */
    const double dh = 1e-4;
    double g_fd_drpa = 0.0, g_fd_sig = 0.0;
    double ep_d = 0.0, em_d = 0.0, ep_s = 0.0, em_s = 0.0, ep_x = 0.0, em_x = 0.0;
    for (int sgn = 0; sgn < 2; sgn++) {
        char gstr[128];
        const double z1 = 0.74 + (sgn == 0 ? dh : -dh) / BOHR_ANG;
        snprintf(gstr, sizeof(gstr), "H 0.0 0.0 0.0\nH 0.0 0.0 %.12f\n", z1);
        gdft_job jt; gdft_mol mt; gdft_wfn wt; g16_func *ft = NULL;
        CHECK(setup_scf("# hf/sto-3g", gstr, 0, 1, 2, &jt, &mt, &wt, &ft, NULL) == 0);
        gdft_rpa_res rd = { 0 }, rs = { 0 };
        CHECK(gdft_rpa_run(&wt, &jt, &mt, GDFT_RPA_DRPA, 24, &rd) == 0);
        CHECK(gdft_rpa_run(&wt, &jt, &mt, GDFT_RPA_SIGMA, 24, &rs) == 0);
        if (sgn == 0) { ep_d = rd.e_tot; ep_s = rs.e_tot; ep_x = rd.e_exx; }
        else { em_d = rd.e_tot; em_s = rs.e_tot; em_x = rd.e_exx; }
        teardown_scf(&jt, &mt, &wt, ft);
    }
    g_fd_drpa = (ep_d - em_d) / (2.0 * dh);
    g_fd_sig = (ep_s - em_s) / (2.0 * dh);

    printf("[F03] dRPA H2: E_c=%.8f SOSEX=+%.8f sigma=%.8f | grad_drpa an=%.9f fd=%.9f (err=%.2e) | grad_sig err=%.2e\n",
        r_drpa.e_c_drpa, r_sosex.e_c_sosex, r_sig.e_c_sigma,
        g_an[5], g_fd_drpa, fabs(g_an[5] - g_fd_drpa), fabs(g_sig[5] - g_fd_sig));
    CHECK(fabs(g_an[5] - g_fd_drpa) < 1e-7);
    CHECK(fabs(g_sig[5] - g_fd_sig) < 1e-7);
    teardown_scf(&job, &mol, &wfn, f);
}

/* F04: MC-PDFT (tPBE / ftPBE) and XMS-CASPT2 + gradients */
static void t_f04_mcpdft_xmscaspt2(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    double e_cc = 0.0;
    CHECK(gdft_cc_run(&wfn, &job, &mol, 0, &e_cc) == 0);
    const double e_fci = e_hf + e_cc;

    gdft_mcpdft_res r_tpbe = { 0 }, r_ftpbe = { 0 };
    double g_pdft[6] = { 0 };
    CHECK(gdft_mcpdft_run(&wfn, &job, &mol, NULL, GDFT_PDFT_TPBE, 2, 2, &r_tpbe) == 0);
    CHECK(gdft_mcpdft_grad(&wfn, &job, &mol, NULL, GDFT_PDFT_FTPBE, 2, 2, &r_ftpbe, g_pdft) == 0);
    printf("[F04] MC-PDFT H2 CAS(2,2): CAS=%.8f FCI=%.8f (dE=%.2e) tPBE=%.8f ftPBE=%.8f grad_z=%.8f\n",
        r_tpbe.e_casscf, e_fci, fabs(r_tpbe.e_casscf - e_fci), r_tpbe.e_mcpdft, r_ftpbe.e_mcpdft, g_pdft[5]);
    CHECK(fabs(r_tpbe.e_casscf - e_fci) < 1e-6);
    CHECK(r_tpbe.e_ot < 0.0 && r_ftpbe.e_ot < 0.0);
    CHECK(fabs(g_pdft[2] + g_pdft[5]) < 1e-6);

    /* XMS-CASPT2 on H2O/sto-3g CAS(2,2) with 2 states */
    teardown_scf(&job, &mol, &wfn, f);
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    gdft_xmscaspt2_res xms = { 0 };
    CHECK(gdft_xmscaspt2_run(&wfn, &job, &mol, 2, 2, 2, 0.2, &xms) == 0);
    printf("[F04] XMS-CASPT2 H2O CAS(2,2): S0 CAS=%.8f XMS=%.8f | S1 CAS=%.8f XMS=%.8f\n",
        xms.e_casscf[0], xms.e_xms[0], xms.e_casscf[1], xms.e_xms[1]);
    CHECK(xms.nstates == 2);
    CHECK(xms.e_xms[0] < xms.e_casscf[0]);
    CHECK(xms.e_xms[1] > xms.e_xms[0]);
    teardown_scf(&job, &mol, &wfn, f);
}

/* F05: Local Hybrids (LH20t / wLH22t) in seminumerical COSX */
static void t_f05_local_hybrids(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, NULL) == 0);
    gdft_grid grid = { 0 };
    gdft_grid_init_job(&grid, &mol, &job, 1, 4);
    double *S = gdft_vec_ints(job.ci->ovlp, &mol, mol.env, 1, 4);
    gdft_cosx cx = { 0 };
    CHECK(gdft_cosx_init(&cx, job.bl, job.ci, &mol.xc_basis, &grid.xc_grid,
        mol.atm, mol.natm, mol.bas, mol.nbas, mol.env, mol.ao_offs, wfn.schwarz, S, 4, 1e-8) == 0);

    const int64_t nn = wfn.n * wfn.n;
    double *k_full = calloc((size_t)nn, sizeof(double));
    double *k_lh20 = calloc((size_t)nn, sizeof(double));
    double *k_wlh22 = calloc((size_t)nn, sizeof(double));
    CHECK(gdft_cosx_ex(&cx, job.bl, job.ci, &grid.xc_grid, mol.atm, mol.natm, mol.bas, mol.nbas,
        mol.env, mol.env_len, wfn.D_f, 4, k_full) == 0);
    double ex_full = 0.0, ex_lh20 = 0.0, cal_lh20 = 0.0, ex_wlh22 = 0.0, cal_wlh22 = 0.0;
    for (int64_t i = 0; i < nn; i++) ex_full -= 0.25 * wfn.D_f[i] * k_full[i];
    CHECK(gdft_cosx_lh_k(&cx, job.bl, job.ci, &mol.xc_basis, &grid.xc_grid, mol.atm, mol.natm, mol.bas, mol.nbas,
        mol.env, mol.env_len, wfn.D_f, GDFT_LH_LH20T, 4, k_lh20, &ex_lh20, &cal_lh20) == 0);
    CHECK(gdft_cosx_lh_k(&cx, job.bl, job.ci, &mol.xc_basis, &grid.xc_grid, mol.atm, mol.natm, mol.bas, mol.nbas,
        mol.env, mol.env_len, wfn.D_f, GDFT_LH_WLH22T, 4, k_wlh22, &ex_wlh22, &cal_wlh22) == 0);
    printf("[F05] COSX Local Hybrids H2O: Ex_HF=%.6f Ex_LH20t=%.6f (cal=%.5f) Ex_wLH22t=%.6f (cal=%.5f)\n",
        ex_full, ex_lh20, cal_lh20, ex_wlh22, cal_wlh22);
    CHECK(ex_lh20 < 0.0 && ex_lh20 > ex_full);
    CHECK(ex_wlh22 < 0.0 && ex_wlh22 > ex_full);
    CHECK(cal_lh20 > 0.0 && cal_wlh22 > 0.0);
    free(k_full); free(k_lh20); free(k_wlh22); free(S);
    gdft_cosx_free(&cx);
    gdft_grid_free(&grid);
    teardown_scf(&job, &mol, &wfn, f);
}

/* F06: Constrained DFT (CDFT) + Exact Analytic Gradient vs FD + NOCI Diabatic Coupling */
static void t_f06_cdft_noci(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    CHECK(setup_scf("# hf/sto-3g", LIH_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, NULL) == 0);
    const int frag_li[1] = { 0 };
    gdft_cdft_constraint con_a = { .natm_frag = 1, .frag_atoms = frag_li, .is_spin = 0, .target = 2.6 };
    gdft_cdft_constraint con_b = { .natm_frag = 1, .frag_atoms = frag_li, .is_spin = 0, .target = 3.2 };
    gdft_cdft_res ra = { 0 }, rb = { 0 };
    const int64_t nn = wfn.n * wfn.n;
    double *ca = calloc((size_t)nn, sizeof(double));
    double *cb = calloc((size_t)nn, sizeof(double));
    double g_an[6] = { 0 };
    CHECK(gdft_cdft_run(&job, &con_a, &ra, ca, NULL, g_an) == 0);
    CHECK(gdft_cdft_run(&job, &con_b, &rb, cb, NULL, NULL) == 0);

    /* Central FD verification of analytic CDFT gradient */
    const double dh = 1e-4;
    double ep = 0.0, em = 0.0;
    for (int sgn = 0; sgn < 2; sgn++) {
        char gstr[128];
        const double z1 = 1.60 + (sgn == 0 ? dh : -dh) / BOHR_ANG;
        snprintf(gstr, sizeof(gstr), "Li 0.0 0.0 0.0\nH 0.0 0.0 %.12f\n", z1);
        gdft_job jt; gdft_mol mt; gdft_wfn wt; g16_func *ft = NULL;
        CHECK(setup_scf("# hf/sto-3g", gstr, 0, 1, 2, &jt, &mt, &wt, &ft, NULL) == 0);
        gdft_cdft_res rt = { 0 };
        CHECK(gdft_cdft_run(&jt, &con_a, &rt, NULL, NULL, NULL) == 0);
        if (sgn == 0) ep = rt.e_cdft; else em = rt.e_cdft;
        teardown_scf(&jt, &mt, &wt, ft);
    }
    const double g_fd = (ep - em) / (2.0 * dh);
    gdft_noci_res noci = { 0 };
    CHECK(gdft_noci_coupling(&job, ca, cb, &noci) == 0);
    printf("[F06] CDFT LiH (N_Li=2.6): actual=%.10f lam=%.6f grad an=%.9f fd=%.9f (err=%.2e) | NOCI S_ab=%.4f V_ab=%.6f Ha\n",
        ra.actual_val, ra.lambda_opt, g_an[5], g_fd, fabs(g_an[5] - g_fd), noci.s_ab, noci.v_coupling);
    CHECK(fabs(ra.actual_val - 2.6) < 1e-9);
    CHECK(fabs(rb.actual_val - 3.2) < 1e-9);
    CHECK(fabs(g_an[5] - g_fd) < 1e-7);
    CHECK(fabs(noci.s_ab) > 0.0 && fabs(noci.s_ab) < 1.0);
    CHECK(noci.e_adiab[0] <= fmin(noci.h_aa, noci.h_bb) + 1e-9);
    free(ca); free(cb);
    teardown_scf(&job, &mol, &wfn, f);
}

/* F07 + F09: Molecular Mean-Field mmf-X2C + Gaunt/Breit 2e + OpenMP thread invariance */
static void t_f07_mmf_x2c_omp(void) {
    gdft_job job1, job4; gdft_mol m1, m4; gdft_wfn w1, w4; g16_func *f1 = NULL, *f4 = NULL;
    CHECK(setup_scf("# hf/sto-3g", HCL_GEOM, 0, 1, 1, &job1, &m1, &w1, &f1, NULL) == 0);
    CHECK(setup_scf("# hf/sto-3g", HCL_GEOM, 0, 1, 4, &job4, &m4, &w4, &f4, NULL) == 0);

    gdft_mmf_x2c_res r1 = { 0 }, r4 = { 0 }, r_breit = { 0 };
    CHECK(gdft_mmf_x2c_run(&job1, 1, 0, &r1, NULL, NULL) == 0);
    CHECK(gdft_mmf_x2c_run(&job4, 1, 0, &r4, NULL, NULL) == 0);
    CHECK(gdft_mmf_x2c_run(&job4, 1, 1, &r_breit, NULL, NULL) == 0);
    printf("[F07] mmf-X2C HCl: E_4c=%.8f E_mmf2c=%.8f (fold=%.2e) E_gaunt=%.6f E_breit=%.6f SO=%.2f cm^-1 (1v4=%.2e)\n",
        r4.e_4c_dhf, r4.e_mmf_2c, fabs(r4.e_mmf_2c - r4.e_4c_dhf),
        r4.e_gaunt, r_breit.e_breit, r4.so_split_cm, fabs(r4.e_mmf_2c - r1.e_mmf_2c));
    CHECK(fabs(r4.e_mmf_2c - r4.e_4c_dhf) < 1e-8);
    CHECK(fabs(r4.e_mmf_2c - r1.e_mmf_2c) < 1e-9);
    CHECK(fabs(r4.e_gaunt) > 1e-8);
    CHECK(fabs(r_breit.e_breit) > 1e-9);
    teardown_scf(&job1, &m1, &w1, f1);
    teardown_scf(&job4, &m4, &w4, f4);
}

/* F08: Polaritonic QED-HF (+ Analytic Gradient vs FD) & QED-CCSD-1 (lambda=0 limit & cavity Rabi splitting) */
static void t_f08_qed_scf_ccsd(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_cc = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_cc_run(&wfn, &job, &mol, 0, &e_cc) == 0);

    /* 1. Exact lambda=0 limit */
    gdft_qed_mode m0 = { .omega = 0.4, .lambda = { 0.0, 0.0, 0.0 } };
    gdft_qed_res r0 = { 0 }, rc0 = { 0 };
    CHECK(gdft_qed_scf_run(&job, 1, &m0, &r0, NULL) == 0);
    CHECK(gdft_qed_ccsd_run(&job, 1, &m0, &rc0) == 0);
    CHECK(fabs(r0.e_qed_hf - e_hf) < 1e-10);
    CHECK(fabs(rc0.e_qed_tot - (e_hf + e_cc)) < 1e-9);

    /* 2. Finite coupling lambda = (0, 0, 0.05) a.u. + analytic gradient vs central FD */
    gdft_qed_mode m1 = { .omega = 0.45, .lambda = { 0.0, 0.0, 0.05 } };
    gdft_qed_res r1 = { 0 }, rc1 = { 0 };
    double g_an[9] = { 0 };
    CHECK(gdft_qed_scf_run(&job, 1, &m1, &r1, g_an) == 0);
    CHECK(gdft_qed_ccsd_run(&job, 1, &m1, &rc1) == 0);

    const double dh = 1e-4;
    double ep = 0.0, em = 0.0;
    for (int sgn = 0; sgn < 2; sgn++) {
        char gstr[256];
        const double z0 = (sgn == 0 ? dh : -dh) / BOHR_ANG;
        snprintf(gstr, sizeof(gstr), "O 0.0 0.0 %.12f\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n", z0);
        gdft_job jt; gdft_mol mt; gdft_wfn wt; g16_func *ft = NULL;
        CHECK(setup_scf("# hf/sto-3g", gstr, 0, 1, 2, &jt, &mt, &wt, &ft, NULL) == 0);
        gdft_qed_res rt = { 0 };
        CHECK(gdft_qed_scf_run(&jt, 1, &m1, &rt, NULL) == 0);
        if (sgn == 0) ep = rt.e_qed_hf; else em = rt.e_qed_hf;
        teardown_scf(&jt, &mt, &wt, ft);
    }
    const double g_fd = (ep - em) / (2.0 * dh);
    printf("[F08] QED H2O (lam=0.05): E_dse=%.6f QED-CCSD=%.8f Rabi=%.4f eV | grad_Oz an=%.9f fd=%.9f (err=%.2e)\n",
        r1.e_dse, rc1.e_qed_tot, rc1.rabi_split_ev, g_an[2], g_fd, fabs(g_an[2] - g_fd));
    CHECK(r1.e_dse > 0.0);
    CHECK(rc1.rabi_split_ev > 0.0);
    CHECK(fabs(g_an[2] - g_fd) < 1e-7);
    teardown_scf(&job, &mol, &wfn, f);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_f01_afqmc),
        GDFT_TEST_CASE(t_f02_uhf_dlpno_t1),
        GDFT_TEST_CASE(t_f02_ccpq_eom_gf),
        GDFT_TEST_CASE(t_f03_rpa_and_grad),
        GDFT_TEST_CASE(t_f04_mcpdft_xmscaspt2),
        GDFT_TEST_CASE(t_f05_local_hybrids),
        GDFT_TEST_CASE(t_f06_cdft_noci),
        GDFT_TEST_CASE(t_f07_mmf_x2c_omp),
        GDFT_TEST_CASE(t_f08_qed_scf_ccsd));
}
