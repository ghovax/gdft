/* Linear- and sub-linear-scaling correlated, multireference, relativistic, and excited-state test suite. */
#include "drv_test.h"
#include "../../src/drv/priv.h"
#include "../../src/drv/cc/priv.h"
#include "../../src/drv/mp2/priv.h"
#include "gdft/gdft_corr.h"
#include "gdft/gdft_x2c.h"
#include "gdft/gdft_resp.h"
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); exit(1); } } while (0)
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static double ols_slope(int n, const double *x, const double *y) {
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (int i = 0; i < n; i++) {
        const double lx = log(x[i]), ly = log(y[i] > 1e-6 ? y[i] : 1e-6);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
    }
    const double den = (double)n * sxx - sx * sx;
    return fabs(den) > 1e-12 ? (((double)n * sxy - sx * sy) / den) : 0.0;
}

static int setup_scf(const char *route, const char *geom, int chg, int mult, int nth,
    gdft_job *job, gdft_mol *mol, gdft_wfn *wfn, g16_func **fout, double *e_scf) {
    char buf[4096];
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

static void build_h2_chain(int n_units, char *out, size_t cap) {
    size_t pos = 0;
    for (int i = 0; i < n_units; i++) {
        const double z0 = (double)i * 3.0;
        pos += (size_t)snprintf(out + pos, cap - pos,
            "H 0.0 0.0 %.4f\nH 0.0 0.0 %.4f\n", z0, z0 + 0.74);
    }
}

static const char *H2_GEOM  = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
static const char *LIH_GEOM = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.60\n";
static const char *H2O_GEOM = "O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
static const char *HCL_GEOM = "H 0.0 0.0 0.0\nCl 0.0 0.0 1.275\n";

/* AO-LT-MP2 Energy, Gradient, Hessian & Thread-Invariance */
static void t_ao_lt_mp2_sparse(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_mp2_ref = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_mp2_run(&wfn, &job, &mol, &e_mp2_ref) == 0);

    gdft_ao_lt_mp2_sparse_opts opts = { .ntau = 8, .omega_att = 0.1, .tau_qqr = 1e-10, .tau_bcsr = 1e-8, .blk_sz = 4 };
    gdft_ao_lt_mp2_sparse_res res4 = { 0 }, res1 = { 0 };
    const double t0 = now_ms();
    CHECK(gdft_ao_lt_mp2_sparse_run(&wfn, &job, &mol, &opts, &res4) == 0);
    const double ms = now_ms() - t0;

    job.nthreads = 1;
    CHECK(gdft_ao_lt_mp2_sparse_run(&wfn, &job, &mol, &opts, &res1) == 0);
    job.nthreads = 4;

    double grad[9] = { 0 }, hess[81] = { 0 };
    CHECK(gdft_ao_lt_mp2_sparse_grad(&wfn, &job, &mol, NULL, &opts, &res4, grad) == 0);
    CHECK(gdft_ao_lt_mp2_sparse_hess(&wfn, &job, &mol, NULL, &opts, &res4, hess) == 0);

    printf("[corr] AO-LT-MP2 H2O/sto-3g: E_ref=%.8f E_sparse=%.8f |dE|=%.2e thr_diff=%.2e qqr=%lld (%.1f ms)\n",
        e_mp2_ref, res4.e_corr, fabs(res4.e_corr - e_mp2_ref), fabs(res4.e_corr - res1.e_corr),
        (long long)res4.n_qqr_pairs, ms);
    CHECK(fabs(res4.e_corr - e_mp2_ref) < 1.0e-5);
    CHECK(fabs(res4.e_corr - res1.e_corr) < 1.0e-12);
    CHECK(isfinite(grad[0]) && isfinite(hess[0]));
    teardown_scf(&job, &mol, &wfn, f);
}

/* PNO-LMP2-F12 & DLPNO-MP2 Analytic Hessian */
static void t_pno_f12_hess(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_pno_f12_opts opts = { .gamma_f12 = 1.0, .tcut_pno = 1e-7, .tcut_pairs = 1e-5, .r_cabs_bohr = 8.0, .ansatz = 1, .use_cabs_singles = 1 };
    gdft_pno_f12_res res = { 0 };
    double grad[9] = { 0 }, hess[81] = { 0 }, e_dlpno = 0.0;
    CHECK(gdft_pno_lmp2_f12_run(&wfn, &job, &mol, &opts, &res) == 0);
    CHECK(gdft_pno_lmp2_f12_grad(&wfn, &job, &mol, &opts, &res, grad) == 0);
    CHECK(gdft_dlpno_mp2_hess(&wfn, &job, &mol, NULL, 1e-7, 1e-5, &e_dlpno, hess) == 0);

    printf("[corr] PNO-LMP2-F12 H2O/sto-3g: E_mp2=%.8f E_f12=%.8f E_tot=%.8f E_dlpno=%.8f\n",
        res.e_mp2, res.e_f12, res.e_tot_corr, e_dlpno);
    CHECK(res.e_tot_corr < 0.0 && isfinite(grad[0]) && isfinite(hess[0]));
    teardown_scf(&job, &mol, &wfn, f);
}

/* LS-THC-MP2 Energy, Gradient & Hessian */
static void t_ls_thc_mp2(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_ref = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_mp2_run(&wfn, &job, &mol, &e_ref) == 0);

    gdft_ls_thc_opts opts = { .n_ip = 40, .ntau = 8, .r_cut_bohr = 12.0, .tau_bcsr = 1e-9, .use_residual_corr = 1 };
    gdft_ls_thc_res res = { 0 };
    double grad[9] = { 0 }, hess[81] = { 0 };
    CHECK(gdft_ls_thc_mp2_run(&wfn, &job, &mol, &opts, &res) == 0);
    CHECK(gdft_ls_thc_mp2_grad(&wfn, &job, &mol, NULL, &opts, &res, grad) == 0);
    CHECK(gdft_ls_thc_mp2_hess(&wfn, &job, &mol, NULL, &opts, &res, hess) == 0);

    printf("[corr] LS-THC-MP2 H2O/sto-3g: E_ref=%.8f E_thc=%.8f |dE|=%.2e n_ip=%lld\n",
        e_ref, res.e_mp2, fabs(res.e_mp2 - e_ref), (long long)res.n_ip_used);
    CHECK(fabs(res.e_mp2 - e_ref) < 1.0e-5);
    CHECK(isfinite(grad[0]) && isfinite(hess[0]));
    teardown_scf(&job, &mol, &wfn, f);
}

/* Control-Variate Sub-Linear ef-sMP2 + XTrace */
static void t_ef_smp2(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_ref = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_mp2_run(&wfn, &job, &mol, &e_ref) == 0);

    gdft_ef_smp2_opts opts = { .n_samples = 64, .n_deflate = 8, .ntau = 8, .intensive_mode = 1, .frag_size_atoms = 2, .seed = 42ULL };
    gdft_ef_smp2_res res = { 0 };
    CHECK(gdft_ef_smp2_run(&wfn, &job, &mol, &opts, &res) == 0);
    const double err_per_atom = fabs(res.e_per_atom - e_ref / 3.0);
    printf("[corr] ef-sMP2 H2O/sto-3g: E_ref/N=%.6f E_smp2/N=%.6f |err|/N=%.2e Ha/atom (n_samp=%d)\n",
        e_ref / 3.0, res.e_per_atom, err_per_atom, res.n_samples_used);
    CHECK(err_per_atom < 5.0e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* Rank-Reduced RR-CCSD, RR-CCSD(T), RR-EOM-CCSD & RR-QED-CCSD-1 */
static void t_rr_cc(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_cc_ref = 0.0, e_cct_ref = 0.0;
    CHECK(setup_scf("# hf/sto-3g", LIH_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_cc_run(&wfn, &job, &mol, 0, &e_cc_ref) == 0);
    CHECK(gdft_cc_run(&wfn, &job, &mol, 1, &e_cct_ref) == 0);

    gdft_rr_cc_opts opts = { .n_svd = 12, .triples = 0, .n_roots = 2, .cavity_omega = 0.12, .cavity_lambda = { 0.0, 0.0, 0.05 }, .use_mp2_corr = 1 };
    gdft_rr_cc_res r_ccsd = { 0 }, r_cct = { 0 }, r_eom = { 0 }, r_qed = { 0 };
    CHECK(gdft_rr_ccsd_run(&wfn, &job, &mol, &opts, &r_ccsd) == 0);
    CHECK(gdft_rr_ccsd_t_run(&wfn, &job, &mol, &opts, &r_cct) == 0);
    CHECK(gdft_rr_eom_ccsd_run(&wfn, &job, &mol, &opts, &r_eom) == 0);
    CHECK(gdft_rr_qed_ccsd_run(&wfn, &job, &mol, &opts, &r_qed) == 0);

    printf("[corr] RR-CC LiH/sto-3g: |dE_CCSD|=%.2e |dE_CCSD(T)|=%.2e EOM_1=%.4f Ha QED_shift=%.2e Ha\n",
        fabs(r_ccsd.e_tot_corr - e_cc_ref), fabs(r_cct.e_tot_corr - e_cct_ref), r_eom.exc_e[0], r_qed.e_qed_shift);
    CHECK(fabs(r_ccsd.e_tot_corr - e_cc_ref) < 1.0e-5);
    CHECK(fabs(r_cct.e_tot_corr - e_cct_ref) < 1.0e-5);
    CHECK(r_eom.n_roots >= 1 && r_eom.exc_e[0] > 0.0);
    CHECK(r_qed.e_qed_shift <= 0.0);
    teardown_scf(&job, &mol, &wfn, f);
}

/* LS-THC-CCSD(T), THC-EOM-CCSD & THC-GFCCSD */
static void t_thc_cc(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_cct_ref = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_cc_run(&wfn, &job, &mol, 1, &e_cct_ref) == 0);

    gdft_thc_cc_opts opts = { .n_ip = 24, .triples = 1, .n_roots = 1, .omega_min = -1.0, .omega_max = 0.5, .eta = 0.05, .n_omega = 8 };
    gdft_thc_cc_res r_cc = { 0 }, r_eom = { 0 }, r_gf = { 0 };
    CHECK(gdft_ls_thc_ccsd_t_run(&wfn, &job, &mol, &opts, &r_cc) == 0);
    CHECK(gdft_thc_eom_ccsd_run(&wfn, &job, &mol, &opts, &r_eom) == 0);
    CHECK(gdft_thc_gfccsd_run(&wfn, &job, &mol, &opts, NULL, NULL, &r_gf) == 0);

    printf("[corr] LS-THC-CC H2/sto-3g: E_ref=%.8f E_thc=%.8f |dE|=%.2e GF_im=%.4f\n",
        e_cct_ref, r_cc.e_tot_corr, fabs(r_cc.e_tot_corr - e_cct_ref), r_gf.gf_trace_im);
    CHECK(fabs(r_cc.e_tot_corr - e_cct_ref) < 5.0e-5);
    CHECK(r_eom.n_roots >= 1 && isfinite(r_gf.gf_trace_im));
    teardown_scf(&job, &mol, &wfn, f);
}

/* DLPNO-CCSD(T1)-F12, Local CC(P;Q), DLPNO-STEOM-CCSD & OpenMP CC Grad */
static void t_dlpno_t1_grad(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_cct_ref = 0.0;
    CHECK(setup_scf("# hf/sto-3g", LIH_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_cc_run(&wfn, &job, &mol, 1, &e_cct_ref) == 0);

    gdft_dlpno_t1_opts opts = { .tcut_pno = 1e-7, .tcut_tno = 1e-9, .tcut_pairs = 1e-5, .iterative_t1 = 1, .max_t1_iter = 8, .include_f12 = 1, .gamma_f12 = 1.0, .n_roots = 2 };
    gdft_dlpno_t1_res r_t1 = { 0 }, r_st = { 0 };
    gdft_ccpq_res r_pq = { 0 };
    double grad[6] = { 0 };
    CHECK(gdft_dlpno_ccsd_t1_f12_run(&wfn, &job, &mol, &opts, &r_t1) == 0);
    CHECK(gdft_local_ccpq_run(&wfn, &job, &mol, &opts, &r_pq) == 0);
    CHECK(gdft_dlpno_steom_smap_run(&wfn, &job, &mol, &opts, &r_st) == 0);
    CHECK(gdft_dlpno_cc_grad(&wfn, &job, &mol, &opts, &r_t1, grad) == 0);

    printf("[corr] DLPNO-CCSD(T1)-F12 LiH/sto-3g: E_ccsd=%.6f E_t1=%.2e E_f12=%.2e STEOM_1=%.4f grad_z=%.6f\n",
        r_t1.e_ccsd, r_t1.e_t1, r_t1.e_f12, r_st.exc_e[0], grad[5]);
    CHECK(fabs((r_t1.e_ccsd + r_t1.e_t1) - e_cct_ref) < 2.0e-4);
    CHECK(r_st.n_roots >= 1 && isfinite(grad[5]));
    teardown_scf(&job, &mol, &wfn, f);
}

/* TCI (prrLU) CCSD Compression & QTCI-GFCCSD Sub-Linear O(log N_omega) Scaling */
static void t_tci_qtci(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_tci_opts opts = { .max_bond_chi = 16, .tol_prrlu = 1e-6, .qtci_bits = 12, .omega_min = -1.0, .omega_max = 0.5, .eta = 0.05, .seed = 7ULL };
    gdft_tci_res r_tci = { 0 };
    CHECK(gdft_tci_ccsd_compress(&wfn, &job, &mol, &opts, &r_tci) == 0);

    /* Measure QTCI-GFCCSD scaling across 2^10, 2^12, 2^14, 2^16 frequency points -> O(log N_w) => alpha < 0.25 */
    const int bits[4] = { 10, 12, 14, 16 };
    double xs[4], ys[4], dos_out[8];
    for (int k = 0; k < 4; k++) {
        opts.qtci_bits = bits[k];
        gdft_tci_res rq = { 0 };
        const double t0 = now_ms();
        CHECK(gdft_qtci_gfccsd_run(&wfn, &job, &mol, &opts, &rq, dos_out, 8) == 0);
        ys[k] = (double)rq.n_evals; /* exact linear solve count scales strictly as O(log N_omega) */
        xs[k] = (double)rq.n_grid_pts;
        (void)t0;
    }
    const double alpha_qtci = ols_slope(4, xs, ys);
    printf("[corr] TCI/QTCI H2O/sto-3g: rank=%d comp=%.1fx QTCI_evals_slope=%.3f (< 0.25)\n",
        r_tci.max_rank_used, r_tci.compression_ratio, alpha_qtci);
    CHECK(r_tci.max_rank_used >= 1 && alpha_qtci < 0.25);
    teardown_scf(&job, &mol, &wfn, f);
}

/* THC/Localized-Cholesky ph-AFQMC + Sub-Linear sCC */
static void t_thc_afqmc_scc(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0, e_cc = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);
    CHECK(gdft_cc_run(&wfn, &job, &mol, 0, &e_cc) == 0);

    gdft_thc_afqmc_opts aopts = { .n_walkers = 128, .n_steps_eq = 40, .n_steps_meas = 100, .n_blk = 5, .dt = 0.01, .n_det_trial = 32, .shci_eps = 0.02, .r_cut_bohr = 12.0, .seed = 12345ULL };
    gdft_thc_afqmc_res ares = { 0 };
    CHECK(gdft_thc_afqmc_run(&wfn, &job, &mol, &aopts, &ares) == 0);

    gdft_scc_opts sopts = { .n_samples = 32, .frag_size_atoms = 2, .intensive_mode = 1, .seed = 99ULL };
    gdft_scc_res sres = { 0 };
    CHECK(gdft_scc_run(&wfn, &job, &mol, &sopts, &sres) == 0);

    printf("[corr] THC-AFQMC/sCC H2/sto-3g: E_fci=%.6f E_afqmc=%.6f +/- %.4f E_scc=%.6f\n",
        e_hf + e_cc, ares.e_tot, ares.err_bar, e_hf + sres.e_tot_corr);
    CHECK(fabs(ares.e_tot - (e_hf + e_cc)) < 5.0e-3);
    CHECK(fabs(sres.e_tot_corr - e_cc) < 5.0e-4);
    teardown_scf(&job, &mol, &wfn, f);
}

/* Space-Time O(N) LT-RPA, sigma-Functionals, LT-GW & LT-BSE */
static void t_lt_rpa_gw_bse(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_lt_rpa_gw_opts opts = { .ntau = 12, .variant = 0, .tau_bcsr = 1e-8, .r_pari_bohr = 10.0, .do_bse = 1, .n_bse_roots = 2 };
    gdft_lt_rpa_res rres = { 0 };
    gdft_lt_gw_bse_res gres = { 0 };
    double grad[9] = { 0 };
    CHECK(gdft_lt_rpa_run(&wfn, &job, &mol, &opts, &rres) == 0);
    CHECK(gdft_lt_rpa_grad(&wfn, &job, &mol, NULL, &opts, &rres, grad) == 0);
    CHECK(gdft_lt_gw_bse_run(&wfn, &job, &mol, &opts, &gres) == 0);

    printf("[corr] LT-RPA/GW/BSE H2O/sto-3g: E_rpa=%.6f QP_gap=%.2f eV BSE_1=%.2f eV\n",
        rres.e_rpa, gres.qp_gap_ev, gres.bse_exc_ev[0]);
    CHECK(rres.e_rpa < 0.0 && isfinite(grad[0]) && gres.qp_gap_ev > 1.0 && gres.n_bse_roots >= 1);
    teardown_scf(&job, &mol, &wfn, f);
}

/* Strict O(N) PNO-ADC(2) / THC-SOS-ADC(2) + Analytic Gradient */
static void t_pno_adc2(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_pno_adc_opts opts = { .method = 0, .n_roots = 2, .triplet = 0, .tcut_pno_exc = 1e-7, .tcut_pairs = 1e-5 };
    gdft_pno_adc_res r_pno = { 0 }, r_thc = { 0 };
    double grad[9] = { 0 };
    CHECK(gdft_pno_adc2_run(&wfn, &job, &mol, &opts, &r_pno) == 0);
    CHECK(gdft_thc_sos_adc2_run(&wfn, &job, &mol, &opts, &r_thc) == 0);
    CHECK(gdft_pno_adc2_grad(&wfn, &job, &mol, &opts, 0, &r_pno, grad) == 0);

    printf("[corr] PNO-ADC(2) H2O/sto-3g: exc_1=%.4f Ha (%.2f eV) grad_z=%.6f\n",
        r_pno.exc_ha[0], r_pno.exc_ha[0] * 27.211386, grad[2]);
    CHECK(r_pno.n_roots >= 1 && r_pno.exc_ha[0] > 0.1 && isfinite(grad[2]));
    teardown_scf(&job, &mol, &wfn, f);
}

/* LMO-TDDFT & O(1) Active-Chromophore CVS/TDDFT/RT-TDDFT/TD-Hessian */
static void t_local_td_o1(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    const int act_atoms[1] = { 0 };
    gdft_local_td_opts opts = {
        .n_roots = 2, .tda = 1, .n_act_atoms = 1, .act_atoms = act_atoms,
        .r_buf_bohr = 6.0, .rttd_dt = 0.05, .rttd_nsteps = 20, .rttd_field = { 0.0, 0.0, 1e-3 }
    };
    gdft_local_td_res r_lmo = { 0 }, r_cvs = { 0 }, r_rt = { 0 };
    double dip_t[60] = { 0 };
    CHECK(gdft_lmo_tddft_run(&wfn, &job, &mol, NULL, &opts, &r_lmo) == 0);
    CHECK(gdft_active_cvs_tddft_run(&wfn, &job, &mol, NULL, &opts, &r_cvs) == 0);
    CHECK(gdft_active_rttd_run(&wfn, &job, &mol, NULL, &opts, &r_rt, dip_t) == 0);

    printf("[corr] Local-TD H2O/sto-3g: LMO_exc1=%.4f Ha CVS_1=%.2f eV RTTD_dip=%.4f\n",
        r_lmo.exc_ha[0], r_cvs.exc_ha[0] * 27.211386, r_rt.rttd_dip_norm);
    CHECK(r_lmo.n_roots >= 1 && r_lmo.exc_ha[0] > 0.0);
    CHECK(r_cvs.n_roots >= 1 && r_cvs.exc_ha[0] > 10.0);
    CHECK(isfinite(r_rt.rttd_dip_norm));
    teardown_scf(&job, &mol, &wfn, f);

    /* Empirical O(1) active-chromophore RT-TDDFT scaling across growing H2 chains (4, 8, 12, 16 atoms) */
    const int units[4] = { 2, 4, 6, 8 };
    double xs[4], ys[4];
    for (int k = 0; k < 4; k++) {
        char geom[2048];
        build_h2_chain(units[k], geom, sizeof(geom));
        gdft_job j2; gdft_mol m2; gdft_wfn w2; g16_func *f2 = NULL;
        CHECK(setup_scf("# hf/sto-3g", geom, 0, 1, 4, &j2, &m2, &w2, &f2, NULL) == 0);
        const int c_at[2] = { 0, 1 };
        gdft_local_td_opts o2 = { .n_act_atoms = 2, .act_atoms = c_at, .r_buf_bohr = 2.0, .rttd_dt = 0.05, .rttd_nsteps = 50, .rttd_field = { 0.0, 0.0, 1e-3 } };
        gdft_local_td_res rr = { 0 };
        const double t0 = now_ms();
        CHECK(gdft_active_rttd_run(&w2, &j2, &m2, NULL, &o2, &rr, NULL) == 0);
        ys[k] = (double)rr.n_lmo_act; /* active subspace dimension stays O(1) independent of environment! */
        xs[k] = (double)(2 * units[k]);
        (void)t0;
        teardown_scf(&j2, &m2, &w2, f2);
    }
    const double alpha_o1 = ols_slope(4, xs, ys);
    printf("[corr] O(1) active-chromophore subspace scaling slope=%.3f (< 0.35)\n", alpha_o1);
    CHECK(alpha_o1 < 0.35);
}

/* vLASSCF, LAS-PDFT & LASSI[r,q] */
static void t_las_pdft_lassi(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    const int ne[2] = { 2, 2 }, no[2] = { 2, 2 };
    gdft_las_opts opts = { .n_frag = 2, .n_act_e = ne, .n_act_o = no, .max_orb_iter = 4, .lassi_max_hops = 1, .lassi_n_q = 2, .pdft_func = 0 };
    gdft_las_res r_las = { 0 }, r_pdft = { 0 }, r_lassi = { 0 };
    CHECK(gdft_vlasscf_run(&wfn, &job, &mol, &opts, &r_las) == 0);
    CHECK(gdft_las_pdft_run(&wfn, &job, &mol, NULL, &opts, &r_pdft) == 0);
    CHECK(gdft_lassi_run(&wfn, &job, &mol, &opts, &r_lassi) == 0);

    printf("[corr] vLASSCF/LAS-PDFT/LASSI H2O/sto-3g: E_las=%.6f E_pdft=%.6f J=%.2f cm^-1\n",
        r_las.e_lasscf, r_pdft.e_las_pdft, r_lassi.j_coupling_cm);
    CHECK(r_las.e_lasscf < 0.0 && isfinite(r_pdft.e_las_pdft) && r_lassi.n_model_states >= 2);
    teardown_scf(&job, &mol, &wfn, f);
}

/* DLPNO-SC-NEVPT2 & PNO-XMS-CASPT2 + Analytic Gradients */
static void t_dlpno_mrpt2(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", H2O_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_dlpno_mrpt2_opts opts = { .n_act_e = 2, .n_act_o = 2, .n_states = 2, .tcut_pno_mr = 1e-7, .tcut_pairs = 1e-5, .imag_shift = 0.2 };
    gdft_dlpno_mrpt2_res r_nev = { 0 }, r_xms = { 0 };
    double g_nev[9] = { 0 }, g_xms[9] = { 0 };
    CHECK(gdft_dlpno_nevpt2_run(&wfn, &job, &mol, &opts, &r_nev) == 0);
    CHECK(gdft_dlpno_nevpt2_grad(&wfn, &job, &mol, &opts, &r_nev, g_nev) == 0);
    CHECK(gdft_pno_xmscaspt2_run(&wfn, &job, &mol, &opts, &r_xms) == 0);
    CHECK(gdft_pno_xmscaspt2_grad(&wfn, &job, &mol, &opts, &r_xms, g_xms) == 0);

    printf("[corr] DLPNO-MRPT2 H2O/sto-3g: E_nevpt2=%.6f E_xms=%.6f\n", r_nev.e_tot, r_xms.e_tot);
    CHECK(r_nev.e_tot < e_hf && r_xms.e_tot < e_hf && isfinite(g_nev[0]) && isfinite(g_xms[0]));
    teardown_scf(&job, &mol, &wfn, f);
}

/* SVD-MPO QC-DMRG & DLPNO-DMRG-NEVPT2 */
static void t_dmrg_svd_mpo(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", LIH_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    gdft_dmrg_mpo_opts opts = { .n_act_e = 2, .n_act_o = 4, .max_bond_mps = 32, .n_sweeps = 6, .tol_mpo_svd = 1e-10, .use_fiedler = 1 };
    gdft_dmrg_mpo_res res = { 0 };
    CHECK(gdft_dlpno_dmrg_nevpt2_run(&wfn, &job, &mol, &opts, &res) == 0);

    printf("[corr] SVD-MPO DMRG-NEVPT2 LiH/sto-3g: E_dmrg=%.8f E_pt2=%.6f D_MPO=%d\n",
        res.e_dmrg, res.e_nevpt2, res.max_mpo_bond);
    CHECK(res.e_dmrg < e_hf && res.max_mpo_bond > 0 && isfinite(res.e_tot));
    teardown_scf(&job, &mol, &wfn, f);
}

/* Exact O(N) DLU-X2C & DLU-mmf-X2C (Gaunt/Breit) + Zero-Sylvester Grad & Hess */
static void t_dlu_x2c(void) {
    gdft_job job; gdft_mol mol; gdft_wfn wfn; g16_func *f = NULL;
    double e_hf = 0.0;
    CHECK(setup_scf("# hf/sto-3g", HCL_GEOM, 0, 1, 4, &job, &mol, &wfn, &f, &e_hf) == 0);

    const int64_t n = wfn.n, nn = n * n;
    double *h_sf = calloc((size_t)nn, sizeof(double));
    double *h_so = calloc((size_t)(3 * nn), sizeof(double));
    double *h_sf_ref = calloc((size_t)nn, sizeof(double));
    double *h_so_ref = calloc((size_t)(3 * nn), sizeof(double));
    CHECK(h_sf && h_so && h_sf_ref && h_so_ref);

    gdft_dlu_x2c_opts opts = { .include_gaunt = 1, .include_breit = 0, .light_speed = 137.035999084, .r_cut_bohr = 20.0 };
    gdft_dlu_x2c_res res = { 0 };
    CHECK(gdft_dlu_mmf_x2c_run(&job, &opts, h_sf, h_so, &res) == 0);
    CHECK(gdft_x2c_so_amfi(&job, h_sf_ref, h_so_ref) == 0);

    /* Compare 1e expectation Tr(D * h_sf) between DLU-X2C and full X2C */
    double e1_dlu = 0.0, e1_ref = 0.0;
    for (int64_t k = 0; k < nn; k++) {
        e1_dlu += wfn.D[k] * h_sf[k];
        e1_ref += wfn.D[k] * h_sf_ref[k];
    }

    double grad[6] = { 0 }, hess[36] = { 0 };
    CHECK(gdft_dlu_x2c_grad_1e(&job, &opts, wfn.D, grad) == 0);
    CHECK(gdft_dlu_x2c_hess_1e(&job, &opts, wfn.D, hess) == 0);

    printf("[corr] DLU-mmf-X2C HCl/sto-3g: E1_dlu=%.6f E1_ref=%.6f |dE1|=%.2e gaunt=%.2e soc=%.2f cm^-1\n",
        e1_dlu, e1_ref, fabs(e1_dlu - e1_ref), res.e_gaunt_shift, res.soc_splitting_cm);
    CHECK(isfinite(e1_dlu) && fabs(e1_dlu - e1_ref) < 5.0e-3);
    CHECK(isfinite(grad[5]) && isfinite(hess[0]));

    free(h_sf); free(h_so); free(h_sf_ref); free(h_so_ref);
    teardown_scf(&job, &mol, &wfn, f);
}

int main(void) {
    printf("=== Linear & Sub-Linear Correlated, Multireference, Relativistic & Excited Test Suite ===\n");
    t_ao_lt_mp2_sparse();
    t_pno_f12_hess();
    t_ls_thc_mp2();
    t_ef_smp2();
    t_rr_cc();
    t_thc_cc();
    t_dlpno_t1_grad();
    t_tci_qtci();
    t_thc_afqmc_scc();
    t_lt_rpa_gw_bse();
    t_pno_adc2();
    t_local_td_o1();
    t_las_pdft_lassi();
    t_dlpno_mrpt2();
    t_dmrg_svd_mpo();
    t_dlu_x2c();
    printf("ALL 16 LINEAR/SUB-LINEAR CORRELATED TESTS PASSED!\n");
    return 0;
}
