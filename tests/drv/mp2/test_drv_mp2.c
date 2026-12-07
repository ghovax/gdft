/* Analytic DF-MP2 gradient, frozen-core, and Hessian driver tests. */
#include "drv_test.h"
#include "../../../src/drv/mp2/priv.h"
#include "../../../include/gdft/gdft_corr.h"

static void check_mp2_grad_fd(g16_func *f, const char *route, const char *atoms, double tol, int nfrz) {
    char buf[1024];
    snprintf(buf, sizeof(buf), "#p %s\n\nmp2 grad test\n\n%s\n\n", route, atoms);
    const char *cur = buf;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    gdft_job job;
    g16_func *f_use = g16_func_open(strstr(route, "b2plyp") ? GJF_B2PLYP : GJF_HF);
    ASSERT_EQ(g16_job_init(&job, &in, f_use, 2, err, sizeof(err)), 0);
    if (nfrz > 0)
        job.nfrozen = nfrz;
    job.scf_err = 1e-7;
    const int nx = 3 * job.natm;
    double *grad = calloc((size_t)nx, sizeof(double));
    double *xyz = malloc((size_t)nx * sizeof(double));
    ASSERT_TRUE(grad && xyz);
    memcpy(xyz, job.xyz, (size_t)nx * sizeof(double));
    gdft_res res = { .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
    ASSERT_TRUE(!res.scf_unconv && isfinite(res.energy));
    const double h = 5e-3;
    double max_err = 0.0;
    for (int q = 0; q < nx; q++) {
        const double x0 = xyz[q];
        double ep = 0.0, em = 0.0;
        for (int dir = -1; dir <= 1; dir += 2) {
            xyz[q] = x0 + (double)dir * h;
            gdft_job dj = job;
            dj.xyz = xyz;
            gdft_res dr = { 0 };
            ASSERT_EQ(gdft_job_run(&dj, GDFT_SP, NULL, &dr), 0);
            if (dir > 0)
                ep = dr.energy;
            else
                em = dr.energy;
        }
        xyz[q] = x0;
        const double fd = (ep - em) / (2.0 * h);
        const double diff = fabs(grad[q] - fd);
        if (diff > max_err)
            max_err = diff;
    }
    printf("mp2_grad_fd %-22s nfrz=%d max_err=%.3e (tol=%.1e) g0=%.3e g2=%.3e\n", route, nfrz, max_err, tol, grad[0], grad[2]);
    ASSERT_TRUE(max_err < tol);
    if (f_use != f)
        g16_func_close(f_use);
    free(grad), free(xyz);
}

static void t_drv_mp2_grad(g16_func *f) {
    static const char H2O[] = "0 1\nO 0.0 0.0 0.12\nH 0.0 0.76 -0.47\nH 0.0 -0.76 -0.47";
    static const char H2OP[] = "1 2\nO 0.0 0.0 0.12\nH 0.0 0.76 -0.47\nH 0.0 -0.76 -0.47";
    check_mp2_grad_fd(f, "mp2/sto-3g", "0 1\nH 0 0 0\nH 0 0 0.74", 1e-4, 0);
    check_mp2_grad_fd(f, "mp2/6-31g", H2O, 5e-4, 0);
    check_mp2_grad_fd(f, "mp2/6-31g", H2O, 5e-4, 1);
    check_mp2_grad_fd(f, "ump2/6-31g", H2OP, 1e-3, 0);
    check_mp2_grad_fd(f, "ump2/6-31g", H2OP, 1e-3, 1);
    check_mp2_grad_fd(f, "b2plyp/6-31g", H2O, 5e-4, 0);
    check_mp2_grad_fd(f, "ub2plyp/6-31g", H2OP, 1e-3, 0);

    /* MP2 Hessian check on H2O/6-31G */
    static const char H2O_FREQ[] = "#p freq mp2/6-31g\n\nh2o freq\n\n0 1\n"
                                   "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
    const char *cur = H2O_FREQ;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *f_mp2 = g16_func_open(in.func);
    ASSERT_TRUE(f_mp2 != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f_mp2, 2, err, sizeof(err)), 0);
    double hess[9 * 9], dipd[3 * 9], grad[9];
    gdft_freq freq = { .hess = hess, .dipd = dipd };
    gdft_res res = { .freq = &freq, .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    double tr = 0.0;
    for (int i = 0; i < 9; i++)
        tr += hess[i * 9 + i];
    ASSERT_TRUE(isfinite(tr) && tr > 1.0);
    printf("mp2_hess h2o/6-31g trace=%.6f\n", tr);
    g16_func_close(f_mp2);

    /* MP2 geometry optimization check on H2O/STO-3G */
    static const char H2O_OPT[] = "#p opt mp2/sto-3g\n\nh2o opt\n\n0 1\n"
                                  "O 0.0 0.0 0.15\nH 0.0 0.80 -0.50\nH 0.0 -0.80 -0.50\n\n";
    cur = H2O_OPT;
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, err, sizeof(err)), 0);
    double xyz_opt[9];
    gdft_res res_opt = { .grad = grad };
    ASSERT_EQ(gdft_opt_run(&job, xyz_opt, NULL, NULL, &res_opt), 0);
    ASSERT_TRUE(isfinite(res_opt.energy) && res_opt.energy < -74.9);
    double gmax = 0.0;
    for (int i = 0; i < 9; i++) {
        double a = fabs(grad[i]);
        if (a > gmax)
            gmax = a;
    }
    ASSERT_TRUE(gmax < 1e-4);
    printf("mp2_opt h2o/sto-3g E=%.8f gmax=%.2e\n", res_opt.energy, gmax);
}

static double run_h2o_mp2_energy(const char *route) {
    char buf[512];
    snprintf(buf, sizeof(buf), "%s\n\nh2o\n\n0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n",
        route);
    const char *cur = buf;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(in.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
    gdft_res res = { 0 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &res), 0);
    double e = res.energy;
    g16_func_close(fn);
    return e;
}

/* Unit test: synthetic finite difference of the unrelaxed RMP2 1-PDM/2-PDM against the
 * batched analytic derivative. No SCF, so orbital-basis ambiguity cannot hide a term. */

static void t_drv_mp2_hess_fd(void) {
    /* Restricted MP2=FC and MP2=Full across C3v, Td, D2h, C2 */
    check_mp2_hess_vs_fd("mp2/sto-3g",
        "0 1\nN 0 0 0\nH 0 0.94 -0.33\nH 0.815 -0.47 -0.33\nH -0.815 -0.47 -0.33", 4, 0, 2e-3);
    check_mp2_hess_vs_fd("mp2/sto-3g",
        "0 1\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63", 5, 1, 2e-3);
    check_mp2_hess_vs_fd("mp2/sto-3g",
        "0 1\nC 0 0 -0.669\nC 0 0 0.669\nH 0.93 0 -1.24\nH -0.93 0 -1.24\nH 0.93 0 1.24\nH -0.93 0 1.24", 6, 0, 2e-3);
    check_mp2_hess_vs_fd("mp2/sto-3g",
        "0 1\nO 0.0 0.72 0.0\nO 0.0 -0.72 0.0\nH 0.85 0.90 0.45\nH -0.85 -0.90 0.45", 4, 0, 2e-3);
    /* Linear, charged (cation/anion), d-polarized, and LiH heteronuclear */
    check_mp2_hess_vs_fd("mp2/sto-3g",
        "0 1\nC 0 0 0\nO 0 0 1.16\nO 0 0 -1.16", 3, 0, 1.5e-2);
    check_mp2_hess_vs_fd("mp2/6-31g",
        "0 1\nC 0 0 -0.60\nC 0 0 0.60\nH 0 0 -1.66\nH 0 0 1.66", 4, 0, 2e-3);
    check_mp2_hess_vs_fd("mp2/6-31g",
        "1 1\nO 0 0 0.08\nH 0 0.94 -0.25\nH 0.81 -0.47 -0.25\nH -0.81 -0.47 -0.25", 4, 0, 2e-3);
    check_mp2_hess_vs_fd("mp2/6-31g",
        "-1 1\nO 0 0 0\nH 0 0 0.97", 2, 1, 2e-3);
    check_mp2_hess_vs_fd("mp2/6-31g(d)",
        "0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692", 3, 0, 2e-3);
    check_mp2_hess_vs_fd("mp2/6-31g",
        "0 1\nLi 0 0 0\nH 0 0 1.60", 2, 1, 2e-3);
    /* Unrestricted MP2 (doublet NH2, triplet O2) and Double-Hybrids (B2PLYP H2CO, UB2PLYP NH2) */
    check_mp2_hess_vs_fd("ump2/6-31g",
        "0 2\nN 0 0 0.14\nH 0 0.80 -0.45\nH 0 -0.80 -0.45", 3, 0, 3e-3);
    check_mp2_hess_vs_fd("ump2/6-31g",
        "0 3\nO 0 0 -0.61\nO 0 0 0.61", 2, 0, 1e-2);
    check_mp2_hess_vs_fd("ump2/6-31g",
        "0 3\nC 0 0 0.10\nH 0 0.99 -0.35\nH 0 -0.99 -0.35", 3, 0, 3e-3);
    check_mp2_hess_vs_fd("b2plyp/6-31g",
        "0 1\nC 0 0 0.0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58", 4, 0, 3e-3);
    check_mp2_hess_vs_fd("ub2plyp/6-31g",
        "0 2\nN 0 0 0.14\nH 0 0.80 -0.45\nH 0 -0.80 -0.45", 3, 0, 3e-3);
}

static void t_drv_mp2_fc(void) {
    const double fc = run_h2o_mp2_energy("#p mp2/cc-pvtz");
    const double fc_explicit = run_h2o_mp2_energy("#p mp2(fc)/cc-pvtz");
    const double full = run_h2o_mp2_energy("#p mp2(full)/cc-pvtz");
    ASSERT_TRUE(fabs(fc - fc_explicit) < 1e-9);
    ASSERT_TRUE(full < fc - 0.010);
    /* PySCF frozen-core total -76.31863; gdft's DF-MP2 is within 2e-3 */
    ASSERT_TRUE(fabs(fc - (-76.3186)) < 2e-3);
    printf("mp2_fc: default=%.8f fc=%.8f full=%.8f\n", fc, fc_explicit, full);
}

static void t_drv_mp2_ub2plyp_det(void) {
    /* Regression: doublet NH2 ub2plyp/6-31g displaced -0.005 bohr along N_x must converge
     * deterministically to the 2B1 ground state (~-55.7704 Ha) across thread counts. */
    const double dx_ang = -0.005 * 0.529177210903;
    char buf[512];
    snprintf(buf, sizeof(buf),
        "#p ub2plyp/6-31g\n\ntest\n\n0 2\nN %.10f 0 0.14\nH 0 0.80 -0.45\nH 0 -0.80 -0.45\n\n",
        dx_ang);
    double energies[3] = { 0 };
    const int thrs[3] = { 1, 2, 4 };
    for (int k = 0; k < 3; k++) {
        const char *cur = buf;
        gjf_job in;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
        g16_func *fn = g16_func_open(in.func);
        ASSERT_TRUE(fn != NULL);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, fn, thrs[k], err, sizeof(err)), 0);
        job.scf_err = 1e-6;
        double grad[9] = { 0 };
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_EQ(res.scf_unconv, 0);
        ASSERT_TRUE(res.energy < -55.76);
        ASSERT_TRUE(res.iters < 18);
        energies[k] = res.energy;
        g16_func_close(fn);
    }
    ASSERT_TRUE(fabs(energies[0] - energies[1]) < 1e-5);
    ASSERT_TRUE(fabs(energies[0] - energies[2]) < 1e-5);
}

static void t_drv_mp2_cphf_scale(void) {
    /* Regression: large-RHS float32 CPHF/Z-vector solves (as in anthracene MP2/cc-pVTZ Link 2)
     * must scale residual gates by (1 + ||proj||_2) and perform defect-correction restarts instead
     * of failing loudly at the float32 sgemm rounding floor. Also verifies cc-pVTZ analytic MP2
     * Hessian with matched cc-pvqz-jkfit auxiliary basis. */
    check_mp2_hess_vs_fd("mp2/cc-pvdz",
        "0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692", 3, 0, 2e-3);
    /* Exercise tight CPHF convergence on a multi-perturbation cc-pVTZ MP2 Hessian (H2O, 9 modes). */
    const char *txt = "#p freq mp2/cc-pvtz\n\ntest\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n";
    const char *cur = txt;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(in.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
    job.scf_err = 1e-6;
    job.cphf_conv = 1e-6;
    double hess[81] = { 0 }, dipd[27] = { 0 };
    gdft_freq fq = { .hess = hess, .dipd = dipd };
    gdft_res res = { .freq = &fq };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    /* Verify symmetry of analytic MP2 Hessian and non-trivial curvature */
    double max_asym = 0.0, fnorm = 0.0;
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++) {
            const double d = fabs(hess[i * 9 + j] - hess[j * 9 + i]);
            if (d > max_asym)
                max_asym = d;
            fnorm += hess[i * 9 + j] * hess[i * 9 + j];
        }
    ASSERT_TRUE(max_asym < 1e-4);
    ASSERT_TRUE(fnorm > 0.1);
    /* Verify matched cc-pvqz-jkfit improves H2O MP2/cc-pVTZ energy close to exact PySCF (-76.31863 Ha) */
    ASSERT_TRUE(fabs(res.energy - (-76.31863)) < 3e-4);
    g16_func_close(fn);
}

static void t_drv_mp2_grad_case(void) {
    g16_func *f = g16_func_open(GJF_B3LYP);
    ASSERT_TRUE(f != NULL);
    if (f) {
        t_drv_mp2_grad(f);
        g16_func_close(f);
    }
}

static void setup_mp2_wfn(const char *route, const char *atoms, int nfrz, int nthreads,
    g16_func **fn_out, gdft_job *job_out, gdft_mol *m_out, gdft_wfn *w_out) {
    char buf[4096];
    snprintf(buf, sizeof(buf), "#p %s\n\nmp2 test\n\n%s\n\n", route, atoms);
    const char *cur = buf;
    gjf_job j_in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &j_in, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(j_in.func);
    ASSERT_TRUE(fn != NULL);
    ASSERT_EQ(g16_job_init(job_out, &j_in, fn, nthreads, err, sizeof(err)), 0);
    if (nfrz >= 0)
        job_out->nfrozen = nfrz;
    job_out->scf_err = 1e-8;
    ASSERT_EQ(gdft_mol_init(m_out, job_out), 0);
    gdft_res res = { 0 };
    double mark = now_sec();
    ASSERT_EQ(gdft_scf_run(w_out, job_out, m_out, NULL, NULL, 0, &res, &mark), 0);
    ASSERT_EQ(res.scf_unconv, 0);
    *fn_out = fn;
}

static void free_mp2_wfn(g16_func *fn, const gdft_job *job, gdft_mol *m, gdft_wfn *w) {
    gdft_wfn_free(w, job);
    gdft_mol_free(m);
    g16_func_close(fn);
}

static void check_lt_case(const char *label, const char *route, const char *atoms, int nfrz) {
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    setup_mp2_wfn(route, atoms, nfrz, 2, &fn, &job, &m, &w);
    double e_can = 0.0, e_os = 0.0, e_ss = 0.0, e_lt = 0.0, e_sos = 0.0;
    double t0 = now_sec();
    ASSERT_EQ(gdft_mp2_run(&w, &job, &m, &e_can), 0);
    double dt_can = (now_sec() - t0) * 1000.0;
    ASSERT_EQ(gdft_mp2_os_ss_run(&w, &job, &m, &e_os, &e_ss), 0);
    ASSERT_TRUE(fabs((e_os + e_ss) - e_can) < 1e-11);
    t0 = now_sec();
    ASSERT_EQ(gdft_lt_dfmp2_energy(&w, &job, &m, 0, &e_lt), 0);
    double dt_lt = (now_sec() - t0) * 1000.0;
    ASSERT_EQ(gdft_sos_mp2_run(&w, &job, &m, 1.3, 0, &e_sos), 0);
    ASSERT_TRUE(fabs(e_sos - 1.3 * e_lt) < 1e-12);
    const double err = fabs(e_lt - e_os);
    printf("lt_dfmp2 %-16s E_os=%.8f E_lt=%.8f err=%.2e Ha (can=%.2fms lt=%.2fms)\n",
        label, e_os, e_lt, err, dt_can, dt_lt);
    ASSERT_TRUE(err < 1.0e-7);
    free_mp2_wfn(fn, &job, &m, &w);
}

static void t_drv_mp2_laplace(void) {
    double tq[10], wq[10];
    int k = gdft_mp2_laplace_quad(20.0, 7, tq, wq);
    ASSERT_EQ(k, 7);
    double max_e = 0.0;
    for (int s = 0; s <= 200; s++) {
        const double x = 1.0 + 19.0 * (double)s / 200.0;
        double approx = 0.0;
        for (int a = 0; a < k; a++)
            approx += wq[a] * exp(-tq[a] * x);
        const double e = fabs(1.0 / x - approx);
        if (e > max_e)
            max_e = e;
    }
    ASSERT_TRUE(max_e < 1.0e-6);

    static const char H2O[] = "0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692";
    static const char H2OP[] = "1 2\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692";
    static const char BENZENE[] =
        "0 1\n"
        "C  1.3949  0.0000  0.0000\nC  0.6975  1.2080  0.0000\nC -0.6975  1.2080  0.0000\n"
        "C -1.3949  0.0000  0.0000\nC -0.6975 -1.2080  0.0000\nC  0.6975 -1.2080  0.0000\n"
        "H  2.4819  0.0000  0.0000\nH  1.2410  2.1494  0.0000\nH -1.2410  2.1494  0.0000\n"
        "H -2.4819  0.0000  0.0000\nH -1.2410 -2.1494  0.0000\nH  1.2410 -2.1494  0.0000";
    static const char BUTANE[] =
        "0 1\n"
        "C -1.918 -0.256  0.000\nC -0.640  0.580  0.000\nC  0.640 -0.256  0.000\nC  1.918  0.580  0.000\n"
        "H -2.815  0.371  0.000\nH -1.966 -0.902  0.885\nH -1.966 -0.902 -0.885\n"
        "H -0.640  1.235  0.880\nH -0.640  1.235 -0.880\n"
        "H  0.640 -0.911  0.880\nH  0.640 -0.911 -0.880\n"
        "H  2.815 -0.047  0.000\nH  1.966  1.226  0.885\nH  1.966  1.226 -0.885";

    check_lt_case("h2o/cc-pvdz", "mp2/cc-pvdz", H2O, -1);
    check_lt_case("h2o+/6-31g", "ump2/6-31g", H2OP, -1);
    check_lt_case("benzene/6-31gd", "mp2/6-31g(d)", BENZENE, -1);
    check_lt_case("butane/6-31gd", "mp2/6-31g(d)", BUTANE, -1);
}

static void check_dlpno_case(const char *label, const char *route, const char *atoms, double tight_tol_ha) {
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    setup_mp2_wfn(route, atoms, -1, 2, &fn, &job, &m, &w);
    double e_can = 0.0, e_tight = 0.0, e_norm = 0.0;
    double t0 = now_sec();
    ASSERT_EQ(gdft_mp2_run(&w, &job, &m, &e_can), 0);
    double dt_can = (now_sec() - t0) * 1000.0;

    gdft_dlpno_mp2_opts tight = {
        .t_cut_pairs = 1.0e-5, .t_cut_pno = 1.0e-7, .t_cut_do = 3.0e-3, .t_cut_mkn = 1.0e-4, .max_iter = 40, .conv = 1.0e-8
    };
    gdft_dlpno_mp2_stats st_t = { 0 };
    t0 = now_sec();
    ASSERT_EQ(gdft_dlpno_mp2_run(&w, &job, &m, &tight, &e_tight, &st_t), 0);
    double dt_tight = (now_sec() - t0) * 1000.0;

    gdft_dlpno_mp2_opts norm = {
        .t_cut_pairs = 1.0e-4, .t_cut_pno = 3.33e-7, .t_cut_do = 1.0e-2, .t_cut_mkn = 1.0e-3, .max_iter = 40, .conv = 1.0e-8
    };
    gdft_dlpno_mp2_stats st_n = { 0 };
    t0 = now_sec();
    ASSERT_EQ(gdft_dlpno_mp2_run(&w, &job, &m, &norm, &e_norm, &st_n), 0);
    double dt_norm = (now_sec() - t0) * 1000.0;

    const double err_t = fabs(e_tight - e_can);
    const double err_n = fabs(e_norm - e_can);
    const double rec_t = 100.0 * (e_tight / e_can);
    const double rec_n = 100.0 * (e_norm / e_can);
    printf("dlpno %-14s can=%.6f tight=%.6f (err=%.2e Ha / %.3f kcal/mol, %.3f%%, sp=%d/%d, pno=%.1f, it=%d, %.1fms vs %.1fms)\n",
        label, e_can, e_tight, err_t, err_t * 627.5095, rec_t, st_t.n_pairs_strong, st_t.n_pairs_tot, st_t.avg_pno,
        st_t.lmp2_iters, dt_tight, dt_can);
    printf("      %-14s norm =%.6f (err=%.2e Ha / %.3f kcal/mol, %.3f%%, sp=%d/%d, pno=%.1f, %.1fms)\n",
        "", e_norm, err_n, err_n * 627.5095, rec_n, st_n.n_pairs_strong, st_n.n_pairs_tot, st_n.avg_pno, dt_norm);
    ASSERT_TRUE(err_t < tight_tol_ha);
    ASSERT_TRUE(rec_t > 99.9);
    free_mp2_wfn(fn, &job, &m, &w);
}

static void t_drv_mp2_dlpno(void) {
    static const char H2O_DIMER[] =
        "0 1\n"
        "O -1.4500  0.0000  0.0000\nH -1.8000  0.7600  0.4500\nH -1.8000 -0.7600  0.4500\n"
        "O  1.4500  0.0000  0.0000\nH  0.4800  0.0000  0.0000\nH  1.7800  0.0000 -0.9000";
    static const char BUTANE[] =
        "0 1\n"
        "C -1.918 -0.256  0.000\nC -0.640  0.580  0.000\nC  0.640 -0.256  0.000\nC  1.918  0.580  0.000\n"
        "H -2.815  0.371  0.000\nH -1.966 -0.902  0.885\nH -1.966 -0.902 -0.885\n"
        "H -0.640  1.235  0.880\nH -0.640  1.235 -0.880\n"
        "H  0.640 -0.911  0.880\nH  0.640 -0.911 -0.880\n"
        "H  2.815 -0.047  0.000\nH  1.966  1.226  0.885\nH  1.966  1.226 -0.885";
    static const char HEXANE[] =
        "0 1\n"
        "C -3.197 -0.256  0.000\nC -1.918  0.580  0.000\nC -0.640 -0.256  0.000\n"
        "C  0.640  0.580  0.000\nC  1.918 -0.256  0.000\nC  3.197  0.580  0.000\n"
        "H -4.094  0.371  0.000\nH -3.245 -0.902  0.885\nH -3.245 -0.902 -0.885\n"
        "H -1.918  1.235  0.880\nH -1.918  1.235 -0.880\n"
        "H -0.640 -0.911  0.880\nH -0.640 -0.911 -0.880\n"
        "H  0.640  1.235  0.880\nH  0.640  1.235 -0.880\n"
        "H  1.918 -0.911  0.880\nH  1.918 -0.911 -0.880\n"
        "H  4.094 -0.047  0.000\nH  3.245  1.226  0.885\nH  3.245  1.226 -0.885";
    static const char BENZENE[] =
        "0 1\n"
        "C  1.3949  0.0000  0.0000\nC  0.6975  1.2080  0.0000\nC -0.6975  1.2080  0.0000\n"
        "C -1.3949  0.0000  0.0000\nC -0.6975 -1.2080  0.0000\nC  0.6975 -1.2080  0.0000\n"
        "H  2.4819  0.0000  0.0000\nH  1.2410  2.1494  0.0000\nH -1.2410  2.1494  0.0000\n"
        "H -2.4819  0.0000  0.0000\nH -1.2410 -2.1494  0.0000\nH  1.2410 -2.1494  0.0000";

    check_dlpno_case("h2o_dimer", "mp2/cc-pvdz", H2O_DIMER, 1.59e-4);
    check_dlpno_case("butane", "mp2/6-31g(d)", BUTANE, 1.59e-4);
    check_dlpno_case("hexane", "mp2/6-31g(d)", HEXANE, 1.59e-4);
    check_dlpno_case("benzene", "mp2/6-31g(d)", BENZENE, 2.5e-4);

    /* Extended linear alkane scaling check: C4 -> C8 -> C12 in 6-31G */
    const int ncs[3] = { 4, 8, 12 };
    double sp_frac[3] = { 0.0, 0.0, 0.0 };
    double pao_frac[3] = { 0.0, 0.0, 0.0 };
    for (int ci = 0; ci < 3; ci++) {
        const int nc = ncs[ci];
        char geom[4096];
        int pos = snprintf(geom, sizeof(geom), "0 1\n");
        for (int c = 0; c < nc; c++) {
            const double x = (double)c * 1.278;
            const double y = (c % 2 == 0) ? -0.418 : 0.418;
            pos += snprintf(geom + pos, sizeof(geom) - (size_t)pos, "C %.4f %.4f 0.0000\n", x, y);
            const double hy = (c % 2 == 0) ? -1.073 : 1.073;
            pos += snprintf(geom + pos, sizeof(geom) - (size_t)pos, "H %.4f %.4f 0.8800\n", x, hy);
            pos += snprintf(geom + pos, sizeof(geom) - (size_t)pos, "H %.4f %.4f -0.8800\n", x, hy);
            if (c == 0)
                pos += snprintf(geom + pos, sizeof(geom) - (size_t)pos, "H %.4f %.4f 0.0000\n", x - 0.897, y + 0.627);
            if (c == nc - 1)
                pos += snprintf(geom + pos, sizeof(geom) - (size_t)pos, "H %.4f %.4f 0.0000\n", x + 0.897, y - 0.627);
        }
        g16_func *fn = NULL;
        gdft_job job = { 0 };
        gdft_mol m = { 0 };
        gdft_wfn w = { 0 };
        setup_mp2_wfn("mp2/6-31g", geom, -1, 2, &fn, &job, &m, &w);
        double e_can = 0.0, e_dlpno = 0.0;
        gdft_dlpno_mp2_opts norm = {
            .t_cut_pairs = 1.0e-4, .t_cut_pno = 3.33e-7, .t_cut_do = 1.0e-2, .t_cut_mkn = 1.0e-3, .max_iter = 40, .conv = 1.0e-8
        };
        gdft_dlpno_mp2_stats st = { 0 };
        double t0 = now_sec();
        ASSERT_EQ(gdft_mp2_run(&w, &job, &m, &e_can), 0);
        double dt_can = (now_sec() - t0) * 1000.0;
        t0 = now_sec();
        ASSERT_EQ(gdft_dlpno_mp2_run(&w, &job, &m, &norm, &e_dlpno, &st), 0);
        double dt_dlp = (now_sec() - t0) * 1000.0;
        sp_frac[ci] = (double)st.n_pairs_strong / (double)st.n_pairs_tot;
        pao_frac[ci] = st.avg_pao / (double)w.n;
        const double rec = 100.0 * (e_dlpno / e_can);
        printf("dlpno_scale C%-2d/6-31g sp=%d/%d (%.1f%%) avg_pao=%.1f/%lld (%.1f%%) avg_pno=%.1f rec=%.3f%% boys_it=%d (can=%.1fms dlp=%.1fms)\n",
            nc, st.n_pairs_strong, st.n_pairs_tot, 100.0 * sp_frac[ci], st.avg_pao, (long long)w.n,
            100.0 * pao_frac[ci], st.avg_pno, rec, st.boys_iters, dt_can, dt_dlp);
        ASSERT_TRUE(rec > 99.85);
        free_mp2_wfn(fn, &job, &m, &w);
    }
    /* Verify sub-quadratic pair screening & domain saturation on extended chains */
    ASSERT_TRUE(sp_frac[2] < sp_frac[1] && sp_frac[1] < sp_frac[0]);
    ASSERT_TRUE(pao_frac[2] < pao_frac[1] && pao_frac[2] < 0.90);
}


static void t_drv_mp2_stream_hess(void) {
    /* 1. Exact streaming (xb=1) vs unbatched MP2 analytic Hessian parity on H2O/6-31g (RMP2) and C2H4/sto-3g (D2h). */
    const char *h2o = "0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
    g16_func *fn = NULL;
    gdft_job job = { 0 };
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    setup_mp2_wfn("mp2/6-31g", h2o, 0, 2, &fn, &job, &m, &w);
    const int nx = 3 * m.natm;
    double h_norm[81] = { 0 }, h_stream[81] = { 0 }, h_lt[81] = { 0 }, h_dlpno[81] = { 0 };
    double h_scf[81] = { 0 }, d_scf[27] = { 0 };
    gdft_freq ftmp = { .hess = h_scf, .dipd = d_scf };
    gdft_cphf_nuc nuc = { 0 };
    ASSERT_EQ(gdft_hess_run_ext(&w, &job, &m, NULL, &ftmp, &nuc), 0);
    unsetenv("GDFT_MP2_HESS_MAX_BATCH");
    ASSERT_EQ(gdft_mp2_hess(&w, &job, &m, NULL, &nuc, 1.0, h_norm, NULL), 0);
    setenv("GDFT_MP2_HESS_MAX_BATCH", "1", 1);
    ASSERT_EQ(gdft_mp2_hess(&w, &job, &m, NULL, &nuc, 1.0, h_stream, NULL), 0);
    unsetenv("GDFT_MP2_HESS_MAX_BATCH");
    double max_stream_diff = 0.0;
    for (int e = 0; e < nx * nx; e++) {
        const double d = fabs(h_norm[e] - h_stream[e]);
        if (d > max_stream_diff)
            max_stream_diff = d;
    }
    ASSERT_TRUE(max_stream_diff < 1.0e-11);

    /* 2. Analytic gdft_lt_mp2_hess & gdft_dlpno_mp2_hess match analytic MP2 Hessian (zero FD loops). */
    double ec_dlp = 0.0;
    ASSERT_EQ(gdft_lt_mp2_hess(&w, &job, &m, NULL, 7, 1.0, 1.0, h_lt), 0);
    ASSERT_EQ(gdft_dlpno_mp2_hess(&w, &job, &m, NULL, 1e-7, 1e-5, &ec_dlp, h_dlpno), 0);
    double max_lt_diff = 0.0, max_dlp_diff = 0.0;
    for (int e = 0; e < nx * nx; e++) {
        const double d1 = fabs(h_lt[e] - h_norm[e]);
        const double d2 = fabs(h_dlpno[e] - h_norm[e]);
        if (d1 > max_lt_diff) max_lt_diff = d1;
        if (d2 > max_dlp_diff) max_dlp_diff = d2;
    }
    ASSERT_TRUE(max_lt_diff < 1.0e-11 && max_dlp_diff < 1.0e-11);
    gdft_cphf_nuc_free(&nuc);
    free_mp2_wfn(fn, &job, &m, &w);

    /* 3. D2h point-group orbit reduction on C2H4/sto-3g (6 atoms -> 2 unique atoms, 18 -> 6 displacements). */
    const char *c2h4 = "0 1\nC 0.0 0.0 -0.669\nC 0.0 0.0 0.669\nH 0.93 0.0 -1.24\nH -0.93 0.0 -1.24\nH 0.93 0.0 1.24\nH -0.93 0.0 1.24\n";
    g16_func *fn2 = NULL;
    gdft_job job2 = { 0 };
    gdft_mol m2 = { 0 };
    gdft_wfn w2 = { 0 };
    setup_mp2_wfn("mp2/sto-3g", c2h4, 0, 2, &fn2, &job2, &m2, &w2);
    gdft_pg_orb pgo;
    ASSERT_EQ(gdft_pg_orbits(m2.natm, m2.sym_z, m2.xyz_f, job2.bl, GDFT_PG_TOL, &pgo), 0);
    ASSERT_EQ(pgo.nu, 2);
    ASSERT_EQ(pgo.nx_u, 6);
    gdft_pg_orbits_free(&pgo);
    double h_sym[324] = { 0 }, h_nosym[324] = { 0 }, h_scf2[324] = { 0 }, d_scf2[54] = { 0 };
    gdft_freq f2 = { .hess = h_scf2, .dipd = d_scf2 };
    gdft_cphf_nuc nuc2 = { 0 };
    ASSERT_EQ(gdft_hess_run_ext(&w2, &job2, &m2, NULL, &f2, &nuc2), 0);
    setenv("GDFT_MP2_HESS_MAX_BATCH", "2", 1);
    ASSERT_EQ(gdft_mp2_hess(&w2, &job2, &m2, NULL, &nuc2, 1.0, h_sym, NULL), 0);
    job2.nosymm = 1;
    ASSERT_EQ(gdft_mp2_hess(&w2, &job2, &m2, NULL, &nuc2, 1.0, h_nosym, NULL), 0);
    unsetenv("GDFT_MP2_HESS_MAX_BATCH");
    double max_sym_diff = 0.0;
    for (int e = 0; e < 324; e++) {
        const double d = fabs(h_sym[e] - h_nosym[e]);
        if (d > max_sym_diff) max_sym_diff = d;
    }
    printf("stream_hess: stream_diff=%.2e lt_diff=%.2e sym_diff=%.2e\n", max_stream_diff, max_lt_diff, max_sym_diff);
    ASSERT_TRUE(max_sym_diff < 1.0e-10);
    gdft_cphf_nuc_free(&nuc2);
    free_mp2_wfn(fn2, &job2, &m2, &w2);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        { "t_drv_mp2_grad", t_drv_mp2_grad_case },
        GDFT_TEST_CASE(t_drv_mp2_fc),
        GDFT_TEST_CASE(t_drv_mp2_hess_fd),
        GDFT_TEST_CASE(t_drv_mp2_ub2plyp_det),
        GDFT_TEST_CASE(t_drv_mp2_cphf_scale),
        GDFT_TEST_CASE(t_drv_mp2_laplace),
        GDFT_TEST_CASE(t_drv_mp2_dlpno),
        GDFT_TEST_CASE(t_drv_mp2_stream_hess));
}
