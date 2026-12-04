/* Analytic DF-MP2 gradient, frozen-core, and Hessian driver tests. */
#include "drv_test.h"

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
    job.cphf_conv = 1e-6f;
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

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        { "t_drv_mp2_grad", t_drv_mp2_grad_case },
        GDFT_TEST_CASE(t_drv_mp2_fc),
        GDFT_TEST_CASE(t_drv_mp2_hess_fd),
        GDFT_TEST_CASE(t_drv_mp2_ub2plyp_det),
        GDFT_TEST_CASE(t_drv_mp2_cphf_scale));
}
