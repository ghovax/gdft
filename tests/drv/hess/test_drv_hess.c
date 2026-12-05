/* Analytic Hessian, frequency, and derivative driver tests. */
#include "drv_test.h"
#include "../../../src/drv/priv.h"

static void t_drv_hess(void) {
    /* PySCF density-fitted analytic Hessians, with finite differences for the dipole moment */
    static const char *INPUT[2] = { "# hf/def2svp nosymm\n\nwater\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.05 -0.7 -0.46\n\n",
        "# ub3lyp/def2svp nosymm\n\nnh2\n\n0 2\nN 0 0 0\nH 0 0.80 0.62\nH 0.1 -0.80 0.62\n\n" };
    static const gjf_func FUNC[2] = { GJF_HF, GJF_B3LYP };
    static const double HESS[2][81] = {
        { -0.012041, -0.035474, -0.032037, -0.011205, 0.002936, 0.001317, 0.023246, 0.032539, 0.030720,
            -0.035474, 0.841024, 0.131451, -0.000085, -0.367650, 0.278118, 0.035559, -0.473374, -0.409569,
            -0.032037, 0.131451, 0.600786, 0.003657, 0.210486, -0.255959, 0.028380, -0.341937, -0.344827,
            -0.011205, -0.000085, 0.003657, 0.008295, -0.002859, -0.001772, 0.002909, 0.002944, -0.001885,
            0.002936, -0.367650, 0.210486, -0.002859, 0.406940, -0.244906, -0.000077, -0.039290, 0.034420,
            0.001317, 0.278118, -0.255959, -0.001772, -0.244906, 0.237497, 0.000455, -0.033212, 0.018463,
            0.023246, 0.035559, 0.028380, 0.002909, -0.000077, 0.000455, -0.026156, -0.035482, -0.028835,
            0.032539, -0.473374, -0.341937, 0.002944, -0.039290, -0.033212, -0.035482, 0.512664, 0.375149,
            0.030720, -0.409569, -0.344827, -0.001885, 0.034420, 0.018463, -0.028835, 0.375149, 0.326364 },
        { -0.017163, -0.036604, 0.031939, 0.011772, 0.004300, -0.001787, 0.005394, 0.032302, -0.030153,
            -0.036604, 0.577288, 0.010597, -0.000015, -0.294074, -0.237542, 0.036617, -0.283214, 0.226930,
            0.031939, 0.010597, 0.382259, -0.005131, -0.184038, -0.194071, -0.026809, 0.173426, -0.188187,
            0.011772, -0.000015, -0.005131, -0.009981, -0.003745, 0.002572, -0.001792, 0.003761, 0.002560,
            0.004300, -0.294074, -0.184038, -0.003745, 0.321365, 0.210694, -0.000554, -0.027292, -0.026657,
            -0.001787, -0.237542, -0.194071, 0.002572, 0.210694, 0.184753, -0.000784, 0.026848, 0.009318,
            0.005394, 0.036617, -0.026809, -0.001792, -0.000554, -0.000784, -0.003603, -0.036063, 0.027594,
            0.032302, -0.283214, 0.173426, 0.003761, -0.027292, 0.026848, -0.036063, 0.310506, -0.200273,
            -0.030153, 0.226930, -0.188187, 0.002560, -0.026657, 0.009318, 0.027594, -0.200273, 0.178870 }
    };
    static const double DIPD[2][27] = {
        { -0.76144, -0.00586, -0.01427, -0.00710, -0.55549, -0.00125, -0.01331, -0.02899, -0.44187,
            0.37646, -0.00085, 0.00601, 0.00230, 0.27665, 0.02592, 0.00357, 0.09648, 0.22212, 0.38499,
            0.00671, 0.00826, 0.00479, 0.27885, -0.02467, 0.00974, -0.06749, 0.21975 },
        { -0.62887, -0.02994, 0.04506, -0.02970, -0.15548, 0.00281, 0.04524, -0.00011, -0.07348, 0.31683,
            0.00009, -0.01599, 0.00639, 0.07727, -0.10741, -0.01111, -0.18552, 0.03659, 0.31204, 0.02985,
            -0.02907, 0.02331, 0.07821, 0.10460, -0.03413, 0.18563, 0.03689 }
    };
    static const double POLAR[2][9] = {
        { 2.9973, -0.1026, -0.0728, -0.1026, 6.3010, -0.2664, -0.0728, -0.2664, 4.8262 },
        { 5.2880, -0.2656, 0.1612, -0.2656, 9.4788, -0.0232, 0.1612, -0.0232, 7.2400 }
    };
    static const double HTOL[2] = { 1e-4, 4e-4 }, DTOL[2] = { 1e-4, 2e-3 }, PTOL[2] = { 5e-4, 1e-2 };
    for (int k = 0; k < 2; k++) {
        g16_func *f = g16_func_open(FUNC[k]);
        ASSERT_TRUE(f != NULL);
        const char *cur = INPUT[k];
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        job.scf_err = 1e-5;
        double hess[81], dipd[27], grad[9];
        gdft_freq freq = { .hess = hess, .dipd = dipd };
        gdft_res res = { .freq = &freq, .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        double worst[3] = { 0.0, 0.0, 0.0 };
        for (int i = 0; i < 81; i++)
            worst[0] = fmax(worst[0], fabs((double)hess[i] - HESS[k][i]));
        for (int i = 0; i < 27; i++)
            worst[1] = fmax(worst[1], fabs((double)dipd[i] - DIPD[k][i]));
        for (int i = 0; i < 9; i++)
            worst[2] = fmax(worst[2], fabs((double)freq.polar[i] - POLAR[k][i]));
        printf("Hessian %d: %.1e, dipole derivatives %.1e, polarizability %.1e\n", k, worst[0], worst[1], worst[2]);
        ASSERT_TRUE(worst[0] < HTOL[k] && worst[1] < DTOL[k] && worst[2] < PTOL[k]);
        g16_func_close(f);
    }
}

/* the fitting response of a ring resolves the near-null directions of the metric: coefficients of the Coulomb fit
 * from a float32 product put these elements 2e-3 away from PySCF */

static void t_drv_analytic_derivs(void) {
    /* 1. Double-hybrid B2PLYP/6-31G Hessian vs central FD of force */
    {
        double h_zz = 0.0, tr = 0.0;
        check_hess_zz_run("#p freq b2plyp/6-31g", 0.74, &h_zz, &tr);
        ASSERT_TRUE(tr > 0.1);
        const double hb = 0.005 / 0.529177210903;
        double gp = 0.0, gm = 0.0;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            char buf[512];
            snprintf(buf, sizeof(buf), "#p force b2plyp/6-31g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 %.10f\n\n", 0.74 + sgn * 0.005);
            const char *cur = buf;
            gjf_job in;
            char err[256] = "";
            ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
            g16_func *fn = g16_func_open(in.func);
            gdft_job job;
            ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
            double g[6];
            gdft_res res = { .grad = g };
            ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
            if (sgn > 0)
                gp = g[5];
            else
                gm = g[5];
            g16_func_close(fn);
        }
        const double fd = (gp - gm) / (2.0 * hb);
        ASSERT_TRUE(fabs(h_zz - fd) < 2e-3);
        printf("b2plyp_hess h2/6-31g an=%.6f fd=%.6f err=%.2e\n", h_zz, fd, fabs(h_zz - fd));
    }
    /* 2. Dispersion-corrected PBE-D3BJ/6-31G Hessian */
    {
        double h_zz = 0.0, tr = 0.0;
        check_hess_zz_run("#p freq pbe/6-31g empiricaldispersion=gd3bj", 0.74, &h_zz, &tr);
        ASSERT_TRUE(tr > 0.1 && isfinite(h_zz));
    }
    /* 3. Meta-GGA TPSS/6-31G analytic Hessian */
    {
        double h_zz = 0.0, tr = 0.0;
        check_hess_zz_run("#p freq tpss/6-31g", 0.74, &h_zz, &tr);
        ASSERT_TRUE(tr > 0.1 && isfinite(h_zz));
    }
    /* 4. PCM/SCRF HF/6-31G analytic Hessian */
    {
        double h_zz = 0.0, tr = 0.0;
        check_hess_zz_run("#p freq hf/6-31g scrf=(pcm,solvent=water)", 0.74, &h_zz, &tr);
        ASSERT_TRUE(tr > 0.1 && isfinite(h_zz));
    }
    /* 5. TDDFT TD-HF/STO-3G analytic Hessian */
    {
        double h_zz = 0.0, tr = 0.0;
        check_hess_zz_run("#p freq td=(nstates=1,root=1) hf/sto-3g", 0.74, &h_zz, &tr);
        ASSERT_TRUE(fabs(tr) > 0.01 && isfinite(h_zz));
    }
    /* 6. ECP HF/LANL2DZ HBr analytic Hessian */
    {
        static const char HBR[] = "#p freq hf/lanl2dz\n\nhbr\n\n0 1\nBr 0.0 0.0 0.0\nH 0.0 0.0 1.41\n\n";
        const char *cur = HBR;
        gjf_job in;
        char err[256] = "";
        const int gjf_ok = gjf_next(&cur, &in, err, sizeof(err));
        ASSERT_EQ(gjf_ok, 1);
        if (gjf_ok != 1)
            return;
        g16_func *fn = g16_func_open(in.func);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
        double hess[36], dipd[18], grad[6];
        gdft_freq freq = { .hess = hess, .dipd = dipd };
        gdft_res res = { .freq = &freq, .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        double tr = 0.0;
        for (int i = 0; i < 6; i++)
            tr += hess[i * 6 + i];
        ASSERT_TRUE(isfinite(tr) && tr > 0.05);
        g16_func_close(fn);
    }
    /* 7. Analytic Raman polard HF/STO-3G H2O */
    {
        static const char RAMAN[] = "#p freq=raman hf/sto-3g\n\nh2o\n\n0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
        const char *cur = RAMAN;
        gjf_job in;
        char err[256] = "";
        const int gjf_ok = gjf_next(&cur, &in, err, sizeof(err));
        ASSERT_EQ(gjf_ok, 1);
        if (gjf_ok != 1)
            return;
        g16_func *fn = g16_func_open(in.func);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
        double hess[81], dipd[27], polard[81], grad[9];
        gdft_freq freq = { .hess = hess, .dipd = dipd, .polard = polard };
        gdft_res res = { .freq = &freq, .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        double pnorm = 0.0;
        for (int i = 0; i < 81; i++) {
            ASSERT_TRUE(isfinite(polard[i]));
            pnorm += polard[i] * polard[i];
        }
        ASSERT_TRUE(pnorm > 1e-4);
        g16_func_close(fn);
    }
    /* 8. CASSCF(2,2)/6-31G H2 analytic gradient vs central FD */
    {
        char buf[512];
        snprintf(buf, sizeof(buf), "#p force casscf(2,2)/6-31g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 %.10f\n\n", 0.85);
        const char *cur = buf;
        gjf_job in;
        char err[256] = "";
        const int gjf_ok = gjf_next(&cur, &in, err, sizeof(err));
        ASSERT_EQ(gjf_ok, 1);
        if (gjf_ok != 1)
            return;
        g16_func *fn = g16_func_open(in.func);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
        double grad[6];
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        g16_func_close(fn);
        const double h = 0.002, hb = h / 0.529177210903;
        const double ep = run_sp_energy("#p casscf(2,2)/6-31g", 0.85 + h);
        const double em = run_sp_energy("#p casscf(2,2)/6-31g", 0.85 - h);
        const double fd = (ep - em) / (2.0 * hb);
        ASSERT_TRUE(fabs(grad[5] - fd) < 5e-4);
        printf("cas_grad h2/6-31g an=%.6f fd=%.6f err=%.2e\n", grad[5], fd, fabs(grad[5] - fd));
    }
}

static void t_drv_hess_suite(void) {
    /* 11 varied DFT/HF/UHF/PCM analytic Hessians vs central FD */
    check_mp2_hess_vs_fd("svwn/6-31g",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 3, 0, 2e-3);
    check_mp2_hess_vs_fd("pbe/6-31g",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 3, 0, 2e-3);
    check_mp2_hess_vs_fd("b3lyp/6-31g(d)",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 3, 0, 2e-3);
    check_mp2_hess_vs_fd("b3lyp/6-31g(d) 5d",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 3, 0, 2e-3);
    check_mp2_hess_vs_fd("pbe0/sto-3g",
        "0 1\nN 0 0 0\nH 0 0.94 -0.33\nH 0.815 -0.47 -0.33\nH -0.815 -0.47 -0.33", 4, 0, 2e-3);
    check_mp2_hess_vs_fd("hf/sto-3g",
        "0 1\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63", 5, 0, 2e-3);
    check_mp2_hess_vs_fd("b3lyp/sto-3g",
        "0 1\nC 0 0 0\nO 0 0 1.16\nO 0 0 -1.16", 3, 0, 5e-3);
    check_mp2_hess_vs_fd("b3lyp/6-31g",
        "1 1\nO 0 0 0.08\nH 0 0.94 -0.25\nH 0.81 -0.47 -0.25\nH -0.81 -0.47 -0.25", 4, 0, 2e-3);
    check_mp2_hess_vs_fd("ub3lyp/6-31g",
        "0 2\nN 0 0 0.14\nH 0 0.80 -0.45\nH 0 -0.80 -0.45", 3, 0, 3e-3);
    check_mp2_hess_vs_fd("uhf/6-31g",
        "0 3\nO 0 0 -0.61\nO 0 0 0.61", 2, 0, 3e-3);
    check_mp2_hess_vs_fd("b3lyp/6-31g scrf=(pcm,solvent=water)",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 3, 0, 3e-3);
    printf("hess_suite: 11 DFT/HF/UHF/PCM Hessian FD cases passed\n");
}

static void t_drv_hess_cphf_large_rhs(void) {
    /* Direct regression for large-RHS float32 CPHF floor: scale a non-trivial RHS by 1, 100, 1000
     * so ||rhs||_2 reaches ~1e3 (where unscaled 1e-5f absolute gate fails loudly in float32). */
    const char *txt = "#p hf/cc-pvdz\n\ntest\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n";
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
    gdft_mol m;
    ASSERT_EQ(gdft_mol_init(&m, &job), 0);
    gdft_wfn w;
    gdft_res res = { 0 };
    double mark = 0.0;
    ASSERT_EQ(gdft_scf_run(&w, &job, &m, NULL, NULL, 0, &res, &mark), 0);
    const int64_t o = m.nel[0], v = w.nmo - o, dim = o * v;
    ASSERT_TRUE(dim > 0);
    const double scales[3] = { 1.0, 100.0, 1000.0 };
    double *rhs = calloc((size_t)(3 * dim), sizeof(double));
    double *sol = calloc((size_t)(3 * dim), sizeof(double));
    ASSERT_TRUE(rhs != NULL && sol != NULL);
    for (int64_t e = 0; e < dim; e++) {
        const double base = 0.1 * sin((double)(e + 1) * 0.37);
        for (int k = 0; k < 3; k++)
            rhs[k * dim + e] = scales[k] * base;
    }
    ASSERT_EQ(gdft_cphf_zvec_batch(&w, &job, &m, NULL, 3, rhs, sol), 0);
    double max_rel = 0.0, ref_norm = 0.0;
    for (int64_t e = 0; e < dim; e++)
        ref_norm += (double)sol[e] * (double)sol[e];
    ref_norm = sqrt(ref_norm);
    ASSERT_TRUE(ref_norm > 1e-3);
    for (int k = 1; k < 3; k++) {
        double err2 = 0.0;
        for (int64_t e = 0; e < dim; e++) {
            const double d = (double)sol[k * dim + e] / (double)scales[k] - (double)sol[e];
            err2 += d * d;
        }
        const double rel = sqrt(err2) / ref_norm;
        if (rel > max_rel)
            max_rel = rel;
    }
    ASSERT_TRUE(max_rel < 2e-5);
    free(rhs), free(sol);
    gdft_wfn_free(&w, &job);
    gdft_mol_free(&m);
    g16_func_close(fn);
}

static void t_drv_hess_xc_invariance(void) {
    const char *txt = "#p b3lyp/def2-svp\n\nwater\n\n0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n";
    const char *cur = txt;
    gjf_job in;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *fn = g16_func_open(in.func);
    ASSERT_TRUE(fn != NULL);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
    double hess_buf[81] = { 0 }, dipd[27] = { 0 }, grad[9] = { 0 };
    gdft_freq fr = { .hess = hess_buf, .dipd = dipd };
    gdft_res res = { .freq = &fr, .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
    /* Verify acoustic translational sum rule: max |sum_B H_{AB,ab}| and pre-projection translational freq. */
    const double mass[3] = { 15.99491462, 1.00782503, 1.00782503 };
    double max_sum = 0.0;
    for (int A = 0; A < 3; A++)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double sum = 0.0;
                for (int B = 0; B < 3; B++)
                    sum += hess_buf[(3 * A + a) * 9 + (3 * B + b)];
                if (fabs(sum) > max_sum)
                    max_sum = fabs(sum);
            }
    double m_tot = mass[0] + mass[1] + mass[2];
    double max_trans_cm = 0.0;
    const double HA_TO_CM = 5140.487;
    for (int a = 0; a < 3; a++) {
        double rq = 0.0;
        for (int A = 0; A < 3; A++)
            for (int B = 0; B < 3; B++)
                rq += hess_buf[(3 * A + a) * 9 + (3 * B + a)];
        double cm = HA_TO_CM * sqrt(fabs(rq / m_tot));
        if (cm > max_trans_cm)
            max_trans_cm = cm;
    }
    printf("xc_invariance: max_sum=%.3e max_trans_cm=%.6f cm^-1\n", max_sum, max_trans_cm);
    ASSERT_TRUE(max_sum < 1e-4);
    ASSERT_TRUE(max_trans_cm < 0.01);
    g16_func_close(fn);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_drv_hess),
        GDFT_TEST_CASE(t_drv_hess_suite),
        GDFT_TEST_CASE(t_drv_analytic_derivs),
        GDFT_TEST_CASE(t_drv_hess_cphf_large_rhs),
        GDFT_TEST_CASE(t_drv_hess_xc_invariance));
}
