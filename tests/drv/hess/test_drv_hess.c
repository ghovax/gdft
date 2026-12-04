/* Analytic Hessian, frequency, and derivative driver tests. */
#include "drv_test.h"
#include "../../../src/drv/priv.h"

static void t_drv_hess(void) {
    /* PySCF density-fitted analytic Hessians, with finite differences for the dipole moment */
    static const char *INPUT[2] = { "# hf/def2svp nosymm\n\nwater\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0.05 -0.7 -0.46\n\n",
        "# ub3lyp/def2svp nosymm\n\nnh2\n\n0 2\nN 0 0 0\nH 0 0.80 0.62\nH 0.1 -0.80 0.62\n\n" };
    static const gjf_func FUNC[2] = { GJF_HF, GJF_B3LYP };
    static const float HESS[2][81] = {
        { -0.012041f, -0.035474f, -0.032037f, -0.011205f, 0.002936f, 0.001317f, 0.023246f, 0.032539f, 0.030720f,
            -0.035474f, 0.841024f, 0.131451f, -0.000085f, -0.367650f, 0.278118f, 0.035559f, -0.473374f, -0.409569f,
            -0.032037f, 0.131451f, 0.600786f, 0.003657f, 0.210486f, -0.255959f, 0.028380f, -0.341937f, -0.344827f,
            -0.011205f, -0.000085f, 0.003657f, 0.008295f, -0.002859f, -0.001772f, 0.002909f, 0.002944f, -0.001885f,
            0.002936f, -0.367650f, 0.210486f, -0.002859f, 0.406940f, -0.244906f, -0.000077f, -0.039290f, 0.034420f,
            0.001317f, 0.278118f, -0.255959f, -0.001772f, -0.244906f, 0.237497f, 0.000455f, -0.033212f, 0.018463f,
            0.023246f, 0.035559f, 0.028380f, 0.002909f, -0.000077f, 0.000455f, -0.026156f, -0.035482f, -0.028835f,
            0.032539f, -0.473374f, -0.341937f, 0.002944f, -0.039290f, -0.033212f, -0.035482f, 0.512664f, 0.375149f,
            0.030720f, -0.409569f, -0.344827f, -0.001885f, 0.034420f, 0.018463f, -0.028835f, 0.375149f, 0.326364f },
        { -0.017163f, -0.036604f, 0.031939f, 0.011772f, 0.004300f, -0.001787f, 0.005394f, 0.032302f, -0.030153f,
            -0.036604f, 0.577288f, 0.010597f, -0.000015f, -0.294074f, -0.237542f, 0.036617f, -0.283214f, 0.226930f,
            0.031939f, 0.010597f, 0.382259f, -0.005131f, -0.184038f, -0.194071f, -0.026809f, 0.173426f, -0.188187f,
            0.011772f, -0.000015f, -0.005131f, -0.009981f, -0.003745f, 0.002572f, -0.001792f, 0.003761f, 0.002560f,
            0.004300f, -0.294074f, -0.184038f, -0.003745f, 0.321365f, 0.210694f, -0.000554f, -0.027292f, -0.026657f,
            -0.001787f, -0.237542f, -0.194071f, 0.002572f, 0.210694f, 0.184753f, -0.000784f, 0.026848f, 0.009318f,
            0.005394f, 0.036617f, -0.026809f, -0.001792f, -0.000554f, -0.000784f, -0.003603f, -0.036063f, 0.027594f,
            0.032302f, -0.283214f, 0.173426f, 0.003761f, -0.027292f, 0.026848f, -0.036063f, 0.310506f, -0.200273f,
            -0.030153f, 0.226930f, -0.188187f, 0.002560f, -0.026657f, 0.009318f, 0.027594f, -0.200273f, 0.178870f }
    };
    static const float DIPD[2][27] = {
        { -0.76144f, -0.00586f, -0.01427f, -0.00710f, -0.55549f, -0.00125f, -0.01331f, -0.02899f, -0.44187f,
            0.37646f, -0.00085f, 0.00601f, 0.00230f, 0.27665f, 0.02592f, 0.00357f, 0.09648f, 0.22212f, 0.38499f,
            0.00671f, 0.00826f, 0.00479f, 0.27885f, -0.02467f, 0.00974f, -0.06749f, 0.21975f },
        { -0.62887f, -0.02994f, 0.04506f, -0.02970f, -0.15548f, 0.00281f, 0.04524f, -0.00011f, -0.07348f, 0.31683f,
            0.00009f, -0.01599f, 0.00639f, 0.07727f, -0.10741f, -0.01111f, -0.18552f, 0.03659f, 0.31204f, 0.02985f,
            -0.02907f, 0.02331f, 0.07821f, 0.10460f, -0.03413f, 0.18563f, 0.03689f }
    };
    static const float POLAR[2][9] = {
        { 2.9973f, -0.1026f, -0.0728f, -0.1026f, 6.3010f, -0.2664f, -0.0728f, -0.2664f, 4.8262f },
        { 5.2880f, -0.2656f, 0.1612f, -0.2656f, 9.4788f, -0.0232f, 0.1612f, -0.0232f, 7.2400f }
    };
    static const float HTOL[2] = { 1e-4f, 4e-4f }, DTOL[2] = { 1e-4f, 2e-3f }, PTOL[2] = { 5e-4f, 1e-2f };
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
        float worst[3] = { 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < 81; i++)
            worst[0] = fmaxf(worst[0], fabsf((float)hess[i] - HESS[k][i]));
        for (int i = 0; i < 27; i++)
            worst[1] = fmaxf(worst[1], fabsf((float)dipd[i] - DIPD[k][i]));
        for (int i = 0; i < 9; i++)
            worst[2] = fmaxf(worst[2], fabsf((float)freq.polar[i] - POLAR[k][i]));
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
    job.cphf_conv = 1e-6f;
    gdft_mol m;
    ASSERT_EQ(gdft_mol_init(&m, &job), 0);
    gdft_wfn w;
    gdft_res res = { 0 };
    double mark = 0.0;
    ASSERT_EQ(gdft_scf_run(&w, &job, &m, NULL, NULL, 0, &res, &mark), 0);
    const int64_t o = m.nel[0], v = w.nmo - o, dim = o * v;
    ASSERT_TRUE(dim > 0);
    const float scales[3] = { 1.0f, 100.0f, 1000.0f };
    float *rhs = calloc((size_t)(3 * dim), sizeof(float));
    float *sol = calloc((size_t)(3 * dim), sizeof(float));
    ASSERT_TRUE(rhs != NULL && sol != NULL);
    for (int64_t e = 0; e < dim; e++) {
        const float base = 0.1f * sinf((float)(e + 1) * 0.37f);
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

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_drv_hess),
        GDFT_TEST_CASE(t_drv_hess_suite),
        GDFT_TEST_CASE(t_drv_analytic_derivs),
        GDFT_TEST_CASE(t_drv_hess_cphf_large_rhs));
}
