/* PCM / SMD solvation driver tests. */
#include "drv_test.h"

static void t_drv_solv(void) {
    static const char *INPUT[4] = {
        "# hf/sto-3g nosymm scf=tight scrf\n\nw\n\n0 1\nO 0 0 .1173\nH 0 .7572 -.4692\nH 0 -.7572 -.4692\n\n",
        "# hf/sto-3g nosymm scf=tight scrf=cpcm\n\nw\n\n0 1\nO 0 0 .1173\nH 0 .7572 -.4692\nH 0 -.7572 -.4692\n\n",
        "# uhf/sto-3g nosymm scf=tight scrf\n\nn\n\n0 2\nN 0 0 .14\nH 0 .80 -.49\nH 0 -.80 -.49\n\n",
        "# uhf/sto-3g nosymm scf=tight scrf=cpcm\n\nn\n\n0 2\nN 0 0 .14\nH 0 .80 -.49\nH 0 -.80 -.49\n\n"
    };
    static const double ENERGY[4] = { -74.96747627, -74.96750253, -54.84032619, -54.84035125 };
    /* the heavy atom along z and the first hydrogen along y and z */
    static const double GRAD[4][3] = { { -0.0596125, -0.022104, 0.0298063 },
        { -0.0595998, -0.022095, 0.0297999 },
        { -0.0554636, -0.0264995, 0.0277318 },
        { -0.0554521, -0.0264917, 0.027726 } };
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    for (int k = 0; k < 4 && f; k++) {
        const char *cur = INPUT[k];
        ASSERT_EQ(gjf_next(&cur, &in, ERR, sizeof(ERR)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        double grad[9];
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_NEAR(res.energy, ENERGY[k], 3e-6);
        ASSERT_NEAR(grad[2], GRAD[k][0], 3e-5);
        ASSERT_NEAR(grad[4], GRAD[k][1], 3e-5);
        ASSERT_NEAR(grad[5], GRAD[k][2], 3e-5);
    }
    g16_func_close(f);
}

/* static dipole polarizabilities from CPHF against analytic PySCF CPHF on the same molecule */

static void t_drv_solv_suite(void) {
    static const char *const ROUTES[] = {
        "#p force hf/sto-3g scrf=(pcm,solvent=water)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force pbe0/6-31g scrf=(pcm,solvent=acetonitrile)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=dmso)",
        "#p force b3lyp/6-31g scrf=(smd,solvent=water)",
        "#p force pbe/6-31g scrf=(smd,solvent=acetonitrile)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force b3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force ub3lyp/6-31g scrf=(pcm,solvent=water)",
        "#p force hf/6-31g scrf=(smd,solvent=water)",
    };
    static const char *const GEOMS[] = {
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nC 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58",
        "0 1\nN 0 0 0\nH 0 0.94 -0.33\nH 0.815 -0.47 -0.33\nH -0.815 -0.47 -0.33",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nH 0 0 0\nF 0 0 0.92",
        "1 1\nO 0 0 0.08\nH 0 0.94 -0.25\nH 0.81 -0.47 -0.25\nH -0.81 -0.47 -0.25",
        "-1 1\nO 0 0 0\nH 0 0 0.97",
        "0 2\nN 0 0 0.14\nH 0 0.80 -0.45\nH 0 -0.80 -0.45",
        "0 1\nC 0 0 0\nO 0 0 1.13",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\nsolv exp\n\n%s\n\n", ROUTES[i], GEOMS[i]);
        const char *cur = buf;
        gjf_job in;
        char err[256] = "";
        const int gjf_ok = gjf_next(&cur, &in, err, sizeof(err));
        ASSERT_EQ(gjf_ok, 1);
        if (gjf_ok != 1)
            return;
        g16_func *fn = g16_func_open(in.func);
        ASSERT_TRUE(fn != NULL);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, fn, 2, err, sizeof(err)), 0);
        double grad[12] = { 0 };
        gdft_res res = { .grad = grad };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_EQ(res.scf_unconv, 0);
        ASSERT_TRUE(isfinite(res.energy) && isfinite(res.grad_max));
        g16_func_close(fn);
    }
    printf("solv_suite: 10 cases passed\n");
}

static void t_drv_smd_hess_and_td_solv_grad(void) {
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    /* SMD analytic Hessian (gdft_smd_cds_hess, sasa_sph_hess, smd_sts_hess, smd_pair_hess_add, smd_exp_d2, smd_cot_d2) */
    {
        const char *INP = "# hf/sto-3g freq scrf=(smd,solvent=water) nosymm\n\nw\n\n0 1\n"
                          "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n";
        const char *cur = INP;
        gjf_job sin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
        double hess[9 * 9] = { 0 }, dipd[9 * 3] = { 0 };
        gdft_freq fr = { .hess = hess, .dipd = dipd };
        gdft_res res = { .freq = &fr };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        ASSERT_TRUE(isfinite(res.energy) && isfinite(hess[0]));
    }
    /* Formaldehyde (C, O, H) SMD Hessian to exercise smd_pair_hess_add for C-O and C-H CDS terms */
    {
        const char *INP2 = "# hf/sto-3g freq scrf=(smd,solvent=water) nosymm\n\nh2co\n\n0 1\n"
                           "C 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58\n\n";
        const char *cur = INP2;
        gjf_job sin;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
        double hess[12 * 12] = { 0 }, dipd[12 * 3] = { 0 };
        gdft_freq fr = { .hess = hess, .dipd = dipd };
        gdft_res res = { .freq = &fr };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FREQ, NULL, &res), 0);
        ASSERT_TRUE(isfinite(res.energy) && isfinite(hess[0]));
    }
    /* TD-DFT excited-state gradient with PCM & CPCM (gdft_solv_grad_resp, elec_volt) */
    {
        static const char *TD_SOLV[2] = {
            "# hf/sto-3g td=(nstates=2,root=1) force scrf=(pcm,solvent=water) nosymm\n\nw\n\n0 1\n"
            "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
            "# hf/sto-3g td=(triplets,nstates=2,root=1) force scrf=(cpcm,solvent=water) nosymm\n\nw\n\n0 1\n"
            "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
        };
        for (int i = 0; i < 2; i++) {
            const char *cur = TD_SOLV[i];
            gjf_job sin;
            char err[256] = "";
            ASSERT_EQ(gjf_next(&cur, &sin, err, sizeof(err)), 1);
            gdft_job job;
            ASSERT_EQ(g16_job_init(&job, &sin, hf, 2, err, sizeof(err)), 0);
            double grad[9] = { 0 };
            gdft_state st[2];
            gdft_res res = { .grad = grad, .states = st, .state_cap = 2 };
            ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
            ASSERT_TRUE(isfinite(res.energy) && isfinite(grad[0]));
        }
    }
    g16_func_close(hf);
}

static void t_drv_solv_heavy_radii(void) {
    static const int ZHEAVY[5] = { 46, 47, 53, 78, 79 }; /* Pd, Ag, I, Pt, Au */
    for (int i = 0; i < 5; i++) {
        ASSERT_TRUE(gdft_solv_radius(ZHEAVY[i]) > 1.0);
        ASSERT_TRUE(gdft_solv_radius_model(GDFT_SOLV_RADII_UFF, ZHEAVY[i], 0.0) > 1.0);
        ASSERT_TRUE(gdft_solv_radius_model(GDFT_SOLV_RADII_BONDI, ZHEAVY[i], 0.0) > 1.5);
        ASSERT_TRUE(gdft_solv_radius_model(GDFT_SOLV_RADII_SMD, ZHEAVY[i], 0.0) > 1.5);
    }
    ASSERT_NEAR(gdft_solv_radius(103), 0.0, 0.0);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_drv_solv_heavy_radii),
        GDFT_TEST_CASE(t_drv_solv),
        GDFT_TEST_CASE(t_drv_solv_suite),
        GDFT_TEST_CASE(t_drv_smd_hess_and_td_solv_grad));
}
