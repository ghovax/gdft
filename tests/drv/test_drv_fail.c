/* Fail-loud, convergence-cap, and density-fitting cap driver tests. */
#include "gdft.h"
#include "gdft/gdft_api.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ANG 1.8897261246257702

static const int WATER_Z[3] = { 8, 1, 1 };
static const double WATER_XYZ[9] = {
    0.0, 0.0, 0.1173 * ANG,
    0.0, 0.7572 * ANG, -0.4692 * ANG,
    0.0, -0.7572 * ANG, -0.4692 * ANG,
};

static gdft_mol_spec make_water(const char *basis) {
    gdft_mol_spec m = { 0 };
    m.natm = 3;
    m.z = WATER_Z;
    m.xyz = WATER_XYZ;
    m.basis = basis;
    return m;
}

static void t_drv_cphf_caps(void) {
    gdft_mol_spec m = make_water("sto-3g");
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    gdft_func_handle *f = gdft_func_open(GDFT_FUNC_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    int ncore[3] = { 0 };
    char err[256] = "";
    gdft_job job;
    ASSERT_EQ(gdft_job_setup(&job, &m, &scf, f, 2, ncore, err, sizeof(err)), 0);
    job.cphf_conv = 1e10;
    gdft_freq freq = { 0 };
    gdft_res res = { .freq = &freq };
    ASSERT_EQ(gdft_job_run(&job, GDFT_POLAR, NULL, &res), 0);
    ASSERT_TRUE(res.scf_unconv == 0);
    if (!res.scf_unconv)
        ASSERT_TRUE(isfinite(freq.polar[4]) && freq.polar[4] < 1.0);
    gdft_func_close(f);
}

static void t_drv_dfit_caps(void) {
    gdft_mol_spec m = make_water("sto-3g");
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    gdft_func_handle *f = gdft_func_open(GDFT_FUNC_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    int ncore[3] = { 0 };
    char err[256] = "";
    gdft_job job;
    ASSERT_EQ(gdft_job_setup(&job, &m, &scf, f, 2, ncore, err, sizeof(err)), 0);
    gdft_res r0 = { 0 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &r0), 0);
    ASSERT_TRUE(r0.scf_unconv == 0);
    const double e_ref = r0.energy;

    job.dfit_tol = 1.0;
    gdft_res r1 = { 0 };
    const int s1 = gdft_job_run(&job, GDFT_SP, NULL, &r1);
    ASSERT_TRUE(s1 != 0 || r1.scf_unconv || fabs(r1.energy - e_ref) > 1e-3);

    job.dfit_tol = 0.0;
    job.dfit_metric_tol = 0.99;
    gdft_res r2 = { 0 };
    const int s2 = gdft_job_run(&job, GDFT_SP, NULL, &r2);
    ASSERT_TRUE(s2 != 0 || r2.scf_unconv || fabs(r2.energy - e_ref) > 1e-3);
    gdft_func_close(f);
}

static void t_drv_fail_loud(void) {
    static const int H2_Z[2] = { 1, 1 };
    static const double H2_XYZ[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.74 * ANG };
    gdft_mol_spec m = { .natm = 2, .z = H2_Z, .xyz = H2_XYZ, .basis = "sto-3g" };
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    gdft_func_handle *fhf = gdft_func_open(GDFT_FUNC_HF);
    ASSERT_TRUE(fhf != NULL);
    if (!fhf)
        return;
    int ncore[2] = { 0 };
    char err[256] = "";
    gdft_job jr;
    ASSERT_EQ(gdft_job_setup(&jr, &m, &scf, fhf, 2, ncore, err, sizeof(err)), 0);
    double hess[36] = { 0 }, dipd[18] = { 0 }, grad[6] = { 0 };
    gdft_freq fq = { .hess = hess, .dipd = dipd };
    gdft_state st[2];
    gdft_res rr = { .freq = &fq, .grad = grad, .states = st, .state_cap = 2 };
    jr.nstates = 1;
    ASSERT_EQ(gdft_job_run(&jr, GDFT_FREQ, NULL, &rr), 0);
    ASSERT_EQ(gdft_job_run(&jr, GDFT_POLAR, NULL, &rr), 0);
    ASSERT_EQ(gdft_job_run(&jr, GDFT_TDA, NULL, &rr), 0);
    ASSERT_EQ(gdft_job_run(&jr, GDFT_RPA, NULL, &rr), 0);
    ASSERT_EQ(gdft_job_run(&jr, GDFT_STAB, NULL, &rr), 0);
    gdft_func_close(fhf);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_drv_cphf_caps),
        GDFT_TEST_CASE(t_drv_dfit_caps),
        GDFT_TEST_CASE(t_drv_fail_loud));
}
