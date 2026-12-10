/* Tests for the orthogonal C API, composable workflow engine, and upfront validation. */
#include "g16.h"
#include "gdft/gdft_api.h"
#include "test.h"
#include <math.h>
#include <string.h>

static const int H2O_Z[3] = { 8, 1, 1 };
static const double H2O_XYZ[9] = {
    0.0, 0.0, 0.0,
    0.0, 1.430522676, 1.109269235,
    0.0, -1.430522676, 1.109269235
};

static const int H2_Z[2] = { 1, 1 };
static const double H2_XYZ[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 1.6 };

static gdft_mol_spec make_h2o(const char *basis) {
    gdft_mol_spec m = { 0 };
    m.natm = 3;
    m.z = H2O_Z;
    m.xyz = H2O_XYZ;
    m.charge = 0;
    m.spin = 0;
    m.basis = basis;
    return m;
}

static void t_lookup_tables(void) {
    ASSERT_TRUE(gdft_basis_exists("sto-3g") == 1);
    ASSERT_TRUE(gdft_basis_exists("def2-svp") == 1);
    ASSERT_TRUE(gdft_basis_exists("nonexistent_basis_xyz") == 0);
    ASSERT_TRUE(gdft_func_exists("b3lyp") == 1);
    ASSERT_TRUE(gdft_func_exists("pbe0") == 1);
    ASSERT_TRUE(gdft_func_exists("hf") == 1);
    ASSERT_TRUE(gdft_func_exists("fake_xc_xyz") == 0);
    ASSERT_TRUE(gdft_solvent_exists("water") == 1);
    ASSERT_TRUE(gdft_solvent_exists("acetonitrile") == 1);
    ASSERT_TRUE(gdft_solvent_exists("fake_solv_xyz") == 0);
}

static void t_validate_adversarial(void) {
    gdft_diag d = { 0 };
    gdft_mol_spec m = make_h2o("sto-3g");
    ASSERT_TRUE(gdft_validate_mol(&m, &d) == GDFT_OK);

    /* NULL / empty / bad Z / non-finite / overlapping atoms */
    ASSERT_TRUE(gdft_validate_mol(NULL, &d) == GDFT_ERR_NULL);

    gdft_mol_spec empty = m;
    empty.natm = 0;
    ASSERT_TRUE(gdft_validate_mol(&empty, &d) == GDFT_ERR_GEOM_EMPTY);

    int bad_z[3] = { 8, 0, 1 };
    gdft_mol_spec mz = m;
    mz.z = bad_z;
    ASSERT_TRUE(gdft_validate_mol(&mz, &d) == GDFT_ERR_ATOM_Z);

    int bad_z2[3] = { 8, 119, 1 };
    mz.z = bad_z2;
    ASSERT_TRUE(gdft_validate_mol(&mz, &d) == GDFT_ERR_ATOM_Z);

    double nan_xyz[9];
    memcpy(nan_xyz, H2O_XYZ, sizeof(nan_xyz));
    nan_xyz[4] = NAN;
    gdft_mol_spec mnan = m;
    mnan.xyz = nan_xyz;
    ASSERT_TRUE(gdft_validate_mol(&mnan, &d) == GDFT_ERR_GEOM_NONFINITE);

    double ov_xyz[9] = { 0, 0, 0, 0, 0, 0.05, 0, 1.5, 1.0 };
    gdft_mol_spec mov = m;
    mov.xyz = ov_xyz;
    ASSERT_TRUE(gdft_validate_mol(&mov, &d) == GDFT_ERR_GEOM_OVERLAP);

    /* Charge / spin parity */
    gdft_mol_spec mspin = m;
    mspin.charge = 1; /* 9 electrons, spin=0 invalid */
    ASSERT_TRUE(gdft_validate_mol(&mspin, &d) == GDFT_ERR_CHARGE_SPIN);

    mspin.charge = 0;
    mspin.spin = 12; /* spin > nelec */
    ASSERT_TRUE(gdft_validate_mol(&mspin, &d) == GDFT_ERR_CHARGE_SPIN);

    mspin.charge = 10; /* 0 electrons */
    mspin.spin = 0;
    ASSERT_TRUE(gdft_validate_mol(&mspin, &d) == GDFT_ERR_CHARGE_SPIN);

    /* Method / XC / solvent / grid / parameter incompatibilities */
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    gdft_mol_spec open_m = m;
    open_m.charge = 1;
    open_m.spin = 1;
    scf.method = GDFT_METHOD_RHF;
    ASSERT_TRUE(gdft_validate_scf(&open_m, &scf, &d) == GDFT_ERR_METHOD_COMPAT);

    scf.method = GDFT_METHOD_RHF;
    scf.xc = "b3lyp";
    ASSERT_TRUE(gdft_validate_scf(&m, &scf, &d) == GDFT_ERR_METHOD_COMPAT);

    scf.method = GDFT_METHOD_RKS;
    scf.xc = "";
    ASSERT_TRUE(gdft_validate_scf(&m, &scf, &d) == GDFT_ERR_FUNC);

    scf.xc = "b3lyp";
    scf.grid_level = 12;
    ASSERT_TRUE(gdft_validate_scf(&m, &scf, &d) == GDFT_ERR_GRID);

    scf.grid_level = 0;
    scf.conv_tol = -1e-6;
    ASSERT_TRUE(gdft_validate_scf(&m, &scf, &d) == GDFT_ERR_PARAM);

    scf.conv_tol = 0.0;
    scf.solv_model = GDFT_SOLV_IEFPCM;
    scf.solvent = "";
    scf.solv_eps = 0.5;
    ASSERT_TRUE(gdft_validate_scf(&m, &scf, &d) == GDFT_ERR_SOLVENT);

    /* Post-HF bounds & compatibility */
    gdft_scf_cfg_default(&scf);
    scf.method = GDFT_METHOD_RKS;
    scf.xc = "b3lyp";
    gdft_mp2_cfg mp2 = { 0 };
    ASSERT_TRUE(gdft_validate_mp2(&m, &scf, &mp2, &d) == GDFT_ERR_METHOD_COMPAT);

    scf.method = GDFT_METHOD_RHF;
    scf.xc = NULL;
    mp2.frozen = 5; /* H2O has 5 occupied orbitals -> frozen >= nocc invalid */
    ASSERT_TRUE(gdft_validate_mp2(&m, &scf, &mp2, &d) == GDFT_ERR_POSTHF_BOUNDS);

    gdft_cc_cfg cc = { .kind = GDFT_CC_CCSD, .frozen = 5 };
    ASSERT_TRUE(gdft_validate_cc(&m, &scf, &cc, &d) == GDFT_ERR_POSTHF_BOUNDS);

    gdft_cas_cfg cas = { .nelecas = 6, .ncas = 2 }; /* 6 > 2*2 */
    ASSERT_TRUE(gdft_validate_cas(&m, &scf, &cas, &d) == GDFT_ERR_POSTHF_BOUNDS);

    gdft_td_cfg td = { .nstates = 0 };
    ASSERT_TRUE(gdft_validate_td(&m, &scf, &td, &d) == GDFT_ERR_PARAM);

    /* IRC without TS/Hessian */
    gdft_irc_cfg irc;
    gdft_irc_cfg_default(&irc);
    ASSERT_TRUE(gdft_validate_irc(&m, &scf, &irc, 0, &d) == GDFT_ERR_WORKFLOW);
    ASSERT_TRUE(gdft_validate_irc(&m, &scf, &irc, 1, &d) == GDFT_OK);

    /* Workflow DAG validation: empty, duplicate IDs, cycle, IRC without TS */
    gdft_wf_plan plan = { .mol = &m, .default_scf = &scf, .steps = NULL, .nsteps = 0 };
    ASSERT_TRUE(gdft_validate_workflow(&plan, &d) == GDFT_ERR_WORKFLOW);

    gdft_wf_step dup_steps[2] = {
        { .id = "s1", .kind = GDFT_STEP_SCF, .depends_on = GDFT_DEP_NONE },
        { .id = "s1", .kind = GDFT_STEP_GRAD, .depends_on = 0 },
    };
    plan.steps = dup_steps;
    plan.nsteps = 2;
    ASSERT_TRUE(gdft_validate_workflow(&plan, &d) == GDFT_ERR_WORKFLOW);

    gdft_wf_step cyc_steps[2] = {
        { .id = "a", .kind = GDFT_STEP_SCF, .depends_on = 1 },
        { .id = "b", .kind = GDFT_STEP_GRAD, .depends_on = 0 },
    };
    plan.steps = cyc_steps;
    ASSERT_TRUE(gdft_validate_workflow(&plan, &d) == GDFT_ERR_WORKFLOW);

    gdft_wf_step bad_irc[2] = {
        { .id = "opt", .kind = GDFT_STEP_OPT, .depends_on = GDFT_DEP_NONE },
        { .id = "irc", .kind = GDFT_STEP_IRC, .depends_on = 0 },
    };
    plan.steps = bad_irc;
    ASSERT_TRUE(gdft_validate_workflow(&plan, &d) == GDFT_ERR_WORKFLOW);

    /* Legacy gdft_job_run must also reject malformed jobs upfront */
    gdft_job bad_job = { 0 };
    gdft_res res = { 0 };
    ASSERT_TRUE(gdft_job_run(&bad_job, GDFT_SP, NULL, &res) == -1);
}

static void t_exec_orthogonal_methods(void) {
    gdft_mol_spec m = make_h2o("sto-3g");
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    scf.nthreads = 2;
    gdft_diag d = { 0 };

    /* SCF */
    gdft_mf_res mf = { 0 };
    ASSERT_TRUE(gdft_exec_scf(&m, &scf, NULL, &mf, &d) == GDFT_OK);
    ASSERT_TRUE(mf.converged == 1);
    ASSERT_TRUE(fabs(mf.e_tot - (-74.96314992)) < 1e-5);
    ASSERT_TRUE(mf.nao == 7 && mf.nmo == 7 && mf.nalpha == 5 && mf.nbeta == 5);
    ASSERT_TRUE(mf.mo_energy != NULL && mf.mo_coeff != NULL && mf.dm != NULL);

    /* Gradient reusing in-memory mf checkpoint */
    gdft_grad_res gr = { 0 };
    ASSERT_TRUE(gdft_exec_grad(&m, &scf, &mf, NULL, &gr, &d) == GDFT_OK);
    ASSERT_TRUE(gr.converged == 1 && gr.grad != NULL);
    ASSERT_TRUE(gr.grad_max > 1e-3);
    gdft_grad_res_free(&gr);

    /* Hessian + harmonic analysis + thermochemistry */
    gdft_hess_cfg hcfg;
    gdft_hess_cfg_default(&hcfg);
    gdft_hess_res hr = { 0 };
    ASSERT_TRUE(gdft_exec_hess(&m, &scf, &mf, &hcfg, &hr, &d) == GDFT_OK);
    ASSERT_TRUE(hr.converged == 1 && hr.nmode == 3 && hr.zpe > 0.01);
    ASSERT_TRUE(hr.freq_cm[0] > 1500.0 && hr.freq_cm[2] > 4000.0);
    gdft_hess_res_free(&hr);

    /* MP2 */
    gdft_mp2_cfg mcfg = { .frozen = 0, .density_fit = 1 };
    gdft_mp2_res mres = { 0 };
    ASSERT_TRUE(gdft_exec_mp2(&m, &scf, &mf, &mcfg, &mres, &d) == GDFT_OK);
    ASSERT_TRUE(fabs(mres.e_corr - (-0.03555808)) < 1e-5);
    gdft_mp2_res_free(&mres);

    /* CCSD & CCSD(T) */
    gdft_cc_cfg ccfg = { .kind = GDFT_CC_CCSD, .frozen = 0 };
    gdft_cc_res cres = { 0 };
    ASSERT_TRUE(gdft_exec_cc(&m, &scf, &mf, &ccfg, &cres, &d) == GDFT_OK);
    ASSERT_TRUE(fabs(cres.e_corr - (-0.04945)) < 1e-4);
    gdft_cc_res_free(&cres);

    /* TDA */
    gdft_td_cfg tcfg;
    gdft_td_cfg_default(&tcfg);
    tcfg.tda = 1;
    tcfg.nstates = 2;
    gdft_td_res tres = { 0 };
    ASSERT_TRUE(gdft_exec_td(&m, &scf, &mf, &tcfg, &tres, &d) == GDFT_OK);
    ASSERT_TRUE(tres.converged == 1 && tres.nstates == 2 && tres.exc_ha[0] > 0.4);
    gdft_td_res_free(&tres);

    /* Stability */
    gdft_stab_cfg stcfg = { .opt_wfn = 0 };
    gdft_stab_res stres = { 0 };
    ASSERT_TRUE(gdft_exec_stab(&m, &scf, &mf, &stcfg, &stres, &d) == GDFT_OK);
    ASSERT_TRUE(stres.unstable == 0);
    gdft_stab_res_free(&stres);

    /* Properties (NMR) */
    gdft_prop_cfg pcfg = { .flags = GDFT_PROP_NMR };
    gdft_prop_res pres = { 0 };
    ASSERT_TRUE(gdft_exec_prop(&m, &scf, &mf, &pcfg, &pres, &d) == GDFT_OK);
    ASSERT_TRUE(pres.nmr_iso != NULL && pres.mulliken != NULL);
    gdft_prop_res_free(&pres);

    gdft_mf_res_free(&mf);
}

static void t_exec_composable_workflow(void) {
    gdft_mol_spec m = { .natm = 2, .z = H2_Z, .xyz = H2_XYZ, .charge = 0, .spin = 0, .basis = "sto-3g" };
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    scf.nthreads = 2;
    gdft_hess_cfg hcfg;
    gdft_hess_cfg_default(&hcfg);
    gdft_mp2_cfg mp2cfg = { .frozen = 0, .density_fit = 1 };

    /* Composable branching DAG: opt -> freq AND opt -> mp2 */
    gdft_wf_step steps[3] = {
        { .id = "opt", .kind = GDFT_STEP_OPT, .depends_on = GDFT_DEP_NONE, .pass_geom = 1, .pass_wfn = 1 },
        { .id = "freq", .kind = GDFT_STEP_HESS, .depends_on = 0, .pass_geom = 1, .pass_wfn = 1, .hess = &hcfg },
        { .id = "mp2", .kind = GDFT_STEP_MP2, .depends_on = 0, .pass_geom = 1, .pass_wfn = 1, .mp2 = &mp2cfg },
    };
    gdft_wf_plan plan = { .mol = &m, .default_scf = &scf, .steps = steps, .nsteps = 3 };
    gdft_wf_res out = { 0 };
    gdft_diag d = { 0 };

    ASSERT_TRUE(gdft_exec_workflow(&plan, &out, &d) == GDFT_OK);
    ASSERT_TRUE(out.completed == 3);
    ASSERT_TRUE(out.steps[0].converged == 1);
    ASSERT_TRUE(out.steps[1].hess.nmode == 1 && out.steps[1].hess.nimag == 0);
    ASSERT_TRUE(out.steps[1].hess.freq_cm[0] > 4000.0);
    ASSERT_TRUE(out.steps[2].mp2.e_corr < -0.01);
    ASSERT_TRUE(out.steps[2].mp2.e_tot < out.steps[0].e_tot);
    gdft_wf_res_free(&out);
}


static void t_g16_api_reuse(void) {
    /* Valid in-memory G16 parse and execution */
    const char *gjf = "#P HF/STO-3G SP\n\nh2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n";
    gjf_job parsed = { 0 };
    gdft_diag d = { 0 };
    ASSERT_TRUE(g16_parse_mem(gjf, &parsed, &d) == GDFT_OK);
    ASSERT_TRUE(parsed.natm == 2 && parsed.charge == 0 && parsed.mult == 1);

    char *log = NULL;
    size_t len = 0;
    ASSERT_TRUE(g16_run_gjf_mem(gjf, &log, &len, &d) == GDFT_OK);
    ASSERT_TRUE(log != NULL && len > 0 && strstr(log, "Normal termination") != NULL);
    free(log);

    /* Adversarial malformed GJF rejected cleanly */
    ASSERT_TRUE(g16_parse_mem("", &parsed, &d) == GDFT_ERR_NULL);
    ASSERT_TRUE(g16_parse_mem("#P NOT_A_METHOD/STO-3G\n\nbad\n\n0 1\nH 0 0 0\n\n", &parsed, &d) == GDFT_ERR_WORKFLOW);

    /* Zero-waste wavefunction checkpoint reuse across consecutive scan geometries */
    double xyz1[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 1.40 };
    double xyz2[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 1.42 };
    gdft_mol_spec m1 = { .natm = 2, .z = H2_Z, .xyz = xyz1, .basis = "def2-svp" };
    gdft_mol_spec m2 = { .natm = 2, .z = H2_Z, .xyz = xyz2, .basis = "def2-svp" };
    gdft_scf_cfg scf;
    gdft_scf_cfg_default(&scf);
    scf.nthreads = 2;

    gdft_mf_res mf1 = { 0 }, mf2_cold = { 0 }, mf2_warm = { 0 };
    ASSERT_TRUE(gdft_exec_scf(&m1, &scf, NULL, &mf1, &d) == GDFT_OK);
    ASSERT_TRUE(gdft_exec_scf(&m2, &scf, NULL, &mf2_cold, &d) == GDFT_OK);
    ASSERT_TRUE(gdft_exec_scf(&m2, &scf, &mf1.ckpt, &mf2_warm, &d) == GDFT_OK);
    ASSERT_TRUE(fabs(mf2_cold.e_tot - mf2_warm.e_tot) < 1e-8);
    ASSERT_TRUE(mf2_warm.iters <= mf2_cold.iters);

    gdft_mf_res_free(&mf1);
    gdft_mf_res_free(&mf2_cold);
    gdft_mf_res_free(&mf2_warm);
}

static void t_job_init_defaults(void) {
    gdft_job j;
    gdft_job_init(&j);
    ASSERT_TRUE(j.grid_prune_tol == 1e-12);
    ASSERT_TRUE(j.xc_ao_cut == 1e-10);
    ASSERT_TRUE(j.xc_dens_cut == 1e-12);
    ASSERT_TRUE(j.xc_fxc_cut == 1e-8);
    ASSERT_TRUE(j.scf_err == 1e-7);
    ASSERT_TRUE(j.scf_e_tol == 1e-10);
    ASSERT_TRUE(j.scf_maxit == 128);
    ASSERT_TRUE(j.scf_diis_max == 16);
    ASSERT_TRUE(j.scf_diis_cmax == 10.0);
    ASSERT_TRUE(j.scf_inc_max == 16);
    ASSERT_TRUE(j.dfit_tol == 1e-11);
    ASSERT_TRUE(j.dfit_metric_tol == 1e-10);
    ASSERT_TRUE(j.dfit_grad_tol == 1e-11);
    ASSERT_TRUE(j.cosx_screen_tol == 1e-8);
    ASSERT_TRUE(j.becke_cut == 1e-14);
    ASSERT_TRUE(j.int_basistransform == 1e-7);
    ASSERT_TRUE(j.cc_diis_max == 8);
    ASSERT_TRUE(j.cc_schwarz_tol == 1e-12);
    ASSERT_TRUE(j.cphf_maxit == 64);
    ASSERT_TRUE(j.cphf_tol == 1e-9);
    ASSERT_TRUE(j.td_tol == 1e-7);
    ASSERT_TRUE(j.td_conv == 1e-7);
    ASSERT_TRUE(j.td_maxit == 64);
    ASSERT_TRUE(j.nmr_tol == 1e-9);
    ASSERT_TRUE(j.cas_maxit == 64);
    ASSERT_TRUE(j.scan_maxit == 32);
    ASSERT_TRUE(j.scan_gtol == 1e-4);
    ASSERT_TRUE(j.opt_conv == 1.0);
    ASSERT_TRUE(j.pbc_nk == 1);
    ASSERT_TRUE(j.marij_cell_h == 2.0);
    ASSERT_TRUE(j.marij_ws[0] == 2.50 && j.marij_ws[4] == 4.75);
}

int main(void) {
    t_job_init_defaults();
    t_lookup_tables();
    t_validate_adversarial();
    t_exec_orthogonal_methods();
    t_exec_composable_workflow();
    t_g16_api_reuse();
    return _gdft_nfail != 0;
}
