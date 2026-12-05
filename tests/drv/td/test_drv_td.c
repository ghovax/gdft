/* TDDFT / TDA excited-state and excited-gradient driver tests. */
#include "drv_test.h"

static void t_drv_td(void) {
    g16_func *hf = g16_func_open(GJF_HF);
    ASSERT_TRUE(hf != NULL);
    if (!hf)
        return;
    load_water_input("# td hf/def2svp", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, hf, 2, ERR, sizeof(ERR)), 0);
    static const double TDA_F[3] = { 0.0228, 0.0, 0.1040 }, RPA_F[3] = { 0.0236, 0.0, 0.0979 };
    for (int rpa = 0; rpa < 2; rpa++) {
        gdft_state states[3];
        gdft_res res = { .states = states, .state_cap = 3 };
        ASSERT_EQ(gdft_job_run(&job, rpa ? GDFT_RPA : GDFT_TDA, NULL, &res), 0);
        ASSERT_TRUE(res.has_osc);
        for (int s = 0; s < 3; s++) {
            ASSERT_NEAR(states[s].osc, rpa ? RPA_F[s] : TDA_F[s], 5e-4);
            double len2 = 0.0, norm = 0.0;
            for (int k = 0; k < 3; k++)
                len2 += states[s].dip[k] * states[s].dip[k];
            ASSERT_NEAR(states[s].osc, 2.0 / 3.0 * states[s].ha * len2, 1e-6);
            ASSERT_TRUE(states[s].ncont > 0);
            for (int k = 0; k < states[s].ncont; k++) {
                const gdft_excont *c = &states[s].cont[k];
                ASSERT_TRUE(c->occ < 5 && c->virt >= 5 && (rpa || !c->deexc) && fabs(c->coeff) > GDFT_EXC_CUT);
                norm += (c->deexc ? -1.0 : 1.0) * c->coeff * c->coeff;
            }
            ASSERT_TRUE(norm > 0.4 && norm < 0.501);
        }
    }
    /* without dipole integrals the energies stay and the strengths are not claimed */
    gdft_cint bare = *job.ci;
    bare.r = 0;
    job.ci = &bare;
    gdft_state states[3];
    gdft_res res = { .states = states, .state_cap = 3 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_TDA, NULL, &res), 0);
    ASSERT_TRUE(!res.has_osc && res.n_ex > 0);
    g16_func_close(hf);
}

/* water B3LYP/def2SVP, singlets and triplets together, density-fitted PySCF on a dense grid */
static void functional_roots_cover_spins(const g16_func *f) {
    load_water_input("# b3lyp/def2svp td=(50-50,nstates=3)", 0);
    gdft_job job;
    /* functional energies move with the thread count by more than the tolerance; the references are at one */
    ASSERT_EQ(g16_job_init(&job, &in, f, 1, ERR, sizeof(ERR)), 0);
    static const double EV[6] = { 6.9213, 7.5982, 8.9191, 9.0380, 9.5268, 9.8693 };
    static const int MULT[6] = { 3, 1, 3, 3, 1, 1 };
    gdft_state states[6];
    gdft_res res = { .states = states, .state_cap = 6 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &res), 0);
    ASSERT_EQ(res.n_ex, 6);
    ASSERT_EQ(res.td_unconv, 0);
    for (int s = 0; s < res.n_ex; s++) {
        ASSERT_NEAR(states[s].ha * 27.211386245988, EV[s], 1e-3);
        ASSERT_EQ(states[s].mult, MULT[s]);
        if (MULT[s] == 3)
            ASSERT_TRUE(states[s].osc == 0.0);
    }
    ASSERT_NEAR(states[5].osc, 0.0784, 5e-4);
    /* a smaller buffer keeps the lowest states */
    gdft_state low[2];
    gdft_res cut = { .states = low, .state_cap = 2 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &cut), 0);
    ASSERT_EQ(cut.n_ex, 2);
    ASSERT_NEAR(low[1].ha, states[1].ha, 1e-6);
}

/* the excited-state gradient (total minus ground) against central differences of the excitation energy, with the
 * core of the default and with most of the occupied orbitals frozen */
static void root_grad_matches_differences(const g16_func *f, int most, const char *lab) {
    load_water_input("# b3lyp/def2svp", 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    job.scf_err = 2e-5;
    double xyz[9], ground[9], root[9];
    memcpy(xyz, job.xyz, sizeof(xyz));
    job.xyz = xyz;
    gdft_state st[3];
    gdft_res a = { .grad = ground, .states = st, .state_cap = 3 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &a), 0);
    static const int COMP[3] = { 1, 4, 5 };
    const int FROZEN[2] = { 1, most };
    for (int n = 0; n < 2; n++) {
        job.nfrozen = FROZEN[n], job.root = 1;
        gdft_res b = { .grad = root, .states = st, .state_cap = 3 };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &b), 0);
        ASSERT_NEAR(b.energy_root, b.energy + st[0].ha, 1e-8);
        for (int k = 0; k < st[0].ncont; k++)
            ASSERT_TRUE(st[0].cont[k].occ >= FROZEN[n] && st[0].cont[k].occ < 5);
        job.root = 0;
        double worst = 0.0;
        for (int k = 0; k < 3; k++) {
            const int c = COMP[k];
            const double keep = xyz[c];
            double omega[2];
            for (int s = 0; s < 2; s++) {
                xyz[c] = keep + (s ? 5e-3 : -5e-3);
                gdft_res e = { .states = st, .state_cap = 3 };
                ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &e), 0);
                omega[s] = st[0].ha;
            }
            xyz[c] = keep;
            worst = fmax(worst, fabs(root[c] - ground[c] - (omega[1] - omega[0]) / 1e-2));
        }
        printf("excited gradient, %s %d frozen: %.2e\n", lab, FROZEN[n], worst);
        ASSERT_TRUE(worst < 2e-3);
    }
}

/* water HF/STO-3G on its first excited singlet: the optimization lowers the state energy to a stationary point */

static void t_drv_td_suite(void) {
    static const char *const ROUTES[] = {
        "#p td(nstates=3) hf/6-31g",
        "#p td(nstates=3) b3lyp/6-31g",
        "#p tda(nstates=3) pbe0/6-31g",
        "#p td(triplets,nstates=3) b3lyp/6-31g",
        "#p td(nstates=3) pbe0/6-31g",
        "#p tda(nstates=3) pbe/sto-3g",
        "#p td(nstates=3) b3lyp/sto-3g",
        "#p td(nstates=3) pbe0/sto-3g",
        "#p tda(triplets,nstates=3) hf/6-31g",
        "#p tda(nstates=3) b3lyp/sto-3g",
    };
    static const char *const GEOMS[] = {
        "0 1\nH 0 0 0\nH 0 0 0.74",
        "0 1\nLi 0 0 0\nH 0 0 1.60",
        "1 1\nHe 0 0 0\nH 0 0 0.77",
        "0 1\nH 0 0 0\nF 0 0 0.92",
        "0 1\nC 0 0 0\nO 0 0 1.13",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nN 0 0 0\nN 0 0 1.10",
        "0 1\nC 0 0 0\nO 0 0 1.21\nH 0 0.94 -0.58\nH 0 -0.94 -0.58",
        "0 1\nC 0 0 -0.67\nC 0 0 0.67\nH 0.93 0 -1.24\nH -0.93 0 -1.24\nH 0.93 0 1.24\nH -0.93 0 1.24",
        "0 1\nH 0 0 -1.06\nC 0 0 0\nN 0 0 1.16",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\ntd exp\n\n%s\n\n", ROUTES[i], GEOMS[i]);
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
        gdft_state st[3];
        gdft_res res = { .states = st, .state_cap = 3 };
        const int td_rc = gdft_job_run(&job, job.root_tda ? GDFT_TDA : GDFT_RPA, NULL, &res);
        if (td_rc)
            printf("TD FAIL i=%d route=%s\n", i, ROUTES[i]);
        ASSERT_EQ(td_rc, 0);
        ASSERT_EQ(res.scf_unconv, 0);
        ASSERT_TRUE(res.n_ex >= 1 && isfinite(st[0].ha) && st[0].ha > 0.0);
        g16_func_close(fn);
    }
    /* Analytic excited-state gradient vs FD across 10 varied molecules/methods */
    static const char *const GRAD_ROUTES[] = {
        "#p force td(root=1) hf/6-31g",
        "#p force td(root=1) b3lyp/6-31g",
        "#p force tda(root=1) b3lyp/6-31g",
        "#p force td(root=1) pbe0/6-31g",
        "#p force td(root=1) blyp/6-31g",
        "#p force td(root=1) pbe/6-31g",
        "#p force td(root=2) b3lyp/6-31g",
        "#p force td(root=1) hf/sto-3g",
        "#p force td(root=1) b3lyp/sto-3g",
        "#p force tda(root=1) pbe0/sto-3g",
    };
    static const char *const GRAD_GEOMS[] = {
        "0 1\nH 0 0 0\nH 0 0 0.85",
        "0 1\nLi 0 0 0\nH 0 0 1.65",
        "0 1\nLi 0 0 0\nH 0 0 1.65",
        "1 1\nHe 0 0 0\nH 0 0 0.85",
        "0 1\nH 0 0 0\nF 0 0 0.95",
        "0 1\nH 0 0 0\nH 0 0 0.85",
        "0 1\nLi 0 0 0\nH 0 0 1.65",
        "0 1\nC 0 0 0\nO 0 0 1.15",
        "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47",
        "0 1\nN 0 0 0\nN 0 0 1.12",
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\ntd grad\n\n%s\n\n", GRAD_ROUTES[i], GRAD_GEOMS[i]);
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
        job.scf_err = 1e-6;
        const int nx = 3 * job.natm;
        double grad[9] = { 0 }, xyz[9];
        memcpy(xyz, job.xyz, (size_t)nx * sizeof(double));
        gdft_state st[4];
        gdft_res res = { .grad = grad, .states = st, .state_cap = 4 };
        ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &res), 0);
        ASSERT_EQ(res.scf_unconv, 0);
        const double h = 5e-3;
        const int q = nx - 1;
        const double x0 = xyz[q];
        double ep = 0.0, em = 0.0;
        for (int dir = -1; dir <= 1; dir += 2) {
            xyz[q] = x0 + (double)dir * h;
            gdft_job dj = job;
            dj.xyz = xyz;
            gdft_state dst[4];
            gdft_res dr = { .states = dst, .state_cap = 4 };
            ASSERT_EQ(gdft_job_run(&dj, job.root_tda ? GDFT_TDA : GDFT_RPA, NULL, &dr), 0);
            ASSERT_EQ(dr.scf_unconv, 0);
            const double etot = dr.energy + dst[job.root - 1].ha;
            if (dir > 0)
                ep = etot;
            else
                em = etot;
        }
        const double fd = (ep - em) / (2.0 * h);
        if (fabs(grad[q] - fd) >= 5e-3)
            printf("TD GRAD DIFF i=%d route=%s an=%.6f fd=%.6f\n", i, GRAD_ROUTES[i], grad[q], fd);
        ASSERT_NEAR(grad[q], fd, 5e-3);
        g16_func_close(fn);
    }
    printf("td_suite: 10 excitation + 10 gradient FD cases passed\n");
}

/* Cholesky of hess + shift I, n <= 15: fails exactly when an eigenvalue lies below -shift. */

static void t_drv_td_restart(const g16_func *f) {
    /* Request enough roots on H2O/def2-SVP to trigger Davidson thick-restart (rotate_rows) */
    load_water_input("# b3lyp/def2svp td=(nstates=8) nosymm", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    gdft_state st[8];
    gdft_res res = { .states = st, .state_cap = 8 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &res), 0);
    ASSERT_EQ(res.n_ex, 8);
    ASSERT_TRUE(isfinite(st[0].ha) && st[0].ha > 0.0);
}

static void t_drv_td_sym_block(const g16_func *f) {
    static const char *const GEOMS[3] = {
        "0 1\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692",
        "0 1\nC 0 0 -0.6695\nC 0 0 0.6695\nH 0 0.9289 -1.2321\nH 0 -0.9289 -1.2321\nH 0 0.9289 1.2321\nH 0 -0.9289 1.2321",
        "0 1\nC 1.395000 0.000000 0.0\nH 2.482000 0.000000 0.0\n"
        "C 0.697500 1.208106 0.0\nH 1.241000 2.149475 0.0\n"
        "C -0.697500 1.208106 0.0\nH -1.241000 2.149475 0.0\n"
        "C -1.395000 0.000000 0.0\nH -2.482000 0.000000 0.0\n"
        "C -0.697500 -1.208106 0.0\nH -1.241000 -2.149475 0.0\n"
        "C 0.697500 -1.208106 0.0\nH 1.241000 -2.149475 0.0",
    };
    static const char *const BASES[3] = { "def2svp", "def2svp", "6-31g" };
    static const char *const NAMES[3] = { "H2O(C2v)", "C2H4(D2h)", "C6H6(D6h/D2h)" };
    const double EV = 27.211386245988;
    for (int m = 0; m < 3; m++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "# b3lyp/%s td=(nstates=6)\n\nsym\n\n%s\n\n", BASES[m], GEOMS[m]);
        const char *cur = buf;
        gjf_job gi;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &gi, err, sizeof(err)), 1);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &gi, f, 2, err, sizeof(err)), 0);
        gdft_state st_sym[6], st_no[6];
        gdft_res r_sym = { .states = st_sym, .state_cap = 6 };
        gdft_res r_no = { .states = st_no, .state_cap = 6 };
        job.nosymm = 0;
        ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &r_sym), 0);
        ASSERT_EQ(r_sym.td_unconv, 0);
        ASSERT_EQ(r_sym.n_ex, 6);
        job.nosymm = 1;
        ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &r_no), 0);
        ASSERT_EQ(r_no.td_unconv, 0);
        ASSERT_EQ(r_no.n_ex, 6);
        double max_ev = 0.0;
        for (int s = 0; s < 6; s++)
            max_ev = fmax(max_ev, fabs(st_sym[s].ha - st_no[s].ha) * EV);
        printf("sym-blocked Davidson %s: max_diff=%.2e eV\n", NAMES[m], max_ev);
        ASSERT_TRUE(max_ev < 1e-6);
    }
}

static void t_drv_td_cosx(const g16_func *f) {
    load_water_input("# b3lyp/def2svp td=(nstates=4)", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    const double EV = 27.211386245988;
    for (int rpa = 0; rpa < 2; rpa++) {
        gdft_state st_df[4], st_cx[4];
        gdft_res r_df = { .states = st_df, .state_cap = 4 };
        gdft_res r_cx = { .states = st_cx, .state_cap = 4 };
        setenv("GDFT_TD_COSX", "0", 1);
        ASSERT_EQ(gdft_job_run(&job, rpa ? GDFT_RPA : GDFT_TDA, NULL, &r_df), 0);
        ASSERT_EQ(r_df.td_unconv, 0);
        setenv("GDFT_TD_COSX", "1", 1);
        ASSERT_EQ(gdft_job_run(&job, rpa ? GDFT_RPA : GDFT_TDA, NULL, &r_cx), 0);
        unsetenv("GDFT_TD_COSX");
        ASSERT_EQ(r_cx.td_unconv, 0);
        ASSERT_EQ(r_cx.n_ex, 4);
        double max_ev = 0.0;
        for (int s = 0; s < 4; s++) {
            max_ev = fmax(max_ev, fabs(st_cx[s].ha - st_df[s].ha) * EV);
            ASSERT_NEAR(st_cx[s].osc, st_df[s].osc, 5e-4);
        }
        printf("RIJCOSX-%s H2O/B3LYP/def2-SVP: max_diff=%.2e eV\n", rpa ? "TDDFT" : "TDA", max_ev);
        ASSERT_TRUE(max_ev < 1e-3);
    }
}

static void t_drv_td_ris(const g16_func *f) {
    static const char *const BENZENE =
        "# b3lyp/def2svp td=(nstates=6)\n\nbenzene\n\n0 1\n"
        "C 1.395000 0.000000 0.0\nH 2.482000 0.000000 0.0\n"
        "C 0.697500 1.208106 0.0\nH 1.241000 2.149475 0.0\n"
        "C -0.697500 1.208106 0.0\nH -1.241000 2.149475 0.0\n"
        "C -1.395000 0.000000 0.0\nH -2.482000 0.000000 0.0\n"
        "C -0.697500 -1.208106 0.0\nH -1.241000 -2.149475 0.0\n"
        "C 0.697500 -1.208106 0.0\nH 1.241000 -2.149475 0.0\n\n";
    const char *cur = BENZENE;
    gjf_job gi;
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &gi, err, sizeof(err)), 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &gi, f, 2, err, sizeof(err)), 0);
    gdft_state st_full[6], st_ris[6];
    gdft_res r_full = { .states = st_full, .state_cap = 6 };
    gdft_res r_ris = { .states = st_ris, .state_cap = 6 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_RPA, NULL, &r_full), 0);
    ASSERT_EQ(r_full.td_unconv, 0);
    ASSERT_EQ(gdft_td_ris_run(&job, 1, &r_ris), 0);
    ASSERT_EQ(r_ris.td_unconv, 0);
    ASSERT_EQ(r_ris.n_ex, 6);
    const double EV = 27.211386245988;
    double mae = 0.0;
    for (int s = 0; s < 6; s++)
        mae += fabs(st_ris[s].ha - st_full[s].ha) * EV;
    mae /= 6.0;
    printf("TDDFT-ris Benzene/B3LYP/def2-SVP: MAE=%.4f eV (e1=%.3f vs %.3f)\n",
        mae, st_ris[0].ha * EV, st_full[0].ha * EV);
    ASSERT_TRUE(mae < 0.15);
    /* Verify degenerate E1u/E2g pairs stay degenerate in TDDFT-ris */
    ASSERT_NEAR(st_ris[2].ha * EV, st_ris[3].ha * EV, 1e-4);
    ASSERT_NEAR(st_ris[4].ha * EV, st_ris[5].ha * EV, 1e-4);
}

int main(void) {
    g16_func *f = g16_func_open(GJF_B3LYP);
    if (!f)
        return EXIT_FAILURE;
    t_drv_td();
    functional_roots_cover_spins(f);
    root_grad_matches_differences(f, 3, "B3LYP");
    g16_func *plain = g16_func_open(GJF_HF);
    if (!plain) {
        g16_func_close(f);
        return EXIT_FAILURE;
    }
    root_grad_matches_differences(plain, 4, "HF");
    g16_func_close(plain);
    t_drv_td_suite();
    t_drv_td_restart(f);
    t_drv_td_sym_block(f);
    t_drv_td_cosx(f);
    t_drv_td_ris(f);
    g16_func_close(f);
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
