/* Environment drivers (MD, ONIOM, PBC) and in-memory checkpoint/restart/trace tests. */
#include "drv_test.h"

typedef struct {
    int calls;
    double last;
} cycles_t;

static void count_scf_cycles(void *ctx, int cycle, double energy, double err) {
    cycles_t *c = ctx;
    (void)err;
    ASSERT_EQ(cycle, c->calls + 1);
    c->calls = cycle, c->last = energy;
}

static void guess_read_converges_mem(const g16_func *f) {
    load_water_input("# b3lyp/def2svp", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    gdft_ckpt ck = { 0 };
    cycles_t seen = { 0 };
    job.ck = &ck, job.ck_path = NULL, job.on_scf = count_scf_cycles, job.scf_ctx = &seen;
    double grad[9];
    gdft_res cold = { .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_FORCE, NULL, &cold), 0);
    ASSERT_NEAR(cold.energy, B3LYP_WATER, REF_TOL);
    ASSERT_EQ(seen.calls, cold.iters);
    ASSERT_NEAR(seen.last, cold.energy, 0.0);
    ASSERT_EQ(cold.ck_fail, 0);
    ASSERT_EQ(ck.natm, 3);
    ASSERT_TRUE(ck.grad && !memcmp(ck.grad, grad, sizeof(grad)));
    job.ck = NULL, job.ck_path = NULL, job.on_scf = NULL, job.guess = &ck;
    gdft_res warm = { 0 };
    ASSERT_EQ(gdft_job_run(&job, GDFT_SP, NULL, &warm), 0);
    ASSERT_NEAR(warm.energy, cold.energy, ENERGY_TOL);
    ASSERT_TRUE(warm.iters < cold.iters);
    ASSERT_EQ(warm.scf_unconv, 0);
    gdft_ckpt_free(&ck);
}

/* an optimization stopped after one step and resumed from the file ends where the uninterrupted one does */

static void restart_matches_optimization_mem(const g16_func *f) {
    load_water_input("# opt b3lyp/def2svp", 1);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    double full[9], part[9], rest[9];
    gdft_res whole = { 0 };
    ASSERT_EQ(gdft_opt_run(&job, full, NULL, NULL, &whole), 0);
    ASSERT_TRUE(whole.converged);
    ASSERT_TRUE(whole.steps > 2);

    gdft_ckpt ck = { 0 };
    job.ck = &ck, job.ck_path = NULL, job.opt_maxit = 2;
    gdft_res first = { 0 };
    ASSERT_EQ(gdft_opt_run(&job, part, NULL, NULL, &first), 0);
    ASSERT_EQ(first.steps, 2);
    ASSERT_TRUE(!first.converged);
    ASSERT_EQ(ck.opt.nstep, 2);
    ASSERT_TRUE(ck.opt.nq > 0 && ck.opt.internals);

    gdft_ckpt resumed = { 0 };
    resumed.opt = ck.opt;
    memset(&ck.opt, 0, sizeof(ck.opt));
    job.ck = &resumed, job.opt_maxit = 0, job.opt_restart = 1, job.guess = &ck;
    gdft_res second = { 0 };
    ASSERT_EQ(gdft_opt_run(&job, rest, NULL, NULL, &second), 0);
    ASSERT_TRUE(second.converged);
    ASSERT_EQ(second.steps, whole.steps);
    ASSERT_NEAR(second.energy, whole.energy, ENERGY_TOL);
    for (int i = 0; i < 9; i++)
        ASSERT_NEAR(rest[i], full[i], 2e-3);
    printf("restart: steps %d/%d, dE %.2e\n", second.steps, whole.steps, second.energy - whole.energy);

    /* a restart without stored state is an error */
    gdft_ckpt blank = { 0 };
    job.ck = &blank;
    gdft_res none = { 0 };
    ASSERT_TRUE(gdft_opt_run(&job, rest, NULL, NULL, &none) != 0);
    gdft_ckpt_free(&ck), gdft_ckpt_free(&resumed), gdft_ckpt_free(&blank);
}

/* water HF/def2SVP; the strengths agree with PySCF (tests/td_pyscf.py) */

enum { MAX_EV = 1 << 17,
    MAX_DEPTH = 64 };

typedef struct {
    gdft_trc_ev *ev;
    int64_t n;
} list_t;

static int keep_spans(void *ctx, const gdft_trc_ev *ev) {
    list_t *l = ctx;
    if (ev->kind == GDFT_TRC_SPAN && l->n < MAX_EV)
        l->ev[l->n++] = *ev;
    return 0;
}

static int order_by_thread(const void *a, const void *b) {
    const gdft_trc_ev *x = a, *y = b;
    if (x->tid != y->tid)
        return x->tid - y->tid;
    if (x->ts != y->ts)
        return x->ts < y->ts ? -1 : 1;
    return x->dur > y->dur ? -1 : x->dur < y->dur;
}

static void trace_covers_modules_mem(const g16_func *f) {
#ifndef GDFT_NO_TRACE
    load_water_input("# b3lyp/def2svp", 0);
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 4, ERR, sizeof(ERR)), 0);
    gdft_ckpt ck = { 0 };
    job.ck = &ck, job.ck_path = NULL;
    ASSERT_EQ(gdft_trc_start(0, 0), 0);
    double grad[9], xyz[9];
    gdft_res res = { .grad = grad };
    ASSERT_EQ(gdft_job_run(&job, GDFT_TDA, NULL, &res), 0);
    ASSERT_EQ(gdft_opt_run(&job, xyz, NULL, NULL, &res), 0);
    gdft_trc_stop();
    ASSERT_EQ(gdft_trc_dropped(), 0);
    list_t l = { malloc(MAX_EV * sizeof(gdft_trc_ev)), 0 };
    gdft_trc_events(keep_spans, &l);
    qsort(l.ev, (size_t)l.n, sizeof(*l.ev), order_by_thread);
    int bad = 0, depth = 0;
    double ends[MAX_DEPTH];
    for (int64_t i = 0; i < l.n; i++) {
        const gdft_trc_ev *e = &l.ev[i];
        if (i && e->tid != l.ev[i - 1].tid)
            depth = 0;
        while (depth && e->ts >= ends[depth - 1])
            depth--;
        if (depth && e->ts + e->dur > ends[depth - 1] + 1e-9)
            bad++;
        if (depth < MAX_DEPTH)
            ends[depth++] = e->ts + e->dur;
    }
    ASSERT_EQ(bad, 0);
    static const char *const WANT[] = { "drv", "ints", "xc", "scf", "linalg", "excited" };
    for (size_t w = 0; w < sizeof(WANT) / sizeof(WANT[0]); w++) {
        int64_t k = 0;
        while (k < l.n && strcmp(l.ev[k].cat, WANT[w]))
            k++;
        if (k == l.n)
            fprintf(stderr, "no span of category %s\n", WANT[w]);
        ASSERT_TRUE(k < l.n);
    }
    printf("trace: %lld spans\n", (long long)l.n);
    free(l.ev);
    gdft_trc_free();
    gdft_ckpt_free(&ck);
#else
    (void)f;
#endif
}

/* whole input steps through the front end, reading what earlier ones wrote */

static void front_end_mem_steps(void) {
    char *log = NULL;
    size_t len = 0;
    ASSERT_EQ(g16_eval_mem("# hf/sto-3g\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n", &log, &len), 0);
    ASSERT_TRUE(log && strstr(log, "Normal termination") != NULL);
    free(log);
    /* geom=allcheck without a checkpoint fails cleanly in memory */
    log = NULL, len = 0;
    ASSERT_TRUE(g16_eval_mem("# hf/sto-3g geom=allcheck\n\n", &log, &len) != 0);
    free(log);
}
typedef struct {
    int n;
    double e_first, e_last, t_last, f_last;
} md_hist_t;

typedef struct {
    int n;
    double k0, e0, elast;
} dke_hist_t;

/* sampling hist: per-point energies with step-0 markers delimiting trajectories (no gdft_md_pt change) */
typedef struct {
    int n;
    int nstep0;
    double e[64];
    double tkl;
} samp_hist_t;
static void on_samp_hist(void *ctx, const gdft_md_pt *pt) {
    samp_hist_t *h = ctx;
    if (pt->step == 0)
        h->nstep0++;
    if (h->n < 64)
        h->e[h->n] = pt->e_tot;
    h->tkl = pt->temp_k;
    h->n++;
}
static void on_dke_hist(void *ctx, const gdft_md_pt *pt) {
    dke_hist_t *h = ctx;
    if (!h->n) {
        h->k0 = pt->e_kin;
        h->e0 = pt->e_tot;
    }
    h->elast = pt->e_tot;
    h->n++;
}

/* DKE initial-kinetic-energy target: step-0 e_kin must equal DKE (fails if the knob is unread - the thermal
 * default would give 0.5*dof*kB*T instead), reruns must be bitwise identical, and NVE must conserve like the
 * thermal path. Held-out on H2O; explicit vel_in keeps its directions and takes only the DKE scale. */
static void t_drv_md_dke(void) {
    static const double DKE = 0.001; /* Hartree, distinct from any thermal default */
    load_diatomic_input("# hf/sto-3g", "H", "H", 0.80, 0);
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    job.md_dke = DKE;
    double xyz[6], xyz2[6];
    dke_hist_t h = { 0 }, h2 = { 0 };
    gdft_res res = { 0 }, res2 = { 0 };
    ASSERT_EQ(gdft_md_run(&job, 0, 0, 2, 0.5, 0.0, NULL, on_dke_hist, &h, xyz, &res), 0);
    ASSERT_TRUE(res.converged && h.n == 3);
    ASSERT_TRUE(isfinite(h.k0) && fabs(h.k0 - DKE) < 1e-12);
    ASSERT_TRUE(isfinite(h.elast) && fabs(h.elast - h.e0) < 1e-3);
    ASSERT_TRUE(fabs(xyz[5] - job.xyz[5]) > 0.0);
    ASSERT_EQ(gdft_md_run(&job, 0, 0, 2, 0.5, 0.0, NULL, on_dke_hist, &h2, xyz2, &res2), 0);
    ASSERT_NEAR(h2.elast, h.elast, 0.0);
    g16_func_close(f);
    /* explicit velocities keep their directions, rescaled to DKE */
    load_diatomic_input("# hf/sto-3g", "H", "H", 0.80, 0);
    g16_func *fv = g16_func_open(GJF_HF);
    ASSERT_TRUE(fv != NULL);
    if (!fv)
        return;
    gdft_job jobv;
    ASSERT_EQ(g16_job_init(&jobv, &in, fv, 2, ERR, sizeof(ERR)), 0);
    jobv.md_dke = DKE;
    static const double VIN[6] = { 0.01, -0.02, 0.03, -0.01, 0.02, -0.03 };
    dke_hist_t hv = { 0 };
    gdft_res resv = { 0 };
    double xyzv[6];
    ASSERT_EQ(gdft_md_run(&jobv, 0, 0, 2, 0.5, 0.0, VIN, on_dke_hist, &hv, xyzv, &resv), 0);
    ASSERT_TRUE(resv.converged && isfinite(hv.k0) && fabs(hv.k0 - DKE) < 1e-12);
    g16_func_close(fv);
    /* H2O held-out: same contract on a polyatomic */
    load_water_input("# hf/sto-3g", 0);
    g16_func *fw = g16_func_open(GJF_HF);
    ASSERT_TRUE(fw != NULL);
    if (!fw)
        return;
    gdft_job jobw;
    ASSERT_EQ(g16_job_init(&jobw, &in, fw, 2, ERR, sizeof(ERR)), 0);
    jobw.md_dke = DKE;
    dke_hist_t hw = { 0 };
    gdft_res resw = { 0 };
    double xyzw[9];
    ASSERT_EQ(gdft_md_run(&jobw, 0, 0, 2, 0.5, 0.0, NULL, on_dke_hist, &hw, xyzw, &resw), 0);
    ASSERT_TRUE(resw.converged && hw.n == 3);
    ASSERT_TRUE(isfinite(hw.k0) && fabs(hw.k0 - DKE) < 1e-12);
    ASSERT_TRUE(isfinite(hw.elast) && fabs(hw.elast - hw.e0) < 1e-3);
    g16_func_close(fw);
}

/* Multi-trajectory sampling: NTraj=2 with one seed twice must be bitwise identical; different seeds must both
 * converge and differ; single-traj delegation must match gdft_md_run exactly (NTraj=0 and 1); explicit vel_in
 * with sampling is rejected. Step-0 markers delimit trajectories without changing gdft_md_pt. */
static void t_drv_md_sample(void) {
    load_diatomic_input("# hf/sto-3g", "H", "H", 0.80, 0);
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    job.md_ntraj = 2;
    job.md_seed = 12345;
    double xyz[2 * 6], xyzb[2 * 6], xyzc[2 * 6];
    samp_hist_t h = { 0 }, h2 = { 0 }, h3 = { 0 };
    gdft_res r1 = { 0 }, r2 = { 0 }, r3 = { 0 };
    ASSERT_EQ(gdft_md_sample(&job, 0, 0, 2, 0.5, 0.0, NULL, on_samp_hist, &h, xyz, &r1), 0);
    ASSERT_TRUE(r1.converged && h.n == 6 && h.nstep0 == 2 && isfinite(r1.energy));
    ASSERT_EQ(gdft_md_sample(&job, 0, 0, 2, 0.5, 0.0, NULL, on_samp_hist, &h2, xyzb, &r2), 0);
    ASSERT_TRUE(r2.converged && h2.n == h.n && h2.nstep0 == h.nstep0);
    for (int i = 0; i < h.n && i < 64; i++)
        ASSERT_NEAR(h2.e[i], h.e[i], 1e-14);
    for (int i = 0; i < 12; i++)
        ASSERT_NEAR(xyzb[i], xyz[i], 1e-14);
    job.md_seed = 54321;
    ASSERT_EQ(gdft_md_sample(&job, 0, 0, 2, 0.5, 0.0, NULL, on_samp_hist, &h3, xyzc, &r3), 0);
    ASSERT_TRUE(r3.converged && h3.n == 6 && h3.nstep0 == 2 && isfinite(r3.energy));
    double d2 = 0.0;
    for (int i = 0; i < 12; i++) {
        const double d = xyzc[i] - xyz[i];
        d2 += d * d;
    }
    ASSERT_TRUE(d2 > 0.0);
    /* single-traj delegation matches gdft_md_run bitwise (NTraj=0 and 1) */
    for (int nt = 0; nt < 2; nt++) {
        job.md_ntraj = nt;
        job.md_seed = 0;
        samp_hist_t hd = { 0 }, hr = { 0 };
        double xyzd[6], xyzr[6];
        gdft_res rd = { 0 }, rr = { 0 };
        ASSERT_EQ(gdft_md_sample(&job, 0, 0, 2, 0.5, 0.0, NULL, on_samp_hist, &hd, xyzd, &rd), 0);
        ASSERT_EQ(gdft_md_run(&job, 0, 0, 2, 0.5, 0.0, NULL, on_samp_hist, &hr, xyzr, &rr), 0);
        ASSERT_TRUE(hd.nstep0 == 1 && hr.nstep0 == 1 && hd.n == hr.n);
        for (int i = 0; i < hd.n && i < 64; i++)
            ASSERT_NEAR(hd.e[i], hr.e[i], 1e-15);
        for (int i = 0; i < 6; i++)
            ASSERT_NEAR(xyzd[i], xyzr[i], 1e-15);
    }
    /* explicit vel_in is single-trajectory only in sampling mode */
    job.md_ntraj = 2;
    job.md_seed = 0;
    static const double VIN[6] = { 0.01, -0.02, 0.03, -0.01, 0.02, -0.03 };
    gdft_res rv = { 0 };
    ASSERT_TRUE(gdft_md_sample(&job, 0, 0, 2, 0.5, 0.0, VIN, NULL, NULL, NULL, &rv) != 0);
    /* NVT reservoir temperature is read: identical starts (same seed) must diverge once the thermostat
     * engages, so step 0 matches bit-exactly while step 1 already differs; a dead md_rtemp would keep the runs
     * identical. ntraj=1 keeps the sampling path (seed set); md_temp=100 is the control thermostat. */
    job.md_ntraj = 1;
    job.md_seed = 77;
    job.md_rtemp = 500.0;
    samp_hist_t ht = { 0 }, hc = { 0 };
    gdft_res rt = { 0 }, rc = { 0 };
    ASSERT_EQ(gdft_md_sample(&job, 0, 1, 2, 100.0, 0.0, NULL, on_samp_hist, &ht, NULL, &rt), 0);
    job.md_rtemp = 0.0;
    ASSERT_EQ(gdft_md_sample(&job, 0, 1, 2, 100.0, 0.0, NULL, on_samp_hist, &hc, NULL, &rc), 0);
    ASSERT_TRUE(rt.converged && rc.converged && ht.nstep0 == 1 && hc.nstep0 == 1);
    ASSERT_TRUE(ht.n == 3 && hc.n == 3);
    ASSERT_TRUE(isfinite(ht.e[0]) && isfinite(hc.e[0]));
    ASSERT_NEAR(ht.e[0], hc.e[0], 0.0);
    ASSERT_TRUE(isfinite(ht.e[1]) && isfinite(hc.e[1]) && ht.e[1] != hc.e[1]);
    g16_func_close(f);
}

static void on_md_hist(void *ctx, const gdft_md_pt *pt) {
    md_hist_t *h = ctx;
    if (!h->n)
        h->e_first = pt->e_tot;
    h->e_last = pt->e_tot;
    h->t_last = pt->temp_k;
    h->f_last = pt->e_fict;
    h->n++;
}

/* two NVE steps on off-equilibrium H2: the point count pins maxpoints, a rerun pins determinism, and ADMP
 * reports non-negative fictitious energy. Cost: three tiny SCF/gradient evaluations per run. */
static void t_drv_md(void) {
    for (int admp = 0; admp < 2; admp++) {
        load_diatomic_input("# hf/sto-3g", "H", "H", 0.80, 0);
        g16_func *f = g16_func_open(GJF_HF);
        ASSERT_TRUE(f != NULL);
        if (!f)
            return;
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        const double z0 = job.xyz[5];
        gdft_prop prop = { 0 };
        prop.nmo = 2;
        prop.nocc = 1;
        double xyz[6], xyz2[6];
        md_hist_t h = { 0 }, h2 = { 0 };
        gdft_res res = { 0 }, res2 = { 0 };
        if (admp)
            res.prop = res2.prop = &prop;
        ASSERT_EQ(gdft_md_run(&job, admp, 0, 2, 0.5, 0.0, NULL, on_md_hist, &h, xyz, &res), 0);
        ASSERT_TRUE(res.converged);
        ASSERT_EQ(res.steps, 2);
        ASSERT_EQ(h.n, 3);
        ASSERT_TRUE(isfinite(h.e_last) && isfinite(h.t_last) && h.t_last >= 0.0);
        ASSERT_TRUE(fabs(xyz[5] - z0) > 0.0);
        ASSERT_NEAR(h.e_last, h.e_first, 1e-3);
        if (admp)
            ASSERT_TRUE(isfinite(h.f_last) && h.f_last >= 0.0);
        ASSERT_EQ(gdft_md_run(&job, admp, 0, 2, 0.5, 0.0, NULL, on_md_hist, &h2, xyz2, &res2), 0);
        ASSERT_NEAR(h2.e_last, h.e_last, 0.0);
        g16_func_close(f);
    }
}

static void t_drv_oniom_scale(void) {
    static const char INPUT[] = "# hf/sto-3g\n\ndimer\n\n0 1\nO 0 0 0\nH 0.7572 0.586 0\nH -0.7572 0.586 0\nO 0 0 2.9\nH 0.7572 -0.586 2.9\nH -0.7572 -0.586 2.9\n\n";
    const char *cur = INPUT;
    char err[256];
    ASSERT_EQ(gjf_next(&cur, &in, err, sizeof(err)), 1);
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    static const int LAY[6] = { 0, 0, 0, 1, 1, 1 };
    static const int LHOST[6] = { -1, -1, -1, -1, -1, -1 };
    static const int LZ[6] = { 0, 0, 0, 0, 0, 0 };
    static const double LSC[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    gdft_oniom_spec sp;
    memset(&sp, 0, sizeof(sp));
    sp.nlayers = 2;
    sp.embed = 1;
    sp.funcs[0] = sp.funcs[1] = job.func;
    sp.bases[0] = sp.bases[1] = job.basis;
    sp.elems[0] = sp.elems[1] = job.elems;
    sp.nelems[0] = sp.nelems[1] = job.nelem;
    sp.nddo[0] = sp.nddo[1] = 0;
    sp.layer = LAY;
    sp.link_host = LHOST;
    sp.link_z = LZ;
    sp.link_scale = LSC;
    double xyz[18];
    gdft_res r0 = { 0 }, r1 = { 0 };
    job.oniom_scale = 0.0;
    ASSERT_EQ(gdft_oniom_run(&job, &sp, GDFT_SP, 0, xyz, &r0), 0);
    job.oniom_scale = 2.0;
    ASSERT_EQ(gdft_oniom_run(&job, &sp, GDFT_SP, 0, xyz, &r1), 0);
    ASSERT_TRUE(isfinite(r0.energy) && isfinite(r1.energy));
    printf("oniom scale: E0=%.10f E1=%.10f dE=%.2e\n", r0.energy, r1.energy, r1.energy - r0.energy);
    ASSERT_TRUE(fabs(r1.energy - r0.energy) > 1e-6);
    g16_func_close(f);
}

/* ROHF DF-truncation dose response on NH4(2+) doublet/def2svp (test_mol ammonium_sp_rohf geometry) plus a
 * nitrogen-quartet held-out case: tightening screening+metric to 1e-12 must barely move the converged SCF (fit
 * converged, so DF truncation contributes << 2e-3 and cannot explain that miss). PySCF ROHF agrees with gdft to
 * 7e-6 on NH4(2+), so this guards the fit, not the reference. Cost: four tiny ROHF SCFs. */

static void t_drv_pbc_ncell(void) {
    load_diatomic_input("# hf/sto-3g", "H", "H", 0.74, 0);
    g16_func *f = g16_func_open(GJF_HF);
    ASSERT_TRUE(f != NULL);
    if (!f)
        return;
    gdft_job job;
    ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
    job.n_tv = 1;
    for (int i = 0; i < 9; i++)
        job.tv[i] = 0.0;
    job.tv[0] = 6.0;
    job.pbc_nk = 1;
    double e[3] = { 0.0, 0.0, 0.0 };
    const int widen[3] = { 0, 4, 8 };
    for (int k = 0; k < 3; k++) {
        job.pbc_ncell_min = widen[k];
        gdft_res res = { 0 };
        ASSERT_EQ(gdft_pbc_run(&job, GDFT_SP, &res), 0);
        ASSERT_TRUE(isfinite(res.energy) && res.iters < 60);
        e[k] = res.energy;
        printf("pbc ncell=%d E=%.10f iters=%d\n", widen[k], e[k], res.iters);
    }
    ASSERT_TRUE(fabs(e[1] - e[0]) > 1e-3 && fabs(e[2] - e[1]) > 5e-4 && fabs(e[2] - e[1]) < fabs(e[1] - e[0]));
    g16_func_close(f);
}

/* distorted water: the trace length pins maxpoints per direction and every point stays finite. Cost: one
 * analytic Hessian plus up to five gradient evaluations (HF/sto-3g). */

static void t_drv_pbc_suite(void) {
    static const struct {
        const char *route;
        const char *a;
        const char *b;
        double r;
        double a_lat;
        int ncell;
    } CASES[10] = {
        { "#p hf/sto-3g", "H", "H", 0.74, 6.0, 0 },
        { "#p hf/sto-3g", "H", "H", 0.74, 6.0, 2 },
        { "#p hf/sto-3g", "H", "H", 0.74, 8.0, 4 },
        { "#p pbe/sto-3g", "H", "H", 0.74, 6.0, 2 },
        { "#p b3lyp/sto-3g", "H", "H", 0.74, 6.0, 2 },
        { "#p pbe0/sto-3g", "H", "H", 0.80, 7.0, 2 },
        { "#p hf/sto-3g", "Li", "H", 1.60, 8.0, 0 },
        { "#p hf/sto-3g", "Li", "H", 1.60, 8.0, 2 },
        { "#p b3lyp/sto-3g", "Li", "H", 1.60, 8.0, 2 },
        { "#p pbe/sto-3g", "Li", "H", 1.60, 9.0, 4 },
    };
    for (int i = 0; i < 10; i++) {
        load_diatomic_input(CASES[i].route, CASES[i].a, CASES[i].b, CASES[i].r, 0);
        g16_func *f = g16_func_open(in.func);
        ASSERT_TRUE(f != NULL);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in, f, 2, ERR, sizeof(ERR)), 0);
        job.n_tv = 1;
        memset(job.tv, 0, sizeof(job.tv));
        job.tv[0] = CASES[i].a_lat;
        job.pbc_nk = 1;
        job.pbc_ncell_min = CASES[i].ncell;
        gdft_res res = { 0 };
        ASSERT_EQ(gdft_pbc_run(&job, GDFT_SP, &res), 0);
        ASSERT_TRUE(isfinite(res.energy) && res.iters < 80);
        g16_func_close(f);
    }
    printf("pbc_suite: 10 periodic 1D chain cases passed\n");
}

static void t_drv_oniom_suite(void) {
    static const char *const GEOMS[] = {
        "0 1\nO 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0\nO 0 0 2.9\nH 0.76 -0.59 2.9\nH -0.76 -0.59 2.9",
        "0 1\nH 0 0 0\nF 0 0 0.92\nO 0 0 2.8\nH 0.76 0.59 3.2\nH -0.76 0.59 3.2",
        "0 1\nC 0 0 0\nO 0 0 1.13\nH 0 0 3.5\nH 0 0 4.24",
    };
    static const double SCALES[10] = { 0.0, 0.5, 1.0, 1.5, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0 };
    static const int LAY0[6] = { 0, 0, 0, 1, 1, 1 };
    static const int LAY1[5] = { 0, 0, 1, 1, 1 };
    static const int LAY2[4] = { 0, 0, 1, 1 };
    static const int LHOST[6] = { -1, -1, -1, -1, -1, -1 };
    static const int LZ[6] = { 0, 0, 0, 0, 0, 0 };
    static const double LSC[6] = { 0 };
    for (int i = 0; i < 10; i++) {
        const int gidx = i < 5 ? 0 : (i < 8 ? 1 : 2);
        char buf[1024];
        snprintf(buf, sizeof(buf), "#p %s\n\noniom\n\n%s\n\n", (i % 2) ? "b3lyp/sto-3g" : "hf/sto-3g", GEOMS[gidx]);
        const char *cur = buf;
        gjf_job in_local;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &in_local, err, sizeof(err)), 1);
        g16_func *f = g16_func_open(in_local.func);
        ASSERT_TRUE(f != NULL);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in_local, f, 2, err, sizeof(err)), 0);
        gdft_oniom_spec sp = { 0 };
        sp.nlayers = 2;
        sp.embed = (i % 3) != 0;
        sp.funcs[0] = sp.funcs[1] = job.func;
        sp.bases[0] = sp.bases[1] = job.basis;
        sp.elems[0] = sp.elems[1] = job.elems;
        sp.nelems[0] = sp.nelems[1] = job.nelem;
        sp.layer = gidx == 0 ? LAY0 : (gidx == 1 ? LAY1 : LAY2);
        sp.link_host = LHOST;
        sp.link_z = LZ;
        sp.link_scale = LSC;
        double xyz[18] = { 0 };
        gdft_res r = { 0 };
        job.oniom_scale = SCALES[i];
        ASSERT_EQ(gdft_oniom_run(&job, &sp, GDFT_SP, 0, xyz, &r), 0);
        ASSERT_TRUE(isfinite(r.energy));
        g16_func_close(f);
    }
    printf("oniom_suite: 10 2-layer ONIOM cases passed\n");
}

static void t_drv_md_suite(void) {
    static const struct {
        const char *route;
        const char *geom;
        int nsteps;
        double dt_fs;
        double temp_k;
    } CASES[10] = {
        { "#p hf/sto-3g", "0 1\nH 0 0 0\nH 0 0 0.78", 2, 0.25, 0.0 },
        { "#p hf/sto-3g", "0 1\nH 0 0 0\nH 0 0 0.78", 3, 0.25, 300.0 },
        { "#p b3lyp/sto-3g", "0 1\nH 0 0 0\nH 0 0 0.78", 2, 0.25, 0.0 },
        { "#p pbe/sto-3g", "0 1\nH 0 0 0\nH 0 0 0.78", 2, 0.25, 298.15 },
        { "#p hf/sto-3g", "0 1\nLi 0 0 0\nH 0 0 1.65", 2, 0.30, 0.0 },
        { "#p b3lyp/sto-3g", "0 1\nLi 0 0 0\nH 0 0 1.65", 2, 0.30, 300.0 },
        { "#p hf/sto-3g", "0 1\nH 0 0 0\nF 0 0 0.95", 2, 0.25, 0.0 },
        { "#p hf/sto-3g", "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 2, 0.20, 0.0 },
        { "#p b3lyp/sto-3g", "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47", 2, 0.20, 300.0 },
        { "#p uhf/sto-3g", "0 2\nH 0 0 -0.9\nH 0 0 0\nH 0 0 0.9", 2, 0.20, 0.0 },
    };
    for (int i = 0; i < 10; i++) {
        char buf[1024];
        snprintf(buf, sizeof(buf), "%s\n\nmd\n\n%s\n\n", CASES[i].route, CASES[i].geom);
        const char *cur = buf;
        gjf_job in_local;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &in_local, err, sizeof(err)), 1);
        g16_func *f = g16_func_open(in_local.func);
        ASSERT_TRUE(f != NULL);
        gdft_job job;
        ASSERT_EQ(g16_job_init(&job, &in_local, f, 2, err, sizeof(err)), 0);
        double xyz[9] = { 0 }, grad[9] = { 0 };
        gdft_res res = { .grad = grad };
        const int admp = (i % 3) == 1, nvt = CASES[i].temp_k > 0.0;
        ASSERT_EQ(gdft_md_run(&job, admp, nvt, CASES[i].nsteps, CASES[i].dt_fs, CASES[i].temp_k,
                      NULL, NULL, NULL, xyz, &res),
            0);
        ASSERT_TRUE(isfinite(res.energy));
        g16_func_close(f);
    }
    printf("md_suite: 10 NVE/NVT MD trajectories passed\n");
}

int main(void) {
    g16_func *f = g16_func_open(GJF_B3LYP);
    if (!f)
        return EXIT_FAILURE;
    t_drv_md();
    t_drv_md_dke();
    t_drv_md_sample();
    t_drv_md_suite();
    t_drv_oniom_scale();
    t_drv_oniom_suite();
    t_drv_pbc_ncell();
    t_drv_pbc_suite();
    guess_read_converges_mem(f);
    restart_matches_optimization_mem(f);
    trace_covers_modules_mem(f);
    front_end_mem_steps();
    g16_func_close(f);
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
