/* One molecular calculation: setup, SCF, then forces or excited states. */
#include "../../include/gdft/gdft_trc.h"
#include "priv.h"
#include <stdio.h> /* [d-corr-dbg] posthf-entry probe only; kernels never log */

/* Small molecules lose more to team wake-up and barriers than they gain: orbital counts below which the team is
 * capped, and the caps. */
enum { NAO_SMALL = 48,
    NAO_MID = 96,
    TEAM_SMALL = 4,
    TEAM_MID = 8 };

const char *gdft_stage_name(int stage) {
    static const char *const NAMES[GDFT_ST_COUNT] = { "grid", "setup", "jk", "xc", "linalg",
        "grad1e", "grad2e", "gradxc", "td" };
    return stage >= 0 && stage < GDFT_ST_COUNT ? NAMES[stage] : "";
}

static int team_cap(int nthreads, int64_t nao) {
    const int cap = nao < NAO_SMALL ? TEAM_SMALL : nao < NAO_MID ? TEAM_MID
                                                                 : nthreads;
    return nthreads < cap ? nthreads : cap;
}

static const double FD_STEP = 5e-3;

/* central differences of gdft_cphf_polar at +-FD_STEP for analytic Hessians with Raman. FD_STEP is a nuclear displacement in bohr, not Gaussian Polar Step=N (an electric-field step for numerical field differentiation, which the analytic CPHF path never engages): Step must keep loud-rejecting. */
static int polar_fd(const gdft_job *job, double *polard) {
    const int natm = job->natm, nx = 3 * natm;
    double *dxyz = malloc((size_t)nx * sizeof(double));
    if (!dxyz)
        return -1;
    memcpy(dxyz, job->xyz, (size_t)nx * sizeof(double));
    int status = 0;
    for (int q = 0; q < nx && !status; q++) {
        const double x0 = dxyz[q];
        for (int dir = -1; dir <= 1 && !status; dir += 2) {
            dxyz[q] = x0 + (double)dir * FD_STEP;
            gdft_job dj = *job;
            dj.xyz = dxyz, dj.ck = NULL, dj.ck_path = NULL, dj.on_scf = NULL, dj.on_td = NULL;
            if (dj.scf_err <= 0.0 || dj.scf_err > 1e-6)
                dj.scf_err = 1e-6;
            gdft_mol m;
            if (gdft_mol_init(&m, &dj) != 0) {
                gdft_mol_free(&m);
                status = -1;
                break;
            }
            const gdft_func *fs = dj.func;
            gdft_grid grid = { 0 };
            if (fs->is_dft)
                gdft_grid_init_job(&grid, &m, &dj, fs->level > 0 ? 1 : 0, dj.nthreads);
            gdft_wfn w = { 0 };
            gdft_res dr = { 0 };
            double mark = now_sec(), dp[9] = { 0.0 };
            status = gdft_scf_run(&w, &dj, &m, fs->is_dft ? &grid : NULL, NULL, 0, &dr, &mark);
            if (!status && dr.scf_unconv)
                status = -1;
            if (!status)
                status = gdft_cphf_polar(&w, &dj, &m, fs->is_dft ? &grid : NULL, dp);
            for (int e = 0; e < 9 && !status; e++)
                polard[q * 9 + e] += (double)dir * dp[e] / (2.0 * FD_STEP);
            gdft_wfn_free(&w, &dj);
            if (fs->is_dft)
                gdft_grid_free(&grid);
            gdft_mol_free(&m);
        }
        dxyz[q] = x0;
    }
    free(dxyz);
    return status;
}

/* central differences of analytic gradients and dipoles for SCRF, ECP, or excited-state frequencies */
static int hess_fd(const gdft_job *job, const gdft_wfn *w0, const gdft_mol *m0, const gdft_grid *g0, gdft_freq *out) {
    const int natm = job->natm, nx = 3 * natm;
    double *dxyz = malloc((size_t)nx * sizeof(double)), *dgrad = malloc((size_t)nx * sizeof(double));
    if (!dxyz || !dgrad)
        return free(dxyz), free(dgrad), -1;
    memcpy(dxyz, job->xyz, (size_t)nx * sizeof(double));
    memset(out->hess, 0, (size_t)(nx * nx) * sizeof(double));
    memset(out->dipd, 0, (size_t)(3 * nx) * sizeof(double));
    if (out->polard)
        memset(out->polard, 0, (size_t)(9 * nx) * sizeof(double));
    int status = 0;
    if (job->root == 0)
        status = gdft_cphf_polar(w0, job, m0, g0, out->polar);
    else
        for (int e = 0; e < 9; e++)
            out->polar[e] = 0.0;
    const size_t wlen = (size_t)m0->nspin * (size_t)m0->nao * (size_t)m0->nao;
    double *wbuf = malloc(wlen * sizeof(double));
    if (!wbuf)
        return free(dxyz), free(dgrad), -1;
    gdft_warm warm = { .dens = wbuf, .size = (int64_t)wlen };
    for (int q = 0; q < nx && !status; q++) {
        const double x0 = dxyz[q];
        for (int dir = -1; dir <= 1 && !status; dir += 2) {
            dxyz[q] = x0 + (double)dir * FD_STEP;
            gdft_job dj = *job;
            dj.xyz = dxyz, dj.ck = NULL, dj.ck_path = NULL, dj.on_scf = NULL, dj.on_td = NULL;
            if (dj.scf_err <= 0.0 || dj.scf_err > 1e-6)
                dj.scf_err = 1e-6;
            gdft_mol dm;
            if (gdft_mol_init(&dm, &dj) != 0) {
                gdft_mol_free(&dm);
                status = -1;
                break;
            }
            const gdft_func *fs = dj.func;
            gdft_grid dg = { 0 };
            if (fs->is_dft)
                gdft_grid_init_job(&dg, &dm, &dj, 1, dj.nthreads);
            gdft_wfn dw = { 0 };
            gdft_prop dp = { 0 };
            gdft_res dr = { .grad = dgrad, .prop = &dp };
            if (dj.root > 0) {
                dr.state_cap = dj.nstates;
                dr.states = calloc((size_t)dr.state_cap, sizeof(*dr.states));
                if (!dr.states)
                    status = -1;
            }
            double mark = now_sec();
            memcpy(wbuf, w0->D, wlen * sizeof(double));
            if (!status)
                status = gdft_scf_run(&dw, &dj, &dm, fs->is_dft ? &dg : NULL, &warm, 0, &dr, &mark);
            if (!status && dr.scf_unconv)
                status = -1;
            if (!status)
                status = gdft_prop_run(&dw, &dj, &dm, &dp);
            if (!status)
                status = gdft_grad_run(&dw, &dj, &dm, fs->is_dft ? &dg : NULL, &dr, &mark);
            if (!status && dj.root > 0)
                status = gdft_td_run(&dw, &dj, &dm, fs->is_dft ? &dg : NULL, !dj.root_tda, &dr);
            if (!status) {
                const double inv = (double)dir / (2.0 * FD_STEP);
                for (int j = 0; j < nx; j++)
                    out->hess[q * nx + j] += inv * dgrad[j];
                for (int k = 0; k < 3; k++)
                    out->dipd[q * 3 + k] += inv * (double)dp.mom[k];
                if (out->polard && dj.root == 0) {
                    double dpol[9] = { 0.0 };
                    status = gdft_cphf_polar(&dw, &dj, &dm, fs->is_dft ? &dg : NULL, dpol);
                    for (int e = 0; e < 9 && !status; e++)
                        out->polard[q * 9 + e] += inv * dpol[e];
                }
            }
            free(dr.states);
            gdft_wfn_free(&dw, &dj);
            if (fs->is_dft)
                gdft_grid_free(&dg);
            gdft_mol_free(&dm);
        }
        dxyz[q] = x0;
    }
    for (int i = 0; i < nx && !status; i++)
        for (int j = i + 1; j < nx; j++) {
            const double sym = 0.5 * (out->hess[i * nx + j] + out->hess[j * nx + i]);
            out->hess[i * nx + j] = out->hess[j * nx + i] = sym;
        }
    free(wbuf);
    free(dxyz), free(dgrad);
    return status;
}

int gdft_job_run(const gdft_job *job, gdft_work work, gdft_warm *warm, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    double *grad = res->grad;
    gdft_prop *prop = res->prop;
    gdft_state *states = res->states;
    gdft_freq *freq = res->freq;
    gdft_spec *spec = res->spec;
    double *chg_grad = res->chg_grad;
    const int state_cap = res->state_cap;
    memset(res, 0, sizeof(*res));
    res->grad = grad, res->prop = prop, res->freq = freq, res->spec = spec, res->chg_grad = chg_grad;
    res->states = states, res->state_cap = state_cap;
    if (job->comp > 0)
        return gdft_comp_run(job, job->comp, res);
    if (job->nddo > 0)
        return gdft_nddo_run(job, work, warm, res);
    /* excited states and the replacing backends are restricted */
    if (job->unres && (work == GDFT_TDA || work == GDFT_RPA || job->root > 0 || job->ref || job->chk))
        return -1;
    /* second derivatives: fitted LDA, GGA and hybrids over all-electron atoms */
    if (work == GDFT_FREQ && (!freq || !job->ci->ipkinip || !job->ci->r || !job->ci->irp || job->ref || job->chk))
        return -1;

    double mark = now_sec();
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) {
        gdft_mol_free(&m);
        return -1;
    }

    gdft_job capped = *job;
    capped.nthreads = team_cap(job->nthreads, m.nao);
    job = &capped;
    const gdft_func *fs = job->func;
    gdft_grid grid = { 0 };
    if (fs->is_dft)
        gdft_grid_init_job(&grid, &m, job, (fs->level > 0 || work == GDFT_FORCE || work == GDFT_FREQ) ? 1 : 0, job->nthreads);
    lap_stage(res->stage_ms, GDFT_ST_GRID, &mark);

    gdft_wfn w;
    const int allow_cosx = (work == GDFT_SP || work == GDFT_STAB) && !job->post_hf && !job->prop_flags;
    int status = gdft_scf_run(&w, job, &m, fs->is_dft ? &grid : NULL, warm, allow_cosx, res, &mark);
    if (!status && job->smd) {
        double e_cds = 0.0;
        status = gdft_smd_cds(job, &m, &e_cds, NULL);
        if (!status) {
            res->smd_cds = e_cds, res->energy += e_cds;
            GDFT_COUNTER("smd_cds", e_cds);
        }
    }
    if (!status && job->disp) {
        double e_disp = 0.0;
        status = gdft_disp_d3(job, &m, &e_disp, NULL);
        if (!status)
            res->energy += e_disp;
    }
    if (!status && job->ck) {
        if (gdft_ck_fill(job->ck, job, &m, &w, res->energy))
            res->ck_fail++;
        gdft_ck_write(job, res);
        lap_stage(res->stage_ms, GDFT_ST_SETUP, &mark);
    }
    if (!status && res->prop) {
        status = gdft_prop_run(&w, job, &m, res->prop);
        if (!status) {
            const float *mm = res->prop->mom;
            GDFT_COUNTER("dip", sqrt((double)mm[0] * mm[0] + (double)mm[1] * mm[1] + (double)mm[2] * mm[2]) * 2.541746);
        }
    }
    /* nothing is derived from a wave function that did not converge */
    if (!status && res->scf_unconv)
        work = GDFT_SP;
    if (!status && !res->scf_unconv && (job->post_hf > 0 || fs->mp2_wt != 0.0)) {
        fprintf(stderr,"[d-corr-dbg] post_hf=%d dfb=%p pack=%d nspin=%d unconv=%d\n",job->post_hf,(void*)w.dfb,w.df.pack,m.nspin,res->scf_unconv);
        { /* posthf-entry gap probe: HOMO/LUMO per spin plus the minimum |T2 denominator| over the
           * (i,j,a,b) loops, so the next gate can compare published gaps against PySCF truth (H2eq
           * 1.25 Ha). Indexing mirrors the consumers exactly: occ block [core,core+o), vir block
           * [core+o,core+o+v) with core = max(nfrozen,nzcore) (mp2.c:35-37,41,55,60,64,66 RMP2 reads;
           * cc.c:83-86,131,334,349 identical amplitude-update reads), spin-s base w->eps + s*w->n
           * (mp2.c:100 UMP2 stride). The loop scan is capped at 1M denominators so large systems
           * print the HOMO-LUMO gap only; the printed min is over the same denominators the solvers
           * divide by. Read-only: no status, energy, or wave function effect. */
            const int64_t pfrz = job->nfrozen > 0 ? job->nfrozen : 0;
            const int64_t pnzc = job->nzcore > 0 ? job->nzcore : 0;
            const int64_t pcore = pnzc > pfrz ? pnzc : pfrz;
            const int ns = m.nspin == 2 ? 2 : 1;
            for (int s = 0; s < ns; s++) {
                const double *pes = w.eps + (int64_t)s * w.n;
                const int64_t po = m.nel[s] - pcore, pv = w.nmo - m.nel[s];
                double phomo = 0.0, plumo = 0.0, pgap = 0.0, pmind = 0.0;
                int ploop = 0;
                if (po > 0 && pv > 0) {
                    phomo = pes[pcore + po - 1];
                    plumo = pes[pcore + po];
                    pgap = plumo - phomo;
                    if ((double)po * (double)po * (double)pv * (double)pv <= 1000000.0) {
                        ploop = 1;
                        pmind = 1e300;
                        for (int64_t i = 0; i < po; i++)
                            for (int64_t j = 0; j < po; j++)
                                for (int64_t a = 0; a < pv; a++)
                                    for (int64_t b = 0; b < pv; b++) {
                                        const double ad = fabs(pes[pcore + i] + pes[pcore + j] -
                                            pes[pcore + po + a] - pes[pcore + po + b]);
                                        if (ad < pmind)
                                            pmind = ad;
                                    }
                    } else {
                        pmind = fabs(2.0 * pgap);
                    }
                }
                fprintf(stderr,
                    "[d-corr-gap] spin=%d core=%lld o=%lld v=%lld homo=%.6f lumo=%.6f gap=%.6e minden=%.6e%s\n",
                    s, (long long)pcore, (long long)po, (long long)pv, phomo, plumo, pgap, pmind,
                    ploop ? "" : " (loop-capped)");
            }
        }
        const double e_hf = res->energy;
        double e_corr = 0.0, e_post = e_hf;
        if (job->post_hf == 1 || (job->post_hf == 0 && fs->mp2_wt != 0.0)) {
            status = gdft_mp2_run(&w, job, &m, &e_corr);
            const double wt = fs->mp2_wt != 0.0 ? fs->mp2_wt : 1.0;
            e_post = e_hf + wt * e_corr;
            res->e_corr = wt * e_corr;
        } else if (job->post_hf == 2 || job->post_hf == 3) {
            status = gdft_cc_run(&w, job, &m, job->post_hf == 3, &e_corr);
            e_post = e_hf + e_corr;
            res->e_corr = e_corr;
        } else if (job->post_hf == 4 || job->post_hf == 5) {
            status = gdft_cas_run(&w, job, &m, job->post_hf == 5, &e_post, &e_corr);
            res->e_corr = e_post - e_hf;
        } else if (job->post_hf >= 6 && job->post_hf <= 11) {
            static const int MAP[6] = { 5, 7, 6, 4, 2, 3 }; /* MP3, MP4, MP4SDQ, CISD, QCISD, QCISD(T) */
            status = gdft_posthf_cc(&w, job, &m, MAP[job->post_hf - 6], &e_corr);
            e_post = e_hf + e_corr;
            res->e_corr = e_corr;
        } else if (job->post_hf == 12 || job->post_hf == 13) {
            status = gdft_eomcc_run(&w, job, &m, job->post_hf == 13, res);
            e_post = res->energy;
        }
        if (!status)
            res->energy = e_post;
    }
    if (!status && (work == GDFT_FORCE || work == GDFT_FREQ)) {
        /* the checkpoint keeps the gradient even when the caller gave no buffer for it */
        double *own = res->grad ? NULL : malloc((size_t)(3 * m.natm) * sizeof(double));
        if (own)
            res->grad = own;
        if (job->post_hf > 0 || fs->mp2_wt != 0.0) {
            const int nx = 3 * m.natm;
            double *dxyz = malloc((size_t)nx * sizeof(double));
            if (!dxyz || !res->grad)
                status = -1;
            else {
                memcpy(dxyz, job->xyz, (size_t)nx * sizeof(double));
                for (int q = 0; q < nx && !status; q++) {
                    const double x0 = dxyz[q];
                    double ep = 0.0, em = 0.0;
                    for (int dir = -1; dir <= 1 && !status; dir += 2) {
                        dxyz[q] = x0 + (double)dir * FD_STEP;
                        gdft_job dj = *job;
                        dj.xyz = dxyz, dj.ck = NULL, dj.ck_path = NULL, dj.on_scf = NULL, dj.on_td = NULL;
                        if (dj.scf_err <= 0.0 || dj.scf_err > 1e-6)
                            dj.scf_err = 1e-6;
                        gdft_res dr = { 0 };
                        status = gdft_job_run(&dj, GDFT_SP, warm, &dr);
                        if (dir > 0)
                            ep = dr.energy;
                        else
                            em = dr.energy;
                    }
                    dxyz[q] = x0;
                    res->grad[q] = (ep - em) / (2.0 * FD_STEP);
                }
                res->grad_max = 0.0;
                for (int i = 0; i < nx; i++)
                    res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
                free(dxyz);
            }
        } else {
            status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
            if (!status && job->smd && res->grad) {
                status = gdft_smd_cds(job, &m, NULL, res->grad);
                res->grad_max = 0.0;
                for (int i = 0; i < 3 * m.natm; i++)
                    res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
            }
            if (!status && job->disp && res->grad) {
                status = gdft_disp_d3(job, &m, NULL, res->grad);
                res->grad_max = 0.0;
                for (int i = 0; i < 3 * m.natm; i++)
                    res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
            }
            if (!status && job->root > 0) {
                status = gdft_td_run(&w, job, &m, fs->is_dft ? &grid : NULL, !job->root_tda, res);
                res->grad_max = 0.0;
                for (int i = 0; i < 3 * m.natm; i++)
                    res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
                lap_stage(res->stage_ms, GDFT_ST_TD, &mark);
            }
        }
        GDFT_COUNTER("g_max", res->grad_max);
        {
            double gs = 0.0;
            for (int i = 0; i < 3 * m.natm; i++)
                gs += res->grad[i] * res->grad[i];
            GDFT_COUNTER("g_rms", sqrt(gs / (3 * m.natm)));
        }
        if (!status && job->ck && res->grad) {
            if (gdft_ck_grad(job->ck, res->grad))
                res->ck_fail++;
            gdft_ck_write(job, res);
            lap_stage(res->stage_ms, GDFT_ST_GRADXC, &mark);
        }
        if (own)
            free(own), res->grad = NULL;
    }
    if (!status && work == GDFT_POLAR)
        status = gdft_cphf_polar(&w, job, &m, fs->is_dft ? &grid : NULL, freq->polar);
    if (!status && work == GDFT_FREQ) {
        if (job->eps > 1.0 || m.necp || job->root > 0 || job->func->level > 1 || job->disp > 0 || job->post_hf > 0 || fs->mp2_wt != 0.0)
            status = hess_fd(job, &w, &m, fs->is_dft ? &grid : NULL, res->freq);
        else {
            status = gdft_hess_run(&w, job, &m, fs->is_dft ? &grid : NULL, res->freq);
            if (!status && res->freq->polard)
                status = polar_fd(job, res->freq->polard);
            if (!status) {
                const double *pl = res->freq->polar;
                GDFT_COUNTER("polar", (pl[0] + pl[4] + pl[8]) / 3.0);
            }
        }
    }
    if (!status && (work == GDFT_TDA || work == GDFT_RPA)) {
        status = gdft_td_run(&w, job, &m, fs->is_dft ? &grid : NULL, work == GDFT_RPA, res);
        lap_stage(res->stage_ms, GDFT_ST_TD, &mark);
    }
    if (!status && (work == GDFT_STAB || work == GDFT_STAB_OPT))
        status = gdft_stab_run(&w, job, &m, fs->is_dft ? &grid : NULL, work == GDFT_STAB_OPT, res, &mark);
    if (!status && job->prop_flags && res->spec) {
        if ((job->prop_flags & GDFT_PROP_NMR) && !status)
            status = gdft_nmr_run(&w, job, &m, res->spec);
        if ((job->prop_flags & GDFT_PROP_EPR) && !status)
            status = gdft_epr_run(&w, job, &m, res->spec);
        if ((job->prop_flags & (GDFT_PROP_VCD | GDFT_PROP_ROA)) && res->freq && !status)
            status = gdft_vcd_roa_run(&w, job, &m, res->freq, res->spec);
        if ((job->prop_flags & GDFT_PROP_NBO) && !status)
            status = gdft_nbo_run(&w, job, &m, res->spec);
        if ((job->prop_flags & (GDFT_PROP_CHELPG | GDFT_PROP_MK | GDFT_PROP_HIRSH | GDFT_PROP_CM5 | GDFT_PROP_AIM)) && !status)
            status = gdft_pop_ext_run(&w, job, &m, res->spec);
    }
    gdft_trc_flush();
    gdft_wfn_free(&w, job);
    if (fs->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}
