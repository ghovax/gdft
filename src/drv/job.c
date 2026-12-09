/* One molecular calculation: setup, SCF, then forces or excited states. */
#include "../../include/gdft/gdft_pg.h"
#include "../../include/gdft/gdft_trc.h"
#include "priv.h"
#include "gdft_arena.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_api.h"

void gdft_job_init(gdft_job *job) {
    if (!job)
        return;
    memset(job, 0, sizeof(*job));
    job->grid_prune_tol = 1e-12;
    job->xc_ao_cut = 1e-10;
    job->xc_dens_cut = 1e-12;
    job->xc_fxc_cut = 1e-8;
    job->scf_err = 1e-7;
    job->scf_e_tol = 1e-10;
    job->scf_maxit = 128;
    job->scf_diis_max = 16;
    job->scf_diis_cmax = 10.0;
    job->scf_inc_max = 8;
    job->dfit_tol = 1e-11;
    job->dfit_metric_tol = 1e-10;
    job->dfit_grad_tol = 1e-11;
    job->cosx_screen_tol = 1e-8;
    job->becke_cut = 1e-14;
    job->int_basistransform = 1e-7;
    job->cc_diis_max = 8;
    job->cc_schwarz_tol = 1e-12;
    job->cphf_maxit = 64;
    job->cphf_tol = 1e-9;
    job->td_tol = 1e-7;
    job->td_conv = 1e-7;
    job->td_maxit = 64;
    job->nmr_tol = 1e-9;
    job->cas_maxit = 64;
    job->scan_maxit = 32;
    job->scan_gtol = 1e-4;
    job->mem_budget_bytes = 1024ULL << 20;
    job->xc_cache_bytes = 512ULL << 20;
    job->mp2_batch_bytes = 256ULL << 20;
    job->scf_grid_grad_min = 1e-5;
    job->scf_grid_grad_rel = 1e2;
    job->scf_grid_de_min = 1e-6;
    job->scf_grid_de_rel = 1e4;
    job->scf_grid_fine_reserve = 16;
    job->scf_grid_diis_keep = 8;
    job->scf_df_chunk = 32;
    job->scf_inc_k_reset = 1e-3;
    job->scf_inc_k_dd_min = 1e-14;
    job->scf_cosx_inc_min_tol = 1e-12;
    job->scf_cosx_inc_rel_tol = 1e-5;
    job->scf_floor_err_ratio = 0.5;
    job->scf_floor_de_fac = 0.1;
    job->scf_floor_rmsd_fac = 4.0;
    job->scf_floor_err_fac = 10.0;
    job->grid_coarse_rad_h = 32;
    job->grid_coarse_rad_x = 32;
    job->grid_coarse_nang = 110;
    job->grid_coarse_unpruned = 0;
    job->df_ex_kblk = 16;
    job->df_ex_tile = 32;
    job->df_ex_panel_bytes = 256ULL << 10;
    job->cc_ab_blk = 16;
    job->cc_pblk = 512;
    job->cc_bblk_t = 32;
    job->cc_r2_ab_blk = 32;
    job->cc_triples_nc_blk = 8;
    job->cc_triples_o3_cap = 131072;
    job->df_cache_slots = 8;
    job->df_cache_budget = 256ULL << 20;
    job->df_cache_max_entry = 128ULL << 20;
    job->df_pack_incore_bytes = 2048ULL << 20;
    job->df_bpq_tile_bytes = 8ULL << 20;
    job->df_bpq_tile_max = 16;
    job->mp2_occ_tile_bytes = 8ULL << 20;
    job->mp2_occ_tile_max = 8;
    job->opt_conv = 1.0;
    job->pbc_nk = 1;
    gdft_stream_cfg scfg;
    gdft_stream_cfg_init(&scfg);
    job->stream_cache_bytes = scfg.cache_bytes;
    job->stream_qqr_ext_fac = scfg.qqr_ext_fac;
    job->stream_dtol_fac = scfg.dtol_fac;
    job->marij_cell_h = scfg.marij_cell_h;
    job->marij_ovlp_max = scfg.marij_ovlp_max;
    job->marij_mp_fac = scfg.marij_mp_fac;
    for (int l = 0; l < 5; l++)
        job->marij_ws[l] = scfg.marij_ws[l];
}

static void job_fill_defaults(gdft_job *j) {
    gdft_job d;
    gdft_job_init(&d);
    if (j->grid_prune_tol <= 0.0) j->grid_prune_tol = d.grid_prune_tol;
    if (j->xc_ao_cut <= 0.0) j->xc_ao_cut = d.xc_ao_cut;
    if (j->xc_dens_cut <= 0.0) j->xc_dens_cut = d.xc_dens_cut;
    if (j->xc_fxc_cut <= 0.0) j->xc_fxc_cut = d.xc_fxc_cut;
    if (j->scf_e_tol <= 0.0) j->scf_e_tol = d.scf_e_tol;
    if (j->scf_diis_cmax <= 0.0) j->scf_diis_cmax = d.scf_diis_cmax;
    if (j->scf_inc_max <= 0) j->scf_inc_max = d.scf_inc_max;
    if (j->dfit_grad_tol <= 0.0) j->dfit_grad_tol = d.dfit_grad_tol;
    if (j->cosx_screen_tol <= 0.0) j->cosx_screen_tol = d.cosx_screen_tol;
    if (j->becke_cut <= 0.0) j->becke_cut = d.becke_cut;
    if (j->cc_diis_max <= 0) j->cc_diis_max = d.cc_diis_max;
    if (j->cc_schwarz_tol <= 0.0) j->cc_schwarz_tol = d.cc_schwarz_tol;
    if (j->cphf_maxit <= 0) j->cphf_maxit = d.cphf_maxit;
    if (j->cphf_tol <= 0.0) j->cphf_tol = d.cphf_tol;
    if (j->td_tol <= 0.0) j->td_tol = d.td_tol;
    if (j->nmr_tol <= 0.0) j->nmr_tol = d.nmr_tol;
    if (j->cas_maxit <= 0) j->cas_maxit = d.cas_maxit;
    if (j->scan_maxit <= 0) j->scan_maxit = d.scan_maxit;
    if (j->scan_gtol <= 0.0) j->scan_gtol = d.scan_gtol;
    if (j->mem_budget_bytes == 0) j->mem_budget_bytes = d.mem_budget_bytes;
    if (j->xc_cache_bytes == 0) j->xc_cache_bytes = d.xc_cache_bytes;
    if (j->mp2_batch_bytes == 0) j->mp2_batch_bytes = d.mp2_batch_bytes;
    if (j->scf_grid_grad_min <= 0.0) j->scf_grid_grad_min = d.scf_grid_grad_min;
    if (j->scf_grid_grad_rel <= 0.0) j->scf_grid_grad_rel = d.scf_grid_grad_rel;
    if (j->scf_grid_de_min <= 0.0) j->scf_grid_de_min = d.scf_grid_de_min;
    if (j->scf_grid_de_rel <= 0.0) j->scf_grid_de_rel = d.scf_grid_de_rel;
    if (j->scf_grid_fine_reserve <= 0) j->scf_grid_fine_reserve = d.scf_grid_fine_reserve;
    if (j->scf_grid_diis_keep <= 0) j->scf_grid_diis_keep = d.scf_grid_diis_keep;
    if (j->scf_df_chunk <= 0) j->scf_df_chunk = d.scf_df_chunk;
    if (j->scf_inc_k_reset <= 0.0) j->scf_inc_k_reset = d.scf_inc_k_reset;
    if (j->scf_inc_k_dd_min <= 0.0) j->scf_inc_k_dd_min = d.scf_inc_k_dd_min;
    if (j->scf_cosx_inc_min_tol <= 0.0) j->scf_cosx_inc_min_tol = d.scf_cosx_inc_min_tol;
    if (j->scf_cosx_inc_rel_tol <= 0.0) j->scf_cosx_inc_rel_tol = d.scf_cosx_inc_rel_tol;
    if (j->scf_floor_err_ratio <= 0.0) j->scf_floor_err_ratio = d.scf_floor_err_ratio;
    if (j->scf_floor_de_fac <= 0.0) j->scf_floor_de_fac = d.scf_floor_de_fac;
    if (j->scf_floor_rmsd_fac <= 0.0) j->scf_floor_rmsd_fac = d.scf_floor_rmsd_fac;
    if (j->scf_floor_err_fac <= 0.0) j->scf_floor_err_fac = d.scf_floor_err_fac;
    if (j->grid_coarse_rad_h <= 0) j->grid_coarse_rad_h = d.grid_coarse_rad_h;
    if (j->grid_coarse_rad_x <= 0) j->grid_coarse_rad_x = d.grid_coarse_rad_x;
    if (j->grid_coarse_nang <= 0) j->grid_coarse_nang = d.grid_coarse_nang;
    if (j->df_ex_kblk <= 0) j->df_ex_kblk = d.df_ex_kblk;
    if (j->df_ex_tile <= 0) j->df_ex_tile = d.df_ex_tile;
    if (j->df_ex_panel_bytes == 0) j->df_ex_panel_bytes = d.df_ex_panel_bytes;
    if (j->cc_ab_blk <= 0) j->cc_ab_blk = d.cc_ab_blk;
    if (j->cc_pblk <= 0) j->cc_pblk = d.cc_pblk;
    if (j->cc_bblk_t <= 0) j->cc_bblk_t = d.cc_bblk_t;
    if (j->cc_r2_ab_blk <= 0) j->cc_r2_ab_blk = d.cc_r2_ab_blk;
    if (j->cc_triples_nc_blk <= 0) j->cc_triples_nc_blk = d.cc_triples_nc_blk;
    if (j->cc_triples_o3_cap <= 0) j->cc_triples_o3_cap = d.cc_triples_o3_cap;
    if (j->df_cache_slots <= 0) j->df_cache_slots = d.df_cache_slots;
    if (j->df_cache_budget == 0) j->df_cache_budget = d.df_cache_budget;
    if (j->df_cache_max_entry == 0) j->df_cache_max_entry = d.df_cache_max_entry;
    if (j->df_pack_incore_bytes == 0) j->df_pack_incore_bytes = d.df_pack_incore_bytes;
    if (j->df_bpq_tile_bytes == 0) j->df_bpq_tile_bytes = d.df_bpq_tile_bytes;
    if (j->df_bpq_tile_max <= 0) j->df_bpq_tile_max = d.df_bpq_tile_max;
    if (j->mp2_occ_tile_bytes == 0) j->mp2_occ_tile_bytes = d.mp2_occ_tile_bytes;
    if (j->mp2_occ_tile_max <= 0) j->mp2_occ_tile_max = d.mp2_occ_tile_max;
    if (j->stream_cache_bytes == 0) j->stream_cache_bytes = d.stream_cache_bytes;
    if (j->stream_qqr_ext_fac <= 0.0) j->stream_qqr_ext_fac = d.stream_qqr_ext_fac;
    if (j->stream_dtol_fac <= 0.0) j->stream_dtol_fac = d.stream_dtol_fac;
    if (j->marij_cell_h <= 0.0) j->marij_cell_h = d.marij_cell_h;
    if (j->marij_ovlp_max <= 0.0) j->marij_ovlp_max = d.marij_ovlp_max;
    if (j->marij_mp_fac <= 0.0) j->marij_mp_fac = d.marij_mp_fac;
    for (int l = 0; l < 5; l++)
        if (j->marij_ws[l] <= 0.0) j->marij_ws[l] = d.marij_ws[l];
}

const char *gdft_stage_name(int stage) {
    static const char *const NAMES[GDFT_ST_COUNT] = { "grid", "setup", "jk", "xc", "linalg",
        "grad1e", "grad2e", "gradxc", "td" };
    return stage >= 0 && stage < GDFT_ST_COUNT ? NAMES[stage] : "";
}

int gdft_job_run(const gdft_job *job, gdft_work work, gdft_warm *warm, gdft_res *res) {
    if (!job || !res)
        return -1;
    if (gdft_validate_job(job, work, NULL) != GDFT_OK)
        return -1;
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
    if (job->unres && (job->root > 0 || job->ref || job->chk))
        return -1;
    /* second derivatives: fitted LDA, GGA, hybrids and MP2/DH over all-electron atoms */
    if (work == GDFT_FREQ && (!freq || !job->ci->ipkinip || !job->ci->r || !job->ci->irp || job->ref || job->chk || job->post_hf >= 2))
        return -1;
    /* range-separated hybrid post-HF is not implemented; fail loud instead of dropping hyb_lr */
    if (job->func && job->func->hyb_lr != 0.0
        && (job->post_hf > 0 || job->func->mp2_wt != 0.0))
        return -1;

    const int saved_bl_thr = (job->bl && job->bl->get_threads) ? job->bl->get_threads() : 0;
    if (job->bl && job->bl->set_threads)
        job->bl->set_threads(1);

    double mark = now_sec();
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) {
        gdft_mol_free(&m);
        if (job->bl && job->bl->set_threads && saved_bl_thr > 0)
            job->bl->set_threads(saved_bl_thr);
        return -1;
    }

    gdft_job capped = *job;
    job_fill_defaults(&capped);
    if (job->func && job->func->is_dft && (work == GDFT_FORCE || work == GDFT_FREQ) && capped.grid_lvl == 0)
        capped.grid_lvl = (job->func->level >= 2 || work == GDFT_FREQ) ? 4 : 3;
    gdft_pin_threads(capped.nthreads);
    job = &capped;
    const gdft_func *fs = job->func;
    gdft_grid grid = { 0 };
    int grid_live = 0;
    if (fs->is_dft) {
        lap_stage(res->stage_ms, GDFT_ST_SETUP, &mark);
        gdft_grid_init_job(&grid, &m, job, (fs->level > 0 || work == GDFT_FORCE || work == GDFT_FREQ) ? 1 : 0, job->nthreads);
        grid_live = 1;
        lap_stage(res->stage_ms, GDFT_ST_GRID, &mark);
    } else {
        lap_stage(res->stage_ms, GDFT_ST_SETUP, &mark);
    }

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
            res->e_disp = e_disp, res->energy += e_disp;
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
            const double *mm = res->prop->mom;
            GDFT_COUNTER("dip", sqrt((double)mm[0] * mm[0] + (double)mm[1] * mm[1] + (double)mm[2] * mm[2]) * 2.541746);
        }
    }
    /* nothing is derived from a wave function that did not converge */
    if (!status && res->scf_unconv)
        work = GDFT_SP;
    const int need_force = (work == GDFT_FORCE || work == GDFT_FREQ);
    double *own = NULL;
    if (!status && need_force) {
        own = res->grad ? NULL : calloc((size_t)(3 * m.natm), sizeof(double));
        if (own)
            res->grad = own;
        if (!res->grad)
            status = -1;
    }
    if (!status && !res->scf_unconv && (job->post_hf > 0 || fs->mp2_wt != 0.0)) {
        if (grid_live && work == GDFT_SP && !job->prop_flags) {
            gdft_grid_free(&grid);
            memset(&grid, 0, sizeof(grid));
            grid_live = 0;
        }
        const double e_hf = res->energy;
        double e_corr = 0.0, e_post = e_hf;
        const int is_mp2 = (job->post_hf == 1 || (job->post_hf == 0 && fs->mp2_wt != 0.0));
        if (is_mp2) {
            status = gdft_mp2_run(&w, job, &m, &e_corr);
            const double wt = fs->mp2_wt != 0.0 ? fs->mp2_wt : 1.0;
            e_post = e_hf + wt * e_corr;
            res->e_corr = wt * e_corr;
        } else if (job->post_hf == 2 || job->post_hf == 3) {
            if (need_force && res->grad) {
                status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
                if (!status)
                    status = gdft_posthf_cc_grad(&w, job, &m, job->post_hf == 3, &e_corr, res->grad);
            } else
                status = gdft_cc_run(&w, job, &m, job->post_hf == 3, &e_corr);
            e_post = e_hf + e_corr;
            res->e_corr = e_corr;
        } else if (job->post_hf == 4 || job->post_hf == 5) {
            if (need_force && res->grad) {
                if (job->post_hf == 5)
                    status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
                if (!status)
                    status = gdft_cas_run_grad(&w, job, &m, job->post_hf == 5, &e_post, &e_corr, res->grad);
            } else
                status = gdft_cas_run(&w, job, &m, job->post_hf == 5, &e_post, &e_corr);
            res->e_corr = e_post - e_hf;
        } else if (job->post_hf >= 6 && job->post_hf <= 11) {
            static const int MAP[6] = { 5, 7, 6, 4, 2, 3 }; /* MP3, MP4, MP4SDQ, CISD, QCISD, QCISD(T) */
            if (need_force && res->grad) {
                status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
                if (!status)
                    status = gdft_posthf_cc_grad(&w, job, &m, MAP[job->post_hf - 6], &e_corr, res->grad);
            } else
                status = gdft_posthf_cc(&w, job, &m, MAP[job->post_hf - 6], &e_corr);
            e_post = e_hf + e_corr;
            res->e_corr = e_corr;
        } else if (job->post_hf == 12 || job->post_hf == 13) {
            if (need_force) {
                status = -1;
            } else {
                double *saved_grad = res->grad;
                res->grad = NULL;
                status = gdft_eomcc_run(&w, job, &m, job->post_hf == 13, res);
                res->grad = saved_grad;
            }
            e_post = res->energy;
        } else if (job->post_hf == 14 || job->post_hf == 15) {
            if (need_force || !res->states || res->state_cap <= 0) {
                status = -1;
            } else {
                const int ns = (job->nstates > 0 && job->nstates <= res->state_cap) ? job->nstates : res->state_cap;
                const gdft_mark emk = gdft_arena_mark();
        double *evals = gdft_take_zeros((size_t)ns * sizeof(double));
                if (!evals) {
                    status = -1;
                } else {
                    status = gdft_eom_ipeasf_run(&w, job, &m, job->post_hf == 14 ? GDFT_EOM_IP : GDFT_EOM_EA, ns, evals, NULL);
                    if (!status) {
                        for (int s = 0; s < ns; s++) {
                            memset(&res->states[s], 0, sizeof(gdft_state));
                            res->states[s].ha = evals[s];
                            res->states[s].mult = 2;
                            snprintf(res->states[s].sym, sizeof(res->states[s].sym), "A");
                        }
                        res->n_ex = ns;
                    }
                    gdft_arena_free(emk);
                }
            }
            e_post = res->energy;
        }
        if (!status)
            res->energy = e_post;
    }
    int defer_mp2_grad = 0;
    if (!status && need_force) {
        const int is_mp2 = (job->post_hf == 1 || (job->post_hf == 0 && fs->mp2_wt != 0.0));
        const int mp2_analytic = is_mp2 && w.dfb && !w.df.pack;
        const int posthf_done = (job->post_hf >= 2 && job->post_hf <= 13);
        if (is_mp2 && !mp2_analytic)
            status = -1;
        else if (!posthf_done) {
            status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
            if (!status && mp2_analytic && res->grad) {
                if (work == GDFT_FREQ && !fs->is_dft && job->root <= 0)
                    defer_mp2_grad = 1;
                else
                    status = gdft_mp2_grad(&w, job, &m, fs->is_dft ? &grid : NULL,
                        fs->mp2_wt != 0.0 ? fs->mp2_wt : 1.0, res->grad);
            }
        }
        if (!status && res->grad) {
            res->grad_max = 0.0;
            for (int i = 0; i < 3 * m.natm; i++)
                res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
        }
        if (!status && res->grad) {
            if (!status && job->smd) {
                status = gdft_smd_cds(job, &m, NULL, res->grad);
                res->grad_max = 0.0;
                for (int i = 0; i < 3 * m.natm; i++)
                    res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
            }
            if (!status && job->disp) {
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
        if (res->grad) {
            double gs = 0.0;
            for (int i = 0; i < 3 * m.natm; i++)
                gs += res->grad[i] * res->grad[i];
            GDFT_COUNTER("g_rms", sqrt(gs / (3 * m.natm)));
        }
        if (!status && job->ck && res->grad && !defer_mp2_grad) {
            if (gdft_ck_grad(job->ck, res->grad))
                res->ck_fail++;
            gdft_ck_write(job, res);
            lap_stage(res->stage_ms, GDFT_ST_GRADXC, &mark);
        }
    }
    if (!status && work == GDFT_POLAR)
        status = gdft_cphf_polar(&w, job, &m, fs->is_dft ? &grid : NULL, freq->polar);
    if (!status && work == GDFT_FREQ) {
        const int is_mp2 = (job->post_hf == 1 || (job->post_hf == 0 && fs->mp2_wt != 0.0));
        const int mp2_hess = is_mp2 && w.dfb && !w.df.pack;
        if (is_mp2 && !mp2_hess) {
            status = -1;
        } else if (mp2_hess) {
            gdft_cphf_nuc nuc = { 0 };
            status = gdft_hess_run_nuc(&w, job, &m, fs->is_dft ? &grid : NULL, res->freq, &nuc);
            if (!status)
                status = gdft_mp2_hess_grad(&w, job, &m, fs->is_dft ? &grid : NULL, &nuc,
                    fs->mp2_wt != 0.0 ? fs->mp2_wt : 1.0, res->freq->hess, res->freq->dipd,
                    defer_mp2_grad ? res->grad : NULL);
            if (!status && defer_mp2_grad && res->grad) {
                res->grad_max = 0.0;
                for (int i = 0; i < 3 * m.natm; i++)
                    res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
                if (job->ck) {
                    if (gdft_ck_grad(job->ck, res->grad))
                        res->ck_fail++;
                    gdft_ck_write(job, res);
                }
            }
            gdft_cphf_nuc_free(&nuc);
        } else {
            status = gdft_hess_run(&w, job, &m, fs->is_dft ? &grid : NULL, res->freq);
            if (!status && job->root > 0)
                status = gdft_td_hess(&w, job, &m, fs->is_dft ? &grid : NULL, res->freq);
        }
        if (!status && job->disp > 0)
            status = gdft_disp_d3_hess(job, &m, res->freq->hess);
        if (!status && job->smd)
            status = gdft_smd_cds_hess(job, &m, res->freq->hess);
        if (!status) {
            const double *pl = res->freq->polar;
            GDFT_COUNTER("polar", (pl[0] + pl[4] + pl[8]) / 3.0);
        }
    }
    if (own)
        free(own), res->grad = NULL;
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
        if ((job->prop_flags & GDFT_PROP_DIEL) && !status)
            status = gdft_diel_prop_run(&w, job, &m, fs->is_dft ? &grid : NULL, res->spec);
        if ((job->prop_flags & GDFT_PROP_BOYS) && !status)
            status = gdft_boys_prop_run(&w, job, &m, res->spec);
    }
    gdft_trc_flush();
    gdft_wfn_free(&w, job);
    if (grid_live)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    if (job->bl && job->bl->set_threads && saved_bl_thr > 0)
        job->bl->set_threads(saved_bl_thr);
    return status;
}
