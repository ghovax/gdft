/* Driver routines for Shimazaki dielectric function, Foster-Boys localization, and self-consistent DDH SCF. */
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_boys.h"
#include "gdft_diel.h"
#include "gdft/gdft_api.h"
#include <math.h>
#include <string.h>

int gdft_diel_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    gdft_spec *spec) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !spec || !job->bl)
        return -1;
    const int64_t n = m->nao, nmo = w->nmo;
    const int ns = m->nspin, natm = m->natm;

    gdft_grid tmp_grid = { 0 };
    const gdft_grid *g = grid;
    if (!g || !g->pts || g->npt <= 0) {
        gdft_grid_init_job(&tmp_grid, m, job, 0, job->nthreads);
        g = &tmp_grid;
    }

    const gdft_mark mark = gdft_arena_mark();
    const int64_t np = g->npt;
    double *fields = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
    double *rho_pack = gdft_take((size_t)(ns * np) * sizeof(double));
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    double *evals_f = gdft_take((size_t)(ns * nmo) * sizeof(double));
    double *iexp_re = gdft_take((size_t)(n * n) * sizeof(double));
    double *iexp_im = gdft_take((size_t)(n * n) * sizeof(double));
    double *eps_a_ax = gdft_take((size_t)natm * sizeof(double));
    double *eps_a_sum = gdft_take_zeros((size_t)natm * sizeof(double));
    if (!fields || !rho_pack || !ao_atm || !evals_f || !iexp_re || !iexp_im || !eps_a_ax || !eps_a_sum) {
        gdft_arena_free(mark);
        if (g == &tmp_grid)
            gdft_grid_free(&tmp_grid);
        return -1;
    }

    int status = gdft_xc_dens(&m->xc_basis, &g->xc_grid, job->bl, ns, 0, w->Ds_f, job->nthreads, fields);
    if (!status) {
        for (int s = 0; s < ns; s++)
            memcpy(rho_pack + (size_t)s * (size_t)np, fields + (size_t)(s * 5) * (size_t)np, (size_t)np * sizeof(double));
        const double vol = gdft_diel_volume(rho_pack, g->xc_grid.wts, NULL, np, ns, natm, 1.0e-3, NULL); /* api double */
        spec->diel_volume = vol;

        for (int64_t mu = 0; mu < n; mu++)
            ao_atm[mu] = m->sh_atm[m->ao_sh[mu]];
        for (int s = 0; s < ns; s++) {
            for (int64_t k = 0; k < nmo; k++)
                evals_f[(size_t)s * (size_t)nmo + (size_t)k] = (double)w->eps[(size_t)s * (size_t)n + (size_t)k];
        }
        int64_t nocc[2] = { m->nel[0], m->nel[1] };
        const double q_len = 1.0e-3; /* api double */
        double eps_sum = 0.0; /* api double */
        for (int ax = 0; ax < 3 && !status; ax++) {
            double qv[3] = { 0.0, 0.0, 0.0 }; /* libcint env double */
            qv[ax] = q_len;
            status = gdft_diel_iexp(m->atm, natm, m->bas, m->nbas, m->env, m->ao_offs, qv, job->nthreads, iexp_re,
                iexp_im);
            if (!status) {
                const double e_ax = gdft_diel_rpa(job->bl, n, nmo, ns, nocc, w->C_f, evals_f, iexp_re, iexp_im, q_len,
                    vol, natm, ao_atm, eps_a_ax); /* api double */
                eps_sum += e_ax;
                for (int a = 0; a < natm; a++)
                    eps_a_sum[a] += eps_a_ax[a];
            }
        }
        if (!status) {
            const int max_atm = (int)(sizeof(spec->diel_eps_atm) / sizeof(spec->diel_eps_atm[0]));
            if (natm > max_atm) {
                status = -1;
            } else {
                spec->diel_eps_inf = eps_sum / 3.0;
                for (int a = 0; a < natm; a++)
                    spec->diel_eps_atm[a] = (double)(eps_a_sum[a] / 3.0); /* api double */
                if (job->ci && job->ci->r) {
                    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
                    if (dip) {
                        spec->diel_eps_sos = gdft_diel_sos(job->bl, n, nmo, ns, nocc, w->C_f, evals_f, dip, vol, NULL);
                        free(dip);
                    }
                }
            }
        }
    }

    gdft_arena_free(mark);
    if (g == &tmp_grid)
        gdft_grid_free(&tmp_grid);
    return status;
}

int gdft_boys_prop_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !spec || !job->bl || !job->ci || !job->ci->r || !job->ci->ovlp)
        return -1;
    const int64_t n = m->nao, nmo = w->nmo, no = m->nel[0];
    const int natm = m->natm;
    if (no <= 0)
        return 0;
    const int64_t max_lmo = (int64_t)(sizeof(spec->boys_ncent) / sizeof(spec->boys_ncent[0]));
    if (no > max_lmo)
        return GDFT_ERR_ALLOC;

    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
    double *ovlp = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, job->nthreads);
    if (!dip || !ovlp) {
        free(dip);
        free(ovlp);
        return -1;
    }

    const gdft_mark mark = gdft_arena_mark();
    double *c_occ = gdft_take((size_t)(n * no) * sizeof(double));
    double *lmo = gdft_take((size_t)(n * no) * sizeof(double));
    double *pop = gdft_take((size_t)(no * natm) * sizeof(double));
    int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
    int *ncent = gdft_take((size_t)no * sizeof(int));
    int *cent = gdft_take((size_t)(no * 2) * sizeof(int));
    if (!c_occ || !lmo || !pop || !ao_atm || !ncent || !cent) {
        gdft_arena_free(mark);
        free(dip);
        free(ovlp);
        return GDFT_ERR_ALLOC;
    }

    for (int64_t mu = 0; mu < n; mu++) {
        ao_atm[mu] = m->sh_atm[m->ao_sh[mu]];
        memcpy(c_occ + mu * no, w->C_f + mu * nmo, (size_t)no * sizeof(double));
    }

    double spread = 0.0;
    int iters = 0;
    int st = gdft_boys_localize(job->bl, n, no, c_occ, dip, 100, 1.0e-6, lmo, NULL, &spread, &iters);
    if (st >= 0) {
        gdft_boys_mulliken_pop(job->bl, n, no, natm, ao_atm, lmo, ovlp, pop);
        gdft_boys_assign_bonds(pop, no, natm, 0.2, 2, ncent, cent);
        spec->boys_spread = (double)spread; /* api double */
        spec->boys_nocc = (int)no;
        spec->boys_iters = iters;
        for (int64_t i = 0; i < no; i++) {
            spec->boys_ncent[i] = ncent[i];
            spec->boys_cent[i * 2 + 0] = cent[i * 2 + 0];
            spec->boys_cent[i * 2 + 1] = cent[i * 2 + 1];
        }
        st = 0;
    }

    gdft_arena_free(mark);
    free(dip);
    free(ovlp);
    return st;
}

int gdft_ddh_run(const gdft_job *job, const gdft_ddh_opt *opt, gdft_ddh_res *dres, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    if (!job || !job->func || !opt || !dres || !res)
        return -1;
    memset(dres, 0, sizeof(*dres));

    const gdft_ddh_kind kind = (gdft_ddh_kind)opt->kind;
    const int sc_eps = opt->sc_eps;
    const int max_outer = sc_eps ? (opt->max_outer > 0 ? opt->max_outer : 12) : 1;
    const double tol = opt->eps_tol > 0.0 ? opt->eps_tol : 1.0e-3; /* api double */
    double eps = opt->eps_init > 1.0 ? opt->eps_init : 2.0; /* api double */
    double rho_bar = 0.05; /* initial average electron density in bohr^-3, api double */

    int nelec = -job->charge;
    for (int a = 0; a < job->natm; a++)
        nelec += job->z[a];
    if (nelec <= 0)
        return -1;

    gdft_spec local_spec;
    gdft_spec *orig_spec = res->spec;
    gdft_spec *spec_ptr = orig_spec ? orig_spec : &local_spec;
    gdft_ddh_param dp;
    gdft_scf_state scf_st = { 0 };
    int converged = 0;
    int ret = 0;
    int it = 0;
    double prev_eps = 0.0;
    double prev_res = 0.0;

    for (it = 0; it < max_outer; it++) {
        if (gdft_ddh_params(kind, eps, rho_bar, opt->b_bechstedt, &dp) != 0) {
            ret = -1;
            goto done;
        }

        gdft_func fn = *job->func;
        fn.hyb_x = dp.hyb_x;
        fn.hyb_lr = dp.hyb_lr;
        fn.omega = dp.omega;

        double wt_buf[4] = { 0.0, 0.0, 0.0, 0.0 };
        if (kind == GDFT_DDH_SVWN || kind == GDFT_DDH_DS_SVWN || kind == GDFT_DDH_DDFT_VWN) {
            if (fn.xc.cnt < 2) {
                ret = -2;
                goto done;
            }
            wt_buf[0] = dp.w_slater;
            wt_buf[1] = dp.w_vwn;
        } else if (kind == GDFT_DDH_BLYP) {
            if (fn.xc.cnt < 2) {
                ret = -2;
                goto done;
            }
            wt_buf[0] = dp.w_b88;
            wt_buf[1] = dp.w_lyp;
        } else if (kind == GDFT_DDH_DS_EX_VWN) {
            if (fn.xc.cnt < 1) {
                ret = -2;
                goto done;
            }
            wt_buf[0] = dp.w_vwn;
        } else if (kind == GDFT_DDH_DS_EX_LYP) {
            if (fn.xc.cnt < 1) {
                ret = -2;
                goto done;
            }
            wt_buf[0] = dp.w_lyp;
        }
        fn.xc.wt = wt_buf;

        gdft_job j_iter = *job;
        j_iter.func = &fn;
        j_iter.prop_flags |= GDFT_PROP_DIEL;

        memset(spec_ptr, 0, sizeof(*spec_ptr));
        res->spec = spec_ptr;
        const int st = gdft_job_run(&j_iter, GDFT_SP, &scf_st, res);
        if (st != 0 || res->scf_unconv) {
            ret = st != 0 ? st : -1;
            goto done;
        }

        const double eps_new = spec_ptr->diel_eps_inf; /* api double */
        const double vol = spec_ptr->diel_volume; /* api double */
        const double rho_new = (vol > 1.0e-6) ? ((double)nelec / vol) : rho_bar; /* api double */

        dres->eps_inf = eps_new;
        dres->eps_sos = spec_ptr->diel_eps_sos;
        dres->volume = vol;
        dres->omega = dp.omega;
        dres->hyb_x = dp.hyb_x;
        dres->hyb_lr = dp.hyb_lr;
        dres->w_slater = dp.w_slater;
        dres->w_b88 = dp.w_b88;
        dres->w_vwn = dp.w_vwn;
        dres->w_lyp = dp.w_lyp;
        dres->outer_iters = it + 1;
        memcpy(dres->eps_atm, spec_ptr->diel_eps_atm, sizeof(dres->eps_atm));

        if (!sc_eps || fabs(eps_new - eps) < tol) {
            converged = 1;
            break;
        }
        const double eps_res = eps_new - eps;
        double mix = 1.0;
        if (it > 0) {
            const double deps = eps - prev_eps;
            const double dres = eps_res - prev_res;
            if (fabs(dres) > 1.0e-14 * fmax(1.0, fabs(deps))) {
                const double w = -deps / dres;
                if (w > 0.0)
                    mix = w < 1.0 ? w : 1.0;
            }
        }
        prev_eps = eps;
        prev_res = eps_res;
        eps = (1.0 - mix) * eps + mix * eps_new;
        rho_bar = (1.0 - mix) * rho_bar + mix * rho_new;
    }

done:
    free(scf_st.dm);
    res->spec = orig_spec;
    dres->converged = converged;
    return ret;
}
