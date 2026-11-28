/* One molecular calculation: setup, SCF, then forces or excited states. */
#include "priv.h"
#include "../../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* Small molecules lose more to team wake-up and barriers than they gain: orbital counts below which the team is
 * capped, and the caps. */
enum { NAO_SMALL = 48, NAO_MID = 96, TEAM_SMALL = 4, TEAM_MID = 8 };

const char *gdft_stage_name(int stage) {
    static const char *const NAMES[GDFT_ST_COUNT] = {"grid",   "setup",  "jk",     "xc", "linalg",
                                                     "grad1e", "grad2e", "gradxc", "td"};
    return stage >= 0 && stage < GDFT_ST_COUNT ? NAMES[stage] : "";
}

static int team_cap(int nthreads, int64_t nao) {
    const int cap = nao < NAO_SMALL ? TEAM_SMALL : nao < NAO_MID ? TEAM_MID : nthreads;
    return nthreads < cap ? nthreads : cap;
}

int gdft_job_run(const gdft_job *job, gdft_work work, gdft_warm *warm, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    double *grad = res->grad;
    gdft_prop *prop = res->prop;
    gdft_state *states = res->states;
    gdft_freq *freq = res->freq;
    const int state_cap = res->state_cap;
    memset(res, 0, sizeof(*res));
    res->grad = grad, res->prop = prop, res->freq = freq;
    res->states = states, res->state_cap = state_cap;
    /* excited states and the replacing backends are restricted */
    if (job->unres && (work == GDFT_TDA || work == GDFT_RPA || job->root > 0 || job->ref || job->chk)) return -1;
    /* second derivatives: fitted LDA, GGA and hybrids over all-electron atoms */
    if (work == GDFT_FREQ && (!freq || !job->ci->ipkinip || !job->ci->r || !job->ci->irp || job->root > 0 || job->ref ||
                              job->chk || job->func->level > 1))
        return -1;
    /* a continuum reaches the ground state and its gradient */
    if (job->eps > 1.0 && (work == GDFT_TDA || work == GDFT_RPA || work == GDFT_FREQ || job->root > 0)) return -1;
    double mark = now_sec();
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) {
        gdft_mol_free(&m);
        return -1;
    }
    if (work == GDFT_FREQ && m.necp) {
        gdft_mol_free(&m);
        return -1;
    }
    gdft_job capped = *job;
    capped.nthreads = team_cap(job->nthreads, m.nao);
    job = &capped;
#ifdef _OPENMP
    /* regions without an explicit team size follow the same cap */
    const int saved = omp_get_max_threads();
    omp_set_num_threads(capped.nthreads > 0 ? capped.nthreads : saved);
#endif
    const gdft_func *fs = job->func;
    gdft_grid grid = {0};
    if (fs->is_dft) gdft_grid_init(&grid, &m, (fs->level > 0 || work == GDFT_FORCE || work == GDFT_FREQ) ? 1 : 0, job->nthreads);
    lap_stage(res->stage_ms, GDFT_ST_GRID, &mark);

    gdft_wfn w;
    int status = gdft_scf_run(&w, job, &m, fs->is_dft ? &grid : NULL, warm, res, &mark);
    if (!status && job->ck) {
        if (gdft_ck_fill(job->ck, job, &m, &w, res->energy)) res->ck_fail++;
        gdft_ck_write(job, res);
        lap_stage(res->stage_ms, GDFT_ST_SETUP, &mark);
    }
    if (!status && res->prop) status = gdft_prop_run(&w, job, &m, res->prop);
    /* nothing is derived from a wave function that did not converge */
    if (!status && res->scf_unconv) work = GDFT_SP;
    if (!status && (work == GDFT_FORCE || work == GDFT_FREQ)) {
        /* the checkpoint keeps the gradient even when the caller gave no buffer for it */
        double *own = res->grad ? NULL : malloc((size_t)(3 * m.natm) * sizeof(double));
        if (own) res->grad = own;
        status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
        if (!status && job->root > 0) {
            status = gdft_td_run(&w, job, &m, fs->is_dft ? &grid : NULL, !job->root_tda, res);
            res->grad_max = 0.0;
            for (int i = 0; i < 3 * m.natm; i++) res->grad_max = fmax(res->grad_max, fabs(res->grad[i]));
            lap_stage(res->stage_ms, GDFT_ST_TD, &mark);
        }
        if (!status && job->ck && res->grad) {
            if (gdft_ck_grad(job->ck, res->grad)) res->ck_fail++;
            gdft_ck_write(job, res);
            lap_stage(res->stage_ms, GDFT_ST_GRADXC, &mark);
        }
        if (own) free(own), res->grad = NULL;
    }
    if (!status && work == GDFT_FREQ) status = gdft_hess_run(&w, job, &m, fs->is_dft ? &grid : NULL, res->freq);
    if (!status && (work == GDFT_TDA || work == GDFT_RPA)) {
        status = gdft_td_run(&w, job, &m, fs->is_dft ? &grid : NULL, work == GDFT_RPA, res);
        lap_stage(res->stage_ms, GDFT_ST_TD, &mark);
    }
    gdft_wfn_free(&w, job);
    if (fs->is_dft) gdft_grid_free(&grid);
    gdft_mol_free(&m);
#ifdef _OPENMP
    omp_set_num_threads(saved);
#endif
    return status;
}
