/* One molecular calculation: setup, SCF, then forces or excited states. */
#include "priv.h"

int gdft_job_run(const gdft_job *job, gdft_work work, gdft_warm *warm, gdft_res *res) {
    double *grad = res->grad;
    memset(res, 0, sizeof(*res));
    res->grad = grad;
    double mark = now_sec();
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) {
        gdft_mol_free(&m);
        return -1;
    }
    const gdft_func *fs = job->func;
    gdft_grid grid = {0};
    if (fs->is_dft) gdft_grid_init(&grid, &m, (fs->level > 0 || work == GDFT_FORCE) ? 1 : 0, job->nthreads);
    lap_stage(res->stage_ms, GDFT_ST_GRID, &mark);

    gdft_wfn w;
    int status = gdft_scf_run(&w, job, &m, fs->is_dft ? &grid : NULL, warm, res, &mark);
    if (!status && work == GDFT_FORCE) status = gdft_grad_run(&w, job, &m, fs->is_dft ? &grid : NULL, res, &mark);
    if (!status && (work == GDFT_TDA || work == GDFT_RPA)) {
        gdft_td_run(&w, job, &m, work == GDFT_RPA, res);
        lap_stage(res->stage_ms, GDFT_ST_TD, &mark);
    }
    gdft_wfn_free(&w, job);
    if (fs->is_dft) gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}
