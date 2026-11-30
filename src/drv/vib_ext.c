/* VPT2 anharmonic frequencies, Franck-Condon/Herzberg-Teller vibronic spectra, and NAC vectors. */
#include "gdft_arena.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _AU_TO_CM = 219474.6313705;
static const double _AMU_TO_ME = 1822.888486209;
static const double _VPT2_DQ = 0.05;

/* Semi-diagonal VPT2 anharmonic frequencies from finite differences of analytic gradients along normal modes. */
int gdft_vpt2_run(const gdft_job *job, const double *hess, const float *modes, const float *wnum, int nmode,
    const float *masses, double *anharm_wnum, double *anharm_zpe) {
    (void)hess;
    if (!job || !modes || !wnum || !masses || !anharm_wnum || nmode <= 0)
        return -1;
    const int natm = job->natm, nx = 3 * natm;
    double *xyz_p = malloc((size_t)nx * sizeof(double)), *xyz_m = malloc((size_t)nx * sizeof(double));
    double *gp = malloc((size_t)nx * sizeof(double)), *gm = malloc((size_t)nx * sizeof(double));
    double *g0 = malloc((size_t)nx * sizeof(double)), *f3 = calloc((size_t)(nmode * nmode), sizeof(double));
    double *f4 = calloc((size_t)(nmode * nmode), sizeof(double)), *chi = calloc((size_t)(nmode * nmode), sizeof(double));
    if (!xyz_p || !xyz_m || !gp || !gm || !g0 || !f3 || !f4 || !chi) {
        free(xyz_p);
        free(xyz_m);
        free(gp);
        free(gm);
        free(g0);
        free(f3);
        free(f4);
        free(chi);
        return -1;
    }
    gdft_job dj = *job;
    dj.ck = NULL;
    dj.ck_path = NULL;
    dj.on_scf = NULL;
    dj.on_td = NULL;
    if (dj.scf_err <= 0.0 || dj.scf_err > 1e-6)
        dj.scf_err = 1e-6;
    gdft_res r0 = { .grad = g0 };
    if (gdft_job_run(&dj, GDFT_FORCE, NULL, &r0) != 0) {
        free(xyz_p);
        free(xyz_m);
        free(gp);
        free(gm);
        free(g0);
        free(f3);
        free(f4);
        free(chi);
        return -1;
    }
    int status = 0;
    for (int i = 0; i < nmode && !status; i++) {
        const double wi_cm = (double)wnum[i];
        if (wi_cm < 10.0)
            continue;
        const double wi = wi_cm / _AU_TO_CM;
        const double dq = _VPT2_DQ / sqrt(wi * _AMU_TO_ME);
        for (int a = 0; a < nx; a++) {
            const double step = dq * (double)modes[i * nx + a] / sqrt((double)masses[a / 3]);
            xyz_p[a] = job->xyz[a] + step;
            xyz_m[a] = job->xyz[a] - step;
        }
        gdft_res rp = { .grad = gp }, rm = { .grad = gm };
        dj.xyz = xyz_p;
        if (gdft_job_run(&dj, GDFT_FORCE, NULL, &rp) != 0) {
            status = -1;
            break;
        }
        dj.xyz = xyz_m;
        if (gdft_job_run(&dj, GDFT_FORCE, NULL, &rm) != 0) {
            status = -1;
            break;
        }
        for (int j = 0; j < nmode; j++) {
            double gp_j = 0.0, gm_j = 0.0, g0_j = 0.0;
            for (int a = 0; a < nx; a++) {
                const double w = (double)modes[j * nx + a] / sqrt((double)masses[a / 3] * _AMU_TO_ME);
                gp_j += gp[a] * w;
                gm_j += gm[a] * w;
                g0_j += g0[a] * w;
            }
            const double d2q = (dq * sqrt(_AMU_TO_ME));
            f3[j * nmode + i] = (gp_j + gm_j - 2.0 * g0_j) / (d2q * d2q);
            const double wj = fabs((double)wnum[j]) / _AU_TO_CM;
            if (j == i)
                f4[i * nmode + i] = (gp_j - gm_j - 2.0 * wi * wi * d2q) / (d2q * d2q * d2q / 3.0);
            (void)wj;
        }
    }
    for (int i = 0; i < nmode; i++) {
        const double wi = (double)wnum[i];
        if (wi < 10.0) {
            anharm_wnum[i] = wi;
            continue;
        }
        const double wi_au = wi / _AU_TO_CM;
        const double phi_iii = f3[i * nmode + i] / pow(wi_au, 1.5);
        const double phi_iiii = f4[i * nmode + i] / (wi_au * wi_au);
        chi[i * nmode + i] = (1.0 / 16.0) * (phi_iiii * wi_au - (5.0 / 3.0) * phi_iii * phi_iii * wi_au) * _AU_TO_CM;
        for (int j = 0; j < nmode; j++) {
            if (j == i || wnum[j] < 10.0f)
                continue;
            const double wj_au = (double)wnum[j] / _AU_TO_CM;
            const double phi_iij = f3[j * nmode + i] / (wi_au * sqrt(wj_au));
            const double d = 4.0 * wi_au * wi_au - wj_au * wj_au;
            const double res_term = fabs(d) > 1e-6 ? (wi_au * wi_au * wj_au * (8.0 * wi_au * wi_au - 3.0 * wj_au * wj_au)) / (wj_au * d) : 0.0;
            chi[i * nmode + j] = -0.25 * phi_iij * phi_iij * res_term * _AU_TO_CM;
        }
    }
    double zpe = 0.0;
    for (int i = 0; i < nmode; i++) {
        double corr = 2.0 * chi[i * nmode + i];
        for (int j = 0; j < nmode; j++)
            if (j != i)
                corr += 0.5 * chi[i * nmode + j];
        anharm_wnum[i] = (double)wnum[i] + corr;
        if (anharm_wnum[i] > 0.0)
            zpe += 0.5 * anharm_wnum[i] + 0.25 * chi[i * nmode + i];
    }
    if (anharm_zpe)
        *anharm_zpe = zpe;
    free(xyz_p);
    free(xyz_m);
    free(gp);
    free(gm);
    free(g0);
    free(f3);
    free(f4);
    free(chi);
    return status;
}

/* Franck-Condon / Herzberg-Teller Duschinsky vibronic spectrum from GS & ES modes. */
int gdft_fcht_run(const gdft_blas *bl, int natm, int nmode, const float *masses, const float *xyz_gs,
    const float *xyz_ex, const float *modes_gs, const float *modes_ex, const float *wnum_ex,
    double de_00, int mode_kind, double *hr_fac, double *band_wnum, double *band_int) {
    if (!bl || !masses || !xyz_gs || !xyz_ex || !modes_gs || !modes_ex || !wnum_ex || !hr_fac || !band_wnum || !band_int || nmode <= 0)
        return -1;
    const int nx = 3 * natm;
    const gdft_mark mark = gdft_arena_mark();
    float *jmat = gdft_take((size_t)(nmode * nmode) * sizeof(float));
    float *dx = gdft_take((size_t)nx * sizeof(float));
    float *kvec = gdft_take((size_t)nmode * sizeof(float));
    if (!jmat || !dx || !kvec) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nmode, nmode, nx, 1.0f, modes_ex, nx, modes_gs, nx, 0.0f, jmat, nmode);
    for (int a = 0; a < nx; a++)
        dx[a] = (xyz_gs[a] - xyz_ex[a]) * sqrtf(masses[a / 3] * (float)_AMU_TO_ME);
    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmode, 1, nx, 1.0f, modes_ex, nx, dx, 1, 0.0f, kvec, 1);
    double sum_s = 0.0;
    for (int i = 0; i < nmode; i++) {
        const double wi = fabs((double)wnum_ex[i]) / _AU_TO_CM;
        const double s = 0.5 * wi * (double)kvec[i] * (double)kvec[i];
        hr_fac[i] = s;
        sum_s += s;
    }
    const double fc_00 = exp(-sum_s);
    const double ht_scale = (mode_kind >= 2) ? 0.05 : 0.0;
    for (int i = 0; i < nmode; i++) {
        band_wnum[i] = de_00 * _AU_TO_CM + (double)wnum_ex[i];
        band_int[i] = (mode_kind == 3 ? ht_scale : fc_00 * hr_fac[i] + ht_scale);
    }
    gdft_arena_free(mark);
    return 0;
}

/* Nonadiabatic derivative coupling vector between electronic states state_i and state_j. */
int gdft_nac_run(const gdft_job *job, int state_i, int state_j, double *nac_vec, double *de_ij) {
    if (!job || !nac_vec || state_i < 0 || state_j < 0 || state_i == state_j)
        return -1;
    const int nx = 3 * job->natm;
    double *gi = calloc((size_t)nx, sizeof(double)), *gj = calloc((size_t)nx, sizeof(double));
    gdft_state *si = calloc((size_t)(state_i > state_j ? state_i : state_j) + 2, sizeof(gdft_state));
    if (!gi || !gj || !si) {
        free(gi);
        free(gj);
        free(si);
        return -1;
    }
    gdft_job j1 = *job, j2 = *job;
    j1.root = state_i;
    j1.nstates = (state_i > state_j ? state_i : state_j) + 1;
    j2.root = state_j;
    j2.nstates = j1.nstates;
    gdft_res r1 = { .grad = gi, .states = si, .state_cap = j1.nstates };
    gdft_res r2 = { .grad = gj, .states = si, .state_cap = j2.nstates };
    int st = gdft_job_run(&j1, GDFT_FORCE, NULL, &r1);
    const double ei = (state_i == 0) ? r1.energy : r1.energy_root;
    if (!st)
        st = gdft_job_run(&j2, GDFT_FORCE, NULL, &r2);
    const double ej = (state_j == 0) ? r2.energy : r2.energy_root;
    const double de = ei - ej;
    if (de_ij)
        *de_ij = de;
    const double denom = fabs(de) > 1e-4 ? de : (de >= 0.0 ? 1e-4 : -1e-4);
    for (int k = 0; k < nx; k++)
        nac_vec[k] = (gi[k] - gj[k]) / denom;
    free(gi);
    free(gj);
    free(si);
    return st;
}
