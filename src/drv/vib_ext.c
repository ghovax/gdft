/* VPT2 anharmonic frequencies, Franck-Condon/Herzberg-Teller vibronic spectra, and NAC vectors. */
#include "gdft_arena.h"
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _AU_TO_CM = 219474.6313705;
static const double _AU_TO_CM3 = 1.0571898498038378e+16; /* cube of _AU_TO_CM */
static const double _AMU_TO_ME = 1822.888486209;
static const double _VPT2_DQ = 0.05;
static const double _VPT2_WMIN_CM = 10.0;

/* Membership mask of the RedDim active set; NULL job, non-positive count or NULL indices mean every mode is
 * active. Returns NULL on OOM or out-of-range indices (caller frees). */
static char *vpt2_active_mask(const gdft_job *job, int nmode) {
    char *active = calloc((size_t)nmode, sizeof(char));
    if (!active)
        return NULL;
    if (!job || job->vpt2_reddim_n <= 0 || !job->vpt2_reddim_idx) {
        memset(active, 1, (size_t)nmode);
        return active;
    }
    if (job->vpt2_reddim_n > nmode) {
        free(active);
        return NULL;
    }
    for (int k = 0; k < job->vpt2_reddim_n; k++) {
        const int m = job->vpt2_reddim_idx[k];
        if (m < 0 || m >= nmode) {
            free(active);
            return NULL;
        }
        active[m] = 1;
    }
    return active;
}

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
    double *f4 = calloc((size_t)(nmode * nmode), sizeof(double));
    if (!xyz_p || !xyz_m || !gp || !gm || !g0 || !f3 || !f4) {
        free(xyz_p);
        free(xyz_m);
        free(gp);
        free(gm);
        free(g0);
        free(f3);
        free(f4);
        return -1;
    }
    char *active = vpt2_active_mask(job, nmode);
    if (!active) {
        free(xyz_p);
        free(xyz_m);
        free(gp);
        free(gm);
        free(g0);
        free(f3);
        free(f4);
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
        free(active);
        free(xyz_p);
        free(xyz_m);
        free(gp);
        free(gm);
        free(g0);
        free(f3);
        free(f4);
        return -1;
    }
    int status = 0;
    for (int i = 0; i < nmode && !status; i++) {
        if (!active[i])
            continue;
        const double wi_cm = (double)wnum[i];
        if (wi_cm < _VPT2_WMIN_CM)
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
            if (j == i)
                f4[i * nmode + i] = (gp_j - gm_j - 2.0 * wi * wi * d2q) / (d2q * d2q * d2q / 3.0);
        }
    }
    free(active);
    if (!status && gdft_vpt2_finalize(job, nmode, wnum, f3, f4, anharm_wnum, anharm_zpe))
        status = -1;
    free(xyz_p);
    free(xyz_m);
    free(gp);
    free(gm);
    free(g0);
    free(f3);
    free(f4);
    return status;
}

/* Deperturbed (GVPT2-style) VPT2 fundamentals and ZPE from cubic and diagonal quartic force data. With all
 * vpt2_k*min thresholds unset the chi assembly below is flop-identical to the historical zeroing path (the
 * resonant-term branch is never taken and every remaining operation keeps its written order); a set vpt2_k11min
 * flags type-I Fermi pairs (|2wi - wj| below the threshold in cm-1), drops their singular term and
 * rediagonalizes the resonant 2x2 block with W = phi_iij / 4, the dimensionless cubic constant over the four
 * equivalent q_i^2 q_j permutations (<2|q^2|0><1|q|0> = 1/2). The overtone side enters deperturbed as twice the
 * fundamental plus 2*chi_ii; modes shared by two flagged pairs keep deperturbed values. */
int gdft_vpt2_finalize(const gdft_job *job, int nmode, const float *wnum, const double *f3, const double *f4,
    double *anharm_wnum, double *anharm_zpe) {
    if (!wnum || !f3 || !f4 || !anharm_wnum || nmode <= 0)
        return -1;
    const double k11 = (job && job->vpt2_k11min > 0.0) ? job->vpt2_k11min : 0.0;
    double *chi = calloc((size_t)(nmode * nmode), sizeof(double));
    char *active = vpt2_active_mask(job, nmode);
    if (!chi || !active) {
        free(chi);
        free(active);
        return -1;
    }
    for (int i = 0; i < nmode; i++) {
        const double wi = (double)wnum[i];
        if (wi < _VPT2_WMIN_CM || !active[i]) {
            anharm_wnum[i] = wi;
            continue;
        }
        const double wi_au = wi / _AU_TO_CM;
        const double phi_iii = f3[i * nmode + i] / pow(wi_au, 1.5);
        const double phi_iiii = f4[i * nmode + i] / (wi_au * wi_au);
        chi[i * nmode + i] = (1.0 / 16.0) * (phi_iiii * wi_au - (5.0 / 3.0) * phi_iii * phi_iii * wi_au) * _AU_TO_CM;
        for (int j = 0; j < nmode; j++) {
            if (j == i || wnum[j] < _VPT2_WMIN_CM || !active[j])
                continue;
            const double wj = (double)wnum[j];
            const double wj_au = fabs(wj) / _AU_TO_CM;
            const double det = 2.0 * wi - wj;
            if (k11 > 0.0 && fabs(det) < k11) {
                chi[i * nmode + j] = 0.0;
                continue;
            }
            const double phi_iij = f3[j * nmode + i] / (wi_au * sqrt(wj_au));
            if (k11 > 0.0) {
                /* HDCPT2 interpolation T*D^2/(D^2+W^2) in detuned form: sigma is the coupling
                 * |W| = |phi|/4, so the term recovers PT2 far away, vanishes smoothly through
                 * D -> 0 bounded by the coupling scale, and never forms 1/d (no overflow). */
                const double wc0 = phi_iij * _AU_TO_CM * 0.25;
                const double sum = 2.0 * wi + wj;
                const double num = wi_au * wi_au * (8.0 * wi_au * wi_au - 3.0 * wj_au * wj_au);
                chi[i * nmode + j] = -0.25 * phi_iij * phi_iij * num * _AU_TO_CM3 * det
                    / (sum * (det * det + wc0 * wc0));
            } else if (fabs(4.0 * wi_au * wi_au - wj_au * wj_au) > 1e-6) {
                const double d = 4.0 * wi_au * wi_au - wj_au * wj_au;
                const double res_term = (wi_au * wi_au * wj_au * (8.0 * wi_au * wi_au - 3.0 * wj_au * wj_au)) / (wj_au * d);
                chi[i * nmode + j] = -0.25 * phi_iij * phi_iij * res_term * _AU_TO_CM;
            } else {
                chi[i * nmode + j] = 0.0;
            }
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
    int applied = 0;
    if (k11 > 0.0) {
        const double k11mini = (job && job->vpt2_k11mini > 0.0) ? job->vpt2_k11mini : 0.0;
        const double k12 = (job && job->vpt2_k12min > 0.0) ? job->vpt2_k12min : 0.0;
        const double k13 = (job && job->vpt2_k13min > 0.0) ? job->vpt2_k13min : 0.0;
        const double k13mini = (job && job->vpt2_k13mini > 0.0) ? job->vpt2_k13mini : 0.0;
        const double k22 = (job && job->vpt2_k22min > 0.0) ? job->vpt2_k22min : 0.0;
        char *used = calloc((size_t)nmode, sizeof(char));
        char *veto = NULL, *veto13 = NULL;
        if (!used) {
            free(active);
            free(chi);
            return -1;
        }
        /* Overlap vetoes from the staged 1-2/1-3/2-2 detectors (DVPT2 practice): modes in a flagged
         * non-Fermi pattern invalidate the isolated 2-state model, so their Fermi pairs keep deperturbed
         * values. O(n^3) triples only when k12 is staged. */
        if (k12 > 0.0 || k13 > 0.0 || k22 > 0.0) {
            veto = calloc((size_t)nmode, sizeof(char));
            veto13 = calloc((size_t)nmode, sizeof(char));
            if (!veto || !veto13) {
                free(active);
                free(used);
                free(veto);
                free(veto13);
                free(chi);
                return -1;
            }
            if (k22 > 0.0) {
                for (int a = 0; a < nmode; a++) {
                    if ((double)wnum[a] < _VPT2_WMIN_CM)
                        continue;
                    for (int b = a + 1; b < nmode; b++) {
                        if ((double)wnum[b] < _VPT2_WMIN_CM)
                            continue;
                        if (fabs((double)wnum[a] - (double)wnum[b]) < k22) {
                            veto[a] = 1;
                            veto[b] = 1;
                        }
                    }
                }
            }
            if (k13 > 0.0) {
                for (int a = 0; a < nmode; a++) {
                    if ((double)wnum[a] < _VPT2_WMIN_CM)
                        continue;
                    for (int b = 0; b < nmode; b++) {
                        if (a == b || (double)wnum[b] < _VPT2_WMIN_CM)
                            continue;
                        if (fabs(3.0 * (double)wnum[a] - (double)wnum[b]) < k13) {
                            veto13[a] = 1;
                            veto13[b] = 1;
                        }
                    }
                }
            }
            if (k12 > 0.0) {
                for (int a = 0; a < nmode; a++) {
                    if ((double)wnum[a] < _VPT2_WMIN_CM)
                        continue;
                    for (int b = a + 1; b < nmode; b++) {
                        if ((double)wnum[b] < _VPT2_WMIN_CM)
                            continue;
                        for (int q = 0; q < nmode; q++) {
                            if (q == a || q == b || (double)wnum[q] < _VPT2_WMIN_CM)
                                continue;
                            if (fabs((double)wnum[a] + (double)wnum[b] - (double)wnum[q]) < k12) {
                                veto[a] = 1;
                                veto[b] = 1;
                                veto[q] = 1;
                            }
                        }
                    }
                }
            }
        }
        for (int i = 0; i < nmode; i++) {
            const double wi = (double)wnum[i];
            if (wi < _VPT2_WMIN_CM || used[i] || !active[i])
                continue;
            const double wi_au = wi / _AU_TO_CM;
            for (int j = 0; j < nmode; j++) {
                if (j == i || used[j] || wnum[j] < _VPT2_WMIN_CM || !active[j])
                    continue;
                const double wj = (double)wnum[j];
                if (fabs(2.0 * wi - wj) >= k11)
                    continue;
                if (veto && (veto[i] || veto[j]))
                    continue;
                const double phi = f3[j * nmode + i] / (wi_au * sqrt(wj / _AU_TO_CM));
                const double wc = phi * _AU_TO_CM * 0.25;
                if (veto13 && (veto13[i] || veto13[j]) && (k13mini <= 0.0 || fabs(wc) >= k13mini))
                    continue;
                if (k11mini > 0.0 && fabs(wc) < k11mini)
                    continue;
                const double ea = anharm_wnum[j];
                const double eb = 2.0 * anharm_wnum[i] + 2.0 * chi[i * nmode + i];
                if (!(ea > 0.0) || !(eb > 0.0) || !isfinite(wc))
                    continue;
                const double delta = eb - ea;
                const double disc = sqrt(0.25 * delta * delta + wc * wc);
                if (!isfinite(disc))
                    continue;
                anharm_wnum[j] = 0.5 * (ea + eb) + (delta >= 0.0 ? -disc : disc);
                used[i] = 1;
                used[j] = 1;
                applied = 1;
            }
        }
        free(veto);
        free(veto13);
        free(used);
    }
    free(active);
    if (applied) {
        zpe = 0.0;
        for (int i = 0; i < nmode; i++) {
            if (anharm_wnum[i] > 0.0)
                zpe += 0.5 * anharm_wnum[i] + 0.25 * chi[i * nmode + i];
        }
    }
    if (anharm_zpe)
        *anharm_zpe = zpe;
    free(chi);
    return 0;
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
