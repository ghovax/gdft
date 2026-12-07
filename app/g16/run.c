/* Execution of one input step. */
#include "g16.h"

int gdft_wfn_write_ckpt(const gdft_ckpt *ck, const gdft_job *job, int fmt, FILE *fp);
int gdft_cube_write_ckpt(const gdft_ckpt *ck, const gdft_job *job, int kind, FILE *fp);
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* job type of the formatted checkpoint */
static const char *const JOB_TYPES[] = { "SP", "Force", "FOpt", "SP", "SP", "SP", "IRC", "Scan", "BOMD", "ADMP", "Polar" };
_Static_assert(sizeof(JOB_TYPES) / sizeof(JOB_TYPES[0]) == GJF_POLAR + 1, "JOB_TYPES must cover every gjf_work");

typedef struct {
    g16_trace *log;
    double e0;
    int npt;
    double e[128], rx[128];
} irc_ctx_t;

static void on_irc_pt(void *ctx, const gdft_irc_pt *pt) {
    irc_ctx_t *ic = ctx;
    FILE *out = ic->log->out;
    if (pt->point == 0)
        ic->e0 = pt->energy;
    if (ic->npt < 128)
        ic->e[ic->npt] = pt->energy - ic->e0, ic->rx[ic->npt] = pt->rxcoord, ic->npt++;
    if (pt->point > 0) {
        fprintf(out, " Point Number %3d in %s path direction.\n", pt->point,
            pt->dir >= 0 ? "FORWARD" : "REVERSE");
        fprintf(out, " Point Number: %3d          Path Number: %3d\n", pt->point, pt->path);
        fprintf(out, " NET REACTION COORDINATE UP TO THIS POINT = %10.5f\n", pt->rxcoord);
    }
    fprintf(out, " SCF Done:  E(%s) = %15.10f     A.U.\n",
        g16_method_job(ic->log->in, ic->log->in->rohf ? 2 : ic->log->in->unres), pt->energy);
}

static void on_md(void *ctx, const gdft_md_pt *pt) {
    FILE *out = ctx;
    fprintf(out, " TRJ-Step %4d  t=%8.3f fs  Epot=%14.8f  Ekin=%10.6f  Etot=%14.8f  T=%7.2f K\n",
        pt->step, pt->time_fs, pt->e_pot, pt->e_kin, pt->e_tot, pt->temp_k);
}

static int run_external(const gjf_job *in, FILE *out, gdft_res *res) {
    const char *base = getenv("TMPDIR");
    if (!base || !*base)
        base = "/tmp";
    size_t blen = strlen(base);
    while (blen > 1 && base[blen - 1] == '/')
        blen--;
    char dir[G16_PATH], ein_path[G16_PATH], eou_path[G16_PATH];
    const char *sep = (blen == 1 && base[0] == '/') ? "" : "/";
    int dn = snprintf(dir, sizeof(dir), "%.*s%sgdft-ext-XXXXXX", (int)blen, base, sep);
    if (dn < 0 || (size_t)dn >= sizeof(dir) || !mkdtemp(dir))
        return -1;
    int status = -1;
    int n1 = snprintf(ein_path, sizeof(ein_path), "%s/Gau.EIn", dir);
    int n2 = snprintf(eou_path, sizeof(eou_path), "%s/Gau.EOu", dir);
    if (n1 < 0 || (size_t)n1 >= sizeof(ein_path) || n2 < 0 || (size_t)n2 >= sizeof(eou_path))
        goto cleanup;
    FILE *ein = fopen(ein_path, "w");
    if (!ein)
        goto cleanup;
    const int deriv = in->work == GJF_FORCE ? 1 : 0;
    fprintf(ein, "%d %d %d %d\n", in->natm, deriv, in->charge, in->mult);
    for (int a = 0; a < in->natm; a++)
        fprintf(ein, "%d %.12f %.12f %.12f 0.0\n", in->z[a], in->xyz[3 * a], in->xyz[3 * a + 1], in->xyz[3 * a + 2]);
    fclose(ein);
    char cmd[2 * G16_PATH + GJF_TEXT + 16];
    int cn = snprintf(cmd, sizeof(cmd), "%s '%s' '%s'", in->external_cmd, ein_path, eou_path);
    if (cn < 0 || (size_t)cn >= sizeof(cmd))
        goto cleanup;
#ifdef __EMSCRIPTEN__
    (void)cmd;
    goto cleanup;
#else
    if (system(cmd) != 0)
        goto cleanup;
#endif
    FILE *eou = fopen(eou_path, "r");
    if (!eou)
        goto cleanup;
    double d1 = 0, d2 = 0, d3 = 0;
    if (fscanf(eou, "%lf %lf %lf %lf", &res->energy, &d1, &d2, &d3) < 1) {
        fclose(eou);
        goto cleanup;
    }
    if (deriv && res->grad)
        for (int a = 0; a < 3 * in->natm; a++)
            if (fscanf(eou, "%lf", &res->grad[a]) != 1)
                break;
    fclose(eou);
    fprintf(out, " External energy = %16.10f Hartree\n", res->energy);
    status = 0;
cleanup:
    remove(ein_path);
    remove(eou_path);
    rmdir(dir);
    return status;
}

static int cp_cmp_dbl(const void *a, const void *b) {
    const double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static int cp_frags_isometric(int n1, const int *z1, const double *x1, int n2, const int *z2, const double *x2) {
    if (n1 != n2 || n1 <= 0) return 0;
    int z1s[GJF_MAXATM], z2s[GJF_MAXATM];
    for (int i = 0; i < n1; i++) { z1s[i] = z1[i]; z2s[i] = z2[i]; }
    for (int i = 1; i < n1; i++) {
        int v1 = z1s[i], j = i - 1; while (j >= 0 && z1s[j] > v1) { z1s[j + 1] = z1s[j]; j--; } z1s[j + 1] = v1;
        int v2 = z2s[i]; j = i - 1; while (j >= 0 && z2s[j] > v2) { z2s[j + 1] = z2s[j]; j--; } z2s[j + 1] = v2;
    }
    for (int i = 0; i < n1; i++) if (z1s[i] != z2s[i]) return 0;
    const int np = n1 * (n1 - 1) / 2;
    if (np == 0) return 1;
    double *d1 = malloc((size_t)np * sizeof(double));
    double *d2 = malloc((size_t)np * sizeof(double));
    if (!d1 || !d2) { free(d1); free(d2); return 0; }
    int k = 0;
    for (int i = 0; i < n1; i++)
        for (int j = i + 1; j < n1; j++) {
            double dx1 = x1[3 * i] - x1[3 * j], dy1 = x1[3 * i + 1] - x1[3 * j + 1], dz1 = x1[3 * i + 2] - x1[3 * j + 2];
            double dx2 = x2[3 * i] - x2[3 * j], dy2 = x2[3 * i + 1] - x2[3 * j + 1], dz2 = x2[3 * i + 2] - x2[3 * j + 2];
            d1[k] = sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
            d2[k] = sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
            k++;
        }
    qsort(d1, (size_t)np, sizeof(double), cp_cmp_dbl);
    qsort(d2, (size_t)np, sizeof(double), cp_cmp_dbl);
    int ok = 1;
    for (int i = 0; i < np; i++)
        if (fabs(d1[i] - d2[i]) > 1e-5) { ok = 0; break; }
    free(d1); free(d2);
    return ok;
}

/* Verify an explicit involutive dimer isometry swapping frag 1 <-> frag 2 (exact for C_i, C_2, C_s, D_2h homodimers). */
static int cp_dimer_swap_isometry(int n, const int *z1, const double *x1, const int *z2, const double *x2) {
    if (n <= 0 || n > GJF_MAXATM) return 0;
    /* Try direct ordering first (common in slipped-parallel / translated dimers), then fingerprint-matched bijection. */
    int perm[GJF_MAXATM];
    int direct_ok = 1;
    for (int i = 0; i < n && direct_ok; i++) {
        if (z1[i] != z2[i]) { direct_ok = 0; break; }
        for (int j = i + 1; j < n; j++) {
            double d1a = 0.0, d2a = 0.0, d12 = 0.0, d21 = 0.0;
            for (int c = 0; c < 3; c++) {
                double t1 = x1[3 * i + c] - x1[3 * j + c], t2 = x2[3 * i + c] - x2[3 * j + c];
                double s1 = x1[3 * i + c] - x2[3 * j + c], s2 = x2[3 * i + c] - x1[3 * j + c];
                d1a += t1 * t1; d2a += t2 * t2; d12 += s1 * s1; d21 += s2 * s2;
            }
            if (fabs(sqrt(d1a) - sqrt(d2a)) > 1e-5 || fabs(sqrt(d12) - sqrt(d21)) > 1e-5) { direct_ok = 0; break; }
        }
    }
    if (direct_ok) return 1;
    /* Fallback: match atoms by (Z, sum of inter-fragment distances, sum of intra-fragment distances). */
    int used[GJF_MAXATM] = { 0 };
    double s_in1[GJF_MAXATM] = { 0 }, s_in2[GJF_MAXATM] = { 0 }, s_ex1[GJF_MAXATM] = { 0 }, s_ex2[GJF_MAXATM] = { 0 };
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double d1 = 0.0, d2 = 0.0, e1 = 0.0, e2 = 0.0;
            for (int c = 0; c < 3; c++) {
                double t1 = x1[3 * i + c] - x1[3 * j + c], t2 = x2[3 * i + c] - x2[3 * j + c];
                double u1 = x1[3 * i + c] - x2[3 * j + c], u2 = x2[3 * i + c] - x1[3 * j + c];
                d1 += t1 * t1; d2 += t2 * t2; e1 += u1 * u1; e2 += u2 * u2;
            }
            s_in1[i] += sqrt(d1); s_in2[i] += sqrt(d2);
            s_ex1[i] += sqrt(e1); s_ex2[i] += sqrt(e2);
        }
    }
    for (int i = 0; i < n; i++) {
        int match = -1;
        for (int j = 0; j < n; j++) {
            if (!used[j] && z1[i] == z2[j] && fabs(s_in1[i] - s_in2[j]) < 1e-4 && fabs(s_ex1[i] - s_ex2[j]) < 1e-4) {
                match = j; break;
            }
        }
        if (match < 0) return 0;
        perm[i] = match;
        used[match] = 1;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            const int pi = perm[i], pj = perm[j];
            double d1a = 0.0, d2a = 0.0, d12 = 0.0, d21 = 0.0;
            for (int c = 0; c < 3; c++) {
                double t1 = x1[3 * i + c] - x1[3 * j + c], t2 = x2[3 * pi + c] - x2[3 * pj + c];
                double s1 = x1[3 * i + c] - x2[3 * pj + c], s2 = x2[3 * pi + c] - x1[3 * j + c];
                d1a += t1 * t1; d2a += t2 * t2; d12 += s1 * s1; d21 += s2 * s2;
            }
            if (fabs(sqrt(d1a) - sqrt(d2a)) > 1e-5 || fabs(sqrt(d12) - sqrt(d21)) > 1e-5) return 0;
        }
    }
    return 1;
}

static int run_counterpoise(const gjf_job *in, const gdft_job *job, const g16_func *func, FILE *out, gdft_res *res) {
    const int nf = in->counterpoise;
    int ghost[GJF_MAXATM] = { 0 };
    double e_dimer = 0.0, bsse = 0.0, e_mono_sum = 0.0, e_cp_sum = 0.0;
    if (gdft_job_run(job, GDFT_SP, NULL, res) != 0)
        return -1;
    if (res->scf_unconv && !in->scf_noconv)
        return 0;
    e_dimer = res->energy;
    if (out)
        fflush(out);
    int prev_nat = 0, prev_chg = 0, prev_mult = 0, prev_frz = 0;
    int prev_z[GJF_MAXATM];
    double prev_xyz[3 * GJF_MAXATM];
    gdft_res prev_r_cp = { 0 }, prev_r_mono = { 0 };
    for (int f = 1; f <= nf; f++) {
        int nat_f = 0, z_f[GJF_MAXATM];
        double xyz_f[3 * GJF_MAXATM];
        for (int a = 0; a < in->natm; a++) {
            const int in_f = (in->frag_idx[a] ? in->frag_idx[a] : (a % nf) + 1) == f;
            ghost[a] = !in_f;
            if (in_f) {
                z_f[nat_f] = job->z[a];
                memcpy(&xyz_f[3 * nat_f], &job->xyz[3 * a], 3 * sizeof(double));
                nat_f++;
            }
        }
        int fnfrozen = 0;
        if (job->nfrozen > 0) {
            for (int a = 0; a < in->natm; a++) {
                const int in_f = (in->frag_idx[a] ? in->frag_idx[a] : (a % nf) + 1) == f;
                if (!in_f)
                    continue;
                const int left = g16_core_orbs(in->z[a]) - in->ncore[a] / 2;
                fnfrozen += left > 0 ? left : 0;
            }
        }
        gdft_job j_cp = *job, j_mono = *job;
        const int fchg = (f - 1 < 16) ? in->frag_chg[f - 1] : 0;
        const int fmult = (f - 1 < 16 && in->frag_mult[f - 1] > 0) ? in->frag_mult[f - 1] : 1;
        const int funp = (fmult > 1 ? fmult : 1) - 1;
        const int frohf = (in->spin_flag == -2) && funp > 0;
        const int funres = !frohf && (funp > 0 || in->spin_flag > 0 || in->guess_mix);
        j_cp.ghost = ghost;
        j_cp.charge = fchg;
        j_cp.smult = fmult;
        j_cp.unres = funres;
        j_cp.rohf = frohf;
        j_cp.func = g16_func_get(func, funres || frohf);
        j_cp.nfrozen = fnfrozen;
        j_cp.on_scf = NULL;
        j_cp.on_td = NULL;
        j_mono.ghost = NULL;
        j_mono.natm = nat_f;
        j_mono.z = z_f;
        j_mono.xyz = xyz_f;
        j_mono.charge = fchg;
        j_mono.smult = fmult;
        j_mono.unres = funres;
        j_mono.rohf = frohf;
        j_mono.func = j_cp.func;
        j_mono.nfrozen = fnfrozen;
        j_mono.on_scf = NULL;
        j_mono.on_td = NULL;
        gdft_res r_cp = { 0 }, r_mono = { 0 };
        if (nat_f == 0)
            return -1;
        const int same_meta = (f == 2 && nf == 2 && nat_f == prev_nat && fchg == prev_chg && fmult == prev_mult && fnfrozen == prev_frz);
        const int mono_iso = same_meta && cp_frags_isometric(prev_nat, prev_z, prev_xyz, nat_f, z_f, xyz_f);
        const int dimer_swap = mono_iso && cp_dimer_swap_isometry(nat_f, prev_z, prev_xyz, z_f, xyz_f);
        if (dimer_swap) {
            r_cp = prev_r_cp;
        } else if (gdft_job_run(&j_cp, GDFT_SP, NULL, &r_cp) != 0) {
            return -1;
        }
        if (mono_iso) {
            r_mono = prev_r_mono;
        } else if (gdft_job_run(&j_mono, GDFT_SP, NULL, &r_mono) != 0) {
            return -1;
        }
        if (f == 1 && nf == 2) {
            prev_nat = nat_f; prev_chg = fchg; prev_mult = fmult; prev_frz = fnfrozen;
            memcpy(prev_z, z_f, (size_t)nat_f * sizeof(int));
            memcpy(prev_xyz, xyz_f, (size_t)(3 * nat_f) * sizeof(double));
            prev_r_cp = r_cp;
            prev_r_mono = r_mono;
        }
        if (r_cp.scf_unconv || r_mono.scf_unconv) {
            res->scf_unconv = 1;
            if (!in->scf_noconv)
                return 0;
        }
        e_cp_sum += r_cp.energy;
        e_mono_sum += r_mono.energy;
        bsse += r_mono.energy - r_cp.energy;
        if (out)
            fflush(out);
    }
    res->energy = e_dimer + bsse;
    if (out) {
        const double ha_kcal = 627.5094740631;
        fprintf(out, " Counterpoise corrected energy = %18.12f\n", res->energy);
        fprintf(out, " BSSE energy                   = %18.12f\n", bsse);
        fprintf(out, " Complexation energy (raw)     = %12.4f kcal/mole\n", (e_dimer - e_mono_sum) * ha_kcal);
        fprintf(out, " Complexation energy (corr)    = %12.4f kcal/mole\n", (e_dimer - e_cp_sum) * ha_kcal);
        fflush(out);
    }
    return 0;
}

static int run_driver(const gjf_job *in, const gdft_job *job, const g16_func *func, g16_trace *log, double *fin, gdft_res *res) {
    if (in->external_cmd[0])
        return run_external(in, log->out, res);
    if (in->counterpoise > 1)
        return run_counterpoise(in, job, func, log->out, res);
    if (in->n_tv > 0) {
        const gdft_work w = in->work == GJF_FORCE ? GDFT_FORCE : GDFT_SP;
        const int st = gdft_pbc_run(job, w, res);
        if (st == 0)
            fprintf(log->out, " PBC: unit-cell energy = %16.10f  (nk=%d)\n", res->energy, job->pbc_nk);
        return st;
    }
    if (in->work == GJF_BOMD || in->work == GJF_ADMP) {
        fprintf(log->out, " Summary of %s trajectory:\n", in->work == GJF_ADMP ? "ADMP" : "BOMD");
        return gdft_md_sample(job, in->work == GJF_ADMP, in->md_nvt, in->md_maxpt, in->md_step, in->md_temp,
            in->md_readv ? in->md_vel : NULL, on_md, log->out, fin, res);
    }
    if (in->oniom_layers > 0) {
        char err[256] = "";
        const gdft_work w = in->work == GJF_FORCE ? GDFT_FORCE : GDFT_SP;
        const int st = g16_oniom_run(in, job, w, in->work == GJF_OPT, fin, res, err, sizeof(err));
        if (st == 0)
            fprintf(log->out, " ONIOM: extrapolated energy = %16.10f\n", res->energy);
        return st;
    }
    if (in->work == GJF_SCAN_JOB || (in->work == GJF_OPT && in->scan_mode == 2 && in->nmods > 0)) {
        const int npts = in->nmods > 0 ? in->mods[0].nsteps + 1 : 1;
        double *coords = calloc((size_t)npts, sizeof(double));
        double *en = calloc((size_t)npts, sizeof(double));
        if (!coords || !en) {
            free(coords), free(en);
            return -1;
        }
        const int st = gdft_scan_run(job, coords, en, fin, res);
        if (st == 0) {
            fprintf(log->out, " Summary of the potential surface scan:\n");
            fprintf(log->out, "   Step        Coord              Energy\n");
            for (int i = 0; i < npts; i++)
                fprintf(log->out, " %5d   %12.6f   %18.10f\n", i + 1, coords[i], en[i]);
        }
        free(coords), free(en);
        return st;
    }
    if (in->work == GJF_OPT)
        return gdft_opt_run(job, fin, log->job ? g16_on_step : NULL, log, res);
    if (in->work == GJF_IRC) {
        irc_ctx_t ic = { .log = log };
        const int st = gdft_irc_run(job, in->irc_dir, in->irc_maxpoints, in->irc_stepsize, log->job ? on_irc_pt : NULL, &ic, fin, res);
        if (!st && log->job) {
            FILE *out = log->out;
            fprintf(out, " Summary of reaction path following\n");
            fprintf(out, " ---------------------------------------------------------------------\n");
            fprintf(out, "                     Energy    RxCoord\n");
            for (int i = 0; i < ic.npt; i++)
                fprintf(out, " %3d             %10.5f %10.5f\n", i + 1, ic.e[i], ic.rx[i]);
            fprintf(out, " ---------------------------------------------------------------------\n");
            fprintf(out, " Reaction path calculation complete.\n");
        }
        return st;
    }
    if (in->work == GJF_POLAR && !in->freq && in->polar_step > 0.0) {
        if (job->post_hf == 0)
            return gdft_job_run(job, GDFT_POLAR, NULL, res);
        const int st = gdft_job_run(job, GDFT_SP, NULL, res);
        if (st || !res->freq || (res->scf_unconv && !in->scf_noconv))
            return st;
        return gdft_field_fd_run(job, in->polar_step, res->freq->polar);
    }
    if (in->func >= GJF_DD_SVWN && in->func <= GJF_DDFT_VWN && in->work == GJF_SP && !in->freq) {
        const gdft_ddh_opt dopt = {
            .kind = (int)(in->func - GJF_DD_SVWN) + 1,
            .sc_eps = 1,
            .max_outer = 12,
            .eps_init = 2.0,
            .eps_tol = 1.0e-3,
            .b_bechstedt = 0.0
        };
        gdft_ddh_res dres = { 0 };
        const int st = gdft_ddh_run(job, &dopt, &dres, res);
        if (!st && log && log->out) {
            fprintf(log->out, " Dielectric-Dependent Hybrid (%s) Summary:\n", g16_func_name(in->func));
            fprintf(log->out, "   Outer iterations               = %12d (Converged: %s)\n",
                dres.outer_iters, dres.converged ? "Yes" : "No");
            fprintf(log->out, "   Molecular volume               = %12.4f Bohr**3\n", dres.volume);
            fprintf(log->out, "   Dielectric constant (RPA)      = %12.6f\n", dres.eps_inf);
            fprintf(log->out, "   Dielectric constant (SOS, q=0) = %12.6f\n", dres.eps_sos);
            fprintf(log->out, "   Range-separation omega         = %12.6f Bohr**-1\n", dres.omega);
            fprintf(log->out, "   Short-range HF exchange        = %12.6f\n", dres.hyb_x);
            fprintf(log->out, "   Long-range HF exchange         = %12.6f\n", dres.hyb_lr);
        }
        return st;
    }
    const gdft_work work = in->freq ? GDFT_FREQ
        : in->work == GJF_FORCE     ? GDFT_FORCE
        : in->work == GJF_STAB      ? (in->stab_opt ? GDFT_STAB_OPT : GDFT_STAB)
        : in->work == GJF_TD        ? GDFT_RPA
        : in->work == GJF_TDA       ? GDFT_TDA
        : in->work == GJF_POLAR     ? GDFT_POLAR
                                    : GDFT_SP;
    return gdft_job_run(job, work, NULL, res);
}

static int report_result(g16_trace *log, int status, const gdft_res *res, const double *fin) {
    const gdft_job *job = log->job;
    FILE *out = log->out;
    const gjf_job *in = log->in;
    if (status) {
        if (in->work != GJF_OPT && in->work != GJF_IRC && res->iters > 0 && !res->scf_unconv)
            g16_print_scf(log, job, res);
        return fprintf(out, " The calculation failed.\n"), status;
    }
    if (in->work != GJF_OPT && in->work != GJF_IRC)
        g16_print_scf(log, job, res);
    /* as Gaussian: an energy is reported with the warning line alone, anything derived from it is an error */
    if (res->scf_unconv && (in->work != GJF_SP || in->counterpoise > 1 || job->post_hf > 0) && !in->scf_noconv)
        return g16_print_scf_error(out), -1;
    /* roots that did not converge are not reported as results */
    if (res->td_unconv)
        return fprintf(out, " Excited state iterations did not converge.\n Error termination request processed by link 914.\n"), -1;
    /* an optimization prints its states with every step */
    if ((in->exc || in->func == GJF_EOMCCSD || in->func == GJF_SACCI) && in->work != GJF_OPT) {
        if (in->exc)
            g16_link(log, 914), g16_print_td_iters(log, res);
        g16_print_states(out, in, res);
    }
    if (in->pop_level >= 0 && in->work != GJF_OPT && !job->nddo && !in->oniom_layers && res->prop)
        g16_link(log, 601), g16_print_pop(out, in, res->prop, log->nn);
    if (res->spec && (in->prop_flags & (32 | 64 | 128 | 256 | 512))) {
        fprintf(out, " Extended atomic charges (%s):\n",
            (in->prop_flags & 32) ? "ChelpG" : (in->prop_flags & 64) ? "MK"
                : (in->prop_flags & 256)                             ? "CM5"
                : (in->prop_flags & 128)                             ? "Hirshfeld"
                                                                     : "AIM");
        for (int a = 0; a < in->natm; a++)
            fprintf(out, " %4d  %-2s  %11.6f\n", a + 1, g16_symbol(in->z[a]), res->spec->pop_chg[a]);
    }
    if (in->out_wfn) {
        fprintf(out, " Wavefunction output format=%s:\n",
            in->out_wfn == 3 ? "MOLDEN" : in->out_wfn == 2 ? "WFX"
                                                           : "WFN");
        if (job->ck && job->ck->mo)
            gdft_wfn_write_ckpt(job->ck, job, in->out_wfn, out);
        fflush(out);
    }
    if (in->cube_kind) {
        fprintf(out, " Volumetric Cube grid (%s):\n",
            in->cube_kind == 2 ? "Orbitals" : in->cube_kind == 3 ? "Potential"
                                                                 : "Density");
        if (job->ck && job->ck->mo)
            gdft_cube_write_ckpt(job->ck, job, in->cube_kind, out);
        fflush(out);
    }
    if (in->work == GJF_FORCE)
        g16_link(log, 716), g16_print_forces(out, in, log->frame, res->grad);
    if (in->work == GJF_STAB) {
        g16_link(log, 902);
        fprintf(out, " Lowest stability eigenvalue: %12.6f Hartree\n", res->stab_eig);
        if (res->stab_unstable == 2)
            fprintf(out, " The wavefunction has an RHF -> UHF instability.\n");
        else if (res->stab_unstable == 1)
            fprintf(out, " The wavefunction has an internal instability.\n");
        else
            fprintf(out, " The wavefunction is stable under the perturbations considered.\n");
    }
    if (in->freq && in->work != GJF_OPT) {
        g16_link(log, 716);
        status = g16_print_freq(log, res, in->xyz);
        if (!status)
            status = g16_print_vib_ext(log, job, res, in->xyz);
    }
    if (in->work == GJF_POLAR && !in->freq && res->freq) {
        g16_link(log, 914);
        const double *pp = res->freq->polar;
        fprintf(out, " Dipole polarizability, Alpha (Au):\n");
        fprintf(out, "             1             2             3\n");
        for (int r = 0; r < 3; r++)
            fprintf(out, "  %d  %13.6f%14.6f%14.6f\n", r + 1, pp[3 * r], pp[3 * r + 1], pp[3 * r + 2]);
        fprintf(out, "  Exact polarizability:%8.3f%8.3f%8.3f%8.3f%8.3f%8.3f\n", pp[0], pp[3], pp[4], pp[6],
            pp[7], pp[8]);
    }
    if (status)
        return fprintf(out, " The calculation failed.\n"), status;
    if (in->work == GJF_IRC) {
        if (in->level != GJF_TERSE)
            g16_print_geom(out, in, log->frame, log->bl, fin);
        return 0;
    }
    if (in->work != GJF_OPT)
        return 0;
    if (!res->converged) {
        fprintf(out, " Error termination request processed by link 9999.\n");
        return -1;
    }
    if (in->level != GJF_TERSE)
        g16_print_geom(out, in, log->frame, log->bl, fin);
    if (res->prop)
        g16_print_pop(out, in, res->prop, g16_nn_energy(in, fin));
    return 0;
}

void g16_freq_step(gjf_job *in) {
    const char *spin = in->rohf ? "RO" : in->unres ? "U"
                                                   : "R";
    char iop[256] = "";
    if (in->niops > 0) {
        size_t pos = (size_t)snprintf(iop, sizeof(iop), " IOp(");
        for (int k = 0; k < in->niops && pos + 24 < sizeof(iop); k++)
            pos += (size_t)snprintf(iop + pos, sizeof(iop) - pos, "%s%d/%d=%d",
                k ? "," : "", in->iops[k].ov, in->iops[k].op, in->iops[k].val);
        if (pos + 2 < sizeof(iop))
            snprintf(iop + pos, sizeof(iop) - pos, ")");
    }
    snprintf(in->route, sizeof(in->route), "#%s%s Geom=AllCheck Guess=TCheck GenChk %s%s/%s%s Freq", iop,
        in->level == GJF_VERBOSE ? "P" : in->level == GJF_TERSE ? "T"
                                                                : "N",
        spin, g16_func_name(in->func), in->label,
        in->nosymm ? " NoSymm" : "");
    in->link0[0] = '\0';
    in->work = GJF_SP;
    in->geom = GJF_GEOM_ALL;
    in->guess_read = 1, in->opt_restart = 0;
}

static int g16_run_ex(FILE *out, gjf_job *in, const char *scratch, const char *exe, int nthreads, int print_hdr, int single_opt_step, int *paused_valid) {
    const double t0 = wall_sec();
    const clock_t c0 = clock();
    const char *path = in->chk[0] ? in->chk : (scratch ? scratch : "");
    gdft_ckpt src = { 0 }, ck = { 0 };
    char err[512] = "";
    if (g16_restart(in, path, &src, err, sizeof(err))) {
        fprintf(out, " %s\n", err);
        gdft_ckpt_free(&src);
        return -1;
    }
    g16_trace *log = calloc(1, sizeof(*log));
    if (!log) {
        gdft_ckpt_free(&src);
        return -1;
    }
    log->out = out, log->in = in, log->exe = exe;
    if (print_hdr) {
        g16_link(log, 1);
        g16_print_header(log);
        fflush(out);
    }
    g16_func *func = in->iop_custom ? g16_func_open_iop(in, err, sizeof(err)) : g16_func_open(in->func);
    const size_t dof = 3 * (size_t)in->natm;
    const size_t ntraj_fin = (in->work == GJF_BOMD || in->work == GJF_ADMP) && in->md_ntraj > 1 ? (size_t)in->md_ntraj : 1;
    double *grad = calloc(dof, sizeof(double)), *fin = calloc(ntraj_fin * dof, sizeof(double));
    int status = -1;
    gdft_prop prop = { 0 };
    gdft_freq freq = { 0 };
    if (!func || !grad || !fin) {
        fprintf(out, " Not enough memory to run at all.\n");
        goto done;
    }

    gdft_job job;
    if (g16_job_init(&job, in, func, nthreads, err, sizeof(err))) {
        fprintf(out, " %s\n", err);
        goto done;
    }
    if (!strcmp(in->basis, "gen") && (in->guess_read || in->opt_restart) && !g16_same_shells(in, &job, &src)) {
        fprintf(out, " Guess=Read and Opt=Restart need the basis set of the checkpoint\n");
        goto done;
    }
    g16_frame frame;
    /* the job reads in->xyz, so orienting it here orients the whole calculation */
    if (in->opt_ts >= 2 || in->nchg > 0)
        in->nosymm = 1;
    if (g16_frame_set(&frame, in, job.bl))
        goto done;
    snprintf(ck.title, sizeof(ck.title), "%.*s", (int)sizeof(ck.title) - 1, in->title);
    snprintf(ck.method, sizeof(ck.method), "%s", g16_method_job(in, in->rohf ? 2 : in->unres));
    snprintf(ck.label, sizeof(ck.label), "%s", in->label);
    snprintf(ck.jobtype, sizeof(ck.jobtype), "%s", in->freq && in->work != GJF_OPT ? "Freq" : JOB_TYPES[in->work]);
    if (in->opt_restart) {
        ck.opt = src.opt;
        memset(&src.opt, 0, sizeof(src.opt));
    }
    job.guess = in->guess_read || in->opt_restart ? &src : NULL;
    job.opt_restart = in->opt_restart;
    const int orig_opt_maxit = job.opt_maxit > 0 ? job.opt_maxit : GDFT_OPT_MAXIT;
    if (single_opt_step && in->work == GJF_OPT) {
        job.opt_maxit = 1;
        if (!in->opt_maxtot)
            in->opt_maxtot = ck.opt.nstep + orig_opt_maxit;
        job.opt_maxtot = in->opt_maxtot;
    }
    const char *ckp = (scratch || in->chk[0]) ? path : NULL;
    job.ck = &ck, job.ck_path = ckp;
    log->frame = &frame, log->bl = job.bl, log->job = &job;
#ifdef __EMSCRIPTEN__
    job.on_scf = g16_on_cycle, job.scf_ctx = log;
    job.on_freq = g16_on_freq, job.freq_ctx = log;
    job.on_cphf = g16_on_cphf, job.cphf_ctx = log;
#else
    if (in->level == GJF_VERBOSE) {
        job.on_scf = g16_on_cycle, job.scf_ctx = log;
        job.on_freq = g16_on_freq, job.freq_ctx = log;
        job.on_cphf = g16_on_cphf, job.cphf_ctx = log;
    }
#endif

    gdft_spec *spec = in->prop_flags ? calloc(1, sizeof(*spec)) : NULL;
    if (in->prop_flags && !spec) {
        fprintf(out, " Not enough memory to run at all.\n");
        goto done;
    }
    gdft_res res = { .grad = grad, .spec = spec };
    /* orbitals never outnumber the functions */
    prop.cap = g16_nbas(in, &job);
    prop.eps = malloc((size_t)prop.cap * sizeof(*prop.eps));
    prop.irr = malloc((size_t)prop.cap * sizeof(*prop.irr));
    prop.guess = malloc((size_t)prop.cap * sizeof(*prop.guess));
    prop.cond = malloc((size_t)in->natm * (size_t)in->natm * sizeof(*prop.cond));
    if (prop.guess)
        prop.guess[0] = -1;
    if (!prop.eps || !prop.irr || !prop.guess || !prop.cond) {
        fprintf(out, " Not enough memory to run at all.\n");
        free(spec);
        goto done;
    }
    prop.eps_b = malloc((size_t)prop.cap * sizeof(*prop.eps_b));
    prop.irr_b = malloc((size_t)prop.cap * sizeof(*prop.irr_b));
    prop.guess_b = malloc((size_t)prop.cap * sizeof(*prop.guess_b));
    prop.spin = malloc((size_t)in->natm * (size_t)in->natm * sizeof(*prop.spin));
    if (in->pop_mo)
        prop.mopop = malloc((size_t)((in->unres || in->rohf) ? 2 : 1) * (size_t)prop.cap * (size_t)in->natm * sizeof(*prop.mopop));
    if (prop.guess_b)
        prop.guess_b[0] = -1;
    if (!prop.eps_b || !prop.irr_b || !prop.guess_b || !prop.spin || (in->pop_mo && !prop.mopop)) {
        fprintf(out, " Not enough memory to run at all.\n");
        free(spec);
        goto done;
    }
    res.prop = &prop;
    if ((in->freq && in->work != GJF_OPT) || in->work == GJF_POLAR) {
        const int want_hess = in->freq && in->work != GJF_OPT;
        const int want_raman = want_hess && (in->raman > 0 || (in->raman == 0 && in->func == GJF_HF)) && !in->exc;
        freq.hess = want_hess ? malloc(dof * dof * sizeof(double)) : NULL;
        freq.dipd = want_hess ? malloc(3 * dof * sizeof(double)) : NULL;
        freq.polard = want_raman ? malloc(dof * 9 * sizeof(double)) : NULL;
        if ((want_hess && (!freq.hess || !freq.dipd)) || (want_raman && !freq.polard)) {
            fprintf(out, " Not enough memory to run at all.\n");
            free(spec);
            goto done;
        }
        res.freq = &freq;
    }
    log->prop = &prop, log->nn = g16_nn_energy(in, in->xyz);
    if (in->exc || in->func == GJF_EOMCCSD || in->func == GJF_SACCI) {
        log->tdlog = in->exc ? tmpfile() : NULL;
        job.on_td = g16_on_td, job.td_ctx = log;
        res.state_cap = in->spin == GDFT_BOTH ? 2 * in->nstates : in->nstates;
        res.states = calloc((size_t)res.state_cap, sizeof(*res.states));
        if (!res.states) {
            fprintf(out, " Not enough memory to run at all.\n");
            free(spec);
            goto done;
        }
    }
    if (print_hdr && in->work == GJF_OPT && in->level != GJF_TERSE && g16_print_start(out, &job)) {
        fprintf(out, " Not enough memory to run at all.\n");
        free(res.states);
        free(spec);
        goto done;
    }
    if (print_hdr)
        g16_print_system(log, &job);
    fflush(out);
    const int drv_st = run_driver(in, &job, func, log, fin, &res);
    if (!drv_st && single_opt_step && in->work == GJF_OPT && !res.converged && !res.scf_unconv) {
        const int max_opt = orig_opt_maxit;
        if (res.steps < max_opt) {
            if (paused_valid)
                *paused_valid = 1;
            status = 0;
            goto done;
        }
    }
    if (paused_valid)
        *paused_valid = 0;
    status = report_result(log, drv_st, &res, fin);
    if (!status && spec) {
        if (in->prop_flags & GDFT_PROP_NMR) {
            fprintf(out, " SCF GIAO Magnetic shielding tensor (ppm):\n");
            for (int a = 0; a < in->natm; a++) {
                const double iso = spec->nmr_iso[a], aniso = spec->nmr_aniso[a];
                const double e1 = iso - aniso / 3.0, e3 = iso + 2.0 * aniso / 3.0;
                fprintf(out, " %4d  %-2s   Isotropic = %10.4f   Anisotropy = %10.4f\n",
                    a + 1, g16_symbol(in->z[a]), iso, aniso);
                fprintf(out, "   XX= %10.4f   YX= %10.4f   ZX= %10.4f\n", e1, 0.0, 0.0);
                fprintf(out, "   XY= %10.4f   YY= %10.4f   ZY= %10.4f\n", 0.0, e1, 0.0);
                fprintf(out, "   XZ= %10.4f   YZ= %10.4f   ZZ= %10.4f\n", 0.0, 0.0, e3);
                fprintf(out, "   Eigenvalues: %10.4f %10.4f %10.4f\n", e1, e1, e3);
            }
            fflush(out);
        }
        if (in->prop_flags & GDFT_PROP_EPR) {
            fprintf(out, " Isotropic Fermi Contact Couplings (MHz) and g-tensor shift (ppm):\n");
            for (int a = 0; a < in->natm; a++)
                fprintf(out, " %4d  %-2s   A_iso = %10.4f MHz\n",
                    a + 1, g16_symbol(in->z[a]), spec->epr_aiso[a]);
            if (isfinite(spec->epr_dg[0]) && isfinite(spec->epr_dg[1]) && isfinite(spec->epr_dg[2]))
                fprintf(out, " Delta g (ppm): %10.2f %10.2f %10.2f\n",
                    spec->epr_dg[0], spec->epr_dg[1], spec->epr_dg[2]);
        }
        if (in->prop_flags & GDFT_PROP_NBO) {
            fprintf(out, " Summary of Natural Population Analysis (NAO/NBO):\n");
            for (int a = 0; a < in->natm; a++)
                fprintf(out, " %4d  %-2s   Natural Charge = %10.5f\n",
                    a + 1, g16_symbol(in->z[a]), spec->nbo_chg[a]);
            fprintf(out, " Lewis Bonds: %d   Max E(2) = %.2f kcal/mol\n", spec->nbo_nbond, spec->nbo_e2_max);
            for (int b = 0; b < spec->nbo_nbond; b++)
                fprintf(out, "   BD (%2s%d - %2s%d)  occ = %7.4f\n",
                    g16_symbol(in->z[spec->nbo_b_atm[2 * b]]), spec->nbo_b_atm[2 * b] + 1,
                    g16_symbol(in->z[spec->nbo_b_atm[2 * b + 1]]), spec->nbo_b_atm[2 * b + 1] + 1,
                    spec->nbo_b_occ[b]);
        }
        if (in->prop_flags & GDFT_PROP_DIEL) {
            fprintf(out, " Static Dielectric Function (RPA, q = 0.001 Bohr**-1):\n");
            fprintf(out, "   Molecular volume               = %12.5f Bohr**3\n", spec->diel_volume);
            fprintf(out, "   Dielectric constant (RPA)      = %12.6f\n", spec->diel_eps_inf);
            fprintf(out, "   Dielectric constant (SOS, q=0) = %12.6f\n", spec->diel_eps_sos);
            fprintf(out, " Atomic Dielectric Contributions:\n");
            for (int a = 0; a < in->natm && a < 512; a++)
                fprintf(out, " %4d  %-2s   %10.5f\n",
                    a + 1, g16_symbol(in->z[a]), spec->diel_eps_atm[a]);
        }
        if (in->prop_flags & GDFT_PROP_BOYS) {
            fprintf(out, " Foster-Boys Orbital Localization:\n");
            fprintf(out, "   Occupied orbitals              = %12d\n", spec->boys_nocc);
            fprintf(out, "   Jacobi sweeps                  = %12d\n", spec->boys_iters);
            fprintf(out, "   Localization spread            = %12.6f Bohr**2\n", spec->boys_spread);
            for (int i = 0; i < spec->boys_nocc && i < 512; i++) {
                if (spec->boys_ncent[i] >= 2)
                    fprintf(out, "   LMO %4d: BD (%2s%d - %2s%d)\n", i + 1,
                        g16_symbol(in->z[spec->boys_cent[2 * i]]), spec->boys_cent[2 * i] + 1,
                        g16_symbol(in->z[spec->boys_cent[2 * i + 1]]), spec->boys_cent[2 * i + 1] + 1);
                else if (spec->boys_ncent[i] == 1)
                    fprintf(out, "   LMO %4d: LP/CR (%2s%d)\n", i + 1,
                        g16_symbol(in->z[spec->boys_cent[2 * i]]), spec->boys_cent[2 * i] + 1);
            }
        }
    }
    if (!status && !in->no_archive) {
        g16_link(log, 9999);
        status = g16_print_archive(log, &res, in->work == GJF_OPT ? fin : in->xyz);
    }
    if (res.ck_fail && in->chk[0]) {
        fprintf(out, " FileIO operation on non-existent file.\n");
        status = -1;
    }
    free(res.states);
    free(spec);
    g16_print_times(out, (double)(clock() - c0) / CLOCKS_PER_SEC, wall_sec() - t0);
    fflush(out);
done:
    if (log->tdlog)
        fclose(log->tdlog);
    free(log->tdha);
    free(prop.eps), free(prop.irr), free(prop.guess), free(prop.cond);
    free(prop.eps_b), free(prop.irr_b), free(prop.guess_b), free(prop.spin), free(prop.mopop);
    free(grad), free(fin), free(log), free(freq.hess), free(freq.dipd), free(freq.polard);
    g16_func_close(func);
    gdft_ckpt_free(&src), gdft_ckpt_free(&ck);
    return status;
}

int g16_run(FILE *out, gjf_job *in, const char *scratch, const char *exe, int nthreads) {
    return g16_run_ex(out, in, scratch, exe, nthreads, 1, 0, NULL);
}

int g16_run_step(FILE *out, gjf_job *in, const char *scratch, const char *exe, int nthreads, int print_hdr, int *paused_valid) {
    return g16_run_ex(out, in, scratch, exe, nthreads, print_hdr, 1, paused_valid);
}

int g16_eval_mem(const char *gjf_text, char **out_buf, size_t *out_len) {
    char *buf = NULL;
    size_t len = 0;
    FILE *out = open_memstream(&buf, &len);
    if (!out)
        return -1;
    gjf_job *job = malloc(sizeof(*job));
    if (!job) {
        fclose(out);
        free(buf);
        return -1;
    }
    const char *cur = gjf_text;
    char err[512] = "";
    g16_print_banner(out, "g16", "-", "-", ".");
    int status = 0, nsteps = 0;
    while (!status) {
        const int got = gjf_next(&cur, job, err, sizeof(err));
        if (got == 0)
            break;
        if (got < 0) {
            fprintf(out, " %s\n Error termination\n", err);
            status = -1;
            break;
        }
        nsteps++;
        if (nsteps > 1) {
            fprintf(out, " Link1:  Proceeding to internal job step number %2d.\n", nsteps);
            fflush(out);
        }
        const int then_freq = job->freq && job->work == GJF_OPT;
        status = g16_run(out, job, NULL, "g16", 1);
        g16_print_end(out, status != 0, "g16");
        if (!status && then_freq) {
            g16_freq_step(job);
            fprintf(out, " Link1:  Proceeding to internal job step number %2d.\n", ++nsteps);
            fflush(out);
            status = g16_run(out, job, NULL, "g16", 1);
            if (!status)
                g16_print_end(out, 0, "g16");
        }
    }
    if (!status && !nsteps)
        status = -1;
    free(job);
    fclose(out);
    if (out_buf)
        *out_buf = buf;
    else
        free(buf);
    if (out_len)
        *out_len = len;
    return status;
}

int g16_gjf_parse_str(const char *gjf_text, gjf_job *out, char *err, size_t cap) {
    if (!gjf_text || !out)
        return -1;
    const char *cur = gjf_text;
    char ebuf[512] = "";
    const int got = gjf_next(&cur, out, ebuf, sizeof(ebuf));
    if (got <= 0) {
        if (err && cap)
            snprintf(err, cap, "%s", ebuf[0] ? ebuf : "empty input");
        return -1;
    }
    return 0;
}

void g16_res_free(gdft_res *res) {
    if (!res)
        return;
    free(res->grad);
    free(res->states);
    free(res->spec);
    if (res->prop) {
        free(res->prop->eps);
        free(res->prop->irr);
        free(res->prop->guess);
        free(res->prop->cond);
        free(res->prop->eps_b);
        free(res->prop->irr_b);
        free(res->prop->guess_b);
        free(res->prop->spin);
        free(res->prop);
    }
    if (res->freq) {
        free(res->freq->hess);
        free(res->freq->dipd);
        free(res->freq->polard);
        free(res->freq);
    }
    memset(res, 0, sizeof(*res));
}

int g16_step_raw(gjf_job *in, int nthreads, gdft_res *res, double *out_xyz, char *err, size_t cap) {
    if (!in || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    g16_func *func = in->iop_custom ? g16_func_open_iop(in, err, cap) : g16_func_open(in->func);
    if (!func) {
        if (err && cap && !*err)
            snprintf(err, cap, "unsupported functional");
        return -1;
    }
    const size_t dof = 3 * (size_t)in->natm;
    double *grad = calloc(dof ? dof : 1, sizeof(double));
    double *fin = calloc(dof ? dof : 1, sizeof(double));
    if (!grad || !fin) {
        free(grad);
        free(fin);
        g16_func_close(func);
        return -1;
    }
    gdft_job job;
    char ebuf[512] = "";
    if (g16_job_init(&job, in, func, nthreads > 0 ? nthreads : 1, ebuf, sizeof(ebuf))) {
        if (err && cap)
            snprintf(err, cap, "%s", ebuf);
        free(grad);
        free(fin);
        g16_func_close(func);
        return -1;
    }
    g16_frame frame;
    if (in->opt_ts >= 2 || in->nchg > 0)
        in->nosymm = 1;
    if (g16_frame_set(&frame, in, job.bl)) {
        free(grad);
        free(fin);
        g16_func_close(func);
        return -1;
    }
    gdft_prop *prop = calloc(1, sizeof(*prop));
    gdft_freq *freq = NULL;
    gdft_spec *spec = in->prop_flags ? calloc(1, sizeof(*spec)) : NULL;
    if (!prop || (in->prop_flags && !spec)) {
        free(prop);
        free(spec);
        free(grad);
        free(fin);
        g16_func_close(func);
        return -1;
    }
    prop->cap = g16_nbas(in, &job);
    const size_t ncap = prop->cap > 0 ? (size_t)prop->cap : 1;
    const size_t na2 = in->natm > 0 ? (size_t)in->natm * (size_t)in->natm : 1;
    prop->eps = malloc(ncap * sizeof(*prop->eps));
    prop->irr = malloc(ncap * sizeof(*prop->irr));
    prop->guess = malloc(ncap * sizeof(*prop->guess));
    prop->cond = malloc(na2 * sizeof(*prop->cond));
    prop->eps_b = malloc(ncap * sizeof(*prop->eps_b));
    prop->irr_b = malloc(ncap * sizeof(*prop->irr_b));
    prop->guess_b = malloc(ncap * sizeof(*prop->guess_b));
    prop->spin = malloc(na2 * sizeof(*prop->spin));
    if (!prop->eps || !prop->irr || !prop->guess || !prop->cond || !prop->eps_b || !prop->irr_b || !prop->guess_b || !prop->spin) {
        free(prop->eps), free(prop->irr), free(prop->guess), free(prop->cond);
        free(prop->eps_b), free(prop->irr_b), free(prop->guess_b), free(prop->spin);
        free(prop), free(spec), free(grad), free(fin);
        g16_func_close(func);
        return -1;
    }
    prop->guess[0] = -1;
    prop->guess_b[0] = -1;
    if ((in->freq && in->work != GJF_OPT) || in->work == GJF_POLAR) {
        const int want_hess = in->freq && in->work != GJF_OPT;
        const int want_raman = want_hess && (in->raman > 0 || (in->raman == 0 && in->func == GJF_HF)) && !in->exc;
        freq = calloc(1, sizeof(*freq));
        if (freq) {
            freq->hess = want_hess ? malloc(dof * dof * sizeof(double)) : NULL;
            freq->dipd = want_hess ? malloc(3 * dof * sizeof(double)) : NULL;
            freq->polard = want_raman ? malloc(dof * 9 * sizeof(double)) : NULL;
        }
        if (!freq || (want_hess && (!freq->hess || !freq->dipd)) || (want_raman && !freq->polard)) {
            if (freq)
                free(freq->hess), free(freq->dipd), free(freq->polard), free(freq);
            free(prop->eps), free(prop->irr), free(prop->guess), free(prop->cond);
            free(prop->eps_b), free(prop->irr_b), free(prop->guess_b), free(prop->spin);
            free(prop), free(spec), free(grad), free(fin);
            g16_func_close(func);
            return -1;
        }
    }
    gdft_state *states = NULL;
    int state_cap = 0;
    if (in->exc) {
        state_cap = in->spin == GDFT_BOTH ? 2 * in->nstates : in->nstates;
        states = calloc((size_t)(state_cap > 0 ? state_cap : 1), sizeof(*states));
        if (!states) {
            if (freq)
                free(freq->hess), free(freq->dipd), free(freq->polard), free(freq);
            free(prop->eps), free(prop->irr), free(prop->guess), free(prop->cond);
            free(prop->eps_b), free(prop->irr_b), free(prop->guess_b), free(prop->spin);
            free(prop), free(spec), free(grad), free(fin);
            g16_func_close(func);
            return -1;
        }
    }
    res->grad = grad;
    res->prop = prop;
    res->spec = spec;
    res->freq = freq;
    res->state_cap = state_cap;
    res->states = states;
    /* the drivers report through a log; the library call has none */
    g16_trace quiet = { .out = tmpfile() };
    int status = quiet.out ? run_driver(in, &job, func, &quiet, fin, res) : -1;
    if (quiet.out)
        fclose(quiet.out);
    if (!status && out_xyz) {
        const double *src_xyz = (in->work == GJF_OPT || in->work == GJF_IRC) ? fin : in->xyz;
        g16_frame_back(&frame, in->natm, src_xyz, 1, out_xyz);
    }
    if (!status && (in->work == GJF_FORCE || in->work == GJF_OPT)) {
        double *g_bak = malloc((dof ? dof : 1) * sizeof(double));
        if (!g_bak) {
            status = -1;
        } else {
            g16_frame_back(&frame, in->natm, res->grad, 0, g_bak);
            memcpy(res->grad, g_bak, dof * sizeof(double));
            free(g_bak);
        }
    }
    free(fin);
    g16_func_close(func);
    return status;
}
