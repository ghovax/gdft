/* VPT2 anharmonic frequencies, Franck-Condon/Herzberg-Teller vibronic spectra, and NAC vectors. */
#include "../../../include/gdft/gdft_pg.h"
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "../../../include/gdft/gdft_corr.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "../../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _AU_TO_CM = 219474.6313705;
static const double _AU_TO_CM3 = 1.0571898498038378e+16; /* cube of _AU_TO_CM */
static const double _AMU_TO_ME = 1822.888486209;
static const double _VPT2_DQ = 0.05;
static const double _VPT2_WMIN_CM = 10.0;
static const double _VPT2_SYM_TOL = 1e-4;
static const double _GVPT2_DEF_K11 = 200.0;
static const double _GVPT2_DEF_K22 = 100.0;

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

/* Apply Abelian point-group operation g to a 3N Cartesian vector (displacement or gradient):
 * dst[3 * perm[g, A] + i] = sum_j R_g[i, j] * src[3 * A + j]. */
static void vpt2_apply_sym(const gdft_pg_orb *orb, int g, const double *src, double *dst) {
    const int natm = orb->natm;
    const int *perm = orb->perm + g * natm;
    const double *R = orb->r_mat + g * 9;
    for (int A = 0; A < natm; A++) {
        const int B = perm[A];
        const double *va = src + 3 * A;
        double *vb = dst + 3 * B;
        vb[0] = R[0] * va[0] + R[1] * va[1] + R[2] * va[2];
        vb[1] = R[3] * va[0] + R[4] * va[1] + R[5] * va[2];
        vb[2] = R[6] * va[0] + R[7] * va[1] + R[8] * va[2];
    }
}

/* Check whether a == sign * b within _VPT2_SYM_TOL relative to ||a||_inf. */
static int vpt2_vec_match(int nx, const double *a, const double *b, double sign) {
    double amax = 0.0, dmax = 0.0;
    for (int k = 0; k < nx; k++) {
        const double aa = fabs(a[k]);
        if (aa > amax)
            amax = aa;
        const double dd = fabs(a[k] - sign * b[k]);
        if (dd > dmax)
            dmax = dd;
    }
    return dmax <= _VPT2_SYM_TOL * (1.0 + amax);
}

/* Compute semi-diagonal cubic f3 and diagonal quartic f4 force constants from displaced analytic gradients,
 * exploiting molecular point-group symmetry (skipping -Q when O_g q_i = -q_i and skipping modes equivalent to
 * an already-computed mode under O_g). Stores the number of displaced gradient evaluations in *n_disp_out if non-NULL. */
static int vpt2_compute_f3f4(const gdft_job *job, const double *modes, const double *wnum, int nmode,
    const double *masses, double *f3, double *f4, int *n_disp_out) {
    const int natm = job->natm, nx = 3 * natm;
    double *xyz_p = malloc((size_t)nx * sizeof(double)), *xyz_m = malloc((size_t)nx * sizeof(double));
    double *gp = malloc((size_t)nx * sizeof(double)), *gm = malloc((size_t)nx * sizeof(double));
    double *g0 = malloc((size_t)nx * sizeof(double));
    double *step_v = malloc((size_t)nx * sizeof(double)), *sym_v = malloc((size_t)nx * sizeof(double));
    double *gp_all = calloc((size_t)(nmode * nx), sizeof(double));
    double *gm_all = calloc((size_t)(nmode * nx), sizeof(double));
    char *done = calloc((size_t)nmode, sizeof(char));
    if (!xyz_p || !xyz_m || !gp || !gm || !g0 || !step_v || !sym_v || !gp_all || !gm_all || !done) {
        free(xyz_p), free(xyz_m), free(gp), free(gm), free(g0), free(step_v), free(sym_v);
        free(gp_all), free(gm_all), free(done);
        return -1;
    }
    char *active = vpt2_active_mask(job, nmode);
    if (!active) {
        free(xyz_p), free(xyz_m), free(gp), free(gm), free(g0), free(step_v), free(sym_v);
        free(gp_all), free(gm_all), free(done);
        return -1;
    }
    gdft_pg_orb pgo = { 0 };
    int use_sym = 0;
    if (gdft_job_sym_ok(job, natm) && job->z && job->xyz && job->bl) {
        int *sym_z = job->ghost ? malloc((size_t)natm * sizeof(int)) : NULL;
        if (sym_z)
            gdft_job_sym_z(job, natm, sym_z);
        if (gdft_pg_orbits(natm, sym_z ? sym_z : job->z, job->xyz, job->bl, GDFT_PG_TOL, &pgo) == 0 && pgo.nabel > 1)
            use_sym = 1;
        free(sym_z);
    }

    gdft_job dj = *job;
    dj.ck = NULL;
    dj.ck_path = NULL;
    dj.on_scf = NULL;
    dj.on_td = NULL;
    if (dj.scf_err <= 0.0 || dj.scf_err > 1e-6)
        dj.scf_err = 1e-6;
    gdft_res r0 = { .grad = g0 };
    int status = (gdft_job_run(&dj, GDFT_FORCE, NULL, &r0) != 0 || r0.scf_unconv) ? -1 : 0;
    int n_disp = 0;

    for (int i = 0; i < nmode && !status; i++) {
        if (!active[i])
            continue;
        const double wi_cm = wnum[i];
        if (wi_cm < _VPT2_WMIN_CM)
            continue;
        const double wi = wi_cm / _AU_TO_CM;
        const double dq = _VPT2_DQ / sqrt(wi * _AMU_TO_ME);
        for (int a = 0; a < nx; a++)
            step_v[a] = dq * modes[i * nx + a] / sqrt(masses[a / 3]);

        /* Check if mode i is symmetry-equivalent to an already-evaluated mode k < i. */
        int mapped = 0;
        if (use_sym) {
            for (int k = 0; k < i && !mapped; k++) {
                if (!done[k] || fabs(wnum[k] - wi_cm) > 0.5)
                    continue;
                const double wk = wnum[k] / _AU_TO_CM;
                const double dqk = _VPT2_DQ / sqrt(wk * _AMU_TO_ME);
                for (int a = 0; a < nx; a++)
                    xyz_p[a] = dqk * modes[k * nx + a] / sqrt(masses[a / 3]);
                for (int g = 1; g < pgo.nabel && !mapped; g++) {
                    vpt2_apply_sym(&pgo, g, xyz_p, sym_v);
                    if (vpt2_vec_match(nx, sym_v, step_v, 1.0)) {
                        vpt2_apply_sym(&pgo, g, gp_all + (size_t)k * (size_t)nx, gp);
                        vpt2_apply_sym(&pgo, g, gm_all + (size_t)k * (size_t)nx, gm);
                        mapped = 1;
                    } else if (vpt2_vec_match(nx, sym_v, step_v, -1.0)) {
                        vpt2_apply_sym(&pgo, g, gm_all + (size_t)k * (size_t)nx, gp);
                        vpt2_apply_sym(&pgo, g, gp_all + (size_t)k * (size_t)nx, gm);
                        mapped = 1;
                    }
                }
            }
        }

        if (!mapped) {
            /* Check if +Q_i and -Q_i are symmetry-equivalent under some operation g (O_g step_v = -step_v). */
            int inv_g = -1;
            if (use_sym) {
                for (int g = 1; g < pgo.nabel; g++) {
                    vpt2_apply_sym(&pgo, g, step_v, sym_v);
                    if (vpt2_vec_match(nx, sym_v, step_v, -1.0)) {
                        inv_g = g;
                        break;
                    }
                }
            }
            for (int a = 0; a < nx; a++) {
                xyz_p[a] = job->xyz[a] + step_v[a];
                xyz_m[a] = job->xyz[a] - step_v[a];
            }
            gdft_res rp = { .grad = gp };
            dj.xyz = xyz_p;
            if (gdft_job_run(&dj, GDFT_FORCE, NULL, &rp) != 0 || rp.scf_unconv) {
                status = -1;
                break;
            }
            n_disp++;
            if (inv_g >= 0) {
                /* Exact symmetry map: g(-Q_i) = O_g g(+Q_i), saving 50% of gradient evaluations. */
                vpt2_apply_sym(&pgo, inv_g, gp, gm);
            } else {
                gdft_res rm = { .grad = gm };
                dj.xyz = xyz_m;
                if (gdft_job_run(&dj, GDFT_FORCE, NULL, &rm) != 0 || rm.scf_unconv) {
                    status = -1;
                    break;
                }
                n_disp++;
            }
        }

        memcpy(gp_all + (size_t)i * (size_t)nx, gp, (size_t)nx * sizeof(double));
        memcpy(gm_all + (size_t)i * (size_t)nx, gm, (size_t)nx * sizeof(double));
        done[i] = 1;

        for (int j = 0; j < nmode; j++) {
            double gp_j = 0.0, gm_j = 0.0, g0_j = 0.0;
            for (int a = 0; a < nx; a++) {
                const double w = modes[j * nx + a] / sqrt(masses[a / 3] * _AMU_TO_ME);
                gp_j += gp[a] * w;
                gm_j += gm[a] * w;
                g0_j += g0[a] * w;
            }
            const double d2q = dq * sqrt(_AMU_TO_ME);
            f3[j * nmode + i] = (gp_j + gm_j - 2.0 * g0_j) / (d2q * d2q);
            if (j == i)
                f4[i * nmode + i] = (gp_j - gm_j - 2.0 * wi * wi * d2q) / (d2q * d2q * d2q / 3.0);
        }
    }
    if (n_disp_out)
        *n_disp_out = n_disp;
    gdft_pg_orbits_free(&pgo);
    free(active);
    free(xyz_p), free(xyz_m), free(gp), free(gm), free(g0), free(step_v), free(sym_v);
    free(gp_all), free(gm_all), free(done);
    return status;
}

/* Semi-diagonal VPT2 anharmonic frequencies from finite differences of analytic gradients along normal modes. */
int gdft_vpt2_run(const gdft_job *job, const double *hess, const double *modes, const double *wnum, int nmode,
    const double *masses, double *anharm_wnum, double *anharm_zpe) {
    (void)hess;
    if (!job || !modes || !wnum || !masses || !anharm_wnum || nmode <= 0)
        return -1;
    const gdft_mark mk = gdft_arena_mark();
    double *f3 = gdft_take_zeros((size_t)(nmode * nmode) * sizeof(double));
    double *f4 = gdft_take_zeros((size_t)(nmode * nmode) * sizeof(double));
    if (!f3 || !f4) {
        gdft_arena_free(mk);
        return -1;
    }
    int status = vpt2_compute_f3f4(job, modes, wnum, nmode, masses, f3, f4, NULL);
    if (!status && gdft_vpt2_finalize(job, nmode, wnum, f3, f4, anharm_wnum, anharm_zpe))
        status = -1;
    gdft_arena_free(mk);
    return status;
}

/* Deperturbed (GVPT2-style) VPT2 fundamentals and ZPE from cubic and diagonal quartic force data. With all
 * vpt2_k*min thresholds unset the chi assembly below is flop-identical to the historical zeroing path (the
 * resonant-term branch is never taken and every remaining operation keeps its written order); a set vpt2_k11min
 * flags type-I Fermi pairs (|2wi - wj| below the threshold in cm-1), drops their singular term and
 * rediagonalizes the resonant 2x2 block with W = phi_iij / 4, the dimensionless cubic constant over the four
 * equivalent q_i^2 q_j permutations (<2|q^2|0><1|q|0> = 1/2). The overtone side enters deperturbed as twice the
 * fundamental plus 2*chi_ii; modes shared by two flagged pairs keep deperturbed values. */
/* Small symmetric matrix eigensolver (Jacobi) for GVPT2 polyads when job->bl is NULL. */
static void vpt2_jacobi_sym(int n, double *A, double *w) {
    const gdft_mark mark = gdft_arena_mark();
    double *V = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    if (!V) {
        for (int i = 0; i < n; i++)
            w[i] = A[i * n + i];
        gdft_arena_free(mark);
        return;
    }
    for (int i = 0; i < n; i++)
        V[i * n + i] = 1.0;
    for (int sw = 0; sw < 50; sw++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++)
                off += A[p * n + q] * A[p * n + q];
        if (off < 1e-24)
            break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                const double apq = A[p * n + q];
                if (fabs(apq) < 1e-15)
                    continue;
                const double tau = (A[q * n + q] - A[p * n + p]) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] -= t * apq;
                A[q * n + q] += t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r == p || r == q)
                        continue;
                    const double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; r++) {
                    const double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++)
        w[i] = A[i * n + i];
    /* Store eigenvectors row-wise in A (matching gdft_eigh convention). */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            A[i * n + j] = V[j * n + i];
    gdft_arena_free(mark);
}

/* Generalized multi-state GVPT2 polyad diagonalization:
 * detects Type-I Fermi (w_j ~ 2 w_i), Type-II Fermi (w_q ~ w_i + w_j), and
 * Darling-Dennison 2-2 (2 w_i ~ 2 w_j) resonances, builds connected polyad
 * blocks, diagonalizes each polyad, and assigns fundamentals by max overlap. */
static int vpt2_gvpt2_polyads(const gdft_job *job, int nmode, const double *wnum, const double *f3,
    const double *f4, const double *chi, const char *active, double k11, double k11mini, double k22,
    double *anharm_wnum) {
    typedef struct { int kind; int m1; int m2; double diag_e; } pstate;
    const gdft_mark mark = gdft_arena_mark();
    /* Max basis states in polyads: nmode fundamentals + nmode overtones + combinations. */
    const int max_st = 2 * nmode + (nmode * (nmode - 1)) / 2;
    pstate *st = gdft_take((size_t)(max_st + 1) * sizeof(pstate));
    int *st_used = gdft_take_zeros((size_t)(max_st + 1) * sizeof(int));
    if (!st || !st_used) {
        gdft_arena_free(mark);
        return 0;
    }
    int nst = 0;
    /* 0 .. nmode-1: fundamentals |1_i> */
    for (int i = 0; i < nmode; i++) {
        st[nst].kind = 0;
        st[nst].m1 = i;
        st[nst].m2 = -1;
        st[nst].diag_e = anharm_wnum[i];
        nst++;
    }
    /* Add resonant overtones |2_i> and combinations |1_i 1_j> participating in Type-I/II Fermi or DD 2-2. */
    int *overtone_idx = gdft_take((size_t)nmode * sizeof(int));
    for (int i = 0; i < nmode; i++)
        overtone_idx[i] = -1;
    const double k_dd = k22 > 0.0 ? k22 : _GVPT2_DEF_K22;
    for (int i = 0; i < nmode; i++) {
        if (wnum[i] < _VPT2_WMIN_CM || !active[i])
            continue;
        int need_ov = 0;
        const double wi = wnum[i], wi_au = wi / _AU_TO_CM;
        for (int j = 0; j < nmode && !need_ov; j++) {
            if (j == i || wnum[j] < _VPT2_WMIN_CM || !active[j])
                continue;
            const double dw = fabs(2.0 * wi - wnum[j]);
            if (dw < k11) {
                const double phi = f3[j * nmode + i] / (wi_au * sqrt(wnum[j] / _AU_TO_CM));
                const double wc = phi * _AU_TO_CM * 0.25;
                if (fabs(wc) >= (k11mini > 0.0 ? k11mini : 1.0))
                    need_ov = 1;
            }
            if (fabs(2.0 * wi - 2.0 * wnum[j]) < k_dd && f4)
                need_ov = 1;
        }
        if (need_ov && nst < max_st) {
            overtone_idx[i] = nst;
            st[nst].kind = 1;
            st[nst].m1 = i;
            st[nst].m2 = i;
            st[nst].diag_e = 2.0 * anharm_wnum[i] + 2.0 * chi[i * nmode + i];
            nst++;
        }
    }
    /* Type-II Fermi combinations |1_i 1_j> resonant with fundamental |1_q> (w_q ~ w_i + w_j). */
    for (int i = 0; i < nmode; i++) {
        if (wnum[i] < _VPT2_WMIN_CM || !active[i])
            continue;
        for (int j = i + 1; j < nmode; j++) {
            if (wnum[j] < _VPT2_WMIN_CM || !active[j])
                continue;
            int need_comb = 0;
            for (int q = 0; q < nmode && !need_comb; q++) {
                if (q == i || q == j || wnum[q] < _VPT2_WMIN_CM || !active[q])
                    continue;
                if (fabs(wnum[i] + wnum[j] - wnum[q]) < k11 && fabs(f3[q * nmode + i]) > 0.0 && fabs(f3[q * nmode + j]) > 0.0) {
                    const double f_est = 0.5 * (fabs(f3[q * nmode + i]) + fabs(f3[q * nmode + j]));
                    const double phi = f_est / sqrt((wnum[i] / _AU_TO_CM) * (wnum[j] / _AU_TO_CM) * (wnum[q] / _AU_TO_CM));
                    if (phi * _AU_TO_CM / sqrt(8.0) >= (k11mini > 0.0 ? k11mini : 1.0))
                        need_comb = 1;
                }
            }
            if (need_comb && nst < max_st) {
                st[nst].kind = 2;
                st[nst].m1 = i;
                st[nst].m2 = j;
                st[nst].diag_e = anharm_wnum[i] + anharm_wnum[j] + chi[i * nmode + j];
                nst++;
            }
        }
    }
    if (nst <= nmode) {
        gdft_arena_free(mark);
        return 0;
    }
    /* Build sparse symmetric coupling matrix H (nst x nst) and find connected polyads. */
    double *H = gdft_take_zeros((size_t)(nst * nst) * sizeof(double));
    int *comp = gdft_take((size_t)nst * sizeof(int));
    int *queue = gdft_take((size_t)nst * sizeof(int));
    if (!H || !comp || !queue) {
        gdft_arena_free(mark);
        return 0;
    }
    for (int a = 0; a < nst; a++) {
        H[a * nst + a] = st[a].diag_e;
        comp[a] = -1;
    }
    int has_coupling = 0;
    for (int a = 0; a < nst; a++) {
        for (int b = a + 1; b < nst; b++) {
            double w_ab = 0.0;
            /* Type-I Fermi: fundamental j <-> overtone 2i */
            if (st[a].kind == 0 && st[b].kind == 1 && st[a].m1 != st[b].m1) {
                const int j = st[a].m1, i = st[b].m1;
                if (fabs(2.0 * wnum[i] - wnum[j]) < k11) {
                    const double phi = f3[j * nmode + i] / ((wnum[i] / _AU_TO_CM) * sqrt(wnum[j] / _AU_TO_CM));
                    const double wc = phi * _AU_TO_CM * 0.25;
                    if (fabs(wc) >= (k11mini > 0.0 ? k11mini : 1.0))
                        w_ab = wc;
                }
            }
            /* Type-II Fermi: fundamental q <-> combination (i, j) */
            else if (st[a].kind == 0 && st[b].kind == 2 && st[a].m1 != st[b].m1 && st[a].m1 != st[b].m2) {
                const int q = st[a].m1, i = st[b].m1, j = st[b].m2;
                if (fabs(wnum[i] + wnum[j] - wnum[q]) < k11 && fabs(f3[q * nmode + i]) > 0.0 && fabs(f3[q * nmode + j]) > 0.0) {
                    const double f_est = 0.5 * (f3[q * nmode + i] + f3[q * nmode + j]);
                    const double phi = f_est / sqrt((wnum[i] / _AU_TO_CM) * (wnum[j] / _AU_TO_CM) * (wnum[q] / _AU_TO_CM));
                    const double wc = phi * _AU_TO_CM / sqrt(8.0);
                    if (fabs(wc) >= (k11mini > 0.0 ? k11mini : 1.0))
                        w_ab = wc;
                }
            }
            /* Darling-Dennison 2-2: overtone 2i <-> overtone 2j */
            else if (st[a].kind == 1 && st[b].kind == 1 && f4) {
                const int i = st[a].m1, j = st[b].m1;
                if (fabs(2.0 * wnum[i] - 2.0 * wnum[j]) < k_dd) {
                    const double wi_au = wnum[i] / _AU_TO_CM, wj_au = wnum[j] / _AU_TO_CM;
                    const double k_dd_val = 0.125 * (f4[i * nmode + i] + f4[j * nmode + j]) / (wi_au * wj_au) * _AU_TO_CM;
                    if (fabs(k_dd_val) > 1.0 && fabs(k_dd_val) < 200.0)
                        w_ab = 0.25 * k_dd_val;
                }
            }
            if (w_ab != 0.0 && isfinite(w_ab)) {
                H[a * nst + b] = H[b * nst + a] = w_ab;
                has_coupling = 1;
            }
        }
    }
    if (!has_coupling) {
        gdft_arena_free(mark);
        return 0;
    }
    /* Connected components BFS and per-polyad exact diagonalization. */
    int applied = 0;
    int cid = 0;
    for (int s = 0; s < nst; s++) {
        if (comp[s] >= 0)
            continue;
        int head = 0, tail = 0;
        comp[s] = cid;
        queue[tail++] = s;
        while (head < tail) {
            const int u = queue[head++];
            for (int v = 0; v < nst; v++) {
                if (comp[v] < 0 && H[u * nst + v] != 0.0) {
                    comp[v] = cid;
                    queue[tail++] = v;
                }
            }
        }
        if (tail >= 3) {
            const gdft_mark pmark = gdft_arena_mark();
            double *Hp = gdft_take((size_t)(tail * tail) * sizeof(double));
            double *ep = gdft_take((size_t)tail * sizeof(double));
            char *used_ev = gdft_take_zeros((size_t)tail * sizeof(char));
            if (Hp && ep && used_ev) {
                for (int r = 0; r < tail; r++)
                    for (int c = 0; c < tail; c++)
                        Hp[r * tail + c] = H[queue[r] * nst + queue[c]];
                if (job && job->bl)
                    gdft_eigh(job->bl, tail, Hp, ep);
                else
                    vpt2_jacobi_sym(tail, Hp, ep);
                /* Assign each fundamental in this polyad to the eigenstate with max overlap |U_{k, r}|^2. */
                for (int r = 0; r < tail; r++) {
                    if (st[queue[r]].kind != 0)
                        continue;
                    int best_k = -1;
                    double best_ov = -1.0;
                    for (int k = 0; k < tail; k++) {
                        if (used_ev[k])
                            continue;
                        const double ov = Hp[k * tail + r] * Hp[k * tail + r];
                        if (ov > best_ov) {
                            best_ov = ov;
                            best_k = k;
                        }
                    }
                    if (best_k >= 0 && isfinite(ep[best_k]) && ep[best_k] > 0.0) {
                        anharm_wnum[st[queue[r]].m1] = ep[best_k];
                        used_ev[best_k] = 1;
                        applied = 1;
                    }
                }
            }
            gdft_arena_free(pmark);
        }
        cid++;
    }
    gdft_arena_free(mark);
    return applied;
}

int gdft_vpt2_finalize(const gdft_job *job, int nmode, const double *wnum, const double *f3, const double *f4,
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
        if (!(veto || veto13)) {
            applied = vpt2_gvpt2_polyads(job, nmode, wnum, f3, f4, chi, active, k11, k11mini, k22, anharm_wnum);
        }
        for (int i = 0; i < nmode && !applied; i++) {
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

enum {
    _VIB_MAX_STATES = 262144,
    _VIB_DEF_QUANTA = 16
};

static const double _VIB_AU_TO_S_INV = 4.134137333518211e+16; /* E_h / hbar in s^-1 */
static const double _VIB_TWO_PI = 6.28318530717958647692;
static const double _VIB_PI = 3.14159265358979323846;
static const double _VIB_SQRT2PI = 2.50662827463100050242;
static const double _VIB_DEF_BROADEN = 1e-3;
static const double _VIB_DEF_CUTOFF = 1e-14;

void gdft_vib_spec_cfg_init(gdft_vib_spec_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_quanta = _VIB_DEF_QUANTA;
    cfg->max_exc = 0;
    cfg->emission = 0;
    cfg->lineshape = GDFT_VIB_GAUSS;
    cfg->broaden = _VIB_DEF_BROADEN;
    cfg->fc_cutoff = _VIB_DEF_CUTOFF;
}

void gdft_vib_spec_res_free(gdft_vib_spec_res *res) {
    if (!res)
        return;
    free(res->stick_e);
    free(res->stick_fc);
    free(res->stick_int);
    free(res->spec);
    memset(res, 0, sizeof(*res));
}

int gdft_vib_duschinsky(int natm, int nmode, const double *masses_amu, const double *xyz_init,
    const double *xyz_final, const double *modes_init, const double *modes_final,
    double *j_dusch, double *k_shift) {
    if (natm <= 0 || nmode <= 0 || !masses_amu || !xyz_init || !xyz_final
        || !modes_init || !modes_final || !j_dusch || !k_shift)
        return -1;
    GDFT_SPAN_STAGE(sp, "prop", "vib_duschinsky");
    const int nx = 3 * natm;
    const gdft_mark mk = gdft_arena_mark();
    double *dx = gdft_take((size_t)nx * sizeof(double));
    if (!dx) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int a = 0; a < nx; a++) {
        if (masses_amu[a / 3] <= 0.0) {
            gdft_arena_free(mk);
            return -1;
        }
        dx[a] = (xyz_init[a] - xyz_final[a]) * sqrt(masses_amu[a / 3] * _AMU_TO_ME);
    }
    for (int k = 0; k < nmode; k++) {
        const double *lf = modes_final + (size_t)k * nx;
        double ks = 0.0;
        for (int a = 0; a < nx; a++)
            ks += lf[a] * dx[a];
        k_shift[k] = ks;
        for (int l = 0; l < nmode; l++) {
            const double *li = modes_init + (size_t)l * nx;
            double jkl = 0.0;
            for (int a = 0; a < nx; a++)
                jkl += lf[a] * li[a];
            j_dusch[(size_t)k * nmode + l] = jkl;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Cholesky factorization X = L L^T, returning log(det(X)) and X^{-1} in x_inv. */
static int vib_spd_inv(int n, const double *X, double *x_inv, double *log_det_out) {
    const gdft_mark mk = gdft_arena_mark();
    double *L = gdft_take_zeros((size_t)n * n * sizeof(double));
    double *Linv = gdft_take_zeros((size_t)n * n * sizeof(double));
    if (!L || !Linv) {
        gdft_arena_free(mk);
        return -1;
    }
    double log_det = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = X[(size_t)i * n + j];
            for (int k = 0; k < j; k++)
                s -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
            if (i == j) {
                if (s <= 0.0 || !isfinite(s)) {
                    gdft_arena_free(mk);
                    return -1;
                }
                L[(size_t)i * n + i] = sqrt(s);
                log_det += 2.0 * log(L[(size_t)i * n + i]);
            } else {
                L[(size_t)i * n + j] = s / L[(size_t)j * n + j];
            }
        }
    }
    for (int i = 0; i < n; i++) {
        Linv[(size_t)i * n + i] = 1.0 / L[(size_t)i * n + i];
        for (int j = i + 1; j < n; j++) {
            double s = 0.0;
            for (int k = i; k < j; k++)
                s -= L[(size_t)j * n + k] * Linv[(size_t)k * n + i];
            Linv[(size_t)j * n + i] = s / L[(size_t)j * n + j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = 0.0;
            for (int k = i; k < n; k++)
                s += Linv[(size_t)k * n + i] * Linv[(size_t)k * n + j];
            x_inv[(size_t)i * n + j] = s;
            x_inv[(size_t)j * n + i] = s;
        }
    }
    *log_det_out = log_det;
    gdft_arena_free(mk);
    return 0;
}

/* Sharp-Rosenstock / Ruhoff recursion matrices C_f, d_f, and exact 0-0 overlap <0_f|0_i>. */
static int vib_sharp_rosenstock(int nmode, const double *w_init, const double *w_final,
    const double *j_dusch, const double *k_shift, double *c_f, double *d_f, double *ov_00) {
    const gdft_mark mk = gdft_arena_mark();
    double *X = gdft_take((size_t)nmode * nmode * sizeof(double));
    double *x_inv = gdft_take((size_t)nmode * nmode * sizeof(double));
    double *y = gdft_take((size_t)nmode * sizeof(double));
    if (!X || !x_inv || !y) {
        gdft_arena_free(mk);
        return -1;
    }
    double log_w = 0.0;
    for (int k = 0; k < nmode; k++) {
        if (w_init[k] <= 0.0 || w_final[k] <= 0.0) {
            gdft_arena_free(mk);
            return -1;
        }
        log_w += log(w_init[k]) + log(w_final[k]);
        for (int l = 0; l <= k; l++) {
            double s = (k == l) ? w_final[k] : 0.0;
            for (int m = 0; m < nmode; m++)
                s += j_dusch[(size_t)k * nmode + m] * w_init[m] * j_dusch[(size_t)l * nmode + m];
            X[(size_t)k * nmode + l] = s;
            X[(size_t)l * nmode + k] = s;
        }
    }
    double log_det_x = 0.0;
    if (vib_spd_inv(nmode, X, x_inv, &log_det_x) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    double exp_arg = 0.0;
    for (int k = 0; k < nmode; k++) {
        double yk = 0.0;
        for (int l = 0; l < nmode; l++)
            yk += x_inv[(size_t)k * nmode + l] * w_final[l] * k_shift[l];
        y[k] = yk;
        exp_arg -= 0.5 * k_shift[k] * w_final[k] * (k_shift[k] - yk);
        d_f[k] = sqrt(2.0 * w_final[k]) * (k_shift[k] - yk);
        for (int l = 0; l < nmode; l++)
            c_f[(size_t)k * nmode + l] = 2.0 * sqrt(w_final[k] * w_final[l]) * x_inv[(size_t)k * nmode + l]
                - (k == l ? 1.0 : 0.0);
    }
    const double log_p0 = 0.5 * (double)nmode * log(2.0) + 0.25 * log_w - 0.5 * log_det_x;
    *ov_00 = exp(log_p0 + exp_arg);
    gdft_arena_free(mk);
    return 0;
}

typedef struct {
    int nmode;
    int nstates;
    int cap;
    int hcap;
    uint8_t *occ; /* nstates * nmode */
    double *ov; /* nstates: <v_f | 0_i> */
    double *evib; /* nstates: sum_k v_k w_final[k] */
    int *htab; /* open-addressing hash table storing state index + 1 (0 = empty) */
} vib_table;

static inline uint64_t vib_hash_occ(const uint8_t *v, int nmode) {
    uint64_t h = 14695981039346656037ULL;
    for (int k = 0; k < nmode; k++) {
        h ^= (uint64_t)v[k];
        h *= 1099511628211ULL;
    }
    return h;
}

static int vib_table_find(const vib_table *t, const uint8_t *v) {
    const int mask = t->hcap - 1;
    int slot = (int)(vib_hash_occ(v, t->nmode) & (uint64_t)mask);
    while (t->htab[slot] != 0) {
        const int idx = t->htab[slot] - 1;
        if (memcmp(t->occ + (size_t)idx * t->nmode, v, (size_t)t->nmode) == 0)
            return idx;
        slot = (slot + 1) & mask;
    }
    return -1;
}

static int vib_table_insert(vib_table *t, const uint8_t *v, double ov, double evib) {
    if (t->nstates >= t->cap)
        return -1;
    const int idx = t->nstates++;
    memcpy(t->occ + (size_t)idx * t->nmode, v, (size_t)t->nmode);
    t->ov[idx] = ov;
    t->evib[idx] = evib;
    const int mask = t->hcap - 1;
    int slot = (int)(vib_hash_occ(v, t->nmode) & (uint64_t)mask);
    while (t->htab[slot] != 0)
        slot = (slot + 1) & mask;
    t->htab[slot] = idx + 1;
    return idx;
}

/* Enumerate all states with total quanta q_target (mode >= start_mode, excited modes <= max_exc)
 * and compute exact Sharp-Rosenstock overlap <v_f | 0_i> from already-tabulated lower-quanta states. */
static int vib_enum_level(vib_table *t, const double *w_final, const double *c_f, const double *d_f,
    int max_exc, int q_rem, int start_mode, int n_exc, uint8_t *cur, uint8_t *scratch) {
    if (q_rem == 0) {
        int lead = -1;
        double ev = 0.0;
        for (int k = 0; k < t->nmode; k++) {
            if (cur[k] > 0) {
                if (lead < 0)
                    lead = k;
                ev += (double)cur[k] * w_final[k];
            }
        }
        if (lead < 0)
            return 0;
        memcpy(scratch, cur, (size_t)t->nmode);
        scratch[lead]--;
        const int prev_idx = vib_table_find(t, scratch);
        if (prev_idx < 0)
            return -1;
        double val = d_f[lead] * t->ov[prev_idx];
        for (int l = 0; l < t->nmode; l++) {
            if (scratch[l] == 0)
                continue;
            const double c_kl = c_f[(size_t)lead * t->nmode + l];
            if (c_kl == 0.0)
                continue;
            const int vl = scratch[l];
            scratch[l]--;
            const int pp_idx = vib_table_find(t, scratch);
            scratch[l]++;
            if (pp_idx >= 0)
                val += c_kl * sqrt((double)vl) * t->ov[pp_idx];
        }
        val /= sqrt((double)cur[lead]);
        return (vib_table_insert(t, cur, val, ev) >= 0) ? 0 : -1;
    }
    if (max_exc > 0 && n_exc >= max_exc)
        return 0;
    for (int m = start_mode; m < t->nmode; m++) {
        for (int q = 1; q <= q_rem; q++) {
            cur[m] = (uint8_t)q;
            if (vib_enum_level(t, w_final, c_f, d_f, max_exc, q_rem - q, m + 1, n_exc + 1, cur, scratch) != 0)
                return -1;
        }
        cur[m] = 0;
    }
    return 0;
}

static int vib_count_states(int nmode, int max_q, int max_exc) {
    int total = 1;
    int q_lim = max_q;
    /* Upper bound via dynamic programming over (mode, quanta, exc). */
    const int e_lim = (max_exc > 0 && max_exc < nmode) ? max_exc : nmode;
    const gdft_mark mk = gdft_arena_mark();
    int64_t *dp = gdft_take_zeros((size_t)(q_lim + 1) * (e_lim + 1) * sizeof(int64_t));
    int64_t *ndp = gdft_take_zeros((size_t)(q_lim + 1) * (e_lim + 1) * sizeof(int64_t));
    if (!dp || !ndp) {
        gdft_arena_free(mk);
        return _VIB_MAX_STATES;
    }
    dp[0] = 1;
    for (int m = 0; m < nmode; m++) {
        memcpy(ndp, dp, (size_t)(q_lim + 1) * (e_lim + 1) * sizeof(int64_t));
        for (int q = 0; q <= q_lim; q++) {
            for (int e = 0; e < e_lim; e++) {
                const int64_t ways = dp[q * (e_lim + 1) + e];
                if (ways == 0)
                    continue;
                for (int add = 1; q + add <= q_lim; add++) {
                    int64_t *dst = &ndp[(q + add) * (e_lim + 1) + (e + 1)];
                    *dst += ways;
                    if (*dst > _VIB_MAX_STATES)
                        *dst = _VIB_MAX_STATES;
                }
            }
        }
        memcpy(dp, ndp, (size_t)(q_lim + 1) * (e_lim + 1) * sizeof(int64_t));
    }
    int64_t sum = 0;
    for (int q = 0; q <= q_lim; q++)
        for (int e = 0; e <= e_lim; e++)
            sum += dp[q * (e_lim + 1) + e];
    gdft_arena_free(mk);
    total = (sum > _VIB_MAX_STATES) ? _VIB_MAX_STATES : (int)sum;
    return total;
}

static int vib_build_table(const gdft_vib_spec_cfg *cfg, int extra_q, vib_table *t, double *fc_00_out) {
    const int nmode = cfg->nmode;
    const int q_build = cfg->max_quanta + extra_q;
    const int max_exc = cfg->max_exc;
    const int est = vib_count_states(nmode, q_build, max_exc > 0 ? max_exc + extra_q : 0);
    int hcap = 64;
    while (hcap < 2 * est)
        hcap <<= 1;
    t->nmode = nmode;
    t->nstates = 0;
    t->cap = est;
    t->hcap = hcap;
    t->occ = gdft_take((size_t)est * nmode * sizeof(uint8_t));
    t->ov = gdft_take((size_t)est * sizeof(double));
    t->evib = gdft_take((size_t)est * sizeof(double));
    t->htab = gdft_take_zeros((size_t)hcap * sizeof(int));
    double *c_f = gdft_take((size_t)nmode * nmode * sizeof(double));
    double *d_f = gdft_take((size_t)nmode * sizeof(double));
    uint8_t *cur = gdft_take_zeros((size_t)nmode * sizeof(uint8_t));
    uint8_t *scr = gdft_take_zeros((size_t)nmode * sizeof(uint8_t));
    if (!t->occ || !t->ov || !t->evib || !t->htab || !c_f || !d_f || !cur || !scr)
        return -1;
    double ov_00 = 0.0;
    if (vib_sharp_rosenstock(nmode, cfg->w_init, cfg->w_final, cfg->j_dusch, cfg->k_shift, c_f, d_f, &ov_00) != 0)
        return -1;
    *fc_00_out = ov_00 * ov_00;
    if (vib_table_insert(t, cur, ov_00, 0.0) < 0)
        return -1;
    for (int q = 1; q <= q_build; q++) {
        const int exc_lim = (max_exc > 0) ? (q <= cfg->max_quanta ? max_exc : max_exc + extra_q) : 0;
        if (vib_enum_level(t, cfg->w_final, c_f, d_f, exc_lim, q, 0, 0, cur, scr) != 0)
            return -1;
    }
    return 0;
}

static inline double vib_lineshape(double de, double broaden, int kind) {
    if (kind == GDFT_VIB_LORENTZ)
        return (broaden / _VIB_PI) / (de * de + broaden * broaden);
    const double z = de / broaden;
    return exp(-0.5 * z * z) / (_VIB_SQRT2PI * broaden);
}

int gdft_vib_spec_run(const gdft_vib_spec_cfg *cfg, gdft_vib_spec_res *out) {
    if (!cfg || !out || cfg->nmode <= 0 || cfg->max_quanta < 0 || cfg->max_quanta > 200
        || !cfg->w_init || !cfg->w_final || !cfg->j_dusch || !cfg->k_shift)
        return -1;
    if (cfg->ngrid > 0 && (!cfg->omega_grid || cfg->broaden <= 0.0))
        return -1;
    GDFT_SPAN_STAGE(sp, "prop", "vib_spec");
    memset(out, 0, sizeof(*out));
    const gdft_mark mk = gdft_arena_mark();
    const int need_ht = (cfg->mu_deriv != NULL) ? 1 : 0;
    vib_table tbl = { 0 };
    double fc_00 = 0.0;
    if (vib_build_table(cfg, need_ht, &tbl, &fc_00) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    const double mu0_def[3] = { 1.0, 0.0, 0.0 };
    const double *mu0 = cfg->mu_0 ? cfg->mu_0 : mu0_def;
    const int nmode = cfg->nmode;
    uint8_t *scr = gdft_take((size_t)nmode * sizeof(uint8_t));
    double *se = gdft_take((size_t)tbl.nstates * sizeof(double));
    double *sfc = gdft_take((size_t)tbl.nstates * sizeof(double));
    double *sint = gdft_take((size_t)tbl.nstates * sizeof(double));
    if (!scr || !se || !sfc || !sint) {
        gdft_arena_free(mk);
        return -1;
    }
    int n_keep = 0;
    double fc_sum = 0.0;
    for (int s = 0; s < tbl.nstates; s++) {
        const uint8_t *v = tbl.occ + (size_t)s * nmode;
        int qtot = 0;
        for (int k = 0; k < nmode; k++)
            qtot += v[k];
        if (qtot > cfg->max_quanta)
            continue;
        const double ov = tbl.ov[s];
        const double fc = ov * ov;
        fc_sum += fc;
        double mvec[3] = { mu0[0] * ov, mu0[1] * ov, mu0[2] * ov };
        if (need_ht) {
            memcpy(scr, v, (size_t)nmode);
            for (int k = 0; k < nmode; k++) {
                double q_ov = 0.0;
                if (scr[k] > 0) {
                    scr[k]--;
                    const int im = vib_table_find(&tbl, scr);
                    scr[k]++;
                    if (im >= 0)
                        q_ov += sqrt((double)scr[k]) * tbl.ov[im];
                }
                scr[k]++;
                const int ip = vib_table_find(&tbl, scr);
                scr[k]--;
                if (ip >= 0)
                    q_ov += sqrt((double)(scr[k] + 1)) * tbl.ov[ip];
                const double fac = q_ov / sqrt(2.0 * cfg->w_final[k]);
                const double *dm = cfg->mu_deriv + (size_t)k * 3;
                mvec[0] += dm[0] * fac;
                mvec[1] += dm[1] * fac;
                mvec[2] += dm[2] * fac;
            }
        }
        const double inten = mvec[0] * mvec[0] + mvec[1] * mvec[1] + mvec[2] * mvec[2];
        if (fc >= cfg->fc_cutoff || inten >= cfg->fc_cutoff) {
            se[n_keep] = cfg->emission ? (cfg->de_00 - tbl.evib[s]) : (cfg->de_00 + tbl.evib[s]);
            sfc[n_keep] = fc;
            sint[n_keep] = inten;
            n_keep++;
        }
    }
    out->nstates = n_keep;
    out->ngrid = cfg->ngrid;
    out->fc_00 = fc_00;
    out->fc_sum = fc_sum;
    if (n_keep > 0) {
        out->stick_e = malloc((size_t)n_keep * sizeof(double));
        out->stick_fc = malloc((size_t)n_keep * sizeof(double));
        out->stick_int = malloc((size_t)n_keep * sizeof(double));
        if (!out->stick_e || !out->stick_fc || !out->stick_int) {
            gdft_vib_spec_res_free(out);
            gdft_arena_free(mk);
            return -1;
        }
        memcpy(out->stick_e, se, (size_t)n_keep * sizeof(double));
        memcpy(out->stick_fc, sfc, (size_t)n_keep * sizeof(double));
        memcpy(out->stick_int, sint, (size_t)n_keep * sizeof(double));
    }
    if (cfg->ngrid > 0) {
        out->spec = calloc((size_t)cfg->ngrid, sizeof(double));
        if (!out->spec) {
            gdft_vib_spec_res_free(out);
            gdft_arena_free(mk);
            return -1;
        }
        for (int g = 0; g < cfg->ngrid; g++) {
            const double wg = cfg->omega_grid[g];
            double acc = 0.0;
            for (int s = 0; s < n_keep; s++)
                acc += sint[s] * vib_lineshape(wg - se[s], cfg->broaden, cfg->lineshape);
            out->spec[g] = acc;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_vib_isc_rate(const gdft_vib_spec_cfg *cfg, double h_so_ha, double *rate_s_inv) {
    if (!cfg || !rate_s_inv || cfg->nmode <= 0 || cfg->broaden <= 0.0
        || !cfg->w_init || !cfg->w_final || !cfg->j_dusch || !cfg->k_shift)
        return -1;
    GDFT_SPAN_STAGE(sp, "prop", "vib_isc");
    const gdft_mark mk = gdft_arena_mark();
    vib_table tbl = { 0 };
    double fc_00 = 0.0;
    if (vib_build_table(cfg, 0, &tbl, &fc_00) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    double dos = 0.0;
    for (int s = 0; s < tbl.nstates; s++) {
        const double fc = tbl.ov[s] * tbl.ov[s];
        dos += fc * vib_lineshape(cfg->de_00 - tbl.evib[s], cfg->broaden, cfg->lineshape);
    }
    *rate_s_inv = _VIB_AU_TO_S_INV * _VIB_TWO_PI * (h_so_ha * h_so_ha) * dos;
    gdft_arena_free(mk);
    return 0;
}

int gdft_vib_ic_rate(const gdft_vib_spec_cfg *cfg, const double *nac_mode, double *rate_s_inv) {
    if (!cfg || !nac_mode || !rate_s_inv || cfg->nmode <= 0 || cfg->broaden <= 0.0
        || !cfg->w_init || !cfg->w_final || !cfg->j_dusch || !cfg->k_shift)
        return -1;
    GDFT_SPAN_STAGE(sp, "prop", "vib_ic");
    const gdft_mark mk = gdft_arena_mark();
    vib_table tbl = { 0 };
    double fc_00 = 0.0;
    if (vib_build_table(cfg, 1, &tbl, &fc_00) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    const int nmode = cfg->nmode;
    uint8_t *scr = gdft_take((size_t)nmode * sizeof(uint8_t));
    if (!scr) {
        gdft_arena_free(mk);
        return -1;
    }
    double sum = 0.0;
    for (int s = 0; s < tbl.nstates; s++) {
        const uint8_t *v = tbl.occ + (size_t)s * nmode;
        int qtot = 0;
        for (int k = 0; k < nmode; k++)
            qtot += v[k];
        if (qtot > cfg->max_quanta)
            continue;
        memcpy(scr, v, (size_t)nmode);
        double v_ic = 0.0;
        for (int k = 0; k < nmode; k++) {
            if (nac_mode[k] == 0.0)
                continue;
            double d_ov = 0.0;
            scr[k]++;
            const int ip = vib_table_find(&tbl, scr);
            scr[k]--;
            if (ip >= 0)
                d_ov += sqrt((double)(scr[k] + 1)) * tbl.ov[ip];
            if (scr[k] > 0) {
                scr[k]--;
                const int im = vib_table_find(&tbl, scr);
                scr[k]++;
                if (im >= 0)
                    d_ov -= sqrt((double)scr[k]) * tbl.ov[im];
            }
            v_ic -= nac_mode[k] * sqrt(0.5 * cfg->w_final[k]) * d_ov;
        }
        sum += (v_ic * v_ic) * vib_lineshape(cfg->de_00 - tbl.evib[s], cfg->broaden, cfg->lineshape);
    }
    *rate_s_inv = _VIB_AU_TO_S_INV * _VIB_TWO_PI * sum;
    gdft_arena_free(mk);
    return 0;
}

/* Franck-Condon / Herzberg-Teller Duschinsky vibronic spectrum from GS & ES modes. */
int gdft_fcht_run(const gdft_blas *bl, int natm, int nmode, const double *masses, const double *xyz_gs,
    const double *xyz_ex, const double *modes_gs, const double *modes_ex, const double *wnum_ex,
    double de_00, int mode_kind, double *hr_fac, double *band_wnum, double *band_int) {
    if (!bl || !masses || !xyz_gs || !xyz_ex || !modes_gs || !modes_ex || !wnum_ex
        || !hr_fac || !band_wnum || !band_int || nmode <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *jmat = gdft_take((size_t)nmode * nmode * sizeof(double));
    double *kvec = gdft_take((size_t)nmode * sizeof(double));
    double *w_au = gdft_take((size_t)nmode * sizeof(double));
    double *c_f = gdft_take((size_t)nmode * nmode * sizeof(double));
    double *d_f = gdft_take((size_t)nmode * sizeof(double));
    if (!jmat || !kvec || !w_au || !c_f || !d_f) {
        gdft_arena_free(mark);
        return -1;
    }
    if (gdft_vib_duschinsky(natm, nmode, masses, xyz_gs, xyz_ex, modes_gs, modes_ex, jmat, kvec) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int i = 0; i < nmode; i++) {
        const double wi = fmax(fabs(wnum_ex[i]) / _AU_TO_CM, 1e-6);
        w_au[i] = wi;
        hr_fac[i] = 0.5 * wi * kvec[i] * kvec[i];
    }
    double ov_00 = 0.0;
    if (vib_sharp_rosenstock(nmode, w_au, w_au, jmat, kvec, c_f, d_f, &ov_00) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const double fc_00 = ov_00 * ov_00;
    for (int i = 0; i < nmode; i++) {
        const double ov_1 = d_f[i] * ov_00;
        const double fc_1 = ov_1 * ov_1;
        const double ht_1 = (mode_kind >= 2) ? (fc_00 / (2.0 * w_au[i])) : 0.0;
        band_wnum[i] = de_00 * _AU_TO_CM + wnum_ex[i];
        band_int[i] = (mode_kind == 3) ? ht_1 : (fc_1 + ht_1);
    }
    gdft_arena_free(mark);
    return 0;
}

/* Nonadiabatic derivative coupling vector between electronic states state_i and state_j. */
int gdft_nac_run(const gdft_job *job, int state_i, int state_j, double *nac_vec, double *de_ij) {
    if (!job || state_i < 0 || state_j < 0 || state_i >= state_j)
        return -1;
    return gdft_td_nacv(job, state_i, state_j, !job->root_tda, nac_vec, de_ij);
}

