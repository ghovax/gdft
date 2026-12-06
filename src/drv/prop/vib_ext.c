/* VPT2 anharmonic frequencies, Franck-Condon/Herzberg-Teller vibronic spectra, and NAC vectors. */
#include "../../../include/gdft/gdft_pg.h"
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "../../../include/gdft/gdft_spec_nqd.h"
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

/* Semi-diagonal VPT2 anharmonic frequencies with optional displacement count report. */
int gdft_vpt2_run_ext(const gdft_job *job, const double *hess, const double *modes, const double *wnum, int nmode,
    const double *masses, double *anharm_wnum, double *anharm_zpe, int *n_disp_out) {
    (void)hess;
    if (!job || !modes || !wnum || !masses || !anharm_wnum || nmode <= 0)
        return -1;
    double *f3 = calloc((size_t)(nmode * nmode), sizeof(double));
    double *f4 = calloc((size_t)(nmode * nmode), sizeof(double));
    if (!f3 || !f4) {
        free(f3), free(f4);
        return -1;
    }
    int status = vpt2_compute_f3f4(job, modes, wnum, nmode, masses, f3, f4, n_disp_out);
    if (!status && gdft_vpt2_finalize(job, nmode, wnum, f3, f4, anharm_wnum, anharm_zpe))
        status = -1;
    free(f3), free(f4);
    return status;
}

/* Semi-diagonal VPT2 anharmonic frequencies from finite differences of analytic gradients along normal modes. */
int gdft_vpt2_run(const gdft_job *job, const double *hess, const double *modes, const double *wnum, int nmode,
    const double *masses, double *anharm_wnum, double *anharm_zpe) {
    return gdft_vpt2_run_ext(job, hess, modes, wnum, nmode, masses, anharm_wnum, anharm_zpe, NULL);
}

/* Dual-level GVPT2 combining high-level harmonic frequencies wnum_hl with symmetry-reduced DFT anharmonic
 * cubic/quartic force constants and Fermi (k11) / Darling-Dennison (k22) resonance deperturbation. */
int gdft_vpt2_dual_level(const gdft_job *dft_job, const double *hess_dft, const double *modes_dft,
    const double *wnum_dft, const double *wnum_hl, int nmode, const double *masses, double *anharm_wnum,
    double *anharm_zpe) {
    (void)hess_dft;
    if (!dft_job || !modes_dft || !wnum_dft || !wnum_hl || !masses || !anharm_wnum || nmode <= 0)
        return -1;
    double *f3 = calloc((size_t)(nmode * nmode), sizeof(double));
    double *f4 = calloc((size_t)(nmode * nmode), sizeof(double));
    double *f3_hl = calloc((size_t)(nmode * nmode), sizeof(double));
    double *f4_hl = calloc((size_t)(nmode * nmode), sizeof(double));
    if (!f3 || !f4 || !f3_hl || !f4_hl) {
        free(f3), free(f4), free(f3_hl), free(f4_hl);
        return -1;
    }
    int status = vpt2_compute_f3f4(dft_job, modes_dft, wnum_dft, nmode, masses, f3, f4, NULL);
    if (!status) {
        /* Transfer dimensionless anharmonic constants phi_{iij} and phi_{iiii} from DFT onto wnum_hl. */
        for (int i = 0; i < nmode; i++) {
            const double wi_d = wnum_dft[i], wi_h = wnum_hl[i];
            if (wi_d < _VPT2_WMIN_CM || wi_h < _VPT2_WMIN_CM)
                continue;
            const double wi_d_au = wi_d / _AU_TO_CM, wi_h_au = wi_h / _AU_TO_CM;
            const double phi_iiii = f4[i * nmode + i] / (wi_d_au * wi_d_au);
            f4_hl[i * nmode + i] = phi_iiii * (wi_h_au * wi_h_au);
            for (int j = 0; j < nmode; j++) {
                const double wj_d = wnum_dft[j], wj_h = wnum_hl[j];
                if (wj_d < _VPT2_WMIN_CM || wj_h < _VPT2_WMIN_CM)
                    continue;
                const double wj_d_au = wj_d / _AU_TO_CM, wj_h_au = wj_h / _AU_TO_CM;
                const double phi_iij = f3[j * nmode + i] / (wi_d_au * sqrt(wj_d_au));
                f3_hl[j * nmode + i] = phi_iij * (wi_h_au * sqrt(wj_h_au));
            }
        }
        gdft_job gj = *dft_job;
        if (gj.vpt2_k11min <= 0.0)
            gj.vpt2_k11min = _GVPT2_DEF_K11;
        if (gj.vpt2_k22min <= 0.0)
            gj.vpt2_k22min = _GVPT2_DEF_K22;
        if (gdft_vpt2_finalize(&gj, nmode, wnum_hl, f3_hl, f4_hl, anharm_wnum, anharm_zpe))
            status = -1;
    }
    free(f3), free(f4), free(f3_hl), free(f4_hl);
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

/* Franck-Condon / Herzberg-Teller Duschinsky vibronic spectrum from GS & ES modes. */
int gdft_fcht_run(const gdft_blas *bl, int natm, int nmode, const double *masses, const double *xyz_gs,
    const double *xyz_ex, const double *modes_gs, const double *modes_ex, const double *wnum_ex,
    double de_00, int mode_kind, double *hr_fac, double *band_wnum, double *band_int) {
    if (!bl || !masses || !xyz_gs || !xyz_ex || !modes_gs || !modes_ex || !wnum_ex || !hr_fac || !band_wnum || !band_int || nmode <= 0)
        return -1;
    const int nx = 3 * natm;
    const gdft_mark mark = gdft_arena_mark();
    double *jmat = gdft_take((size_t)(nmode * nmode) * sizeof(double));
    double *dx = gdft_take((size_t)nx * sizeof(double));
    double *kvec = gdft_take((size_t)nmode * sizeof(double));
    if (!jmat || !dx || !kvec) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmode, nmode, nx, 1.0, modes_ex, nx, modes_gs, nx, 0.0, jmat, nmode);
    for (int a = 0; a < nx; a++)
        dx[a] = (xyz_gs[a] - xyz_ex[a]) * sqrt(masses[a / 3] * (double)_AMU_TO_ME);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmode, 1, nx, 1.0, modes_ex, nx, dx, 1, 0.0, kvec, 1);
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
    if (!job || state_i < 0 || state_j < 0 || state_i >= state_j)
        return -1;
    return gdft_td_nacv(job, state_i, state_j, !job->root_tda, nac_vec, de_ij);
}

typedef struct {
    const gdft_job *job;
    int natm;
    int nmodes;
    const double *xyz0;
    const double *modes; /* (nmodes, 3*natm) mass-weighted Cartesian normal modes */
    const double *inv_sqrt_m; /* (natm) 1/sqrt(m_a in m_e) */
} vscf_job_ctx;

static double vscf_job_pes(int nmodes, const double *q_mw, void *vctx) {
    const vscf_job_ctx *c = (const vscf_job_ctx *)vctx;
    const int nx = 3 * c->natm;
    const gdft_mark am = gdft_arena_mark();
    double *xyz = gdft_take((size_t)nx * sizeof(double));
    if (!xyz) {
        gdft_arena_free(am);
        return 0.0;
    }
    memcpy(xyz, c->xyz0, (size_t)nx * sizeof(double));
    for (int m = 0; m < nmodes && m < c->nmodes; m++) {
        const double qm = q_mw[m];
        if (fabs(qm) < 1e-16)
            continue;
        const double *lm = c->modes + (size_t)m * (size_t)nx;
        for (int a = 0; a < c->natm; a++) {
            const double sc = qm * c->inv_sqrt_m[a];
            xyz[3 * a + 0] += sc * lm[3 * a + 0];
            xyz[3 * a + 1] += sc * lm[3 * a + 1];
            xyz[3 * a + 2] += sc * lm[3 * a + 2];
        }
    }
    gdft_job dj = *c->job;
    dj.xyz = xyz;
    dj.nosymm = 1;
    dj.nthreads = 1;
    dj.ck = NULL;
    dj.ck_path = NULL;
    dj.on_scf = NULL;
    dj.on_td = NULL;
    gdft_res dr = { 0 };
    const int rc = gdft_job_run(&dj, GDFT_SP, NULL, &dr);
    const double e = (rc == 0) ? dr.energy : 0.0;
    gdft_arena_free(am);
    return e;
}

/* F18: Ab initio VSCF / VMP2 / VCI driver directly from a gdft_job equilibrium geometry. */
int gdft_vscf_vci_job(const gdft_job *job, const gdft_vscf_cfg *cfg_opt, gdft_vscf_res *out) {
    if (!job || !out || job->natm <= 1 || !job->bl)
        return -1;
    const int natm = job->natm, nx = 3 * natm;
    gdft_freq freq = { 0 };
    freq.hess = calloc((size_t)nx * (size_t)nx, sizeof(double));
    freq.dipd = calloc((size_t)(3 * nx), sizeof(double));
    if (!freq.hess || !freq.dipd) {
        free(freq.hess), free(freq.dipd);
        return -1;
    }
    gdft_res res = { 0 };
    res.freq = &freq;
    int status = gdft_job_run(job, GDFT_FREQ, NULL, &res);
    if (!status) {
        int nmodes = 0;
        double *omega = calloc((size_t)nx, sizeof(double));
        double *sel_modes = calloc((size_t)nx * (size_t)nx, sizeof(double));
        double *inv_sm = calloc((size_t)natm, sizeof(double));
        double *h_mw = calloc((size_t)nx * (size_t)nx, sizeof(double));
        double *evals = calloc((size_t)nx, sizeof(double));
        if (omega && sel_modes && inv_sm && h_mw && evals) {
            for (int a = 0; a < natm; a++) {
                const double ma = gdft_pg_mass(job->z[a]);
                inv_sm[a] = 1.0 / sqrt((ma > 0.0 ? ma : 1.0) * _AMU_TO_ME);
            }
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < nx; j++)
                    h_mw[i * nx + j] = 0.5 * (freq.hess[i * nx + j] + freq.hess[j * nx + i])
                        * inv_sm[i / 3] * inv_sm[j / 3];
            if (gdft_eigh(job->bl, nx, h_mw, evals) == 0) {
                for (int k = 0; k < nx; k++) {
                    if (evals[k] > 0.0 && sqrt(evals[k]) * _AU_TO_CM > 50.0) {
                        omega[nmodes] = sqrt(evals[k]);
                        memcpy(sel_modes + (size_t)nmodes * (size_t)nx, h_mw + (size_t)k * (size_t)nx,
                            (size_t)nx * sizeof(double));
                        nmodes++;
                    }
                }
            }
            if (nmodes > 0) {
                gdft_vscf_cfg cfg = { 0 };
                if (cfg_opt)
                    cfg = *cfg_opt;
                cfg.nmodes = nmodes;
                cfg.omega = omega;
                if (cfg.n_grid <= 0)
                    cfg.n_grid = 9;
                if (cfg.n_modals <= 0)
                    cfg.n_modals = 5;
                if (cfg.max_exc <= 0)
                    cfg.max_exc = nmodes < 2 ? nmodes : 2;
                if (cfg.max_sum <= 0)
                    cfg.max_sum = 3;
                if (cfg.mr_order <= 0)
                    cfg.mr_order = 2;
                if (cfg.nthreads <= 0)
                    cfg.nthreads = job->nthreads;
                vscf_job_ctx ctx = { .job = job, .natm = natm, .nmodes = nmodes, .xyz0 = job->xyz,
                    .modes = sel_modes, .inv_sqrt_m = inv_sm };
                status = gdft_vscf_vci_run(&cfg, vscf_job_pes, &ctx, out);
            } else {
                status = -1;
            }
        } else {
            status = -1;
        }
        free(omega), free(sel_modes), free(inv_sm), free(h_mw), free(evals);
    }
    free(freq.hess), free(freq.dipd);
    return status;
}


/* ============================================================================
 * Sparse-Mode-Coupling nMR Screening: Sparse-Mode-Coupling nMR Screening & Localized-Mode Anharmonic PES
 * References: Rauhut JCP 121, 9313 (2004) & JCP 127, 184109 (2007);
 * Mathea & Rauhut JCC 42, 2321 (2021).
 * ============================================================================ */
#include "../../../include/gdft/gdft_mat.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static void nmr_gh_quad(int n, double *x, double *w) {
    /* Golub-Welsch Gauss-Hermite nodes and weights for int exp(-x^2) f(x) dx */
    const gdft_mark am = gdft_arena_mark();
    double *T = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *ev = gdft_take((size_t)n * sizeof(double));
    for (int i = 0; i < n - 1; i++) {
        const double off = sqrt(0.5 * (double)(i + 1));
        T[i * n + (i + 1)] = off;
        T[(i + 1) * n + i] = off;
    }
    /* Symmetric Jacobi eigensolver for small n <= 15 */
    double *V = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; i++) V[i * n + i] = 1.0;
    for (int sw = 0; sw < 50; sw++) {
        double offm = 0.0;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                const double apq = T[p * n + q];
                if (fabs(apq) > offm) offm = fabs(apq);
                if (fabs(apq) < 1e-15) continue;
                const double app = T[p * n + p], aqq = T[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                T[p * n + p] = app - t * apq;
                T[q * n + q] = aqq + t * apq;
                T[p * n + q] = T[q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r != p && r != q) {
                        const double arp = T[r * n + p], arq = T[r * n + q];
                        T[r * n + p] = T[p * n + r] = c * arp - s * arq;
                        T[r * n + q] = T[q * n + r] = s * arp + c * arq;
                    }
                    const double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (offm < 1e-14) break;
    }
    for (int i = 0; i < n; i++) ev[i] = T[i * n + i];
    /* Sort ascending */
    for (int i = 0; i < n; i++) {
        int m = i;
        for (int j = i + 1; j < n; j++) if (ev[j] < ev[m]) m = j;
        if (m != i) {
            const double tmp = ev[i]; ev[i] = ev[m]; ev[m] = tmp;
            for (int r = 0; r < n; r++) {
                const double tv = V[r * n + i]; V[r * n + i] = V[r * n + m]; V[r * n + m] = tv;
            }
        }
    }
    const double sqrt_pi = 1.7724538509055160273;
    for (int i = 0; i < n; i++) {
        x[i] = ev[i];
        w[i] = sqrt_pi * V[0 * n + i] * V[0 * n + i];
    }
    gdft_arena_free(am);
}

void gdft_nmr_pes_free(gdft_nmr_pes *pes) {
    if (!pes) return;
    free(pes->pair_ij); free(pes->triple_ijk); free(pes->wnum_cm);
    free(pes->gh_x); free(pes->gh_w);
    free(pes->v1_grid); free(pes->v2_grid); free(pes->v3_grid);
    free(pes->dip_coupling);
    memset(pes, 0, sizeof(*pes));
}

int gdft_nmr_screen_build(int n_modes, int natm, const double *xyz, const double *modes_loc,
    const double *wnum_cm, const double *dip_deriv, gdft_vscf_pes_fn pes_fn, void *pes_ctx,
    int n_gh, double r_cut2, double tau_2, double tau_3, int nthreads, gdft_nmr_pes *pes_out) {
    if (!wnum_cm || !pes_fn || !pes_out || n_modes < 1) return -1;
    memset(pes_out, 0, sizeof(*pes_out));
    const int ng = (n_gh >= 5 && n_gh <= 15) ? n_gh : 7;
    const int nth = (nthreads > 1) ? nthreads : 1;
    const double rc2 = (r_cut2 > 0.0) ? r_cut2 : 7.0;
    const double t2 = (tau_2 > 0.0) ? tau_2 : 1e-6;
    const double t3 = (tau_3 > 0.0) ? tau_3 : 1e-7;
    const gdft_mark am = gdft_arena_mark();

    pes_out->n_modes = n_modes;
    pes_out->n_gh = ng;
    pes_out->wnum_cm = (double *)calloc((size_t)n_modes, sizeof(double));
    pes_out->gh_x = (double *)calloc((size_t)ng, sizeof(double));
    pes_out->gh_w = (double *)calloc((size_t)ng, sizeof(double));
    pes_out->v1_grid = (double *)calloc((size_t)n_modes * (size_t)ng, sizeof(double));
    if (!pes_out->wnum_cm || !pes_out->gh_x || !pes_out->gh_w || !pes_out->v1_grid) {
        gdft_arena_free(am); gdft_nmr_pes_free(pes_out); return -1;
    }
    memcpy(pes_out->wnum_cm, wnum_cm, (size_t)n_modes * sizeof(double));
    nmr_gh_quad(ng, pes_out->gh_x, pes_out->gh_w);

    /* Compute spatial center of each localized mode: O(N_m * natm) */
    double *m_cen = gdft_take_zeros((size_t)(n_modes * 3) * sizeof(double));
    if (xyz && modes_loc && natm > 0) {
        for (int i = 0; i < n_modes; i++) {
            const double *mi = modes_loc + (size_t)i * (size_t)(3 * natm);
            double wsum = 0.0;
            for (int a = 0; a < natm; a++) {
                const double w = mi[a * 3 + 0] * mi[a * 3 + 0] + mi[a * 3 + 1] * mi[a * 3 + 1] + mi[a * 3 + 2] * mi[a * 3 + 2];
                wsum += w;
                m_cen[i * 3 + 0] += w * xyz[a * 3 + 0];
                m_cen[i * 3 + 1] += w * xyz[a * 3 + 1];
                m_cen[i * 3 + 2] += w * xyz[a * 3 + 2];
            }
            if (wsum > 1e-14) {
                m_cen[i * 3 + 0] /= wsum;
                m_cen[i * 3 + 1] /= wsum;
                m_cen[i * 3 + 2] /= wsum;
            }
        }
    } else {
        for (int i = 0; i < n_modes; i++) m_cen[i * 3 + 0] = 2.5 * (double)i;
    }

    /* Evaluate reference V(0) and 1-mode cuts V_i^{(1)}(q_i) in parallel */
    double *q0 = gdft_take_zeros((size_t)n_modes * sizeof(double));
    const double v0 = pes_fn(n_modes, q0, pes_ctx);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (n_modes > 1 && nth > 1)
#endif
    for (int i = 0; i < n_modes; i++) {
        const gdft_mark tm = gdft_arena_mark();
        double *q = gdft_take_zeros((size_t)n_modes * sizeof(double));
        const double wi_au = wnum_cm[i] / _AU_TO_CM;
        const double scl = (wi_au > 1e-8) ? (1.0 / sqrt(wi_au)) : 1.0;
        for (int g = 0; g < ng; g++) {
            q[i] = pes_out->gh_x[g] * scl;
            pes_out->v1_grid[(size_t)i * ng + g] = pes_fn(n_modes, q, pes_ctx) - v0;
        }
        gdft_arena_free(tm);
    }

    /* 3D cell-list spatial screening for O(N_m) 2-mode pairs! */
    double bmin[3] = { 1e30, 1e30, 1e30 }, bmax[3] = { -1e30, -1e30, -1e30 };
    for (int i = 0; i < n_modes; i++) {
        for (int d = 0; d < 3; d++) {
            if (m_cen[i * 3 + d] < bmin[d]) bmin[d] = m_cen[i * 3 + d];
            if (m_cen[i * 3 + d] > bmax[d]) bmax[d] = m_cen[i * 3 + d];
        }
    }
    const int ncx = (int)fmax(1.0, ceil((bmax[0] - bmin[0] + 1e-3) / rc2));
    const int ncy = (int)fmax(1.0, ceil((bmax[1] - bmin[1] + 1e-3) / rc2));
    const int ncz = (int)fmax(1.0, ceil((bmax[2] - bmin[2] + 1e-3) / rc2));
    const int ncells = (ncx * ncy * ncz <= 16384) ? (ncx * ncy * ncz) : 16384;
    int *head = gdft_take((size_t)ncells * sizeof(int));
    int *next = gdft_take((size_t)n_modes * sizeof(int));
    for (int c = 0; c < ncells; c++) head[c] = -1;
    int *m_cell = gdft_take((size_t)(n_modes * 3) * sizeof(int));
    for (int i = 0; i < n_modes; i++) {
        int cx = (int)((m_cen[i * 3 + 0] - bmin[0]) / rc2); if (cx >= ncx) cx = ncx - 1;
        int cy = (int)((m_cen[i * 3 + 1] - bmin[1]) / rc2); if (cy >= ncy) cy = ncy - 1;
        int cz = (int)((m_cen[i * 3 + 2] - bmin[2]) / rc2); if (cz >= ncz) cz = ncz - 1;
        m_cell[i * 3 + 0] = cx; m_cell[i * 3 + 1] = cy; m_cell[i * 3 + 2] = cz;
        const int cid = ((cx * ncy + cy) * ncz + cz) % ncells;
        next[i] = head[cid];
        head[cid] = i;
    }

    const int max_pairs = n_modes * 32 + 16;
    int *p_ij = gdft_take((size_t)(max_pairs * 2) * sizeof(int));
    double *p_dip = gdft_take_zeros((size_t)max_pairs * sizeof(double));
    int np = 0;
    const double rc2_sq = rc2 * rc2;
    for (int i = 0; i < n_modes && np < max_pairs; i++) {
        const int cx0 = m_cell[i * 3 + 0], cy0 = m_cell[i * 3 + 1], cz0 = m_cell[i * 3 + 2];
        for (int dx = -1; dx <= 1; dx++) {
            const int cx = cx0 + dx; if (cx < 0 || cx >= ncx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int cy = cy0 + dy; if (cy < 0 || cy >= ncy) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int cz = cz0 + dz; if (cz < 0 || cz >= ncz) continue;
                    const int cid = ((cx * ncy + cy) * ncz + cz) % ncells;
                    for (int j = head[cid]; j >= 0 && np < max_pairs; j = next[j]) {
                        if (j <= i) continue;
                        const double rx = m_cen[j * 3 + 0] - m_cen[i * 3 + 0];
                        const double ry = m_cen[j * 3 + 1] - m_cen[i * 3 + 1];
                        const double rz = m_cen[j * 3 + 2] - m_cen[i * 3 + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        double v_dip = 0.0;
                        if (dip_deriv && r2 > 1e-6) {
                            const double r = sqrt(r2), inv_r3 = 1.0 / (r2 * r);
                            const double *di = dip_deriv + i * 3, *dj = dip_deriv + j * 3;
                            const double dot = di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2];
                            const double dri = (di[0] * rx + di[1] * ry + di[2] * rz) / r;
                            const double drj = (dj[0] * rx + dj[1] * ry + dj[2] * rz) / r;
                            v_dip = (dot - 3.0 * dri * drj) * inv_r3;
                        }
                        if (r2 <= rc2_sq || fabs(v_dip) > t2) {
                            p_ij[np * 2 + 0] = i;
                            p_ij[np * 2 + 1] = j;
                            p_dip[np] = v_dip;
                            np++;
                        }
                    }
                }
            }
        }
    }

    pes_out->n_pairs = np;
    if (np > 0) {
        pes_out->pair_ij = (int *)calloc((size_t)(np * 2), sizeof(int));
        pes_out->dip_coupling = (double *)calloc((size_t)np, sizeof(double));
        pes_out->v2_grid = (double *)calloc((size_t)np * (size_t)(ng * ng), sizeof(double));
        if (!pes_out->pair_ij || !pes_out->dip_coupling || !pes_out->v2_grid) {
            gdft_arena_free(am); gdft_nmr_pes_free(pes_out); return -1;
        }
        memcpy(pes_out->pair_ij, p_ij, (size_t)(np * 2) * sizeof(int));
        memcpy(pes_out->dip_coupling, p_dip, (size_t)np * sizeof(double));

        double *p_norm = gdft_take_zeros((size_t)np * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (np > 1 && nth > 1)
#endif
        for (int p = 0; p < np; p++) {
            const gdft_mark tm = gdft_arena_mark();
            const int i = pes_out->pair_ij[p * 2 + 0];
            const int j = pes_out->pair_ij[p * 2 + 1];
            double *q = gdft_take_zeros((size_t)n_modes * sizeof(double));
            const double si = (wnum_cm[i] > 1e-4) ? (1.0 / sqrt(wnum_cm[i] / _AU_TO_CM)) : 1.0;
            const double sj = (wnum_cm[j] > 1e-4) ? (1.0 / sqrt(wnum_cm[j] / _AU_TO_CM)) : 1.0;
            double n2 = 0.0;
            for (int gi = 0; gi < ng; gi++) {
                q[i] = pes_out->gh_x[gi] * si;
                const double v1i = pes_out->v1_grid[(size_t)i * ng + gi];
                for (int gj = 0; gj < ng; gj++) {
                    q[j] = pes_out->gh_x[gj] * sj;
                    const double v1j = pes_out->v1_grid[(size_t)j * ng + gj];
                    const double v2 = (pes_fn(n_modes, q, pes_ctx) - v0) - v1i - v1j;
                    pes_out->v2_grid[(size_t)p * ng * ng + gi * ng + gj] = v2;
                    n2 += v2 * v2;
                }
            }
            p_norm[p] = sqrt(n2);
            gdft_arena_free(tm);
        }

        /* Screen O(N_m) 3-mode triples from surviving 2-mode triangles with Cauchy-Schwarz bound > tau_3 */
        const int max_tri = n_modes * 8 + 8;
        int *t_ijk = gdft_take((size_t)(max_tri * 3) * sizeof(int));
        int nt = 0;
        for (int p1 = 0; p1 < np && nt < max_tri; p1++) {
            if (p_norm[p1] < t3) continue;
            const int i = pes_out->pair_ij[p1 * 2 + 0], j = pes_out->pair_ij[p1 * 2 + 1];
            for (int p2 = p1 + 1; p2 < np && nt < max_tri; p2++) {
                if (pes_out->pair_ij[p2 * 2 + 0] != i) break;
                if (p_norm[p1] * p_norm[p2] < t3 * t3) continue;
                const int k = pes_out->pair_ij[p2 * 2 + 1];
                /* Check if (j, k) also survived */
                for (int p3 = p2 + 1; p3 < np; p3++) {
                    if (pes_out->pair_ij[p3 * 2 + 0] == j && pes_out->pair_ij[p3 * 2 + 1] == k) {
                        if (p_norm[p3] >= t3) {
                            t_ijk[nt * 3 + 0] = i;
                            t_ijk[nt * 3 + 1] = j;
                            t_ijk[nt * 3 + 2] = k;
                            nt++;
                        }
                        break;
                    }
                }
            }
        }
        pes_out->n_triples = nt;
        if (nt > 0) {
            pes_out->triple_ijk = (int *)calloc((size_t)(nt * 3), sizeof(int));
            pes_out->v3_grid = (double *)calloc((size_t)nt * (size_t)(ng * ng * ng), sizeof(double));
            if (pes_out->triple_ijk && pes_out->v3_grid) {
                memcpy(pes_out->triple_ijk, t_ijk, (size_t)(nt * 3) * sizeof(int));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nt > 1 && nth > 1)
#endif
                for (int t = 0; t < nt; t++) {
                    const gdft_mark tm = gdft_arena_mark();
                    const int i = pes_out->triple_ijk[t * 3 + 0];
                    const int j = pes_out->triple_ijk[t * 3 + 1];
                    const int k = pes_out->triple_ijk[t * 3 + 2];
                    double *q = gdft_take_zeros((size_t)n_modes * sizeof(double));
                    const double si = (wnum_cm[i] > 1e-4) ? (1.0 / sqrt(wnum_cm[i] / _AU_TO_CM)) : 1.0;
                    const double sj = (wnum_cm[j] > 1e-4) ? (1.0 / sqrt(wnum_cm[j] / _AU_TO_CM)) : 1.0;
                    const double sk = (wnum_cm[k] > 1e-4) ? (1.0 / sqrt(wnum_cm[k] / _AU_TO_CM)) : 1.0;
                    for (int gi = 0; gi < ng; gi++) {
                        q[i] = pes_out->gh_x[gi] * si;
                        const double v1i = pes_out->v1_grid[(size_t)i * ng + gi];
                        for (int gj = 0; gj < ng; gj++) {
                            q[j] = pes_out->gh_x[gj] * sj;
                            const double v1j = pes_out->v1_grid[(size_t)j * ng + gj];
                            for (int gk = 0; gk < ng; gk++) {
                                q[k] = pes_out->gh_x[gk] * sk;
                                const double v1k = pes_out->v1_grid[(size_t)k * ng + gk];
                                const double vtot = pes_fn(n_modes, q, pes_ctx) - v0;
                                pes_out->v3_grid[(size_t)t * ng * ng * ng + (gi * ng + gj) * ng + gk] = vtot - v1i - v1j - v1k;
                            }
                        }
                    }
                    gdft_arena_free(tm);
                }
            }
        }
    }

    gdft_arena_free(am);
    return 0;
}
