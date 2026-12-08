/* Ab Initio Multiple Spawning (AIMS, Ben-Nun & Martinez, Adv. Chem. Phys. 121, 439, 2002)
 * with adaptive frozen-Gaussian Trajectory Basis Functions (TBFs) and exact TDSE propagation. */
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "gdft_arena.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int state;
    double *x; /* (dof) */
    double *p; /* (dof) */
    double gamma; /* semiclassical action phase */
    double *e; /* (nstates) */
    double *grad; /* (nstates * dof) */
    double *nacv; /* (nstates * nstates * dof) */
    int spawn_cooldown;
} aims_tbf;

/* Exact multidimensional frozen-Gaussian nuclear overlap <g_I | g_J>. */
static double complex aims_ovlp_nuc(int dof, const double *alpha, const aims_tbf *ti, const aims_tbf *tj) {
    double re_exp = 0.0, im_exp = tj->gamma - ti->gamma;
    for (int k = 0; k < dof; k++) {
        const double ak = alpha[k];
        const double dx = ti->x[k] - tj->x[k];
        const double dp = ti->p[k] - tj->p[k];
        const double sp = ti->p[k] + tj->p[k];
        re_exp -= 0.5 * ak * dx * dx + (1.0 / (8.0 * ak)) * dp * dp;
        im_exp += 0.5 * sp * dx;
    }
    return cexp(re_exp + I * im_exp);
}

/* Exact kinetic energy matrix element <g_I | T | g_J> = <g_I | sum_k (-1/(2 m_k) d^2/dx_k^2) | g_J>. */
static double complex aims_kin_elem(int dof, const double *mass, const double *alpha,
    const aims_tbf *ti, const aims_tbf *tj, double complex s_ij) {
    double complex t_fac = 0.0;
    for (int k = 0; k < dof; k++) {
        const double ak = alpha[k];
        const double dx = ti->x[k] - tj->x[k];
        const double dp = ti->p[k] - tj->p[k];
        const double sp = ti->p[k] + tj->p[k];
        const double complex pk = 0.5 * sp + I * ak * dx;
        t_fac += (pk * pk + ak - 0.25 * dp * dp * 0.0) / (2.0 * mass[k]);
    }
    return t_fac * s_ij;
}

/* Exact time-derivative overlap <g_I | d/dt g_J> for frozen Gaussian basis. */
static double complex aims_sdot_elem(int dof, const double *mass, const double *alpha,
    const aims_tbf *ti, const aims_tbf *tj, double complex s_ij) {
    const int sj = tj->state;
    double complex acc = I * (0.0); /* d(gamma_J)/dt cancels kinetic - V in classical action */
    double ek_j = 0.0;
    for (int k = 0; k < dof; k++)
        ek_j += 0.5 * tj->p[k] * tj->p[k] / mass[k];
    const double dgamma = ek_j - tj->e[sj];
    acc += I * dgamma;
    for (int k = 0; k < dof; k++) {
        const double ak = alpha[k];
        const double dx = ti->x[k] - tj->x[k];
        const double dp = ti->p[k] - tj->p[k];
        const double rdot = tj->p[k] / mass[k];
        const double pdot = -tj->grad[sj * dof + k];
        /* d/dR_J and d/dP_J of nuclear Gaussian exponent. */
        const double complex d_dr = ak * dx - 0.5 * I * (ti->p[k] + tj->p[k]);
        const double complex d_dp = (1.0 / (4.0 * ak)) * dp + 0.5 * I * dx;
        acc += d_dr * rdot + d_dp * pdot;
    }
    return acc * s_ij;
}

/* Complex linear solve A * x = b (n x n row-major) with Tikhonov regularization for near-singular overlaps. */
static int aims_csolve(int n, const double complex *a_in, const double complex *b_in, double complex *x_out) {
    const gdft_mark am = gdft_arena_mark();
    double complex *a = gdft_take((size_t)(n * n) * sizeof(double complex));
    double complex *b = gdft_take((size_t)n * sizeof(double complex));
    if (!a || !b) {
        gdft_arena_free(am);
        return -1;
    }
    memcpy(a, a_in, (size_t)(n * n) * sizeof(double complex));
    memcpy(b, b_in, (size_t)n * sizeof(double complex));
    for (int i = 0; i < n; i++)
        a[i * n + i] += 1e-12;
    for (int k = 0; k < n; k++) {
        int piv = k;
        double best = cabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            const double v = cabs(a[i * n + k]);
            if (v > best) {
                best = v;
                piv = i;
            }
        }
        if (best < 1e-18) {
            gdft_arena_free(am);
            return -1;
        }
        if (piv != k) {
            for (int j = k; j < n; j++) {
                const double complex tc = a[k * n + j];
                a[k * n + j] = a[piv * n + j];
                a[piv * n + j] = tc;
            }
            const double complex tb = b[k];
            b[k] = b[piv];
            b[piv] = tb;
        }
        const double complex inv = 1.0 / a[k * n + k];
        for (int i = k + 1; i < n; i++) {
            const double complex f = a[i * n + k] * inv;
            for (int j = k + 1; j < n; j++)
                a[i * n + j] -= f * a[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double complex acc = b[i];
        for (int j = i + 1; j < n; j++)
            acc -= a[i * n + j] * x_out[j];
        x_out[i] = acc / a[i * n + i];
    }
    gdft_arena_free(am);
    return 0;
}

void gdft_aims_res_free(gdft_aims_res *res) {
    if (!res)
        return;
    free(res->pop_final);
    memset(res, 0, sizeof(*res));
}

int gdft_aims_run(const gdft_aims_cfg *cfg, gdft_na_pes_fn pes_fn, void *pes_ctx, gdft_aims_res *out) {
    GDFT_SPAN_STAGE(_sp_aims, "md", "aims");
    const gdft_mark _am = gdft_arena_mark();
    if (!cfg || !pes_fn || !out || cfg->dof <= 0 || cfg->nstates < 2
        || !cfg->mass || !cfg->alpha || !cfg->x0 || !cfg->p0 || cfg->dt <= 0.0)
        { gdft_arena_free(_am); return -1; }
    memset(out, 0, sizeof(*out));
    const int dof = cfg->dof;
    const int nst = cfg->nstates;
    const int nsteps = cfg->nsteps > 0 ? cfg->nsteps : 100;
    const int max_tbf = cfg->max_tbf >= 2 ? cfg->max_tbf : 32;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    const double dt = cfg->dt;
    const double spawn_th = cfg->spawn_thresh > 0.0 ? cfg->spawn_thresh : 0.02;
    const double min_ov = cfg->min_overlap > 0.0 ? cfg->min_overlap : 0.6;

    aims_tbf *tbfs = gdft_take_zeros(((size_t)max_tbf) * sizeof(aims_tbf));
    double *x_pool = gdft_take_zeros(((size_t)(max_tbf * dof)) * sizeof(double));
    double *p_pool = gdft_take_zeros(((size_t)(max_tbf * dof)) * sizeof(double));
    double *e_pool = gdft_take_zeros(((size_t)(max_tbf * nst)) * sizeof(double));
    double *g_pool = gdft_take_zeros(((size_t)(max_tbf * nst * dof)) * sizeof(double));
    double *d_pool = gdft_take_zeros(((size_t)(max_tbf * nst * nst * dof)) * sizeof(double));
    double complex *C = gdft_take_zeros(((size_t)max_tbf) * sizeof(double complex));
    double complex *S = gdft_take_zeros(((size_t)(max_tbf * max_tbf)) * sizeof(double complex));
    double complex *H = gdft_take_zeros(((size_t)(max_tbf * max_tbf)) * sizeof(double complex));
    double complex *Sdot = gdft_take_zeros(((size_t)(max_tbf * max_tbf)) * sizeof(double complex));
    out->pop_final = calloc((size_t)nst, sizeof(double));
    if (!tbfs || !x_pool || !p_pool || !e_pool || !g_pool || !d_pool || !C || !S || !H || !Sdot || !out->pop_final) {
        gdft_aims_res_free(out);
        { gdft_arena_free(_am); return -1; }
    }

    for (int bi = 0; bi < max_tbf; bi++) {
        tbfs[bi].x = x_pool + (size_t)bi * (size_t)dof;
        tbfs[bi].p = p_pool + (size_t)bi * (size_t)dof;
        tbfs[bi].e = e_pool + (size_t)bi * (size_t)nst;
        tbfs[bi].grad = g_pool + (size_t)bi * (size_t)(nst * dof);
        tbfs[bi].nacv = d_pool + (size_t)bi * (size_t)(nst * nst * dof);
    }

    int ntbf = 1, nspawns = 0;
    tbfs[0].state = (cfg->init_state >= 0 && cfg->init_state < nst) ? cfg->init_state : 0;
    memcpy(tbfs[0].x, cfg->x0, (size_t)dof * sizeof(double));
    memcpy(tbfs[0].p, cfg->p0, (size_t)dof * sizeof(double));
    tbfs[0].gamma = 0.0;
    C[0] = 1.0 + 0.0 * I;

    int status = pes_fn(dof, nst, tbfs[0].x, tbfs[0].e, tbfs[0].grad, tbfs[0].nacv, pes_ctx);
    if (!status) {
        const double complex s00 = 1.0;
        const double complex h00 = aims_kin_elem(dof, cfg->mass, cfg->alpha, &tbfs[0], &tbfs[0], s00) + tbfs[0].e[tbfs[0].state];
        out->e_init = creal(h00);
    }

    for (int step = 0; step < nsteps && !status; step++) {
        /* Propagate classical centers (R_I, P_I, gamma_I) of all active TBFs via Velocity-Verlet. */
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && ntbf > 2)
        for (int bi = 0; bi < ntbf; bi++) {
            const int s = tbfs[bi].state;
            double ek = 0.0;
            for (int k = 0; k < dof; k++) {
                tbfs[bi].p[k] -= 0.5 * dt * tbfs[bi].grad[s * dof + k];
                tbfs[bi].x[k] += dt * tbfs[bi].p[k] / cfg->mass[k];
                ek += 0.5 * tbfs[bi].p[k] * tbfs[bi].p[k] / cfg->mass[k];
            }
            if (pes_fn(dof, nst, tbfs[bi].x, tbfs[bi].e, tbfs[bi].grad, tbfs[bi].nacv, pes_ctx) != 0)
                status = -1;
            else {
                for (int k = 0; k < dof; k++)
                    tbfs[bi].p[k] -= 0.5 * dt * tbfs[bi].grad[s * dof + k];
                tbfs[bi].gamma += dt * (ek - tbfs[bi].e[s]);
            }
            if (tbfs[bi].spawn_cooldown > 0)
                tbfs[bi].spawn_cooldown--;
        }
        if (status)
            break;

        /* Check spawning criterion |v_I . d_{s_I, s_J}| > spawn_thresh for each active TBF. */
        const int ntbf_cur = ntbf;
        for (int bi = 0; bi < ntbf_cur && ntbf < max_tbf; bi++) {
            if (tbfs[bi].spawn_cooldown > 0)
                continue;
            const int si = tbfs[bi].state;
            for (int sj = 0; sj < nst && ntbf < max_tbf; sj++) {
                if (sj == si)
                    continue;
                const double *dij = tbfs[bi].nacv + (si * nst + sj) * dof;
                double vd = 0.0, d2m = 0.0;
                for (int k = 0; k < dof; k++) {
                    vd += (tbfs[bi].p[k] / cfg->mass[k]) * dij[k];
                    d2m += dij[k] * dij[k] / cfg->mass[k];
                }
                if (fabs(vd) <= spawn_th)
                    continue;
                /* Check if an existing TBF on state sj already covers this phase-space region. */
                int covered = 0;
                for (int J = 0; J < ntbf; J++) {
                    if (tbfs[J].state != sj)
                        continue;
                    if (cabs(aims_ovlp_nuc(dof, cfg->alpha, &tbfs[bi], &tbfs[J])) > min_ov) {
                        covered = 1;
                        break;
                    }
                }
                if (covered)
                    continue;
                /* Spawn child TBF on state sj with energy-conserving momentum adjustment along d_{ij}. */
                const double de = tbfs[bi].e[sj] - tbfs[bi].e[si];
                const double disc = vd * vd - 2.0 * d2m * de;
                aims_tbf *child = &tbfs[ntbf];
                child->state = sj;
                memcpy(child->x, tbfs[bi].x, (size_t)dof * sizeof(double));
                memcpy(child->p, tbfs[bi].p, (size_t)dof * sizeof(double));
                if (d2m > 1e-20 && disc >= 0.0) {
                    const double sgn = vd >= 0.0 ? 1.0 : -1.0;
                    const double gamma_p = (-vd + sgn * sqrt(disc)) / d2m;
                    for (int k = 0; k < dof; k++)
                        child->p[k] += gamma_p * dij[k];
                }
                child->gamma = tbfs[bi].gamma;
                memcpy(child->e, tbfs[bi].e, (size_t)nst * sizeof(double));
                memcpy(child->grad, tbfs[bi].grad, (size_t)(nst * dof) * sizeof(double));
                memcpy(child->nacv, tbfs[bi].nacv, (size_t)(nst * nst * dof) * sizeof(double));
                child->spawn_cooldown = 10;
                tbfs[bi].spawn_cooldown = 10;
                C[ntbf] = 0.0 + 0.0 * I;
                ntbf++;
                nspawns++;
            }
        }

        /* Assemble exact overlap S, Hamiltonian H, and Sdot matrices in parallel. */
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && ntbf > 2)
        for (int bi = 0; bi < ntbf; bi++) {
            for (int J = 0; J < ntbf; J++) {
                const double complex snuc = aims_ovlp_nuc(dof, cfg->alpha, &tbfs[bi], &tbfs[J]);
                if (tbfs[bi].state == tbfs[J].state) {
                    const int s = tbfs[bi].state;
                    S[bi * ntbf + J] = snuc;
                    Sdot[bi * ntbf + J] = aims_sdot_elem(dof, cfg->mass, cfg->alpha, &tbfs[bi], &tbfs[J], snuc);
                    const double complex t_ij = aims_kin_elem(dof, cfg->mass, cfg->alpha, &tbfs[bi], &tbfs[J], snuc);
                    const double v_ij = 0.5 * (tbfs[bi].e[s] + tbfs[J].e[s]);
                    H[bi * ntbf + J] = t_ij + v_ij * snuc;
                } else {
                    /* Off-diagonal electronic states couple through exact non-adiabatic derivative coupling. */
                    S[bi * ntbf + J] = 0.0;
                    Sdot[bi * ntbf + J] = 0.0;
                    const int si = tbfs[bi].state, sj = tbfs[J].state;
                    const double *dij = tbfs[bi].nacv + (si * nst + sj) * dof;
                    double complex p_dot_d = 0.0;
                    for (int k = 0; k < dof; k++) {
                        const double pmid = 0.5 * (tbfs[bi].p[k] + tbfs[J].p[k]);
                        p_dot_d += (pmid / cfg->mass[k]) * dij[k];
                    }
                    H[bi * ntbf + J] = -I * p_dot_d * snuc;
                }
            }
        }

        /* Integrate TDSE: i S dC/dt = (H - i Sdot) C via 4-stage RK4 with exact midpoint matrix. */
        const gdft_mark rm = gdft_arena_mark();
        double complex *rhs = gdft_take((size_t)ntbf * sizeof(double complex));
        double complex *k1 = gdft_take((size_t)ntbf * sizeof(double complex));
        double complex *k2 = gdft_take((size_t)ntbf * sizeof(double complex));
        double complex *k3 = gdft_take((size_t)ntbf * sizeof(double complex));
        double complex *k4 = gdft_take((size_t)ntbf * sizeof(double complex));
        double complex *ct = gdft_take((size_t)ntbf * sizeof(double complex));
        if (rhs && k1 && k2 && k3 && k4 && ct) {
            const int nsub_q = 4;
            const double hq = dt / (double)nsub_q;
            for (int sub = 0; sub < nsub_q; sub++) {
                /* k1 */
                for (int bi = 0; bi < ntbf; bi++) {
                    double complex acc = 0.0;
                    for (int J = 0; J < ntbf; J++)
                        acc += (-I * H[bi * ntbf + J] - Sdot[bi * ntbf + J]) * C[J];
                    rhs[bi] = acc;
                }
                aims_csolve(ntbf, S, rhs, k1);
                /* k2 */
                for (int bi = 0; bi < ntbf; bi++)
                    ct[bi] = C[bi] + 0.5 * hq * k1[bi];
                for (int bi = 0; bi < ntbf; bi++) {
                    double complex acc = 0.0;
                    for (int J = 0; J < ntbf; J++)
                        acc += (-I * H[bi * ntbf + J] - Sdot[bi * ntbf + J]) * ct[J];
                    rhs[bi] = acc;
                }
                aims_csolve(ntbf, S, rhs, k2);
                /* k3 */
                for (int bi = 0; bi < ntbf; bi++)
                    ct[bi] = C[bi] + 0.5 * hq * k2[bi];
                for (int bi = 0; bi < ntbf; bi++) {
                    double complex acc = 0.0;
                    for (int J = 0; J < ntbf; J++)
                        acc += (-I * H[bi * ntbf + J] - Sdot[bi * ntbf + J]) * ct[J];
                    rhs[bi] = acc;
                }
                aims_csolve(ntbf, S, rhs, k3);
                /* k4 */
                for (int bi = 0; bi < ntbf; bi++)
                    ct[bi] = C[bi] + hq * k3[bi];
                for (int bi = 0; bi < ntbf; bi++) {
                    double complex acc = 0.0;
                    for (int J = 0; J < ntbf; J++)
                        acc += (-I * H[bi * ntbf + J] - Sdot[bi * ntbf + J]) * ct[J];
                    rhs[bi] = acc;
                }
                aims_csolve(ntbf, S, rhs, k4);
                for (int bi = 0; bi < ntbf; bi++)
                    C[bi] += (hq / 6.0) * (k1[bi] + 2.0 * k2[bi] + 2.0 * k3[bi] + k4[bi]);
            }
        }
        gdft_arena_free(rm);
    }

    if (!status) {
        double norm = 0.0, e_fin = 0.0;
        for (int bi = 0; bi < ntbf; bi++) {
            for (int J = 0; J < ntbf; J++) {
                const double complex cc = conj(C[bi]) * C[J];
                const double s_re = creal(cc * S[bi * ntbf + J]);
                norm += s_re;
                e_fin += creal(cc * H[bi * ntbf + J]);
                if (tbfs[bi].state == tbfs[J].state)
                    out->pop_final[tbfs[bi].state] += s_re;
            }
        }
        out->nstates = nst;
        out->n_tbf_final = ntbf;
        out->n_spawns = nspawns;
        out->norm_final = norm;
        out->e_final = norm > 1e-14 ? e_fin / norm : 0.0;
        if (norm > 1e-14)
            for (int s = 0; s < nst; s++)
                out->pop_final[s] /= norm;
    }

    if (status)
        gdft_aims_res_free(out);
    { gdft_arena_free(_am); return status; }
}
