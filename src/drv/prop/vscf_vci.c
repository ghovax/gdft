/* F18: Variational Anharmonic Vibrations: Gauss-Hermite DVR VSCF / VMP2 / VCI
 * with 1-mode, 2-mode, and 3-mode nMR potential energy surfaces. */
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "../priv.h"
#include "gdft_arena.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _VSCF_HA_CM = 219474.63136320;
static const double _VSCF_PI = 3.14159265358979323846;

/* Jacobi eigensolver for dense real symmetric matrix A (n x n, row-major); outputs sorted ascending evals and evecs (columns). */
static int vscf_sym_eig(int n, const double *a_in, double *evals, double *evecs) {
    if (n <= 0)
        return -1;
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark am = gdft_arena_mark();
    double *a = gdft_take(nn * sizeof(double));
    if (!a) {
        gdft_arena_free(am);
        return -1;
    }
    memcpy(a, a_in, nn * sizeof(double));
    memset(evecs, 0, nn * sizeof(double));
    for (int i = 0; i < n; i++)
        evecs[i * n + i] = 1.0;

    const int max_sweeps = 120;
    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                const double apq = a[p * n + q];
                off += apq * apq;
            }
        if (off < 1e-28)
            break;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                const double apq = a[p * n + q];
                if (fabs(apq) < 1e-16)
                    continue;
                const double app = a[p * n + p];
                const double aqq = a[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = a[q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    if (r == p || r == q)
                        continue;
                    const double arp = a[r * n + p];
                    const double arq = a[r * n + q];
                    a[r * n + p] = a[p * n + r] = c * arp - s * arq;
                    a[r * n + q] = a[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; r++) {
                    const double vp = evecs[r * n + p];
                    const double vq = evecs[r * n + q];
                    evecs[r * n + p] = c * vp - s * vq;
                    evecs[r * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++)
        evals[i] = a[i * n + i];
    /* Sort eigenvalues ascending and permute eigenvector columns. */
    for (int i = 0; i < n - 1; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++)
            if (evals[j] < evals[best])
                best = j;
        if (best != i) {
            const double tmp = evals[i];
            evals[i] = evals[best];
            evals[best] = tmp;
            for (int r = 0; r < n; r++) {
                const double vt = evecs[r * n + i];
                evecs[r * n + i] = evecs[r * n + best];
                evecs[r * n + best] = vt;
            }
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Build Gauss-Hermite DVR grid q_nodes[ng] (mass-weighted a.u.) and exact DVR kinetic matrix T_dvr[ng*ng]
 * for a mode with reference harmonic frequency omega (in Ha). */
static int vscf_build_dvr(int ng, double omega, double *q_nodes, double *t_dvr) {
    const size_t nn = (size_t)ng * (size_t)ng;
    const gdft_mark am = gdft_arena_mark();
    double *x_ho = gdft_take_zeros(nn * sizeof(double));
    double *u_mat = gdft_take(nn * sizeof(double));
    double *t_ho = gdft_take_zeros(nn * sizeof(double));
    double *tmp = gdft_take(nn * sizeof(double));
    double *q_dimless = gdft_take((size_t)ng * sizeof(double));
    if (!x_ho || !u_mat || !t_ho || !tmp || !q_dimless) {
        gdft_arena_free(am);
        return -1;
    }
    /* Dimensionless position operator <n|q|n+1> = sqrt((n+1)/2). */
    for (int n = 0; n < ng - 1; n++) {
        const double v = sqrt(0.5 * (double)(n + 1));
        x_ho[n * ng + (n + 1)] = v;
        x_ho[(n + 1) * ng + n] = v;
    }
    if (vscf_sym_eig(ng, x_ho, q_dimless, u_mat) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    const double inv_sqw = 1.0 / sqrt(omega > 1e-10 ? omega : 1e-10);
    for (int a = 0; a < ng; a++)
        q_nodes[a] = q_dimless[a] * inv_sqw;

    /* Exact kinetic energy in harmonic oscillator basis: T = (omega/2) * p^2. */
    for (int n = 0; n < ng; n++) {
        t_ho[n * ng + n] = 0.5 * omega * ((double)n + 0.5);
        if (n + 2 < ng) {
            const double off = -0.25 * omega * sqrt((double)(n + 1) * (double)(n + 2));
            t_ho[n * ng + (n + 2)] = off;
            t_ho[(n + 2) * ng + n] = off;
        }
    }
    /* T_dvr = U^T * T_ho * U. */
    for (int i = 0; i < ng; i++) {
        for (int j = 0; j < ng; j++) {
            double s = 0.0;
            for (int k = 0; k < ng; k++)
                s += u_mat[k * ng + i] * t_ho[k * ng + j];
            tmp[i * ng + j] = s;
        }
    }
    for (int i = 0; i < ng; i++) {
        for (int j = 0; j < ng; j++) {
            double s = 0.0;
            for (int k = 0; k < ng; k++)
                s += tmp[i * ng + k] * u_mat[k * ng + j];
            t_dvr[i * ng + j] = s;
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Recursively enumerate VCI modal occupation configurations up to max_exc modes and max_sum total quanta. */
static void vci_enum_rec(int nmodes, int nmodals, int max_exc, int max_sum, int mode, int exc_so_far,
    int sum_so_far, int *cur, int *configs, int *count, int cap) {
    if (mode == nmodes) {
        if (*count < cap && configs)
            memcpy(configs + (size_t)(*count) * (size_t)nmodes, cur, (size_t)nmodes * sizeof(int));
        (*count)++;
        return;
    }
    cur[mode] = 0;
    vci_enum_rec(nmodes, nmodals, max_exc, max_sum, mode + 1, exc_so_far, sum_so_far, cur, configs, count, cap);
    if (exc_so_far < max_exc) {
        const int lim = nmodals - 1 < (max_sum - sum_so_far) ? nmodals - 1 : (max_sum - sum_so_far);
        for (int q = 1; q <= lim; q++) {
            cur[mode] = q;
            vci_enum_rec(nmodes, nmodals, max_exc, max_sum, mode + 1, exc_so_far + 1, sum_so_far + q,
                cur, configs, count, cap);
        }
    }
    cur[mode] = 0;
}

void gdft_vscf_res_free(gdft_vscf_res *res) {
    if (!res)
        return;
    free(res->fund_vscf), free(res->fund_vmp2), free(res->fund_vci);
    free(res->vci_e), free(res->vci_cm);
    memset(res, 0, sizeof(*res));
}

int gdft_vscf_vci_run(const gdft_vscf_cfg *cfg, gdft_vscf_pes_fn pes_fn, void *pes_ctx, gdft_vscf_res *out) {
    if (!cfg || !pes_fn || !out || cfg->nmodes <= 0 || !cfg->omega)
        return -1;
    memset(out, 0, sizeof(*out));
    const int M = cfg->nmodes;
    const int ng = cfg->n_grid >= 5 ? cfg->n_grid : 11;
    const int nm = (cfg->n_modals >= 2 && cfg->n_modals <= ng) ? cfg->n_modals : (ng < 6 ? ng : 6);
    const int max_exc = cfg->max_exc >= 1 ? (cfg->max_exc > M ? M : cfg->max_exc) : (M < 2 ? M : 2);
    const int max_sum = cfg->max_sum >= 1 ? cfg->max_sum : 4;
    const int mr = cfg->mr_order >= 1 ? cfg->mr_order : 2;
    const int max_iter = cfg->max_iter > 0 ? cfg->max_iter : 60;
    const double tol = cfg->tol > 0.0 ? cfg->tol : 1e-10;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;

    const size_t ng2 = (size_t)ng * (size_t)ng;
    const size_t nm2 = (size_t)nm * (size_t)nm;
    const int n_pairs = M * (M - 1) / 2;

    double *q_nodes = calloc((size_t)M * (size_t)ng, sizeof(double));
    double *t_dvr = calloc((size_t)M * ng2, sizeof(double));
    double *v1 = calloc((size_t)M * (size_t)ng, sizeof(double));
    double *v2 = n_pairs > 0 && mr >= 2 ? calloc((size_t)n_pairs * ng2, sizeof(double)) : NULL;
    double *modals = calloc((size_t)M * ng2, sizeof(double)); /* (M, ng, ng) columns are eigenstates */
    double *meps = calloc((size_t)M * (size_t)ng, sizeof(double));
    if (!q_nodes || !t_dvr || !v1 || (n_pairs > 0 && mr >= 2 && !v2) || !modals || !meps) {
        free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
        return -1;
    }

    double zpe_harm = 0.0;
    for (int i = 0; i < M; i++) {
        zpe_harm += 0.5 * cfg->omega[i];
        if (vscf_build_dvr(ng, cfg->omega[i], q_nodes + (size_t)i * (size_t)ng, t_dvr + (size_t)i * ng2) != 0) {
            free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
            return -1;
        }
    }

    /* Evaluate reference V0 and 1-mode potential cuts V_i^(1)(Q_i). */
    double *q_zero = calloc((size_t)M, sizeof(double));
    const double v0 = pes_fn(M, q_zero, pes_ctx);
    free(q_zero);

#pragma omp parallel num_threads(nth) if (nth > 1 && M * ng > 8)
    {
        const gdft_mark pm = gdft_arena_mark();
        double *q = gdft_take_zeros((size_t)M * sizeof(double));
#pragma omp for schedule(static)
        for (int idx = 0; idx < M * ng; idx++) {
            const int i = idx / ng;
            const int a = idx % ng;
            q[i] = q_nodes[(size_t)i * (size_t)ng + (size_t)a];
            v1[(size_t)i * (size_t)ng + (size_t)a] = pes_fn(M, q, pes_ctx) - v0;
            q[i] = 0.0;
        }
        gdft_arena_free(pm);
    }

    /* Evaluate 2-mode coupling cuts V_ij^(2)(Q_i, Q_j) when mr >= 2. */
    if (v2 && n_pairs > 0) {
        int *pair_i = calloc((size_t)n_pairs, sizeof(int));
        int *pair_j = calloc((size_t)n_pairs, sizeof(int));
        int p = 0;
        for (int i = 0; i < M; i++)
            for (int j = i + 1; j < M; j++) {
                pair_i[p] = i;
                pair_j[p] = j;
                p++;
            }
#pragma omp parallel num_threads(nth) if (nth > 1 && n_pairs * (int)ng2 > 16)
        {
            const gdft_mark pm = gdft_arena_mark();
            double *q = gdft_take_zeros((size_t)M * sizeof(double));
#pragma omp for schedule(static)
            for (int pidx = 0; pidx < n_pairs * ng * ng; pidx++) {
                const int pr = pidx / (ng * ng);
                const int rem = pidx % (ng * ng);
                const int a = rem / ng;
                const int b = rem % ng;
                const int i = pair_i[pr];
                const int j = pair_j[pr];
                q[i] = q_nodes[(size_t)i * (size_t)ng + (size_t)a];
                q[j] = q_nodes[(size_t)j * (size_t)ng + (size_t)b];
                const double val = pes_fn(M, q, pes_ctx) - v0
                    - v1[(size_t)i * (size_t)ng + (size_t)a]
                    - v1[(size_t)j * (size_t)ng + (size_t)b];
                v2[(size_t)pr * ng2 + (size_t)a * (size_t)ng + (size_t)b] = val;
                q[i] = 0.0;
                q[j] = 0.0;
            }
            gdft_arena_free(pm);
        }
        free(pair_i), free(pair_j);
    }

    /* Helper: pair index for i < j. */
    /* Initial 1-mode VSCF modals (zero coupling). */
    for (int i = 0; i < M; i++) {
        const gdft_mark hm = gdft_arena_mark();
        double *h1 = gdft_take(ng2 * sizeof(double));
        memcpy(h1, t_dvr + (size_t)i * ng2, ng2 * sizeof(double));
        for (int a = 0; a < ng; a++)
            h1[a * ng + a] += v1[(size_t)i * (size_t)ng + (size_t)a];
        vscf_sym_eig(ng, h1, meps + (size_t)i * (size_t)ng, modals + (size_t)i * ng2);
        gdft_arena_free(hm);
    }

    /* Self-consistent VSCF loop. */
    double e_vscf = 0.0, e_prev = 1e30;
    int vscf_it = 0;
    for (int it = 0; it < max_iter; it++) {
        vscf_it = it + 1;
        /* Update each mode's effective mean-field Hamiltonian in parallel. */
#pragma omp parallel num_threads(nth) if (nth > 1 && M > 1)
        {
            const gdft_mark hm = gdft_arena_mark();
            double *h1 = gdft_take(ng2 * sizeof(double));
#pragma omp for schedule(static)
            for (int i = 0; i < M; i++) {
                memcpy(h1, t_dvr + (size_t)i * ng2, ng2 * sizeof(double));
                for (int a = 0; a < ng; a++) {
                    double veff = v1[(size_t)i * (size_t)ng + (size_t)a];
                    if (v2) {
                        for (int j = 0; j < M; j++) {
                            if (j == i)
                                continue;
                            const int lo = i < j ? i : j;
                            const int hi = i < j ? j : i;
                            const int pr = lo * (2 * M - lo - 1) / 2 + (hi - lo - 1);
                            const double *v2p = v2 + (size_t)pr * ng2;
                            const double *phij = modals + (size_t)j * ng2;
                            double avg = 0.0;
                            if (i < j) {
                                for (int b = 0; b < ng; b++) {
                                    const double wj = phij[b * ng + 0] * phij[b * ng + 0];
                                    avg += wj * v2p[a * ng + b];
                                }
                            } else {
                                for (int b = 0; b < ng; b++) {
                                    const double wj = phij[b * ng + 0] * phij[b * ng + 0];
                                    avg += wj * v2p[b * ng + a];
                                }
                            }
                            veff += avg;
                        }
                    }
                    h1[a * ng + a] += veff;
                }
                vscf_sym_eig(ng, h1, meps + (size_t)i * (size_t)ng, modals + (size_t)i * ng2);
            }
            gdft_arena_free(hm);
        }

        /* Compute total VSCF ground-state energy (avoiding double counting of 2-mode terms). */
        double sum_eps = 0.0, sum_v2 = 0.0;
        for (int i = 0; i < M; i++)
            sum_eps += meps[(size_t)i * (size_t)ng];
        if (v2) {
            int pr = 0;
            for (int i = 0; i < M; i++) {
                const double *phii = modals + (size_t)i * ng2;
                for (int j = i + 1; j < M; j++, pr++) {
                    const double *phij = modals + (size_t)j * ng2;
                    const double *v2p = v2 + (size_t)pr * ng2;
                    double acc = 0.0;
                    for (int a = 0; a < ng; a++) {
                        const double wi = phii[a * ng + 0] * phii[a * ng + 0];
                        for (int b = 0; b < ng; b++)
                            acc += wi * phij[b * ng + 0] * phij[b * ng + 0] * v2p[a * ng + b];
                    }
                    sum_v2 += acc;
                }
            }
        }
        e_vscf = v0 + sum_eps - sum_v2;
        if (fabs(e_vscf - e_prev) < tol)
            break;
        e_prev = e_vscf;
    }

    /* Transform 1-mode H_i = T_i + V_i^(1) and 2-mode V_ij^(2) into the VSCF modal basis (nm modals/mode). */
    double *h1_mo = calloc((size_t)M * nm2, sizeof(double));
    double *v2_mo = n_pairs > 0 && v2 ? calloc((size_t)n_pairs * nm2 * nm2, sizeof(double)) : NULL;
    if (!h1_mo || (n_pairs > 0 && v2 && !v2_mo)) {
        free(h1_mo), free(v2_mo), free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
        return -1;
    }
    for (int i = 0; i < M; i++) {
        const double *phii = modals + (size_t)i * ng2;
        const double *ti = t_dvr + (size_t)i * ng2;
        const double *v1i = v1 + (size_t)i * (size_t)ng;
        double *hm = h1_mo + (size_t)i * nm2;
        for (int a = 0; a < nm; a++) {
            for (int b = a; b < nm; b++) {
                double s = 0.0;
                for (int g1 = 0; g1 < ng; g1++) {
                    const double ca = phii[g1 * ng + a];
                    s += ca * v1i[g1] * phii[g1 * ng + b];
                    for (int g2 = 0; g2 < ng; g2++)
                        s += ca * ti[g1 * ng + g2] * phii[g2 * ng + b];
                }
                hm[a * nm + b] = hm[b * nm + a] = s;
            }
        }
    }
    if (v2_mo && n_pairs > 0) {
        int pr = 0;
        for (int i = 0; i < M; i++) {
            const double *phii = modals + (size_t)i * ng2;
            for (int j = i + 1; j < M; j++, pr++) {
                const double *phij = modals + (size_t)j * ng2;
                const double *v2p = v2 + (size_t)pr * ng2;
                double *wm = v2_mo + (size_t)pr * nm2 * nm2;
                /* First contract over grid point g2: tmp[g1, c, d] = sum_{g2} V2(g1, g2) phi_j(g2,c) phi_j(g2,d). */
                const gdft_mark wm_mark = gdft_arena_mark();
                double *half = gdft_take((size_t)ng * nm2 * sizeof(double));
                for (int g1 = 0; g1 < ng; g1++) {
                    for (int c = 0; c < nm; c++) {
                        for (int d = c; d < nm; d++) {
                            double s = 0.0;
                            for (int g2 = 0; g2 < ng; g2++)
                                s += v2p[g1 * ng + g2] * phij[g2 * ng + c] * phij[g2 * ng + d];
                            half[((size_t)g1 * (size_t)nm + (size_t)c) * (size_t)nm + (size_t)d] = s;
                            half[((size_t)g1 * (size_t)nm + (size_t)d) * (size_t)nm + (size_t)c] = s;
                        }
                    }
                }
                for (int a = 0; a < nm; a++) {
                    for (int b = a; b < nm; b++) {
                        for (int c = 0; c < nm; c++) {
                            for (int d = c; d < nm; d++) {
                                double s = 0.0;
                                for (int g1 = 0; g1 < ng; g1++)
                                    s += phii[g1 * ng + a] * phii[g1 * ng + b]
                                        * half[((size_t)g1 * (size_t)nm + (size_t)c) * (size_t)nm + (size_t)d];
                                wm[(((size_t)a * (size_t)nm + (size_t)b) * (size_t)nm + (size_t)c) * (size_t)nm + (size_t)d] = s;
                                wm[(((size_t)b * (size_t)nm + (size_t)a) * (size_t)nm + (size_t)c) * (size_t)nm + (size_t)d] = s;
                                wm[(((size_t)a * (size_t)nm + (size_t)b) * (size_t)nm + (size_t)d) * (size_t)nm + (size_t)c] = s;
                                wm[(((size_t)b * (size_t)nm + (size_t)a) * (size_t)nm + (size_t)d) * (size_t)nm + (size_t)c] = s;
                            }
                        }
                    }
                }
                gdft_arena_free(wm_mark);
            }
        }
    }

    /* VMP2 ground-state correlation energy (doubles over all pairs i < j). */
    double e_vmp2_corr = 0.0;
    if (v2_mo && n_pairs > 0) {
#pragma omp parallel for schedule(static) reduction(+ : e_vmp2_corr) num_threads(nth) if (nth > 1 && n_pairs > 2)
        for (int pr = 0; pr < n_pairs; pr++) {
            /* Recover (i, j) from pr. */
            int i = 0, rem = pr;
            while (rem >= M - 1 - i) {
                rem -= (M - 1 - i);
                i++;
            }
            const int j = i + 1 + rem;
            const double *wm = v2_mo + (size_t)pr * nm2 * nm2;
            double acc = 0.0;
            for (int a = 1; a < nm; a++) {
                const double dea = meps[(size_t)i * (size_t)ng + (size_t)a] - meps[(size_t)i * (size_t)ng];
                for (int b = 1; b < nm; b++) {
                    const double deb = meps[(size_t)j * (size_t)ng + (size_t)b] - meps[(size_t)j * (size_t)ng];
                    const double den = dea + deb;
                    if (fabs(den) > 1e-12) {
                        const double v = wm[(((size_t)0 * (size_t)nm + (size_t)a) * (size_t)nm + (size_t)0) * (size_t)nm + (size_t)b];
                        acc -= (v * v) / den;
                    }
                }
            }
            e_vmp2_corr += acc;
        }
    }
    const double zpe_vmp2 = e_vscf + e_vmp2_corr;

    /* Enumerate VCI basis configurations. */
    int *cur = calloc((size_t)M, sizeof(int));
    int vci_dim = 0;
    vci_enum_rec(M, nm, max_exc, max_sum, 0, 0, 0, cur, NULL, &vci_dim, 0);
    if (vci_dim > 512)
        vci_dim = 512;
    int *configs = calloc((size_t)vci_dim * (size_t)M, sizeof(int));
    int filled = 0;
    vci_enum_rec(M, nm, max_exc, max_sum, 0, 0, 0, cur, configs, &filled, vci_dim);
    free(cur);
    vci_dim = filled;

    double *h_vci = calloc((size_t)vci_dim * (size_t)vci_dim, sizeof(double));
    double *e_vci = calloc((size_t)vci_dim, sizeof(double));
    double *c_vci = calloc((size_t)vci_dim * (size_t)vci_dim, sizeof(double));
    if (!h_vci || !e_vci || !c_vci) {
        free(configs), free(h_vci), free(e_vci), free(c_vci);
        free(h1_mo), free(v2_mo), free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
        return -1;
    }

    /* Assemble exact VCI Hamiltonian matrix in parallel. */
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if (nth > 1 && vci_dim > 8)
    for (int I = 0; I < vci_dim; I++) {
        const int *ci = configs + (size_t)I * (size_t)M;
        for (int J = I; J < vci_dim; J++) {
            const int *cj = configs + (size_t)J * (size_t)M;
            int ndiff = 0, d0 = -1, d1 = -1;
            for (int k = 0; k < M; k++) {
                if (ci[k] != cj[k]) {
                    if (ndiff == 0)
                        d0 = k;
                    else if (ndiff == 1)
                        d1 = k;
                    ndiff++;
                    if (ndiff > 2)
                        break;
                }
            }
            if (ndiff > 2)
                continue;
            double hij = 0.0;
            if (ndiff == 0) {
                hij = v0;
                for (int k = 0; k < M; k++)
                    hij += h1_mo[(size_t)k * nm2 + (size_t)ci[k] * (size_t)nm + (size_t)ci[k]];
                if (v2_mo) {
                    int pr = 0;
                    for (int k = 0; k < M; k++)
                        for (int l = k + 1; l < M; l++, pr++) {
                            const double *wm = v2_mo + (size_t)pr * nm2 * nm2;
                            hij += wm[(((size_t)ci[k] * (size_t)nm + (size_t)ci[k]) * (size_t)nm + (size_t)ci[l]) * (size_t)nm + (size_t)ci[l]];
                        }
                }
            } else if (ndiff == 1) {
                const int k = d0;
                hij = h1_mo[(size_t)k * nm2 + (size_t)ci[k] * (size_t)nm + (size_t)cj[k]];
                if (v2_mo) {
                    for (int l = 0; l < M; l++) {
                        if (l == k)
                            continue;
                        const int lo = k < l ? k : l;
                        const int hi = k < l ? l : k;
                        const int pr = lo * (2 * M - lo - 1) / 2 + (hi - lo - 1);
                        const double *wm = v2_mo + (size_t)pr * nm2 * nm2;
                        if (k < l)
                            hij += wm[(((size_t)ci[k] * (size_t)nm + (size_t)cj[k]) * (size_t)nm + (size_t)ci[l]) * (size_t)nm + (size_t)ci[l]];
                        else
                            hij += wm[(((size_t)ci[l] * (size_t)nm + (size_t)ci[l]) * (size_t)nm + (size_t)ci[k]) * (size_t)nm + (size_t)cj[k]];
                    }
                }
            } else if (ndiff == 2 && v2_mo) {
                const int lo = d0 < d1 ? d0 : d1;
                const int hi = d0 < d1 ? d1 : d0;
                const int pr = lo * (2 * M - lo - 1) / 2 + (hi - lo - 1);
                const double *wm = v2_mo + (size_t)pr * nm2 * nm2;
                hij = wm[(((size_t)ci[lo] * (size_t)nm + (size_t)cj[lo]) * (size_t)nm + (size_t)ci[hi]) * (size_t)nm + (size_t)cj[hi]];
            }
            h_vci[(size_t)I * (size_t)vci_dim + (size_t)J] = hij;
            h_vci[(size_t)J * (size_t)vci_dim + (size_t)I] = hij;
        }
    }

    int status = vscf_sym_eig(vci_dim, h_vci, e_vci, c_vci);
    if (!status) {
        const int nst = (cfg->n_states > 0 && cfg->n_states <= vci_dim) ? cfg->n_states : (vci_dim < M + 2 ? vci_dim : M + 2);
        out->nmodes = M;
        out->n_states = nst;
        out->vci_dim = vci_dim;
        out->vscf_iters = vscf_it;
        out->zpe_harm = zpe_harm;
        out->zpe_vscf = e_vscf;
        out->zpe_vmp2 = zpe_vmp2;
        out->zpe_vci = e_vci[0];
        out->fund_vscf = calloc((size_t)M, sizeof(double));
        out->fund_vmp2 = calloc((size_t)M, sizeof(double));
        out->fund_vci = calloc((size_t)M, sizeof(double));
        out->vci_e = calloc((size_t)nst, sizeof(double));
        out->vci_cm = calloc((size_t)nst, sizeof(double));
        for (int s = 0; s < nst; s++) {
            out->vci_e[s] = e_vci[s];
            out->vci_cm[s] = (e_vci[s] - e_vci[0]) * _VSCF_HA_CM;
        }
        /* Match each mode's fundamental transition in VSCF, VMP2, and VCI (by max overlap with |1_k>). */
        for (int k = 0; k < M; k++) {
            out->fund_vscf[k] = (meps[(size_t)k * (size_t)ng + 1] - meps[(size_t)k * (size_t)ng + 0]) * _VSCF_HA_CM;
            /* State-specific VMP2 shift for |1_k> vs |0>. */
            double e1_mp2 = e_vscf + (meps[(size_t)k * (size_t)ng + 1] - meps[(size_t)k * (size_t)ng + 0]);
            if (v2_mo) {
                double d2_1k = 0.0;
                int pr = 0;
                for (int i = 0; i < M; i++) {
                    for (int j = i + 1; j < M; j++, pr++) {
                        const double *wm = v2_mo + (size_t)pr * nm2 * nm2;
                        const int ni0 = (i == k) ? 1 : 0;
                        const int nj0 = (j == k) ? 1 : 0;
                        for (int a = 0; a < nm; a++) {
                            if (a == ni0)
                                continue;
                            for (int b = 0; b < nm; b++) {
                                if (b == nj0)
                                    continue;
                                const double den = (meps[(size_t)i * (size_t)ng + (size_t)a] - meps[(size_t)i * (size_t)ng + (size_t)ni0])
                                    + (meps[(size_t)j * (size_t)ng + (size_t)b] - meps[(size_t)j * (size_t)ng + (size_t)nj0]);
                                if (fabs(den) > 1e-12) {
                                    const double v = wm[(((size_t)ni0 * (size_t)nm + (size_t)a) * (size_t)nm + (size_t)nj0) * (size_t)nm + (size_t)b];
                                    d2_1k -= (v * v) / den;
                                }
                            }
                        }
                    }
                }
                e1_mp2 += d2_1k;
            }
            out->fund_vmp2[k] = (e1_mp2 - zpe_vmp2) * _VSCF_HA_CM;

            /* Find configuration index of |1_k> and locate VCI eigenstate with largest |C_{I,s}|^2. */
            int idx_1k = -1;
            for (int I = 0; I < vci_dim; I++) {
                const int *ci = configs + (size_t)I * (size_t)M;
                int ok = 1;
                for (int m2 = 0; m2 < M; m2++)
                    if (ci[m2] != (m2 == k ? 1 : 0)) {
                        ok = 0;
                        break;
                    }
                if (ok) {
                    idx_1k = I;
                    break;
                }
            }
            if (idx_1k >= 0) {
                int best_s = 1;
                double best_w = -1.0;
                for (int s = 1; s < vci_dim; s++) {
                    const double c = c_vci[(size_t)idx_1k * (size_t)vci_dim + (size_t)s];
                    if (c * c > best_w) {
                        best_w = c * c;
                        best_s = s;
                    }
                }
                out->fund_vci[k] = (e_vci[best_s] - e_vci[0]) * _VSCF_HA_CM;
            }
        }
    }

    free(configs), free(h_vci), free(e_vci), free(c_vci);
    free(h1_mo), free(v2_mo), free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
    return status;
}

typedef struct {
    int M;
    const double *omega;
    const double *phi3; /* (M, M, M) */
    const double *phi4; /* (M, M, M, M) */
} vscf_qff_ctx;

static double vscf_qff_eval(int nmodes, const double *q, void *vctx) {
    const vscf_qff_ctx *c = (const vscf_qff_ctx *)vctx;
    const int M = c->M;
    double v = 0.0;
    for (int i = 0; i < M && i < nmodes; i++)
        v += 0.5 * c->omega[i] * c->omega[i] * q[i] * q[i];
    if (c->phi3) {
        for (int i = 0; i < M; i++)
            for (int j = 0; j < M; j++)
                for (int k = 0; k < M; k++)
                    v += (1.0 / 6.0) * c->phi3[((size_t)i * (size_t)M + (size_t)j) * (size_t)M + (size_t)k] * q[i] * q[j] * q[k];
    }
    if (c->phi4) {
        for (int i = 0; i < M; i++)
            for (int j = 0; j < M; j++)
                for (int k = 0; k < M; k++)
                    for (int l = 0; l < M; l++)
                        v += (1.0 / 24.0) * c->phi4[(((size_t)i * (size_t)M + (size_t)j) * (size_t)M + (size_t)k) * (size_t)M + (size_t)l] * q[i] * q[j] * q[k] * q[l];
    }
    return v;
}

int gdft_vscf_vci_qff(const gdft_vscf_cfg *cfg, const double *phi3, const double *phi4, gdft_vscf_res *out) {
    if (!cfg || !cfg->omega || cfg->nmodes <= 0 || !out)
        return -1;
    vscf_qff_ctx ctx = { .M = cfg->nmodes, .omega = cfg->omega, .phi3 = phi3, .phi4 = phi4 };
    return gdft_vscf_vci_run(cfg, vscf_qff_eval, &ctx, out);
}
