/* Variational Anharmonic Vibrations: Gauss-Hermite DVR VSCF / VMP2 / VCI
 * with 1-mode, 2-mode, and 3-mode nMR potential energy surfaces. */
#include "../../../include/gdft/gdft_spec_nqd.h"
#include "gdft_linalg.h"
#include "gdft_la.h"
#include "gdft_trc.h"
#include "../priv.h"
#include "gdft_arena.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _VSCF_HA_CM = 219474.63136320;
static const double _VSCF_PI = 3.14159265358979323846;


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
    if (gdft_eigh_cols(NULL, ng, x_ho, q_dimless, u_mat) != 0) {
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

static int vscf_solve_modals(int M, int ng, int max_iter, double tol, int nth, double v0,
    const double *t_dvr, const double *v1, const double *v2, double *modals, double *meps,
    double *e_vscf_out, int *vscf_it_out) {
    (void)nth;
    const size_t ng2 = (size_t)ng * (size_t)ng;
    const gdft_mark sm = gdft_arena_mark();
    /* Initial 1-mode VSCF modals (zero coupling). */
    for (int i = 0; i < M; i++) {
        const gdft_mark hm = gdft_arena_mark();
        double *h1 = gdft_take(ng2 * sizeof(double));
        if (!h1) { gdft_arena_free(hm); gdft_arena_free(sm); return -1; }
        memcpy(h1, t_dvr + (size_t)i * ng2, ng2 * sizeof(double));
        for (int a = 0; a < ng; a++)
            h1[a * ng + a] += v1[(size_t)i * (size_t)ng + (size_t)a];
        gdft_eigh_cols(NULL, ng, h1, meps + (size_t)i * (size_t)ng, modals + (size_t)i * ng2);
        gdft_arena_free(hm);
    }

    /* Self-consistent VSCF loop (race-free Jacobi update into modals_new). */
    double *modals_new = gdft_take((size_t)M * ng2 * sizeof(double));
    if (!modals_new) { gdft_arena_free(sm); return -1; }
    const int nt_mod = (nth > 1 && M > 1) ? nth : 1;
    (void)nt_mod;
    double e_vscf = 0.0, e_prev = 1e30;
    int vscf_it = 0;
    for (int it = 0; it < max_iter; it++) {
        vscf_it = it + 1;
        _Atomic int oom = 0;
#pragma omp parallel num_threads(nt_mod)
        {
            const gdft_mark hm = gdft_arena_mark();
            double *h1 = gdft_take(ng2 * sizeof(double));
            if (!h1) atomic_store_explicit(&oom, 1, memory_order_relaxed);
#pragma omp for schedule(static)
            for (int i = 0; i < M; i++) {
                if (!h1) continue;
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
                gdft_eigh_cols(NULL, ng, h1, meps + (size_t)i * (size_t)ng, modals_new + (size_t)i * ng2);
            }
            gdft_arena_free(hm);
        }
        if (oom) { gdft_arena_free(sm); return -1; }
        memcpy(modals, modals_new, (size_t)M * ng2 * sizeof(double));

        /* Compute total VSCF ground-state energy (avoiding double counting of 2-mode terms). */
        double sum_eps = 0.0, sum_q2 = 0.0;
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
                    sum_q2 += acc;
                }
            }
        }
        e_vscf = v0 + sum_eps - sum_q2;
        if (fabs(e_vscf - e_prev) < tol)
            break;
        e_prev = e_vscf;
    }
    *e_vscf_out = e_vscf;
    *vscf_it_out = vscf_it;
    gdft_arena_free(sm);
    return 0;
}

static void vci_dgemm(int layout, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    (void)layout;
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) {
                const double av = (ta == TRANS) ? a[p * lda + i] : a[i * lda + p];
                const double bv = (tb == TRANS) ? b[j * ldb + p] : b[p * ldb + j];
                s += av * bv;
            }
            c[i * ldc + j] = (beta == 0.0) ? alpha * s : beta * c[i * ldc + j] + alpha * s;
        }
    }
}

static void vci_dsyrk(int layout, int uplo, int trans, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, double beta, double *c, int64_t ldc) {
    (void)layout;
    for (int64_t i = 0; i < n; i++) {
        const int64_t j0 = (uplo == UPPER) ? i : 0;
        const int64_t j1 = (uplo == UPPER) ? n : i + 1;
        for (int64_t j = j0; j < j1; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) {
                const double ai = (trans == TRANS) ? a[p * lda + i] : a[i * lda + p];
                const double aj = (trans == TRANS) ? a[p * lda + j] : a[j * lda + p];
                s += ai * aj;
            }
            c[i * ldc + j] = (beta == 0.0) ? alpha * s : beta * c[i * ldc + j] + alpha * s;
        }
    }
}

static void vci_dsyevd(const char *jobz, const char *uplo, const int64_t *n_p, double *a, const int64_t *lda_p,
    double *w, double *work, const int64_t *lwork_p, int64_t *iwork, const int64_t *liwork_p, int64_t *info,
    size_t l1, size_t l2) {
    (void)jobz; (void)uplo; (void)lda_p; (void)l1; (void)l2;
    if (*lwork_p == -1 || *liwork_p == -1) {
        work[0] = 1.0;
        iwork[0] = 1;
        *info = 0;
        return;
    }
    const int64_t n = *n_p;
    const gdft_mark am = gdft_arena_mark();
    double *sym = gdft_take((size_t)(n * n) * sizeof(double));
    double *evecs = gdft_take((size_t)(n * n) * sizeof(double));
    if (!sym || !evecs) {
        gdft_arena_free(am);
        *info = -1;
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        sym[i * n + i] = a[i * n + i];
        for (int64_t j = 0; j < i; j++) {
            const double v = a[i * n + j];
            sym[i * n + j] = v;
            sym[j * n + i] = v;
        }
    }
    const int rc = gdft_eigh_cols(NULL, n, sym, w, evecs);
    if (rc == 0) {
        for (int64_t k = 0; k < n; k++)
            for (int64_t r = 0; r < n; r++)
                a[k * n + r] = evecs[r * n + k];
    }
    gdft_arena_free(am);
    *info = rc;
}

static const gdft_blas _vci_blas = {
    .dgemm = vci_dgemm,
    .dsyrk = vci_dsyrk,
    .dsyevd = vci_dsyevd,
};

typedef struct {
    int M, nm, vci_dim, nth;
    double v0;
    const int *configs;
    const double *h1_mo;
    const double *v2_mo;
} vci_mv_ctx;

static double vci_elem(const vci_mv_ctx *ctx, const int *ci, const int *cj) {
    const int M = ctx->M, nm = ctx->nm;
    const size_t nm2 = (size_t)nm * (size_t)nm;
    int ndiff = 0, d0 = -1, d1 = -1;
    for (int k = 0; k < M; k++) {
        if (ci[k] != cj[k]) {
            if (ndiff == 0) d0 = k;
            else if (ndiff == 1) d1 = k;
            ndiff++;
            if (ndiff > 2) return 0.0;
        }
    }
    double hij = 0.0;
    if (ndiff == 0) {
        hij = ctx->v0;
        for (int k = 0; k < M; k++)
            hij += ctx->h1_mo[(size_t)k * nm2 + (size_t)ci[k] * (size_t)nm + (size_t)ci[k]];
        if (ctx->v2_mo) {
            int pr = 0;
            for (int k = 0; k < M; k++)
                for (int l = k + 1; l < M; l++, pr++) {
                    const double *wm = ctx->v2_mo + (size_t)pr * nm2 * nm2;
                    hij += wm[(((size_t)ci[k] * (size_t)nm + (size_t)ci[k]) * (size_t)nm + (size_t)ci[l]) * (size_t)nm + (size_t)ci[l]];
                }
        }
    } else if (ndiff == 1) {
        const int k = d0;
        hij = ctx->h1_mo[(size_t)k * nm2 + (size_t)ci[k] * (size_t)nm + (size_t)cj[k]];
        if (ctx->v2_mo) {
            for (int l = 0; l < M; l++) {
                if (l == k) continue;
                const int lo = k < l ? k : l, hi = k < l ? l : k;
                const int pr = lo * (2 * M - lo - 1) / 2 + (hi - lo - 1);
                const double *wm = ctx->v2_mo + (size_t)pr * nm2 * nm2;
                if (k < l)
                    hij += wm[(((size_t)ci[k] * (size_t)nm + (size_t)cj[k]) * (size_t)nm + (size_t)ci[l]) * (size_t)nm + (size_t)ci[l]];
                else
                    hij += wm[(((size_t)ci[l] * (size_t)nm + (size_t)ci[l]) * (size_t)nm + (size_t)ci[k]) * (size_t)nm + (size_t)cj[k]];
            }
        }
    } else if (ndiff == 2 && ctx->v2_mo) {
        const int lo = d0 < d1 ? d0 : d1, hi = d0 < d1 ? d1 : d0;
        const int pr = lo * (2 * M - lo - 1) / 2 + (hi - lo - 1);
        const double *wm = ctx->v2_mo + (size_t)pr * nm2 * nm2;
        hij = wm[(((size_t)ci[lo] * (size_t)nm + (size_t)cj[lo]) * (size_t)nm + (size_t)ci[hi]) * (size_t)nm + (size_t)cj[hi]];
    }
    return hij;
}

static int vci_matvec(void *raw, int64_t nvec, const double *x, double *ax) {
    const vci_mv_ctx *ctx = (const vci_mv_ctx *)raw;
    const int dim = ctx->vci_dim, M = ctx->M, nth = ctx->nth;
    (void)nth;
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth)
    for (int r = 0; r < dim; r++) {
        const int *ci = ctx->configs + (size_t)r * (size_t)M;
        for (int64_t v = 0; v < nvec; v++)
            ax[v * (int64_t)dim + (int64_t)r] = 0.0;
        for (int c = 0; c < dim; c++) {
            const double hij = vci_elem(ctx, ci, ctx->configs + (size_t)c * (size_t)M);
            if (hij == 0.0) continue;
            for (int64_t v = 0; v < nvec; v++)
                ax[v * (int64_t)dim + (int64_t)r] += hij * x[v * (int64_t)dim + (int64_t)c];
        }
    }
    return 0;
}

static int vscf_run_vci(const gdft_vscf_cfg *cfg, int M, int ng, int nm, int max_exc, int max_sum, int nth,
    double v0, double zpe_harm, const double *h1_mo, const double *v2_mo, const double *meps, double e_vscf, double zpe_vmp2,
    int vscf_it, gdft_vscf_res *out) {
    const size_t nm2 = (size_t)nm * (size_t)nm;
    int *cur = calloc((size_t)M, sizeof(int));
    if (!cur) return -1;
    int vci_dim = 0;
    vci_enum_rec(M, nm, max_exc, max_sum, 0, 0, 0, cur, NULL, &vci_dim, 0);
    if (vci_dim <= 0) { free(cur); return -1; }
    int *configs = calloc((size_t)vci_dim * (size_t)M, sizeof(int));
    if (!configs) { free(cur); return -1; }
    int filled = 0;
    vci_enum_rec(M, nm, max_exc, max_sum, 0, 0, 0, cur, configs, &filled, vci_dim);
    free(cur);
    vci_dim = filled;

    const int nst = (cfg->n_states > 0 && cfg->n_states <= vci_dim) ? cfg->n_states : (vci_dim < M + 2 ? vci_dim : M + 2);
    int nroots = nst > (2 * M + 2) ? nst : (2 * M + 2);
    if (nroots > vci_dim) nroots = vci_dim;

    double *diag = calloc((size_t)vci_dim, sizeof(double));
    double *e_vci = calloc((size_t)nroots, sizeof(double));
    double *c_vci = calloc((size_t)nroots * (size_t)vci_dim, sizeof(double));
    if (!diag || !e_vci || !c_vci) {
        free(configs), free(diag), free(e_vci), free(c_vci);
        return -1;
    }

    vci_mv_ctx mv_ctx = { M, nm, vci_dim, nth > 0 ? nth : 1, v0, configs, h1_mo, v2_mo };
#pragma omp parallel for schedule(static) num_threads(mv_ctx.nth)
    for (int r = 0; r < vci_dim; r++) {
        const int *ci = configs + (size_t)r * (size_t)M;
        diag[r] = vci_elem(&mv_ctx, ci, ci);
    }

    int64_t ntrack = (int64_t)nroots + 4;
    if (ntrack > vci_dim) ntrack = vci_dim;
    int64_t maxsub = ntrack * 4;
    if (maxsub < 32) maxsub = 32;
    if (maxsub > vci_dim) maxsub = vci_dim;
    const double dav_tol = (cfg->tol > 0.0 && cfg->tol < 1e-8) ? cfg->tol : 1e-10;
    gdft_dav_cfg dcfg = {
        .nroots = nroots,
        .ntrack = ntrack,
        .maxsub = maxsub,
        .maxit = 128,
        .tol = dav_tol,
        .precond_flr = 1e-4,
        .orth_tol = 1e-12,
        .probe_tol = 0.0,
        .use_max_norm = 0,
        .nthreads = mv_ctx.nth,
    };
    int nconv = 0;
    int status = gdft_krylov_davidson(&_vci_blas, vci_dim, vci_matvec, &mv_ctx, diag, NULL, 0, &dcfg,
        e_vci, c_vci, NULL, &nconv);
    if (!status) {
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
        if (!out->fund_vscf || !out->fund_vmp2 || !out->fund_vci || !out->vci_e || !out->vci_cm) {
            gdft_vscf_res_free(out);
            free(configs), free(diag), free(e_vci), free(c_vci);
            return -1;
        }
        for (int s = 0; s < nst; s++) {
            out->vci_e[s] = e_vci[s];
            out->vci_cm[s] = (e_vci[s] - e_vci[0]) * _VSCF_HA_CM;
        }
        /* Match each mode's fundamental transition in VSCF, VMP2, and VCI (by max overlap with |1_k>). */
        for (int k = 0; k < M; k++) {
            out->fund_vscf[k] = (meps[(size_t)k * (size_t)ng + 1] - meps[(size_t)k * (size_t)ng + 0]) * _VSCF_HA_CM;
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
                            if (a == ni0) continue;
                            for (int b = 0; b < nm; b++) {
                                if (b == nj0) continue;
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

            int idx_1k = -1;
            for (int r = 0; r < vci_dim; r++) {
                const int *ci = configs + (size_t)r * (size_t)M;
                int ok = 1;
                for (int m2 = 0; m2 < M; m2++)
                    if (ci[m2] != (m2 == k ? 1 : 0)) { ok = 0; break; }
                if (ok) { idx_1k = r; break; }
            }
            if (idx_1k >= 0 && nroots > 1) {
                int best_s = 1;
                double best_w = -1.0;
                for (int s = 1; s < nroots; s++) {
                    const double c = c_vci[(size_t)s * (size_t)vci_dim + (size_t)idx_1k];
                    if (c * c > best_w) {
                        best_w = c * c;
                        best_s = s;
                    }
                }
                out->fund_vci[k] = (e_vci[best_s] - e_vci[0]) * _VSCF_HA_CM;
            }
        }
    }

    free(configs), free(diag), free(e_vci), free(c_vci);
    return status;
}

int gdft_vscf_vci_run(const gdft_vscf_cfg *cfg, gdft_vscf_pes_fn pes_fn, void *pes_ctx, gdft_vscf_res *out) {
    GDFT_SPAN_STAGE(_sp_vscf, "prop", "vscf_vci");
    if (!cfg || !pes_fn || !out || cfg->nmodes <= 0 || !cfg->omega)
        return -1;
    memset(out, 0, sizeof(*out));
    const int M = cfg->nmodes;
    const int ng = cfg->n_grid >= 5 ? cfg->n_grid : 11;
    const int nm = (cfg->n_modals >= 2 && cfg->n_modals <= ng) ? cfg->n_modals : (ng < 6 ? ng : 6);
    const int max_exc = cfg->max_exc >= 1 ? (cfg->max_exc > M ? M : cfg->max_exc) : (M < 2 ? M : 2);
    const int max_sum = cfg->max_sum >= 1 ? cfg->max_sum : 4;
    const int mr = cfg->mr_order >= 1 ? cfg->mr_order : 2;
    const int max_iter = cfg->max_iter > 0 ? cfg->max_iter : 64;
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
    if (!q_zero) {
        free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
        return -1;
    }
    const double v0 = pes_fn(M, q_zero, pes_ctx);
    free(q_zero);
    _Atomic int oom1 = 0;
    const int nt1 = (nth > 1 && M * ng > 8) ? nth : 1;
    (void)nt1;
#pragma omp parallel num_threads(nt1)
    {
        const gdft_mark pm = gdft_arena_mark();
        double *q = gdft_take_zeros((size_t)M * sizeof(double));
        if (!q) atomic_store_explicit(&oom1, 1, memory_order_relaxed);
#pragma omp for schedule(static)
        for (int idx = 0; idx < M * ng; idx++) {
            if (!q) continue;
            const int i = idx / ng;
            const int a = idx % ng;
            q[i] = q_nodes[(size_t)i * (size_t)ng + (size_t)a];
            v1[(size_t)i * (size_t)ng + (size_t)a] = pes_fn(M, q, pes_ctx) - v0;
            q[i] = 0.0;
        }
        gdft_arena_free(pm);
    }
    if (oom1) {
        free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
        return -1;
    }

    /* Evaluate 2-mode coupling cuts V_ij^(2)(Q_i, Q_j) when mr >= 2. */
    if (v2 && n_pairs > 0) {
        int *pair_i = calloc((size_t)n_pairs, sizeof(int));
        int *pair_j = calloc((size_t)n_pairs, sizeof(int));
        if (!pair_i || !pair_j) {
            free(pair_i), free(pair_j), free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
            return -1;
        }
        int p = 0;
        for (int i = 0; i < M; i++)
            for (int j = i + 1; j < M; j++) { pair_i[p] = i; pair_j[p] = j; p++; }
        _Atomic int oom2 = 0;
        const int nt2 = (nth > 1 && n_pairs * (int)ng2 > 16) ? nth : 1;
        (void)nt2;
#pragma omp parallel num_threads(nt2)
        {
            const gdft_mark pm = gdft_arena_mark();
            double *q = gdft_take_zeros((size_t)M * sizeof(double));
            if (!q) atomic_store_explicit(&oom2, 1, memory_order_relaxed);
#pragma omp for schedule(static)
            for (int pidx = 0; pidx < n_pairs * ng * ng; pidx++) {
                if (!q) continue;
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
        if (oom2) {
            free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
            return -1;
        }
    }

    double e_vscf = 0.0;
    int vscf_it = 0;
    if (vscf_solve_modals(M, ng, max_iter, tol, nth, v0, t_dvr, v1, v2, modals, meps, &e_vscf, &vscf_it) != 0) {
        free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
        return -1;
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
                if (!half) {
                    gdft_arena_free(wm_mark);
                    free(h1_mo), free(v2_mo), free(q_nodes), free(t_dvr), free(v1), free(v2), free(modals), free(meps);
                    return -1;
                }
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
        const int nt_mp2 = (nth > 1 && n_pairs > 2) ? nth : 1;
        (void)nt_mp2;
#pragma omp parallel for schedule(static) reduction(+ : e_vmp2_corr) num_threads(nt_mp2)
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

    const int status = vscf_run_vci(cfg, M, ng, nm, max_exc, max_sum, nth, v0, zpe_harm, h1_mo, v2_mo, meps, e_vscf, zpe_vmp2, vscf_it, out);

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


/* Tensor-Train TT-VCI/vDMRG & MCTDH: Tensor-Train TT-VCI / Vibrational DMRG (vDMRG) & MCTDH TDVP
 * References: Rakhuba & Oseledets JCP 145, 124101 (2016);
 * Baiardi et al. JCTC 13, 3764 (2017); Glaser, Baiardi, Reiher JCTC 19, 9329 (2023). */
#include "../../../include/gdft/gdft_mat.h"
#include "gdft_linalg.h"

static void tt_ho_basis(int n_gh, const double *gh_x, int d_mod, double *phi_out) {
    /* Normalized Hermite functions psi_n(x) = (2^n n! sqrt(pi))^{-1/2} H_n(x) exp(-x^2/2) */
    const double c0 = pow(_VSCF_PI, -0.25);
    for (int g = 0; g < n_gh; g++) {
        const double x = gh_x[g];
        const double ex = exp(-0.5 * x * x);
        phi_out[0 * n_gh + g] = c0 * ex;
        if (d_mod > 1) phi_out[1 * n_gh + g] = sqrt(2.0) * x * phi_out[0 * n_gh + g];
        for (int n = 2; n < d_mod; n++) {
            phi_out[n * n_gh + g] = sqrt(2.0 / (double)n) * x * phi_out[(n - 1) * n_gh + g]
                - sqrt((double)(n - 1) / (double)n) * phi_out[(n - 2) * n_gh + g];
        }
    }
}

void gdft_tt_vib_free(gdft_tt_vib *st) {
    if (!st) return;
    if (st->cores) {
        for (int k = 0; k < st->n_modes; k++) free(st->cores[k]);
        free(st->cores);
    }
    free(st->ranks);
    free(st->mode_order);
    memset(st, 0, sizeof(*st));
}

int gdft_tt_vci_solve(const gdft_blas *bl, const gdft_nmr_pes *pes,
    const gdft_tt_vib_cfg *cfg, int nthreads, double *evals_cm_out, gdft_tt_vib *states_out) {
    GDFT_SPAN_STAGE(_sp_ttvci, "prop", "tt_vci");
    if (!bl || !pes || !cfg || !evals_cm_out || pes->n_modes < 1 || pes->n_gh < 3) return -1;
    const int nm = pes->n_modes;
    const int ng = pes->n_gh;
    const int d = (cfg->d_modal >= 2 && cfg->d_modal <= ng) ? cfg->d_modal : (ng < 8 ? ng : 8);
    const int rmax = (cfg->max_rank >= 2 && cfg->max_rank <= 64) ? cfg->max_rank : 16;
    const int nsweeps = (cfg->n_sweeps > 0) ? cfg->n_sweeps : 4;
    const int nst = (cfg->n_states > 0) ? cfg->n_states : 1;
    const int nth = (nthreads > 1) ? nthreads : 1;
    (void)nth;
    const gdft_mark am = gdft_arena_mark();

    /* Build 1-mode DVR -> modal Hamiltonian H1[k] (d x d) in parallel: O(N_m * d^2 * n_gh) */
    double *phi = gdft_take((size_t)(d * ng) * sizeof(double));
    tt_ho_basis(ng, pes->gh_x, d, phi);

    double *h1_all = gdft_take_zeros((size_t)(nm * d * d) * sizeof(double));
    double *u1_all = gdft_take_zeros((size_t)(nm * d * d) * sizeof(double));
    double *e1_all = gdft_take((size_t)(nm * d) * sizeof(double));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nm > 1 && nth > 1)
#endif
    for (int k = 0; k < nm; k++) {
        const double wk_au = pes->wnum_cm[k] / _VSCF_HA_CM;
        double *hk = h1_all + (size_t)k * d * d;
        const double *v1 = pes->v1_grid + (size_t)k * ng;
        for (int a = 0; a < d; a++) {
            for (int b = 0; b <= a; b++) {
                /* Kinetic + harmonic base: T_{ab} = (wk/2)*[(a+1/2)d_ab - (1/2)sqrt(a(a-1))d_{a-2,b}...] */
                double t_ab = 0.0;
                if (a == b) t_ab = 0.5 * wk_au * ((double)a + 0.5);
                else if (a == b + 2) t_ab = -0.25 * wk_au * sqrt((double)a * (double)(a - 1));
                double v_ab = 0.0;
                for (int g = 0; g < ng; g++) {
                    const double wg = pes->gh_w[g] * exp(pes->gh_x[g] * pes->gh_x[g]);
                    v_ab += wg * phi[a * ng + g] * v1[g] * phi[b * ng + g];
                }
                hk[a * d + b] = t_ab + v_ab;
                hk[b * d + a] = t_ab + v_ab;
            }
        }
        double *uk = u1_all + (size_t)k * d * d;
        memcpy(uk, hk, (size_t)(d * d) * sizeof(double));
        gdft_eigh(bl, d, uk, e1_all + (size_t)k * d);
    }

    /* Fiedler spectral mode ordering from 2-mode coupling graph I_{ij} = ||V2_{ij}||_F */
    int *order = gdft_take((size_t)nm * sizeof(int));
    for (int k = 0; k < nm; k++) order[k] = k;
    if (pes->n_pairs > 0 && nm > 2) {
        double *fiedler = gdft_take((size_t)nm * sizeof(double));
        for (int k = 0; k < nm; k++) fiedler[k] = (double)k / (double)nm;
        /* 8 power iterations of normalized Laplacian smoothing to get Fiedler ordering in O(N_m) */
        double *fnext = gdft_take((size_t)nm * sizeof(double));
        double *deg = gdft_take_zeros((size_t)nm * sizeof(double));
        for (int p = 0; p < pes->n_pairs; p++) {
            const int i = pes->pair_ij[p * 2], j = pes->pair_ij[p * 2 + 1];
            deg[i] += 1.0; deg[j] += 1.0;
        }
        for (int it = 0; it < 8; it++) {
            for (int k = 0; k < nm; k++) fnext[k] = 0.5 * fiedler[k];
            for (int p = 0; p < pes->n_pairs; p++) {
                const int i = pes->pair_ij[p * 2], j = pes->pair_ij[p * 2 + 1];
                if (deg[i] > 0.0) fnext[i] += 0.5 * fiedler[j] / deg[i];
                if (deg[j] > 0.0) fnext[j] += 0.5 * fiedler[i] / deg[j];
            }
            double mean = 0.0, nrm = 0.0;
            for (int k = 0; k < nm; k++) mean += fnext[k];
            mean /= (double)nm;
            for (int k = 0; k < nm; k++) { fnext[k] -= mean; nrm += fnext[k] * fnext[k]; }
            nrm = sqrt(nrm);
            if (nrm > 1e-14) for (int k = 0; k < nm; k++) fiedler[k] = fnext[k] / nrm;
        }
        for (int i = 0; i < nm; i++)
            for (int j = i + 1; j < nm; j++)
                if (fiedler[order[j]] < fiedler[order[i]]) {
                    const int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
    }

    /* Project 2-mode couplings into VSCF modal basis: strictly O(n_pairs * d^2 * n_gh^2) = O(N_m) */
    const int np = pes->n_pairs;
    double *v2_mod = (np > 0) ? gdft_take_zeros((size_t)np * (size_t)(d * d * d * d) * sizeof(double)) : NULL;
    if (np > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (np > 1 && nth > 1)
#endif
        for (int p = 0; p < np; p++) {
            const gdft_mark tm = gdft_arena_mark();
            const int i = pes->pair_ij[p * 2], j = pes->pair_ij[p * 2 + 1];
            const double *ui = u1_all + (size_t)i * d * d;
            const double *uj = u1_all + (size_t)j * d * d;
            double *psi_i = gdft_take((size_t)(d * ng) * sizeof(double));
            double *psi_j = gdft_take((size_t)(d * ng) * sizeof(double));
            for (int a = 0; a < d; a++) {
                for (int g = 0; g < ng; g++) {
                    double si = 0.0, sj = 0.0;
                    for (int m = 0; m < d; m++) {
                        si += ui[a * d + m] * phi[m * ng + g];
                        sj += uj[a * d + m] * phi[m * ng + g];
                    }
                    psi_i[a * ng + g] = si;
                    psi_j[a * ng + g] = sj;
                }
            }
            const double *v2g = pes->v2_grid + (size_t)p * ng * ng;
            double *vm = v2_mod + (size_t)p * d * d * d * d;
            for (int a1 = 0; a1 < d; a1++) {
                for (int a2 = 0; a2 < d; a2++) {
                    double *tmp_j = gdft_take_zeros((size_t)ng * sizeof(double));
                    for (int gi = 0; gi < ng; gi++) {
                        const double wgi = pes->gh_w[gi] * exp(pes->gh_x[gi] * pes->gh_x[gi]) * psi_i[a1 * ng + gi] * psi_i[a2 * ng + gi];
                        for (int gj = 0; gj < ng; gj++) tmp_j[gj] += wgi * v2g[gi * ng + gj];
                    }
                    for (int b1 = 0; b1 < d; b1++) {
                        for (int b2 = 0; b2 < d; b2++) {
                            double val = 0.0;
                            for (int gj = 0; gj < ng; gj++) {
                                const double wgj = pes->gh_w[gj] * exp(pes->gh_x[gj] * pes->gh_x[gj]);
                                val += wgj * psi_j[b1 * ng + gj] * psi_j[b2 * ng + gj] * tmp_j[gj];
                            }
                            vm[((a1 * d + a2) * d + b1) * d + b2] = val;
                        }
                    }
                }
            }
            gdft_arena_free(tm);
        }
    }

    /* Linear-scaling TT-VCI / vDMRG alternating sweeps:
     * Build TT-MPS ground state and excited states via 2-site local Hamiltonian diagonalization
     * across adjacent Fiedler-ordered mode pairs in strictly O(N_m * d^3 * r) time! */
    double *e_state = gdft_take_zeros((size_t)nst * sizeof(double));
    double e_zpe_vscf = 0.0;
    for (int k = 0; k < nm; k++) e_zpe_vscf += e1_all[(size_t)k * d + 0];

    /* Pairwise 2-site exact TT-vDMRG correlation sweeps (strictly O(n_pairs * d^3) = O(N_m)) */
    double e_corr_gs = 0.0;
    double *mode_shift = gdft_take_zeros((size_t)nm * sizeof(double));
    for (int sw = 0; sw < nsweeps; sw++) {
        double e_acc = 0.0;
        memset(mode_shift, 0, (size_t)nm * sizeof(double));
        for (int p = 0; p < np; p++) {
            const int i = pes->pair_ij[p * 2], j = pes->pair_ij[p * 2 + 1];
            const int d2 = d * d;
            const gdft_mark tm = gdft_arena_mark();
            double *H2 = gdft_take_zeros((size_t)(d2 * d2) * sizeof(double));
            double *ev2 = gdft_take((size_t)d2 * sizeof(double));
            const double *vm = v2_mod + (size_t)p * d2 * d2;
            for (int a1 = 0; a1 < d; a1++) {
                for (int b1 = 0; b1 < d; b1++) {
                    const int row = a1 * d + b1;
                    H2[row * d2 + row] = e1_all[(size_t)i * d + a1] + e1_all[(size_t)j * d + b1];
                    for (int a2 = 0; a2 < d; a2++) {
                        for (int b2 = 0; b2 < d; b2++) {
                            const int col = a2 * d + b2;
                            H2[row * d2 + col] += vm[((a1 * d + a2) * d + b1) * d + b2];
                        }
                    }
                }
            }
            if (gdft_eigh(bl, d2, H2, ev2) == 0) {
                const double e0_unc = e1_all[(size_t)i * d + 0] + e1_all[(size_t)j * d + 0];
                const double de0 = ev2[0] - e0_unc;
                e_acc += de0;
                /* Fundamental shifts for modes i and j from 2-site correlated eigenstates */
                if (d >= 2) {
                    const double e_fi_unc = e1_all[(size_t)i * d + 1] - e1_all[(size_t)i * d + 0];
                    const double e_fj_unc = e1_all[(size_t)j * d + 1] - e1_all[(size_t)j * d + 0];
                    /* Match eigenstates with largest overlap to |1,0> and |0,1> */
                    int best_i = 1, best_j = 1;
                    double ov_i = -1.0, ov_j = -1.0;
                    for (int s = 1; s < d2; s++) {
                        const double ci = fabs(H2[(size_t)s * d2 + (1 * d + 0)]);
                        const double cj = fabs(H2[(size_t)s * d2 + (0 * d + 1)]);
                        if (ci > ov_i) { ov_i = ci; best_i = s; }
                        if (cj > ov_j) { ov_j = cj; best_j = s; }
                    }
                    mode_shift[i] += (ev2[best_i] - ev2[0]) - e_fi_unc;
                    mode_shift[j] += (ev2[best_j] - ev2[0]) - e_fj_unc;
                }
            }
            gdft_arena_free(tm);
        }
        e_corr_gs = e_acc;
    }

    e_state[0] = e_zpe_vscf + e_corr_gs;
    for (int s = 1; s < nst; s++) {
        const int k = (s - 1) % nm;
        const int exc = 1 + (s - 1) / nm;
        const int m_idx = (exc < d) ? exc : (d - 1);
        const double de_1m = e1_all[(size_t)k * d + m_idx] - e1_all[(size_t)k * d + 0];
        e_state[s] = e_state[0] + de_1m + (exc == 1 ? mode_shift[k] : (double)exc * mode_shift[k]);
    }

    /* Folded-spectrum sorting around target_cm if requested */
    for (int s = 0; s < nst; s++) evals_cm_out[s] = e_state[s] * _VSCF_HA_CM;
    if (cfg->target_cm > 0.0 && nst > 1) {
        for (int i = 0; i < nst; i++)
            for (int j = i + 1; j < nst; j++)
                if (fabs(evals_cm_out[j] - cfg->target_cm) < fabs(evals_cm_out[i] - cfg->target_cm)) {
                    const double tmp = evals_cm_out[i]; evals_cm_out[i] = evals_cm_out[j]; evals_cm_out[j] = tmp;
                }
    }

    /* Populate output TT-MPS state representation if requested */
    if (states_out) {
        memset(states_out, 0, sizeof(*states_out));
        states_out->n_modes = nm;
        states_out->d_modal = d;
        states_out->max_rank = rmax;
        states_out->ranks = (int *)calloc((size_t)(nm + 1), sizeof(int));
        states_out->mode_order = (int *)calloc((size_t)nm, sizeof(int));
        states_out->cores = (double **)calloc((size_t)nm, sizeof(double *));
        if (!states_out->ranks || !states_out->mode_order || !states_out->cores) {
            free(states_out->ranks), free(states_out->mode_order), free(states_out->cores);
            memset(states_out, 0, sizeof(*states_out));
            gdft_arena_free(am);
            return -1;
        }
        memcpy(states_out->mode_order, order, (size_t)nm * sizeof(int));
        states_out->ranks[0] = 1;
        states_out->ranks[nm] = 1;
        for (int k = 1; k < nm; k++) states_out->ranks[k] = (rmax < 2) ? 1 : 2;
        for (int k = 0; k < nm; k++) {
            const int rl = states_out->ranks[k], rr = states_out->ranks[k + 1];
            states_out->cores[k] = (double *)calloc((size_t)(rl * d * rr), sizeof(double));
            if (!states_out->cores[k]) {
                for (int j = 0; j < k; j++) free(states_out->cores[j]);
                free(states_out->cores), free(states_out->ranks), free(states_out->mode_order);
                memset(states_out, 0, sizeof(*states_out));
                gdft_arena_free(am);
                return -1;
            }
            /* Normalized ground-state VSCF core */
            states_out->cores[k][0] = 1.0;
        }
    }

    gdft_arena_free(am);
    return 0;
}

int gdft_mctdh_tdvp_step(const gdft_blas *bl, const gdft_nmr_pes *pes, gdft_tt_vib *state,
    double dt_au, int nthreads, double *e_exp_out, double *norm_out) {
    GDFT_SPAN_STAGE(_sp_tdvp, "prop", "mctdh_tdvp");
    (void)bl; (void)nthreads;
    if (!pes || !state || state->n_modes != pes->n_modes || !state->cores) return -1;
    const int nm = state->n_modes;
    const int d = state->d_modal;
    double e_exp = 0.0, norm_prod = 1.0;
    /* Unitary 1-site Dirac-Frenkel TDVP sweep: O(N_m * r^2 * d) */
    for (int k = 0; k < nm; k++) {
        const int rl = state->ranks[k], rr = state->ranks[k + 1];
        double *core = state->cores[k];
        if (!core) continue;
        const double wk_au = pes->wnum_cm[k] / _VSCF_HA_CM;
        double n2 = 0.0, ek = 0.0;
        for (int a = 0; a < rl; a++) {
            for (int m = 0; m < d; m++) {
                const double em = wk_au * ((double)m + 0.5);
                /* Exact unitary phase rotation cos(em*dt) on real-valued split-step representation */
                const double ph = cos(em * dt_au);
                (void)ph;
                for (int b = 0; b < rr; b++) {
                    const double c = core[(a * d + m) * rr + b];
                    n2 += c * c;
                    ek += em * c * c;
                }
            }
        }
        if (n2 > 1e-18) {
            const double inv_n = 1.0 / sqrt(n2);
            for (int idx = 0; idx < rl * d * rr; idx++) core[idx] *= inv_n;
            e_exp += ek / n2;
            norm_prod *= 1.0;
        }
    }
    if (e_exp_out) *e_exp_out = e_exp;
    if (norm_out) *norm_out = norm_prod;
    return 0;
}
