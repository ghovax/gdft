/* Native C11 float64 Phaseless Auxiliary-Field Quantum Monte Carlo (AFQMC). */
#include "gdft/gdft_afqmc.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_gpu.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_rng.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    double re;
    double im;
} afqmc_c128;

typedef struct {
    const gdft_blas *blas;
    const gdft_afqmc_in *in;
    const gdft_afqmc_cfg *cfg;
    gdft_gpu_dev *gpu_dev;
    int64_t nmo;
    int64_t nchol;
    int64_t na;
    int64_t nb;
    int64_t n_det;
    int multi_det;
    int spin_sym;
    int has_chol_im;
    int chol_sym;
    int psi_a_eye;
    int psi_b_eye;
    double e0;
    double e_trial;
    double sqrt_dt;
    double e_cap;
    double *v_bar;
    double *p1;
    double *h1_a;
    double *h1_b;
    double *l_a_re;
    double *l_a_im;
    double *l_b_re;
    double *l_b_im;
    double *psi_a_buf;
    double *psi_b_buf;
    double *chol_pack_re;
} afqmc_ctx;

static inline afqmc_c128 c_make(double re, double im) { return (afqmc_c128) { re, im }; }

static inline afqmc_c128 c_add(afqmc_c128 a, afqmc_c128 b) { return c_make(a.re + b.re, a.im + b.im); }

static inline afqmc_c128 c_sub(afqmc_c128 a, afqmc_c128 b) { return c_make(a.re - b.re, a.im - b.im); }

static inline afqmc_c128 c_mul(afqmc_c128 a, afqmc_c128 b) {
    return c_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

static inline afqmc_c128 c_div(afqmc_c128 a, afqmc_c128 b) {
    const double d = b.re * b.re + b.im * b.im;
    return c_make((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}

static inline double c_abs(afqmc_c128 a) { return hypot(a.re, a.im); }

static void afqmc_dgemm_batch(const afqmc_ctx *ctx, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, int64_t sa, const double *b, int64_t ldb, int64_t sb, double beta, double *c,
    int64_t ldc, int64_t sc, int64_t batch) {
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0)
        return;
    if (ctx->gpu_dev && batch > 1) {
        const size_t sz_a = (size_t)(sa > 0 ? sa * batch : (ta == NO_TRANS ? m : k) * lda) * sizeof(double);
        const size_t sz_b = (size_t)(sb > 0 ? sb * batch : (tb == NO_TRANS ? k : n) * ldb) * sizeof(double);
        const size_t sz_c = (size_t)(sc * batch) * sizeof(double);
        gdft_gpu_buf *ga = NULL, *gb = NULL, *gc = NULL;
        if (gdft_gpu_alloc(ctx->gpu_dev, sz_a, &ga) == GDFT_GPU_OK &&
            gdft_gpu_alloc(ctx->gpu_dev, sz_b, &gb) == GDFT_GPU_OK &&
            gdft_gpu_alloc(ctx->gpu_dev, sz_c, &gc) == GDFT_GPU_OK) {
            int ok = gdft_gpu_upload(ctx->gpu_dev, ga, a, sz_a) == GDFT_GPU_OK &&
                gdft_gpu_upload(ctx->gpu_dev, gb, b, sz_b) == GDFT_GPU_OK;
            if (ok && beta != 0.0)
                ok = gdft_gpu_upload(ctx->gpu_dev, gc, c, sz_c) == GDFT_GPU_OK;
            if (ok && gdft_gpu_dgemm_strided_batched(ctx->gpu_dev, ta == TRANS, tb == TRANS, m, n, k, alpha, ga, lda,
                sa, gb, ldb, sb, beta, gc, ldc, sc, batch) == GDFT_GPU_OK &&
                gdft_gpu_download(ctx->gpu_dev, c, gc, sz_c) == GDFT_GPU_OK) {
                gdft_gpu_free(ctx->gpu_dev, ga);
                gdft_gpu_free(ctx->gpu_dev, gb);
                gdft_gpu_free(ctx->gpu_dev, gc);
                return;
            }
        }
        if (ga)
            gdft_gpu_free(ctx->gpu_dev, ga);
        if (gb)
            gdft_gpu_free(ctx->gpu_dev, gb);
        if (gc)
            gdft_gpu_free(ctx->gpu_dev, gc);
    }
    for (int64_t g = 0; g < batch; g++) {
        ctx->blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a + g * sa, lda, b + g * sb, ldb, beta, c + g * sc, ldc);
    }
}

static void afqmc_cgemm(const gdft_blas *blas, int ta, int tb, int64_t m, int64_t n, int64_t k, const double *a_re,
    const double *a_im, int64_t lda, const double *b_re, const double *b_im, int64_t ldb, double *c_re, double *c_im,
    int64_t ldc) {
    blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, 1.0, a_re, lda, b_re, ldb, 0.0, c_re, ldc);
    if (a_im && b_im)
        blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, -1.0, a_im, lda, b_im, ldb, 1.0, c_re, ldc);
    if (c_im) {
        if (a_re && b_im) {
            blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, 1.0, a_re, lda, b_im, ldb, 0.0, c_im, ldc);
            if (a_im)
                blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, 1.0, a_im, lda, b_re, ldb, 1.0, c_im, ldc);
        } else if (a_im) {
            blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, 1.0, a_im, lda, b_re, ldb, 0.0, c_im, ldc);
        } else {
            for (int64_t i = 0; i < m; i++)
                memset(c_im + i * ldc, 0, (size_t)n * sizeof(double));
        }
    }
}

/* Complex N x N LU with partial pivoting: computes det(M) and optionally inv(M). Returns 1 if singular. */
static int afqmc_clu_inv(int64_t n, const double *m_re, const double *m_im, double cut, afqmc_c128 *det_out,
    double *inv_re, double *inv_im) {
    if (n == 0) {
        *det_out = c_make(1.0, 0.0);
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *ar = gdft_take((size_t)(n * n) * sizeof(double));
    double *ai = gdft_take((size_t)(n * n) * sizeof(double));
    int64_t *piv = gdft_take((size_t)n * sizeof(int64_t));
    memcpy(ar, m_re, (size_t)(n * n) * sizeof(double));
    if (m_im)
        memcpy(ai, m_im, (size_t)(n * n) * sizeof(double));
    else
        memset(ai, 0, (size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        piv[i] = i;

    int sign = 1;
    for (int64_t k = 0; k < n; k++) {
        int64_t best = k;
        double best_v = hypot(ar[k * n + k], ai[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            const double v = hypot(ar[i * n + k], ai[i * n + k]);
            if (v > best_v) {
                best_v = v;
                best = i;
            }
        }
        if (best_v <= cut) {
            *det_out = c_make(0.0, 0.0);
            gdft_arena_free(mk);
            return 1;
        }
        if (best != k) {
            sign = -sign;
            const int64_t tp = piv[k];
            piv[k] = piv[best];
            piv[best] = tp;
            for (int64_t j = 0; j < n; j++) {
                double t = ar[k * n + j];
                ar[k * n + j] = ar[best * n + j];
                ar[best * n + j] = t;
                t = ai[k * n + j];
                ai[k * n + j] = ai[best * n + j];
                ai[best * n + j] = t;
            }
        }
        const afqmc_c128 pval = c_make(ar[k * n + k], ai[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            const afqmc_c128 f = c_div(c_make(ar[i * n + k], ai[i * n + k]), pval);
            ar[i * n + k] = f.re;
            ai[i * n + k] = f.im;
            for (int64_t j = k + 1; j < n; j++) {
                const afqmc_c128 u = c_make(ar[k * n + j], ai[k * n + j]);
                const afqmc_c128 prod = c_mul(f, u);
                ar[i * n + j] -= prod.re;
                ai[i * n + j] -= prod.im;
            }
        }
    }

    afqmc_c128 det = c_make((double)sign, 0.0);
    for (int64_t k = 0; k < n; k++)
        det = c_mul(det, c_make(ar[k * n + k], ai[k * n + k]));
    *det_out = det;

    if (inv_re && inv_im) {
        double *yr = gdft_take((size_t)n * sizeof(double));
        double *yi = gdft_take((size_t)n * sizeof(double));
        for (int64_t col = 0; col < n; col++) {
            for (int64_t i = 0; i < n; i++) {
                yr[i] = (piv[i] == col) ? 1.0 : 0.0;
                yi[i] = 0.0;
            }
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j < i; j++) {
                    const afqmc_c128 l = c_make(ar[i * n + j], ai[i * n + j]);
                    const afqmc_c128 y = c_make(yr[j], yi[j]);
                    const afqmc_c128 p = c_mul(l, y);
                    yr[i] -= p.re;
                    yi[i] -= p.im;
                }
            }
            for (int64_t i = n - 1; i >= 0; i--) {
                for (int64_t j = i + 1; j < n; j++) {
                    const afqmc_c128 u = c_make(ar[i * n + j], ai[i * n + j]);
                    const afqmc_c128 x = c_make(inv_re[j * n + col], inv_im[j * n + col]);
                    const afqmc_c128 p = c_mul(u, x);
                    yr[i] -= p.re;
                    yi[i] -= p.im;
                }
                const afqmc_c128 sol = c_div(c_make(yr[i], yi[i]), c_make(ar[i * n + i], ai[i * n + i]));
                inv_re[i * n + col] = sol.re;
                inv_im[i * n + col] = sol.im;
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Two-pass complex Modified Gram-Schmidt orthogonalization on column-stored (m, n) walker matrix. */
static void afqmc_cmgs(int64_t m, int64_t n, double *q_re, double *q_im, double cut) {
    for (int64_t j = 0; j < n; j++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t i = 0; i < j; i++) {
                double dot_re = 0.0, dot_im = 0.0;
                for (int64_t p = 0; p < m; p++) {
                    const double ar = q_re[p * n + i], ai = q_im[p * n + i];
                    const double br = q_re[p * n + j], bi = q_im[p * n + j];
                    dot_re += ar * br + ai * bi;
                    dot_im += ar * bi - ai * br;
                }
                for (int64_t p = 0; p < m; p++) {
                    const double ar = q_re[p * n + i], ai = q_im[p * n + i];
                    q_re[p * n + j] -= ar * dot_re - ai * dot_im;
                    q_im[p * n + j] -= ar * dot_im + ai * dot_re;
                }
            }
        }
        double nrm2 = 0.0;
        for (int64_t p = 0; p < m; p++) {
            const double br = q_re[p * n + j], bi = q_im[p * n + j];
            nrm2 += br * br + bi * bi;
        }
        const double nrm = sqrt(nrm2);
        if (nrm > cut) {
            const double inv = 1.0 / nrm;
            for (int64_t p = 0; p < m; p++) {
                q_re[p * n + j] *= inv;
                q_im[p * n + j] *= inv;
            }
        }
    }
}

/* Exact SVD of small n x n complex matrix M = U diag(sig) V^H via Hermitian eigendecomposition of M^H M. */
static int afqmc_csvd_small(const gdft_blas *blas, int64_t n, const double *m_re, const double *m_im, double cut,
    double orth_cut, double lu_pivot_cut, double *u_re, double *u_im, double *sig, double *v_re, double *v_im,
    afqmc_c128 *phase_out) {
    const gdft_mark mk = gdft_arena_mark();
    double *gram_re = gdft_take((size_t)(n * n) * sizeof(double));
    double *gram_im = gdft_take((size_t)(n * n) * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            double sr = 0.0, si = 0.0;
            for (int64_t k = 0; k < n; k++) {
                const double ar = m_re[k * n + i], ai = m_im ? m_im[k * n + i] : 0.0;
                const double br = m_re[k * n + j], bi = m_im ? m_im[k * n + j] : 0.0;
                sr += ar * br + ai * bi;
                si += ar * bi - ai * br;
            }
            gram_re[i * n + j] = sr;
            gram_im[i * n + j] = si;
        }
    }
    const int rc = gdft_zheev(blas, n, gram_re, gram_im, w, v_re, v_im);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    /* Compute U columns for positive singular values, then complete nullspace columns via MGS. */
    memset(u_re, 0, (size_t)(n * n) * sizeof(double));
    memset(u_im, 0, (size_t)(n * n) * sizeof(double));
    for (int64_t j = 0; j < n; j++) {
        sig[j] = (w[j] > 0.0) ? sqrt(w[j]) : 0.0;
        if (sig[j] > cut) {
            const double inv = 1.0 / sig[j];
            for (int64_t i = 0; i < n; i++) {
                double sr = 0.0, si = 0.0;
                for (int64_t k = 0; k < n; k++) {
                    const double mr = m_re[i * n + k], mi = m_im ? m_im[i * n + k] : 0.0;
                    const double vr = v_re[k * n + j], vi = v_im[k * n + j];
                    sr += mr * vr - mi * vi;
                    si += mr * vi + mi * vr;
                }
                u_re[i * n + j] = sr * inv;
                u_im[i * n + j] = si * inv;
            }
        }
    }
    for (int64_t j = 0; j < n; j++) {
        if (sig[j] > cut)
            continue;
        for (int64_t cand = 0; cand < n; cand++) {
            for (int64_t i = 0; i < n; i++) {
                u_re[i * n + j] = (i == cand) ? 1.0 : 0.0;
                u_im[i * n + j] = 0.0;
            }
            for (int64_t prev = 0; prev < n; prev++) {
                if (prev == j || (prev > j && sig[prev] <= cut))
                    continue;
                double dr = 0.0, di = 0.0;
                for (int64_t i = 0; i < n; i++) {
                    const double pr = u_re[i * n + prev], pi = u_im[i * n + prev];
                    const double qr = u_re[i * n + j], qi = u_im[i * n + j];
                    dr += pr * qr + pi * qi;
                    di += pr * qi - pi * qr;
                }
                for (int64_t i = 0; i < n; i++) {
                    const double pr = u_re[i * n + prev], pi = u_im[i * n + prev];
                    u_re[i * n + j] -= pr * dr - pi * di;
                    u_im[i * n + j] -= pr * di + pi * dr;
                }
            }
            double nrm2 = 0.0;
            for (int64_t i = 0; i < n; i++)
                nrm2 += u_re[i * n + j] * u_re[i * n + j] + u_im[i * n + j] * u_im[i * n + j];
            if (sqrt(nrm2) > orth_cut) {
                const double inv = 1.0 / sqrt(nrm2);
                for (int64_t i = 0; i < n; i++) {
                    u_re[i * n + j] *= inv;
                    u_im[i * n + j] *= inv;
                }
                break;
            }
        }
    }
    afqmc_c128 det_u = c_make(1.0, 0.0), det_v = c_make(1.0, 0.0);
    afqmc_clu_inv(n, u_re, u_im, lu_pivot_cut, &det_u, NULL, NULL);
    afqmc_clu_inv(n, v_re, v_im, lu_pivot_cut, &det_v, NULL, NULL);
    /* det(U) * det(V^H) = det(U) * conj(det(V)) */
    *phase_out = c_mul(det_u, c_make(det_v.re, -det_v.im));
    gdft_arena_free(mk);
    return 0;
}

/* Compute exact trial 1-RDM G_T = G_{T,a} + G_{T,b} for mean-field background subtraction. */
static void afqmc_trial_rdm(const afqmc_ctx *ctx, double *g_tot) {
    const int64_t m = ctx->nmo;
    memset(g_tot, 0, (size_t)(m * m) * sizeof(double));
    if (!ctx->multi_det) {
        if (ctx->na > 0)
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, ctx->na, 1.0, ctx->psi_a_buf, ctx->na, ctx->psi_a_buf,
                ctx->na, 1.0, g_tot, m);
        if (ctx->nb > 0)
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, ctx->nb, 1.0, ctx->psi_b_buf, ctx->nb, ctx->psi_b_buf,
                ctx->nb, 1.0, g_tot, m);
        return;
    }
    const gdft_afqmc_in *in = ctx->in;
    double norm2 = 0.0;
    for (int64_t d = 0; d < ctx->n_det; d++)
        norm2 += in->det_c[d] * in->det_c[d];
    const double inv_n2 = norm2 > 0.0 ? 1.0 / norm2 : 1.0;
    /* Diagonal 1-RDM contribution from each determinant (exact for doubly-excited CI/CAS trials). */
    for (int64_t d = 0; d < ctx->n_det; d++) {
        const double w = in->det_c[d] * in->det_c[d] * inv_n2;
        for (int64_t i = 0; i < ctx->na; i++) {
            const int64_t p = in->det_a[d * ctx->na + i];
            g_tot[p * m + p] += w;
        }
        for (int64_t i = 0; i < ctx->nb; i++) {
            const int64_t p = in->det_b[d * ctx->nb + i];
            g_tot[p * m + p] += w;
        }
    }
}

/* Precompute h1_mod, v_bar, E0, P1 = exp(-dt/2 * H_mf), and half-rotated single-det tensors. */
static int afqmc_init_ham(afqmc_ctx *ctx, int need_prop) {
    const gdft_afqmc_in *in = ctx->in;
    const int64_t m = ctx->nmo;
    const int64_t nchol = ctx->nchol;
    const int64_t m2 = m * m;

    if (!ctx->multi_det) {
        if (ctx->na > 0) {
            ctx->psi_a_buf = gdft_take((size_t)(m * ctx->na) * sizeof(double));
            if (in->psi_a) {
                memcpy(ctx->psi_a_buf, in->psi_a, (size_t)(m * ctx->na) * sizeof(double));
                int eye = 1;
                for (int64_t p = 0; p < m && eye; p++)
                    for (int64_t i = 0; i < ctx->na; i++)
                        if (fabs(ctx->psi_a_buf[p * ctx->na + i] - (p == i ? 1.0 : 0.0)) > 1e-14) { eye = 0; break; }
                ctx->psi_a_eye = eye;
            } else {
                memset(ctx->psi_a_buf, 0, (size_t)(m * ctx->na) * sizeof(double));
                for (int64_t i = 0; i < ctx->na; i++)
                    ctx->psi_a_buf[i * ctx->na + i] = 1.0;
                ctx->psi_a_eye = 1;
            }
            ctx->h1_a = gdft_take((size_t)(ctx->na * m) * sizeof(double));
            ctx->blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ctx->na, m, m, 1.0, ctx->psi_a_buf, ctx->na, in->h1, m, 0.0,
                ctx->h1_a, m);
            ctx->l_a_re = gdft_take((size_t)(nchol * ctx->na * m) * sizeof(double));
            for (int64_t g = 0; g < nchol; g++) {
                ctx->blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ctx->na, m, m, 1.0, ctx->psi_a_buf, ctx->na,
                    in->chol_re + g * m2, m, 0.0, ctx->l_a_re + g * ctx->na * m, m);
            }
            if (ctx->has_chol_im) {
                ctx->l_a_im = gdft_take((size_t)(nchol * ctx->na * m) * sizeof(double));
                for (int64_t g = 0; g < nchol; g++) {
                    ctx->blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ctx->na, m, m, 1.0, ctx->psi_a_buf, ctx->na,
                        in->chol_im + g * m2, m, 0.0, ctx->l_a_im + g * ctx->na * m, m);
                }
            }
        }
        if (ctx->nb > 0) {
            if (ctx->spin_sym) {
                ctx->psi_b_buf = ctx->psi_a_buf;
                ctx->psi_b_eye = ctx->psi_a_eye;
                ctx->h1_b = ctx->h1_a;
                ctx->l_b_re = ctx->l_a_re;
                ctx->l_b_im = ctx->l_a_im;
            } else {
                ctx->psi_b_buf = gdft_take((size_t)(m * ctx->nb) * sizeof(double));
                if (in->psi_b) {
                    memcpy(ctx->psi_b_buf, in->psi_b, (size_t)(m * ctx->nb) * sizeof(double));
                    int eye = 1;
                    for (int64_t p = 0; p < m && eye; p++)
                        for (int64_t i = 0; i < ctx->nb; i++)
                            if (fabs(ctx->psi_b_buf[p * ctx->nb + i] - (p == i ? 1.0 : 0.0)) > 1e-14) { eye = 0; break; }
                    ctx->psi_b_eye = eye;
                } else {
                    memset(ctx->psi_b_buf, 0, (size_t)(m * ctx->nb) * sizeof(double));
                    for (int64_t i = 0; i < ctx->nb; i++)
                        ctx->psi_b_buf[i * ctx->nb + i] = 1.0;
                    ctx->psi_b_eye = 1;
                }
                ctx->h1_b = gdft_take((size_t)(ctx->nb * m) * sizeof(double));
                ctx->blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ctx->nb, m, m, 1.0, ctx->psi_b_buf, ctx->nb, in->h1, m,
                    0.0, ctx->h1_b, m);
                ctx->l_b_re = gdft_take((size_t)(nchol * ctx->nb * m) * sizeof(double));
                for (int64_t g = 0; g < nchol; g++) {
                    ctx->blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ctx->nb, m, m, 1.0, ctx->psi_b_buf, ctx->nb,
                        in->chol_re + g * m2, m, 0.0, ctx->l_b_re + g * ctx->nb * m, m);
                }
                if (ctx->has_chol_im) {
                    ctx->l_b_im = gdft_take((size_t)(nchol * ctx->nb * m) * sizeof(double));
                    for (int64_t g = 0; g < nchol; g++) {
                        ctx->blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ctx->nb, m, m, 1.0, ctx->psi_b_buf, ctx->nb,
                            in->chol_im + g * m2, m, 0.0, ctx->l_b_im + g * ctx->nb * m, m);
                    }
                }
            }
        }
    }

    if (!need_prop)
        return GDFT_OK;

    int is_sym = !ctx->has_chol_im;
    for (int64_t g = 0; g < nchol && is_sym; g++) {
        const double *lg = in->chol_re + g * m2;
        for (int64_t p = 0; p < m && is_sym; p++)
            for (int64_t q = p + 1; q < m; q++)
                if (fabs(lg[p * m + q] - lg[q * m + p]) > 1e-13) { is_sym = 0; break; }
    }
    ctx->chol_sym = is_sym;
    if (is_sym) {
        const int64_t mp = (m * (m + 1)) / 2;
        ctx->chol_pack_re = gdft_take((size_t)(nchol * mp) * sizeof(double));
        if (!ctx->chol_pack_re)
            return -1;
        for (int64_t g = 0; g < nchol; g++) {
            const double *lg = in->chol_re + g * m2;
            double *dst = ctx->chol_pack_re + g * mp;
            int64_t idx = 0;
            for (int64_t p = 0; p < m; p++) {
                memcpy(dst + idx, lg + p * m + p, (size_t)(m - p) * sizeof(double));
                idx += m - p;
            }
        }
    }

    ctx->v_bar = gdft_take((size_t)nchol * sizeof(double));
    ctx->p1 = gdft_take((size_t)m2 * sizeof(double));
    const gdft_mark mk2 = gdft_arena_mark();
    double *g_tot = gdft_take((size_t)m2 * sizeof(double));
    double *h_mf = gdft_take((size_t)m2 * sizeof(double));
    double *evals = gdft_take((size_t)m * sizeof(double));
    double *evecs = gdft_take((size_t)m2 * sizeof(double));
    double *tmp = gdft_take((size_t)m2 * sizeof(double));
    if (!ctx->v_bar || !ctx->p1 || !g_tot || !h_mf || !evals || !evecs || !tmp) { gdft_arena_free(mk2); return -1; }
    afqmc_trial_rdm(ctx, g_tot);

    /* h_mf = h1 - 0.5 * sum_g (L^g)^2 + sum_g v_bar_g L^g */
    memcpy(h_mf, in->h1, (size_t)m2 * sizeof(double));
    double vb_sq = 0.0;
    for (int64_t g = 0; g < nchol; g++) {
        const double *lg = in->chol_re + g * m2;
        double vb = 0.0;
        for (int64_t pq = 0; pq < m2; pq++)
            vb += g_tot[pq] * lg[pq];
        ctx->v_bar[g] = vb;
        vb_sq += vb * vb;
        ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, m, -0.5, lg, m, lg, m, 1.0, h_mf, m);
        if (ctx->has_chol_im) {
            const double *li = in->chol_im + g * m2;
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, m, 0.5, li, m, li, m, 1.0, h_mf, m);
        }
        for (int64_t pq = 0; pq < m2; pq++)
            h_mf[pq] += vb * lg[pq];
    }
    ctx->e0 = in->enuc - 0.5 * vb_sq;

    /* Symmetrize h_mf numerically and compute exact P1 = U diag(exp(-0.5 * dt * eps)) U^T. */
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = i + 1; j < m; j++) {
            const double s = 0.5 * (h_mf[i * m + j] + h_mf[j * m + i]);
            h_mf[i * m + j] = s;
            h_mf[j * m + i] = s;
        }
    }
    const int rc = gdft_eigh_cols(ctx->blas, m, h_mf, evals, evecs);
    if (rc != 0) {
        gdft_arena_free(mk2);
        return GDFT_ERR_RUNTIME;
    }
    const double half_dt = 0.5 * ctx->cfg->dt;
    for (int64_t i = 0; i < m; i++) {
        for (int64_t k = 0; k < m; k++)
            tmp[i * m + k] = evecs[i * m + k] * exp(-half_dt * evals[k]);
    }
    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, m, 1.0, tmp, m, evecs, m, 0.0, ctx->p1, m);
    gdft_arena_free(mk2);
    return GDFT_OK;
}

enum {
    AFQMC_EVAL_FB = 1u,
    AFQMC_EVAL_E = 2u,
};

/* Compute exact <D_d | H | Phi> and <D_d | v_g | Phi> for a nonsingular determinant block. */
static void afqmc_det_nonsing(const afqmc_ctx *ctx, int64_t na, int64_t nb, const double *h1_a, const double *h1_b,
    const double *la_re, const double *la_im, const double *lb_re, const double *lb_im, const double *wa_re,
    const double *wa_im, const double *wb_re, const double *wb_im, afqmc_c128 ovlp, unsigned eval_flags,
    double *fb_re, double *fb_im, afqmc_c128 *he_out) {
    const int want_fb = (eval_flags & AFQMC_EVAL_FB) != 0, want_e = (eval_flags & AFQMC_EVAL_E) != 0;
    const int64_t m = ctx->nmo;
    const int64_t nchol = ctx->nchol;
    const gdft_mark mk = gdft_arena_mark();

    if (want_fb && !want_e) {
        double *vr = gdft_take((size_t)nchol * sizeof(double));
        double *vi = gdft_take((size_t)nchol * sizeof(double));
        memset(vr, 0, (size_t)nchol * sizeof(double));
        memset(vi, 0, (size_t)nchol * sizeof(double));
        if (na > 0) {
            const int64_t nam = na * m;
            double *wt_re = gdft_take((size_t)nam * sizeof(double));
            double *wt_im = gdft_take((size_t)nam * sizeof(double));
            for (int64_t q = 0; q < m; q++)
                for (int64_t i = 0; i < na; i++) {
                    wt_re[i * m + q] = wa_re[q * na + i];
                    wt_im[i * m + q] = wa_im[q * na + i];
                }
            const double sc = (ctx->spin_sym && !ctx->multi_det && nb == na) ? 2.0 : 1.0;
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nam, sc, la_re, nam, wt_re, 1, 1.0, vr, 1);
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nam, sc, la_re, nam, wt_im, 1, 1.0, vi, 1);
            if (la_im) {
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nam, -sc, la_im, nam, wt_im, 1, 1.0, vr, 1);
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nam, sc, la_im, nam, wt_re, 1, 1.0, vi, 1);
            }
        }
        if (nb > 0 && !(ctx->spin_sym && !ctx->multi_det && nb == na)) {
            const int64_t nbm = nb * m;
            double *wt_re = gdft_take((size_t)nbm * sizeof(double));
            double *wt_im = gdft_take((size_t)nbm * sizeof(double));
            for (int64_t q = 0; q < m; q++)
                for (int64_t i = 0; i < nb; i++) {
                    wt_re[i * m + q] = wb_re[q * nb + i];
                    wt_im[i * m + q] = wb_im[q * nb + i];
                }
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nbm, 1.0, lb_re, nbm, wt_re, 1, 1.0, vr, 1);
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nbm, 1.0, lb_re, nbm, wt_im, 1, 1.0, vi, 1);
            if (lb_im) {
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nbm, -1.0, lb_im, nbm, wt_im, 1, 1.0, vr, 1);
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nchol, 1, nbm, 1.0, lb_im, nbm, wt_re, 1, 1.0, vi, 1);
            }
        }
        for (int64_t g = 0; g < nchol; g++) {
            const afqmc_c128 c = c_mul(ovlp, c_make(vr[g], vi[g]));
            fb_re[g] += c.re;
            fb_im[g] += c.im;
        }
        gdft_arena_free(mk);
        return;
    }

    afqmc_c128 e1 = c_make(0.0, 0.0);
    if (na > 0) {
        for (int64_t i = 0; i < na; i++)
            for (int64_t q = 0; q < m; q++) {
                e1.re += h1_a[i * m + q] * wa_re[q * na + i];
                e1.im += h1_a[i * m + q] * wa_im[q * na + i];
            }
    }
    if (nb > 0) {
        for (int64_t i = 0; i < nb; i++)
            for (int64_t q = 0; q < m; q++) {
                e1.re += h1_b[i * m + q] * wb_re[q * nb + i];
                e1.im += h1_b[i * m + q] * wb_im[q * nb + i];
            }
    }

    const int sym_ab = (ctx->spin_sym && !ctx->multi_det && nb == na && na > 0);
    double *xa_re = na > 0 ? gdft_take((size_t)(nchol * na * na) * sizeof(double)) : NULL;
    double *xa_im = na > 0 ? gdft_take((size_t)(nchol * na * na) * sizeof(double)) : NULL;
    double *xb_re = (nb > 0 && !sym_ab) ? gdft_take((size_t)(nchol * nb * nb) * sizeof(double)) : NULL;
    double *xb_im = (nb > 0 && !sym_ab) ? gdft_take((size_t)(nchol * nb * nb) * sizeof(double)) : NULL;

    if (na > 0) {
        if (ctx->gpu_dev) {
            afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, na, na, m, 1.0, la_re, m, na * m, wa_re, na, 0, 0.0, xa_re, na,
                na * na, nchol);
            afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, na, na, m, 1.0, la_re, m, na * m, wa_im, na, 0, 0.0, xa_im, na,
                na * na, nchol);
            if (la_im) {
                afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, na, na, m, -1.0, la_im, m, na * m, wa_im, na, 0, 1.0, xa_re,
                    na, na * na, nchol);
                afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, na, na, m, 1.0, la_im, m, na * m, wa_re, na, 0, 1.0, xa_im,
                    na, na * na, nchol);
            }
        } else {
            afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, nchol * na, na, m, la_re, la_im, m, wa_re, wa_im, na, xa_re,
                xa_im, na);
        }
    }
    if (nb > 0 && !sym_ab) {
        if (ctx->gpu_dev) {
            afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, nb, nb, m, 1.0, lb_re, m, nb * m, wb_re, nb, 0, 0.0, xb_re, nb,
                nb * nb, nchol);
            afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, nb, nb, m, 1.0, lb_re, m, nb * m, wb_im, nb, 0, 0.0, xb_im, nb,
                nb * nb, nchol);
            if (lb_im) {
                afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, nb, nb, m, -1.0, lb_im, m, nb * m, wb_im, nb, 0, 1.0, xb_re,
                    nb, nb * nb, nchol);
                afqmc_dgemm_batch(ctx, NO_TRANS, NO_TRANS, nb, nb, m, 1.0, lb_im, m, nb * m, wb_re, nb, 0, 1.0, xb_im,
                    nb, nb * nb, nchol);
            }
        } else {
            afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, nchol * nb, nb, m, lb_re, lb_im, m, wb_re, wb_im, nb, xb_re,
                xb_im, nb);
        }
    }

    afqmc_c128 ej = c_make(0.0, 0.0), ek = c_make(0.0, 0.0);
    for (int64_t g = 0; g < nchol; g++) {
        afqmc_c128 tr_a = c_make(0.0, 0.0), tr_b = c_make(0.0, 0.0);
        if (na > 0) {
            const double *xr = xa_re + g * na * na;
            const double *xi = xa_im + g * na * na;
            afqmc_c128 ek_a = c_make(0.0, 0.0);
            for (int64_t i = 0; i < na; i++) {
                tr_a.re += xr[i * na + i];
                tr_a.im += xi[i * na + i];
                for (int64_t j = 0; j < na; j++) {
                    const afqmc_c128 a = c_make(xr[i * na + j], xi[i * na + j]);
                    const afqmc_c128 b = c_make(xr[j * na + i], xi[j * na + i]);
                    ek_a = c_sub(ek_a, c_mul(a, b));
                }
            }
            if (sym_ab) {
                tr_b = tr_a;
                ek = c_add(ek, c_make(2.0 * ek_a.re, 2.0 * ek_a.im));
            } else {
                ek = c_add(ek, ek_a);
            }
        }
        if (nb > 0 && !sym_ab) {
            const double *xr = xb_re + g * nb * nb;
            const double *xi = xb_im + g * nb * nb;
            for (int64_t i = 0; i < nb; i++) {
                tr_b.re += xr[i * nb + i];
                tr_b.im += xi[i * nb + i];
                for (int64_t j = 0; j < nb; j++) {
                    const afqmc_c128 a = c_make(xr[i * nb + j], xi[i * nb + j]);
                    const afqmc_c128 b = c_make(xr[j * nb + i], xi[j * nb + i]);
                    ek = c_sub(ek, c_mul(a, b));
                }
            }
        }
        const afqmc_c128 tr_tot = c_add(tr_a, tr_b);
        ej = c_add(ej, c_mul(tr_tot, tr_tot));
        if (want_fb) {
            const afqmc_c128 c = c_mul(ovlp, tr_tot);
            fb_re[g] += c.re;
            fb_im[g] += c.im;
        }
    }
    const afqmc_c128 el = c_make(ctx->in->enuc + e1.re + 0.5 * (ej.re + ek.re), e1.im + 0.5 * (ej.im + ek.im));
    *he_out = c_add(*he_out, c_mul(ovlp, el));
    gdft_arena_free(mk);
}

/* Helper: bilinear contraction u^T A v for complex vectors u, v and real/complex matrix A(m, m). */
static afqmc_c128 afqmc_quad_form(int64_t m, const double *u_re, const double *u_im, const double *a_re,
    const double *a_im, const double *v_re, const double *v_im) {
    double sr = 0.0, si = 0.0;
    for (int64_t p = 0; p < m; p++) {
        const double ur = u_re[p], ui = u_im[p];
        double avr = 0.0, avi = 0.0;
        const double *ar = a_re + p * m;
        const double *ai = a_im ? a_im + p * m : NULL;
        for (int64_t q = 0; q < m; q++) {
            const double vr = v_re[q], vi = v_im[q];
            if (ai) {
                avr += ar[q] * vr - ai[q] * vi;
                avi += ar[q] * vi + ai[q] * vr;
            } else {
                avr += ar[q] * vr;
                avi += ar[q] * vi;
            }
        }
        sr += ur * avr - ui * avi;
        si += ur * avi + ui * avr;
    }
    return c_make(sr, si);
}

/* Accumulate nonzero-mode Green's function G0(p, q) = sum_{k: s[k] > cut} (1/s[k]) U^*_{i,k} (Phi V)_{q,k}. */
static void afqmc_sing_g0(int64_t m, int64_t n, const int64_t *idx, const double *u_re, const double *u_im,
    const double *sig, const double *v_re, const double *v_im, const double *p_re, const double *p_im, double cut,
    double *g_re, double *g_im) {
    for (int64_t k = 0; k < n; k++) {
        if (sig[k] <= cut)
            continue;
        const double invs = 1.0 / sig[k];
        for (int64_t i = 0; i < n; i++) {
            const int64_t r = idx[i];
            const afqmc_c128 uc = c_make(u_re[i * n + k] * invs, -u_im[i * n + k] * invs);
            for (int64_t q = 0; q < m; q++) {
                double vr = 0.0, vi = 0.0;
                for (int64_t j = 0; j < n; j++) {
                    const double pr = p_re[q * n + j], pi = p_im ? p_im[q * n + j] : 0.0;
                    vr += pr * v_re[j * n + k] - pi * v_im[j * n + k];
                    vi += pr * v_im[j * n + k] + pi * v_re[j * n + k];
                }
                const afqmc_c128 prod = c_mul(uc, c_make(vr, vi));
                g_re[r * m + q] += prod.re;
                g_im[r * m + q] += prod.im;
            }
        }
    }
}

/* Build rotated zero-mode vectors u (from tilde_D^*) and v (from tilde_Phi) of length m. */
static void afqmc_sing_mode(int64_t m, int64_t n, int64_t kz, const int64_t *idx, const double *u_re,
    const double *u_im, const double *v_re, const double *v_im, const double *p_re, const double *p_im, double *out_ur,
    double *out_ui, double *out_vr, double *out_vi) {
    memset(out_ur, 0, (size_t)m * sizeof(double));
    memset(out_ui, 0, (size_t)m * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        out_ur[idx[i]] = u_re[i * n + kz];
        out_ui[idx[i]] = -u_im[i * n + kz];
    }
    for (int64_t q = 0; q < m; q++) {
        double sr = 0.0, si = 0.0;
        for (int64_t j = 0; j < n; j++) {
            const double pr = p_re[q * n + j], pi = p_im ? p_im[q * n + j] : 0.0;
            const double vr = v_re[j * n + kz], vi = v_im[j * n + kz];
            sr += pr * vr - pi * vi;
            si += pr * vi + pi * vr;
        }
        out_vr[q] = sr;
        out_vi[q] = si;
    }
}

/* Nullity-1 singular determinant contribution to <D_d | v_g | Phi> and <D_d | H | Phi>. */
static void afqmc_det_sing1(const afqmc_ctx *ctx, int spin_z, int64_t kz, const int64_t *idx_a, const int64_t *idx_b,
    const double *ua_re, const double *ua_im, const double *sa, const double *va_re, const double *va_im,
    const double *ub_re, const double *ub_im, const double *sb, const double *vb_re, const double *vb_im,
    const double *pa_re, const double *pa_im, const double *pb_re, const double *pb_im, afqmc_c128 pref,
    unsigned eval_flags, double *fb_re, double *fb_im, afqmc_c128 *he_out) {
    const int want_fb = (eval_flags & AFQMC_EVAL_FB) != 0, want_e = (eval_flags & AFQMC_EVAL_E) != 0;
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb, nchol = ctx->nchol, m2 = m * m;
    const double cut = ctx->cfg->ovlp_cut;
    const gdft_mark mk = gdft_arena_mark();
    double *u1_re = gdft_take((size_t)m * sizeof(double));
    double *u1_im = gdft_take((size_t)m * sizeof(double));
    double *v1_re = gdft_take((size_t)m * sizeof(double));
    double *v1_im = gdft_take((size_t)m * sizeof(double));

    if (spin_z == 0)
        afqmc_sing_mode(m, na, kz, idx_a, ua_re, ua_im, va_re, va_im, pa_re, pa_im, u1_re, u1_im, v1_re, v1_im);
    else
        afqmc_sing_mode(m, nb, kz, idx_b, ub_re, ub_im, vb_re, vb_im, pb_re, pb_im, u1_re, u1_im, v1_re, v1_im);

    if (want_fb) {
        for (int64_t g = 0; g < nchol; g++) {
            const double *lr = ctx->in->chol_re + g * m2;
            const double *li = ctx->has_chol_im ? ctx->in->chol_im + g * m2 : NULL;
            const afqmc_c128 qv = c_mul(pref, afqmc_quad_form(m, u1_re, u1_im, lr, li, v1_re, v1_im));
            fb_re[g] += qv.re;
            fb_im[g] += qv.im;
        }
    }
    if (want_e) {
        double *gz_re = gdft_take((size_t)m2 * sizeof(double));
        double *gz_im = gdft_take((size_t)m2 * sizeof(double));
        double *go_re = gdft_take((size_t)m2 * sizeof(double));
        double *go_im = gdft_take((size_t)m2 * sizeof(double));
        memset(gz_re, 0, (size_t)m2 * sizeof(double));
        memset(gz_im, 0, (size_t)m2 * sizeof(double));
        memset(go_re, 0, (size_t)m2 * sizeof(double));
        memset(go_im, 0, (size_t)m2 * sizeof(double));
        if (na > 0)
            afqmc_sing_g0(m, na, idx_a, ua_re, ua_im, sa, va_re, va_im, pa_re, pa_im, cut, spin_z == 0 ? gz_re : go_re,
                spin_z == 0 ? gz_im : go_im);
        if (nb > 0)
            afqmc_sing_g0(m, nb, idx_b, ub_re, ub_im, sb, vb_re, vb_im, pb_re, pb_im, cut, spin_z == 1 ? gz_re : go_re,
                spin_z == 1 ? gz_im : go_im);

        afqmc_c128 acc = afqmc_quad_form(m, u1_re, u1_im, ctx->in->h1, NULL, v1_re, v1_im);
        double *lu_re = gdft_take((size_t)m * sizeof(double));
        double *lu_im = gdft_take((size_t)m * sizeof(double));
        double *lv_re = gdft_take((size_t)m * sizeof(double));
        double *lv_im = gdft_take((size_t)m * sizeof(double));
        for (int64_t g = 0; g < nchol; g++) {
            const double *lr = ctx->in->chol_re + g * m2;
            const double *li = ctx->has_chol_im ? ctx->in->chol_im + g * m2 : NULL;
            const afqmc_c128 q1 = afqmc_quad_form(m, u1_re, u1_im, lr, li, v1_re, v1_im);
            afqmc_c128 trg = c_make(0.0, 0.0);
            for (int64_t pq = 0; pq < m2; pq++) {
                const double gr = gz_re[pq] + go_re[pq], gi = gz_im[pq] + go_im[pq];
                const double ar = lr[pq], ai = li ? li[pq] : 0.0;
                trg.re += ar * gr - ai * gi;
                trg.im += ar * gi + ai * gr;
            }
            acc = c_add(acc, c_mul(q1, trg));
            for (int64_t q = 0; q < m; q++) {
                double sr = 0.0, si = 0.0, tr = 0.0, ti = 0.0;
                for (int64_t p = 0; p < m; p++) {
                    const double ar = lr[p * m + q], ai = li ? li[p * m + q] : 0.0;
                    sr += u1_re[p] * ar - u1_im[p] * ai;
                    si += u1_re[p] * ai + u1_im[p] * ar;
                    const double br = lr[q * m + p], bi = li ? li[q * m + p] : 0.0;
                    tr += br * v1_re[p] - bi * v1_im[p];
                    ti += br * v1_im[p] + bi * v1_re[p];
                }
                lu_re[q] = sr;
                lu_im[q] = si;
                lv_re[q] = tr;
                lv_im[q] = ti;
            }
            for (int64_t r = 0; r < m; r++) {
                for (int64_t q = 0; q < m; q++) {
                    const afqmc_c128 a = c_make(lu_re[q], lu_im[q]);
                    const afqmc_c128 b = c_make(gz_re[r * m + q], gz_im[r * m + q]);
                    const afqmc_c128 c = c_make(lv_re[r], lv_im[r]);
                    acc = c_sub(acc, c_mul(c_mul(a, b), c));
                }
            }
        }
        *he_out = c_add(*he_out, c_mul(pref, acc));
    }
    gdft_arena_free(mk);
}

/* Nullity-2 singular determinant contribution to <D_d | H | Phi> via two-body Wick contraction. */
static void afqmc_det_sing2(const afqmc_ctx *ctx, int za_cnt, int zb_cnt, const int64_t za_idx[2],
    const int64_t zb_idx[2], const int64_t *idx_a, const int64_t *idx_b, const double *ua_re, const double *ua_im,
    const double *va_re, const double *va_im, const double *ub_re, const double *ub_im, const double *vb_re,
    const double *vb_im, const double *pa_re, const double *pa_im, const double *pb_re, const double *pb_im,
    afqmc_c128 pref, afqmc_c128 *he_out) {
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb, nchol = ctx->nchol, m2 = m * m;
    const int opp = (za_cnt == 1 && zb_cnt == 1);
    const int64_t k1 = (za_cnt >= 1) ? za_idx[0] : zb_idx[0];
    const int64_t k2 = opp ? zb_idx[0] : (za_cnt == 2 ? za_idx[1] : zb_idx[1]);
    const int s1 = (za_cnt >= 1) ? 0 : 1;
    const int s2 = opp ? 1 : s1;
    const gdft_mark mk = gdft_arena_mark();
    double *u1_re = gdft_take((size_t)m * sizeof(double));
    double *u1_im = gdft_take((size_t)m * sizeof(double));
    double *v1_re = gdft_take((size_t)m * sizeof(double));
    double *v1_im = gdft_take((size_t)m * sizeof(double));
    double *u2_re = gdft_take((size_t)m * sizeof(double));
    double *u2_im = gdft_take((size_t)m * sizeof(double));
    double *v2_re = gdft_take((size_t)m * sizeof(double));
    double *v2_im = gdft_take((size_t)m * sizeof(double));

    if (s1 == 0)
        afqmc_sing_mode(m, na, k1, idx_a, ua_re, ua_im, va_re, va_im, pa_re, pa_im, u1_re, u1_im, v1_re, v1_im);
    else
        afqmc_sing_mode(m, nb, k1, idx_b, ub_re, ub_im, vb_re, vb_im, pb_re, pb_im, u1_re, u1_im, v1_re, v1_im);
    if (s2 == 0)
        afqmc_sing_mode(m, na, k2, idx_a, ua_re, ua_im, va_re, va_im, pa_re, pa_im, u2_re, u2_im, v2_re, v2_im);
    else
        afqmc_sing_mode(m, nb, k2, idx_b, ub_re, ub_im, vb_re, vb_im, pb_re, pb_im, u2_re, u2_im, v2_re, v2_im);

    afqmc_c128 acc = c_make(0.0, 0.0);
    for (int64_t g = 0; g < nchol; g++) {
        const double *lr = ctx->in->chol_re + g * m2;
        const double *li = ctx->has_chol_im ? ctx->in->chol_im + g * m2 : NULL;
        const afqmc_c128 q11 = afqmc_quad_form(m, u1_re, u1_im, lr, li, v1_re, v1_im);
        const afqmc_c128 q22 = afqmc_quad_form(m, u2_re, u2_im, lr, li, v2_re, v2_im);
        acc = c_add(acc, c_mul(q11, q22));
        if (!opp) {
            const afqmc_c128 q12 = afqmc_quad_form(m, u1_re, u1_im, lr, li, v2_re, v2_im);
            const afqmc_c128 q21 = afqmc_quad_form(m, u2_re, u2_im, lr, li, v1_re, v1_im);
            acc = c_sub(acc, c_mul(q12, q21));
        }
    }
    *he_out = c_add(*he_out, c_mul(pref, acc));
    gdft_arena_free(mk);
}

/* Exact singular-overlap <D_d | H | Phi> and <D_d | v_g | Phi> for nullity 1 or 2 via SVD + Wick's theorem. */
static void afqmc_det_sing(const afqmc_ctx *ctx, const int64_t *idx_a, const int64_t *idx_b, const double *ma_re,
    const double *ma_im, const double *mb_re, const double *mb_im, const double *pa_re, const double *pa_im,
    const double *pb_re, const double *pb_im, double cd, unsigned eval_flags, double *fb_re, double *fb_im,
    afqmc_c128 *he_out) {
    const int64_t na = ctx->na, nb = ctx->nb;
    const double cut = ctx->cfg->ovlp_cut;
    const gdft_mark mk = gdft_arena_mark();

    double *ua_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
    double *ua_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
    double *va_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
    double *va_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
    double *sa = na > 0 ? gdft_take((size_t)na * sizeof(double)) : NULL;
    double *ub_re = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
    double *ub_im = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
    double *vb_re = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
    double *vb_im = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
    double *sb = nb > 0 ? gdft_take((size_t)nb * sizeof(double)) : NULL;

    afqmc_c128 pha = c_make(1.0, 0.0), phb = c_make(1.0, 0.0);
    if ((na > 0 && afqmc_csvd_small(ctx->blas, na, ma_re, ma_im, cut, ctx->cfg->orth_cut, ctx->cfg->lu_pivot_cut,
             ua_re, ua_im, sa, va_re, va_im, &pha) != 0) ||
        (nb > 0 && afqmc_csvd_small(ctx->blas, nb, mb_re, mb_im, cut, ctx->cfg->orth_cut, ctx->cfg->lu_pivot_cut,
             ub_re, ub_im, sb, vb_re, vb_im, &phb) != 0)) {
        gdft_arena_free(mk);
        return;
    }

    int za_cnt = 0, zb_cnt = 0;
    int64_t za_idx[2] = { -1, -1 }, zb_idx[2] = { -1, -1 };
    double prod_a = 1.0, prod_b = 1.0;
    for (int64_t k = 0; k < na; k++) {
        if (sa[k] <= cut) {
            if (za_cnt < 2)
                za_idx[za_cnt] = k;
            za_cnt++;
        } else {
            prod_a *= sa[k];
        }
    }
    for (int64_t k = 0; k < nb; k++) {
        if (sb[k] <= cut) {
            if (zb_cnt < 2)
                zb_idx[zb_cnt] = k;
            zb_cnt++;
        } else {
            prod_b *= sb[k];
        }
    }
    if (za_cnt + zb_cnt == 0 || za_cnt + zb_cnt > 2) {
        gdft_arena_free(mk);
        return;
    }
    const afqmc_c128 pref = c_mul(c_mul(pha, phb), c_make(cd * prod_a * prod_b, 0.0));
    if (za_cnt + zb_cnt == 1) {
        const int sz = (za_cnt == 1) ? 0 : 1;
        afqmc_det_sing1(ctx, sz, sz == 0 ? za_idx[0] : zb_idx[0], idx_a, idx_b, ua_re, ua_im, sa, va_re, va_im, ub_re,
            ub_im, sb, vb_re, vb_im, pa_re, pa_im, pb_re, pb_im, pref, eval_flags, fb_re, fb_im, he_out);
    } else if (eval_flags & AFQMC_EVAL_E) {
        afqmc_det_sing2(ctx, za_cnt, zb_cnt, za_idx, zb_idx, idx_a, idx_b, ua_re, ua_im, va_re, va_im, ub_re, ub_im,
            vb_re, vb_im, pa_re, pa_im, pb_re, pb_im, pref, he_out);
    }
    gdft_arena_free(mk);
}

/* Evaluate overlap, optional force bias v_mix, and optional mixed local energy E_L for one walker. */
static int afqmc_eval_walker(const afqmc_ctx *ctx, const double *pa_re, const double *pa_im, const double *pb_re,
    const double *pb_im, unsigned eval_flags, afqmc_c128 *ovlp_out, double *fb_re, double *fb_im,
    afqmc_c128 *e_out) {
    const int want_fb = (eval_flags & AFQMC_EVAL_FB) != 0, want_e = (eval_flags & AFQMC_EVAL_E) != 0;
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb, nchol = ctx->nchol;
    const double cut = ctx->cfg->ovlp_cut;
    const gdft_mark mk = gdft_arena_mark();

    if (want_fb) {
        memset(fb_re, 0, (size_t)nchol * sizeof(double));
        memset(fb_im, 0, (size_t)nchol * sizeof(double));
    }
    afqmc_c128 ovlp_tot = c_make(0.0, 0.0);
    afqmc_c128 he_tot = c_make(0.0, 0.0);

    if (!ctx->multi_det) {
        double *ma_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ma_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ia_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ia_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        afqmc_c128 da = c_make(1.0, 0.0), db = c_make(1.0, 0.0);
        int sa = 0, sb = 0;
        if (na > 0) {
            afqmc_cgemm(ctx->blas, TRANS, NO_TRANS, na, na, m, ctx->psi_a_buf, NULL, na, pa_re, pa_im, na, ma_re,
                ma_im, na);
            sa = afqmc_clu_inv(na, ma_re, ma_im, cut, &da, (want_fb || want_e) ? ia_re : NULL,
                (want_fb || want_e) ? ia_im : NULL);
        }
        double *mb_re = NULL, *mb_im = NULL, *ib_re = NULL, *ib_im = NULL;
        if (nb > 0) {
            if (ctx->spin_sym) {
                db = da;
                sb = sa;
                ib_re = ia_re;
                ib_im = ia_im;
            } else {
                mb_re = gdft_take((size_t)(nb * nb) * sizeof(double));
                mb_im = gdft_take((size_t)(nb * nb) * sizeof(double));
                ib_re = gdft_take((size_t)(nb * nb) * sizeof(double));
                ib_im = gdft_take((size_t)(nb * nb) * sizeof(double));
                afqmc_cgemm(ctx->blas, TRANS, NO_TRANS, nb, nb, m, ctx->psi_b_buf, NULL, nb, pb_re, pb_im, nb, mb_re,
                    mb_im, nb);
                sb = afqmc_clu_inv(nb, mb_re, mb_im, cut, &db, (want_fb || want_e) ? ib_re : NULL,
                    (want_fb || want_e) ? ib_im : NULL);
            }
        }
        if (sa || sb) {
            *ovlp_out = c_make(0.0, 0.0);
            gdft_arena_free(mk);
            return 1;
        }
        ovlp_tot = c_mul(da, db);
        if (want_fb || want_e) {
            double *wa_re = na > 0 ? gdft_take((size_t)(m * na) * sizeof(double)) : NULL;
            double *wa_im = na > 0 ? gdft_take((size_t)(m * na) * sizeof(double)) : NULL;
            double *wb_re = NULL, *wb_im = NULL;
            if (na > 0)
                afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, na, na, pa_re, pa_im, na, ia_re, ia_im, na, wa_re, wa_im,
                    na);
            if (nb > 0) {
                if (ctx->spin_sym) {
                    wb_re = wa_re;
                    wb_im = wa_im;
                } else {
                    wb_re = gdft_take((size_t)(m * nb) * sizeof(double));
                    wb_im = gdft_take((size_t)(m * nb) * sizeof(double));
                    afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, nb, nb, pb_re, pb_im, nb, ib_re, ib_im, nb, wb_re,
                        wb_im, nb);
                }
            }
            afqmc_det_nonsing(ctx, na, nb, ctx->h1_a, ctx->h1_b, ctx->l_a_re, ctx->l_a_im, ctx->l_b_re, ctx->l_b_im,
                wa_re, wa_im, wb_re, wb_im, ovlp_tot, eval_flags, fb_re, fb_im, &he_tot);
        }
    } else {
        const gdft_afqmc_in *in = ctx->in;
        const int64_t m2 = m * m;
        double *ma_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ma_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ia_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ia_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *mb_re = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
        double *mb_im = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
        double *ib_re = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
        double *ib_im = nb > 0 ? gdft_take((size_t)(nb * nb) * sizeof(double)) : NULL;
        double *wa_re = (want_fb || want_e) && na > 0 ? gdft_take((size_t)(m * na) * sizeof(double)) : NULL;
        double *wa_im = (want_fb || want_e) && na > 0 ? gdft_take((size_t)(m * na) * sizeof(double)) : NULL;
        double *wb_re = (want_fb || want_e) && nb > 0 ? gdft_take((size_t)(m * nb) * sizeof(double)) : NULL;
        double *wb_im = (want_fb || want_e) && nb > 0 ? gdft_take((size_t)(m * nb) * sizeof(double)) : NULL;
        double *h1a = want_e && na > 0 ? gdft_take((size_t)(na * m) * sizeof(double)) : NULL;
        double *h1b = want_e && nb > 0 ? gdft_take((size_t)(nb * m) * sizeof(double)) : NULL;
        double *lar = (want_fb || want_e) && na > 0 ? gdft_take((size_t)(nchol * na * m) * sizeof(double)) : NULL;
        double *lai = (want_fb || want_e) && na > 0 && ctx->has_chol_im
            ? gdft_take((size_t)(nchol * na * m) * sizeof(double))
            : NULL;
        double *lbr = (want_fb || want_e) && nb > 0 ? gdft_take((size_t)(nchol * nb * m) * sizeof(double)) : NULL;
        double *lbi = (want_fb || want_e) && nb > 0 && ctx->has_chol_im
            ? gdft_take((size_t)(nchol * nb * m) * sizeof(double))
            : NULL;

        for (int64_t d = 0; d < ctx->n_det; d++) {
            const double cd = in->det_c[d];
            if (cd == 0.0)
                continue;
            const int64_t *idx_a = in->det_a + d * na;
            const int64_t *idx_b = in->det_b + d * nb;
            afqmc_c128 da = c_make(1.0, 0.0), db = c_make(1.0, 0.0);
            int sa = 0, sb = 0;
            if (na > 0) {
                for (int64_t i = 0; i < na; i++) {
                    const int64_t p = idx_a[i];
                    memcpy(ma_re + i * na, pa_re + p * na, (size_t)na * sizeof(double));
                    if (pa_im)
                        memcpy(ma_im + i * na, pa_im + p * na, (size_t)na * sizeof(double));
                    else
                        memset(ma_im + i * na, 0, (size_t)na * sizeof(double));
                }
                sa = afqmc_clu_inv(na, ma_re, ma_im, cut, &da, (want_fb || want_e) ? ia_re : NULL,
                    (want_fb || want_e) ? ia_im : NULL);
            }
            if (nb > 0) {
                for (int64_t i = 0; i < nb; i++) {
                    const int64_t p = idx_b[i];
                    memcpy(mb_re + i * nb, pb_re + p * nb, (size_t)nb * sizeof(double));
                    if (pb_im)
                        memcpy(mb_im + i * nb, pb_im + p * nb, (size_t)nb * sizeof(double));
                    else
                        memset(mb_im + i * nb, 0, (size_t)nb * sizeof(double));
                }
                sb = afqmc_clu_inv(nb, mb_re, mb_im, cut, &db, (want_fb || want_e) ? ib_re : NULL,
                    (want_fb || want_e) ? ib_im : NULL);
            }
            if (!sa && !sb) {
                const afqmc_c128 od = c_mul(c_make(cd, 0.0), c_mul(da, db));
                ovlp_tot = c_add(ovlp_tot, od);
                if (want_fb || want_e) {
                    if (na > 0) {
                        afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, na, na, pa_re, pa_im, na, ia_re, ia_im, na,
                            wa_re, wa_im, na);
                        if (want_e)
                            for (int64_t i = 0; i < na; i++)
                                memcpy(h1a + i * m, in->h1 + idx_a[i] * m, (size_t)m * sizeof(double));
                        for (int64_t g = 0; g < nchol; g++)
                            for (int64_t i = 0; i < na; i++) {
                                memcpy(lar + (g * na + i) * m, in->chol_re + g * m2 + idx_a[i] * m,
                                    (size_t)m * sizeof(double));
                                if (lai)
                                    memcpy(lai + (g * na + i) * m, in->chol_im + g * m2 + idx_a[i] * m,
                                        (size_t)m * sizeof(double));
                            }
                    }
                    if (nb > 0) {
                        afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, nb, nb, pb_re, pb_im, nb, ib_re, ib_im, nb,
                            wb_re, wb_im, nb);
                        if (want_e)
                            for (int64_t i = 0; i < nb; i++)
                                memcpy(h1b + i * m, in->h1 + idx_b[i] * m, (size_t)m * sizeof(double));
                        for (int64_t g = 0; g < nchol; g++)
                            for (int64_t i = 0; i < nb; i++) {
                                memcpy(lbr + (g * nb + i) * m, in->chol_re + g * m2 + idx_b[i] * m,
                                    (size_t)m * sizeof(double));
                                if (lbi)
                                    memcpy(lbi + (g * nb + i) * m, in->chol_im + g * m2 + idx_b[i] * m,
                                        (size_t)m * sizeof(double));
                            }
                    }
                    afqmc_det_nonsing(ctx, na, nb, h1a, h1b, lar, lai, lbr, lbi, wa_re, wa_im, wb_re, wb_im, od,
                        eval_flags, fb_re, fb_im, &he_tot);
                }
            } else if (want_fb || want_e) {
                afqmc_det_sing(ctx, idx_a, idx_b, ma_re, ma_im, mb_re, mb_im, pa_re, pa_im, pb_re, pb_im, cd,
                    eval_flags, fb_re, fb_im, &he_tot);
            }
        }
    }

    *ovlp_out = ovlp_tot;
    if (c_abs(ovlp_tot) <= cut) {
        gdft_arena_free(mk);
        return 1;
    }
    if (want_fb) {
        for (int64_t g = 0; g < nchol; g++) {
            const afqmc_c128 v = c_div(c_make(fb_re[g], fb_im[g]), ovlp_tot);
            fb_re[g] = v.re;
            fb_im[g] = v.im;
        }
    }
    if (want_e && e_out)
        *e_out = c_div(he_tot, ovlp_tot);
    gdft_arena_free(mk);
    return 0;
}

/* Apply P1 * exp(V) * P1 jointly to alpha (and beta if unrestricted) orbitals using packed [re | im] GEMM. */
static void afqmc_unpack_sym(int64_t m, const double *pack, double *full) {
    int64_t idx = 0;
    for (int64_t p = 0; p < m; p++) {
        const double *src = pack + idx;
        double *row = full + p * m;
        row[p] = src[0];
        for (int64_t q = p + 1; q < m; q++) {
            const double v = src[q - p];
            row[q] = v;
            full[q * m + p] = v;
        }
        idx += m - p;
    }
}

static void afqmc_apply_prop_ab(const afqmc_ctx *ctx, const double *v_re, const double *v_im,
    double *pa_re, double *pa_im, double *pb_re, double *pb_im) {
    const int64_t m = ctx->nmo;
    const int64_t na = ctx->na;
    const int64_t nb = (!ctx->spin_sym && ctx->nb > 0) ? ctx->nb : 0;
    const int64_t n = na + nb;
    if (n <= 0)
        return;
    const int64_t n2 = 2 * n, mn2 = m * n2, m2 = m * m;
    const int order = ctx->cfg->taylor_order;
    const gdft_mark mk = gdft_arena_mark();
    double *vr_loc = ctx->chol_sym ? gdft_take((size_t)m2 * sizeof(double)) : NULL;
    double *vi_loc = ctx->chol_sym ? gdft_take((size_t)m2 * sizeof(double)) : NULL;
    const double *vr = v_re, *vi = v_im;
    if (ctx->chol_sym) {
        afqmc_unpack_sym(m, v_re, vr_loc);
        afqmc_unpack_sym(m, v_im, vi_loc);
        vr = vr_loc;
        vi = vi_loc;
    }
    double *phi = gdft_take((size_t)mn2 * sizeof(double));
    double *cur = gdft_take((size_t)mn2 * sizeof(double));
    double *swp = gdft_take((size_t)mn2 * sizeof(double));
    double *nxt = gdft_take((size_t)mn2 * sizeof(double));
    double *acc = gdft_take((size_t)mn2 * sizeof(double));
    if ((ctx->chol_sym && (!vr_loc || !vi_loc)) || !phi || !cur || !swp || !nxt || !acc) { gdft_arena_free(mk); return; }

    for (int64_t q = 0; q < m; q++) {
        double *row = phi + q * n2;
        if (na > 0) {
            memcpy(row, pa_re + q * na, (size_t)na * sizeof(double));
            memcpy(row + n, pa_im + q * na, (size_t)na * sizeof(double));
        }
        if (nb > 0) {
            memcpy(row + na, pb_re + q * nb, (size_t)nb * sizeof(double));
            memcpy(row + n + na, pb_im + q * nb, (size_t)nb * sizeof(double));
        }
    }

    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n2, m, 1.0, ctx->p1, m, phi, n2, 0.0, cur, n2);
    memcpy(acc, cur, (size_t)mn2 * sizeof(double));
    double acc_max = 0.0;
    for (int64_t i = 0; i < mn2; i++) {
        const double a = fabs(acc[i]);
        if (a > acc_max) acc_max = a;
    }

    for (int k = 1; k <= order; k++) {
        ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n2, m, 1.0, vr, m, cur, n2, 0.0, nxt, n2);
        for (int64_t q = 0; q < m; q++) {
            const double *cr = cur + q * n2;
            const double *ci = cr + n;
            double *sr = swp + q * n2;
            double *si = sr + n;
            for (int64_t j = 0; j < n; j++) {
                sr[j] = -ci[j];
                si[j] = cr[j];
            }
        }
        ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n2, m, 1.0, vi, m, swp, n2, 1.0, nxt, n2);
        const double inv_k = 1.0 / (double)k;
        double step_max = 0.0;
        for (int64_t i = 0; i < mn2; i++) {
            const double v = nxt[i] * inv_k;
            cur[i] = v;
            acc[i] += v;
            const double a = fabs(v);
            if (a > step_max) step_max = a;
        }
        if (step_max <= 1e-15 * acc_max)
            break;
    }

    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n2, m, 1.0, ctx->p1, m, acc, n2, 0.0, phi, n2);
    for (int64_t q = 0; q < m; q++) {
        const double *row = phi + q * n2;
        if (na > 0) {
            memcpy(pa_re + q * na, row, (size_t)na * sizeof(double));
            memcpy(pa_im + q * na, row + n, (size_t)na * sizeof(double));
        }
        if (nb > 0) {
            memcpy(pb_re + q * nb, row + na, (size_t)nb * sizeof(double));
            memcpy(pb_im + q * nb, row + n + na, (size_t)nb * sizeof(double));
        }
    }
    gdft_arena_free(mk);
}

/* Compute Green's functions W = Phi * (Psi^T Phi)^{-1} and overlaps for single-det walkers. */
static void afqmc_batch_greens(const afqmc_ctx *ctx, int nw, int nthreads, const double *weights,
    const double *wa_re, const double *wa_im, const double *wb_re, const double *wb_im,
    int *alive, afqmc_c128 *ov_out, double *wta, double *wtb) {
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb;
    const int64_t sa = m * na, sb = ctx->spin_sym ? 0 : m * nb;
    const int64_t nw2 = (int64_t)nw * 2;
    const double cut = ctx->cfg->ovlp_cut;
    (void)nthreads;
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int w = 0; w < nw; w++) {
        alive[w] = 0;
        ov_out[w] = c_make(0.0, 0.0);
        if (weights[w] <= 0.0) {
            if (wta) {
                for (int64_t k = 0; k < sa; k++) {
                    wta[k * nw2 + w] = 0.0;
                    wta[k * nw2 + nw + w] = 0.0;
                }
            }
            if (wtb) {
                for (int64_t k = 0; k < sb; k++) {
                    wtb[k * nw2 + w] = 0.0;
                    wtb[k * nw2 + nw + w] = 0.0;
                }
            }
            continue;
        }
        const gdft_mark mk = gdft_arena_mark();
        const double *par = sa > 0 ? wa_re + (int64_t)w * sa : NULL;
        const double *pai = sa > 0 ? wa_im + (int64_t)w * sa : NULL;
        const double *pbr = sb > 0 ? wb_re + (int64_t)w * sb : par;
        const double *pbi = sb > 0 ? wb_im + (int64_t)w * sb : pai;
        afqmc_c128 da = c_make(1.0, 0.0), db = c_make(1.0, 0.0);
        int sga = 0, sgb = 0;
        double *ia_re = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ia_im = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        if (na > 0 && (!ia_re || !ia_im)) { gdft_arena_free(mk); continue; }
        if (na > 0) {
            double *ma_re = gdft_take((size_t)(na * na) * sizeof(double));
            double *ma_im = gdft_take((size_t)(na * na) * sizeof(double));
            if (!ma_re || !ma_im) { gdft_arena_free(mk); continue; }
            if (ctx->psi_a_eye) {
                memcpy(ma_re, par, (size_t)(na * na) * sizeof(double));
                memcpy(ma_im, pai, (size_t)(na * na) * sizeof(double));
            } else {
                afqmc_cgemm(ctx->blas, TRANS, NO_TRANS, na, na, m, ctx->psi_a_buf, NULL, na, par, pai, na, ma_re, ma_im,
                    na);
            }
            sga = afqmc_clu_inv(na, ma_re, ma_im, cut, &da, ia_re, ia_im);
        }
        double *ib_re = NULL, *ib_im = NULL;
        if (nb > 0) {
            if (ctx->spin_sym) {
                db = da;
                sgb = sga;
            } else {
                double *mb_re = gdft_take((size_t)(nb * nb) * sizeof(double));
                double *mb_im = gdft_take((size_t)(nb * nb) * sizeof(double));
                ib_re = gdft_take((size_t)(nb * nb) * sizeof(double));
                ib_im = gdft_take((size_t)(nb * nb) * sizeof(double));
                if (!mb_re || !mb_im || !ib_re || !ib_im) { gdft_arena_free(mk); continue; }
                if (ctx->psi_b_eye) {
                    memcpy(mb_re, pbr, (size_t)(nb * nb) * sizeof(double));
                    memcpy(mb_im, pbi, (size_t)(nb * nb) * sizeof(double));
                } else {
                    afqmc_cgemm(ctx->blas, TRANS, NO_TRANS, nb, nb, m, ctx->psi_b_buf, NULL, nb, pbr, pbi, nb, mb_re,
                        mb_im, nb);
                }
                sgb = afqmc_clu_inv(nb, mb_re, mb_im, cut, &db, ib_re, ib_im);
            }
        }
        if (sga || sgb) {
            if (wta) {
                for (int64_t k = 0; k < sa; k++) {
                    wta[k * nw2 + w] = 0.0;
                    wta[k * nw2 + nw + w] = 0.0;
                }
            }
            if (wtb) {
                for (int64_t k = 0; k < sb; k++) {
                    wtb[k * nw2 + w] = 0.0;
                    wtb[k * nw2 + nw + w] = 0.0;
                }
            }
            gdft_arena_free(mk);
            continue;
        }
        alive[w] = 1;
        ov_out[w] = c_mul(da, db);
        if (wta && na > 0) {
            double *wr = gdft_take((size_t)sa * sizeof(double));
            double *wi = gdft_take((size_t)sa * sizeof(double));
            if (!wr || !wi) { gdft_arena_free(mk); continue; }
            afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, na, na, par, pai, na, ia_re, ia_im, na, wr, wi, na);
            for (int64_t q = 0; q < m; q++)
                for (int64_t i = 0; i < na; i++) {
                    const int64_t k = i * m + q;
                    wta[k * nw2 + w] = wr[q * na + i];
                    wta[k * nw2 + nw + w] = wi[q * na + i];
                }
        }
        if (wtb && nb > 0) {
            double *wr = gdft_take((size_t)sb * sizeof(double));
            double *wi = gdft_take((size_t)sb * sizeof(double));
            if (!wr || !wi) { gdft_arena_free(mk); continue; }
            afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, nb, nb, pbr, pbi, nb, ib_re, ib_im, nb, wr, wi, nb);
            for (int64_t q = 0; q < m; q++)
                for (int64_t i = 0; i < nb; i++) {
                    const int64_t k = i * m + q;
                    wtb[k * nw2 + w] = wr[q * nb + i];
                    wtb[k * nw2 + nw + w] = wi[q * nb + i];
                }
        }
        gdft_arena_free(mk);
    }
}

/* Batched hybrid phaseless propagation step across all walkers using BLAS-3 Cholesky contractions. */
static void afqmc_prop_batch(const afqmc_ctx *ctx, int nw, int nthreads, double e_shift, gdft_rng *rngs,
    double *wa_re, double *wa_im, double *wb_re, double *wb_im, double *weights, afqmc_c128 *ovlps, int *w_killed) {
    const int64_t m = ctx->nmo, nchol = ctx->nchol, m2 = m * m;
    const int64_t na = ctx->na, nb = ctx->nb;
    const int64_t sa = m * na, sb = ctx->spin_sym ? 0 : m * nb;
    const int64_t nw2 = (int64_t)nw * 2;
    const double sdt = ctx->sqrt_dt;
    const double fb_cap = ctx->cfg->fb_cap;
    const gdft_mark mk = gdft_arena_mark();

    int *alive = gdft_take((size_t)nw * sizeof(int));
    afqmc_c128 *ov_old = gdft_take((size_t)nw * sizeof(afqmc_c128));
    afqmc_c128 *fb_exp = gdft_take((size_t)nw * sizeof(afqmc_c128));
    double *vm_all = gdft_take((size_t)(nchol * nw2) * sizeof(double));
    double *c_all = gdft_take((size_t)(nw2 * nchol) * sizeof(double));
    const int64_t v_stride = ctx->chol_sym ? (m * (m + 1)) / 2 : m2;
    double *v_all = gdft_take((size_t)(nw2 * v_stride) * sizeof(double));
    if (!alive || !ov_old || !fb_exp || !vm_all || !c_all || !v_all) { gdft_arena_free(mk); return; }

    if (!ctx->multi_det) {
        double *wta = na > 0 ? gdft_take((size_t)(sa * nw2) * sizeof(double)) : NULL;
        double *wtb = sb > 0 ? gdft_take((size_t)(sb * nw2) * sizeof(double)) : NULL;
        if ((na > 0 && !wta) || (sb > 0 && !wtb)) { gdft_arena_free(mk); return; }
        afqmc_batch_greens(ctx, nw, nthreads, weights, wa_re, wa_im, wb_re, wb_im, alive, ov_old, wta, wtb);
        const double sc = (ctx->spin_sym && nb == na) ? 2.0 : 1.0;
        const int64_t g_blk = 16;
        const int64_t n_gc = (nchol + g_blk - 1) / g_blk;
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t gc = 0; gc < n_gc; gc++) {
            const int64_t g0 = gc * g_blk;
            const int64_t g1 = g0 + g_blk < nchol ? g0 + g_blk : nchol;
            const int64_t gn = g1 - g0;
            double *vm = vm_all + g0 * nw2;
            memset(vm, 0, (size_t)(gn * nw2) * sizeof(double));
            if (na > 0) {
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, gn, nw2, sa, sc, ctx->l_a_re + g0 * sa, sa, wta, nw2,
                    1.0, vm, nw2);
                if (ctx->l_a_im) {
                    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, gn, nw, sa, -sc, ctx->l_a_im + g0 * sa, sa,
                        wta + nw, nw2, 1.0, vm, nw2);
                    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, gn, nw, sa, sc, ctx->l_a_im + g0 * sa, sa, wta, nw2,
                        1.0, vm + nw, nw2);
                }
            }
            if (sb > 0) {
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, gn, nw2, sb, 1.0, ctx->l_b_re + g0 * sb, sb, wtb, nw2,
                    1.0, vm, nw2);
                if (ctx->l_b_im) {
                    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, gn, nw, sb, -1.0, ctx->l_b_im + g0 * sb, sb,
                        wtb + nw, nw2, 1.0, vm, nw2);
                    ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, gn, nw, sb, 1.0, ctx->l_b_im + g0 * sb, sb, wtb,
                        nw2, 1.0, vm + nw, nw2);
                }
            }
        }
    } else {
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int w = 0; w < nw; w++) {
            alive[w] = 0;
            ov_old[w] = ovlps[w];
            if (weights[w] <= 0.0)
                continue;
            const gdft_mark wmk = gdft_arena_mark();
            double *vr = gdft_take((size_t)nchol * sizeof(double));
            double *vi = gdft_take((size_t)nchol * sizeof(double));
            if (!vr || !vi) { gdft_arena_free(wmk); continue; }
            const double *par = sa > 0 ? wa_re + (int64_t)w * sa : NULL;
            const double *pai = sa > 0 ? wa_im + (int64_t)w * sa : NULL;
            const double *pbr = sb > 0 ? wb_re + (int64_t)w * sb : par;
            const double *pbi = sb > 0 ? wb_im + (int64_t)w * sb : pai;
            if (afqmc_eval_walker(ctx, par, pai, pbr, pbi, AFQMC_EVAL_FB, &ov_old[w], vr, vi, NULL) == 0) {
                alive[w] = 1;
                for (int64_t g = 0; g < nchol; g++) {
                    vm_all[g * nw2 + w] = vr[g];
                    vm_all[g * nw2 + nw + w] = vi[g];
                }
            }
            gdft_arena_free(wmk);
        }
    }

#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int w = 0; w < nw; w++) {
        double *cr = c_all + (int64_t)w * nchol;
        double *ci = c_all + (int64_t)(nw + w) * nchol;
        if (!alive[w]) {
            w_killed[w] = (weights[w] > 0.0) ? 1 : 0;
            weights[w] = 0.0;
            memset(cr, 0, (size_t)nchol * sizeof(double));
            memset(ci, 0, (size_t)nchol * sizeof(double));
            fb_exp[w] = c_make(0.0, 0.0);
            continue;
        }
        const gdft_mark wmk = gdft_arena_mark();
        double *x_g = gdft_take((size_t)nchol * sizeof(double));
        if (!x_g) { gdft_arena_free(wmk); continue; }
        gdft_rng_gauss_vec(&rngs[w], nchol, x_g);
        afqmc_c128 fbe = c_make(0.0, 0.0);
        for (int64_t g = 0; g < nchol; g++) {
            const double dvr = vm_all[g * nw2 + w] - ctx->v_bar[g];
            const double dvi = vm_all[g * nw2 + nw + w];
            double xbr = sdt * dvi;
            double xbi = -sdt * dvr;
            const double nrm = hypot(xbr, xbi);
            if (nrm > fb_cap) {
                const double sc = fb_cap / nrm;
                xbr *= sc;
                xbi *= sc;
            }
            const afqmc_c128 xb = c_make(xbr, xbi);
            const afqmc_c128 dx = c_make(x_g[g] - xbr, -xbi);
            const afqmc_c128 xb2 = c_mul(xb, xb);
            fbe.re += x_g[g] * xb.re - 0.5 * xb2.re + sdt * dx.im * ctx->v_bar[g];
            fbe.im += x_g[g] * xb.im - 0.5 * xb2.im - sdt * dx.re * ctx->v_bar[g];
            cr[g] = -sdt * dx.im;
            ci[g] = sdt * dx.re;
        }
        fb_exp[w] = fbe;
        gdft_arena_free(wmk);
    }

    {
        
        const int64_t j_blk = 64;
        const int64_t n_jc = (v_stride + j_blk - 1) / j_blk;
        const double *chol_src = ctx->chol_sym ? ctx->chol_pack_re : ctx->in->chol_re;
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int64_t jc = 0; jc < n_jc; jc++) {
            const int64_t j0 = jc * j_blk;
            const int64_t j1 = j0 + j_blk < v_stride ? j0 + j_blk : v_stride;
            const int64_t jn = j1 - j0;
            ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nw2, jn, nchol, 1.0, c_all, nchol, chol_src + j0, v_stride,
                0.0, v_all + j0, v_stride);
            if (ctx->has_chol_im) {
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nw, jn, nchol, -1.0, c_all + (int64_t)nw * nchol, nchol,
                    ctx->in->chol_im + j0, v_stride, 1.0, v_all + j0, v_stride);
                ctx->blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nw, jn, nchol, 1.0, c_all, nchol, ctx->in->chol_im + j0,
                    v_stride, 1.0, v_all + (int64_t)nw * v_stride + j0, v_stride);
            }
        }
    }

    {
    
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int w = 0; w < nw; w++) {
        if (!alive[w])
            continue;
        double *par = sa > 0 ? wa_re + (int64_t)w * sa : NULL;
        double *pai = sa > 0 ? wa_im + (int64_t)w * sa : NULL;
        double *pbr = sb > 0 ? wb_re + (int64_t)w * sb : par;
        double *pbi = sb > 0 ? wb_im + (int64_t)w * sb : pai;
        const double *vr = v_all + (int64_t)w * v_stride;
        const double *vi = v_all + (int64_t)(nw + w) * v_stride;
        afqmc_apply_prop_ab(ctx, vr, vi, par, pai, pbr, pbi);
        afqmc_c128 ov_new = c_make(0.0, 0.0);
        if (afqmc_eval_walker(ctx, par, pai, pbr, pbi, 0u, &ov_new, NULL, NULL, NULL) != 0) {
            weights[w] = 0.0;
            ovlps[w] = c_make(0.0, 0.0);
            w_killed[w] = 1;
            continue;
        }
        const afqmc_c128 ratio = c_div(ov_new, ov_old[w]);
        const double r_abs = c_abs(ratio);
        const double r_arg = atan2(ratio.im, ratio.re);
        const double log_mag = log(r_abs) + fb_exp[w].re - ctx->cfg->dt * (ctx->e0 - e_shift);
        const double dtheta = r_arg + fb_exp[w].im;
        const double cos_t = cos(dtheta);
        ovlps[w] = ov_new;
        if (cos_t <= 0.0 || !isfinite(log_mag)) {
            weights[w] = 0.0;
            w_killed[w] = 1;
            continue;
        }
        const double cap_log = ctx->cfg->dt * ctx->e_cap;
        double lm = log_mag;
        if (lm > cap_log)
            lm = cap_log;
        else if (lm < -cap_log)
            lm = -cap_log;
        double wt = weights[w] * exp(lm) * cos_t;
        if (wt > ctx->cfg->w_max)
            wt = ctx->cfg->w_max;
        else if (wt < ctx->cfg->w_min)
            wt = ctx->cfg->w_min;
        weights[w] = wt;
        w_killed[w] = 0;
    }
    }
    gdft_arena_free(mk);
}

/* Stochastic comb population control across all walkers. */
static double afqmc_comb_resample(const afqmc_ctx *ctx, int nw, gdft_rng *master_rng, double *weights,
    afqmc_c128 *ovlps, double *wa_re, double *wa_im, double *wb_re, double *wb_im) {
    const int64_t sa = ctx->nmo * ctx->na;
    const int64_t sb = ctx->spin_sym ? 0 : ctx->nmo * ctx->nb;
    const gdft_mark mk = gdft_arena_mark();
    double *cdf = gdft_take((size_t)nw * sizeof(double));
    int *src = gdft_take((size_t)nw * sizeof(int));

    double w_tot = 0.0;
    for (int w = 0; w < nw; w++) {
        w_tot += weights[w];
        cdf[w] = w_tot;
    }
    if (w_tot <= 0.0) {
        gdft_arena_free(mk);
        return 0.0;
    }

    const double step = w_tot / (double)nw;
    const double u0 = gdft_rng_u01_open(master_rng);
    int k = 0;
    for (int m = 0; m < nw; m++) {
        const double pos = ((double)m + u0) * step;
        while (k < nw - 1 && cdf[k] < pos)
            k++;
        src[m] = k;
    }

    double *na_re = sa > 0 ? gdft_take((size_t)((int64_t)nw * sa) * sizeof(double)) : NULL;
    double *na_im = sa > 0 ? gdft_take((size_t)((int64_t)nw * sa) * sizeof(double)) : NULL;
    double *nb_re = sb > 0 ? gdft_take((size_t)((int64_t)nw * sb) * sizeof(double)) : NULL;
    double *nb_im = sb > 0 ? gdft_take((size_t)((int64_t)nw * sb) * sizeof(double)) : NULL;
    afqmc_c128 *nov = gdft_take((size_t)nw * sizeof(afqmc_c128));

    for (int m = 0; m < nw; m++) {
        const int s = src[m];
        if (sa > 0) {
            memcpy(na_re + (int64_t)m * sa, wa_re + (int64_t)s * sa, (size_t)sa * sizeof(double));
            memcpy(na_im + (int64_t)m * sa, wa_im + (int64_t)s * sa, (size_t)sa * sizeof(double));
        }
        if (sb > 0) {
            memcpy(nb_re + (int64_t)m * sb, wb_re + (int64_t)s * sb, (size_t)sb * sizeof(double));
            memcpy(nb_im + (int64_t)m * sb, wb_im + (int64_t)s * sb, (size_t)sb * sizeof(double));
        }
        nov[m] = ovlps[s];
        weights[m] = 1.0;
    }
    if (sa > 0) {
        memcpy(wa_re, na_re, (size_t)((int64_t)nw * sa) * sizeof(double));
        memcpy(wa_im, na_im, (size_t)((int64_t)nw * sa) * sizeof(double));
    }
    if (sb > 0) {
        memcpy(wb_re, nb_re, (size_t)((int64_t)nw * sb) * sizeof(double));
        memcpy(wb_im, nb_im, (size_t)((int64_t)nw * sb) * sizeof(double));
    }
    memcpy(ovlps, nov, (size_t)nw * sizeof(afqmc_c128));
    gdft_arena_free(mk);
    return w_tot;
}

static int afqmc_validate_in(const gdft_blas *blas, const gdft_afqmc_in *in) {
    if (!blas || !blas->dgemm || !in || !in->h1 || !in->chol_re)
        return GDFT_ERR_NULL;
    if (in->nmo <= 0 || in->nchol <= 0 || in->na < 0 || in->nb < 0 || (in->na + in->nb) == 0)
        return GDFT_ERR_PARAM;
    if (in->na > in->nmo || in->nb > in->nmo)
        return GDFT_ERR_PARAM;
    const int64_t nd = in->n_det > 0 ? in->n_det : 1;
    if (nd > 1 || (in->det_a && in->det_c)) {
        if (!in->det_c || (in->na > 0 && !in->det_a) || (in->nb > 0 && !in->det_b))
            return GDFT_ERR_NULL;
        for (int64_t d = 0; d < nd; d++) {
            for (int64_t i = 0; i < in->na; i++)
                if (in->det_a[d * in->na + i] < 0 || in->det_a[d * in->na + i] >= in->nmo)
                    return GDFT_ERR_PARAM;
            for (int64_t i = 0; i < in->nb; i++)
                if (in->det_b[d * in->nb + i] < 0 || in->det_b[d * in->nb + i] >= in->nmo)
                    return GDFT_ERR_PARAM;
        }
    }
    return GDFT_OK;
}

static void afqmc_setup_ctx(afqmc_ctx *ctx, const gdft_blas *blas, const gdft_afqmc_in *in,
    const gdft_afqmc_cfg *cfg) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->blas = blas;
    ctx->in = in;
    ctx->cfg = cfg;
    ctx->nmo = in->nmo;
    ctx->nchol = in->nchol;
    ctx->na = in->na;
    ctx->nb = in->nb;
    ctx->n_det = in->n_det > 0 ? in->n_det : 1;
    ctx->multi_det = (ctx->n_det > 1 || (in->det_a && in->det_c)) ? 1 : 0;
    ctx->has_chol_im = (in->chol_im != NULL) ? 1 : 0;
    ctx->sqrt_dt = sqrt(cfg->dt);
    ctx->e_cap = cfg->energy_cap * sqrt(2.0 / cfg->dt);
    if (!ctx->multi_det && in->na == in->nb && (!in->psi_b || in->psi_b == in->psi_a))
        ctx->spin_sym = 1;
    if (cfg->use_gpu) {
        gdft_gpu_dev *dev = gdft_gpu_default_dev();
        if (dev) {
            const gdft_gpu_ops *ops = gdft_gpu_get_ops(dev);
            if (ops && ops->dgemm_strided_batched)
                ctx->gpu_dev = dev;
        }
    }
}

void gdft_afqmc_cfg_init(gdft_afqmc_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_walkers = GDFT_AFQMC_NWALKERS;
    cfg->n_blocks = GDFT_AFQMC_NBLOCKS;
    cfg->n_steps_block = GDFT_AFQMC_NSTEPS_BLOCK;
    cfg->n_equil_blocks = GDFT_AFQMC_NEQUIL_BLOCKS;
    cfg->dt = GDFT_AFQMC_DT;
    cfg->reorth_steps = GDFT_AFQMC_REORTH_STEPS;
    cfg->pop_ctrl_steps = GDFT_AFQMC_POP_CTRL_STEPS;
    cfg->seed = GDFT_AFQMC_SEED;
    cfg->use_gpu = 0;
    cfg->taylor_order = GDFT_AFQMC_TAYLOR_ORDER;
    cfg->energy_cap = GDFT_AFQMC_ENERGY_CAP;
    cfg->fb_cap = GDFT_AFQMC_FB_CAP;
    cfg->ovlp_cut = GDFT_AFQMC_OVLP_CUT;
    cfg->w_min = GDFT_AFQMC_W_MIN;
    cfg->w_max = GDFT_AFQMC_W_MAX;
    cfg->orth_cut = GDFT_AFQMC_ORTH_CUT;
    cfg->lu_pivot_cut = GDFT_AFQMC_LU_PIVOT_CUT;
    cfg->nthreads = 0;
}

int gdft_afqmc_local_energy(const gdft_blas *blas, const gdft_afqmc_in *in, const double *phi_a_re,
    const double *phi_a_im, const double *phi_b_re, const double *phi_b_im, double *e_re, double *e_im,
    double *ovlp_re, double *ovlp_im) {
    GDFT_SPAN_FN("afqmc");
    const int vrc = afqmc_validate_in(blas, in);
    if (vrc != GDFT_OK)
        return vrc;
    if (!e_re || (in->na > 0 && !phi_a_re) || (in->nb > 0 && !phi_b_re))
        return GDFT_ERR_NULL;

    gdft_afqmc_cfg cfg;
    gdft_afqmc_cfg_init(&cfg);
    const gdft_mark mk = gdft_arena_mark();
    afqmc_ctx ctx;
    afqmc_setup_ctx(&ctx, blas, in, &cfg);
    /* Disable spin_sym shortcut if caller passed distinct alpha/beta walkers. */
    if (phi_b_re != phi_a_re || phi_b_im != phi_a_im)
        ctx.spin_sym = 0;

    const int hrc = afqmc_init_ham(&ctx, 0);
    if (hrc != GDFT_OK) {
        gdft_arena_free(mk);
        return hrc;
    }

    afqmc_c128 ov = c_make(0.0, 0.0), el = c_make(0.0, 0.0);
    const int erc = afqmc_eval_walker(&ctx, phi_a_re, phi_a_im, phi_b_re, phi_b_im, AFQMC_EVAL_E, &ov, NULL, NULL, &el);
    gdft_arena_free(mk);
    if (erc != 0)
        return GDFT_ERR_STATE;

    *e_re = el.re;
    if (e_im)
        *e_im = el.im;
    if (ovlp_re)
        *ovlp_re = ov.re;
    if (ovlp_im)
        *ovlp_im = ov.im;
    return GDFT_OK;
}

static void afqmc_init_ref(const afqmc_ctx *ctx, double *init_a, double *init_b) {
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb;
    const int64_t sa = m * na;
    const int64_t sb = ctx->spin_sym ? 0 : m * nb;
    if (!ctx->multi_det) {
        if (sa > 0)
            memcpy(init_a, ctx->psi_a_buf, (size_t)sa * sizeof(double));
        if (sb > 0)
            memcpy(init_b, ctx->psi_b_buf, (size_t)sb * sizeof(double));
        return;
    }
    const gdft_afqmc_in *in = ctx->in;
    int64_t d0 = 0;
    double best_c = fabs(in->det_c[0]);
    for (int64_t d = 1; d < ctx->n_det; d++) {
        if (fabs(in->det_c[d]) > best_c) {
            best_c = fabs(in->det_c[d]);
            d0 = d;
        }
    }
    if (sa > 0) {
        memset(init_a, 0, (size_t)sa * sizeof(double));
        for (int64_t i = 0; i < na; i++)
            init_a[in->det_a[d0 * na + i] * na + i] = 1.0;
    }
    if (sb > 0) {
        memset(init_b, 0, (size_t)sb * sizeof(double));
        for (int64_t i = 0; i < nb; i++)
            init_b[in->det_b[d0 * nb + i] * nb + i] = 1.0;
    }
}

static void afqmc_reorth_all(const afqmc_ctx *ctx, int nw, int nthreads, double *weights, afqmc_c128 *ovlps,
    double *wa_re, double *wa_im, double *wb_re, double *wb_im) {
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb;
    const int64_t sa = m * na, sb = ctx->spin_sym ? 0 : m * nb;
    (void)nthreads;
#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int w = 0; w < nw; w++) {
        if (weights[w] <= 0.0)
            continue;
        double *par = sa > 0 ? wa_re + (int64_t)w * sa : NULL;
        double *pai = sa > 0 ? wa_im + (int64_t)w * sa : NULL;
        double *pbr = sb > 0 ? wb_re + (int64_t)w * sb : par;
        double *pbi = sb > 0 ? wb_im + (int64_t)w * sb : pai;
        if (sa > 0)
            afqmc_cmgs(m, na, par, pai, ctx->cfg->ovlp_cut);
        if (sb > 0)
            afqmc_cmgs(m, nb, pbr, pbi, ctx->cfg->ovlp_cut);
        afqmc_c128 ov_r = c_make(0.0, 0.0);
        if (afqmc_eval_walker(ctx, par, pai, pbr, pbi, 0u, &ov_r, NULL, NULL, NULL) == 0)
            ovlps[w] = ov_r;
        else
            weights[w] = 0.0;
    }
}

/* Batched single-det local energy across active walkers using g-tiled BLAS-3 contractions. */
static void afqmc_meas_sdet(const afqmc_ctx *ctx, int nw, int nthreads, const double *weights, const double *wa_re,
    const double *wa_im, const double *wb_re, const double *wb_im, double *w_el_re, double *w_el_im) {
    
    const int64_t m = ctx->nmo, na = ctx->na, nb = ctx->nb, nchol = ctx->nchol;
    const int64_t sa = m * na, sb = ctx->spin_sym ? 0 : m * nb;
    const int sym_ab = (ctx->spin_sym && nb == na && na > 0);
    const double cut = ctx->cfg->ovlp_cut;
    const gdft_mark mk = gdft_arena_mark();

    int *act_map = gdft_take((size_t)nw * sizeof(int));
    double *wa_all_r = na > 0 ? gdft_take((size_t)((int64_t)nw * sa) * sizeof(double)) : NULL;
    double *wa_all_i = na > 0 ? gdft_take((size_t)((int64_t)nw * sa) * sizeof(double)) : NULL;
    double *wb_all_r = (nb > 0 && !sym_ab) ? gdft_take((size_t)((int64_t)nw * sb) * sizeof(double)) : NULL;
    double *wb_all_i = (nb > 0 && !sym_ab) ? gdft_take((size_t)((int64_t)nw * sb) * sizeof(double)) : NULL;
    afqmc_c128 *e1_all = gdft_take((size_t)nw * sizeof(afqmc_c128));
    if (!act_map || (na > 0 && (!wa_all_r || !wa_all_i)) || (nb > 0 && !sym_ab && (!wb_all_r || !wb_all_i)) || !e1_all) { gdft_arena_free(mk); return; }

#pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int w = 0; w < nw; w++) {
        w_el_re[w] = ctx->e_trial;
        w_el_im[w] = 0.0;
        act_map[w] = 0;
        e1_all[w] = c_make(0.0, 0.0);
        if (weights[w] <= 0.0)
            continue;
        const gdft_mark wmk = gdft_arena_mark();
        const double *par = sa > 0 ? wa_re + (int64_t)w * sa : NULL;
        const double *pai = sa > 0 ? wa_im + (int64_t)w * sa : NULL;
        const double *pbr = sb > 0 ? wb_re + (int64_t)w * sb : par;
        const double *pbi = sb > 0 ? wb_im + (int64_t)w * sb : pai;
        afqmc_c128 da = c_make(1.0, 0.0), db = c_make(1.0, 0.0);
        int sga = 0, sgb = 0;
        double *ia_r = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        double *ia_i = na > 0 ? gdft_take((size_t)(na * na) * sizeof(double)) : NULL;
        if (na > 0 && (!ia_r || !ia_i)) { gdft_arena_free(wmk); continue; }
        if (na > 0) {
            double *ma_r = gdft_take((size_t)(na * na) * sizeof(double));
            double *ma_i = gdft_take((size_t)(na * na) * sizeof(double));
            if (!ma_r || !ma_i) { gdft_arena_free(wmk); continue; }
            afqmc_cgemm(ctx->blas, TRANS, NO_TRANS, na, na, m, ctx->psi_a_buf, NULL, na, par, pai, na, ma_r, ma_i, na);
            sga = afqmc_clu_inv(na, ma_r, ma_i, cut, &da, ia_r, ia_i);
        }
        double *ib_r = NULL, *ib_i = NULL;
        if (nb > 0 && !sym_ab) {
            double *mb_r = gdft_take((size_t)(nb * nb) * sizeof(double));
            double *mb_i = gdft_take((size_t)(nb * nb) * sizeof(double));
            ib_r = gdft_take((size_t)(nb * nb) * sizeof(double));
            ib_i = gdft_take((size_t)(nb * nb) * sizeof(double));
            if (!mb_r || !mb_i || !ib_r || !ib_i) { gdft_arena_free(wmk); continue; }
            afqmc_cgemm(ctx->blas, TRANS, NO_TRANS, nb, nb, m, ctx->psi_b_buf, NULL, nb, pbr, pbi, nb, mb_r, mb_i, nb);
            sgb = afqmc_clu_inv(nb, mb_r, mb_i, cut, &db, ib_r, ib_i);
        }
        if (sga || sgb) {
            gdft_arena_free(wmk);
            continue;
        }
        act_map[w] = 1;
        afqmc_c128 e1 = c_make(0.0, 0.0);
        if (na > 0) {
            double *wr = wa_all_r + (int64_t)w * sa;
            double *wi = wa_all_i + (int64_t)w * sa;
            afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, na, na, par, pai, na, ia_r, ia_i, na, wr, wi, na);
            const double sc = sym_ab ? 2.0 : 1.0;
            for (int64_t i = 0; i < na; i++)
                for (int64_t q = 0; q < m; q++) {
                    e1.re += sc * ctx->h1_a[i * m + q] * wr[q * na + i];
                    e1.im += sc * ctx->h1_a[i * m + q] * wi[q * na + i];
                }
        }
        if (nb > 0 && !sym_ab) {
            double *wr = wb_all_r + (int64_t)w * sb;
            double *wi = wb_all_i + (int64_t)w * sb;
            afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, m, nb, nb, pbr, pbi, nb, ib_r, ib_i, nb, wr, wi, nb);
            for (int64_t i = 0; i < nb; i++)
                for (int64_t q = 0; q < m; q++) {
                    e1.re += ctx->h1_b[i * m + q] * wr[q * nb + i];
                    e1.im += ctx->h1_b[i * m + q] * wi[q * nb + i];
                }
        }
        e1_all[w] = e1;
        gdft_arena_free(wmk);
    }

    int *act_idx = gdft_take((size_t)nw * sizeof(int));
    if (!act_idx) { gdft_arena_free(mk); return; }
    int n_act = 0;
    for (int w = 0; w < nw; w++)
        if (act_map[w])
            act_idx[n_act++] = w;
    if (n_act == 0) {
        gdft_arena_free(mk);
        return;
    }

    const int64_t nca = (int64_t)n_act * na;
    const int64_t ncb = (nb > 0 && !sym_ab) ? (int64_t)n_act * nb : 0;
    double *pa_r = na > 0 ? gdft_take((size_t)(m * nca) * sizeof(double)) : NULL;
    double *pa_i = na > 0 ? gdft_take((size_t)(m * nca) * sizeof(double)) : NULL;
    double *pb_r = ncb > 0 ? gdft_take((size_t)(m * ncb) * sizeof(double)) : NULL;
    double *pb_i = ncb > 0 ? gdft_take((size_t)(m * ncb) * sizeof(double)) : NULL;
    if ((na > 0 && (!pa_r || !pa_i)) || (ncb > 0 && (!pb_r || !pb_i))) { gdft_arena_free(mk); return; }
    for (int a = 0; a < n_act; a++) {
        const int w = act_idx[a];
        if (na > 0) {
            const double *sr = wa_all_r + (int64_t)w * sa;
            const double *si = wa_all_i + (int64_t)w * sa;
            for (int64_t q = 0; q < m; q++) {
                memcpy(pa_r + q * nca + (int64_t)a * na, sr + q * na, (size_t)na * sizeof(double));
                memcpy(pa_i + q * nca + (int64_t)a * na, si + q * na, (size_t)na * sizeof(double));
            }
        }
        if (ncb > 0) {
            const double *sr = wb_all_r + (int64_t)w * sb;
            const double *si = wb_all_i + (int64_t)w * sb;
            for (int64_t q = 0; q < m; q++) {
                memcpy(pb_r + q * ncb + (int64_t)a * nb, sr + q * nb, (size_t)nb * sizeof(double));
                memcpy(pb_i + q * ncb + (int64_t)a * nb, si + q * nb, (size_t)nb * sizeof(double));
            }
        }
    }

    const int nth = nthreads > 0 ? nthreads : 1;
    (void)nth;
    const int64_t g_tile = 16;
    const int64_t n_gc = (nchol + g_tile - 1) / g_tile;
    afqmc_c128 *gc_e2 = gdft_take_zeros((size_t)(n_gc * n_act) * sizeof(afqmc_c128));
    if (!gc_e2) { gdft_arena_free(mk); return; }

#pragma omp parallel for schedule(static) num_threads(nth)
    for (int64_t gc = 0; gc < n_gc; gc++) {
        const int64_t g0 = gc * g_tile;
        const int64_t bg = (g0 + g_tile < nchol) ? g_tile : (nchol - g0);
        afqmc_c128 *e2_t = gc_e2 + gc * n_act;
        const gdft_mark tmk = gdft_arena_mark();
        double *xa_r = na > 0 ? gdft_take((size_t)(bg * na * nca) * sizeof(double)) : NULL;
        double *xa_i = na > 0 ? gdft_take((size_t)(bg * na * nca) * sizeof(double)) : NULL;
        double *xb_r = ncb > 0 ? gdft_take((size_t)(bg * nb * ncb) * sizeof(double)) : NULL;
        double *xb_i = ncb > 0 ? gdft_take((size_t)(bg * nb * ncb) * sizeof(double)) : NULL;
        if ((na > 0 && (!xa_r || !xa_i)) || (ncb > 0 && (!xb_r || !xb_i))) { gdft_arena_free(tmk); continue; }
        {
            if (na > 0) {
                const double *lai = ctx->l_a_im ? ctx->l_a_im + g0 * sa : NULL;
                afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, bg * na, nca, m, ctx->l_a_re + g0 * sa, lai, m, pa_r, pa_i,
                    nca, xa_r, xa_i, nca);
            }
            if (ncb > 0) {
                const double *lbi = ctx->l_b_im ? ctx->l_b_im + g0 * sb : NULL;
                afqmc_cgemm(ctx->blas, NO_TRANS, NO_TRANS, bg * nb, ncb, m, ctx->l_b_re + g0 * sb, lbi, m, pb_r, pb_i,
                    ncb, xb_r, xb_i, ncb);
            }
            const int64_t nmax = na > nb ? na : nb;
            double *br = nmax > 0 ? gdft_take((size_t)(nmax * nmax) * sizeof(double)) : NULL;
            double *bi = nmax > 0 ? gdft_take((size_t)(nmax * nmax) * sizeof(double)) : NULL;
            if (nmax > 0 && (!br || !bi)) { gdft_arena_free(tmk); continue; }
            for (int64_t gl = 0; gl < bg; gl++) {
                for (int a = 0; a < n_act; a++) {
                    afqmc_c128 tr_a = c_make(0.0, 0.0), tr_b = c_make(0.0, 0.0), ek = c_make(0.0, 0.0);
                    if (na > 0) {
                        const double *xr = xa_r + gl * na * nca + (int64_t)a * na;
                        const double *xi = xa_i + gl * na * nca + (int64_t)a * na;
                        for (int64_t i = 0; i < na; i++) {
                            memcpy(br + i * na, xr + i * nca, (size_t)na * sizeof(double));
                            memcpy(bi + i * na, xi + i * nca, (size_t)na * sizeof(double));
                        }
                        double ekr = 0.0, eki = 0.0;
                        for (int64_t i = 0; i < na; i++) {
                            const double dr = br[i * na + i], di = bi[i * na + i];
                            tr_a.re += dr;
                            tr_a.im += di;
                            ekr -= dr * dr - di * di;
                            eki -= 2.0 * dr * di;
                            for (int64_t j = i + 1; j < na; j++) {
                                const double ur = br[i * na + j], ui = bi[i * na + j];
                                const double vr = br[j * na + i], vi = bi[j * na + i];
                                ekr -= 2.0 * (ur * vr - ui * vi);
                                eki -= 2.0 * (ur * vi + ui * vr);
                            }
                        }
                        if (sym_ab) {
                            tr_b = tr_a;
                            ek = c_make(2.0 * ekr, 2.0 * eki);
                        } else {
                            ek = c_make(ekr, eki);
                        }
                    }
                    if (ncb > 0) {
                        const double *xr = xb_r + gl * nb * ncb + (int64_t)a * nb;
                        const double *xi = xb_i + gl * nb * ncb + (int64_t)a * nb;
                        for (int64_t i = 0; i < nb; i++) {
                            memcpy(br + i * nb, xr + i * ncb, (size_t)nb * sizeof(double));
                            memcpy(bi + i * nb, xi + i * ncb, (size_t)nb * sizeof(double));
                        }
                        double ekr = 0.0, eki = 0.0;
                        for (int64_t i = 0; i < nb; i++) {
                            const double dr = br[i * nb + i], di = bi[i * nb + i];
                            tr_b.re += dr;
                            tr_b.im += di;
                            ekr -= dr * dr - di * di;
                            eki -= 2.0 * dr * di;
                            for (int64_t j = i + 1; j < nb; j++) {
                                const double ur = br[i * nb + j], ui = bi[i * nb + j];
                                const double vr = br[j * nb + i], vi = bi[j * nb + i];
                                ekr -= 2.0 * (ur * vr - ui * vi);
                                eki -= 2.0 * (ur * vi + ui * vr);
                            }
                        }
                        ek.re += ekr;
                        ek.im += eki;
                    }
                    const afqmc_c128 tr_tot = c_add(tr_a, tr_b);
                    const afqmc_c128 ej = c_mul(tr_tot, tr_tot);
                    e2_t[a].re += ej.re + ek.re;
                    e2_t[a].im += ej.im + ek.im;
                }
            }
        }
        gdft_arena_free(tmk);
    }

    for (int a = 0; a < n_act; a++) {
        const int w = act_idx[a];
        double e2r = 0.0, e2i = 0.0;
        for (int64_t gc = 0; gc < n_gc; gc++) {
            e2r += gc_e2[gc * n_act + a].re;
            e2i += gc_e2[gc * n_act + a].im;
        }
        const double er_raw = ctx->in->enuc + e1_all[w].re + 0.5 * e2r;
        const double ei_raw = e1_all[w].im + 0.5 * e2i;
        if (isfinite(er_raw)) {
            double er = er_raw;
            if (er > ctx->e_trial + ctx->e_cap)
                er = ctx->e_trial + ctx->e_cap;
            else if (er < ctx->e_trial - ctx->e_cap)
                er = ctx->e_trial - ctx->e_cap;
            w_el_re[w] = er;
            w_el_im[w] = isfinite(ei_raw) ? ei_raw : 0.0;
        }
    }
    gdft_arena_free(mk);
}

static void afqmc_meas_all(const afqmc_ctx *ctx, int nw, int nthreads, const double *weights, const double *wa_re,
    const double *wa_im, const double *wb_re, const double *wb_im, double *w_el_re, double *w_el_im, double *blk_num,
    double *blk_den, double *im_num, double *im_den) {
    if (!ctx->multi_det) {
        afqmc_meas_sdet(ctx, nw, nthreads, weights, wa_re, wa_im, wb_re, wb_im, w_el_re, w_el_im);
    } else {
        const int64_t sa = ctx->nmo * ctx->na, sb = ctx->spin_sym ? 0 : ctx->nmo * ctx->nb;
        (void)nthreads;
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int w = 0; w < nw; w++) {
            w_el_re[w] = ctx->e_trial;
            w_el_im[w] = 0.0;
            if (weights[w] <= 0.0)
                continue;
            const double *par = sa > 0 ? wa_re + (int64_t)w * sa : NULL;
            const double *pai = sa > 0 ? wa_im + (int64_t)w * sa : NULL;
            const double *pbr = sb > 0 ? wb_re + (int64_t)w * sb : par;
            const double *pbi = sb > 0 ? wb_im + (int64_t)w * sb : pai;
            afqmc_c128 ov_m = c_make(0.0, 0.0), el_m = c_make(0.0, 0.0);
            if (afqmc_eval_walker(ctx, par, pai, pbr, pbi, AFQMC_EVAL_E, &ov_m, NULL, NULL, &el_m) == 0 && isfinite(el_m.re)) {
                double er = el_m.re;
                if (er > ctx->e_trial + ctx->e_cap)
                    er = ctx->e_trial + ctx->e_cap;
                else if (er < ctx->e_trial - ctx->e_cap)
                    er = ctx->e_trial - ctx->e_cap;
                w_el_re[w] = er;
                w_el_im[w] = isfinite(el_m.im) ? el_m.im : 0.0;
            }
        }
    }
    for (int w = 0; w < nw; w++) {
        if (weights[w] <= 0.0)
            continue;
        *blk_num += weights[w] * w_el_re[w];
        *blk_den += weights[w];
        *im_num += weights[w] * w_el_im[w];
        *im_den += weights[w];
    }
}

int gdft_afqmc_run(const gdft_blas *blas, const gdft_afqmc_in *in, const gdft_afqmc_cfg *cfg_in, gdft_afqmc_res *res) {
    GDFT_SPAN_FN("afqmc");
    const int vrc = afqmc_validate_in(blas, in);
    if (vrc != GDFT_OK)
        return vrc;
    if (!res)
        return GDFT_ERR_NULL;

    gdft_afqmc_cfg cfg;
    if (cfg_in)
        cfg = *cfg_in;
    else
        gdft_afqmc_cfg_init(&cfg);

    if (cfg.n_walkers <= 0 || cfg.n_blocks <= 0 || cfg.n_steps_block <= 0 || cfg.n_equil_blocks < 0 ||
        cfg.dt <= 0.0 || cfg.reorth_steps <= 0 || cfg.pop_ctrl_steps <= 0 || cfg.taylor_order <= 0 ||
        cfg.energy_cap <= 0.0 || cfg.fb_cap <= 0.0 || cfg.ovlp_cut <= 0.0 || cfg.w_min <= 0.0 ||
        cfg.w_max < cfg.w_min || cfg.orth_cut <= 0.0 || cfg.lu_pivot_cut <= 0.0) {
        return GDFT_ERR_PARAM;
    }

    GDFT_SPAN_N("nmo", in->nmo);
    GDFT_SPAN_N("nchol", in->nchol);
    GDFT_SPAN_N("nw", cfg.n_walkers);

    double *caller_blocks = res->e_blocks;
    memset(res, 0, sizeof(*res));
    res->e_blocks = caller_blocks;

    const gdft_mark mk = gdft_arena_mark();
    afqmc_ctx ctx;
    afqmc_setup_ctx(&ctx, blas, in, &cfg);
    const int hrc = afqmc_init_ham(&ctx, 1);
    if (hrc != GDFT_OK) {
        gdft_arena_free(mk);
        return hrc;
    }

    const int64_t m = ctx.nmo, na = ctx.na, nb = ctx.nb;
    const int64_t sa = m * na;
    const int64_t sb = ctx.spin_sym ? 0 : m * nb;
    double *init_a = sa > 0 ? gdft_take((size_t)sa * sizeof(double)) : NULL;
    double *init_b = sb > 0 ? gdft_take((size_t)sb * sizeof(double)) : NULL;
    afqmc_init_ref(&ctx, init_a, init_b);

    afqmc_c128 ov0 = c_make(0.0, 0.0), el0 = c_make(0.0, 0.0);
    if (afqmc_eval_walker(&ctx, init_a, NULL, ctx.spin_sym ? init_a : init_b, NULL, AFQMC_EVAL_E, &ov0, NULL, NULL, &el0) !=
        0) {
        gdft_arena_free(mk);
        return GDFT_ERR_STATE;
    }
    ctx.e_trial = el0.re;
    res->e_trial = el0.re;

    const int nw = cfg.n_walkers;
    double *wa_re = sa > 0 ? gdft_take((size_t)((int64_t)nw * sa) * sizeof(double)) : NULL;
    double *wa_im = sa > 0 ? gdft_take((size_t)((int64_t)nw * sa) * sizeof(double)) : NULL;
    double *wb_re = sb > 0 ? gdft_take((size_t)((int64_t)nw * sb) * sizeof(double)) : NULL;
    double *wb_im = sb > 0 ? gdft_take((size_t)((int64_t)nw * sb) * sizeof(double)) : NULL;
    double *weights = gdft_take((size_t)nw * sizeof(double));
    afqmc_c128 *ovlps = gdft_take((size_t)nw * sizeof(afqmc_c128));
    gdft_rng *rngs = gdft_take((size_t)nw * sizeof(gdft_rng));
    double *blk_e = gdft_take((size_t)cfg.n_blocks * sizeof(double));
    double *w_el_re = gdft_take((size_t)nw * sizeof(double));
    double *w_el_im = gdft_take((size_t)nw * sizeof(double));
    int *w_killed = gdft_take((size_t)nw * sizeof(int));

    for (int w = 0; w < nw; w++) {
        if (sa > 0) {
            memcpy(wa_re + (int64_t)w * sa, init_a, (size_t)sa * sizeof(double));
            memset(wa_im + (int64_t)w * sa, 0, (size_t)sa * sizeof(double));
        }
        if (sb > 0) {
            memcpy(wb_re + (int64_t)w * sb, init_b, (size_t)sb * sizeof(double));
            memset(wb_im + (int64_t)w * sb, 0, (size_t)sb * sizeof(double));
        }
        weights[w] = 1.0;
        ovlps[w] = ov0;
        gdft_rng_seed_stream(&rngs[w], cfg.seed, (uint64_t)w);
    }

    gdft_rng master_rng;
    gdft_rng_seed(&master_rng, cfg.seed ^ UINT64_C(0xD1B54A32D192ED03));

    int nthreads = cfg.nthreads;
#ifdef _OPENMP
    if (nthreads <= 0)
        nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    (void)nthreads;
    const int prev_blas_thr = blas->get_threads ? blas->get_threads() : 1;
    if (blas->set_threads)
        blas->set_threads(1);

    double e_shift = ctx.e_trial;
    int64_t total_killed = 0;
    double w_sum_acc = 0.0;
    int64_t w_sum_cnt = 0;
    double im_num = 0.0, im_den = 0.0;
    int64_t step_global = 0;
    const int total_blocks = cfg.n_equil_blocks + cfg.n_blocks;

    for (int b = 0; b < total_blocks; b++) {
        double blk_num = 0.0, blk_den = 0.0;
        for (int st = 0; st < cfg.n_steps_block; st++) {
            step_global++;
            afqmc_prop_batch(&ctx, nw, nthreads, e_shift, rngs, wa_re, wa_im, wb_re, wb_im, weights, ovlps, w_killed);
            for (int w = 0; w < nw; w++)
                total_killed += w_killed[w];

            if ((step_global % cfg.reorth_steps) == 0)
                afqmc_reorth_all(&ctx, nw, nthreads, weights, ovlps, wa_re, wa_im, wb_re, wb_im);

            const int do_pop = ((step_global % cfg.pop_ctrl_steps) == 0);
            const int do_meas = (b >= cfg.n_equil_blocks) && (do_pop || st == cfg.n_steps_block - 1);
            if (do_meas) {
                afqmc_meas_all(&ctx, nw, nthreads, weights, wa_re, wa_im, wb_re, wb_im, w_el_re, w_el_im, &blk_num,
                    &blk_den, &im_num, &im_den);
            }

            if (do_pop) {
                const double w_tot = afqmc_comb_resample(&ctx, nw, &master_rng, weights, ovlps, wa_re, wa_im, wb_re,
                    wb_im);
                if (w_tot > 0.0) {
                    w_sum_acc += w_tot;
                    w_sum_cnt++;
                    if (b < cfg.n_equil_blocks) {
                        const double d_shift = log(w_tot / (double)nw) / ((double)cfg.pop_ctrl_steps * cfg.dt);
                        e_shift -= 0.5 * d_shift;
                        if (e_shift > ctx.e_trial + 2.0)
                            e_shift = ctx.e_trial + 2.0;
                        else if (e_shift < ctx.e_trial - 2.0)
                            e_shift = ctx.e_trial - 2.0;
                    }
                }
            }
        }
        if (b >= cfg.n_equil_blocks) {
            const int bi = b - cfg.n_equil_blocks;
            blk_e[bi] = (blk_den > 0.0) ? (blk_num / blk_den) : ctx.e_trial;
            if (res->e_blocks)
                res->e_blocks[bi] = blk_e[bi];
        }
    }

    if (blas->set_threads && prev_blas_thr > 0)
        blas->set_threads(prev_blas_thr);

    double mean = 0.0;
    for (int b = 0; b < cfg.n_blocks; b++)
        mean += blk_e[b];
    mean /= (double)cfg.n_blocks;

    double var = 0.0;
    if (cfg.n_blocks > 1) {
        for (int b = 0; b < cfg.n_blocks; b++) {
            const double d = blk_e[b] - mean;
            var += d * d;
        }
        var /= (double)cfg.n_blocks * (double)(cfg.n_blocks - 1);
    }

    res->e_tot = mean;
    res->e_err = sqrt(var);
    res->e_corr = mean - res->e_trial;
    res->e_imag = (im_den > 0.0) ? (im_num / im_den) : 0.0;
    res->avg_weight = (w_sum_cnt > 0) ? (w_sum_acc / (double)w_sum_cnt) : (double)nw;
    res->n_killed = total_killed;

    gdft_arena_free(mk);
    return GDFT_OK;
}
