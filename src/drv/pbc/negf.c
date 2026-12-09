/* Native C11 float64 Non-Equilibrium Green's Functions (NEGF) quantum transport kernels. */
#include "gdft/gdft_negf.h"
#include "gdft/gdft_api.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_common.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

#define GDFT_NEGF_PI 3.14159265358979323846264338327950288
#define GDFT_NEGF_AU_KELVIN (GDFT_HARTREE_J / GDFT_BOLTZMANN_JK)
#define GDFT_NEGF_GL_TOL 1e-15
#define GDFT_NEGF_GL_MAX_ITER 64
#define GDFT_NEGF_BOSE_TAYLOR 1e-4
#define GDFT_NEGF_EXP_CLAMP 50.0

void gdft_negf_cfg_init(gdft_negf_cfg *cfg) {
    if (!cfg)
        return;
    cfg->sr_tol = GDFT_NEGF_SR_TOL;
    cfg->sr_max_iter = GDFT_NEGF_SR_MAX_ITER;
    cfg->eta = GDFT_NEGF_ETA;
    cfg->eta_dev = GDFT_NEGF_ETA_DEV;
    cfg->temp_k = GDFT_NEGF_TEMP_K;
    cfg->n_quad = GDFT_NEGF_N_QUAD;
    cfg->fermi_cut = GDFT_NEGF_FERMI_CUT;
    cfg->spin_deg = GDFT_NEGF_SPIN_DEG;
    cfg->nthreads = 1;
}

static gdft_negf_cfg negf_resolve_cfg(const gdft_negf_cfg *cfg) {
    gdft_negf_cfg c;
    if (cfg)
        c = *cfg;
    else
        gdft_negf_cfg_init(&c);
    return c;
}

static int negf_valid_cfg(const gdft_negf_cfg *c) {
    if (!(c->sr_tol > 0.0) || !isfinite(c->sr_tol))
        return 0;
    if (c->sr_max_iter <= 0)
        return 0;
    if (!(c->eta > 0.0) || !isfinite(c->eta))
        return 0;
    if (c->eta_dev < 0.0 || !isfinite(c->eta_dev))
        return 0;
    if (c->temp_k < 0.0 || !isfinite(c->temp_k))
        return 0;
    if (c->n_quad <= 0)
        return 0;
    if (!(c->fermi_cut > 0.0) || !isfinite(c->fermi_cut))
        return 0;
    if (!(c->spin_deg > 0.0) || !isfinite(c->spin_deg))
        return 0;
    return 1;
}

#ifdef _OPENMP
static int negf_threads(const gdft_negf_cfg *c) {
    return c->nthreads > 0 ? c->nthreads : 1;
}
#endif

static void negf_zsplit(int m, int n, const double *z, int conj_t, double *re, double *im) {
    if (!conj_t) {
        const size_t mn = (size_t)m * (size_t)n;
        for (size_t i = 0; i < mn; i++) {
            re[i] = z[2 * i];
            im[i] = z[2 * i + 1];
        }
    } else {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                const size_t src = (size_t)j * (size_t)m + (size_t)i;
                const size_t dst = (size_t)i * (size_t)n + (size_t)j;
                re[dst] = z[2 * src];
                im[dst] = -z[2 * src + 1];
            }
        }
    }
}

/* Complex GEMM: C = alpha * op(A) * op(B) + beta * C; op = 0 (N) or 1 (H = conj transpose). */
static void negf_zgemm(const gdft_blas *blas, int m, int n, int k, int op_a, int op_b,
    double alpha, const double *a, const double *b, double beta, double *c) {
    if (blas && blas->dgemm) {
        const gdft_mark mark = gdft_arena_mark();
        const size_t sa = (size_t)m * (size_t)k;
        const size_t sb = (size_t)k * (size_t)n;
        const size_t sc = (size_t)m * (size_t)n;
        double *ar = gdft_take(sa * sizeof(double));
        double *ai = gdft_take(sa * sizeof(double));
        double *br = gdft_take(sb * sizeof(double));
        double *bi = gdft_take(sb * sizeof(double));
        double *cr = gdft_take(sc * sizeof(double));
        double *ci = gdft_take(sc * sizeof(double));
        negf_zsplit(m, k, a, op_a, ar, ai);
        negf_zsplit(k, n, b, op_b, br, bi);
        if (beta != 0.0) {
            for (size_t i = 0; i < sc; i++) {
                cr[i] = c[2 * i];
                ci[i] = c[2 * i + 1];
            }
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, alpha, ar, k, br, n, beta, cr, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, -alpha, ai, k, bi, n, 1.0, cr, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, alpha, ar, k, bi, n, beta, ci, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, alpha, ai, k, br, n, 1.0, ci, n);
        for (size_t i = 0; i < sc; i++) {
            c[2 * i] = cr[i];
            c[2 * i + 1] = ci[i];
        }
        gdft_arena_free(mark);
        return;
    }
    const size_t sc = (size_t)m * (size_t)n;
    if (beta == 0.0) {
        memset(c, 0, 2 * sc * sizeof(double));
    } else if (beta != 1.0) {
        for (size_t i = 0; i < 2 * sc; i++)
            c[i] *= beta;
    }
    for (int i = 0; i < m; i++) {
        double *ci_row = c + 2 * (size_t)i * (size_t)n;
        for (int p = 0; p < k; p++) {
            const size_t ia = op_a ? ((size_t)p * (size_t)m + (size_t)i) : ((size_t)i * (size_t)k + (size_t)p);
            const double ar = alpha * a[2 * ia];
            const double ai = alpha * (op_a ? -a[2 * ia + 1] : a[2 * ia + 1]);
            for (int j = 0; j < n; j++) {
                const size_t ib = op_b ? ((size_t)j * (size_t)k + (size_t)p) : ((size_t)p * (size_t)n + (size_t)j);
                const double br = b[2 * ib];
                const double bi = op_b ? -b[2 * ib + 1] : b[2 * ib + 1];
                ci_row[2 * j] += ar * br - ai * bi;
                ci_row[2 * j + 1] += ar * bi + ai * br;
            }
        }
    }
}

/* Complex LU factorization with partial pivoting in place. Returns 0 on success, -1 if singular. */
static int negf_zlu_factor(int n, double *lu, int *piv) {
    for (int k = 0; k < n; k++) {
        int p = k;
        double max2 = 0.0;
        for (int i = k; i < n; i++) {
            const size_t idx = (size_t)i * (size_t)n + (size_t)k;
            const double re = lu[2 * idx];
            const double im = lu[2 * idx + 1];
            const double n2 = re * re + im * im;
            if (n2 > max2) {
                max2 = n2;
                p = i;
            }
        }
        if (!(max2 > 0.0) || !isfinite(max2))
            return -1;
        piv[k] = p;
        if (p != k) {
            double *rk = lu + 2 * (size_t)k * (size_t)n;
            double *rp = lu + 2 * (size_t)p * (size_t)n;
            for (int j = 0; j < 2 * n; j++) {
                const double tmp = rk[j];
                rk[j] = rp[j];
                rp[j] = tmp;
            }
        }
        const size_t kk = (size_t)k * (size_t)n + (size_t)k;
        const double inv_r = lu[2 * kk] / max2;
        const double inv_i = -lu[2 * kk + 1] / max2;
        const double *rk = lu + 2 * (size_t)k * (size_t)n;
        for (int i = k + 1; i < n; i++) {
            double *ri = lu + 2 * (size_t)i * (size_t)n;
            const double ar = ri[2 * k];
            const double ai = ri[2 * k + 1];
            const double lr = ar * inv_r - ai * inv_i;
            const double li = ar * inv_i + ai * inv_r;
            ri[2 * k] = lr;
            ri[2 * k + 1] = li;
            for (int j = k + 1; j < n; j++) {
                const double ur = rk[2 * j];
                const double ui = rk[2 * j + 1];
                ri[2 * j] -= lr * ur - li * ui;
                ri[2 * j + 1] -= lr * ui + li * ur;
            }
        }
    }
    return 0;
}

/* Solve P*L*U * X = B in place for B of shape (n, m) complex. */
static void negf_zlu_backsub(int n, int m, const double *lu, const int *piv, double *b) {
    for (int k = 0; k < n; k++) {
        const int p = piv[k];
        if (p != k) {
            double *bk = b + 2 * (size_t)k * (size_t)m;
            double *bp = b + 2 * (size_t)p * (size_t)m;
            for (int j = 0; j < 2 * m; j++) {
                const double tmp = bk[j];
                bk[j] = bp[j];
                bp[j] = tmp;
            }
        }
    }
    for (int i = 1; i < n; i++) {
        const double *li_row = lu + 2 * (size_t)i * (size_t)n;
        double *bi_row = b + 2 * (size_t)i * (size_t)m;
        for (int k = 0; k < i; k++) {
            const double lr = li_row[2 * k];
            const double li = li_row[2 * k + 1];
            const double *bk_row = b + 2 * (size_t)k * (size_t)m;
            for (int j = 0; j < m; j++) {
                const double br = bk_row[2 * j];
                const double bi = bk_row[2 * j + 1];
                bi_row[2 * j] -= lr * br - li * bi;
                bi_row[2 * j + 1] -= lr * bi + li * br;
            }
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        const double *ui_row = lu + 2 * (size_t)i * (size_t)n;
        double *bi_row = b + 2 * (size_t)i * (size_t)m;
        for (int k = i + 1; k < n; k++) {
            const double ur = ui_row[2 * k];
            const double ui = ui_row[2 * k + 1];
            const double *bk_row = b + 2 * (size_t)k * (size_t)m;
            for (int j = 0; j < m; j++) {
                const double br = bk_row[2 * j];
                const double bi = bk_row[2 * j + 1];
                bi_row[2 * j] -= ur * br - ui * bi;
                bi_row[2 * j + 1] -= ur * bi + ui * br;
            }
        }
        const double dr = ui_row[2 * i];
        const double di = ui_row[2 * i + 1];
        const double d2 = dr * dr + di * di;
        const double inv_r = dr / d2;
        const double inv_i = -di / d2;
        for (int j = 0; j < m; j++) {
            const double br = bi_row[2 * j];
            const double bi = bi_row[2 * j + 1];
            bi_row[2 * j] = br * inv_r - bi * inv_i;
            bi_row[2 * j + 1] = br * inv_i + bi * inv_r;
        }
    }
}

/* Invert complex n x n matrix A into A_inv (may alias A). Returns 0 on success. */
static int negf_zinv(int n, const double *a, double *a_inv) {
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)n * (size_t)n;
    double *lu = gdft_take(2 * nn * sizeof(double));
    int *piv = gdft_take((size_t)n * sizeof(int));
    memcpy(lu, a, 2 * nn * sizeof(double));
    if (negf_zlu_factor(n, lu, piv) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    memset(a_inv, 0, 2 * nn * sizeof(double));
    for (int i = 0; i < n; i++)
        a_inv[2 * ((size_t)i * (size_t)n + (size_t)i)] = 1.0;
    negf_zlu_backsub(n, n, lu, piv, a_inv);
    gdft_arena_free(mark);
    return 0;
}

static double negf_zmax_abs(size_t nn, const double *a) {
    double m = 0.0;
    for (size_t i = 0; i < nn; i++) {
        const double r = a[2 * i];
        const double im = a[2 * i + 1];
        const double v = sqrt(r * r + im * im);
        if (v > m)
            m = v;
    }
    return m;
}

/* Build M = (E + i*eta) * S - H for n x n block (S == NULL means identity). */
static void negf_build_onsite(int n, double zr, double zi, const double *h, const double *s, double *out) {
    const size_t nn = (size_t)n * (size_t)n;
    if (s) {
        for (size_t i = 0; i < nn; i++) {
            const double sr = s[2 * i];
            const double si = s[2 * i + 1];
            out[2 * i] = zr * sr - zi * si - h[2 * i];
            out[2 * i + 1] = zr * si + zi * sr - h[2 * i + 1];
        }
    } else {
        for (size_t i = 0; i < nn; i++) {
            out[2 * i] = -h[2 * i];
            out[2 * i + 1] = -h[2 * i + 1];
        }
        for (int i = 0; i < n; i++) {
            const size_t ii = (size_t)i * (size_t)n + (size_t)i;
            out[2 * ii] += zr;
            out[2 * ii + 1] += zi;
        }
    }
}

/* Build T = (E + i*eta) * op(S) - op(H) for m x n block (S == NULL means zero). */
static void negf_build_coupling(int m, int n, double zr, double zi, const double *h, const double *s,
    int conj_t, double *out) {
    if (!conj_t) {
        const size_t mn = (size_t)m * (size_t)n;
        if (s) {
            for (size_t i = 0; i < mn; i++) {
                const double sr = s[2 * i];
                const double si = s[2 * i + 1];
                out[2 * i] = zr * sr - zi * si - h[2 * i];
                out[2 * i + 1] = zr * si + zi * sr - h[2 * i + 1];
            }
        } else {
            for (size_t i = 0; i < mn; i++) {
                out[2 * i] = -h[2 * i];
                out[2 * i + 1] = -h[2 * i + 1];
            }
        }
    } else {
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                const size_t src = (size_t)j * (size_t)m + (size_t)i;
                const size_t dst = (size_t)i * (size_t)n + (size_t)j;
                const double hr = h[2 * src];
                const double hi = -h[2 * src + 1];
                if (s) {
                    const double sr = s[2 * src];
                    const double si = -s[2 * src + 1];
                    out[2 * dst] = zr * sr - zi * si - hr;
                    out[2 * dst + 1] = zr * si + zi * sr - hi;
                } else {
                    out[2 * dst] = -hr;
                    out[2 * dst + 1] = -hi;
                }
            }
        }
    }
}

int gdft_negf_surface_gf(const gdft_blas *blas, int nb, const double *h0, const double *s0,
    const double *h1, const double *s1, double energy, int side, const gdft_negf_cfg *cfg,
    double *g_surf, int *iters_out) {
    GDFT_SPAN_FN("negf");
    GDFT_SPAN_N("nb", nb);
    if (nb <= 0 || !h0 || !h1 || !g_surf || !isfinite(energy))
        return GDFT_ERR_PARAM;
    if (side != GDFT_NEGF_LEAD_RIGHT && side != GDFT_NEGF_LEAD_LEFT)
        return GDFT_ERR_PARAM;
    const gdft_negf_cfg c = negf_resolve_cfg(cfg);
    if (!negf_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nb * (size_t)nb;
    const size_t bytes = 2 * nn * sizeof(double);
    double *ds = gdft_take(bytes);
    double *d = gdft_take(bytes);
    double *a = gdft_take(bytes);
    double *b = gdft_take(bytes);
    double *lu = gdft_take(bytes);
    double *xa = gdft_take(bytes);
    double *xb = gdft_take(bytes);
    double *anew = gdft_take(bytes);
    double *bnew = gdft_take(bytes);
    int *piv = gdft_take((size_t)nb * sizeof(int));

    negf_build_onsite(nb, energy, c.eta, h0, s0, ds);
    memcpy(d, ds, bytes);
    const int rev = (side == GDFT_NEGF_LEAD_LEFT);
    negf_build_coupling(nb, nb, energy, c.eta, h1, s1, rev, a);
    negf_build_coupling(nb, nb, energy, c.eta, h1, s1, !rev, b);

    int converged = 0;
    int iter = 0;
    for (; iter < c.sr_max_iter; iter++) {
        const double err_a = negf_zmax_abs(nn, a);
        const double err_b = negf_zmax_abs(nn, b);
        if ((err_a > err_b ? err_a : err_b) < c.sr_tol) {
            converged = 1;
            break;
        }
        memcpy(lu, d, bytes);
        if (negf_zlu_factor(nb, lu, piv) != 0) {
            gdft_arena_free(mark);
            return GDFT_ERR_RUNTIME;
        }
        memcpy(xa, a, bytes);
        memcpy(xb, b, bytes);
        negf_zlu_backsub(nb, nb, lu, piv, xa);
        negf_zlu_backsub(nb, nb, lu, piv, xb);

        negf_zgemm(blas, nb, nb, nb, 0, 0, -1.0, a, xb, 1.0, ds);
        negf_zgemm(blas, nb, nb, nb, 0, 0, -1.0, a, xb, 1.0, d);
        negf_zgemm(blas, nb, nb, nb, 0, 0, -1.0, b, xa, 1.0, d);
        negf_zgemm(blas, nb, nb, nb, 0, 0, -1.0, a, xa, 0.0, anew);
        negf_zgemm(blas, nb, nb, nb, 0, 0, -1.0, b, xb, 0.0, bnew);
        memcpy(a, anew, bytes);
        memcpy(b, bnew, bytes);
    }
    if (!converged) {
        const double err_a = negf_zmax_abs(nn, a);
        const double err_b = negf_zmax_abs(nn, b);
        if ((err_a > err_b ? err_a : err_b) < c.sr_tol)
            converged = 1;
    }
    if (iters_out)
        *iters_out = iter;

    const int rc_inv = negf_zinv(nb, ds, g_surf);
    if (rc_inv != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }

    /* Polish g_surf against the exact Dyson equation (D0 - A0 g B0) g = I. */
    negf_build_onsite(nb, energy, c.eta, h0, s0, d);
    negf_build_coupling(nb, nb, energy, c.eta, h1, s1, rev, a);
    negf_build_coupling(nb, nb, energy, c.eta, h1, s1, !rev, b);
    for (int p = 0; p < c.sr_max_iter; p++) {
        negf_zgemm(blas, nb, nb, nb, 0, 0, 1.0, a, g_surf, 0.0, xa);
        memcpy(ds, d, bytes);
        negf_zgemm(blas, nb, nb, nb, 0, 0, -1.0, xa, b, 1.0, ds);
        negf_zgemm(blas, nb, nb, nb, 0, 0, 1.0, ds, g_surf, 0.0, xb);
        for (int i = 0; i < nb; i++)
            xb[2 * ((size_t)i * (size_t)nb + (size_t)i)] -= 1.0;
        if (negf_zmax_abs(nn, xb) < c.sr_tol) {
            converged = 1;
            break;
        }
        if (negf_zinv(nb, ds, anew) != 0)
            break;
        for (size_t i = 0; i < 2 * nn; i++)
            g_surf[i] = 0.5 * (g_surf[i] + anew[i]);
    }
    gdft_arena_free(mark);
    return converged ? GDFT_OK : GDFT_ERR_NOT_CONVERGED;
}

int gdft_negf_self_energy(const gdft_blas *blas, int nd, int nb, const double *v_dl,
    const double *s_dl, const double *g_surf, double energy, const gdft_negf_cfg *cfg,
    double *sigma, double *gamma) {
    GDFT_SPAN_FN("negf");
    if (nd <= 0 || nb <= 0 || !v_dl || !g_surf || !sigma || !isfinite(energy))
        return GDFT_ERR_PARAM;
    const gdft_negf_cfg c = negf_resolve_cfg(cfg);
    if (!negf_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    const size_t n_dn = (size_t)nd * (size_t)nb;
    double *t_dl = gdft_take(2 * n_dn * sizeof(double));
    double *t_ld = gdft_take(2 * n_dn * sizeof(double));
    double *tmp = gdft_take(2 * n_dn * sizeof(double));

    negf_build_coupling(nd, nb, energy, 0.0, v_dl, s_dl, 0, t_dl);
    negf_build_coupling(nb, nd, energy, 0.0, v_dl, s_dl, 1, t_ld);
    negf_zgemm(blas, nd, nb, nb, 0, 0, 1.0, t_dl, g_surf, 0.0, tmp);
    negf_zgemm(blas, nd, nd, nb, 0, 0, 1.0, tmp, t_ld, 0.0, sigma);

    if (gamma) {
        for (int i = 0; i < nd; i++) {
            for (int j = 0; j < nd; j++) {
                const size_t ij = (size_t)i * (size_t)nd + (size_t)j;
                const size_t ji = (size_t)j * (size_t)nd + (size_t)i;
                const double sr = sigma[2 * ij];
                const double si = sigma[2 * ij + 1];
                const double ar = sigma[2 * ji];
                const double ai = -sigma[2 * ji + 1];
                gamma[2 * ij] = -(si - ai);
                gamma[2 * ij + 1] = sr - ar;
            }
        }
    }
    gdft_arena_free(mark);
    return GDFT_OK;
}

int gdft_negf_device_gf(const gdft_blas *blas, int nd, const double *h_d, const double *s_d,
    const double *sigma_l, const double *sigma_r, double energy, const gdft_negf_cfg *cfg,
    double *g_r) {
    GDFT_SPAN_FN("negf");
    (void)blas;
    if (nd <= 0 || !h_d || !g_r || !isfinite(energy))
        return GDFT_ERR_PARAM;
    const gdft_negf_cfg c = negf_resolve_cfg(cfg);
    if (!negf_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nd * (size_t)nd;
    double *mat = gdft_take(2 * nn * sizeof(double));
    negf_build_onsite(nd, energy, c.eta_dev, h_d, s_d, mat);
    if (sigma_l) {
        for (size_t i = 0; i < 2 * nn; i++)
            mat[i] -= sigma_l[i];
    }
    if (sigma_r) {
        for (size_t i = 0; i < 2 * nn; i++)
            mat[i] -= sigma_r[i];
    }
    const int rc = negf_zinv(nd, mat, g_r);
    gdft_arena_free(mark);
    return rc == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}

/* Real and imaginary parts of Tr[A * B] for n x n complex matrices. */
static void negf_ztrace_prod(int n, const double *a, const double *b, double *tr_re, double *tr_im) {
    double sr = 0.0;
    double si = 0.0;
    for (int i = 0; i < n; i++) {
        const double *ai_row = a + 2 * (size_t)i * (size_t)n;
        for (int j = 0; j < n; j++) {
            const size_t ji = (size_t)j * (size_t)n + (size_t)i;
            const double ar = ai_row[2 * j];
            const double ai = ai_row[2 * j + 1];
            const double br = b[2 * ji];
            const double bi = b[2 * ji + 1];
            sr += ar * br - ai * bi;
            si += ar * bi + ai * br;
        }
    }
    if (tr_re)
        *tr_re = sr;
    if (tr_im)
        *tr_im = si;
}

/* Compute eigenchannel transmissions via Gamma_L^{1/2} G^r Gamma_R G^a Gamma_L^{1/2}. */
static int negf_eigenchannels(const gdft_blas *blas, int nd, const double *g_r,
    const double *gamma_l, const double *gamma_r, double *channels) {
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nd * (size_t)nd;
    const size_t bytes = 2 * nn * sizeof(double);
    double *w = gdft_take((size_t)nd * sizeof(double));
    double *u = gdft_take(bytes);
    double *gl_half = gdft_take(bytes);
    double *tmp1 = gdft_take(bytes);
    double *tmp2 = gdft_take(bytes);
    double *tmat = gdft_take(bytes);

    if (gdft_zheev_z(blas, nd, gamma_l, w, u, 1) != 0) {
        gdft_arena_free(mark);
        return GDFT_ERR_RUNTIME;
    }
    for (int i = 0; i < nd; i++) {
        const double sw = w[i] > 0.0 ? sqrt(w[i]) : 0.0;
        for (int r = 0; r < nd; r++) {
            const size_t idx = (size_t)r * (size_t)nd + (size_t)i;
            tmp1[2 * idx] = u[2 * idx] * sw;
            tmp1[2 * idx + 1] = u[2 * idx + 1] * sw;
        }
    }
    negf_zgemm(blas, nd, nd, nd, 0, 1, 1.0, tmp1, u, 0.0, gl_half);

    /* tmat = gl_half * g_r * gamma_r * g_r^H * gl_half */
    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, gl_half, g_r, 0.0, tmp1);
    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, tmp1, gamma_r, 0.0, tmp2);
    negf_zgemm(blas, nd, nd, nd, 0, 1, 1.0, tmp2, tmp1, 0.0, tmat);

    for (int i = 0; i < nd; i++) {
        for (int j = i; j < nd; j++) {
            const size_t ij = (size_t)i * (size_t)nd + (size_t)j;
            const size_t ji = (size_t)j * (size_t)nd + (size_t)i;
            const double mr = 0.5 * (tmat[2 * ij] + tmat[2 * ji]);
            const double mi = 0.5 * (tmat[2 * ij + 1] - tmat[2 * ji + 1]);
            tmat[2 * ij] = mr;
            tmat[2 * ij + 1] = mi;
            tmat[2 * ji] = mr;
            tmat[2 * ji + 1] = -mi;
        }
    }
    const int rc = gdft_zheev_z(blas, nd, tmat, w, NULL, 1);
    if (rc == 0) {
        for (int i = 0; i < nd; i++)
            channels[i] = w[nd - 1 - i];
    }
    gdft_arena_free(mark);
    return rc == 0 ? GDFT_OK : GDFT_ERR_RUNTIME;
}

int gdft_negf_trans_point(const gdft_blas *blas, int nd, const double *g_r, const double *s_d,
    const double *gamma_l, const double *gamma_r, double *trans_out, double *dos_out,
    double *channels_out) {
    GDFT_SPAN_FN("negf");
    if (nd <= 0 || !g_r || !gamma_l || !gamma_r)
        return GDFT_ERR_PARAM;

    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nd * (size_t)nd;
    const size_t bytes = 2 * nn * sizeof(double);

    if (trans_out) {
        double *gl_gr = gdft_take(bytes);
        double *gr_ga = gdft_take(bytes);
        negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, gamma_l, g_r, 0.0, gl_gr);
        negf_zgemm(blas, nd, nd, nd, 0, 1, 1.0, gamma_r, g_r, 0.0, gr_ga);
        double tr_re = 0.0;
        negf_ztrace_prod(nd, gl_gr, gr_ga, &tr_re, NULL);
        *trans_out = tr_re;
    }

    if (dos_out) {
        double im_tr = 0.0;
        if (s_d) {
            negf_ztrace_prod(nd, g_r, s_d, NULL, &im_tr);
        } else {
            for (int i = 0; i < nd; i++)
                im_tr += g_r[2 * ((size_t)i * (size_t)nd + (size_t)i) + 1];
        }
        *dos_out = -im_tr / GDFT_NEGF_PI;
    }

    int rc = GDFT_OK;
    if (channels_out)
        rc = negf_eigenchannels(blas, nd, g_r, gamma_l, gamma_r, channels_out);

    gdft_arena_free(mark);
    return rc;
}

/* Evaluate one energy point for a full two-terminal junction. */
static int negf_eval_energy(const gdft_blas *blas, int nd, int nl, int nr, const double *h_d,
    const double *s_d, const double *hl0, const double *sl0, const double *hl1, const double *sl1,
    const double *v_dl, const double *s_dl, const double *hr0, const double *sr0, const double *hr1,
    const double *sr1, const double *v_dr, const double *s_dr, double energy,
    const gdft_negf_cfg *cfg, double *trans_out, double *dos_out, double *channels_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *gl = gdft_take(2 * (size_t)nl * (size_t)nl * sizeof(double));
    double *gr = gdft_take(2 * (size_t)nr * (size_t)nr * sizeof(double));
    double *sig_l = gdft_take(2 * (size_t)nd * (size_t)nd * sizeof(double));
    double *sig_r = gdft_take(2 * (size_t)nd * (size_t)nd * sizeof(double));
    double *gam_l = gdft_take(2 * (size_t)nd * (size_t)nd * sizeof(double));
    double *gam_r = gdft_take(2 * (size_t)nd * (size_t)nd * sizeof(double));
    double *g_d = gdft_take(2 * (size_t)nd * (size_t)nd * sizeof(double));

    int rc = gdft_negf_surface_gf(blas, nl, hl0, sl0, hl1, sl1, energy, GDFT_NEGF_LEAD_LEFT, cfg, gl, NULL);
    if (rc == GDFT_OK)
        rc = gdft_negf_surface_gf(blas, nr, hr0, sr0, hr1, sr1, energy, GDFT_NEGF_LEAD_RIGHT, cfg, gr, NULL);
    if (rc == GDFT_OK)
        rc = gdft_negf_self_energy(blas, nd, nl, v_dl, s_dl, gl, energy, cfg, sig_l, gam_l);
    if (rc == GDFT_OK)
        rc = gdft_negf_self_energy(blas, nd, nr, v_dr, s_dr, gr, energy, cfg, sig_r, gam_r);
    if (rc == GDFT_OK)
        rc = gdft_negf_device_gf(blas, nd, h_d, s_d, sig_l, sig_r, energy, cfg, g_d);
    if (rc == GDFT_OK)
        rc = gdft_negf_trans_point(blas, nd, g_d, s_d, gam_l, gam_r, trans_out, dos_out, channels_out);

    gdft_arena_free(mark);
    return rc;
}

int gdft_negf_spectrum(const gdft_blas *blas, int nd, int nl, int nr, const double *h_d,
    const double *s_d, const double *hl0, const double *sl0, const double *hl1, const double *sl1,
    const double *v_dl, const double *s_dl, const double *hr0, const double *sr0, const double *hr1,
    const double *sr1, const double *v_dr, const double *s_dr, int n_e, const double *energies,
    const gdft_negf_cfg *cfg, double *trans, double *dos, double *channels) {
    GDFT_SPAN_FN("negf");
    GDFT_SPAN_N("n_e", n_e);
    if (nd <= 0 || nl <= 0 || nr <= 0 || n_e <= 0)
        return GDFT_ERR_PARAM;
    if (!h_d || !hl0 || !hl1 || !v_dl || !hr0 || !hr1 || !v_dr || !energies)
        return GDFT_ERR_PARAM;
    const gdft_negf_cfg c = negf_resolve_cfg(cfg);
    if (!negf_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    int first_err = GDFT_OK;
#ifdef _OPENMP
    const int nth = negf_threads(&c);
#pragma omp parallel for schedule(dynamic) num_threads(nth)
#endif
    for (int k = 0; k < n_e; k++) {
        double *t_p = trans ? (trans + k) : NULL;
        double *d_p = dos ? (dos + k) : NULL;
        double *ch_p = channels ? (channels + (size_t)k * (size_t)nd) : NULL;
        const int rc = negf_eval_energy(blas, nd, nl, nr, h_d, s_d, hl0, sl0, hl1, sl1, v_dl, s_dl,
            hr0, sr0, hr1, sr1, v_dr, s_dr, energies[k], &c, t_p, d_p, ch_p);
        if (rc != GDFT_OK) {
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                if (first_err == GDFT_OK)
                    first_err = rc;
            }
        }
    }
    return first_err;
}

/* Compute n-point Gauss-Legendre quadrature nodes and weights on [a, b]. */
static void negf_gl_nodes(int n, double a, double b, double *x, double *w) {
    const int m = (n + 1) / 2;
    const double xm = 0.5 * (b + a);
    const double xl = 0.5 * (b - a);
    for (int i = 0; i < m; i++) {
        double z = cos(GDFT_NEGF_PI * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < GDFT_NEGF_GL_MAX_ITER; it++) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 - ((double)j - 1.0) * p3) / (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) <= GDFT_NEGF_GL_TOL)
                break;
        }
        x[i] = xm - xl * z;
        x[n - 1 - i] = xm + xl * z;
        const double wi = 2.0 * xl / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
}

static double negf_fermi(double de, double kt) {
    if (kt <= 0.0)
        return de < 0.0 ? 1.0 : (de > 0.0 ? 0.0 : 0.5);
    const double u = de / kt;
    if (u > GDFT_NEGF_EXP_CLAMP)
        return 0.0;
    if (u < -GDFT_NEGF_EXP_CLAMP)
        return 1.0;
    if (u >= 0.0) {
        const double eu = exp(-u);
        return eu / (1.0 + eu);
    }
    return 1.0 / (1.0 + exp(u));
}

int gdft_negf_iv(const gdft_blas *blas, int nd, int nl, int nr, const double *h_d,
    const double *s_d, const double *hl0, const double *sl0, const double *hl1, const double *sl1,
    const double *v_dl, const double *s_dl, const double *hr0, const double *sr0, const double *hr1,
    const double *sr1, const double *v_dr, const double *s_dr, double e_fermi, int n_bias,
    const double *biases, const gdft_negf_cfg *cfg, double *currents) {
    GDFT_SPAN_FN("negf");
    GDFT_SPAN_N("n_bias", n_bias);
    if (nd <= 0 || nl <= 0 || nr <= 0 || n_bias <= 0 || !isfinite(e_fermi))
        return GDFT_ERR_PARAM;
    if (!h_d || !hl0 || !hl1 || !v_dl || !hr0 || !hr1 || !v_dr || !biases || !currents)
        return GDFT_ERR_PARAM;
    const gdft_negf_cfg c = negf_resolve_cfg(cfg);
    if (!negf_valid_cfg(&c))
        return GDFT_ERR_PARAM;

    const double kt = c.temp_k / GDFT_NEGF_AU_KELVIN;
    const double pref = c.spin_deg / (2.0 * GDFT_NEGF_PI);
    const double pad = c.fermi_cut * kt;

    int first_err = GDFT_OK;
#ifdef _OPENMP
    const int nth = negf_threads(&c);
#pragma omp parallel for schedule(dynamic) num_threads(nth)
#endif
    for (int iv = 0; iv < n_bias; iv++) {
        const double v = biases[iv];
        if (v == 0.0) {
            currents[iv] = 0.0;
            continue;
        }
        const double mu_l = e_fermi + 0.5 * v;
        const double mu_r = e_fermi - 0.5 * v;
        const double e_lo = (mu_l < mu_r ? mu_l : mu_r) - pad;
        const double e_hi = (mu_l > mu_r ? mu_l : mu_r) + pad;

        const gdft_mark mark = gdft_arena_mark();
        double *eq = gdft_take((size_t)c.n_quad * sizeof(double));
        double *wq = gdft_take((size_t)c.n_quad * sizeof(double));
        negf_gl_nodes(c.n_quad, e_lo, e_hi, eq, wq);

        double acc = 0.0;
        int local_err = GDFT_OK;
        for (int q = 0; q < c.n_quad; q++) {
            const double df = negf_fermi(eq[q] - mu_l, kt) - negf_fermi(eq[q] - mu_r, kt);
            if (df == 0.0)
                continue;
            double tr = 0.0;
            const int rc = negf_eval_energy(blas, nd, nl, nr, h_d, s_d, hl0, sl0, hl1, sl1, v_dl,
                s_dl, hr0, sr0, hr1, sr1, v_dr, s_dr, eq[q], &c, &tr, NULL, NULL);
            if (rc != GDFT_OK) {
                local_err = rc;
                break;
            }
            acc += wq[q] * tr * df;
        }
        gdft_arena_free(mark);
        currents[iv] = pref * acc;
        if (local_err != GDFT_OK) {
#ifdef _OPENMP
#pragma omp critical
#endif
            {
                if (first_err == GDFT_OK)
                    first_err = local_err;
            }
        }
    }
    return first_err;
}

/* Derivatives of h(u) = u / (exp(u) - 1) for LOE thermal broadening. */
static void negf_bose_derivs(double u, double *dh, double *d2h) {
    if (fabs(u) < GDFT_NEGF_BOSE_TAYLOR) {
        const double u2 = u * u;
        *dh = -0.5 + u / 6.0 - (u * u2) / 180.0;
        *d2h = (1.0 / 6.0) - u2 / 60.0 + (u2 * u2) / 1260.0;
        return;
    }
    if (u > GDFT_NEGF_EXP_CLAMP) {
        *dh = 0.0;
        *d2h = 0.0;
        return;
    }
    if (u < -GDFT_NEGF_EXP_CLAMP) {
        *dh = -1.0;
        *d2h = 0.0;
        return;
    }
    const double eu = exp(u);
    const double d = eu - 1.0;
    const double d2 = d * d;
    *dh = (eu * (1.0 - u) - 1.0) / d2;
    *d2h = (eu * ((u - 2.0) * eu + u + 2.0)) / (d2 * d);
}

int gdft_negf_loe_iets(const gdft_blas *blas, int nd, const double *g_r, const double *gamma_l,
    const double *gamma_r, int n_modes, const double *omega, const double *ep_mats, int n_bias,
    const double *biases, const gdft_negf_cfg *cfg, double *gamma_sym, double *gamma_asym,
    double *dg_inel, double *iets) {
    GDFT_SPAN_FN("negf");
    if (nd <= 0 || n_modes <= 0 || n_bias < 0)
        return GDFT_ERR_PARAM;
    if (!g_r || !gamma_l || !gamma_r || !omega || !ep_mats)
        return GDFT_ERR_PARAM;
    if (n_bias > 0 && !biases)
        return GDFT_ERR_PARAM;
    const gdft_negf_cfg c = negf_resolve_cfg(cfg);
    if (!negf_valid_cfg(&c))
        return GDFT_ERR_PARAM;
    for (int l = 0; l < n_modes; l++) {
        if (!(omega[l] > 0.0) || !isfinite(omega[l]))
            return GDFT_ERR_PARAM;
    }

    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nd * (size_t)nd;
    const size_t bytes = 2 * nn * sizeof(double);
    double *a_l = gdft_take(bytes);
    double *a_r = gdft_take(bytes);
    double *a_sum = gdft_take(bytes);
    double *a_diff = gdft_take(bytes);
    double *ar_tilde = gdft_take(bytes);
    double *x_el = gdft_take(bytes);
    double *tmp1 = gdft_take(bytes);
    double *tmp2 = gdft_take(bytes);
    double *gs_local = gdft_take((size_t)n_modes * sizeof(double));

    /* A_L = G^r Gamma_L G^a, A_R = G^r Gamma_R G^a, A_R~ = G^a Gamma_R G^r */
    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, g_r, gamma_l, 0.0, tmp1);
    negf_zgemm(blas, nd, nd, nd, 0, 1, 1.0, tmp1, g_r, 0.0, a_l);

    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, g_r, gamma_r, 0.0, tmp1);
    negf_zgemm(blas, nd, nd, nd, 0, 1, 1.0, tmp1, g_r, 0.0, a_r);

    negf_zgemm(blas, nd, nd, nd, 1, 0, 1.0, g_r, gamma_r, 0.0, tmp2);
    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, tmp2, g_r, 0.0, ar_tilde);

    /* X_el = G^r Gamma_R G^a Gamma_L G^r = A_R * Gamma_L * G^r */
    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, a_r, gamma_l, 0.0, tmp1);
    negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, tmp1, g_r, 0.0, x_el);

    for (size_t i = 0; i < 2 * nn; i++) {
        a_sum[i] = a_l[i] + a_r[i];
        a_diff[i] = a_r[i] - a_l[i];
    }

    for (int l = 0; l < n_modes; l++) {
        const double *m_l = ep_mats + (size_t)l * 2 * nn;
        /* Term 1: Tr[A_R~ * M * A_L * M] */
        negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, m_l, a_l, 0.0, tmp1);
        negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, tmp1, m_l, 0.0, tmp2);
        double t1 = 0.0;
        negf_ztrace_prod(nd, ar_tilde, tmp2, &t1, NULL);

        /* Term 2: Im Tr[X_el * M * (A_L + A_R) * M] */
        negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, m_l, a_sum, 0.0, tmp1);
        negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, tmp1, m_l, 0.0, tmp2);
        double t2_im = 0.0;
        negf_ztrace_prod(nd, x_el, tmp2, NULL, &t2_im);

        gs_local[l] = t1 + t2_im;
        if (gamma_sym)
            gamma_sym[l] = gs_local[l];

        if (gamma_asym) {
            negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, m_l, a_diff, 0.0, tmp1);
            negf_zgemm(blas, nd, nd, nd, 0, 0, 1.0, tmp1, m_l, 0.0, tmp2);
            double ta_re = 0.0;
            negf_ztrace_prod(nd, x_el, tmp2, &ta_re, NULL);
            gamma_asym[l] = ta_re;
        }
    }

    if (n_bias > 0 && (dg_inel || iets)) {
        const double kt = c.temp_k / GDFT_NEGF_AU_KELVIN;
        const double g0 = c.spin_deg / (2.0 * GDFT_NEGF_PI);
        if (dg_inel)
            memset(dg_inel, 0, (size_t)n_bias * sizeof(double));
        if (iets)
            memset(iets, 0, (size_t)n_bias * sizeof(double));

        for (int l = 0; l < n_modes; l++) {
            const double w = omega[l];
            const double gs = gs_local[l];
            double n_bose = 0.0;
            if (kt > 0.0) {
                const double r = w / kt;
                n_bose = r < GDFT_NEGF_EXP_CLAMP ? 1.0 / (exp(r) - 1.0) : 0.0;
            }
            for (int iv = 0; iv < n_bias; iv++) {
                const double v = biases[iv];
                if (kt <= 0.0) {
                    if (dg_inel && fabs(v) > w)
                        dg_inel[iv] += g0 * gs;
                } else {
                    double dhp = 0.0, d2hp = 0.0, dhm = 0.0, d2hm = 0.0;
                    negf_bose_derivs((w - v) / kt, &dhp, &d2hp);
                    negf_bose_derivs((w + v) / kt, &dhm, &d2hm);
                    if (dg_inel)
                        dg_inel[iv] += g0 * gs * (2.0 * n_bose - dhp - dhm);
                    if (iets)
                        iets[iv] += (g0 / kt) * gs * (d2hp - d2hm);
                }
            }
        }
    }

    gdft_arena_free(mark);
    return GDFT_OK;
}
