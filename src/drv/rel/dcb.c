/* 4-component Dirac-Coulomb-Breit (DCB) Hartree-Fock with restricted kinetic balance. */
#include "gdft/gdft_x2c.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_blas.h"
#include "gdft/gdft_la.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _DCB_LIGHT_SPEED = 137.03599967994;
static const double _DCB_SCHWARZ_TOL = 1e-13;
enum { _DCB_MAX_DIIS = 8, _DCB_DEFAULT_MAXIT = 80 };

typedef int (*dcb_cgto_fn)(int bas_id, const int *bas);
typedef ptrdiff_t (*dcb_intor_fn)(double *out, int *dims, int *shls,
    int *atm, int natm, int *bas, int nbas, double *env, void *opt, double *cache);

enum { DCB_OP_N = 0, DCB_OP_T = 1, DCB_OP_H = 2 };

/* Split Re/Im complex matrix multiplication: C = alpha * op(A) * op(B) + beta * C. */
static void dcb_zgemm(const gdft_blas *bl, int op_a, int op_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *ar, const double *ai, int64_t lda,
    const double *br, const double *bi, int64_t ldb,
    double beta, double *cr, double *ci, int64_t ldc) {
    const int ta = op_a == DCB_OP_N ? NO_TRANS : TRANS;
    const int tb = op_b == DCB_OP_N ? NO_TRANS : TRANS;
    const double sa = op_a == DCB_OP_H ? -1.0 : 1.0;
    const double sb = op_b == DCB_OP_H ? -1.0 : 1.0;
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, ar, lda, br, ldb, beta, cr, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, -alpha * sa * sb, ai, lda, bi, ldb, 1.0, cr, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha * sb, ar, lda, bi, ldb, beta, ci, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha * sa, ai, lda, br, ldb, 1.0, ci, ldc);
}

/* Exact N x N Hermitian eigensolver via 2N x 2N real symmetric embedding + complex MGS. */
static int dcb_zheev(const gdft_blas *bl, int64_t n, const double *hr, const double *hi,
    double *evals, double *vr, double *vi) {
    const int64_t n2 = 2 * n;
    const gdft_mark mk = gdft_arena_mark();
    double *m = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *w = gdft_take((size_t)n2 * sizeof(double));
    double *zr = gdft_take((size_t)n * sizeof(double));
    double *zi = gdft_take((size_t)n * sizeof(double));
    if (!m || !w || !zr || !zi) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double re = 0.5 * (hr[i * n + j] + hr[j * n + i]);
            const double im = 0.5 * (hi[i * n + j] - hi[j * n + i]);
            m[i * n2 + j] = re;
            m[i * n2 + (n + j)] = -im;
            m[(n + i) * n2 + j] = im;
            m[(n + i) * n2 + (n + j)] = re;
        }
    }
    if (gdft_eigh(bl, n2, m, w) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    /* Note: gdft_eigh writes eigenvectors into columns of m (row-major: row p, col k is m[p*n2 + k])
     * or rows? Check convention: gdft_eigh in x2c.c uses m[k * n + p] (row k = eigenvector k). */
    int64_t n_acc = 0;
    for (int64_t k = 0; k < n2 && n_acc < n; k++) {
        for (int64_t p = 0; p < n; p++) {
            zr[p] = m[k * n2 + p];
            zi[p] = m[k * n2 + n + p];
        }
        for (int64_t pass = 0; pass < 2; pass++) {
            for (int64_t j = 0; j < n_acc; j++) {
                double dr = 0.0, di = 0.0;
                for (int64_t p = 0; p < n; p++) {
                    const double cr = vr[p * n + j], ci = vi[p * n + j];
                    dr += cr * zr[p] + ci * zi[p];
                    di += cr * zi[p] - ci * zr[p];
                }
                for (int64_t p = 0; p < n; p++) {
                    const double cr = vr[p * n + j], ci = vi[p * n + j];
                    zr[p] -= dr * cr - di * ci;
                    zi[p] -= dr * ci + di * cr;
                }
            }
        }
        double nrm2 = 0.0;
        for (int64_t p = 0; p < n; p++)
            nrm2 += zr[p] * zr[p] + zi[p] * zi[p];
        if (nrm2 > 0.25) {
            const double inv = 1.0 / sqrt(nrm2);
            evals[n_acc] = w[k];
            for (int64_t p = 0; p < n; p++) {
                vr[p * n + n_acc] = zr[p] * inv;
                vi[p * n + n_acc] = zi[p] * inv;
            }
            n_acc++;
        }
    }
    gdft_arena_free(mk);
    return n_acc == n ? 0 : -3;
}

/* Compute Hermitian X = S^{-1/2} for an N x N positive-definite Hermitian matrix S. */
static int dcb_metric_inv_sqrt(const gdft_blas *bl, int64_t n, const double *sr, const double *si,
    double tol, double *xr, double *xi) {
    const gdft_mark mk = gdft_arena_mark();
    double *ev = gdft_take((size_t)n * sizeof(double));
    double *vr = gdft_take((size_t)(n * n) * sizeof(double));
    double *vi = gdft_take((size_t)(n * n) * sizeof(double));
    double *tr = gdft_take((size_t)(n * n) * sizeof(double));
    double *ti = gdft_take((size_t)(n * n) * sizeof(double));
    if (!ev || !vr || !vi || !tr || !ti) {
        gdft_arena_free(mk);
        return -1;
    }
    if (dcb_zheev(bl, n, sr, si, ev, vr, vi) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int64_t p = 0; p < n; p++) {
        for (int64_t k = 0; k < n; k++) {
            const double s = ev[k] > tol ? 1.0 / sqrt(ev[k]) : 0.0;
            tr[p * n + k] = vr[p * n + k] * s;
            ti[p * n + k] = vi[p * n + k] * s;
        }
    }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_H, n, n, n, 1.0, tr, ti, n, vr, vi, n, 0.0, xr, xi, n);
    gdft_arena_free(mk);
    return 0;
}

/* Evaluate a 1-electron spinor integral matrix (n2c, n2c) in split (Re, Im) row-major layout. */
static int dcb_eval_1e(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int n2c, double scale,
    double *re_out, double *im_out) {
    if (!fn)
        return -1;
    memset(re_out, 0, (size_t)n2c * (size_t)n2c * sizeof(double));
    memset(im_out, 0, (size_t)n2c * (size_t)n2c * sizeof(double));
    int maxd = 1;
    for (int s = 0; s < nbas; s++)
        if (sh_dim[s] > maxd)
            maxd = sh_dim[s];
    const gdft_mark mk = gdft_arena_mark();
    double *buf = gdft_take((size_t)(2 * maxd * maxd) * sizeof(double));
    if (!buf) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < nbas; i++) {
        const int di = sh_dim[i], oi = sh_off[i];
        for (int j = 0; j < nbas; j++) {
            const int dj = sh_dim[j], oj = sh_off[j];
            int shls[2] = { i, j };
            if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL)) {
                for (int q = 0; q < dj; q++) {
                    for (int p = 0; p < di; p++) {
                        const int64_t idx = (int64_t)q * di + p;
                        re_out[(int64_t)(oi + p) * n2c + (oj + q)] = scale * buf[2 * idx];
                        im_out[(int64_t)(oi + p) * n2c + (oj + q)] = scale * buf[2 * idx + 1];
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Compute Schwarz upper bounds sqrt(max |(ij|ij)|) for a symmetric spinor 2e integral. */
static void dcb_schwarz_2e(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_dim, int maxd, double *q_mat) {
    const gdft_mark mk = gdft_arena_mark();
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    double *buf = gdft_take(bsz * sizeof(double));
    if (!buf) {
        for (int i = 0; i < nbas * nbas; i++)
            q_mat[i] = 1.0;
        gdft_arena_free(mk);
        return;
    }
    for (int i = 0; i < nbas; i++) {
        const int di = sh_dim[i];
        for (int j = 0; j < nbas; j++) {
            const int dj = sh_dim[j];
            int shls[4] = { i, j, i, j };
            double mx = 0.0;
            if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL)) {
                const int64_t nval = (int64_t)di * dj * di * dj;
                for (int64_t t = 0; t < nval; t++) {
                    const double re = buf[2 * t], im = buf[2 * t + 1];
                    const double v = re * re + im * im;
                    if (v > mx)
                        mx = v;
                }
            }
            q_mat[i * nbas + j] = sqrt(sqrt(mx));
        }
    }
    gdft_arena_free(mk);
}

/* Contract symmetric 2e spinor integral (LLLL or SSSS) into J and K blocks using 2-fold (ij|kl)=(kl|ij) symmetry. */
static void dcb_jk_sym2(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int maxd, int n2c, double scale,
    const double *q_mat, const double *dr, const double *di_m,
    double *jr, double *ji, double *kr, double *ki) {
    if (!fn || scale == 0.0)
        return;
    const gdft_mark mk = gdft_arena_mark();
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    double *buf = gdft_take(bsz * sizeof(double));
    if (!buf) {
        gdft_arena_free(mk);
        return;
    }
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(scale);
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish], oi = sh_off[ish];
        for (int jsh = 0; jsh < nbas; jsh++) {
            const int dj = sh_dim[jsh], oj = sh_off[jsh];
            const int ij = ish * nbas + jsh;
            const double qij = q_mat[ij];
            if (qij == 0.0)
                continue;
            for (int ksh = 0; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh], ok = sh_off[ksh];
                for (int lsh = 0; lsh < nbas; lsh++) {
                    const int kl = ksh * nbas + lsh;
                    if (kl > ij)
                        continue;
                    if (qij * q_mat[kl] < q_thr)
                        continue;
                    const int dl = sh_dim[lsh], ol = sh_off[lsh];
                    int shls[4] = { ish, jsh, ksh, lsh };
                    if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
                        continue;
                    const int sym_swap = (ij != kl);
                    for (int s = 0; s < dl; s++) {
                        const int64_t ls = ol + s;
                        for (int r = 0; r < dk; r++) {
                            const int64_t kr_idx = ok + r;
                            const int64_t kl_idx = kr_idx * n2c + ls;
                            const double dlk_r = dr[ls * n2c + kr_idx];
                            const double dlk_i = di_m[ls * n2c + kr_idx];
                            for (int q = 0; q < dj; q++) {
                                const int64_t jq = oj + q;
                                const double djk_r = dr[jq * n2c + kr_idx];
                                const double djk_i = di_m[jq * n2c + kr_idx];
                                const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                                for (int p = 0; p < di; p++) {
                                    const int64_t ip = oi + p;
                                    const double vr = scale * buf[2 * (base + p)];
                                    const double vi = scale * buf[2 * (base + p) + 1];
                                    const double dji_r = dr[jq * n2c + ip];
                                    const double dji_i = di_m[jq * n2c + ip];
                                    jr[kl_idx] += vr * dji_r - vi * dji_i;
                                    ji[kl_idx] += vr * dji_i + vi * dji_r;
                                    const int64_t il_idx = ip * n2c + ls;
                                    kr[il_idx] += vr * djk_r - vi * djk_i;
                                    ki[il_idx] += vr * djk_i + vi * djk_r;
                                    if (sym_swap) {
                                        const int64_t ij_idx = ip * n2c + jq;
                                        jr[ij_idx] += vr * dlk_r - vi * dlk_i;
                                        ji[ij_idx] += vr * dlk_i + vi * dlk_r;
                                        const double dli_r = dr[ls * n2c + ip];
                                        const double dli_i = di_m[ls * n2c + ip];
                                        const int64_t kj_idx = kr_idx * n2c + jq;
                                        kr[kj_idx] += vr * dli_r - vi * dli_i;
                                        ki[kj_idx] += vr * dli_i + vi * dli_r;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
}

/* Contract (SS|LL) int2e_spsp1_spinor into J_ss, J_ll, K_sl, K_ls. */
static void dcb_jk_ssll(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int maxd, int n2c, double c1_sq,
    const double *q_ll, const double *q_ss,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_sl_r, const double *d_sl_i,
    double *j_ll_r, double *j_ll_i, double *j_ss_r, double *j_ss_i,
    double *k_sl_r, double *k_sl_i, double *k_ls_r, double *k_ls_i) {
    if (!fn)
        return;
    const gdft_mark mk = gdft_arena_mark();
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    double *buf = gdft_take(bsz * sizeof(double));
    if (!buf) {
        gdft_arena_free(mk);
        return;
    }
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(c1_sq);
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish], oi = sh_off[ish];
        for (int jsh = 0; jsh < nbas; jsh++) {
            const int dj = sh_dim[jsh], oj = sh_off[jsh];
            const double qss = q_ss[ish * nbas + jsh];
            if (qss == 0.0)
                continue;
            for (int ksh = 0; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh], ok = sh_off[ksh];
                for (int lsh = 0; lsh < nbas; lsh++) {
                    if (qss * q_ll[ksh * nbas + lsh] < q_thr)
                        continue;
                    const int dl = sh_dim[lsh], ol = sh_off[lsh];
                    int shls[4] = { ish, jsh, ksh, lsh };
                    if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
                        continue;
                    for (int s = 0; s < dl; s++) {
                        const int64_t ls = ol + s;
                        for (int r = 0; r < dk; r++) {
                            const int64_t kr_idx = ok + r;
                            const int64_t kl_idx = kr_idx * n2c + ls;
                            const double dlk_r = d_ll_r[ls * n2c + kr_idx];
                            const double dlk_i = d_ll_i[ls * n2c + kr_idx];
                            for (int q = 0; q < dj; q++) {
                                const int64_t jq = oj + q;
                                const double dsl_r = d_sl_r[jq * n2c + kr_idx];
                                const double dsl_i = d_sl_i[jq * n2c + kr_idx];
                                const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                                for (int p = 0; p < di; p++) {
                                    const int64_t ip = oi + p;
                                    const double vr = c1_sq * buf[2 * (base + p)];
                                    const double vi = c1_sq * buf[2 * (base + p) + 1];
                                    const int64_t ij_idx = ip * n2c + jq;
                                    j_ss_r[ij_idx] += vr * dlk_r - vi * dlk_i;
                                    j_ss_i[ij_idx] += vr * dlk_i + vi * dlk_r;
                                    const double dss_r = d_ss_r[jq * n2c + ip];
                                    const double dss_i = d_ss_i[jq * n2c + ip];
                                    j_ll_r[kl_idx] += vr * dss_r - vi * dss_i;
                                    j_ll_i[kl_idx] += vr * dss_i + vi * dss_r;
                                    const int64_t il_idx = ip * n2c + ls;
                                    k_sl_r[il_idx] += vr * dsl_r - vi * dsl_i;
                                    k_sl_i[il_idx] += vr * dsl_i + vi * dsl_r;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            k_ls_r[p * n2c + q] += k_sl_r[q * n2c + p];
            k_ls_i[p * n2c + q] -= k_sl_i[q * n2c + p];
        }
    }
    gdft_arena_free(mk);
}

/* Contract Gaunt or Breit 2e spinor integrals (LSLS and LSSL) into J and K. */
static void dcb_jk_gaunt_breit(dcb_intor_fn fn_lsls, dcb_intor_fn fn_lssl, int natm, int nbas,
    const int *atm, const int *bas, const double *env, const int *sh_off, const int *sh_dim,
    int maxd, int n2c, double pref,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i, const double *d_sl_r, const double *d_sl_i,
    double *j_ls_r, double *j_ls_i, double *j_sl_r, double *j_sl_i,
    double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i,
    double *k_ls_r, double *k_ls_i, double *k_sl_r, double *k_sl_i) {
    if (!fn_lsls || !fn_lssl)
        return;
    const gdft_mark mk = gdft_arena_mark();
    const int64_t n22 = (int64_t)n2c * n2c;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    double *buf = gdft_take(bsz * sizeof(double));
    double *tj_r = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tj_i = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tk_r = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tk_i = gdft_take_zeros((size_t)n22 * sizeof(double));
    if (!buf || !tj_r || !tj_i || !tk_r || !tk_i) {
        gdft_arena_free(mk);
        return;
    }
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish], oi = sh_off[ish];
        for (int jsh = 0; jsh < nbas; jsh++) {
            const int dj = sh_dim[jsh], oj = sh_off[jsh];
            for (int ksh = 0; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh], ok = sh_off[ksh];
                for (int lsh = 0; lsh < nbas; lsh++) {
                    const int dl = sh_dim[lsh], ol = sh_off[lsh];
                    int shls[4] = { ish, jsh, ksh, lsh };
                    if (fn_lsls(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL)) {
                        for (int s = 0; s < dl; s++) {
                            const int64_t ls = ol + s;
                            for (int r = 0; r < dk; r++) {
                                const int64_t kr_idx = ok + r;
                                const double dlk_r = d_sl_r[ls * n2c + kr_idx];
                                const double dlk_i = d_sl_i[ls * n2c + kr_idx];
                                for (int q = 0; q < dj; q++) {
                                    const int64_t jq = oj + q;
                                    const double djk_r = d_sl_r[jq * n2c + kr_idx];
                                    const double djk_i = d_sl_i[jq * n2c + kr_idx];
                                    const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                                    for (int p = 0; p < di; p++) {
                                        const int64_t ip = oi + p;
                                        const double vr = pref * buf[2 * (base + p)];
                                        const double vi = pref * buf[2 * (base + p) + 1];
                                        const int64_t ij_idx = ip * n2c + jq;
                                        tj_r[ij_idx] += vr * dlk_r - vi * dlk_i;
                                        tj_i[ij_idx] += vr * dlk_i + vi * dlk_r;
                                        const int64_t il_idx = ip * n2c + ls;
                                        tk_r[il_idx] += vr * djk_r - vi * djk_i;
                                        tk_i[il_idx] += vr * djk_i + vi * djk_r;
                                    }
                                }
                            }
                        }
                    }
                    if (fn_lssl(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL)) {
                        for (int s = 0; s < dl; s++) {
                            const int64_t ls = ol + s;
                            for (int r = 0; r < dk; r++) {
                                const int64_t kr_idx = ok + r;
                                const double dlk_r = d_ls_r[ls * n2c + kr_idx];
                                const double dlk_i = d_ls_i[ls * n2c + kr_idx];
                                for (int q = 0; q < dj; q++) {
                                    const int64_t jq = oj + q;
                                    const double djk_r = d_ss_r[jq * n2c + kr_idx];
                                    const double djk_i = d_ss_i[jq * n2c + kr_idx];
                                    const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                                    for (int p = 0; p < di; p++) {
                                        const int64_t ip = oi + p;
                                        const double vr = pref * buf[2 * (base + p)];
                                        const double vi = pref * buf[2 * (base + p) + 1];
                                        const int64_t ij_idx = ip * n2c + jq;
                                        tj_r[ij_idx] += vr * dlk_r - vi * dlk_i;
                                        tj_i[ij_idx] += vr * dlk_i + vi * dlk_r;
                                        const double dli_r = d_ll_r[ls * n2c + ip];
                                        const double dli_i = d_ll_i[ls * n2c + ip];
                                        const int64_t kj_idx = kr_idx * n2c + jq;
                                        k_ss_r[kj_idx] += vr * dli_r - vi * dli_i;
                                        k_ss_i[kj_idx] += vr * dli_i + vi * dli_r;
                                        const int64_t il_idx = ip * n2c + ls;
                                        k_ll_r[il_idx] += vr * djk_r - vi * djk_i;
                                        k_ll_i[il_idx] += vr * djk_i + vi * djk_r;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            const int64_t pq = p * n2c + q, qp = q * n2c + p;
            j_ls_r[pq] += tj_r[pq];
            j_ls_i[pq] += tj_i[pq];
            j_sl_r[qp] += tj_r[pq];
            j_sl_i[qp] -= tj_i[pq];
            k_ls_r[pq] += tk_r[pq];
            k_ls_i[pq] += tk_i[pq];
            k_sl_r[qp] += tk_r[pq];
            k_sl_i[qp] -= tk_i[pq];
        }
    }
    gdft_arena_free(mk);
}

/* Assemble full 4c Fock matrix from 2c blocks and compute complex Pulay DIIS extrapolation. */
static void dcb_diis_extrap(const gdft_blas *bl, int64_t n42, int m_cur,
    const double *f_hist_r, const double *f_hist_i, const double *e_hist_r, const double *e_hist_i,
    double *f_out_r, double *f_out_i) {
    if (m_cur < 2 || !bl->dgesv)
        return;
    const int64_t dim = (int64_t)m_cur + 1;
    double a[(_DCB_MAX_DIIS + 1) * (_DCB_MAX_DIIS + 1)];
    double rhs[_DCB_MAX_DIIS + 1];
    int64_t ipiv[_DCB_MAX_DIIS + 1];
    for (int i = 0; i < m_cur; i++) {
        for (int j = 0; j < m_cur; j++) {
            double s = 0.0;
            const double *eri = e_hist_r + (int64_t)i * n42;
            const double *eii = e_hist_i + (int64_t)i * n42;
            const double *erj = e_hist_r + (int64_t)j * n42;
            const double *eij = e_hist_i + (int64_t)j * n42;
            for (int64_t k = 0; k < n42; k++)
                s += eri[k] * erj[k] + eii[k] * eij[k];
            a[i * dim + j] = s;
        }
        a[i * dim + m_cur] = -1.0;
        a[m_cur * dim + i] = -1.0;
        rhs[i] = 0.0;
    }
    a[m_cur * dim + m_cur] = 0.0;
    rhs[m_cur] = -1.0;
    int64_t nrhs = 1, info = 0;
    bl->dgesv(&dim, &nrhs, a, &dim, ipiv, rhs, &dim, &info);
    if (info != 0)
        return;
    memset(f_out_r, 0, (size_t)n42 * sizeof(double));
    memset(f_out_i, 0, (size_t)n42 * sizeof(double));
    for (int i = 0; i < m_cur; i++) {
        const double w = rhs[i];
        const double *fri = f_hist_r + (int64_t)i * n42;
        const double *fii = f_hist_i + (int64_t)i * n42;
        for (int64_t k = 0; k < n42; k++) {
            f_out_r[k] += w * fri[k];
            f_out_i[k] += w * fii[k];
        }
    }
}

/* Copy a 2c block (n2c x n2c) into or out of a 4c matrix (n4c x n4c). */
static void dcb_put_block(int n2c, int r_off, int c_off, const double *br, const double *bi,
    double *mr, double *mi) {
    const int n4c = 2 * n2c;
    for (int p = 0; p < n2c; p++) {
        memcpy(mr + (int64_t)(r_off + p) * n4c + c_off, br + (int64_t)p * n2c, (size_t)n2c * sizeof(double));
        memcpy(mi + (int64_t)(r_off + p) * n4c + c_off, bi + (int64_t)p * n2c, (size_t)n2c * sizeof(double));
    }
}

static void dcb_get_block(int n2c, int r_off, int c_off, const double *mr, const double *mi,
    double *br, double *bi) {
    const int n4c = 2 * n2c;
    for (int p = 0; p < n2c; p++) {
        memcpy(br + (int64_t)p * n2c, mr + (int64_t)(r_off + p) * n4c + c_off, (size_t)n2c * sizeof(double));
        memcpy(bi + (int64_t)p * n2c, mi + (int64_t)(r_off + p) * n4c + c_off, (size_t)n2c * sizeof(double));
    }
}

/* Evaluate 1-electron Dirac matrices (S_4c, H_4c) and block-diagonal orthogonalizer X_4c. */
static int dcb_build_1e_metric(const gdft_blas *bl, const gdft_dcb_cint *ci, int natm, int nbas,
    const int *atm, const int *bas, const double *env, const int *sh_off, const int *sh_dim,
    int n2c, double c, double ltol, double *s4_r, double *s4_i, double *x4_r, double *x4_i,
    double *h4_r, double *h4_i) {
    const int64_t n22 = (int64_t)n2c * n2c;
    const double c1_sq = (0.5 / c) * (0.5 / c);
    const gdft_mark mk = gdft_arena_mark();
    double *s_ll_r = gdft_take((size_t)n22 * sizeof(double));
    double *s_ll_i = gdft_take((size_t)n22 * sizeof(double));
    double *s_ss_r = gdft_take((size_t)n22 * sizeof(double));
    double *s_ss_i = gdft_take((size_t)n22 * sizeof(double));
    double *v_r = gdft_take((size_t)n22 * sizeof(double));
    double *v_i = gdft_take((size_t)n22 * sizeof(double));
    double *w_r = gdft_take((size_t)n22 * sizeof(double));
    double *w_i = gdft_take((size_t)n22 * sizeof(double));
    double *t_r = gdft_take((size_t)n22 * sizeof(double));
    double *t_i = gdft_take((size_t)n22 * sizeof(double));
    double *xl_r = gdft_take((size_t)n22 * sizeof(double));
    double *xl_i = gdft_take((size_t)n22 * sizeof(double));
    double *xs_r = gdft_take((size_t)n22 * sizeof(double));
    double *xs_i = gdft_take((size_t)n22 * sizeof(double));
    if (!s_ll_r || !s_ll_i || !s_ss_r || !s_ss_i || !v_r || !v_i || !w_r || !w_i
        || !t_r || !t_i || !xl_r || !xl_i || !xs_r || !xs_i) {
        gdft_arena_free(mk);
        return -4;
    }
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->ovlp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 1.0, s_ll_r, s_ll_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->spsp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 0.5, t_r, t_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->nuc_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 1.0, v_r, v_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->spnucsp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, c1_sq, w_r, w_i);
    for (int64_t k = 0; k < n22; k++) {
        s_ss_r[k] = 2.0 * c1_sq * t_r[k];
        s_ss_i[k] = 2.0 * c1_sq * t_i[k];
        w_r[k] -= t_r[k];
        w_i[k] -= t_i[k];
    }
    dcb_put_block(n2c, 0, 0, s_ll_r, s_ll_i, s4_r, s4_i);
    dcb_put_block(n2c, n2c, n2c, s_ss_r, s_ss_i, s4_r, s4_i);
    dcb_put_block(n2c, 0, 0, v_r, v_i, h4_r, h4_i);
    dcb_put_block(n2c, 0, n2c, t_r, t_i, h4_r, h4_i);
    dcb_put_block(n2c, n2c, 0, t_r, t_i, h4_r, h4_i);
    dcb_put_block(n2c, n2c, n2c, w_r, w_i, h4_r, h4_i);
    if (dcb_metric_inv_sqrt(bl, n2c, s_ll_r, s_ll_i, ltol, xl_r, xl_i) != 0
        || dcb_metric_inv_sqrt(bl, n2c, t_r, t_i, ltol, xs_r, xs_i) != 0) {
        gdft_arena_free(mk);
        return -6;
    }
    const double s_fac = sqrt(2.0) * c;
    for (int64_t k = 0; k < n22; k++) {
        xs_r[k] *= s_fac;
        xs_i[k] *= s_fac;
    }
    dcb_put_block(n2c, 0, 0, xl_r, xl_i, x4_r, x4_i);
    dcb_put_block(n2c, n2c, n2c, xs_r, xs_i, x4_r, x4_i);
    gdft_arena_free(mk);
    return 0;
}

/* Build 4c Fock matrix F = H_core + J - K from density D and return (e_1e, e_2e). */
static void dcb_build_fock(const gdft_dcb_cint *ci, const gdft_dcb_cfg *cfg,
    const int *atm, const int *bas, const double *env, const int *sh_off, const int *sh_dim,
    int maxd, int n2c, double c1_sq, double c1_q4, const double *q_ll, const double *q_ss,
    const double *h4_r, const double *h4_i, const double *d4_r, const double *d4_i,
    double *b_buf, double *f4_r, double *f4_i, double *e1_out, double *e2_out) {
    const int n4c = 2 * n2c;
    const int64_t n22 = (int64_t)n2c * n2c, n42 = (int64_t)n4c * n4c;
    const int natm = cfg->natm, nbas = cfg->nbas;
    double *d_ll_r = b_buf + 0 * n22, *d_ll_i = b_buf + 1 * n22;
    double *d_ss_r = b_buf + 2 * n22, *d_ss_i = b_buf + 3 * n22;
    double *d_ls_r = b_buf + 4 * n22, *d_ls_i = b_buf + 5 * n22;
    double *d_sl_r = b_buf + 6 * n22, *d_sl_i = b_buf + 7 * n22;
    double *j_ll_r = b_buf + 8 * n22, *j_ll_i = b_buf + 9 * n22;
    double *j_ss_r = b_buf + 10 * n22, *j_ss_i = b_buf + 11 * n22;
    double *j_ls_r = b_buf + 12 * n22, *j_ls_i = b_buf + 13 * n22;
    double *j_sl_r = b_buf + 14 * n22, *j_sl_i = b_buf + 15 * n22;
    double *k_ll_r = b_buf + 16 * n22, *k_ll_i = b_buf + 17 * n22;
    double *k_ss_r = b_buf + 18 * n22, *k_ss_i = b_buf + 19 * n22;
    double *k_ls_r = b_buf + 20 * n22, *k_ls_i = b_buf + 21 * n22;
    double *k_sl_r = b_buf + 22 * n22, *k_sl_i = b_buf + 23 * n22;
    dcb_get_block(n2c, 0, 0, d4_r, d4_i, d_ll_r, d_ll_i);
    dcb_get_block(n2c, n2c, n2c, d4_r, d4_i, d_ss_r, d_ss_i);
    dcb_get_block(n2c, 0, n2c, d4_r, d4_i, d_ls_r, d_ls_i);
    dcb_get_block(n2c, n2c, 0, d4_r, d4_i, d_sl_r, d_sl_i);
    memset(j_ll_r, 0, (size_t)(16 * n22) * sizeof(double));
    dcb_jk_sym2((dcb_intor_fn)(uintptr_t)ci->eri_llll, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, 1.0, q_ll,
        d_ll_r, d_ll_i, j_ll_r, j_ll_i, k_ll_r, k_ll_i);
    dcb_jk_ssll((dcb_intor_fn)(uintptr_t)ci->eri_ssll, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq, q_ll, q_ss,
        d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i,
        j_ll_r, j_ll_i, j_ss_r, j_ss_i, k_sl_r, k_sl_i, k_ls_r, k_ls_i);
    dcb_jk_sym2((dcb_intor_fn)(uintptr_t)ci->eri_ssss, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_q4, q_ss,
        d_ss_r, d_ss_i, j_ss_r, j_ss_i, k_ss_r, k_ss_i);
    if (cfg->mode == GDFT_DCB_GAUNT) {
        dcb_jk_gaunt_breit((dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lsls, (dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lssl,
            natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, -c1_sq,
            d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i, d_sl_r, d_sl_i,
            j_ls_r, j_ls_i, j_sl_r, j_sl_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i, k_ls_r, k_ls_i, k_sl_r, k_sl_i);
    } else if (cfg->mode == GDFT_DCB_BREIT) {
        dcb_jk_gaunt_breit((dcb_intor_fn)(uintptr_t)ci->eri_breit_lsls, (dcb_intor_fn)(uintptr_t)ci->eri_breit_lssl,
            natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq,
            d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i, d_sl_r, d_sl_i,
            j_ls_r, j_ls_i, j_sl_r, j_sl_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i, k_ls_r, k_ls_i, k_sl_r, k_sl_i);
    }
    for (int64_t k = 0; k < n22; k++) {
        j_ll_r[k] -= k_ll_r[k]; j_ll_i[k] -= k_ll_i[k];
        j_ss_r[k] -= k_ss_r[k]; j_ss_i[k] -= k_ss_i[k];
        j_ls_r[k] -= k_ls_r[k]; j_ls_i[k] -= k_ls_i[k];
        j_sl_r[k] -= k_sl_r[k]; j_sl_i[k] -= k_sl_i[k];
    }
    dcb_put_block(n2c, 0, 0, j_ll_r, j_ll_i, f4_r, f4_i);
    dcb_put_block(n2c, n2c, n2c, j_ss_r, j_ss_i, f4_r, f4_i);
    dcb_put_block(n2c, 0, n2c, j_ls_r, j_ls_i, f4_r, f4_i);
    dcb_put_block(n2c, n2c, 0, j_sl_r, j_sl_i, f4_r, f4_i);
    for (int64_t k = 0; k < n42; k++) {
        f4_r[k] += h4_r[k];
        f4_i[k] += h4_i[k];
    }
    double e1 = 0.0, e2 = 0.0;
    for (int64_t p = 0; p < n4c; p++) {
        for (int64_t q = 0; q < n4c; q++) {
            const int64_t pq = p * n4c + q, qp = q * n4c + p;
            e1 += d4_r[pq] * h4_r[qp] - d4_i[pq] * h4_i[qp];
            e2 += 0.5 * (d4_r[pq] * (f4_r[qp] - h4_r[qp]) - d4_i[pq] * (f4_i[qp] - h4_i[qp]));
        }
    }
    *e1_out = e1;
    *e2_out = e2;
}

int gdft_dcb_scf(const void *blas_v, const gdft_dcb_cint *ci, const int *atm, const int *bas,
    const double *env, const gdft_dcb_cfg *cfg, gdft_dcb_res *res,
    double *mo_energy_out, double *dm_re_out, double *dm_im_out) {
    GDFT_SPAN_STAGE(sp_dcb, "rel", "dcb_scf");
    if (!blas_v || !ci || !atm || !bas || !env || !cfg || !res)
        return -1;
    if (cfg->natm <= 0 || cfg->nbas <= 0 || cfg->nelec <= 0)
        return -2;
    const gdft_blas *bl = (const gdft_blas *)blas_v;
    const dcb_cgto_fn fn_cgto = (dcb_cgto_fn)(uintptr_t)ci->cgto_spinor;
    const dcb_intor_fn fn_llll = (dcb_intor_fn)(uintptr_t)ci->eri_llll;
    const dcb_intor_fn fn_ssss = (dcb_intor_fn)(uintptr_t)ci->eri_ssss;
    if (!fn_cgto || !ci->ovlp_spinor || !ci->nuc_spinor || !ci->spsp_spinor || !ci->spnucsp_spinor || !fn_llll || !ci->eri_ssll || !fn_ssss)
        return -3;

    const double c = cfg->light_speed > 0.0 ? cfg->light_speed : _DCB_LIGHT_SPEED;
    const double c1 = 0.5 / c;
    const double c1_sq = c1 * c1;
    const double c1_q4 = c1_sq * c1_sq;
    const double tol = cfg->conv_tol > 0.0 ? cfg->conv_tol : 1e-9;
    const double ltol = cfg->lin_dep_tol > 0.0 ? cfg->lin_dep_tol : 1e-10;
    const int maxit = cfg->max_iter > 0 ? cfg->max_iter : _DCB_DEFAULT_MAXIT;
    const int natm = cfg->natm, nbas = cfg->nbas, nelec = cfg->nelec;

    const gdft_mark mk = gdft_arena_mark();
    int *sh_off = gdft_take((size_t)nbas * sizeof(int));
    int *sh_dim = gdft_take((size_t)nbas * sizeof(int));
    if (!sh_off || !sh_dim) {
        gdft_arena_free(mk);
        return -4;
    }
    int n2c = 0, maxd = 1;
    for (int s = 0; s < nbas; s++) {
        sh_off[s] = n2c;
        sh_dim[s] = fn_cgto(s, bas);
        if (sh_dim[s] > maxd)
            maxd = sh_dim[s];
        n2c += sh_dim[s];
    }
    if (nelec > n2c) {
        gdft_arena_free(mk);
        return -5;
    }
    const int n4c = 2 * n2c;
    const int64_t n22 = (int64_t)n2c * n2c;
    const int64_t n42 = (int64_t)n4c * n4c;

    double *s4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *s4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *h4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *h4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    if (!s4_r || !s4_i || !x4_r || !x4_i || !h4_r || !h4_i) {
        gdft_arena_free(mk);
        return -4;
    }
    int mrc = dcb_build_1e_metric(bl, ci, natm, nbas, atm, bas, env, sh_off, sh_dim,
        n2c, c, ltol, s4_r, s4_i, x4_r, x4_i, h4_r, h4_i);
    if (mrc != 0) {
        gdft_arena_free(mk);
        return mrc;
    }

    double *q_ll = gdft_take((size_t)(nbas * nbas) * sizeof(double));
    double *q_ss = gdft_take((size_t)(nbas * nbas) * sizeof(double));
    double *f4_r = gdft_take((size_t)n42 * sizeof(double));
    double *f4_i = gdft_take((size_t)n42 * sizeof(double));
    double *fo_r = gdft_take((size_t)n42 * sizeof(double));
    double *fo_i = gdft_take((size_t)n42 * sizeof(double));
    double *tmp_r = gdft_take((size_t)n42 * sizeof(double));
    double *tmp_i = gdft_take((size_t)n42 * sizeof(double));
    double *c4_r = gdft_take((size_t)n42 * sizeof(double));
    double *c4_i = gdft_take((size_t)n42 * sizeof(double));
    double *d4_r = gdft_take((size_t)n42 * sizeof(double));
    double *d4_i = gdft_take((size_t)n42 * sizeof(double));
    double *ev = gdft_take((size_t)n4c * sizeof(double));
    double *f_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *f_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *b_buf = gdft_take((size_t)(24 * n22) * sizeof(double));
    if (!q_ll || !q_ss || !f4_r || !f4_i || !fo_r || !fo_i || !tmp_r || !tmp_i
        || !c4_r || !c4_i || !d4_r || !d4_i || !ev || !f_hr || !f_hi || !e_hr || !e_hi || !b_buf) {
        gdft_arena_free(mk);
        return -4;
    }

    dcb_schwarz_2e(fn_llll, natm, nbas, atm, bas, env, sh_dim, maxd, q_ll);
    dcb_schwarz_2e(fn_ssss, natm, nbas, atm, bas, env, sh_dim, maxd, q_ss);

    /* Initial guess from H_core positive-energy spinors [n2c .. n2c + nelec - 1]. */
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, h4_r, h4_i, n4c, x4_r, x4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
    dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, fo_r, fo_i, n4c);
    if (dcb_zheev(bl, n4c, fo_r, fo_i, ev, tmp_r, tmp_i) != 0) {
        gdft_arena_free(mk);
        return -7;
    }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, c4_r, c4_i, n4c);
    int pos0 = 0;
    while (pos0 < n4c - nelec && ev[pos0] < -c * c)
        pos0++;
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_H, n4c, n4c, nelec, 1.0,
        c4_r + pos0, c4_i + pos0, n4c, c4_r + pos0, c4_i + pos0, n4c, 0.0, d4_r, d4_i, n4c);

    double e_prev = 0.0, e_1e = 0.0, e_2e = 0.0, e_elec = 0.0;
    int converged = 0, niter = 0, diis_cnt = 0;
    for (int it = 0; it < maxit; it++) {
        niter = it + 1;
        dcb_build_fock(ci, cfg, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq, c1_q4,
            q_ll, q_ss, h4_r, h4_i, d4_r, d4_i, b_buf, f4_r, f4_i, &e_1e, &e_2e);
        e_elec = e_1e + e_2e;

        /* Orthonormal DIIS error vector: e_orth = X^H (F D S - S D F) X. */
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, f4_r, f4_i, n4c, d4_r, d4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, tmp_r, tmp_i, n4c, s4_r, s4_i, n4c, 0.0, fo_r, fo_i, n4c);
        for (int64_t p = 0; p < n4c; p++) {
            for (int64_t q = 0; q < n4c; q++) {
                const int64_t pq = p * n4c + q, qp = q * n4c + p;
                tmp_r[pq] = fo_r[pq] - fo_r[qp];
                tmp_i[pq] = fo_i[pq] + fo_i[qp];
            }
        }
        const int slot = diis_cnt % _DCB_MAX_DIIS;
        double *er_slot = e_hr + (int64_t)slot * n42;
        double *ei_slot = e_hi + (int64_t)slot * n42;
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, tmp_r, tmp_i, n4c, x4_r, x4_i, n4c, 0.0, fo_r, fo_i, n4c);
        dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, fo_r, fo_i, n4c, 0.0, er_slot, ei_slot, n4c);
        double err_max = 0.0;
        for (int64_t k = 0; k < n42; k++) {
            const double mag = hypot(er_slot[k], ei_slot[k]);
            if (mag > err_max)
                err_max = mag;
        }
        memcpy(f_hr + (int64_t)slot * n42, f4_r, (size_t)n42 * sizeof(double));
        memcpy(f_hi + (int64_t)slot * n42, f4_i, (size_t)n42 * sizeof(double));
        diis_cnt++;
        const int m_cur = diis_cnt < _DCB_MAX_DIIS ? diis_cnt : _DCB_MAX_DIIS;

        const double gtol = sqrt(tol) < 1e-5 ? sqrt(tol) : 1e-5;
        if (it > 0 && fabs(e_elec - e_prev) < tol && err_max < gtol) {
            converged = 1;
            break;
        }
        e_prev = e_elec;

        dcb_diis_extrap(bl, n42, m_cur, f_hr, f_hi, e_hr, e_hi, f4_r, f4_i);

        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, f4_r, f4_i, n4c, x4_r, x4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
        dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, fo_r, fo_i, n4c);
        if (dcb_zheev(bl, n4c, fo_r, fo_i, ev, tmp_r, tmp_i) != 0) {
            gdft_arena_free(mk);
            return -7;
        }
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, c4_r, c4_i, n4c);
        int pos0 = 0;
        while (pos0 < n4c - nelec && ev[pos0] < -c * c)
            pos0++;
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_H, n4c, n4c, nelec, 1.0,
            c4_r + pos0, c4_i + pos0, n4c, c4_r + pos0, c4_i + pos0, n4c, 0.0, d4_r, d4_i, n4c);
    }

    res->e_1e = e_1e;
    res->e_2e = e_2e;
    res->e_elec = e_elec;
    res->e_tot = e_elec + cfg->e_nuc;
    res->n2c = n2c;
    res->n4c = n4c;
    res->niter = niter;
    res->converged = converged;
    if (mo_energy_out)
        memcpy(mo_energy_out, ev, (size_t)n4c * sizeof(double));
    if (dm_re_out)
        memcpy(dm_re_out, d4_r, (size_t)n42 * sizeof(double));
    if (dm_im_out)
        memcpy(dm_im_out, d4_i, (size_t)n42 * sizeof(double));

    gdft_arena_free(mk);
    return 0;
}
