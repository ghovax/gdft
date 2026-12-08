/* Shared dense linear algebra primitives: column-wise eigh, complex Hermitian zheev, and Pulay/Anderson DIIS. */
#include "gdft_linalg.h"
#include <math.h>
#include <string.h>

enum { _LA_QL_MAXIT = 60 };
static const double _LA_ZHEEV_ORTH_MIN = 1.0e-12;
static const double _LA_ZHEEV_DEG_TOL = 1.0e-12;
static const double _LA_DIIS_DIAG_MIN = 1.0e-30;
static const double _LA_DIIS_PIV_MIN = 1.0e-14;

/* Pure-C11 arena-backed Householder tridiagonalization + implicit QL (ascending eigenvalues, column-wise eigenvectors). */
static int la_eigh_ql_cols(int64_t n, double *a, double *w) {
    if (n <= 0)
        return -1;
    if (n == 1) {
        w[0] = a[0];
        a[0] = 1.0;
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *e = gdft_take_zeros((size_t)n * sizeof(double));
    if (!e) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = n - 1; i > 0; i--) {
        const int64_t l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int64_t k = 0; k <= l; k++)
                scale += fabs(a[i * n + k]);
            if (scale == 0.0) {
                e[i] = a[i * n + l];
            } else {
                for (int64_t k = 0; k <= l; k++) {
                    a[i * n + k] /= scale;
                    h += a[i * n + k] * a[i * n + k];
                }
                double f = a[i * n + l];
                const double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                f = 0.0;
                for (int64_t j = 0; j <= l; j++) {
                    a[j * n + i] = a[i * n + j] / h;
                    double gv = 0.0;
                    for (int64_t k = 0; k <= j; k++)
                        gv += a[j * n + k] * a[i * n + k];
                    for (int64_t k = j + 1; k <= l; k++)
                        gv += a[k * n + j] * a[i * n + k];
                    e[j] = gv / h;
                    f += e[j] * a[i * n + j];
                }
                const double hh = f / (h + h);
                for (int64_t j = 0; j <= l; j++) {
                    const double fv = a[i * n + j];
                    const double gv = e[j] - hh * fv;
                    e[j] = gv;
                    for (int64_t k = 0; k <= j; k++)
                        a[j * n + k] -= (fv * e[k] + gv * a[i * n + k]);
                }
            }
        } else {
            e[i] = a[i * n + l];
        }
        w[i] = h;
    }
    w[0] = 0.0;
    e[0] = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t l = i - 1;
        if (w[i] != 0.0) {
            for (int64_t j = 0; j <= l; j++) {
                double gv = 0.0;
                for (int64_t k = 0; k <= l; k++)
                    gv += a[i * n + k] * a[k * n + j];
                for (int64_t k = 0; k <= l; k++)
                    a[k * n + j] -= gv * a[k * n + i];
            }
        }
        w[i] = a[i * n + i];
        a[i * n + i] = 1.0;
        for (int64_t j = 0; j <= l; j++) {
            a[j * n + i] = 0.0;
            a[i * n + j] = 0.0;
        }
    }
    for (int64_t i = 1; i < n; i++)
        e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int64_t l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int64_t m = l;
            for (; m < n - 1; m++) {
                const double dd = fabs(w[m]) + fabs(w[m + 1]);
                if (fabs(e[m]) <= 1.0e-15 * dd)
                    break;
            }
            if (m == l)
                break;
            if (++iter > _LA_QL_MAXIT) {
                gdft_arena_free(mk);
                return -1;
            }
            double g = (w[l + 1] - w[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = w[m] - w[l] + e[l] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
            double s = 1.0, c = 1.0, p = 0.0;
            int64_t i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                const double b = c * e[i];
                r = hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    w[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = w[i + 1] - p;
                r = (w[i] - g) * s + 2.0 * c * b;
                p = s * r;
                w[i + 1] = g + p;
                g = c * r - b;
                for (int64_t k = 0; k < n; k++) {
                    f = a[k * n + (i + 1)];
                    a[k * n + (i + 1)] = s * a[k * n + i] + c * f;
                    a[k * n + i] = c * a[k * n + i] - s * f;
                }
            }
            if (r == 0.0 && i >= l)
                continue;
            w[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    for (int64_t i = 0; i < n - 1; i++) {
        int64_t best = i;
        for (int64_t j = i + 1; j < n; j++)
            if (w[j] < w[best])
                best = j;
        if (best != i) {
            const double tw = w[i];
            w[i] = w[best];
            w[best] = tw;
            for (int64_t k = 0; k < n; k++) {
                const double tv = a[k * n + i];
                a[k * n + i] = a[k * n + best];
                a[k * n + best] = tv;
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_eigh_cols(const gdft_blas *blas, int64_t n, const double *a_in, double *w, double *evecs) {
    if (n <= 0 || !a_in || !w)
        return -1;
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take(nn * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            tmp[i * n + j] = 0.5 * (a_in[i * n + j] + a_in[j * n + i]);
    int rc;
    if (blas && blas->dsyevd) {
        rc = gdft_eigh(blas, n, tmp, w);
        if (!rc && evecs) {
            for (int64_t k = 0; k < n; k++)
                for (int64_t r = 0; r < n; r++)
                    evecs[r * n + k] = tmp[k * n + r];
        }
    } else {
        rc = la_eigh_ql_cols(n, tmp, w);
        if (!rc && evecs)
            memcpy(evecs, tmp, nn * sizeof(double));
    }
    gdft_arena_free(mk);
    return rc;
}

int gdft_zheev(const gdft_blas *blas, int64_t n, const double *h_re, const double *h_im,
    double *w, double *v_re, double *v_im) {
    if (n <= 0 || !h_re || !h_im || !w)
        return -1;
    const int64_t n2 = 2 * n;
    const gdft_mark mk = gdft_arena_mark();
    double *m = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *w2 = gdft_take((size_t)n2 * sizeof(double));
    if (!m || !w2) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double re = 0.5 * (h_re[i * n + j] + h_re[j * n + i]);
            const double im = 0.5 * (h_im[i * n + j] - h_im[j * n + i]);
            m[i * n2 + j] = re;
            m[i * n2 + (n + j)] = -im;
            m[(n + i) * n2 + j] = im;
            m[(n + i) * n2 + (n + j)] = re;
        }
    }
    int is_col = 0;
    int rc;
    if (blas && blas->dsyevd) {
        rc = gdft_eigh(blas, n2, m, w2);
        is_col = 0;
    } else {
        rc = la_eigh_ql_cols(n2, m, w2);
        is_col = 1;
    }
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    if (!v_re || !v_im) {
        for (int64_t k = 0; k < n; k++)
            w[k] = w2[2 * k];
        gdft_arena_free(mk);
        return 0;
    }
    double scale = fabs(w2[0]);
    const double scale_hi = fabs(w2[n2 - 1]);
    if (scale_hi > scale)
        scale = scale_hi;
    if (scale < 1.0)
        scale = 1.0;
    const double deg_tol = _LA_ZHEEV_DEG_TOL * scale;
    int64_t n_acc = 0;
    for (int64_t blk_start = 0; blk_start < n2 && n_acc < n; ) {
        int64_t blk_end = blk_start + 2;
        while (blk_end + 2 <= n2 && (w2[blk_end] - w2[blk_start]) <= deg_tol)
            blk_end += 2;
        const int64_t m_blk = blk_end - blk_start;
        const int64_t d_blk = m_blk / 2;
        const gdft_mark bmk = gdft_arena_mark();
        double *c_re = gdft_take((size_t)(m_blk * n) * sizeof(double));
        double *c_im = gdft_take((size_t)(m_blk * n) * sizeof(double));
        double *nrm2 = gdft_take((size_t)m_blk * sizeof(double));
        unsigned char *used = gdft_take_zeros((size_t)m_blk * sizeof(unsigned char));
        if (!c_re || !c_im || !nrm2 || !used) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int64_t b = 0; b < m_blk; b++) {
            const int64_t k = blk_start + b;
            double *xr = c_re + b * n;
            double *xi = c_im + b * n;
            if (is_col) {
                for (int64_t p = 0; p < n; p++) {
                    xr[p] = m[p * n2 + k];
                    xi[p] = m[(n + p) * n2 + k];
                }
            } else {
                for (int64_t p = 0; p < n; p++) {
                    xr[p] = m[k * n2 + p];
                    xi[p] = m[k * n2 + n + p];
                }
            }
            for (int64_t j = 0; j < n_acc; j++) {
                double dr = 0.0, di = 0.0;
                for (int64_t p = 0; p < n; p++) {
                    const double vr = v_re[p * n + j], vi = v_im[p * n + j];
                    dr += vr * xr[p] + vi * xi[p];
                    di += vr * xi[p] - vi * xr[p];
                }
                for (int64_t p = 0; p < n; p++) {
                    const double vr = v_re[p * n + j], vi = v_im[p * n + j];
                    xr[p] -= dr * vr - di * vi;
                    xi[p] -= dr * vi + di * vr;
                }
            }
            double nr = 0.0;
            for (int64_t p = 0; p < n; p++)
                nr += xr[p] * xr[p] + xi[p] * xi[p];
            nrm2[b] = nr;
        }
        for (int64_t step = 0; step < d_blk && n_acc < n; step++) {
            int64_t best = -1;
            double best_nr = -1.0;
            for (int64_t b = 0; b < m_blk; b++) {
                if (!used[b] && nrm2[b] > best_nr) {
                    best_nr = nrm2[b];
                    best = b;
                }
            }
            if (best < 0 || best_nr <= _LA_ZHEEV_ORTH_MIN) {
                gdft_arena_free(mk);
                return -1;
            }
            used[best] = 1;
            double *xr = c_re + best * n;
            double *xi = c_im + best * n;
            for (int pass = 0; pass < 2; pass++) {
                for (int64_t j = 0; j < n_acc; j++) {
                    double dr = 0.0, di = 0.0;
                    for (int64_t p = 0; p < n; p++) {
                        const double vr = v_re[p * n + j], vi = v_im[p * n + j];
                        dr += vr * xr[p] + vi * xi[p];
                        di += vr * xi[p] - vi * xr[p];
                    }
                    for (int64_t p = 0; p < n; p++) {
                        const double vr = v_re[p * n + j], vi = v_im[p * n + j];
                        xr[p] -= dr * vr - di * vi;
                        xi[p] -= dr * vi + di * vr;
                    }
                }
            }
            double nr = 0.0;
            for (int64_t p = 0; p < n; p++)
                nr += xr[p] * xr[p] + xi[p] * xi[p];
            if (nr <= _LA_ZHEEV_ORTH_MIN) {
                gdft_arena_free(mk);
                return -1;
            }
            const double inv = 1.0 / sqrt(nr);
            const int64_t acc = n_acc;
            w[acc] = 0.5 * (w2[blk_start + 2 * step] + w2[blk_start + 2 * step + 1]);
            for (int64_t p = 0; p < n; p++) {
                v_re[p * n + acc] = xr[p] * inv;
                v_im[p * n + acc] = xi[p] * inv;
            }
            n_acc++;
            if (step + 1 < d_blk) {
                for (int64_t b = 0; b < m_blk; b++) {
                    if (used[b])
                        continue;
                    double *yr = c_re + b * n;
                    double *yi = c_im + b * n;
                    double dr = 0.0, di = 0.0;
                    for (int64_t p = 0; p < n; p++) {
                        const double vr = v_re[p * n + acc], vi = v_im[p * n + acc];
                        dr += vr * yr[p] + vi * yi[p];
                        di += vr * yi[p] - vi * yr[p];
                    }
                    double b_nr = 0.0;
                    for (int64_t p = 0; p < n; p++) {
                        const double vr = v_re[p * n + acc], vi = v_im[p * n + acc];
                        const double ur = yr[p] - (dr * vr - di * vi);
                        const double ui = yi[p] - (dr * vi + di * vr);
                        yr[p] = ur;
                        yi[p] = ui;
                        b_nr += ur * ur + ui * ui;
                    }
                    nrm2[b] = b_nr;
                }
            }
        }
        gdft_arena_free(bmk);
        blk_start = blk_end;
    }
    gdft_arena_free(mk);
    return (n_acc == n) ? 0 : -1;
}

int gdft_zheev_z(const gdft_blas *blas, int64_t n, const double *h_z, double *w, double *v_z, int col_vecs) {
    if (n <= 0 || !h_z || !w)
        return -1;
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark mk = gdft_arena_mark();
    double *hr = gdft_take(nn * sizeof(double));
    double *hi = gdft_take(nn * sizeof(double));
    double *vr = v_z ? gdft_take(nn * sizeof(double)) : NULL;
    double *vi = v_z ? gdft_take(nn * sizeof(double)) : NULL;
    if (!hr || !hi || (v_z && (!vr || !vi))) {
        gdft_arena_free(mk);
        return -1;
    }
    for (size_t i = 0; i < nn; i++) {
        hr[i] = h_z[2 * i];
        hi[i] = h_z[2 * i + 1];
    }
    const int rc = gdft_zheev(blas, n, hr, hi, w, vr, vi);
    if (!rc && v_z) {
        if (col_vecs) {
            for (size_t i = 0; i < nn; i++) {
                v_z[2 * i] = vr[i];
                v_z[2 * i + 1] = vi[i];
            }
        } else {
            for (int64_t k = 0; k < n; k++) {
                for (int64_t r = 0; r < n; r++) {
                    v_z[2 * (k * n + r)] = vr[r * n + k];
                    v_z[2 * (k * n + r) + 1] = vi[r * n + k];
                }
            }
        }
    }
    gdft_arena_free(mk);
    return rc;
}

static int la_solve_piv(int n, double *a, double *b) {
    for (int col = 0; col < n; col++) {
        int piv = col;
        double best = fabs(a[col * n + col]);
        for (int r = col + 1; r < n; r++) {
            const double v = fabs(a[r * n + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < _LA_DIIS_PIV_MIN)
            return -1;
        if (piv != col) {
            for (int k = col; k < n; k++) {
                const double t = a[col * n + k];
                a[col * n + k] = a[piv * n + k];
                a[piv * n + k] = t;
            }
            const double tb = b[col];
            b[col] = b[piv];
            b[piv] = tb;
        }
        const double inv = 1.0 / a[col * n + col];
        for (int r = col + 1; r < n; r++) {
            const double fac = a[r * n + col] * inv;
            for (int k = col + 1; k < n; k++)
                a[r * n + k] -= fac * a[col * n + k];
            b[r] -= fac * b[col];
        }
    }
    for (int r = n - 1; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < n; k++)
            s -= a[r * n + k] * b[k];
        b[r] = s / a[r * n + r];
    }
    return 0;
}

int gdft_diis_extrap(const gdft_blas *blas, int n_hist, int64_t len,
    const double *const *x_re, const double *const *x_im,
    const double *const *e_re, const double *const *e_im,
    double beta, double reg, double *out_re, double *out_im) {
    if (n_hist < 2 || len <= 0 || !x_re || !e_re || !out_re)
        return -1;
    const int is_cplx = (x_im != NULL && e_im != NULL && out_im != NULL);
    const int dim = n_hist + 1;
    const gdft_mark mk = gdft_arena_mark();
    double *bmat = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)dim * sizeof(double));
    if (!bmat || !rhs) {
        gdft_arena_free(mk);
        return -1;
    }
    double max_d = 0.0;
    for (int i = 0; i < n_hist; i++) {
        for (int j = i; j < n_hist; j++) {
            double dot = 0.0;
            const double *eri = e_re[i], *erj = e_re[j];
            if (is_cplx) {
                const double *eii = e_im[i], *eij = e_im[j];
                for (int64_t k = 0; k < len; k++)
                    dot += eri[k] * erj[k] + eii[k] * eij[k];
            } else {
                for (int64_t k = 0; k < len; k++)
                    dot += eri[k] * erj[k];
            }
            bmat[i * dim + j] = bmat[j * dim + i] = dot;
        }
        if (bmat[i * dim + i] > max_d)
            max_d = bmat[i * dim + i];
    }
    const double inv_s = (max_d > _LA_DIIS_DIAG_MIN) ? (1.0 / max_d) : 1.0;
    for (int i = 0; i < n_hist; i++) {
        for (int j = 0; j < n_hist; j++)
            bmat[i * dim + j] *= inv_s;
        bmat[i * dim + i] += reg;
        bmat[i * dim + n_hist] = -1.0;
        bmat[n_hist * dim + i] = -1.0;
    }
    rhs[n_hist] = -1.0;
    int rc;
    if (blas && blas->dgesv)
        rc = gdft_solve(blas, (int64_t)dim, 1, bmat, rhs);
    else
        rc = la_solve_piv(dim, bmat, rhs);
    if (rc != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    memset(out_re, 0, (size_t)len * sizeof(double));
    if (is_cplx)
        memset(out_im, 0, (size_t)len * sizeof(double));
    for (int i = 0; i < n_hist; i++) {
        const double w = rhs[i];
        const double *xri = x_re[i], *eri = e_re[i];
        if (beta == 0.0) {
            for (int64_t k = 0; k < len; k++)
                out_re[k] += w * xri[k];
            if (is_cplx) {
                const double *xii = x_im[i];
                for (int64_t k = 0; k < len; k++)
                    out_im[k] += w * xii[k];
            }
        } else {
            for (int64_t k = 0; k < len; k++)
                out_re[k] += w * (xri[k] + beta * eri[k]);
            if (is_cplx) {
                const double *xii = x_im[i], *eii = e_im[i];
                for (int64_t k = 0; k < len; k++)
                    out_im[k] += w * (xii[k] + beta * eii[k]);
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}
