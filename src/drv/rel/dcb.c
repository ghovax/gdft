/* 4-component Dirac-Coulomb-Breit (DCB) Hartree-Fock with restricted kinetic balance
 * and 2-component spinor X2C decoupling / picture-change-error-free operator transformation. */
#include "gdft/gdft_x2c.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_fit.h"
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
enum { _DCB_MAX_DIIS = 8, _DCB_DEFAULT_MAXIT = 80, _DCB_INC_REFRESH = 8 };
static const size_t _DCB_CACHE_MAX_BYTES = (384ull << 20);
static const double _DCB_CACHE_DM_CAP = 1000.0;

typedef struct {
    int ish, jsh, ksh, lsh;
    int64_t off;
    int valid;
} dcb_qrec;

typedef struct {
    dcb_qrec *recs;
    double *data;
    int64_t nq;
    size_t bytes;
} dcb_qcache;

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

/* Compute Hermitian M^power for an N x N positive-semidefinite Hermitian matrix M. */
static int dcb_metric_pow(const gdft_blas *bl, int64_t n, const double *sr, const double *si,
    double power, double tol, double *xr, double *xi) {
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
            const double s = ev[k] > tol ? pow(ev[k], power) : 0.0;
            tr[p * n + k] = vr[p * n + k] * s;
            ti[p * n + k] = vi[p * n + k] * s;
        }
    }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_H, n, n, n, 1.0, tr, ti, n, vr, vi, n, 0.0, xr, xi, n);
    gdft_arena_free(mk);
    return 0;
}

/* Solve complex linear system A * X = B (all n x n row-major) via 2n x 2n real embedding + dgesv. */
static int dcb_zgesv(const gdft_blas *bl, int64_t n, const double *ar, const double *ai,
    const double *br, const double *bi, double *xr, double *xi) {
    if (!bl->dgesv)
        return -1;
    const int64_t n2 = 2 * n;
    const gdft_mark mk = gdft_arena_mark();
    double *a_col = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *b_col = gdft_take((size_t)(n2 * n) * sizeof(double));
    int64_t *ipiv = gdft_take((size_t)n2 * sizeof(int64_t));
    if (!a_col || !b_col || !ipiv) {
        gdft_arena_free(mk);
        return -1;
    }
    /* Column-major for Fortran dgesv: entry (r, c) at c * n2 + r. */
    for (int64_t r = 0; r < n; r++) {
        for (int64_t c = 0; c < n; c++) {
            const double re = ar[r * n + c], im = ai[r * n + c];
            a_col[c * n2 + r] = re;
            a_col[(n + c) * n2 + r] = -im;
            a_col[c * n2 + (n + r)] = im;
            a_col[(n + c) * n2 + (n + r)] = re;
            b_col[c * n2 + r] = br[r * n + c];
            b_col[c * n2 + (n + r)] = bi[r * n + c];
        }
    }
    int64_t dim = n2, nrhs = n, info = 0;
    bl->dgesv(&dim, &nrhs, a_col, &dim, ipiv, b_col, &dim, &info);
    if (info == 0) {
        for (int64_t r = 0; r < n; r++) {
            for (int64_t c = 0; c < n; c++) {
                xr[r * n + c] = b_col[c * n2 + r];
                xi[r * n + c] = b_col[c * n2 + (n + r)];
            }
        }
    }
    gdft_arena_free(mk);
    return info == 0 ? 0 : -2;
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

/* Compute Schwarz upper bounds sqrt(max |(ij|ij)|) for LLLL/SSSS or sqrt(max |(ij|ji)|) for LSSL. */
static void dcb_schwarz_pair(dcb_intor_fn fn, int is_lssl, int natm, int nbas, const int *atm,
    const int *bas, const double *env, const int *sh_dim, int maxd, int nth, double *tl_buf, double *q_mat) {
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    if (!fn || !tl_buf) {
        for (int i = 0; i < nbas * nbas; i++)
            q_mat[i] = 1.0;
        return;
    }
    const int npair = nbas * nbas;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
    for (int ij = 0; ij < npair; ij++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *buf = tl_buf + (size_t)tid * bsz;
        const int i = ij / nbas, j = ij % nbas;
        const int di = sh_dim[i], dj = sh_dim[j];
        int shls[4] = { i, j, is_lssl ? j : i, is_lssl ? i : j };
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
        q_mat[ij] = sqrt(sqrt(mx));
    }
}

/* Compute shell-pair maximum density magnitude dmax[i*nbas + j] = max_{p in i, q in j} |D_{pq}|. */
static void dcb_dmax_block(int nbas, const int *sh_off, const int *sh_dim, int n2c,
    const double *dr, const double *di_m, double *dmax) {
    for (int i = 0; i < nbas; i++) {
        const int oi = sh_off[i], di = sh_dim[i];
        for (int j = 0; j < nbas; j++) {
            const int oj = sh_off[j], dj = sh_dim[j];
            double mx2 = 0.0;
            for (int p = 0; p < di; p++) {
                const int64_t row = (int64_t)(oi + p) * n2c + oj;
                for (int q = 0; q < dj; q++) {
                    const double re = dr[row + q], im = di_m[row + q];
                    const double v = re * re + im * im;
                    if (v > mx2)
                        mx2 = v;
                }
            }
            dmax[i * nbas + j] = sqrt(mx2);
        }
    }
}

static inline int dcb_tup_le(int a, int b, int c, int d, int e, int f, int g, int h) {
    if (a != e) return a < e;
    if (b != f) return b < f;
    if (c != g) return c < g;
    return d <= h;
}

/* Add M + M^H into Hermitian destination (dst_r, dst_i). */
static void dcb_add_herm(int n2c, const double *sr, const double *si, double *dr, double *di) {
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            const int64_t pq = p * n2c + q, qp = q * n2c + p;
            dr[pq] += sr[pq] + sr[qp];
            di[pq] += si[pq] - si[qp];
        }
    }
}

/* Contract symmetric 2e spinor integral (LLLL or SSSS) using exact 4-fold symmetry + OpenMP. */
static void dcb_qcache_free(dcb_qcache *qc) {
    if (!qc) return;
    gdft_big_free(qc->data);
    gdft_big_free(qc->recs);
    qc->data = NULL;
    qc->recs = NULL;
    qc->nq = 0;
    qc->bytes = 0;
}

static int dcb_qrec_cmp_desc(const void *pa, const void *pb) {
    const dcb_qrec *a = (const dcb_qrec *)pa;
    const dcb_qrec *b = (const dcb_qrec *)pb;
    if (b->off != a->off) return (b->off > a->off) ? 1 : -1;
    if (a->ish != b->ish) return a->ish - b->ish;
    if (a->jsh != b->jsh) return a->jsh - b->jsh;
    if (a->ksh != b->ksh) return a->ksh - b->ksh;
    return a->lsh - b->lsh;
}

/* Build a screened in-core shell-quartet cache for sym2 (LLLL/SSSS) if within budget. */
static void dcb_qcache_build_sym2(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_dim, double scale, const double *q_mat,
    int nth, size_t *budget_left, dcb_qcache *qc) {
    memset(qc, 0, sizeof(*qc));
    if (!fn || scale == 0.0 || !budget_left || *budget_left == 0)
        return;
    const double q_thr = _DCB_SCHWARZ_TOL / (fabs(scale) * _DCB_CACHE_DM_CAP);
    int64_t nq = 0, total_elems = 0;
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish];
        for (int jsh = ish; jsh < nbas; jsh++) {
            const double qij = q_mat[ish * nbas + jsh];
            if (qij == 0.0) continue;
            const int dj = sh_dim[jsh];
            for (int ksh = ish; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh];
                for (int lsh = 0; lsh < nbas; lsh++) {
                    if (!dcb_tup_le(ish, jsh, ksh, lsh, ksh, lsh, ish, jsh)
                        || !dcb_tup_le(ish, jsh, ksh, lsh, jsh, ish, lsh, ksh)
                        || !dcb_tup_le(ish, jsh, ksh, lsh, lsh, ksh, jsh, ish))
                        continue;
                    const double qkl = q_mat[ksh * nbas + lsh];
                    if (qij * qkl < q_thr) continue;
                    nq++;
                    total_elems += (int64_t)2 * di * dj * dk * sh_dim[lsh];
                }
            }
        }
    }
    if (nq == 0) return;
    const size_t data_bytes = (size_t)total_elems * sizeof(double);
    const size_t rec_bytes = (size_t)nq * sizeof(dcb_qrec);
    if (data_bytes + rec_bytes > *budget_left) return;

    dcb_qrec *recs = gdft_big_alloc(rec_bytes);
    double *data = gdft_big_alloc(data_bytes);
    if (!recs || !data) {
        gdft_big_free(recs);
        gdft_big_free(data);
        return;
    }
    int64_t idx = 0;
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish];
        for (int jsh = ish; jsh < nbas; jsh++) {
            const double qij = q_mat[ish * nbas + jsh];
            if (qij == 0.0) continue;
            const int dj = sh_dim[jsh];
            for (int ksh = ish; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh];
                for (int lsh = 0; lsh < nbas; lsh++) {
                    if (!dcb_tup_le(ish, jsh, ksh, lsh, ksh, lsh, ish, jsh)
                        || !dcb_tup_le(ish, jsh, ksh, lsh, jsh, ish, lsh, ksh)
                        || !dcb_tup_le(ish, jsh, ksh, lsh, lsh, ksh, jsh, ish))
                        continue;
                    const double qkl = q_mat[ksh * nbas + lsh];
                    if (qij * qkl < q_thr) continue;
                    recs[idx].ish = ish;
                    recs[idx].jsh = jsh;
                    recs[idx].ksh = ksh;
                    recs[idx].lsh = lsh;
                    recs[idx].off = (int64_t)2 * di * dj * dk * sh_dim[lsh];
                    recs[idx].valid = 0;
                    idx++;
                }
            }
        }
    }
    qsort(recs, (size_t)nq, sizeof(dcb_qrec), dcb_qrec_cmp_desc);
    int64_t cur_off = 0;
    for (int64_t q = 0; q < nq; q++) {
        const int64_t sz = recs[q].off;
        recs[q].off = cur_off;
        cur_off += sz;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth)
#endif
    for (int64_t q = 0; q < nq; q++) {
        int shls[4] = { recs[q].ish, recs[q].jsh, recs[q].ksh, recs[q].lsh };
        if (fn(data + recs[q].off, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
            recs[q].valid = 1;
    }

    qc->recs = recs;
    qc->data = data;
    qc->nq = nq;
    qc->bytes = data_bytes + rec_bytes;
    *budget_left -= qc->bytes;
}

/* Build a screened in-core shell-quartet cache for SSLL if within budget. */
static void dcb_qcache_build_ssll(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_dim, double c1_sq, const double *q_ll, const double *q_ss,
    int nth, size_t *budget_left, dcb_qcache *qc) {
    memset(qc, 0, sizeof(*qc));
    if (!fn || c1_sq == 0.0 || !budget_left || *budget_left == 0)
        return;
    const double q_thr = _DCB_SCHWARZ_TOL / (fabs(c1_sq) * _DCB_CACHE_DM_CAP);
    int64_t nq = 0, total_elems = 0;
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish];
        for (int jsh = ish; jsh < nbas; jsh++) {
            const double qss = q_ss[ish * nbas + jsh];
            if (qss == 0.0) continue;
            const int dj = sh_dim[jsh];
            for (int ksh = 0; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh];
                const int l_start = (ish == jsh) ? ksh : 0;
                for (int lsh = l_start; lsh < nbas; lsh++) {
                    const double qll = q_ll[ksh * nbas + lsh];
                    if (qss * qll < q_thr) continue;
                    nq++;
                    total_elems += (int64_t)2 * di * dj * dk * sh_dim[lsh];
                }
            }
        }
    }
    if (nq == 0) return;
    const size_t data_bytes = (size_t)total_elems * sizeof(double);
    const size_t rec_bytes = (size_t)nq * sizeof(dcb_qrec);
    if (data_bytes + rec_bytes > *budget_left) return;

    dcb_qrec *recs = gdft_big_alloc(rec_bytes);
    double *data = gdft_big_alloc(data_bytes);
    if (!recs || !data) {
        gdft_big_free(recs);
        gdft_big_free(data);
        return;
    }
    int64_t idx = 0;
    for (int ish = 0; ish < nbas; ish++) {
        const int di = sh_dim[ish];
        for (int jsh = ish; jsh < nbas; jsh++) {
            const double qss = q_ss[ish * nbas + jsh];
            if (qss == 0.0) continue;
            const int dj = sh_dim[jsh];
            for (int ksh = 0; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh];
                const int l_start = (ish == jsh) ? ksh : 0;
                for (int lsh = l_start; lsh < nbas; lsh++) {
                    const double qll = q_ll[ksh * nbas + lsh];
                    if (qss * qll < q_thr) continue;
                    recs[idx].ish = ish;
                    recs[idx].jsh = jsh;
                    recs[idx].ksh = ksh;
                    recs[idx].lsh = lsh;
                    recs[idx].off = (int64_t)2 * di * dj * dk * sh_dim[lsh];
                    recs[idx].valid = 0;
                    idx++;
                }
            }
        }
    }
    qsort(recs, (size_t)nq, sizeof(dcb_qrec), dcb_qrec_cmp_desc);
    int64_t cur_off = 0;
    for (int64_t q = 0; q < nq; q++) {
        const int64_t sz = recs[q].off;
        recs[q].off = cur_off;
        cur_off += sz;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth)
#endif
    for (int64_t q = 0; q < nq; q++) {
        int shls[4] = { recs[q].ish, recs[q].jsh, recs[q].ksh, recs[q].lsh };
        if (fn(data + recs[q].off, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
            recs[q].valid = 1;
    }

    qc->recs = recs;
    qc->data = data;
    qc->nq = nq;
    qc->bytes = data_bytes + rec_bytes;
    *budget_left -= qc->bytes;
}

static inline void dcb_contract_sym2_block(int n2c, int oi, int di, int oj, int dj, int ok, int dk, int ol, int dl,
    int has_swap, double w, const double *restrict buf,
    const double *restrict dr, const double *restrict di_m,
    double *restrict tjr, double *restrict tji, double *restrict tkr, double *restrict tki) {
    for (int s = 0; s < dl; s++) {
        const int64_t ls = ol + s;
        for (int r = 0; r < dk; r++) {
            const int64_t kr_idx = ok + r;
            const int64_t kl_idx = kr_idx * n2c + ls;
            const double dlk_r = dr[ls * n2c + kr_idx], dlk_i = di_m[ls * n2c + kr_idx];
            double jkl_r = 0.0, jkl_i = 0.0;
            for (int q = 0; q < dj; q++) {
                const int64_t jq = oj + q;
                const double djk_r = dr[jq * n2c + kr_idx], djk_i = di_m[jq * n2c + kr_idx];
                const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                const double *restrict dji_r_p = dr + jq * n2c + oi;
                const double *restrict dji_i_p = di_m + jq * n2c + oi;
                const double *restrict dli_r_p = dr + ls * n2c + oi;
                const double *restrict dli_i_p = di_m + ls * n2c + oi;
                double kkj_r = 0.0, kkj_i = 0.0;
                for (int p = 0; p < di; p++) {
                    const int64_t ip = oi + p;
                    const double vr = w * buf[2 * (base + p)];
                    const double vi = w * buf[2 * (base + p) + 1];
                    jkl_r += vr * dji_r_p[p] - vi * dji_i_p[p];
                    jkl_i += vr * dji_i_p[p] + vi * dji_r_p[p];
                    const int64_t il_idx = ip * n2c + ls;
                    tkr[il_idx] += vr * djk_r - vi * djk_i;
                    tki[il_idx] += vr * djk_i + vi * djk_r;
                    if (has_swap) {
                        const int64_t ij_idx = ip * n2c + jq;
                        tjr[ij_idx] += vr * dlk_r - vi * dlk_i;
                        tji[ij_idx] += vr * dlk_i + vi * dlk_r;
                        kkj_r += vr * dli_r_p[p] - vi * dli_i_p[p];
                        kkj_i += vr * dli_i_p[p] + vi * dli_r_p[p];
                    }
                }
                if (has_swap) {
                    const int64_t kj_idx = kr_idx * n2c + jq;
                    tkr[kj_idx] += kkj_r;
                    tki[kj_idx] += kkj_i;
                }
            }
            tjr[kl_idx] += jkl_r;
            tji[kl_idx] += jkl_i;
        }
    }
}

/* Contract symmetric 2-electron integral (LLLL or SSSS) using 4-fold symmetry, Schwarz screening, and OpenMP. */
static void dcb_jk_sym2(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int maxd, int n2c, double scale,
    const double *q_mat, const double *dmax, const double *dr, const double *di_m,
    int nth, double *tl_buf, double *tl_acc, const dcb_qcache *qc,
    double *jr, double *ji, double *kr, double *ki) {
    if (!fn || scale == 0.0)
        return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(scale);
    memset(tl_acc, 0, (size_t)nth * 4 * (size_t)n22 * sizeof(double));

    double dm_all = 0.0;
    for (int k = 0; k < nbas * nbas; k++)
        if (dmax[k] > dm_all) dm_all = dmax[k];
    const int use_cache = (qc && qc->data && qc->recs && dm_all <= _DCB_CACHE_DM_CAP);

    if (use_cache) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
#endif
        for (int64_t q = 0; q < qc->nq; q++) {
            if (!qc->recs[q].valid) continue;
            const int ish = qc->recs[q].ish, jsh = qc->recs[q].jsh;
            const int ksh = qc->recs[q].ksh, lsh = qc->recs[q].lsh;
            const double qij = q_mat[ish * nbas + jsh];
            const double qkl = q_mat[ksh * nbas + lsh];
            double dm = dmax[ish * nbas + jsh];
            const double d_kl = dmax[ksh * nbas + lsh];
            const double d_ik = dmax[ish * nbas + ksh];
            const double d_il = dmax[ish * nbas + lsh];
            const double d_jk = dmax[jsh * nbas + ksh];
            const double d_jl = dmax[jsh * nbas + lsh];
            if (d_kl > dm) dm = d_kl;
            if (d_ik > dm) dm = d_ik;
            if (d_il > dm) dm = d_il;
            if (d_jk > dm) dm = d_jk;
            if (d_jl > dm) dm = d_jl;
            if (qij * qkl * dm < q_thr) continue;
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double *acc = tl_acc + (size_t)tid * 4 * (size_t)n22;
            const int has_swap = (ish != ksh || jsh != lsh);
            const int self_conj = (ish == jsh && ksh == lsh) || (ish == lsh && jsh == ksh);
            const double w = self_conj ? 0.5 * scale : scale;
            dcb_contract_sym2_block(n2c, sh_off[ish], sh_dim[ish], sh_off[jsh], sh_dim[jsh],
                sh_off[ksh], sh_dim[ksh], sh_off[lsh], sh_dim[lsh], has_swap, w,
                qc->data + qc->recs[q].off, dr, di_m,
                acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22);
        }
    } else {
        const int npair = nbas * (nbas + 1) / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
        for (int rev = 0; rev < npair; rev++) {
            const int pidx = npair - 1 - rev;
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            int ish = 0, rem = pidx;
            while (rem >= nbas - ish) {
                rem -= (nbas - ish);
                ish++;
            }
            const int jsh = ish + rem;
            const double qij = q_mat[ish * nbas + jsh];
            if (qij == 0.0) continue;
            const int di = sh_dim[ish], oi = sh_off[ish];
            const int dj = sh_dim[jsh], oj = sh_off[jsh];
            double *buf = tl_buf + (size_t)tid * bsz;
            double *acc = tl_acc + (size_t)tid * 4 * (size_t)n22;
            const double d_ij = dmax[ish * nbas + jsh];

            for (int ksh = ish; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh], ok = sh_off[ksh];
                for (int lsh = 0; lsh < nbas; lsh++) {
                    if (!dcb_tup_le(ish, jsh, ksh, lsh, ksh, lsh, ish, jsh)
                        || !dcb_tup_le(ish, jsh, ksh, lsh, jsh, ish, lsh, ksh)
                        || !dcb_tup_le(ish, jsh, ksh, lsh, lsh, ksh, jsh, ish))
                        continue;
                    const double qkl = q_mat[ksh * nbas + lsh];
                    if (qij * qkl == 0.0) continue;
                    double dm = d_ij;
                    const double d_kl = dmax[ksh * nbas + lsh];
                    const double d_ik = dmax[ish * nbas + ksh];
                    const double d_il = dmax[ish * nbas + lsh];
                    const double d_jk = dmax[jsh * nbas + ksh];
                    const double d_jl = dmax[jsh * nbas + lsh];
                    if (d_kl > dm) dm = d_kl;
                    if (d_ik > dm) dm = d_ik;
                    if (d_il > dm) dm = d_il;
                    if (d_jk > dm) dm = d_jk;
                    if (d_jl > dm) dm = d_jl;
                    if (qij * qkl * dm < q_thr) continue;

                    const int dl = sh_dim[lsh], ol = sh_off[lsh];
                    int shls[4] = { ish, jsh, ksh, lsh };
                    if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
                        continue;
                    const int has_swap = (ish != ksh || jsh != lsh);
                    const int self_conj = (ish == jsh && ksh == lsh) || (ish == lsh && jsh == ksh);
                    const double w = self_conj ? 0.5 * scale : scale;
                    dcb_contract_sym2_block(n2c, oi, di, oj, dj, ok, dk, ol, dl, has_swap, w,
                        buf, dr, di_m, acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22);
                }
            }
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 4 * (size_t)n22;
        dcb_add_herm(n2c, acc + 0 * n22, acc + 1 * n22, jr, ji);
        dcb_add_herm(n2c, acc + 2 * n22, acc + 3 * n22, kr, ki);
    }
}

static inline void dcb_contract_ssll_block(int n2c, int oi, int di, int oj, int dj, int ok, int dk, int ol, int dl,
    int conj_dist, double c1_sq, double wj, const double *restrict buf,
    const double *restrict d_ll_r, const double *restrict d_ll_i,
    const double *restrict d_ss_r, const double *restrict d_ss_i,
    const double *restrict d_sl_r, const double *restrict d_sl_i,
    double *restrict tjlr, double *restrict tjli,
    double *restrict tjsr, double *restrict tjsi,
    double *restrict tksr, double *restrict tksi) {
    for (int s = 0; s < dl; s++) {
        const int64_t ls = ol + s;
        for (int r = 0; r < dk; r++) {
            const int64_t kr_idx = ok + r;
            const int64_t kl_idx = kr_idx * n2c + ls;
            const double dlk_r = d_ll_r[ls * n2c + kr_idx], dlk_i = d_ll_i[ls * n2c + kr_idx];
            double jkl_r = 0.0, jkl_i = 0.0;
            for (int q = 0; q < dj; q++) {
                const int64_t jq = oj + q;
                const double dsl_jk_r = d_sl_r[jq * n2c + kr_idx], dsl_jk_i = d_sl_i[jq * n2c + kr_idx];
                const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                const double *restrict dss_r_p = d_ss_r + jq * n2c + oi;
                const double *restrict dss_i_p = d_ss_i + jq * n2c + oi;
                double kjk_r = 0.0, kjk_i = 0.0;
                for (int p = 0; p < di; p++) {
                    const int64_t ip = oi + p;
                    const double b_r = buf[2 * (base + p)], b_i = buf[2 * (base + p) + 1];
                    const double vr_j = wj * b_r, vi_j = wj * b_i;
                    const int64_t ij_idx = ip * n2c + jq;
                    tjsr[ij_idx] += vr_j * dlk_r - vi_j * dlk_i;
                    tjsi[ij_idx] += vr_j * dlk_i + vi_j * dlk_r;
                    jkl_r += vr_j * dss_r_p[p] - vi_j * dss_i_p[p];
                    jkl_i += vr_j * dss_i_p[p] + vi_j * dss_r_p[p];

                    const double vr = c1_sq * b_r, vi = c1_sq * b_i;
                    const int64_t il_idx = ip * n2c + ls;
                    tksr[il_idx] += vr * dsl_jk_r - vi * dsl_jk_i;
                    tksi[il_idx] += vr * dsl_jk_i + vi * dsl_jk_r;
                    if (conj_dist) {
                        const double dsl_il_r = d_sl_r[il_idx], dsl_il_i = d_sl_i[il_idx];
                        kjk_r += vr * dsl_il_r + vi * dsl_il_i;
                        kjk_i += vr * dsl_il_i - vi * dsl_il_r;
                    }
                }
                if (conj_dist) {
                    const int64_t jk_idx = jq * n2c + kr_idx;
                    tksr[jk_idx] += kjk_r;
                    tksi[jk_idx] += kjk_i;
                }
            }
            tjlr[kl_idx] += jkl_r;
            tjli[kl_idx] += jkl_i;
        }
    }
}

/* Contract (SS|LL) int2e_spsp1_spinor using 2-fold Hermitian conjugation symmetry + OpenMP. */
static void dcb_jk_ssll(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int maxd, int n2c, double c1_sq,
    const double *q_ll, const double *q_ss, const double *dmax_ll, const double *dmax_ss,
    const double *dmax_sl, const double *d_ll_r, const double *d_ll_i,
    const double *d_ss_r, const double *d_ss_i, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_buf, double *tl_acc, const dcb_qcache *qc,
    double *j_ll_r, double *j_ll_i, double *j_ss_r, double *j_ss_i,
    double *k_sl_r, double *k_sl_i, double *k_ls_r, double *k_ls_i) {
    if (!fn || c1_sq == 0.0)
        return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(c1_sq);
    memset(tl_acc, 0, (size_t)nth * 6 * (size_t)n22 * sizeof(double));

    double dm_all = 0.0;
    for (int k = 0; k < nbas * nbas; k++) {
        if (dmax_ll[k] > dm_all) dm_all = dmax_ll[k];
        if (dmax_ss[k] > dm_all) dm_all = dmax_ss[k];
        if (dmax_sl[k] > dm_all) dm_all = dmax_sl[k];
    }
    const int use_cache = (qc && qc->data && qc->recs && dm_all <= _DCB_CACHE_DM_CAP);

    if (use_cache) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
#endif
        for (int64_t q = 0; q < qc->nq; q++) {
            if (!qc->recs[q].valid) continue;
            const int ish = qc->recs[q].ish, jsh = qc->recs[q].jsh;
            const int ksh = qc->recs[q].ksh, lsh = qc->recs[q].lsh;
            const double qss = q_ss[ish * nbas + jsh];
            const double qll = q_ll[ksh * nbas + lsh];
            double dm = dmax_ss[ish * nbas + jsh];
            const double d1 = dmax_ll[ksh * nbas + lsh];
            const double d2 = dmax_sl[jsh * nbas + ksh];
            const double d3 = dmax_sl[ish * nbas + lsh];
            if (d1 > dm) dm = d1;
            if (d2 > dm) dm = d2;
            if (d3 > dm) dm = d3;
            if (qss * qll * dm < q_thr) continue;
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double *acc = tl_acc + (size_t)tid * 6 * (size_t)n22;
            const int conj_dist = (ish != jsh || ksh != lsh);
            const double wj = conj_dist ? c1_sq : 0.5 * c1_sq;
            dcb_contract_ssll_block(n2c, sh_off[ish], sh_dim[ish], sh_off[jsh], sh_dim[jsh],
                sh_off[ksh], sh_dim[ksh], sh_off[lsh], sh_dim[lsh], conj_dist, c1_sq, wj,
                qc->data + qc->recs[q].off, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i,
                acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22, acc + 4 * n22, acc + 5 * n22);
        }
    } else {
        const int npair = nbas * (nbas + 1) / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
        for (int rev = 0; rev < npair; rev++) {
            const int pidx = npair - 1 - rev;
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            int ish = 0, rem = pidx;
            while (rem >= nbas - ish) {
                rem -= (nbas - ish);
                ish++;
            }
            const int jsh = ish + rem;
            const double qss = q_ss[ish * nbas + jsh];
            if (qss == 0.0) continue;
            const int di = sh_dim[ish], oi = sh_off[ish];
            const int dj = sh_dim[jsh], oj = sh_off[jsh];
            double *buf = tl_buf + (size_t)tid * bsz;
            double *acc = tl_acc + (size_t)tid * 6 * (size_t)n22;
            const double d_ss_ij = dmax_ss[ish * nbas + jsh];

            for (int ksh = 0; ksh < nbas; ksh++) {
                const int dk = sh_dim[ksh], ok = sh_off[ksh];
                const int l_start = (ish == jsh) ? ksh : 0;
                for (int lsh = l_start; lsh < nbas; lsh++) {
                    const double qll = q_ll[ksh * nbas + lsh];
                    if (qss * qll == 0.0) continue;
                    double dm = d_ss_ij;
                    const double d1 = dmax_ll[ksh * nbas + lsh];
                    const double d2 = dmax_sl[jsh * nbas + ksh];
                    const double d3 = dmax_sl[ish * nbas + lsh];
                    if (d1 > dm) dm = d1;
                    if (d2 > dm) dm = d2;
                    if (d3 > dm) dm = d3;
                    if (qss * qll * dm < q_thr) continue;

                    const int dl = sh_dim[lsh], ol = sh_off[lsh];
                    int shls[4] = { ish, jsh, ksh, lsh };
                    if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
                        continue;
                    const int conj_dist = (ish != jsh || ksh != lsh);
                    const double wj = conj_dist ? c1_sq : 0.5 * c1_sq;
                    dcb_contract_ssll_block(n2c, oi, di, oj, dj, ok, dk, ol, dl, conj_dist, c1_sq, wj,
                        buf, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i,
                        acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22, acc + 4 * n22, acc + 5 * n22);
                }
            }
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 6 * (size_t)n22;
        dcb_add_herm(n2c, acc + 0 * n22, acc + 1 * n22, j_ll_r, j_ll_i);
        dcb_add_herm(n2c, acc + 2 * n22, acc + 3 * n22, j_ss_r, j_ss_i);
        const double *tksr = acc + 4 * n22, *tksi = acc + 5 * n22;
        for (int64_t k = 0; k < n22; k++) {
            k_sl_r[k] += tksr[k];
            k_sl_i[k] += tksi[k];
        }
    }
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            k_ls_r[p * n2c + q] += k_sl_r[q * n2c + p];
            k_ls_i[p * n2c + q] -= k_sl_i[q * n2c + p];
        }
    }
}

static void dcb_jk_gb_lsls(dcb_intor_fn fn_lsls, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int maxd, int n2c, double pref,
    const double *q_ls, const double *dmax_sl, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_buf, double *tl_acc,
    double *tj_r, double *tj_i, double *tk_r, double *tk_i) {
    const int64_t n22 = (int64_t)n2c * n2c;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(pref);
    memset(tl_acc, 0, (size_t)nth * 4 * (size_t)n22 * sizeof(double));
    const int npair = nbas * nbas;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
    for (int ij = 0; ij < npair; ij++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const int ish = ij / nbas, jsh = ij % nbas;
        const double qij = q_ls[ij];
        if (qij == 0.0)
            continue;
        const int di = sh_dim[ish], oi = sh_off[ish];
        const int dj = sh_dim[jsh], oj = sh_off[jsh];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *acc = tl_acc + (size_t)tid * 4 * (size_t)n22;
        double *ljr = acc + 0 * n22, *lji = acc + 1 * n22;
        double *lkr = acc + 2 * n22, *lki = acc + 3 * n22;
        const double d_ji = dmax_sl[jsh * nbas + ish];

        for (int kl = 0; kl <= ij; kl++) {
            const double qkl = q_ls[kl];
            if (qij * qkl == 0.0)
                continue;
            const int ksh = kl / nbas, lsh = kl % nbas;
            double dm = d_ji;
            const double d1 = dmax_sl[lsh * nbas + ksh];
            const double d2 = dmax_sl[jsh * nbas + ksh];
            const double d3 = dmax_sl[lsh * nbas + ish];
            if (d1 > dm) dm = d1;
            if (d2 > dm) dm = d2;
            if (d3 > dm) dm = d3;
            if (qij * qkl * dm < q_thr)
                continue;

            const int dk = sh_dim[ksh], ok = sh_off[ksh];
            const int dl = sh_dim[lsh], ol = sh_off[lsh];
            int shls[4] = { ish, jsh, ksh, lsh };
            if (!fn_lsls(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
                continue;
            const int sym_swap = (kl != ij);
            for (int s = 0; s < dl; s++) {
                const int64_t ls = ol + s;
                for (int r = 0; r < dk; r++) {
                    const int64_t kr_idx = ok + r;
                    const int64_t kl_idx = kr_idx * n2c + ls;
                    const double dlk_r = d_sl_r[ls * n2c + kr_idx], dlk_i = d_sl_i[ls * n2c + kr_idx];
                    for (int q = 0; q < dj; q++) {
                        const int64_t jq = oj + q;
                        const double djk_r = d_sl_r[jq * n2c + kr_idx], djk_i = d_sl_i[jq * n2c + kr_idx];
                        const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                        for (int p = 0; p < di; p++) {
                            const int64_t ip = oi + p;
                            const double vr = pref * buf[2 * (base + p)];
                            const double vi = pref * buf[2 * (base + p) + 1];
                            const int64_t ij_idx = ip * n2c + jq;
                            ljr[ij_idx] += vr * dlk_r - vi * dlk_i;
                            lji[ij_idx] += vr * dlk_i + vi * dlk_r;
                            const int64_t il_idx = ip * n2c + ls;
                            lkr[il_idx] += vr * djk_r - vi * djk_i;
                            lki[il_idx] += vr * djk_i + vi * djk_r;
                            if (sym_swap) {
                                const double dji_r = d_sl_r[jq * n2c + ip], dji_i = d_sl_i[jq * n2c + ip];
                                ljr[kl_idx] += vr * dji_r - vi * dji_i;
                                lji[kl_idx] += vr * dji_i + vi * dji_r;
                                const double dli_r = d_sl_r[ls * n2c + ip], dli_i = d_sl_i[ls * n2c + ip];
                                const int64_t kj_idx = kr_idx * n2c + jq;
                                lkr[kj_idx] += vr * dli_r - vi * dli_i;
                                lki[kj_idx] += vr * dli_i + vi * dli_r;
                            }
                        }
                    }
                }
            }
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 4 * (size_t)n22;
        for (int64_t k = 0; k < n22; k++) {
            tj_r[k] += acc[0 * n22 + k];
            tj_i[k] += acc[1 * n22 + k];
            tk_r[k] += acc[2 * n22 + k];
            tk_i[k] += acc[3 * n22 + k];
        }
    }
}

/* Contract Gaunt/Breit LSSL integral using 2-fold (ij|kl)=(lk|ji)* symmetry, Schwarz screening, and OpenMP. */
static void dcb_jk_gb_lssl(dcb_intor_fn fn_lssl, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, int maxd, int n2c, double pref,
    const double *q_ls, const double *dmax_ll, const double *dmax_ss, const double *dmax_ls,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i,
    int nth, double *tl_buf, double *tl_acc,
    double *tj_r, double *tj_i, double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i) {
    const int64_t n22 = (int64_t)n2c * n2c;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(pref);
    memset(tl_acc, 0, (size_t)nth * 6 * (size_t)n22 * sizeof(double));
    const int npair = nbas * nbas;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
#endif
    for (int ij = 0; ij < npair; ij++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const int ish = ij / nbas, jsh = ij % nbas;
        const double qij = q_ls[ij];
        if (qij == 0.0)
            continue;
        const int di = sh_dim[ish], oi = sh_off[ish];
        const int dj = sh_dim[jsh], oj = sh_off[jsh];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *acc = tl_acc + (size_t)tid * 6 * (size_t)n22;
        double *ljr = acc + 0 * n22, *lji = acc + 1 * n22;
        double *kllr = acc + 2 * n22, *klli = acc + 3 * n22;
        double *kssr = acc + 4 * n22, *kssi = acc + 5 * n22;
        const double d_ls_ij = dmax_ls[ish * nbas + jsh];

        for (int lk = 0; lk <= ij; lk++) {
            const double qlk = q_ls[lk];
            if (qij * qlk == 0.0)
                continue;
            const int lsh = lk / nbas, ksh = lk % nbas;
            double dm = d_ls_ij;
            const double d1 = dmax_ls[lsh * nbas + ksh];
            const double d2 = dmax_ss[jsh * nbas + ksh];
            const double d3 = dmax_ll[lsh * nbas + ish];
            if (d1 > dm) dm = d1;
            if (d2 > dm) dm = d2;
            if (d3 > dm) dm = d3;
            if (qij * qlk * dm < q_thr)
                continue;

            const int dk = sh_dim[ksh], ok = sh_off[ksh];
            const int dl = sh_dim[lsh], ol = sh_off[lsh];
            int shls[4] = { ish, jsh, ksh, lsh };
            if (!fn_lssl(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL))
                continue;
            const int sym_conj = (lk != ij);
            const double wk = sym_conj ? pref : 0.5 * pref;

            for (int s = 0; s < dl; s++) {
                const int64_t ls = ol + s;
                for (int r = 0; r < dk; r++) {
                    const int64_t kr_idx = ok + r;
                    const int64_t lk_idx = ls * n2c + kr_idx;
                    const double dlk_r = d_ls_r[lk_idx], dlk_i = d_ls_i[lk_idx];
                    for (int q = 0; q < dj; q++) {
                        const int64_t jq = oj + q;
                        const double djk_r = d_ss_r[jq * n2c + kr_idx], djk_i = d_ss_i[jq * n2c + kr_idx];
                        const int64_t base = ((int64_t)(s * dk + r) * dj + q) * di;
                        for (int p = 0; p < di; p++) {
                            const int64_t ip = oi + p;
                            const double br = buf[2 * (base + p)], bi = buf[2 * (base + p) + 1];
                            const double vr = pref * br, vi = pref * bi;
                            const int64_t ij_idx = ip * n2c + jq;
                            ljr[ij_idx] += vr * dlk_r - vi * dlk_i;
                            lji[ij_idx] += vr * dlk_i + vi * dlk_r;
                            if (sym_conj) {
                                const double dij_r = d_ls_r[ij_idx], dij_i = d_ls_i[ij_idx];
                                ljr[lk_idx] += vr * dij_r + vi * dij_i;
                                lji[lk_idx] += vr * dij_i - vi * dij_r;
                            }
                            const double vkr = wk * br, vki = wk * bi;
                            const double dli_r = d_ll_r[ls * n2c + ip], dli_i = d_ll_i[ls * n2c + ip];
                            const int64_t kj_idx = kr_idx * n2c + jq;
                            kssr[kj_idx] += vkr * dli_r - vki * dli_i;
                            kssi[kj_idx] += vkr * dli_i + vki * dli_r;
                            const int64_t il_idx = ip * n2c + ls;
                            kllr[il_idx] += vkr * djk_r - vki * djk_i;
                            klli[il_idx] += vkr * djk_i + vki * djk_r;
                        }
                    }
                }
            }
        }
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 6 * (size_t)n22;
        for (int64_t k = 0; k < n22; k++) {
            tj_r[k] += acc[0 * n22 + k];
            tj_i[k] += acc[1 * n22 + k];
        }
        dcb_add_herm(n2c, acc + 2 * n22, acc + 3 * n22, k_ll_r, k_ll_i);
        dcb_add_herm(n2c, acc + 4 * n22, acc + 5 * n22, k_ss_r, k_ss_i);
    }
}

/* Contract Gaunt or Breit 2e spinor integrals (LSLS and LSSL) into J and K. */
static void dcb_jk_gaunt_breit(dcb_intor_fn fn_lsls, dcb_intor_fn fn_lssl, int natm, int nbas,
    const int *atm, const int *bas, const double *env, const int *sh_off, const int *sh_dim,
    int maxd, int n2c, double pref, const double *q_ls,
    const double *dmax_ll, const double *dmax_ss, const double *dmax_ls, const double *dmax_sl,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_buf, double *tl_acc,
    double *j_ls_r, double *j_ls_i, double *j_sl_r, double *j_sl_i,
    double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i,
    double *k_ls_r, double *k_ls_i, double *k_sl_r, double *k_sl_i) {
    if (!fn_lsls || !fn_lssl)
        return;
    const gdft_mark mk = gdft_arena_mark();
    const int64_t n22 = (int64_t)n2c * n2c;
    double *tj_r = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tj_i = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tk_r = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tk_i = gdft_take_zeros((size_t)n22 * sizeof(double));
    if (!tj_r || !tj_i || !tk_r || !tk_i) {
        gdft_arena_free(mk);
        return;
    }
    dcb_jk_gb_lsls(fn_lsls, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, pref,
        q_ls, dmax_sl, d_sl_r, d_sl_i, nth, tl_buf, tl_acc, tj_r, tj_i, tk_r, tk_i);
    dcb_jk_gb_lssl(fn_lssl, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, pref,
        q_ls, dmax_ll, dmax_ss, dmax_ls, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i,
        nth, tl_buf, tl_acc, tj_r, tj_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i);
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

/* Complex Pulay DIIS extrapolation for 4c Fock matrices. */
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
    int n2c, double c, double ltol,
    double *s4_r, double *s4_i, double *x4_r, double *x4_i, double *h4_r, double *h4_i) {
    const int64_t n22 = (int64_t)n2c * n2c;
    const double c1 = 0.5 / c, c1_sq = c1 * c1;
    const gdft_mark mk = gdft_arena_mark();
    double *s_ll_r = gdft_take((size_t)n22 * sizeof(double));
    double *s_ll_i = gdft_take((size_t)n22 * sizeof(double));
    double *v_r = gdft_take((size_t)n22 * sizeof(double));
    double *v_i = gdft_take((size_t)n22 * sizeof(double));
    double *t_r = gdft_take((size_t)n22 * sizeof(double));
    double *t_i = gdft_take((size_t)n22 * sizeof(double));
    double *w_r = gdft_take((size_t)n22 * sizeof(double));
    double *w_i = gdft_take((size_t)n22 * sizeof(double));
    double *xl_r = gdft_take((size_t)n22 * sizeof(double));
    double *xl_i = gdft_take((size_t)n22 * sizeof(double));
    double *xs_r = gdft_take((size_t)n22 * sizeof(double));
    double *xs_i = gdft_take((size_t)n22 * sizeof(double));
    if (!s_ll_r || !s_ll_i || !v_r || !v_i || !t_r || !t_i || !w_r || !w_i || !xl_r || !xl_i || !xs_r || !xs_i) {
        gdft_arena_free(mk);
        return -4;
    }
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->ovlp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 1.0, s_ll_r, s_ll_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->nuc_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 1.0, v_r, v_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->spsp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 0.5, t_r, t_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->spnucsp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, c1_sq, w_r, w_i);

    dcb_put_block(n2c, 0, 0, v_r, v_i, h4_r, h4_i);
    dcb_put_block(n2c, 0, n2c, t_r, t_i, h4_r, h4_i);
    dcb_put_block(n2c, n2c, 0, t_r, t_i, h4_r, h4_i);
    for (int64_t k = 0; k < n22; k++) {
        w_r[k] -= t_r[k];
        w_i[k] -= t_i[k];
    }
    dcb_put_block(n2c, n2c, n2c, w_r, w_i, h4_r, h4_i);

    dcb_put_block(n2c, 0, 0, s_ll_r, s_ll_i, s4_r, s4_i);
    for (int64_t k = 0; k < n22; k++) {
        w_r[k] = t_r[k] * (0.5 / (c * c));
        w_i[k] = t_i[k] * (0.5 / (c * c));
    }
    dcb_put_block(n2c, n2c, n2c, w_r, w_i, s4_r, s4_i);

    if (dcb_metric_pow(bl, n2c, s_ll_r, s_ll_i, -0.5, ltol, xl_r, xl_i) != 0
        || dcb_metric_pow(bl, n2c, t_r, t_i, -0.5, ltol, xs_r, xs_i) != 0) {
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

/* Build 4c two-electron matrix G = J - K from density (or Delta-D) using 4-fold/2-fold symmetry & OpenMP. */
static void dcb_build_g(const gdft_dcb_cint *ci, const gdft_dcb_cfg *cfg,
    const int *atm, const int *bas, const double *env, const int *sh_off, const int *sh_dim,
    int maxd, int n2c, double c1_sq, double c1_q4,
    const double *q_ll, const double *q_ss, const double *q_ls,
    const dcb_qcache *qc_ll, const dcb_qcache *qc_ssll, const dcb_qcache *qc_ss,
    const double *d4_r, const double *d4_i, int nth,
    double *b_buf, double *dmax_buf, double *tl_buf, double *tl_acc,
    double *g4_r, double *g4_i) {
    GDFT_SPAN_STAGE(sp_jk, "rel", "dcb_build_g");
    const int64_t n22 = (int64_t)n2c * n2c;
    const int natm = cfg->natm, nbas = cfg->nbas;
    const int64_t nb2 = (int64_t)nbas * nbas;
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
    double *dm_ll = dmax_buf + 0 * nb2, *dm_ss = dmax_buf + 1 * nb2;
    double *dm_ls = dmax_buf + 2 * nb2, *dm_sl = dmax_buf + 3 * nb2;

    dcb_get_block(n2c, 0, 0, d4_r, d4_i, d_ll_r, d_ll_i);
    dcb_get_block(n2c, n2c, n2c, d4_r, d4_i, d_ss_r, d_ss_i);
    dcb_get_block(n2c, 0, n2c, d4_r, d4_i, d_ls_r, d_ls_i);
    dcb_get_block(n2c, n2c, 0, d4_r, d4_i, d_sl_r, d_sl_i);
    dcb_dmax_block(nbas, sh_off, sh_dim, n2c, d_ll_r, d_ll_i, dm_ll);
    dcb_dmax_block(nbas, sh_off, sh_dim, n2c, d_ss_r, d_ss_i, dm_ss);
    dcb_dmax_block(nbas, sh_off, sh_dim, n2c, d_ls_r, d_ls_i, dm_ls);
    dcb_dmax_block(nbas, sh_off, sh_dim, n2c, d_sl_r, d_sl_i, dm_sl);

    memset(j_ll_r, 0, (size_t)(16 * n22) * sizeof(double));
    dcb_jk_sym2((dcb_intor_fn)(uintptr_t)ci->eri_llll, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, 1.0,
        q_ll, dm_ll, d_ll_r, d_ll_i, nth, tl_buf, tl_acc, qc_ll, j_ll_r, j_ll_i, k_ll_r, k_ll_i);
    dcb_jk_ssll((dcb_intor_fn)(uintptr_t)ci->eri_ssll, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq,
        q_ll, q_ss, dm_ll, dm_ss, dm_sl, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i,
        nth, tl_buf, tl_acc, qc_ssll, j_ll_r, j_ll_i, j_ss_r, j_ss_i, k_sl_r, k_sl_i, k_ls_r, k_ls_i);
    dcb_jk_sym2((dcb_intor_fn)(uintptr_t)ci->eri_ssss, natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_q4,
        q_ss, dm_ss, d_ss_r, d_ss_i, nth, tl_buf, tl_acc, qc_ss, j_ss_r, j_ss_i, k_ss_r, k_ss_i);
    if (cfg->mode == GDFT_DCB_GAUNT) {
        dcb_jk_gaunt_breit((dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lsls, (dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lssl,
            natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, -c1_sq, q_ls,
            dm_ll, dm_ss, dm_ls, dm_sl, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i, d_sl_r, d_sl_i,
            nth, tl_buf, tl_acc, j_ls_r, j_ls_i, j_sl_r, j_sl_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i,
            k_ls_r, k_ls_i, k_sl_r, k_sl_i);
    } else if (cfg->mode == GDFT_DCB_BREIT) {
        dcb_jk_gaunt_breit((dcb_intor_fn)(uintptr_t)ci->eri_breit_lsls, (dcb_intor_fn)(uintptr_t)ci->eri_breit_lssl,
            natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq, q_ls,
            dm_ll, dm_ss, dm_ls, dm_sl, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i, d_sl_r, d_sl_i,
            nth, tl_buf, tl_acc, j_ls_r, j_ls_i, j_sl_r, j_sl_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i,
            k_ls_r, k_ls_i, k_sl_r, k_sl_i);
    }
    for (int64_t k = 0; k < n22; k++) {
        j_ll_r[k] -= k_ll_r[k]; j_ll_i[k] -= k_ll_i[k];
        j_ss_r[k] -= k_ss_r[k]; j_ss_i[k] -= k_ss_i[k];
        j_ls_r[k] -= k_ls_r[k]; j_ls_i[k] -= k_ls_i[k];
        j_sl_r[k] -= k_sl_r[k]; j_sl_i[k] -= k_sl_i[k];
    }
    dcb_put_block(n2c, 0, 0, j_ll_r, j_ll_i, g4_r, g4_i);
    dcb_put_block(n2c, n2c, n2c, j_ss_r, j_ss_i, g4_r, g4_i);
    dcb_put_block(n2c, 0, n2c, j_ls_r, j_ls_i, g4_r, g4_i);
    dcb_put_block(n2c, n2c, 0, j_sl_r, j_sl_i, g4_r, g4_i);
}

/* Diagonalize 4c Fock matrix in orthogonalized basis and form positive-energy density matrix. */
static int dcb_diag_density(const gdft_blas *bl, int n4c, int nelec, double c,
    const double *f4_r, const double *f4_i, const double *x4_r, const double *x4_i,
    double *tmp_r, double *tmp_i, double *fo_r, double *fo_i, double *c4_r, double *c4_i,
    double *ev, double *d4_r, double *d4_i) {
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, f4_r, f4_i, n4c, x4_r, x4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
    dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, fo_r, fo_i, n4c);
    if (dcb_zheev(bl, n4c, fo_r, fo_i, ev, tmp_r, tmp_i) != 0)
        return -7;
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, c4_r, c4_i, n4c);
    int pos0 = 0;
    while (pos0 < n4c - nelec && ev[pos0] < -c * c)
        pos0++;
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_H, n4c, n4c, nelec, 1.0,
        c4_r + pos0, c4_i + pos0, n4c, c4_r + pos0, c4_i + pos0, n4c, 0.0, d4_r, d4_i, n4c);
    return 0;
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
    if (!fn_cgto || !ci->ovlp_spinor || !ci->nuc_spinor || !ci->spsp_spinor || !ci->spnucsp_spinor
        || !fn_llll || !ci->eri_ssll || !fn_ssss)
        return -3;

    const double c = cfg->light_speed > 0.0 ? cfg->light_speed : _DCB_LIGHT_SPEED;
    const double c1 = 0.5 / c, c1_sq = c1 * c1, c1_q4 = c1_sq * c1_sq;
    const double tol = cfg->conv_tol > 0.0 ? cfg->conv_tol : 1e-9;
    const double ltol = cfg->lin_dep_tol > 0.0 ? cfg->lin_dep_tol : 1e-10;
    const int maxit = cfg->max_iter > 0 ? cfg->max_iter : _DCB_DEFAULT_MAXIT;
    const int natm = cfg->natm, nbas = cfg->nbas, nelec = cfg->nelec;
    int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
#ifdef _OPENMP
    const int max_t = omp_get_max_threads();
    if (nth > max_t) nth = max_t;
#else
    nth = 1;
#endif
    if (nth < 1) nth = 1;

    const gdft_mark mk = gdft_arena_mark();
    int *sh_off = gdft_take((size_t)nbas * sizeof(int));
    int *sh_dim = gdft_take((size_t)nbas * sizeof(int));
    if (!sh_off || !sh_dim) { gdft_arena_free(mk); return -4; }
    int n2c = 0, maxd = 1;
    for (int s = 0; s < nbas; s++) {
        sh_off[s] = n2c;
        sh_dim[s] = fn_cgto(s, bas);
        if (sh_dim[s] > maxd) maxd = sh_dim[s];
        n2c += sh_dim[s];
    }
    if (nelec > n2c) { gdft_arena_free(mk); return -5; }
    const int n4c = 2 * n2c;
    const int64_t n22 = (int64_t)n2c * n2c, n42 = (int64_t)n4c * n4c, nb2 = (int64_t)nbas * nbas;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;

    double *s4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *s4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *h4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *h4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    if (!s4_r || !s4_i || !x4_r || !x4_i || !h4_r || !h4_i) { gdft_arena_free(mk); return -4; }
    int mrc = dcb_build_1e_metric(bl, ci, natm, nbas, atm, bas, env, sh_off, sh_dim,
        n2c, c, ltol, s4_r, s4_i, x4_r, x4_i, h4_r, h4_i);
    if (mrc != 0) { gdft_arena_free(mk); return mrc; }

    double *q_ll = gdft_take((size_t)nb2 * sizeof(double));
    double *q_ss = gdft_take((size_t)nb2 * sizeof(double));
    double *q_ls = gdft_take((size_t)nb2 * sizeof(double));
    double *dmax_buf = gdft_take((size_t)(4 * nb2) * sizeof(double));
    double *tl_buf = gdft_take((size_t)nth * bsz * sizeof(double));
    double *tl_acc = gdft_take((size_t)nth * 6 * (size_t)n22 * sizeof(double));
    double *f4_r = gdft_take((size_t)n42 * sizeof(double)), *f4_i = gdft_take((size_t)n42 * sizeof(double));
    double *g4_r = gdft_take((size_t)n42 * sizeof(double)), *g4_i = gdft_take((size_t)n42 * sizeof(double));
    double *dg_r = gdft_take((size_t)n42 * sizeof(double)), *dg_i = gdft_take((size_t)n42 * sizeof(double));
    double *fo_r = gdft_take((size_t)n42 * sizeof(double)), *fo_i = gdft_take((size_t)n42 * sizeof(double));
    double *tmp_r = gdft_take((size_t)n42 * sizeof(double)), *tmp_i = gdft_take((size_t)n42 * sizeof(double));
    double *c4_r = gdft_take((size_t)n42 * sizeof(double)), *c4_i = gdft_take((size_t)n42 * sizeof(double));
    double *d4_r = gdft_take((size_t)n42 * sizeof(double)), *d4_i = gdft_take((size_t)n42 * sizeof(double));
    double *dp_r = gdft_take((size_t)n42 * sizeof(double)), *dp_i = gdft_take((size_t)n42 * sizeof(double));
    double *dd_r = gdft_take((size_t)n42 * sizeof(double)), *dd_i = gdft_take((size_t)n42 * sizeof(double));
    double *ev = gdft_take((size_t)n4c * sizeof(double));
    double *f_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *f_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *b_buf = gdft_take((size_t)(24 * n22) * sizeof(double));
    if (!q_ll || !q_ss || !q_ls || !dmax_buf || !tl_buf || !tl_acc || !f4_r || !f4_i || !g4_r || !g4_i
        || !dg_r || !dg_i || !fo_r || !fo_i || !tmp_r || !tmp_i || !c4_r || !c4_i || !d4_r || !d4_i
        || !dp_r || !dp_i || !dd_r || !dd_i || !ev || !f_hr || !f_hi || !e_hr || !e_hi || !b_buf) {
        gdft_arena_free(mk);
        return -4;
    }

    dcb_schwarz_pair(fn_llll, 0, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, q_ll);
    dcb_schwarz_pair(fn_ssss, 0, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, q_ss);
    if (cfg->mode == GDFT_DCB_GAUNT) {
        dcb_schwarz_pair((dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lssl, 1, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, q_ls);
    } else if (cfg->mode == GDFT_DCB_BREIT) {
        dcb_schwarz_pair((dcb_intor_fn)(uintptr_t)ci->eri_breit_lssl, 1, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, q_ls);
    }

    dcb_qcache qc_ss = { 0 }, qc_ssll = { 0 }, qc_ll = { 0 };
    size_t cache_budget = _DCB_CACHE_MAX_BYTES;
    dcb_qcache_build_sym2(fn_ssss, natm, nbas, atm, bas, env, sh_dim, c1_q4, q_ss, nth, &cache_budget, &qc_ss);
    dcb_qcache_build_ssll((dcb_intor_fn)(uintptr_t)ci->eri_ssll, natm, nbas, atm, bas, env, sh_dim, c1_sq, q_ll, q_ss, nth, &cache_budget, &qc_ssll);
    dcb_qcache_build_sym2(fn_llll, natm, nbas, atm, bas, env, sh_dim, 1.0, q_ll, nth, &cache_budget, &qc_ll);

    if (dcb_diag_density(bl, n4c, nelec, c, h4_r, h4_i, x4_r, x4_i, tmp_r, tmp_i, fo_r, fo_i, c4_r, c4_i, ev, d4_r, d4_i) != 0) {
        dcb_qcache_free(&qc_ll); dcb_qcache_free(&qc_ssll); dcb_qcache_free(&qc_ss);
        gdft_arena_free(mk);
        return -7;
    }

    double e_prev = 0.0, e_1e = 0.0, e_2e = 0.0, e_elec = 0.0;
    int converged = 0, niter = 0, diis_cnt = 0, has_prev_g = 0;
    for (int it = 0; it < maxit; it++) {
        niter = it + 1;
        int do_full = (!has_prev_g) || (it % _DCB_INC_REFRESH == 0);
        if (!do_full) {
            double dd_max = 0.0;
            for (int64_t k = 0; k < n42; k++) {
                dd_r[k] = d4_r[k] - dp_r[k];
                dd_i[k] = d4_i[k] - dp_i[k];
                const double m = fabs(dd_r[k]) + fabs(dd_i[k]);
                if (m > dd_max) dd_max = m;
            }
            if (dd_max > 0.5) do_full = 1;
        }
        if (do_full) {
            dcb_build_g(ci, cfg, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq, c1_q4,
                q_ll, q_ss, q_ls, &qc_ll, &qc_ssll, &qc_ss, d4_r, d4_i, nth, b_buf, dmax_buf, tl_buf, tl_acc, g4_r, g4_i);
            has_prev_g = 1;
        } else {
            dcb_build_g(ci, cfg, atm, bas, env, sh_off, sh_dim, maxd, n2c, c1_sq, c1_q4,
                q_ll, q_ss, q_ls, &qc_ll, &qc_ssll, &qc_ss, dd_r, dd_i, nth, b_buf, dmax_buf, tl_buf, tl_acc, dg_r, dg_i);
            for (int64_t k = 0; k < n42; k++) { g4_r[k] += dg_r[k]; g4_i[k] += dg_i[k]; }
        }
        memcpy(dp_r, d4_r, (size_t)n42 * sizeof(double));
        memcpy(dp_i, d4_i, (size_t)n42 * sizeof(double));
        for (int64_t k = 0; k < n42; k++) { f4_r[k] = h4_r[k] + g4_r[k]; f4_i[k] = h4_i[k] + g4_i[k]; }

        e_1e = 0.0; e_2e = 0.0;
        for (int64_t p = 0; p < n4c; p++) {
            for (int64_t q = 0; q < n4c; q++) {
                const int64_t pq = p * n4c + q, qp = q * n4c + p;
                e_1e += d4_r[pq] * h4_r[qp] - d4_i[pq] * h4_i[qp];
                e_2e += 0.5 * (d4_r[pq] * g4_r[qp] - d4_i[pq] * g4_i[qp]);
            }
        }
        e_elec = e_1e + e_2e;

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
        double *er_slot = e_hr + (int64_t)slot * n42, *ei_slot = e_hi + (int64_t)slot * n42;
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, tmp_r, tmp_i, n4c, x4_r, x4_i, n4c, 0.0, fo_r, fo_i, n4c);
        dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, fo_r, fo_i, n4c, 0.0, er_slot, ei_slot, n4c);
        double err_max = 0.0;
        for (int64_t k = 0; k < n42; k++) {
            const double mag = hypot(er_slot[k], ei_slot[k]);
            if (mag > err_max) err_max = mag;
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
        if (dcb_diag_density(bl, n4c, nelec, c, f4_r, f4_i, x4_r, x4_i, tmp_r, tmp_i, fo_r, fo_i, c4_r, c4_i, ev, d4_r, d4_i) != 0) {
            dcb_qcache_free(&qc_ll); dcb_qcache_free(&qc_ssll); dcb_qcache_free(&qc_ss);
            gdft_arena_free(mk);
            return -7;
        }
    }

    res->e_1e = e_1e; res->e_2e = e_2e; res->e_elec = e_elec; res->e_tot = e_elec + cfg->e_nuc;
    res->n2c = n2c; res->n4c = n4c; res->niter = niter; res->converged = converged;
    if (mo_energy_out) memcpy(mo_energy_out, ev, (size_t)n4c * sizeof(double));
    if (dm_re_out) memcpy(dm_re_out, d4_r, (size_t)n42 * sizeof(double));
    if (dm_im_out) memcpy(dm_im_out, d4_i, (size_t)n42 * sizeof(double));
    dcb_qcache_free(&qc_ll); dcb_qcache_free(&qc_ssll); dcb_qcache_free(&qc_ss);
    gdft_arena_free(mk);
    return 0;
}

int gdft_x2c_spinor_decouple(const void *blas_v, int64_t n2c,
    const double *s_r, const double *s_i, const double *t_r, const double *t_i,
    const double *v_r, const double *v_i, const double *w_r, const double *w_i,
    double light_speed, double tol,
    double *x_r, double *x_i, double *r_r, double *r_i, double *h_r, double *h_i) {
    GDFT_SPAN_STAGE(sp_x2c2, "rel", "x2c_spinor_decouple");
    if (!blas_v || !s_r || !s_i || !t_r || !t_i || !v_r || !v_i || !w_r || !w_i || n2c <= 0)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas_v;
    const double c = light_speed > 0.0 ? light_speed : _DCB_LIGHT_SPEED;
    const double ltol = tol > 0.0 ? tol : 1e-12;
    const double inv2c2 = 0.5 / (c * c), inv4c2 = 0.25 / (c * c);
    const int64_t n4c = 2 * n2c, n22 = n2c * n2c, n42 = n4c * n4c;

    const gdft_mark mk = gdft_arena_mark();
    double *h4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *h4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_r = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *t4_r = gdft_take((size_t)n42 * sizeof(double)), *t4_i = gdft_take((size_t)n42 * sizeof(double));
    double *fo_r = gdft_take((size_t)n42 * sizeof(double)), *fo_i = gdft_take((size_t)n42 * sizeof(double));
    double *c4_r = gdft_take((size_t)n42 * sizeof(double)), *c4_i = gdft_take((size_t)n42 * sizeof(double));
    double *ev = gdft_take((size_t)n4c * sizeof(double));
    double *sh_r = gdft_take((size_t)n22 * sizeof(double)), *sh_i = gdft_take((size_t)n22 * sizeof(double));
    double *smh_r = gdft_take((size_t)n22 * sizeof(double)), *smh_i = gdft_take((size_t)n22 * sizeof(double));
    double *xs_r = gdft_take((size_t)n22 * sizeof(double)), *xs_i = gdft_take((size_t)n22 * sizeof(double));
    double *cl_r = gdft_take((size_t)n22 * sizeof(double)), *cl_i = gdft_take((size_t)n22 * sizeof(double));
    double *cs_r = gdft_take((size_t)n22 * sizeof(double)), *cs_i = gdft_take((size_t)n22 * sizeof(double));
    double *xm_r = gdft_take((size_t)n22 * sizeof(double)), *xm_i = gdft_take((size_t)n22 * sizeof(double));
    double *rm_r = gdft_take((size_t)n22 * sizeof(double)), *rm_i = gdft_take((size_t)n22 * sizeof(double));
    double *a_r = gdft_take((size_t)n22 * sizeof(double)), *a_i = gdft_take((size_t)n22 * sizeof(double));
    double *b_r = gdft_take((size_t)n22 * sizeof(double)), *b_i = gdft_take((size_t)n22 * sizeof(double));
    if (!h4_r || !h4_i || !x4_r || !x4_i || !t4_r || !t4_i || !fo_r || !fo_i || !c4_r || !c4_i || !ev
        || !sh_r || !sh_i || !smh_r || !smh_i || !xs_r || !xs_i || !cl_r || !cl_i || !cs_r || !cs_i
        || !xm_r || !xm_i || !rm_r || !rm_i || !a_r || !a_i || !b_r || !b_i) {
        gdft_arena_free(mk);
        return -2;
    }

    for (int64_t k = 0; k < n22; k++) {
        a_r[k] = inv4c2 * w_r[k] - t_r[k];
        a_i[k] = inv4c2 * w_i[k] - t_i[k];
    }
    dcb_put_block((int)n2c, 0, 0, v_r, v_i, h4_r, h4_i);
    dcb_put_block((int)n2c, 0, (int)n2c, t_r, t_i, h4_r, h4_i);
    dcb_put_block((int)n2c, (int)n2c, 0, t_r, t_i, h4_r, h4_i);
    dcb_put_block((int)n2c, (int)n2c, (int)n2c, a_r, a_i, h4_r, h4_i);

    if (dcb_metric_pow(bl, n2c, s_r, s_i, -0.5, ltol, smh_r, smh_i) != 0
        || dcb_metric_pow(bl, n2c, s_r, s_i, 0.5, ltol, sh_r, sh_i) != 0
        || dcb_metric_pow(bl, n2c, t_r, t_i, -0.5, ltol, xs_r, xs_i) != 0) {
        gdft_arena_free(mk);
        return -3;
    }
    const double s_fac = sqrt(2.0) * c;
    for (int64_t k = 0; k < n22; k++) { xs_r[k] *= s_fac; xs_i[k] *= s_fac; }
    dcb_put_block((int)n2c, 0, 0, smh_r, smh_i, x4_r, x4_i);
    dcb_put_block((int)n2c, (int)n2c, (int)n2c, xs_r, xs_i, x4_r, x4_i);

    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, h4_r, h4_i, n4c, x4_r, x4_i, n4c, 0.0, t4_r, t4_i, n4c);
    dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, t4_r, t4_i, n4c, 0.0, fo_r, fo_i, n4c);
    if (dcb_zheev(bl, n4c, fo_r, fo_i, ev, t4_r, t4_i) != 0) { gdft_arena_free(mk); return -4; }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, t4_r, t4_i, n4c, 0.0, c4_r, c4_i, n4c);

    /* Extract positive-energy columns [n2c .. 2*n2c - 1] and solve C_L^T X^T = C_S^T. */
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            cl_r[q * n2c + p] = c4_r[p * n4c + (n2c + q)];
            cl_i[q * n2c + p] = c4_i[p * n4c + (n2c + q)];
            cs_r[q * n2c + p] = c4_r[(n2c + p) * n4c + (n2c + q)];
            cs_i[q * n2c + p] = c4_i[(n2c + p) * n4c + (n2c + q)];
        }
    }
    if (dcb_zgesv(bl, n2c, cl_r, cl_i, cs_r, cs_i, b_r, b_i) != 0) { gdft_arena_free(mk); return -5; }
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            xm_r[p * n2c + q] = b_r[q * n2c + p];
            xm_i[p * n2c + q] = b_i[q * n2c + p];
        }
    }

    /* S_tilde = S + (1/(2c^2)) X^H T X; A = S^{1/2} S_tilde^{-1} S^{1/2}; R = S^{-1/2} A^{1/2} S^{1/2}. */
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, t_r, t_i, n2c, xm_r, xm_i, n2c, 0.0, b_r, b_i, n2c);
    dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n2c, n2c, n2c, inv2c2, xm_r, xm_i, n2c, b_r, b_i, n2c, 0.0, a_r, a_i, n2c);
    for (int64_t k = 0; k < n22; k++) { a_r[k] += s_r[k]; a_i[k] += s_i[k]; }
    if (dcb_metric_pow(bl, n2c, a_r, a_i, -1.0, ltol, b_r, b_i) != 0) { gdft_arena_free(mk); return -6; }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, sh_r, sh_i, n2c, b_r, b_i, n2c, 0.0, a_r, a_i, n2c);
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, a_r, a_i, n2c, sh_r, sh_i, n2c, 0.0, b_r, b_i, n2c);
    if (dcb_metric_pow(bl, n2c, b_r, b_i, 0.5, ltol, a_r, a_i) != 0) { gdft_arena_free(mk); return -6; }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, smh_r, smh_i, n2c, a_r, a_i, n2c, 0.0, b_r, b_i, n2c);
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, b_r, b_i, n2c, sh_r, sh_i, n2c, 0.0, rm_r, rm_i, n2c);

    if (x_r) memcpy(x_r, xm_r, (size_t)n22 * sizeof(double));
    if (x_i) memcpy(x_i, xm_i, (size_t)n22 * sizeof(double));
    if (r_r) memcpy(r_r, rm_r, (size_t)n22 * sizeof(double));
    if (r_i) memcpy(r_i, rm_i, (size_t)n22 * sizeof(double));
    if (h_r && h_i) {
        for (int64_t k = 0; k < n22; k++) {
            a_r[k] = inv4c2 * w_r[k] - t_r[k];
            a_i[k] = inv4c2 * w_i[k] - t_i[k];
        }
        int prc = gdft_x2c_spinor_pce_transform(bl, n2c, xm_r, xm_i, rm_r, rm_i,
            v_r, v_i, t_r, t_i, t_r, t_i, a_r, a_i, h_r, h_i);
        if (prc != 0) { gdft_arena_free(mk); return prc; }
        for (int64_t p = 0; p < n2c; p++) {
            h_i[p * n2c + p] = 0.0;
            for (int64_t q = p + 1; q < n2c; q++) {
                const int64_t pq = p * n2c + q, qp = q * n2c + p;
                const double re = 0.5 * (h_r[pq] + h_r[qp]);
                const double im = 0.5 * (h_i[pq] - h_i[qp]);
                h_r[pq] = h_r[qp] = re;
                h_i[pq] = im;
                h_i[qp] = -im;
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_x2c_spinor_pce_transform(const void *blas_v, int64_t n2c,
    const double *x_r, const double *x_i, const double *r_r, const double *r_i,
    const double *oll_r, const double *oll_i, const double *ols_r, const double *ols_i,
    const double *osl_r, const double *osl_i, const double *oss_r, const double *oss_i,
    double *out_r, double *out_i) {
    GDFT_SPAN_STAGE(sp_pce2, "rel", "x2c_spinor_pce_transform");
    if (!blas_v || !x_r || !x_i || !r_r || !r_i || !out_r || !out_i || n2c <= 0)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas_v;
    const int64_t n22 = n2c * n2c;
    const gdft_mark mk = gdft_arena_mark();
    double *ar = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *ai = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tr = gdft_take((size_t)n22 * sizeof(double));
    double *ti = gdft_take((size_t)n22 * sizeof(double));
    if (!ar || !ai || !tr || !ti) { gdft_arena_free(mk); return -2; }

    if (oll_r && oll_i) {
        memcpy(ar, oll_r, (size_t)n22 * sizeof(double));
        memcpy(ai, oll_i, (size_t)n22 * sizeof(double));
    }
    if (ols_r && ols_i)
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, ols_r, ols_i, n2c, x_r, x_i, n2c, 1.0, ar, ai, n2c);
    if (osl_r && osl_i)
        dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n2c, n2c, n2c, 1.0, x_r, x_i, n2c, osl_r, osl_i, n2c, 1.0, ar, ai, n2c);
    if (oss_r && oss_i) {
        dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, oss_r, oss_i, n2c, x_r, x_i, n2c, 0.0, tr, ti, n2c);
        dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n2c, n2c, n2c, 1.0, x_r, x_i, n2c, tr, ti, n2c, 1.0, ar, ai, n2c);
    }
    dcb_zgemm(bl, DCB_OP_N, DCB_OP_N, n2c, n2c, n2c, 1.0, ar, ai, n2c, r_r, r_i, n2c, 0.0, tr, ti, n2c);
    dcb_zgemm(bl, DCB_OP_H, DCB_OP_N, n2c, n2c, n2c, 1.0, r_r, r_i, n2c, tr, ti, n2c, 0.0, out_r, out_i, n2c);
    gdft_arena_free(mk);
    return 0;
}
