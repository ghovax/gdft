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
#include <stdint.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _DCB_LIGHT_SPEED = 137.03599967994;
static const double _DCB_SCHWARZ_TOL = 1e-12;
static const double _DCB_QTABLE_TOL = 1e-12;
enum { _DCB_MAX_DIIS = 8, _DCB_DEFAULT_MAXIT = 80, _DCB_INC_REFRESH = 8,
       _DCB_REC_CHUNK = 4096, _DCB_DAT_CHUNK = 131072 };

typedef struct {
    uint16_t ish, jsh, ksh, lsh;
    int chunk_id;
    int off;
    int nnz;
} dcb_qrec;

typedef struct {
    dcb_qrec **r_chunks;
    int n_rchk;
    int r_cap;
    int64_t nq;
    double **d_chunks;
    uint32_t **i_chunks;
    int n_dchk;
    int d_cap;
    int d_cur_len;
} dcb_qslab;

typedef struct {
    dcb_qslab *slabs;
    int64_t *prefix;
    int nslab;
    int64_t nq;
    size_t bytes;
} dcb_qcache;

typedef int (*dcb_cgto_fn)(int bas_id, const int *bas);
typedef ptrdiff_t (*dcb_intor_fn)(double *out, int *dims, int *shls,
    int *atm, int natm, int *bas, int nbas, double *env, void *opt, double *cache);

enum { _DCB_OP_N = 0, _DCB_OP_T = 1, _DCB_OP_H = 2 };

/* Split Re/Im complex matrix multiplication: C = alpha * op(A) * op(B) + beta * C. */
static void dcb_zgemm(const gdft_blas *bl, int op_a, int op_b, int64_t m, int64_t n, int64_t k,
    double alpha, const double *ar, const double *ai, int64_t lda,
    const double *br, const double *bi, int64_t ldb,
    double beta, double *cr, double *ci, int64_t ldc) {
    const int ta = op_a == _DCB_OP_N ? NO_TRANS : TRANS;
    const int tb = op_b == _DCB_OP_N ? NO_TRANS : TRANS;
    const double sa = op_a == _DCB_OP_H ? -1.0 : 1.0;
    const double sb = op_b == _DCB_OP_H ? -1.0 : 1.0;
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, ar, lda, br, ldb, beta, cr, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, -alpha * sa * sb, ai, lda, bi, ldb, 1.0, cr, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha * sb, ar, lda, bi, ldb, beta, ci, ldc);
    bl->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha * sa, ai, lda, br, ldb, 1.0, ci, ldc);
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
    if (gdft_zheev(bl, n, sr, si, ev, vr, vi) != 0) {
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
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_H, n, n, n, 1.0, tr, ti, n, vr, vi, n, 0.0, xr, xi, n);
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

/* Query maximum libcint thread-local cache size (in doubles) for a 4-index spinor integral. */
static size_t dcb_cint_cache_len(dcb_intor_fn fn, int natm, int nbas, const int *atm,
    const int *bas, const double *env) {
    size_t mx = 4096;
    if (!fn)
        return mx;
    for (int s = 0; s < nbas; s++) {
        int shls[4] = { s, s, s, s };
        const ptrdiff_t need = fn(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, NULL);
        if (need > 0 && (size_t)need > mx)
            mx = (size_t)need;
    }
    return mx;
}

/* Compute Schwarz upper bounds sqrt(max |(ij|ij)|) for LLLL/SSSS or sqrt(max |(ij|ji)|) for LSSL. */
static void dcb_schwarz_pair(dcb_intor_fn fn, int is_lssl, int natm, int nbas, const int *atm,
    const int *bas, const double *env, const int *sh_dim, int maxd, int nth,
    double *tl_buf, double *tl_cache, size_t cache_len, double *q_mat) {
    (void)nth;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    if (!fn || !tl_buf) {
        for (int i = 0; i < nbas * nbas; i++)
            q_mat[i] = 1.0;
        return;
    }
    if (!is_lssl) {
        const int npair = nbas * (nbas + 1) / 2;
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
            double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;
            int i = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)ij) - 1.0));
            while (i * (i + 1) / 2 > ij) i--;
            while ((i + 1) * (i + 2) / 2 <= ij) i++;
            const int j = ij - i * (i + 1) / 2;
            const int di = sh_dim[i], dj = sh_dim[j];
            int shls[4] = { i, j, i, j };
            double mx = 0.0;
            if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache)) {
                const int64_t nval = (int64_t)di * dj * di * dj;
                for (int64_t t = 0; t < nval; t++) {
                    const double re = buf[2 * t], im = buf[2 * t + 1];
                    const double v = re * re + im * im;
                    if (v > mx)
                        mx = v;
                }
            }
            const double q = sqrt(sqrt(mx));
            q_mat[i * nbas + j] = q;
            q_mat[j * nbas + i] = q;
        }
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
        double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;
        const int i = ij / nbas, j = ij % nbas;
        const int di = sh_dim[i], dj = sh_dim[j];
        int shls[4] = { i, j, j, i };
        double mx = 0.0;
        if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache)) {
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
static void dcb_kramers_init(int nbas, const int *bas, const int *sh_off, const int *sh_dim,
    int *kbar, int *sh_ang) {
    for (int i = 0; i < nbas; i++) {
        const int l = bas[i * 8 + 1];
        const int nctr = bas[i * 8 + 3] > 0 ? bas[i * 8 + 3] : 1;
        const int kap = bas[i * 8 + 4];
        const int d = sh_dim[i], oi = sh_off[i], unit = d / nctr;
        sh_ang[i] = l;
        for (int c = 0; c < nctr; c++) {
            const int base = oi + c * unit;
            if (kap != 0 || l == 0) {
                for (int p = 0; p < unit; p++)
                    kbar[base + p] = base + (unit - 1 - p);
            } else {
                const int d1 = 2 * l;
                for (int p = 0; p < d1; p++)
                    kbar[base + p] = base + (d1 - 1 - p);
                for (int p = d1; p < unit; p++)
                    kbar[base + p] = base + (unit + d1 - 1 - p);
            }
        }
    }
}

static void dcb_qcache_free(dcb_qcache *qc) {
    if (!qc) return;
    if (qc->slabs) {
        for (int t = 0; t < qc->nslab; t++) {
            dcb_qslab *sl = &qc->slabs[t];
            for (int c = 0; c < sl->n_rchk; c++) free(sl->r_chunks[c]);
            free(sl->r_chunks);
            for (int c = 0; c < sl->n_dchk; c++) {
                free(sl->d_chunks[c]);
                free(sl->i_chunks[c]);
            }
            free(sl->d_chunks);
            free(sl->i_chunks);
        }
        free(qc->slabs);
    }
    free(qc->prefix);
    memset(qc, 0, sizeof(*qc));
}

static inline int dcb_qslab_push_nz(dcb_qslab *sl, int ish, int jsh, int ksh, int lsh,
    int oi, int di, int dj, int dk, int dl, const int *kbar, int kramers_half,
    const double *restrict buf, double thr_sq) {
    int nnz = 0;
    for (int s = 0; s < dl; s++) {
        for (int r = 0; r < dk; r++) {
            const int64_t sr = (int64_t)(s * dk + r) * dj;
            for (int q = 0; q < dj; q++) {
                const int64_t base = (sr + q) * di;
                for (int p = 0; p < di; p++) {
                    if (kramers_half && kbar[oi + p] < oi + p) continue;
                    const double vr = buf[2 * (base + p)], vi = buf[2 * (base + p) + 1];
                    if (vr * vr + vi * vi >= thr_sq) nnz++;
                }
            }
        }
    }
    if (nnz == 0)
        return 0;
    const int r_ci = (int)(sl->nq / _DCB_REC_CHUNK);
    const int r_lo = (int)(sl->nq % _DCB_REC_CHUNK);
    if (r_ci >= sl->n_rchk) {
        if (sl->n_rchk == sl->r_cap) {
            const int ncap = sl->r_cap ? sl->r_cap * 2 : 16;
            dcb_qrec **nr = (dcb_qrec **)realloc(sl->r_chunks, (size_t)ncap * sizeof(dcb_qrec *));
            if (!nr) return -1;
            sl->r_chunks = nr;
            sl->r_cap = ncap;
        }
        dcb_qrec *chk = (dcb_qrec *)malloc((size_t)_DCB_REC_CHUNK * sizeof(dcb_qrec));
        if (!chk) return -1;
        sl->r_chunks[sl->n_rchk++] = chk;
    }
    if (sl->n_dchk == 0 || sl->d_cur_len + nnz > _DCB_DAT_CHUNK) {
        if (sl->n_dchk == sl->d_cap) {
            const int ncap = sl->d_cap ? sl->d_cap * 2 : 16;
            double **nd = (double **)realloc(sl->d_chunks, (size_t)ncap * sizeof(double *));
            if (!nd) return -1;
            sl->d_chunks = nd;
            uint32_t **ni = (uint32_t **)realloc(sl->i_chunks, (size_t)ncap * sizeof(uint32_t *));
            if (!ni) return -1;
            sl->i_chunks = ni;
            sl->d_cap = ncap;
        }
        const int64_t alloc_len = (nnz > _DCB_DAT_CHUNK) ? nnz : _DCB_DAT_CHUNK;
        double *dchk = (double *)malloc((size_t)(2 * alloc_len) * sizeof(double));
        uint32_t *ichk = (uint32_t *)malloc((size_t)alloc_len * sizeof(uint32_t));
        if (!dchk || !ichk) {
            free(dchk);
            free(ichk);
            return -1;
        }
        sl->d_chunks[sl->n_dchk] = dchk;
        sl->i_chunks[sl->n_dchk] = ichk;
        sl->n_dchk++;
        sl->d_cur_len = 0;
    }
    const int d_ci = sl->n_dchk - 1;
    const int d_lo = sl->d_cur_len;
    double *restrict dst_v = sl->d_chunks[d_ci] + 2 * (int64_t)d_lo;
    uint32_t *restrict dst_i = sl->i_chunks[d_ci] + d_lo;
    int m = 0;
    for (int s = 0; s < dl; s++) {
        for (int r = 0; r < dk; r++) {
            const int64_t sr = (int64_t)(s * dk + r) * dj;
            const uint32_t rs_bits = ((uint32_t)r << 8) | (uint32_t)s;
            for (int q = 0; q < dj; q++) {
                const int64_t base = (sr + q) * di;
                const uint32_t qrs_bits = ((uint32_t)q << 16) | rs_bits;
                for (int p = 0; p < di; p++) {
                    if (kramers_half && kbar[oi + p] < oi + p) continue;
                    const double vr = buf[2 * (base + p)], vi = buf[2 * (base + p) + 1];
                    if (vr * vr + vi * vi >= thr_sq) {
                        dst_i[m] = ((uint32_t)p << 24) | qrs_bits;
                        dst_v[2 * m] = vr;
                        dst_v[2 * m + 1] = vi;
                        m++;
                    }
                }
            }
        }
    }
    sl->d_cur_len += nnz;
    dcb_qrec *rec = &sl->r_chunks[r_ci][r_lo];
    rec->ish = (uint16_t)ish;
    rec->jsh = (uint16_t)jsh;
    rec->ksh = (uint16_t)ksh;
    rec->lsh = (uint16_t)lsh;
    rec->chunk_id = d_ci;
    rec->off = d_lo;
    rec->nnz = nnz;
    sl->nq++;
    return 0;
}

static void dcb_qslabs_destroy(dcb_qslab *slabs, int nth) {
    if (!slabs) return;
    for (int t = 0; t < nth; t++) {
        for (int c = 0; c < slabs[t].n_rchk; c++) free(slabs[t].r_chunks[c]);
        free(slabs[t].r_chunks);
        for (int c = 0; c < slabs[t].n_dchk; c++) {
            free(slabs[t].d_chunks[c]);
            free(slabs[t].i_chunks[c]);
        }
        free(slabs[t].d_chunks);
        free(slabs[t].i_chunks);
    }
    free(slabs);
}

static int dcb_qcache_finalize(dcb_qcache *qc, dcb_qslab *slabs, int nth) {
    int64_t *prefix = (int64_t *)malloc((size_t)(nth + 1) * sizeof(int64_t));
    if (!prefix) {
        dcb_qslabs_destroy(slabs, nth);
        return -4;
    }
    prefix[0] = 0;
    size_t bytes = 0;
    for (int t = 0; t < nth; t++) {
        prefix[t + 1] = prefix[t] + slabs[t].nq;
        bytes += (size_t)slabs[t].n_rchk * _DCB_REC_CHUNK * sizeof(dcb_qrec);
        bytes += (size_t)slabs[t].n_dchk * _DCB_DAT_CHUNK * (2 * sizeof(double) + sizeof(uint32_t));
    }
    qc->slabs = slabs;
    qc->prefix = prefix;
    qc->nslab = nth;
    qc->nq = prefix[nth];
    qc->bytes = bytes;
    return 0;
}

static inline void dcb_qcache_loc(const dcb_qcache *qc, int64_t q, const dcb_qrec **rec_out,
    const double **dat_out, const uint32_t **idx_out) {
    int s = 0;
    while (s + 1 < qc->nslab && q >= qc->prefix[s + 1]) s++;
    const int64_t loc = q - qc->prefix[s];
    const dcb_qslab *sl = &qc->slabs[s];
    const dcb_qrec *rc = &sl->r_chunks[loc / _DCB_REC_CHUNK][loc % _DCB_REC_CHUNK];
    *rec_out = rc;
    *dat_out = sl->d_chunks[rc->chunk_id] + 2 * (int64_t)rc->off;
    *idx_out = sl->i_chunks[rc->chunk_id] + rc->off;
}

/* Build a compact sparse non-zero shell-quartet table for symmetric spinor 2e integrals (LLLL or SSSS). */
static int dcb_qcache_build_sym2(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, const int *kbar, int maxd, double scale, const double *q_mat,
    int nth, double *tl_buf, double *tl_cache, size_t cache_len, dcb_qcache *qc) {
    GDFT_SPAN_STAGE(sp_qb, "rel", "dcb_qbuild_sym2");
    memset(qc, 0, sizeof(*qc));
    if (!fn || scale == 0.0)
        return 0;
    const double q_thr = _DCB_QTABLE_TOL / fabs(scale);
    const double v_thr_sq = q_thr * q_thr;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const int npair = nbas * (nbas + 1) / 2;
    dcb_qslab *slabs = (dcb_qslab *)calloc((size_t)nth, sizeof(dcb_qslab));
    if (!slabs) return -4;
    int err = 0;

#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(|:err)
    for (int ij = 0; ij < npair; ij++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int jsh = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)ij) - 1.0));
        while (jsh * (jsh + 1) / 2 > ij) jsh--;
        while ((jsh + 1) * (jsh + 2) / 2 <= ij) jsh++;
        const int ish = ij - jsh * (jsh + 1) / 2;
        const double qij = q_mat[ish * nbas + jsh];
        if (qij == 0.0) continue;
        const int di = sh_dim[ish], dj = sh_dim[jsh];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;
        dcb_qslab *sl = &slabs[tid];
        for (int ksh = ish; ksh < nbas; ksh++) {
            const int dk = sh_dim[ksh];
            for (int lsh = 0; lsh < nbas; lsh++) {
                if (!dcb_tup_le(ish, jsh, ksh, lsh, ksh, lsh, ish, jsh)
                    || !dcb_tup_le(ish, jsh, ksh, lsh, jsh, ish, lsh, ksh)
                    || !dcb_tup_le(ish, jsh, ksh, lsh, lsh, ksh, jsh, ish))
                    continue;
                if (qij * q_mat[ksh * nbas + lsh] < q_thr) continue;
                int shls[4] = { ish, jsh, ksh, lsh };
                if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache))
                    continue;
                if (dcb_qslab_push_nz(sl, ish, jsh, ksh, lsh, sh_off[ish], di, dj, dk, sh_dim[lsh], kbar, 1, buf, v_thr_sq) != 0)
                    err = 1;
            }
        }
    }
    if (err) {
        dcb_qslabs_destroy(slabs, nth);
        return -4;
    }
    return dcb_qcache_finalize(qc, slabs, nth);
}

/* Build a compact sparse non-zero shell-quartet table for SSLL. */
static int dcb_qcache_build_ssll(dcb_intor_fn fn, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, const int *kbar, int maxd, double c1_sq, const double *q_ll, const double *q_ss,
    int nth, double *tl_buf, double *tl_cache, size_t cache_len, dcb_qcache *qc) {
    GDFT_SPAN_STAGE(sp_qb, "rel", "dcb_qbuild_ssll");
    memset(qc, 0, sizeof(*qc));
    if (!fn || c1_sq == 0.0)
        return 0;
    const double q_thr = _DCB_QTABLE_TOL / fabs(c1_sq);
    const double v_thr_sq = q_thr * q_thr;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const int npair = nbas * (nbas + 1) / 2;
    dcb_qslab *slabs = (dcb_qslab *)calloc((size_t)nth, sizeof(dcb_qslab));
    if (!slabs) return -4;
    int err = 0;

#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(|:err)
    for (int ij = 0; ij < npair; ij++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int jsh = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)ij) - 1.0));
        while (jsh * (jsh + 1) / 2 > ij) jsh--;
        while ((jsh + 1) * (jsh + 2) / 2 <= ij) jsh++;
        const int ish = ij - jsh * (jsh + 1) / 2;
        const double qss = q_ss[ish * nbas + jsh];
        if (qss == 0.0) continue;
        const int di = sh_dim[ish], dj = sh_dim[jsh];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;
        dcb_qslab *sl = &slabs[tid];
        for (int ksh = 0; ksh < nbas; ksh++) {
            const int dk = sh_dim[ksh];
            for (int lsh = ksh; lsh < nbas; lsh++) {
                if (qss * q_ll[ksh * nbas + lsh] < q_thr) continue;
                int shls[4] = { ish, jsh, ksh, lsh };
                if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache))
                    continue;
                if (dcb_qslab_push_nz(sl, ish, jsh, ksh, lsh, sh_off[ish], di, dj, dk, sh_dim[lsh], kbar, 1, buf, v_thr_sq) != 0)
                    err = 1;
            }
        }
    }
    if (err) {
        dcb_qslabs_destroy(slabs, nth);
        return -4;
    }
    return dcb_qcache_finalize(qc, slabs, nth);
}

/* Build a compact sparse non-zero shell-quartet table for Gaunt/Breit (LSLS or LSSL). */
static int dcb_qcache_build_gb(dcb_intor_fn fn, int is_lssl, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_dim, int maxd, double pref, const double *q_ls,
    int nth, double *tl_buf, double *tl_cache, size_t cache_len, dcb_qcache *qc) {
    GDFT_SPAN_STAGE(sp_qb, "rel", "dcb_qbuild_gb");
    memset(qc, 0, sizeof(*qc));
    if (!fn || pref == 0.0)
        return 0;
    const double q_thr = _DCB_QTABLE_TOL / fabs(pref);
    const double v_thr_sq = q_thr * q_thr;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const int npair = nbas * nbas;
    dcb_qslab *slabs = (dcb_qslab *)calloc((size_t)nth, sizeof(dcb_qslab));
    if (!slabs) return -4;
    int err = 0;

#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(|:err)
    for (int ij = 0; ij < npair; ij++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const int ish = ij / nbas, jsh = ij % nbas;
        const double qij = q_ls[ish * nbas + jsh];
        if (qij == 0.0) continue;
        const int di = sh_dim[ish], dj = sh_dim[jsh];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;
        dcb_qslab *sl = &slabs[tid];
        for (int p2 = ij; p2 < npair; p2++) {
            const int ksh = is_lssl ? (p2 % nbas) : (p2 / nbas);
            const int lsh = is_lssl ? (p2 / nbas) : (p2 % nbas);
            const double q2 = is_lssl ? q_ls[lsh * nbas + ksh] : q_ls[ksh * nbas + lsh];
            if (qij * q2 < q_thr) continue;
            int shls[4] = { ish, jsh, ksh, lsh };
            if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, NULL, cache))
                continue;
            if (dcb_qslab_push_nz(sl, ish, jsh, ksh, lsh, 0, di, dj, sh_dim[ksh], sh_dim[lsh], NULL, 0, buf, v_thr_sq) != 0)
                err = 1;
        }
    }
    if (err) {
        dcb_qslabs_destroy(slabs, nth);
        return -4;
    }
    return dcb_qcache_finalize(qc, slabs, nth);
}

static inline void dcb_acc_sym2_one(int n2c, int64_t ip, int64_t jq, int64_t kr, int64_t ls,
    int has_swap, double vr, double vi,
    const double *restrict dr, const double *restrict di_m,
    double *restrict tjr, double *restrict tji, double *restrict tkr, double *restrict tki) {
    const int64_t kl = kr * n2c + ls, ji = jq * n2c + ip;
    const int64_t il = ip * n2c + ls, jk = jq * n2c + kr;
    tjr[kl] += vr * dr[ji] - vi * di_m[ji];
    tji[kl] += vr * di_m[ji] + vi * dr[ji];
    tkr[il] += vr * dr[jk] - vi * di_m[jk];
    tki[il] += vr * di_m[jk] + vi * dr[jk];
    if (has_swap) {
        const int64_t ij = ip * n2c + jq, lk = ls * n2c + kr;
        const int64_t kj = kr * n2c + jq, li = ls * n2c + ip;
        tjr[ij] += vr * dr[lk] - vi * di_m[lk];
        tji[ij] += vr * di_m[lk] + vi * dr[lk];
        tkr[kj] += vr * dr[li] - vi * di_m[li];
        tki[kj] += vr * di_m[li] + vi * dr[li];
    }
}

static inline void dcb_contract_sym2_block(int n2c, int oi, int oj, int ok, int ol,
    int has_swap, int ang_ijkl, double w, int nnz, const double *restrict val, const uint32_t *restrict idx,
    const int *restrict kbar, const double *restrict dr, const double *restrict di_m,
    double *restrict tjr, double *restrict tji, double *restrict tkr, double *restrict tki) {
    for (int m = 0; m < nnz; m++) {
        const uint32_t pk = idx[m];
        const int p = (int)(pk >> 24), q = (int)((pk >> 16) & 0xFFu);
        const int r = (int)((pk >> 8) & 0xFFu), s = (int)(pk & 0xFFu);
        const int64_t ip = oi + p, jq = oj + q, kr = ok + r, ls = ol + s;
        const double vr = w * val[2 * m], vi = w * val[2 * m + 1];
        dcb_acc_sym2_one(n2c, ip, jq, kr, ls, has_swap, vr, vi, dr, di_m, tjr, tji, tkr, tki);
        const double sgn = ((ang_ijkl + p + q + r + s) & 1) ? -1.0 : 1.0;
        dcb_acc_sym2_one(n2c, kbar[ip], kbar[jq], kbar[kr], kbar[ls], has_swap,
            sgn * vr, -sgn * vi, dr, di_m, tjr, tji, tkr, tki);
    }
}

/* Contract symmetric 2-electron integral (LLLL or SSSS) from Kramers-reduced sparse quartet table. */
static void dcb_jk_sym2(int nbas, const int *sh_off, const int *sh_dim, const int *kbar, const int *sh_ang, int n2c, double scale,
    const double *q_mat, const double *dmax, const double *dr, const double *di_m,
    int nth, double *tl_acc, const dcb_qcache *qc,
    double *jr, double *ji, double *kr, double *ki) {
    (void)sh_dim;
    if (!qc || !qc->slabs || qc->nq <= 0 || scale == 0.0)
        return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(scale);
    memset(tl_acc, 0, (size_t)nth * 4 * (size_t)n22 * sizeof(double));

#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
    for (int64_t q = 0; q < qc->nq; q++) {
        const dcb_qrec *rc = NULL;
        const double *dat = NULL;
        const uint32_t *idx = NULL;
        dcb_qcache_loc(qc, q, &rc, &dat, &idx);
        const int ish = rc->ish, jsh = rc->jsh, ksh = rc->ksh, lsh = rc->lsh;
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
        dcb_contract_sym2_block(n2c, sh_off[ish], sh_off[jsh], sh_off[ksh], sh_off[lsh],
            has_swap, sh_ang[ish] + sh_ang[jsh] + sh_ang[ksh] + sh_ang[lsh], w, rc->nnz, dat, idx, kbar, dr, di_m,
            acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22);
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 4 * (size_t)n22;
        dcb_add_herm(n2c, acc + 0 * n22, acc + 1 * n22, jr, ji);
        dcb_add_herm(n2c, acc + 2 * n22, acc + 3 * n22, kr, ki);
    }
}

static inline void dcb_acc_ssll_one(int n2c, int64_t ip, int64_t jq, int64_t kr, int64_t ls,
    int conj_dist, double c1_sq, double wj, double br, double bi,
    const double *restrict d_ll_r, const double *restrict d_ll_i,
    const double *restrict d_ss_r, const double *restrict d_ss_i,
    const double *restrict d_sl_r, const double *restrict d_sl_i,
    double *restrict tjlr, double *restrict tjli,
    double *restrict tjsr, double *restrict tjsi,
    double *restrict tksr, double *restrict tksi) {
    const double vr_j = wj * br, vi_j = wj * bi;
    const double vr = c1_sq * br, vi = c1_sq * bi;
    const int64_t ij = ip * n2c + jq, ji = jq * n2c + ip;
    const int64_t kl = kr * n2c + ls, lk = ls * n2c + kr;
    const int64_t il = ip * n2c + ls, jk = jq * n2c + kr;
    tjsr[ij] += vr_j * d_ll_r[lk] - vi_j * d_ll_i[lk];
    tjsi[ij] += vr_j * d_ll_i[lk] + vi_j * d_ll_r[lk];
    tjlr[kl] += vr_j * d_ss_r[ji] - vi_j * d_ss_i[ji];
    tjli[kl] += vr_j * d_ss_i[ji] + vi_j * d_ss_r[ji];
    tksr[il] += vr * d_sl_r[jk] - vi * d_sl_i[jk];
    tksi[il] += vr * d_sl_i[jk] + vi * d_sl_r[jk];
    if (conj_dist) {
        tksr[jk] += vr * d_sl_r[il] + vi * d_sl_i[il];
        tksi[jk] += vr * d_sl_i[il] - vi * d_sl_r[il];
    }
}

static inline void dcb_contract_ssll_block(int n2c, int oi, int oj, int ok, int ol,
    int conj_dist, int has_ket_swap, int ang_ij, int ang_kl, double c1_sq, double wj, int nnz,
    const double *restrict val, const uint32_t *restrict idx, const int *restrict kbar,
    const double *restrict d_ll_r, const double *restrict d_ll_i,
    const double *restrict d_ss_r, const double *restrict d_ss_i,
    const double *restrict d_sl_r, const double *restrict d_sl_i,
    double *restrict tjlr, double *restrict tjli,
    double *restrict tjsr, double *restrict tjsi,
    double *restrict tksr, double *restrict tksi) {
    for (int m = 0; m < nnz; m++) {
        const uint32_t pk = idx[m];
        const int p = (int)(pk >> 24), q = (int)((pk >> 16) & 0xFFu);
        const int r = (int)((pk >> 8) & 0xFFu), s = (int)(pk & 0xFFu);
        const int64_t ip = oi + p, jq = oj + q, kr = ok + r, ls = ol + s;
        const int64_t ipb = kbar[ip], jqb = kbar[jq], krb = kbar[kr], lsb = kbar[ls];
        const double br = val[2 * m], bi = val[2 * m + 1];
        const double sgn4 = ((ang_ij + ang_kl + p + q + r + s) & 1) ? -1.0 : 1.0;
        dcb_acc_ssll_one(n2c, ip, jq, kr, ls, conj_dist, c1_sq, wj, br, bi,
            d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i, tjlr, tjli, tjsr, tjsi, tksr, tksi);
        dcb_acc_ssll_one(n2c, ipb, jqb, krb, lsb, conj_dist, c1_sq, wj, sgn4 * br, -sgn4 * bi,
            d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i, tjlr, tjli, tjsr, tjsi, tksr, tksi);
        if (has_ket_swap) {
            const double sk = ((ang_kl + r + s) & 1) ? -1.0 : 1.0;
            dcb_acc_ssll_one(n2c, ip, jq, lsb, krb, conj_dist, c1_sq, wj, sk * br, sk * bi,
                d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i, tjlr, tjli, tjsr, tjsi, tksr, tksi);
            dcb_acc_ssll_one(n2c, ipb, jqb, ls, kr, conj_dist, c1_sq, wj, sk * sgn4 * br, -sk * sgn4 * bi,
                d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i, tjlr, tjli, tjsr, tjsi, tksr, tksi);
        }
    }
}

/* Contract (SS|LL) int2e_spsp1_spinor from 4x Kramers-reduced sparse quartet table. */
static void dcb_jk_ssll(int nbas, const int *sh_off, const int *sh_dim, const int *kbar, const int *sh_ang,
    int n2c, double c1_sq, const double *q_ll, const double *q_ss, const double *dmax_ll, const double *dmax_ss,
    const double *dmax_sl, const double *d_ll_r, const double *d_ll_i,
    const double *d_ss_r, const double *d_ss_i, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_acc, const dcb_qcache *qc,
    double *j_ll_r, double *j_ll_i, double *j_ss_r, double *j_ss_i,
    double *k_sl_r, double *k_sl_i, double *k_ls_r, double *k_ls_i) {
    (void)sh_dim;
    if (!qc || !qc->slabs || qc->nq <= 0 || c1_sq == 0.0)
        return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(c1_sq);
    memset(tl_acc, 0, (size_t)nth * 6 * (size_t)n22 * sizeof(double));

#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
    for (int64_t q = 0; q < qc->nq; q++) {
        const dcb_qrec *rc = NULL;
        const double *dat = NULL;
        const uint32_t *idx = NULL;
        dcb_qcache_loc(qc, q, &rc, &dat, &idx);
        const int ish = rc->ish, jsh = rc->jsh, ksh = rc->ksh, lsh = rc->lsh;
        const int has_ket_swap = (ish < jsh && ksh < lsh);
        const double qss = q_ss[ish * nbas + jsh];
        const double qll = q_ll[ksh * nbas + lsh];
        double dm = dmax_ss[ish * nbas + jsh];
        const double d1 = dmax_ll[ksh * nbas + lsh];
        const double d2 = dmax_sl[jsh * nbas + ksh];
        const double d3 = dmax_sl[ish * nbas + lsh];
        if (d1 > dm) dm = d1;
        if (d2 > dm) dm = d2;
        if (d3 > dm) dm = d3;
        if (has_ket_swap) {
            const double d4 = dmax_sl[jsh * nbas + lsh];
            const double d5 = dmax_sl[ish * nbas + ksh];
            if (d4 > dm) dm = d4;
            if (d5 > dm) dm = d5;
        }
        if (qss * qll * dm < q_thr) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *acc = tl_acc + (size_t)tid * 6 * (size_t)n22;
        const int conj_dist = (ish != jsh || ksh != lsh);
        const double wj = (ish == jsh && ksh == lsh) ? 0.5 * c1_sq : c1_sq;
        dcb_contract_ssll_block(n2c, sh_off[ish], sh_off[jsh], sh_off[ksh], sh_off[lsh],
            conj_dist, has_ket_swap, sh_ang[ish] + sh_ang[jsh], sh_ang[ksh] + sh_ang[lsh], c1_sq, wj, rc->nnz, dat, idx, kbar,
            d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i,
            acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22, acc + 4 * n22, acc + 5 * n22);
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 6 * (size_t)n22;
        dcb_add_herm(n2c, acc + 0 * n22, acc + 1 * n22, j_ll_r, j_ll_i);
        dcb_add_herm(n2c, acc + 2 * n22, acc + 3 * n22, j_ss_r, j_ss_i);
        for (int64_t k = 0; k < n22; k++) {
            k_sl_r[k] += acc[4 * n22 + k];
            k_sl_i[k] += acc[5 * n22 + k];
        }
    }
    for (int64_t p = 0; p < n2c; p++) {
        for (int64_t q = 0; q < n2c; q++) {
            k_ls_r[p * n2c + q] += k_sl_r[q * n2c + p];
            k_ls_i[p * n2c + q] -= k_sl_i[q * n2c + p];
        }
    }
}

static inline void dcb_contract_gb_lsls_block(int n2c, int oi, int oj, int ok, int ol,
    int sym_swap, double pref, int nnz, const double *restrict val, const uint32_t *restrict idx,
    const double *restrict d_sl_r, const double *restrict d_sl_i,
    double *restrict ljr, double *restrict lji, double *restrict lkr, double *restrict lki) {
    if (sym_swap) {
        for (int m = 0; m < nnz; m++) {
            const uint32_t pk = idx[m];
            const int64_t ip = oi + (int)(pk >> 24);
            const int64_t jq = oj + (int)((pk >> 16) & 0xFFu);
            const int64_t kr = ok + (int)((pk >> 8) & 0xFFu);
            const int64_t ls = ol + (int)(pk & 0xFFu);
            const double vr = pref * val[2 * m], vi = pref * val[2 * m + 1];
            const int64_t ij = ip * n2c + jq, ji = jq * n2c + ip;
            const int64_t kl = kr * n2c + ls, lk = ls * n2c + kr;
            const int64_t il = ip * n2c + ls, jk = jq * n2c + kr;
            const int64_t kj = kr * n2c + jq, li = ls * n2c + ip;
            ljr[ij] += vr * d_sl_r[lk] - vi * d_sl_i[lk];
            lji[ij] += vr * d_sl_i[lk] + vi * d_sl_r[lk];
            lkr[il] += vr * d_sl_r[jk] - vi * d_sl_i[jk];
            lki[il] += vr * d_sl_i[jk] + vi * d_sl_r[jk];
            ljr[kl] += vr * d_sl_r[ji] - vi * d_sl_i[ji];
            lji[kl] += vr * d_sl_i[ji] + vi * d_sl_r[ji];
            lkr[kj] += vr * d_sl_r[li] - vi * d_sl_i[li];
            lki[kj] += vr * d_sl_i[li] + vi * d_sl_r[li];
        }
    } else {
        for (int m = 0; m < nnz; m++) {
            const uint32_t pk = idx[m];
            const int64_t ip = oi + (int)(pk >> 24);
            const int64_t jq = oj + (int)((pk >> 16) & 0xFFu);
            const int64_t kr = ok + (int)((pk >> 8) & 0xFFu);
            const int64_t ls = ol + (int)(pk & 0xFFu);
            const double vr = pref * val[2 * m], vi = pref * val[2 * m + 1];
            const int64_t ij = ip * n2c + jq, lk = ls * n2c + kr;
            const int64_t il = ip * n2c + ls, jk = jq * n2c + kr;
            ljr[ij] += vr * d_sl_r[lk] - vi * d_sl_i[lk];
            lji[ij] += vr * d_sl_i[lk] + vi * d_sl_r[lk];
            lkr[il] += vr * d_sl_r[jk] - vi * d_sl_i[jk];
            lki[il] += vr * d_sl_i[jk] + vi * d_sl_r[jk];
        }
    }
}

static void dcb_jk_gb_lsls(int nbas, const int *sh_off, const int *sh_dim, int n2c, double pref,
    const double *q_ls, const double *dmax_sl, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_acc, const dcb_qcache *qc,
    double *tj_r, double *tj_i, double *tk_r, double *tk_i) {
    (void)sh_dim;
    if (!qc || !qc->slabs || qc->nq <= 0 || pref == 0.0)
        return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(pref);
    memset(tl_acc, 0, (size_t)nth * 4 * (size_t)n22 * sizeof(double));

#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
    for (int64_t q = 0; q < qc->nq; q++) {
        const dcb_qrec *rc = NULL;
        const double *dat = NULL;
        const uint32_t *idx = NULL;
        dcb_qcache_loc(qc, q, &rc, &dat, &idx);
        const int ish = rc->ish, jsh = rc->jsh, ksh = rc->ksh, lsh = rc->lsh;
        const double qij = q_ls[ish * nbas + jsh];
        const double qkl = q_ls[ksh * nbas + lsh];
        double dm = dmax_sl[jsh * nbas + ish];
        const double d1 = dmax_sl[lsh * nbas + ksh];
        const double d2 = dmax_sl[jsh * nbas + ksh];
        const double d3 = dmax_sl[lsh * nbas + ish];
        if (d1 > dm) dm = d1;
        if (d2 > dm) dm = d2;
        if (d3 > dm) dm = d3;
        if (qij * qkl * dm < q_thr) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *acc = tl_acc + (size_t)tid * 4 * (size_t)n22;
        const int sym_swap = (ish != ksh || jsh != lsh);
        dcb_contract_gb_lsls_block(n2c, sh_off[ish], sh_off[jsh], sh_off[ksh], sh_off[lsh],
            sym_swap, pref, rc->nnz, dat, idx, d_sl_r, d_sl_i,
            acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22);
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

static inline void dcb_contract_gb_lssl_block(int n2c, int oi, int oj, int ok, int ol,
    int sym_conj, double pref, double wk, int nnz, const double *restrict val, const uint32_t *restrict idx,
    const double *restrict d_ll_r, const double *restrict d_ll_i,
    const double *restrict d_ss_r, const double *restrict d_ss_i,
    const double *restrict d_ls_r, const double *restrict d_ls_i,
    double *restrict ljr, double *restrict lji,
    double *restrict kllr, double *restrict klli,
    double *restrict kssr, double *restrict kssi) {
    if (sym_conj) {
        for (int m = 0; m < nnz; m++) {
            const uint32_t pk = idx[m];
            const int64_t ip = oi + (int)(pk >> 24);
            const int64_t jq = oj + (int)((pk >> 16) & 0xFFu);
            const int64_t kr = ok + (int)((pk >> 8) & 0xFFu);
            const int64_t ls = ol + (int)(pk & 0xFFu);
            const double br = val[2 * m], bi = val[2 * m + 1];
            const double vr = pref * br, vi = pref * bi;
            const double vkr = wk * br, vki = wk * bi;
            const int64_t ij = ip * n2c + jq, lk = ls * n2c + kr;
            const int64_t il = ip * n2c + ls, li = ls * n2c + ip;
            const int64_t jk = jq * n2c + kr, kj = kr * n2c + jq;
            ljr[ij] += vr * d_ls_r[lk] - vi * d_ls_i[lk];
            lji[ij] += vr * d_ls_i[lk] + vi * d_ls_r[lk];
            ljr[lk] += vr * d_ls_r[ij] + vi * d_ls_i[ij];
            lji[lk] += vr * d_ls_i[ij] - vi * d_ls_r[ij];
            kllr[il] += vkr * d_ss_r[jk] - vki * d_ss_i[jk];
            klli[il] += vkr * d_ss_i[jk] + vki * d_ss_r[jk];
            kssr[kj] += vkr * d_ll_r[li] - vki * d_ll_i[li];
            kssi[kj] += vkr * d_ll_i[li] + vki * d_ll_r[li];
        }
    } else {
        for (int m = 0; m < nnz; m++) {
            const uint32_t pk = idx[m];
            const int64_t ip = oi + (int)(pk >> 24);
            const int64_t jq = oj + (int)((pk >> 16) & 0xFFu);
            const int64_t kr = ok + (int)((pk >> 8) & 0xFFu);
            const int64_t ls = ol + (int)(pk & 0xFFu);
            const double br = val[2 * m], bi = val[2 * m + 1];
            const double vr = pref * br, vi = pref * bi;
            const double vkr = wk * br, vki = wk * bi;
            const int64_t ij = ip * n2c + jq, lk = ls * n2c + kr;
            const int64_t il = ip * n2c + ls, li = ls * n2c + ip;
            const int64_t jk = jq * n2c + kr, kj = kr * n2c + jq;
            ljr[ij] += vr * d_ls_r[lk] - vi * d_ls_i[lk];
            lji[ij] += vr * d_ls_i[lk] + vi * d_ls_r[lk];
            kllr[il] += vkr * d_ss_r[jk] - vki * d_ss_i[jk];
            klli[il] += vkr * d_ss_i[jk] + vki * d_ss_r[jk];
            kssr[kj] += vkr * d_ll_r[li] - vki * d_ll_i[li];
            kssi[kj] += vkr * d_ll_i[li] + vki * d_ll_r[li];
        }
    }
}

static void dcb_jk_gb_lssl(int nbas, const int *sh_off, const int *sh_dim, int n2c, double pref,
    const double *q_ls, const double *dmax_ll, const double *dmax_ss, const double *dmax_ls,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i,
    int nth, double *tl_acc, const dcb_qcache *qc,
    double *tj_r, double *tj_i, double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i) {
    (void)sh_dim;
    if (!qc || !qc->slabs || qc->nq <= 0 || pref == 0.0)
        return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(pref);
    memset(tl_acc, 0, (size_t)nth * 6 * (size_t)n22 * sizeof(double));

#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
    for (int64_t q = 0; q < qc->nq; q++) {
        const dcb_qrec *rc = NULL;
        const double *dat = NULL;
        const uint32_t *idx = NULL;
        dcb_qcache_loc(qc, q, &rc, &dat, &idx);
        const int ish = rc->ish, jsh = rc->jsh, ksh = rc->ksh, lsh = rc->lsh;
        const double qij = q_ls[ish * nbas + jsh];
        const double qlk = q_ls[lsh * nbas + ksh];
        double dm = dmax_ls[ish * nbas + jsh];
        const double d1 = dmax_ls[lsh * nbas + ksh];
        const double d2 = dmax_ss[jsh * nbas + ksh];
        const double d3 = dmax_ll[lsh * nbas + ish];
        if (d1 > dm) dm = d1;
        if (d2 > dm) dm = d2;
        if (d3 > dm) dm = d3;
        if (qij * qlk * dm < q_thr) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *acc = tl_acc + (size_t)tid * 6 * (size_t)n22;
        const int sym_conj = (ish != lsh || jsh != ksh);
        const double wk = sym_conj ? pref : 0.5 * pref;
        dcb_contract_gb_lssl_block(n2c, sh_off[ish], sh_off[jsh], sh_off[ksh], sh_off[lsh],
            sym_conj, pref, wk, rc->nnz, dat, idx, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i,
            acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22, acc + 4 * n22, acc + 5 * n22);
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
static void dcb_jk_gaunt_breit(int nbas, const int *sh_off, const int *sh_dim,
    int n2c, double pref, const double *q_ls,
    const double *dmax_ll, const double *dmax_ss, const double *dmax_ls, const double *dmax_sl,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_acc, const dcb_qcache *qc_lsls, const dcb_qcache *qc_lssl,
    double *j_ls_r, double *j_ls_i, double *j_sl_r, double *j_sl_i,
    double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i,
    double *k_ls_r, double *k_ls_i, double *k_sl_r, double *k_sl_i) {
    if (!qc_lsls || !qc_lssl)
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
    dcb_jk_gb_lsls(nbas, sh_off, sh_dim, n2c, pref, q_ls, dmax_sl, d_sl_r, d_sl_i,
        nth, tl_acc, qc_lsls, tj_r, tj_i, tk_r, tk_i);
    dcb_jk_gb_lssl(nbas, sh_off, sh_dim, n2c, pref, q_ls, dmax_ll, dmax_ss, dmax_ls,
        d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i,
        nth, tl_acc, qc_lssl, tj_r, tj_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i);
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

/* Build 4c two-electron matrix G = J - K from density (or Delta-D) via screened quartet tables. */
static void dcb_build_g(const gdft_dcb_cfg *cfg,
    const int *sh_off, const int *sh_dim, const int *kbar, const int *sh_ang, int n2c, double c1_sq, double c1_q4,
    const double *q_ll, const double *q_ss, const double *q_ls,
    const dcb_qcache *qc_ll, const dcb_qcache *qc_ssll, const dcb_qcache *qc_ss,
    const dcb_qcache *qc_gb_lsls, const dcb_qcache *qc_gb_lssl,
    const double *d4_r, const double *d4_i, int nth,
    double *b_buf, double *dmax_buf, double *tl_acc,
    double *g4_r, double *g4_i) {
    GDFT_SPAN_STAGE(sp_jk, "rel", "dcb_build_g");
    const int64_t n22 = (int64_t)n2c * n2c;
    const int nbas = cfg->nbas;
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
    dcb_jk_sym2(nbas, sh_off, sh_dim, kbar, sh_ang, n2c, 1.0, q_ll, dm_ll, d_ll_r, d_ll_i, nth, tl_acc, qc_ll,
        j_ll_r, j_ll_i, k_ll_r, k_ll_i);
    dcb_jk_ssll(nbas, sh_off, sh_dim, kbar, sh_ang, n2c, c1_sq, q_ll, q_ss, dm_ll, dm_ss, dm_sl,
        d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_sl_r, d_sl_i, nth, tl_acc, qc_ssll,
        j_ll_r, j_ll_i, j_ss_r, j_ss_i, k_sl_r, k_sl_i, k_ls_r, k_ls_i);
    dcb_jk_sym2(nbas, sh_off, sh_dim, kbar, sh_ang, n2c, c1_q4, q_ss, dm_ss, d_ss_r, d_ss_i, nth, tl_acc, qc_ss,
        j_ss_r, j_ss_i, k_ss_r, k_ss_i);
    if (cfg->mode == GDFT_DCB_GAUNT || cfg->mode == GDFT_DCB_BREIT) {
        const double gb_pref = (cfg->mode == GDFT_DCB_GAUNT) ? -c1_sq : c1_sq;
        dcb_jk_gaunt_breit(nbas, sh_off, sh_dim, n2c, gb_pref, q_ls,
            dm_ll, dm_ss, dm_ls, dm_sl, d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i, d_sl_r, d_sl_i,
            nth, tl_acc, qc_gb_lsls, qc_gb_lssl,
            j_ls_r, j_ls_i, j_sl_r, j_sl_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i,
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
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, f4_r, f4_i, n4c, x4_r, x4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
    dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, fo_r, fo_i, n4c);
    if (gdft_zheev(bl, n4c, fo_r, fo_i, ev, tmp_r, tmp_i) != 0)
        return -7;
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, c4_r, c4_i, n4c);
    int pos0 = 0;
    while (pos0 < n4c - nelec && ev[pos0] < -c * c)
        pos0++;
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_H, n4c, n4c, nelec, 1.0,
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

    const dcb_intor_fn fn_ssll = (dcb_intor_fn)(uintptr_t)ci->eri_ssll;
    const dcb_intor_fn fn_gb_lsls = (cfg->mode == GDFT_DCB_GAUNT)
        ? (dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lsls
        : ((cfg->mode == GDFT_DCB_BREIT) ? (dcb_intor_fn)(uintptr_t)ci->eri_breit_lsls : NULL);
    const dcb_intor_fn fn_gb_lssl = (cfg->mode == GDFT_DCB_GAUNT)
        ? (dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lssl
        : ((cfg->mode == GDFT_DCB_BREIT) ? (dcb_intor_fn)(uintptr_t)ci->eri_breit_lssl : NULL);
    size_t cache_len = dcb_cint_cache_len(fn_llll, natm, nbas, atm, bas, env);
    const size_t c_ssll = dcb_cint_cache_len(fn_ssll, natm, nbas, atm, bas, env);
    const size_t c_ssss = dcb_cint_cache_len(fn_ssss, natm, nbas, atm, bas, env);
    if (c_ssll > cache_len) cache_len = c_ssll;
    if (c_ssss > cache_len) cache_len = c_ssss;
    if (fn_gb_lsls) {
        const size_t c_gl = dcb_cint_cache_len(fn_gb_lsls, natm, nbas, atm, bas, env);
        if (c_gl > cache_len) cache_len = c_gl;
    }
    if (fn_gb_lssl) {
        const size_t c_gs = dcb_cint_cache_len(fn_gb_lssl, natm, nbas, atm, bas, env);
        if (c_gs > cache_len) cache_len = c_gs;
    }

    double *q_ll = gdft_take((size_t)nb2 * sizeof(double));
    double *q_ss = gdft_take((size_t)nb2 * sizeof(double));
    double *q_ls = gdft_take((size_t)nb2 * sizeof(double));
    int *kbar = gdft_take((size_t)n2c * sizeof(int));
    int *sh_ang = gdft_take((size_t)nbas * sizeof(int));
    double *dmax_buf = gdft_take((size_t)(4 * nb2) * sizeof(double));
    double *tl_buf = gdft_take((size_t)nth * bsz * sizeof(double));
    double *tl_cache = gdft_take((size_t)nth * cache_len * sizeof(double));
    double *tl_acc = gdft_take((size_t)nth * 6 * (size_t)n22 * sizeof(double));
    double *f4_r = gdft_take((size_t)n42 * sizeof(double)), *f4_i = gdft_take((size_t)n42 * sizeof(double));
    double *g4_r = gdft_take((size_t)n42 * sizeof(double)), *g4_i = gdft_take((size_t)n42 * sizeof(double));
    double *fo_r = gdft_take((size_t)n42 * sizeof(double)), *fo_i = gdft_take((size_t)n42 * sizeof(double));
    double *tmp_r = gdft_take((size_t)n42 * sizeof(double)), *tmp_i = gdft_take((size_t)n42 * sizeof(double));
    double *c4_r = gdft_take((size_t)n42 * sizeof(double)), *c4_i = gdft_take((size_t)n42 * sizeof(double));
    double *d4_r = gdft_take((size_t)n42 * sizeof(double)), *d4_i = gdft_take((size_t)n42 * sizeof(double));
    double *dp_r = gdft_take((size_t)n42 * sizeof(double)), *dp_i = gdft_take((size_t)n42 * sizeof(double));
    double *dg_r = fo_r, *dg_i = fo_i;
    double *dd_r = tmp_r, *dd_i = tmp_i;
    double *ev = gdft_take((size_t)n4c * sizeof(double));
    double *f_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *f_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *b_buf = gdft_take((size_t)(24 * n22) * sizeof(double));
    if (!kbar || !sh_ang || !q_ll || !q_ss || !q_ls || !dmax_buf || !tl_buf || !tl_cache || !tl_acc || !f4_r || !f4_i || !g4_r || !g4_i
        || !fo_r || !fo_i || !tmp_r || !tmp_i || !c4_r || !c4_i || !d4_r || !d4_i
        || !dp_r || !dp_i || !ev || !f_hr || !f_hi || !e_hr || !e_hi || !b_buf) {
        gdft_arena_free(mk);
        return -4;
    }

    dcb_kramers_init(nbas, bas, sh_off, sh_dim, kbar, sh_ang);
    dcb_schwarz_pair(fn_llll, 0, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, tl_cache, cache_len, q_ll);
    dcb_schwarz_pair(fn_ssss, 0, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, tl_cache, cache_len, q_ss);
    if (fn_gb_lssl)
        dcb_schwarz_pair(fn_gb_lssl, 1, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, tl_cache, cache_len, q_ls);

    if (dcb_diag_density(bl, n4c, nelec, c, h4_r, h4_i, x4_r, x4_i, tmp_r, tmp_i, fo_r, fo_i, c4_r, c4_i, ev, d4_r, d4_i) != 0) {
        gdft_arena_free(mk);
        return -7;
    }
    double d_ss_max = 0.0;
    for (int p = 0; p < n2c; p++) {
        for (int q = 0; q < n2c; q++) {
            const int64_t idx = (int64_t)(n2c + p) * n4c + (n2c + q);
            const double m = hypot(d4_r[idx], d4_i[idx]);
            if (m > d_ss_max) d_ss_max = m;
        }
    }
    const double d_ss_bound = (16.0 * d_ss_max < 1.0) ? (16.0 * d_ss_max) : 1.0;

    dcb_qcache qc_ss = { 0 }, qc_ssll = { 0 }, qc_ll = { 0 }, qc_gb_lsls = { 0 }, qc_gb_lssl = { 0 };
    int qrc = 0;
    if (fn_gb_lsls && fn_gb_lssl) {
        const double gb_pref = (cfg->mode == GDFT_DCB_GAUNT) ? -c1_sq : c1_sq;
        qrc |= dcb_qcache_build_gb(fn_gb_lsls, 0, natm, nbas, atm, bas, env, sh_dim, maxd, gb_pref, q_ls, nth, tl_buf, tl_cache, cache_len, &qc_gb_lsls);
        qrc |= dcb_qcache_build_gb(fn_gb_lssl, 1, natm, nbas, atm, bas, env, sh_dim, maxd, gb_pref, q_ls, nth, tl_buf, tl_cache, cache_len, &qc_gb_lssl);
    }
    qrc |= dcb_qcache_build_sym2(fn_ssss, natm, nbas, atm, bas, env, sh_off, sh_dim, kbar, maxd, c1_q4 * d_ss_bound, q_ss, nth, tl_buf, tl_cache, cache_len, &qc_ss);
    qrc |= dcb_qcache_build_ssll(fn_ssll, natm, nbas, atm, bas, env, sh_off, sh_dim, kbar, maxd, c1_sq, q_ll, q_ss, nth, tl_buf, tl_cache, cache_len, &qc_ssll);
    qrc |= dcb_qcache_build_sym2(fn_llll, natm, nbas, atm, bas, env, sh_off, sh_dim, kbar, maxd, 1.0, q_ll, nth, tl_buf, tl_cache, cache_len, &qc_ll);
    if (qrc != 0) {
        dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls);
        dcb_qcache_free(&qc_ll); dcb_qcache_free(&qc_ssll); dcb_qcache_free(&qc_ss);
        gdft_arena_free(mk);
        return -4;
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
            dcb_build_g(cfg, sh_off, sh_dim, kbar, sh_ang, n2c, c1_sq, c1_q4,
                q_ll, q_ss, q_ls, &qc_ll, &qc_ssll, &qc_ss, &qc_gb_lsls, &qc_gb_lssl,
                d4_r, d4_i, nth, b_buf, dmax_buf, tl_acc, g4_r, g4_i);
            has_prev_g = 1;
        } else {
            dcb_build_g(cfg, sh_off, sh_dim, kbar, sh_ang, n2c, c1_sq, c1_q4,
                q_ll, q_ss, q_ls, &qc_ll, &qc_ssll, &qc_ss, &qc_gb_lsls, &qc_gb_lssl,
                dd_r, dd_i, nth, b_buf, dmax_buf, tl_acc, dg_r, dg_i);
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

        dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, f4_r, f4_i, n4c, d4_r, d4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
        dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, tmp_r, tmp_i, n4c, s4_r, s4_i, n4c, 0.0, fo_r, fo_i, n4c);
        for (int64_t p = 0; p < n4c; p++) {
            for (int64_t q = 0; q < n4c; q++) {
                const int64_t pq = p * n4c + q, qp = q * n4c + p;
                tmp_r[pq] = fo_r[pq] - fo_r[qp];
                tmp_i[pq] = fo_i[pq] + fo_i[qp];
            }
        }
        const int slot = diis_cnt % _DCB_MAX_DIIS;
        double *er_slot = e_hr + (int64_t)slot * n42, *ei_slot = e_hi + (int64_t)slot * n42;
        dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, tmp_r, tmp_i, n4c, x4_r, x4_i, n4c, 0.0, fo_r, fo_i, n4c);
        dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, fo_r, fo_i, n4c, 0.0, er_slot, ei_slot, n4c);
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
        {
                const double *fr_p[_DCB_MAX_DIIS], *fi_p[_DCB_MAX_DIIS];
                const double *er_p[_DCB_MAX_DIIS], *ei_p[_DCB_MAX_DIIS];
                for (int h = 0; h < m_cur; h++) {
                    fr_p[h] = f_hr + (int64_t)h * n42;
                    fi_p[h] = f_hi + (int64_t)h * n42;
                    er_p[h] = e_hr + (int64_t)h * n42;
                    ei_p[h] = e_hi + (int64_t)h * n42;
                }
                (void)gdft_diis_extrap(bl, m_cur, n42, fr_p, fi_p, er_p, ei_p, 0.0, 0.0, f4_r, f4_i);
            }
        if (dcb_diag_density(bl, n4c, nelec, c, f4_r, f4_i, x4_r, x4_i, tmp_r, tmp_i, fo_r, fo_i, c4_r, c4_i, ev, d4_r, d4_i) != 0) {
            dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls);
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
    dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls);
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

    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, h4_r, h4_i, n4c, x4_r, x4_i, n4c, 0.0, t4_r, t4_i, n4c);
    dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, t4_r, t4_i, n4c, 0.0, fo_r, fo_i, n4c);
    if (gdft_zheev(bl, n4c, fo_r, fo_i, ev, t4_r, t4_i) != 0) { gdft_arena_free(mk); return -4; }
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, t4_r, t4_i, n4c, 0.0, c4_r, c4_i, n4c);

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
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, t_r, t_i, n2c, xm_r, xm_i, n2c, 0.0, b_r, b_i, n2c);
    dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n2c, n2c, n2c, inv2c2, xm_r, xm_i, n2c, b_r, b_i, n2c, 0.0, a_r, a_i, n2c);
    for (int64_t k = 0; k < n22; k++) { a_r[k] += s_r[k]; a_i[k] += s_i[k]; }
    if (dcb_metric_pow(bl, n2c, a_r, a_i, -1.0, ltol, b_r, b_i) != 0) { gdft_arena_free(mk); return -6; }
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, sh_r, sh_i, n2c, b_r, b_i, n2c, 0.0, a_r, a_i, n2c);
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, a_r, a_i, n2c, sh_r, sh_i, n2c, 0.0, b_r, b_i, n2c);
    if (dcb_metric_pow(bl, n2c, b_r, b_i, 0.5, ltol, a_r, a_i) != 0) { gdft_arena_free(mk); return -6; }
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, smh_r, smh_i, n2c, a_r, a_i, n2c, 0.0, b_r, b_i, n2c);
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, b_r, b_i, n2c, sh_r, sh_i, n2c, 0.0, rm_r, rm_i, n2c);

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
        dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, ols_r, ols_i, n2c, x_r, x_i, n2c, 1.0, ar, ai, n2c);
    if (osl_r && osl_i)
        dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n2c, n2c, n2c, 1.0, x_r, x_i, n2c, osl_r, osl_i, n2c, 1.0, ar, ai, n2c);
    if (oss_r && oss_i) {
        dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, oss_r, oss_i, n2c, x_r, x_i, n2c, 0.0, tr, ti, n2c);
        dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n2c, n2c, n2c, 1.0, x_r, x_i, n2c, tr, ti, n2c, 1.0, ar, ai, n2c);
    }
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n2c, n2c, n2c, 1.0, ar, ai, n2c, r_r, r_i, n2c, 0.0, tr, ti, n2c);
    dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n2c, n2c, n2c, 1.0, r_r, r_i, n2c, tr, ti, n2c, 0.0, out_r, out_i, n2c);
    gdft_arena_free(mk);
    return 0;
}
