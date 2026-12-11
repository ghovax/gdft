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
#include <stdatomic.h>
#include "cint.h"
#include "cint_funcs.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _DCB_LIGHT_SPEED = 137.03599967994;
static const double _DCB_SCHWARZ_TOL = 1e-12;
static const double _DCB_QTABLE_TOL = 1e-12;
static const double _DCB_CD_TOL = 1e-8;
static const double _DCB_CD_ACT_TOL = 1e-14;
static const double _DCB_CD_SS_ACT_TOL = 1e-14;
static const double _DCB_CD_SCREEN_TOL = 1e-11;
static const double _DCB_CD_SS_SCREEN = 1e-10;
enum { _DCB_MAX_DIIS = 8, _DCB_DEFAULT_MAXIT = 80, _DCB_REC_CHUNK = 4096, _DCB_DAT_CHUNK = 131072,
       _DCB_CD_KBLK = 32 };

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

/* Update Cholesky residual diagonals d[i] = max(0, d[i] - v[i]*v[i]) with portable SIMD. */
static void dcb_diag_sub_sq(int64_t n, double *restrict d, const double *restrict v) {
    int64_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t z = vdupq_n_f64(0.0);
    for (; i + 2 <= n; i += 2) {
        const float64x2_t dv = vld1q_f64(d + i);
        const float64x2_t vv = vld1q_f64(v + i);
        const float64x2_t res = vmaxq_f64(vfmsq_f64(dv, vv, vv), z);
        vst1q_f64(d + i, res);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d z = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        const __m256d dv = _mm256_loadu_pd(d + i);
        const __m256d vv = _mm256_loadu_pd(v + i);
        const __m256d res = _mm256_max_pd(_mm256_fnmadd_pd(vv, vv, dv), z);
        _mm256_storeu_pd(d + i, res);
    }
#endif
    for (; i < n; i++) {
        const double val = d[i] - v[i] * v[i];
        d[i] = val > 0.0 ? val : 0.0;
    }
}

/* Compute Schwarz upper bounds sqrt(max |(ij|ji)|) for Gaunt/Breit LSSL screening. */
static void dcb_schwarz_lssl(dcb_intor_fn fn, void *opt, int natm, int nbas, const int *atm,
    const int *bas, const double *env, const int *sh_dim, int maxd, int nth,
    double *tl_buf, double *tl_cache, size_t cache_len, double *q_mat) {
    (void)nth;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    if (!fn || !tl_buf) {
        for (int i = 0; i < nbas * nbas; i++)
            q_mat[i] = 1.0;
        return;
    }
    const int npair = nbas * nbas;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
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
        if (fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, opt, cache)) {
            const int64_t nval = (int64_t)di * dj * di * dj;
            for (int64_t t = 0; t < nval; t++) {
                const double re = buf[2 * t], im = buf[2 * t + 1];
                const double v = re * re + im * im;
                if (v > mx) mx = v;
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
                    if (v > mx2) mx2 = v;
                }
            }
            dmax[i * nbas + j] = sqrt(mx2);
        }
    }
}

/* Initialize Kramers time-reversal partner indices and phase signs for 2c spinor shells. */
static void dcb_kramers_init(int nbas, const int *bas, const int *sh_off, const int *sh_dim,
    int *kbar, double *ksgn) {
    for (int i = 0; i < nbas; i++) {
        const int l = bas[i * 8 + 1];
        const int nctr = bas[i * 8 + 3] > 0 ? bas[i * 8 + 3] : 1;
        const int kap = bas[i * 8 + 4];
        const int d = sh_dim[i], oi = sh_off[i], unit = d / nctr;
        for (int c = 0; c < nctr; c++) {
            const int base = oi + c * unit;
            if (kap != 0 || l == 0) {
                for (int p = 0; p < unit; p++) {
                    kbar[base + p] = base + (unit - 1 - p);
                    ksgn[base + p] = ((l + p) & 1) ? -1.0 : 1.0;
                }
            } else {
                const int d1 = 2 * l;
                for (int p = 0; p < d1; p++) {
                    kbar[base + p] = base + (d1 - 1 - p);
                    ksgn[base + p] = ((l + p) & 1) ? -1.0 : 1.0;
                }
                for (int p = d1; p < unit; p++) {
                    kbar[base + p] = base + (unit + d1 - 1 - p);
                    ksgn[base + p] = ((l + p) & 1) ? -1.0 : 1.0;
                }
            }
        }
    }
}

/* Real-valued Hermitian pair index for joint (LL, SS) pivoted Cholesky. */
typedef struct {
    uint16_t a, b;
    uint16_t a2, b2;
    uint16_t sp;
    uint8_t kind;   /* 0: a==b real, 1: a<b symmetric +, 2: a<b antisymmetric - */
    uint8_t is_ss;  /* 0: LL, 1: SS */
    int8_t psgn;    /* Kramers partner sign (+1 or -1) */
} dcb_pair;

typedef struct {
    int n2c, nbas, npair;
    int64_t n_act, n_act_ll, n_act_ss;
    int nv, vcap;
    dcb_pair *pairs;
    int *ll_off, *ll_cnt;
    int *ss_off, *ss_cnt;
    double *q_ll, *q_ss;
    double *L; /* row-major (nv, n_act) real Cholesky factors */
    double *l_ll_max; /* max |L_LL| per vector for incremental screening */
    double *l_ss_max; /* max |L_SS| per vector for zero-block skipping */
} dcb_cd;

static void dcb_cd_free(dcb_cd *cd) {
    if (!cd) return;
    free(cd->pairs);
    free(cd->ll_off);
    free(cd->ll_cnt);
    free(cd->ss_off);
    free(cd->ss_cnt);
    free(cd->q_ll);
    free(cd->q_ss);
    free(cd->L);
    free(cd->l_ll_max);
    free(cd->l_ss_max);
    memset(cd, 0, sizeof(*cd));
}

static inline int dcb_sp_idx(int i, int j) {
    return j * (j + 1) / 2 + i; /* requires i <= j */
}

/* Check if pair (a <= b) is the canonical representative of its Kramers pair. */
static inline int dcb_kramers_canon(int a, int b, const int *kbar, const double *ksgn,
    int *a2_out, int *b2_out, int8_t *sp_out, int8_t *sm_out) {
    const int ka = kbar[a], kb = kbar[b];
    if (b == ka) return 0; /* Omega_{a, kbar[a]} == 0 identically */
    if (a == b) {
        if (a >= ka) return 0;
        *a2_out = ka; *b2_out = ka; *sp_out = 1; *sm_out = 1;
        return 1;
    }
    const int a2 = (kb < ka) ? kb : ka;
    const int b2 = (kb < ka) ? ka : kb;
    if (a > a2 || (a == a2 && b >= b2)) return 0;
    const int8_t s = (ksgn[a] * ksgn[b] > 0.0) ? 1 : -1;
    *a2_out = a2; *b2_out = b2;
    *sp_out = s;
    *sm_out = (kb < ka) ? s : (int8_t)(-s);
    return 1;
}

/* Compute Kramers-reduced real-valued pair diagonals using 1 quartet (ij|ij) per shell pair. */
static int dcb_cd_init_pairs(dcb_intor_fn fn_llll, dcb_intor_fn fn_ssss,
    void *opt_ll, void *opt_ss, int natm, int nbas, const int *atm, const int *bas,
    const double *env, const int *sh_off, const int *sh_dim, const int *kbar, const double *ksgn,
    int n2c, int maxd, double c1_q4, int nth, double *tl_buf, double *tl_cache, size_t cache_len,
    dcb_cd *cd, double **diag_out) {
    GDFT_SPAN_STAGE(sp_d, "rel", "dcb_cd_diag");
    memset(cd, 0, sizeof(*cd));
    (void)nth;
    const int npair = nbas * (nbas + 1) / 2;
    cd->n2c = n2c; cd->nbas = nbas; cd->npair = npair;
    cd->ll_off = (int *)calloc((size_t)npair, sizeof(int));
    cd->ll_cnt = (int *)calloc((size_t)npair, sizeof(int));
    cd->ss_off = (int *)calloc((size_t)npair, sizeof(int));
    cd->ss_cnt = (int *)calloc((size_t)npair, sizeof(int));
    cd->q_ll = (double *)calloc((size_t)npair, sizeof(double));
    cd->q_ss = (double *)calloc((size_t)npair, sizeof(double));
    const int64_t n22 = (int64_t)n2c * n2c;
    double *d_ll_raw = (double *)calloc((size_t)n22, sizeof(double));
    double *d_ss_raw = (double *)calloc((size_t)n22, sizeof(double));
    int *sp_base = (int *)malloc((size_t)npair * sizeof(int));
    if (!cd->ll_off || !cd->ll_cnt || !cd->ss_off || !cd->ss_cnt
        || !cd->q_ll || !cd->q_ss || !d_ll_raw || !d_ss_raw || !sp_base) {
        free(sp_base); free(d_ll_raw); free(d_ss_raw); dcb_cd_free(cd);
        return -4;
    }

    int64_t tot_slot = 0;
    for (int j = 0; j < nbas; j++) {
        for (int i = 0; i <= j; i++) {
            const int sp = dcb_sp_idx(i, j);
            sp_base[sp] = (int)tot_slot;
            tot_slot += (i == j) ? (int64_t)sh_dim[i] * sh_dim[i]
                                 : (int64_t)2 * sh_dim[i] * sh_dim[j];
        }
    }
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;

#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
    for (int sp = 0; sp < npair; sp++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int j = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)sp) - 1.0));
        while (j * (j + 1) / 2 > sp) j--;
        while ((j + 1) * (j + 2) / 2 <= sp) j++;
        const int i = sp - j * (j + 1) / 2;
        const int oi = sh_off[i], oj = sh_off[j], di = sh_dim[i], dj = sh_dim[j];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;
        double *dl = d_ll_raw + sp_base[sp];
        double *ds = d_ss_raw + sp_base[sp];
        int sh_pq[4] = { i, j, i, j };

        double qml = 0.0;
        if (fn_llll && fn_llll(buf, NULL, sh_pq, (int *)atm, natm, (int *)bas, nbas, (double *)env, opt_ll, cache)) {
            int pos = 0;
            for (int p = 0; p < di; p++) {
                const int kp = kbar[oi + p] - oi;
                const double sp_s = ksgn[oi + p];
                const int q0 = (i == j) ? p : 0;
                for (int q = q0; q < dj; q++) {
                    const int kq = kbar[oj + q] - oj;
                    const int64_t idx_pq = ((int64_t)(q * di + p) * dj + q) * di + p;
                    const int64_t idx_kp = ((int64_t)(kq * di + kp) * dj + q) * di + p;
                    const double vpq = buf[2 * idx_pq];
                    const double vqp = (sp_s * ksgn[oj + q]) * buf[2 * idx_kp];
                    if (i == j && p == q) {
                        const double v = vpq > 0.0 ? vpq : 0.0;
                        dl[pos++] = v;
                        if (v > qml) qml = v;
                    } else {
                        const double vp = vqp + vpq > 0.0 ? vqp + vpq : 0.0;
                        const double vm = vqp - vpq > 0.0 ? vqp - vpq : 0.0;
                        dl[pos++] = vp;
                        dl[pos++] = vm;
                        if (vp > qml) qml = vp;
                        if (vm > qml) qml = vm;
                    }
                }
            }
        }
        cd->q_ll[sp] = sqrt(qml);

        double qms = 0.0;
        if (fn_ssss && c1_q4 > 0.0 && cd->q_ll[sp] >= 1e-12
            && fn_ssss(buf, NULL, sh_pq, (int *)atm, natm, (int *)bas, nbas, (double *)env, opt_ss, cache)) {
            int pos = 0;
            for (int p = 0; p < di; p++) {
                const int kp = kbar[oi + p] - oi;
                const double sp_s = ksgn[oi + p];
                const int q0 = (i == j) ? p : 0;
                for (int q = q0; q < dj; q++) {
                    const int kq = kbar[oj + q] - oj;
                    const int64_t idx_pq = ((int64_t)(q * di + p) * dj + q) * di + p;
                    const int64_t idx_kp = ((int64_t)(kq * di + kp) * dj + q) * di + p;
                    const double vpq = buf[2 * idx_pq] * c1_q4;
                    const double vqp = (sp_s * ksgn[oj + q]) * buf[2 * idx_kp] * c1_q4;
                    if (i == j && p == q) {
                        const double v = vpq > 0.0 ? vpq : 0.0;
                        ds[pos++] = v;
                        if (v > qms) qms = v;
                    } else {
                        const double vp = vqp + vpq > 0.0 ? vqp + vpq : 0.0;
                        const double vm = vqp - vpq > 0.0 ? vqp - vpq : 0.0;
                        ds[pos++] = vp;
                        ds[pos++] = vm;
                        if (vp > qms) qms = vp;
                        if (vm > qms) qms = vm;
                    }
                }
            }
        }
        cd->q_ss[sp] = sqrt(qms);
    }

    int64_t n_ll = 0, n_ss = 0;
    for (int pass = 0; pass < 2; pass++) {
        const double *src = pass == 0 ? d_ll_raw : d_ss_raw;
        const double thr = pass == 0 ? _DCB_CD_ACT_TOL : _DCB_CD_SS_ACT_TOL;
        int64_t cnt_p = 0;
        for (int j = 0; j < nbas; j++) {
            const int oj = sh_off[j], dj = sh_dim[j];
            for (int i = 0; i <= j; i++) {
                const int oi = sh_off[i], di = sh_dim[i];
                int pos = sp_base[dcb_sp_idx(i, j)];
                for (int p = 0; p < di; p++) {
                    const int q0 = (i == j) ? p : 0;
                    for (int q = q0; q < dj; q++) {
                        int a2, b2; int8_t sp_s, sm_s;
                        const int keep = dcb_kramers_canon(oi + p, oj + q, kbar, ksgn, &a2, &b2, &sp_s, &sm_s);
                        if (i == j && p == q) {
                            const double v = src[pos++];
                            if (keep && v >= thr) cnt_p++;
                        } else {
                            const double vp = src[pos++], vm = src[pos++];
                            if (keep && vp >= thr) cnt_p++;
                            if (keep && vm >= thr) cnt_p++;
                        }
                    }
                }
            }
        }
        if (pass == 0) n_ll = cnt_p; else n_ss = cnt_p;
    }
    cd->n_act_ll = n_ll; cd->n_act_ss = n_ss; cd->n_act = n_ll + n_ss;
    cd->pairs = (dcb_pair *)malloc((size_t)(cd->n_act > 0 ? cd->n_act : 1) * sizeof(dcb_pair));
    double *diag = (double *)malloc((size_t)(cd->n_act > 0 ? cd->n_act : 1) * sizeof(double));
    if (!cd->pairs || !diag) {
        free(sp_base); free(d_ll_raw); free(d_ss_raw); free(diag); dcb_cd_free(cd);
        return -4;
    }

    int64_t cur = 0;
    for (int pass = 0; pass < 2; pass++) {
        const double *src = pass == 0 ? d_ll_raw : d_ss_raw;
        const double thr = pass == 0 ? _DCB_CD_ACT_TOL : _DCB_CD_SS_ACT_TOL;
        int *off_arr = pass == 0 ? cd->ll_off : cd->ss_off;
        int *cnt_arr = pass == 0 ? cd->ll_cnt : cd->ss_cnt;
        for (int j = 0; j < nbas; j++) {
            const int oj = sh_off[j], dj = sh_dim[j];
            for (int i = 0; i <= j; i++) {
                const int oi = sh_off[i], di = sh_dim[i];
                const int sp = dcb_sp_idx(i, j);
                off_arr[sp] = (int)cur;
                int pos = sp_base[sp], cnt = 0;
                for (int p = 0; p < di; p++) {
                    const int q0 = (i == j) ? p : 0;
                    for (int q = q0; q < dj; q++) {
                        int a2, b2; int8_t sp_s, sm_s;
                        const int keep = dcb_kramers_canon(oi + p, oj + q, kbar, ksgn, &a2, &b2, &sp_s, &sm_s);
                        if (i == j && p == q) {
                            const double v = src[pos++];
                            if (keep && v >= thr) {
                                cd->pairs[cur] = (dcb_pair){ (uint16_t)(oi + p), (uint16_t)(oj + q),
                                    (uint16_t)a2, (uint16_t)b2, (uint16_t)sp, 0, (uint8_t)pass, sp_s };
                                diag[cur++] = v; cnt++;
                            }
                        } else {
                            const double vp = src[pos++], vm = src[pos++];
                            if (keep && vp >= thr) {
                                cd->pairs[cur] = (dcb_pair){ (uint16_t)(oi + p), (uint16_t)(oj + q),
                                    (uint16_t)a2, (uint16_t)b2, (uint16_t)sp, 1, (uint8_t)pass, sp_s };
                                diag[cur++] = vp; cnt++;
                            }
                            if (keep && vm >= thr) {
                                cd->pairs[cur] = (dcb_pair){ (uint16_t)(oi + p), (uint16_t)(oj + q),
                                    (uint16_t)a2, (uint16_t)b2, (uint16_t)sp, 2, (uint8_t)pass, sm_s };
                                diag[cur++] = vm; cnt++;
                            }
                        }
                    }
                }
                cnt_arr[sp] = cnt;
            }
        }
    }
    free(sp_base); free(d_ll_raw); free(d_ss_raw);
    *diag_out = diag;
    return 0;
}

/* Scatter one bra shell-pair quartet block using single-quartet Kramers ket-swap (ab|dc) = s_c s_d (ab|kc,kd). */
static inline void dcb_cd_scatter_block(int nb, const int *piv_r, const int *piv_s,
    const int *piv_kr, const int *piv_ks, const double *piv_sgn, const uint8_t *piv_k,
    const dcb_pair *pairs, int off, int cnt, int oi, int oj, int di, int dj, int dk, int dl,
    int transp_ket_bra, double scale, const double *restrict buf, int64_t w_stride, double *restrict W) {
    const double s2 = 1.4142135623730950488, is2 = 0.7071067811865475244;
    for (int b = 0; b < nb; b++) {
        const int r0 = piv_r[b], s0 = piv_s[b], kr0 = piv_kr[b], ks0 = piv_ks[b];
        const double ks = piv_sgn[b] * scale;
        const uint8_t kk = piv_k[b];
        double *restrict dst = W + (int64_t)b * w_stride + off;
        for (int m = 0; m < cnt; m++) {
            const dcb_pair pr = pairs[off + m];
            const int p0 = (int)pr.a - oi, q0 = (int)pr.b - oj;
            const uint8_t kb = pr.kind;
            int64_t idx1, idx2;
            if (!transp_ket_bra) {
                idx1 = ((int64_t)(s0 * dk + r0) * dj + q0) * di + p0;
                idx2 = ((int64_t)(ks0 * dk + kr0) * dj + q0) * di + p0;
            } else {
                idx1 = ((int64_t)(q0 * di + p0) * dl + s0) * dk + r0;
                idx2 = ((int64_t)(q0 * di + p0) * dl + ks0) * dk + kr0;
            }
            const double g1r = buf[2 * idx1] * scale, g1i = buf[2 * idx1 + 1] * scale;
            double val;
            if (kk == 0) {
                val = (kb == 0) ? g1r : ((kb == 1) ? s2 * g1r : s2 * g1i);
            } else {
                const double g2r = buf[2 * idx2] * ks, g2i = buf[2 * idx2 + 1] * ks;
                if (kk == 1) {
                    const double vr = g1r + g2r, vi = g1i + g2i;
                    val = (kb == 0) ? is2 * vr : ((kb == 1) ? vr : vi);
                } else {
                    const double vr = g1r - g2r, vi = g1i - g2i;
                    val = (kb == 0) ? is2 * vi : ((kb == 1) ? vi : -vr);
                }
            }
            dst[m] = val;
        }
    }
}

/* Evaluate all active Cholesky columns for one ket shell-pair (ksh <= lsh) with 1 quartet per bra pair. */
static void dcb_cd_eval_batch(const dcb_cd *cd, dcb_intor_fn fn_llll, dcb_intor_fn fn_ssll,
    dcb_intor_fn fn_ssss, void *opt_ll, void *opt_sl, void *opt_ss,
    int natm, int nbas, const int *atm, const int *bas, const double *env,
    const int *sh_off, const int *sh_dim, int maxd, double c1_sq, double c1_q4,
    int ksh, int lsh, int is_ss, int nb, const int *piv_r, const int *piv_s,
    const int *piv_kr, const int *piv_ks, const double *piv_sgn, const uint8_t *piv_k,
    int nth, double *tl_buf, double *tl_cache, size_t cache_len, double *W) {
    GDFT_SPAN_STAGE(sp_ev, "rel", "dcb_cd_eval");
    const int npair = cd->npair;
    (void)nth;
    const int64_t n_act = cd->n_act;
    const int dk = sh_dim[ksh], dl = sh_dim[lsh];
    const int sp_ket = dcb_sp_idx(ksh, lsh);
    const double q_ket = is_ss ? cd->q_ss[sp_ket] : cd->q_ll[sp_ket];
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    memset(W, 0, (size_t)nb * (size_t)n_act * sizeof(double));
    if (q_ket == 0.0) return;

#pragma omp parallel for schedule(dynamic, 4) num_threads(nth)
    for (int sp = 0; sp < npair; sp++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const int cnt_ll = cd->ll_cnt[sp], cnt_ss = cd->ss_cnt[sp];
        const double thr_ll = is_ss ? _DCB_CD_SS_SCREEN : _DCB_CD_SCREEN_TOL;
        const int do_ll = cnt_ll > 0 && cd->q_ll[sp] * q_ket >= thr_ll;
        const int do_ss = cnt_ss > 0 && cd->q_ss[sp] * q_ket >= _DCB_CD_SS_SCREEN;
        if (!do_ll && !do_ss) continue;

        int jsh = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)sp) - 1.0));
        while (jsh * (jsh + 1) / 2 > sp) jsh--;
        while ((jsh + 1) * (jsh + 2) / 2 <= sp) jsh++;
        const int ish = sp - jsh * (jsh + 1) / 2;
        const int oi = sh_off[ish], oj = sh_off[jsh], di = sh_dim[ish], dj = sh_dim[jsh];
        double *buf = tl_buf + (size_t)tid * bsz;
        double *cache = tl_cache ? (tl_cache + (size_t)tid * cache_len) : NULL;

        if (do_ll) {
            dcb_intor_fn fn = is_ss ? fn_ssll : fn_llll;
            void *opt = is_ss ? opt_sl : opt_ll;
            const double sc = is_ss ? c1_sq : 1.0;
            int sh1[4] = { is_ss ? ksh : ish, is_ss ? lsh : jsh, is_ss ? ish : ksh, is_ss ? jsh : lsh };
            if (fn && fn(buf, NULL, sh1, (int *)atm, natm, (int *)bas, nbas, (double *)env, opt, cache)) {
                dcb_cd_scatter_block(nb, piv_r, piv_s, piv_kr, piv_ks, piv_sgn, piv_k,
                    cd->pairs, cd->ll_off[sp], cnt_ll, oi, oj, di, dj, dk, dl, is_ss, sc, buf, n_act, W);
            }
        }
        if (do_ss) {
            dcb_intor_fn fn = is_ss ? fn_ssss : fn_ssll;
            void *opt = is_ss ? opt_ss : opt_sl;
            const double sc = is_ss ? c1_q4 : c1_sq;
            int sh1[4] = { ish, jsh, ksh, lsh };
            if (fn && fn(buf, NULL, sh1, (int *)atm, natm, (int *)bas, nbas, (double *)env, opt, cache)) {
                dcb_cd_scatter_block(nb, piv_r, piv_s, piv_kr, piv_ks, piv_sgn, piv_k,
                    cd->pairs, cd->ss_off[sp], cnt_ss, oi, oj, di, dj, dk, dl, 0, sc, buf, n_act, W);
            }
        }
    }
}

/* Build Kramers-reduced joint (LL, SS) pivoted Cholesky factors, exhausting each shell-pair once. */
static int dcb_cd_build(const gdft_blas *bl, dcb_intor_fn fn_llll, dcb_intor_fn fn_ssll,
    dcb_intor_fn fn_ssss, int natm, int nbas, const int *atm, const int *bas, const double *env,
    const int *sh_off, const int *sh_dim, const int *kbar, const double *ksgn,
    int n2c, int maxd, double c1_sq, double c1_q4,
    int nth, double *tl_buf, double *tl_cache, size_t cache_len, dcb_cd *cd) {
    GDFT_SPAN_STAGE(sp_cd, "rel", "dcb_cd_build");
    CINTOpt *opt_ll = NULL, *opt_sl = NULL, *opt_ss = NULL;
    if (fn_llll) int2e_optimizer(&opt_ll, (int *)atm, natm, (int *)bas, nbas, (double *)env);
    if (fn_ssll) int2e_spsp1_optimizer(&opt_sl, (int *)atm, natm, (int *)bas, nbas, (double *)env);
    if (fn_ssss) int2e_spsp1spsp2_optimizer(&opt_ss, (int *)atm, natm, (int *)bas, nbas, (double *)env);

    double *diag = NULL;
    if (dcb_cd_init_pairs(fn_llll, fn_ssss, opt_ll, opt_ss, natm, nbas, atm, bas, env,
            sh_off, sh_dim, kbar, ksgn, n2c, maxd, c1_q4, nth, tl_buf, tl_cache, cache_len, cd, &diag) != 0) {
        CINTdel_optimizer(&opt_ll); CINTdel_optimizer(&opt_sl); CINTdel_optimizer(&opt_ss);
        return -4;
    }
    const int64_t n_act = cd->n_act;
    if (n_act == 0) {
        free(diag);
        CINTdel_optimizer(&opt_ll); CINTdel_optimizer(&opt_sl); CINTdel_optimizer(&opt_ss);
        return 0;
    }
    int max_sp = 1;
    for (int sp = 0; sp < cd->npair; sp++) {
        if (cd->ll_cnt[sp] > max_sp) max_sp = cd->ll_cnt[sp];
        if (cd->ss_cnt[sp] > max_sp) max_sp = cd->ss_cnt[sp];
    }
    cd->vcap = 4 * n2c > 64 ? 4 * n2c : 64;
    cd->L = (double *)malloc((size_t)cd->vcap * (size_t)n_act * sizeof(double));
    cd->l_ll_max = (double *)calloc((size_t)cd->vcap, sizeof(double));
    cd->l_ss_max = (double *)calloc((size_t)cd->vcap, sizeof(double));
    double *W = (double *)malloc((size_t)max_sp * (size_t)n_act * sizeof(double));
    double *G = (double *)malloc((size_t)max_sp * (size_t)cd->vcap * sizeof(double));
    int64_t *bpiv = (int64_t *)malloc((size_t)max_sp * sizeof(int64_t));
    int *piv_r = (int *)malloc((size_t)max_sp * sizeof(int));
    int *piv_s = (int *)malloc((size_t)max_sp * sizeof(int));
    int *piv_kr = (int *)malloc((size_t)max_sp * sizeof(int));
    int *piv_ks = (int *)malloc((size_t)max_sp * sizeof(int));
    double *piv_sgn = (double *)malloc((size_t)max_sp * sizeof(double));
    int *used = (int *)malloc((size_t)max_sp * sizeof(int));
    uint8_t *piv_k = (uint8_t *)malloc((size_t)max_sp * sizeof(uint8_t));
    if (!cd->L || !cd->l_ll_max || !cd->l_ss_max || !W || !G || !bpiv || !piv_r || !piv_s
        || !piv_kr || !piv_ks || !piv_sgn || !used || !piv_k) {
        free(diag); free(W); free(G); free(bpiv); free(piv_r); free(piv_s);
        free(piv_kr); free(piv_ks); free(piv_sgn); free(used); free(piv_k);
        dcb_cd_free(cd);
        CINTdel_optimizer(&opt_ll); CINTdel_optimizer(&opt_sl); CINTdel_optimizer(&opt_ss);
        return -4;
    }

    for (;;) {
        int64_t piv0 = -1;
        double dmax = 0.0;
        for (int64_t i = 0; i < n_act; i++) {
            if (diag[i] > dmax) { dmax = diag[i]; piv0 = i; }
        }
        if (piv0 < 0 || dmax < _DCB_CD_TOL) break;

        const dcb_pair p0 = cd->pairs[piv0];
        const int sp0 = (int)p0.sp, is_ss = (int)p0.is_ss;
        int lsh = (int)(0.5 * (sqrt(1.0 + 8.0 * (double)sp0) - 1.0));
        while (lsh * (lsh + 1) / 2 > sp0) lsh--;
        while ((lsh + 1) * (lsh + 2) / 2 <= sp0) lsh++;
        const int ksh = sp0 - lsh * (lsh + 1) / 2;
        const int ok = sh_off[ksh], ol = sh_off[lsh];
        const int s_off = is_ss ? cd->ss_off[sp0] : cd->ll_off[sp0];
        const int s_cnt = is_ss ? cd->ss_cnt[sp0] : cd->ll_cnt[sp0];

        int nb = 0;
        bpiv[nb++] = piv0;
        for (int m = 0; m < s_cnt; m++) {
            const int64_t idx = (int64_t)s_off + m;
            if (idx != piv0 && diag[idx] >= _DCB_CD_TOL) bpiv[nb++] = idx;
        }
        for (int b = 0; b < nb; b++) {
            const dcb_pair pr = cd->pairs[bpiv[b]];
            piv_r[b] = (int)pr.a - ok;
            piv_s[b] = (int)pr.b - ol;
            piv_kr[b] = kbar[pr.a] - ok;
            piv_ks[b] = kbar[pr.b] - ol;
            piv_sgn[b] = ksgn[pr.a] * ksgn[pr.b];
            piv_k[b] = pr.kind;
            used[b] = 0;
        }
        dcb_cd_eval_batch(cd, fn_llll, fn_ssll, fn_ssss, opt_ll, opt_sl, opt_ss,
            natm, nbas, atm, bas, env, sh_off, sh_dim, maxd, c1_sq, c1_q4,
            ksh, lsh, is_ss, nb, piv_r, piv_s, piv_kr, piv_ks, piv_sgn, piv_k,
            nth, tl_buf, tl_cache, cache_len, W);

        const int nv_old = cd->nv;
        if (nv_old > 0) {
            GDFT_SPAN_STAGE(sp_dg, "rel", "dcb_cd_dgemm");
            for (int b = 0; b < nb; b++) {
                const int64_t pj = bpiv[b];
                double *grow = G + (int64_t)b * nv_old;
                for (int m = 0; m < nv_old; m++) grow[m] = cd->L[(int64_t)m * n_act + pj];
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb, n_act, nv_old, -1.0, G, nv_old, cd->L, n_act, 1.0, W, n_act);
        }

        for (int step = 0; step < nb; step++) {
            int best = -1;
            double bmax = 0.0;
            for (int b = 0; b < nb; b++) {
                if (!used[b] && diag[bpiv[b]] > bmax) { bmax = diag[bpiv[b]]; best = b; }
            }
            if (best < 0 || bmax < _DCB_CD_TOL) break;
            used[best] = 1;
            double *wb = W + (int64_t)best * n_act;
            const int64_t pj = bpiv[best];
            for (int m = nv_old; m < cd->nv; m++) {
                const double *lm = cd->L + (int64_t)m * n_act;
                const double c = lm[pj];
                if (c != 0.0) {
                    for (int64_t i = 0; i < n_act; i++) wb[i] -= c * lm[i];
                }
            }
            const double piv_val = wb[pj];
            if (piv_val < _DCB_CD_TOL) { diag[pj] = 0.0; continue; }
            if (cd->nv >= cd->vcap) {
                const int ncap = cd->vcap * 2;
                double *nl = (double *)realloc(cd->L, (size_t)ncap * (size_t)n_act * sizeof(double));
                double *nml = (double *)realloc(cd->l_ll_max, (size_t)ncap * sizeof(double));
                double *nms = (double *)realloc(cd->l_ss_max, (size_t)ncap * sizeof(double));
                double *ng = (double *)realloc(G, (size_t)max_sp * (size_t)ncap * sizeof(double));
                if (!nl || !nml || !nms || !ng) {
                    if (nl) cd->L = nl;
                    if (nml) cd->l_ll_max = nml;
                    if (nms) cd->l_ss_max = nms;
                    if (ng) G = ng;
                    free(diag); free(W); free(G); free(bpiv); free(piv_r); free(piv_s);
                    free(piv_kr); free(piv_ks); free(piv_sgn); free(used); free(piv_k);
                    dcb_cd_free(cd);
                    CINTdel_optimizer(&opt_ll); CINTdel_optimizer(&opt_sl); CINTdel_optimizer(&opt_ss);
                    return -4;
                }
                cd->L = nl; cd->l_ll_max = nml; cd->l_ss_max = nms; G = ng; cd->vcap = ncap;
            }
            const double inv = 1.0 / sqrt(piv_val);
            double *dst = cd->L + (int64_t)cd->nv * n_act;
            for (int64_t i = 0; i < n_act; i++) dst[i] = wb[i] * inv;
            double lmax = 0.0, smax = 0.0;
            for (int64_t i = 0; i < cd->n_act_ll; i++) {
                const double av = fabs(dst[i]);
                if (av > lmax) lmax = av;
            }
            for (int64_t i = cd->n_act_ll; i < n_act; i++) {
                const double av = fabs(dst[i]);
                if (av > smax) smax = av;
            }
            cd->l_ll_max[cd->nv] = lmax;
            cd->l_ss_max[cd->nv] = smax;
            dcb_diag_sub_sq(n_act, diag, dst);
            diag[pj] = 0.0;
            cd->nv++;
        }
    }
    free(diag); free(W); free(G); free(bpiv); free(piv_r); free(piv_s);
    free(piv_kr); free(piv_ks); free(piv_sgn); free(used); free(piv_k);
    CINTdel_optimizer(&opt_ll); CINTdel_optimizer(&opt_sl); CINTdel_optimizer(&opt_ss);
    return 0;
}

/* Check if occupied spinors C_occ[:, 0::2] reproduce D_4c under exact Kramers time-reversal. */
static int dcb_kramers_half_ok(int n2c, int nelec, const int *kbar, const double *ksgn,
    const double *c_lr, const double *c_li, const double *c_sr, const double *c_si,
    const double *d_llr, const double *d_lli, const double *d_ssr, const double *d_ssi) {
    if (nelec <= 0 || (nelec & 1) != 0) return 0;
    const int nh = nelec / 2;
    for (int p = 0; p < n2c; p++) {
        const int kp = kbar[p];
        const double sp = ksgn[p];
        for (int q = p; q < n2c; q++) {
            const int kq = kbar[q];
            const double s = sp * ksgn[q];
            double hlr = 0.0, hli = 0.0, hsr = 0.0, hsi = 0.0;
            double klr = 0.0, kli = 0.0, ksr = 0.0, ksi = 0.0;
            for (int i = 0; i < nh; i++) {
                const int ic = 2 * i;
                const int64_t pi = (int64_t)p * nelec + ic, qi = (int64_t)q * nelec + ic;
                const int64_t kpi = (int64_t)kp * nelec + ic, kqi = (int64_t)kq * nelec + ic;
                hlr += c_lr[pi] * c_lr[qi] + c_li[pi] * c_li[qi];
                hli += c_li[pi] * c_lr[qi] - c_lr[pi] * c_li[qi];
                klr += c_lr[kpi] * c_lr[kqi] + c_li[kpi] * c_li[kqi];
                kli += c_li[kpi] * c_lr[kqi] - c_lr[kpi] * c_li[kqi];
                hsr += c_sr[pi] * c_sr[qi] + c_si[pi] * c_si[qi];
                hsi += c_si[pi] * c_sr[qi] - c_sr[pi] * c_si[qi];
                ksr += c_sr[kpi] * c_sr[kqi] + c_si[kpi] * c_si[kqi];
                ksi += c_si[kpi] * c_sr[kqi] - c_sr[kpi] * c_si[kqi];
            }
            const int64_t pq = (int64_t)p * n2c + q;
            if (fabs(hlr + s * klr - d_llr[pq]) > 1e-6 || fabs(hli - s * kli - d_lli[pq]) > 1e-6
                || fabs(hsr + s * ksr - d_ssr[pq]) > 1e-6 || fabs(hsi - s * ksi - d_ssi[pq]) > 1e-6)
                return 0;
        }
    }
    return 1;
}

/* Complete M <- M + TR(M) using exact Kramers time-reversal action. */
static void dcb_kramers_add_tr(int n2c, const int *kbar, const double *ksgn,
    double *mr, double *mi, double *tr, double *ti) {
    const int64_t n22 = (int64_t)n2c * n2c;
    for (int p = 0; p < n2c; p++) {
        const int kp = kbar[p];
        const double sp = ksgn[p];
        for (int q = 0; q < n2c; q++) {
            const int kq = kbar[q];
            const double s = sp * ksgn[q];
            const int64_t pq = (int64_t)p * n2c + q, kk = (int64_t)kp * n2c + kq;
            tr[pq] = mr[pq] + s * mr[kk];
            ti[pq] = mi[pq] - s * mi[kk];
        }
    }
    memcpy(mr, tr, (size_t)n22 * sizeof(double));
    memcpy(mi, ti, (size_t)n22 * sizeof(double));
}

/* Unpack one Kramers-reduced Cholesky vector into full Hermitian (n2c x n2c) block. */
static inline void dcb_cd_unpack_vec(int n2c, int64_t i0, int64_t i1, const dcb_pair *pairs,
    const double *restrict lv, double *restrict mr, double *restrict mi) {
    const double is2 = 0.7071067811865475244;
    for (int64_t i = i0; i < i1; i++) {
        const dcb_pair pr = pairs[i];
        const double val = lv[i], pval = (double)pr.psgn * val;
        const int64_t ab = (int64_t)pr.a * n2c + pr.b, ba = (int64_t)pr.b * n2c + pr.a;
        const int64_t a2b2 = (int64_t)pr.a2 * n2c + pr.b2, b2a2 = (int64_t)pr.b2 * n2c + pr.a2;
        if (pr.kind == 0) {
            mr[ab] = val; mr[a2b2] = pval;
        } else if (pr.kind == 1) {
            mr[ab] = is2 * val; mr[ba] = is2 * val;
            mr[a2b2] = is2 * pval; mr[b2a2] = is2 * pval;
        } else {
            mi[ab] = is2 * val; mi[ba] = -is2 * val;
            mi[a2b2] = is2 * pval; mi[b2a2] = -is2 * pval;
        }
    }
}

/* Gauss 3-multiply complex GEMM: C = alpha * A * B + beta * C (NO_TRANS, NO_TRANS). */
static void dcb_zgemm3m_nn(const gdft_blas *bl, int64_t m, int64_t n, int64_t k,
    const double *ar, const double *ai, const double *br, const double *bi,
    double *cr, double *ci, double *apb, double *bpb, double *m1, double *m2) {
    for (int64_t i = 0; i < m * k; i++) apb[i] = ar[i] + ai[i];
    for (int64_t i = 0; i < k * n; i++) bpb[i] = br[i] + bi[i];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ar, k, br, n, 0.0, m1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ai, k, bi, n, 0.0, m2, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, apb, k, bpb, n, 0.0, ci, n);
    for (int64_t i = 0; i < m * n; i++) {
        cr[i] = m1[i] - m2[i];
        ci[i] -= m1[i] + m2[i];
    }
}

/* Hermitian rank-k update C += alpha * X * X^H using 3 real dgemm calls instead of 4. */
static void dcb_zherk_add(const gdft_blas *bl, int64_t n, int64_t k, double alpha,
    const double *xr, const double *xi, double *cr, double *ci, double *tmp) {
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, k, alpha, xr, k, xr, k, 1.0, cr, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, k, alpha, xi, k, xi, k, 1.0, cr, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, k, alpha, xi, k, xr, k, 0.0, tmp, n);
    for (int64_t p = 0; p < n; p++) {
        for (int64_t q = 0; q < n; q++)
            ci[p * n + q] += tmp[p * n + q] - tmp[q * n + p];
    }
}

/* Compute Coulomb J from Kramers-reduced joint (LL, SS) Cholesky factors (2 real dgemv calls). */
static int dcb_cd_j_only(const gdft_blas *bl, const dcb_cd *cd,
    const double *d_llr, const double *d_lli, const double *d_ssr, const double *d_ssi,
    double *j_llr, double *j_lli, double *j_ssr, double *j_ssi) {
    const int n2c = cd->n2c, nv = cd->nv;
    const int64_t n22 = (int64_t)n2c * n2c, n_act = cd->n_act;
    memset(j_llr, 0, (size_t)n22 * sizeof(double)); memset(j_lli, 0, (size_t)n22 * sizeof(double));
    memset(j_ssr, 0, (size_t)n22 * sizeof(double)); memset(j_ssi, 0, (size_t)n22 * sizeof(double));
    if (nv <= 0 || n_act <= 0) return 0;
    const double s2 = 1.4142135623730950488;
    const gdft_mark mk = gdft_arena_mark();
    double *d_vec = gdft_take((size_t)n_act * sizeof(double));
    double *j_vec = gdft_take((size_t)n_act * sizeof(double));
    double *v_aux = gdft_take((size_t)nv * sizeof(double));
    if (!d_vec || !j_vec || !v_aux) { gdft_arena_free(mk); return -4; }
    for (int64_t i = 0; i < n_act; i++) {
        const dcb_pair pr = cd->pairs[i];
        const double *dr = pr.is_ss ? d_ssr : d_llr;
        const double *di = pr.is_ss ? d_ssi : d_lli;
        const int64_t ab = (int64_t)pr.a * n2c + pr.b;
        const int64_t a2b2 = (int64_t)pr.a2 * n2c + pr.b2;
        const double s = (double)pr.psgn;
        if (pr.kind == 0) d_vec[i] = dr[ab] + s * dr[a2b2];
        else if (pr.kind == 1) d_vec[i] = s2 * (dr[ab] + s * dr[a2b2]);
        else d_vec[i] = s2 * (di[ab] + s * di[a2b2]);
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nv, 1, n_act, 1.0, cd->L, n_act, d_vec, 1, 0.0, v_aux, 1);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_act, 1, nv, 1.0, cd->L, n_act, v_aux, 1, 0.0, j_vec, 1);
    dcb_cd_unpack_vec(n2c, 0, cd->n_act_ll, cd->pairs, j_vec, j_llr, j_lli);
    dcb_cd_unpack_vec(n2c, cd->n_act_ll, n_act, cd->pairs, j_vec, j_ssr, j_ssi);
    gdft_arena_free(mk);
    return 0;
}

/* Accumulate exchange K += sum_P (B_P C)(B_P C)^H using Gauss 3-multiply GEMM and 3-GEMM Herk. */
static int dcb_cd_k_accum(const gdft_blas *bl, const dcb_cd *cd, int nvec, int nth,
    const double *cl_r, const double *cl_i, const double *cs_r, const double *cs_i,
    double *k_llr, double *k_lli, double *k_ssr, double *k_ssi,
    double *k_lsr, double *k_lsi) {
    if (nvec <= 0 || cd->nv <= 0) return 0;
    const int n2c = cd->n2c, nv = cd->nv, pb_max = _DCB_CD_KBLK;
    (void)nth;
    const int64_t n22 = (int64_t)n2c * n2c, n_act = cd->n_act;
    const int64_t xsz = (int64_t)pb_max * (int64_t)n2c * (int64_t)nvec;
    const gdft_mark mk = gdft_arena_mark();
    double *bl_r = gdft_take((size_t)pb_max * (size_t)n22 * sizeof(double));
    double *bl_i = gdft_take((size_t)pb_max * (size_t)n22 * sizeof(double));
    double *bs_r = gdft_take((size_t)pb_max * (size_t)n22 * sizeof(double));
    double *bs_i = gdft_take((size_t)pb_max * (size_t)n22 * sizeof(double));
    double *apb = gdft_take((size_t)pb_max * (size_t)n22 * sizeof(double));
    double *bpb = gdft_take((size_t)n2c * (size_t)nvec * sizeof(double));
    double *xl_r = gdft_take((size_t)xsz * sizeof(double));
    double *xl_i = gdft_take((size_t)xsz * sizeof(double));
    double *xs_r = gdft_take((size_t)xsz * sizeof(double));
    double *xs_i = gdft_take((size_t)xsz * sizeof(double));
    double *xlt_r = gdft_take((size_t)xsz * sizeof(double));
    double *xlt_i = gdft_take((size_t)xsz * sizeof(double));
    double *xst_r = gdft_take((size_t)xsz * sizeof(double));
    double *xst_i = gdft_take((size_t)xsz * sizeof(double));
    double *m1 = gdft_take((size_t)xsz * sizeof(double));
    double *m2 = gdft_take((size_t)xsz * sizeof(double));
    double *htmp = gdft_take((size_t)n22 * sizeof(double));
    if (!bl_r || !bl_i || !bs_r || !bs_i || !apb || !bpb || !xl_r || !xl_i || !xs_r || !xs_i
        || !xlt_r || !xlt_i || !xst_r || !xst_i || !m1 || !m2 || !htmp) {
        gdft_arena_free(mk); return -4;
    }

    int ss_map[_DCB_CD_KBLK];
    for (int p0 = 0; p0 < nv; p0 += pb_max) {
        const int pb = (p0 + pb_max <= nv) ? pb_max : (nv - p0);
        int pb_ss = 0, do_kss = 0;
        for (int b = 0; b < pb; b++) {
            const double sm = cd->l_ss_max[p0 + b];
            if (sm > 1e-10) {
                ss_map[pb_ss++] = b;
                if (sm > 1e-9) do_kss = 1;
            }
        }
        memset(bl_r, 0, (size_t)pb * (size_t)n22 * sizeof(double));
        memset(bl_i, 0, (size_t)pb * (size_t)n22 * sizeof(double));
        if (pb_ss > 0) {
            memset(bs_r, 0, (size_t)pb_ss * (size_t)n22 * sizeof(double));
            memset(bs_i, 0, (size_t)pb_ss * (size_t)n22 * sizeof(double));
        }
#pragma omp parallel for schedule(static) num_threads(nth)
        for (int b = 0; b < pb; b++) {
            const double *lv = cd->L + (int64_t)(p0 + b) * n_act;
            dcb_cd_unpack_vec(n2c, 0, cd->n_act_ll, cd->pairs, lv, bl_r + (int64_t)b * n22, bl_i + (int64_t)b * n22);
        }
        if (pb_ss > 0) {
#pragma omp parallel for schedule(static) num_threads(nth)
            for (int bs = 0; bs < pb_ss; bs++) {
                const double *lv = cd->L + (int64_t)(p0 + ss_map[bs]) * n_act;
                dcb_cd_unpack_vec(n2c, cd->n_act_ll, n_act, cd->pairs, lv, bs_r + (int64_t)bs * n22, bs_i + (int64_t)bs * n22);
            }
        }
        const int64_t pbn = (int64_t)pb * n2c, kdim = (int64_t)pb * nvec;
        dcb_zgemm3m_nn(bl, pbn, nvec, n2c, bl_r, bl_i, cl_r, cl_i, xl_r, xl_i, apb, bpb, m1, m2);
#pragma omp parallel for schedule(static) num_threads(nth)
        for (int p = 0; p < n2c; p++) {
            for (int b = 0; b < pb; b++) {
                memcpy(xlt_r + (int64_t)p * kdim + (int64_t)b * nvec, xl_r + ((int64_t)b * n2c + p) * nvec, (size_t)nvec * sizeof(double));
                memcpy(xlt_i + (int64_t)p * kdim + (int64_t)b * nvec, xl_i + ((int64_t)b * n2c + p) * nvec, (size_t)nvec * sizeof(double));
            }
        }
        dcb_zherk_add(bl, n2c, kdim, 1.0, xlt_r, xlt_i, k_llr, k_lli, htmp);
        if (pb_ss > 0) {
            const int64_t pbsn = (int64_t)pb_ss * n2c, kdims = (int64_t)pb_ss * nvec;
            dcb_zgemm3m_nn(bl, pbsn, nvec, n2c, bs_r, bs_i, cs_r, cs_i, xs_r, xs_i, apb, bpb, m1, m2);
#pragma omp parallel for schedule(static) num_threads(nth)
            for (int p = 0; p < n2c; p++) {
                for (int bs = 0; bs < pb_ss; bs++) {
                    const int b = ss_map[bs];
                    memcpy(xst_r + (int64_t)p * kdims + (int64_t)bs * nvec, xs_r + ((int64_t)bs * n2c + p) * nvec, (size_t)nvec * sizeof(double));
                    memcpy(xst_i + (int64_t)p * kdims + (int64_t)bs * nvec, xs_i + ((int64_t)bs * n2c + p) * nvec, (size_t)nvec * sizeof(double));
                    if (pb_ss < pb) {
                        memcpy(m1 + (int64_t)p * kdims + (int64_t)bs * nvec, xlt_r + (int64_t)p * kdim + (int64_t)b * nvec, (size_t)nvec * sizeof(double));
                        memcpy(m2 + (int64_t)p * kdims + (int64_t)bs * nvec, xlt_i + (int64_t)p * kdim + (int64_t)b * nvec, (size_t)nvec * sizeof(double));
                    }
                }
            }
            if (do_kss)
                dcb_zherk_add(bl, n2c, kdims, 1.0, xst_r, xst_i, k_ssr, k_ssi, htmp);
            const double *xl_use_r = (pb_ss == pb) ? xlt_r : m1;
            const double *xl_use_i = (pb_ss == pb) ? xlt_i : m2;
            dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_H, n2c, n2c, kdims, 1.0, xl_use_r, xl_use_i, kdims, xst_r, xst_i, kdims, 1.0, k_lsr, k_lsi, n2c);
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Build full Coulomb J and Exchange K from occupied spinors C_occ with exact Kramers halving. */
static int dcb_cd_jk(const gdft_blas *bl, const dcb_cd *cd, const int *kbar, const double *ksgn,
    int nelec, int nth, const double *d_llr, const double *d_lli, const double *d_ssr, const double *d_ssi,
    const double *c_lr, const double *c_li, const double *c_sr, const double *c_si,
    double *j_llr, double *j_lli, double *j_ssr, double *j_ssi,
    double *k_llr, double *k_lli, double *k_ssr, double *k_ssi,
    double *k_lsr, double *k_lsi, double *k_slr, double *k_sli) {
    GDFT_SPAN_STAGE(sp_jk, "rel", "dcb_cd_jk");
    const int n2c = cd->n2c;
    const int64_t n22 = (int64_t)n2c * n2c;
    memset(k_llr, 0, (size_t)n22 * sizeof(double)); memset(k_lli, 0, (size_t)n22 * sizeof(double));
    memset(k_ssr, 0, (size_t)n22 * sizeof(double)); memset(k_ssi, 0, (size_t)n22 * sizeof(double));
    memset(k_lsr, 0, (size_t)n22 * sizeof(double)); memset(k_lsi, 0, (size_t)n22 * sizeof(double));
    memset(k_slr, 0, (size_t)n22 * sizeof(double)); memset(k_sli, 0, (size_t)n22 * sizeof(double));
    if (dcb_cd_j_only(bl, cd, d_llr, d_lli, d_ssr, d_ssi, j_llr, j_lli, j_ssr, j_ssi) != 0) return -4;

    const int use_half = dcb_kramers_half_ok(n2c, nelec, kbar, ksgn, c_lr, c_li, c_sr, c_si,
        d_llr, d_lli, d_ssr, d_ssi);
    const int nvec = use_half ? (nelec / 2) : nelec;
    const gdft_mark mk = gdft_arena_mark();
    double *cl_r = gdft_take((size_t)n2c * (size_t)nvec * sizeof(double));
    double *cl_i = gdft_take((size_t)n2c * (size_t)nvec * sizeof(double));
    double *cs_r = gdft_take((size_t)n2c * (size_t)nvec * sizeof(double));
    double *cs_i = gdft_take((size_t)n2c * (size_t)nvec * sizeof(double));
    double *tr = gdft_take((size_t)n22 * sizeof(double));
    double *ti = gdft_take((size_t)n22 * sizeof(double));
    if (!cl_r || !cl_i || !cs_r || !cs_i || !tr || !ti) { gdft_arena_free(mk); return -4; }
    for (int p = 0; p < n2c; p++) {
        for (int i = 0; i < nvec; i++) {
            const int ic = use_half ? (2 * i) : i;
            const int64_t dst = (int64_t)p * nvec + i, src = (int64_t)p * nelec + ic;
            cl_r[dst] = c_lr[src]; cl_i[dst] = c_li[src];
            cs_r[dst] = c_sr[src]; cs_i[dst] = c_si[src];
        }
    }
    if (dcb_cd_k_accum(bl, cd, nvec, nth, cl_r, cl_i, cs_r, cs_i,
            k_llr, k_lli, k_ssr, k_ssi, k_lsr, k_lsi) != 0) {
        gdft_arena_free(mk); return -4;
    }
    if (use_half) {
        dcb_kramers_add_tr(n2c, kbar, ksgn, k_llr, k_lli, tr, ti);
        dcb_kramers_add_tr(n2c, kbar, ksgn, k_ssr, k_ssi, tr, ti);
        dcb_kramers_add_tr(n2c, kbar, ksgn, k_lsr, k_lsi, tr, ti);
    }
    for (int p = 0; p < n2c; p++) {
        for (int q = 0; q < n2c; q++) {
            k_slr[(int64_t)p * n2c + q] = k_lsr[(int64_t)q * n2c + p];
            k_sli[(int64_t)p * n2c + q] = -k_lsi[(int64_t)q * n2c + p];
        }
    }
    gdft_arena_free(mk);
    return 0;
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
    int di, int dj, int dk, int dl, const double *restrict buf, double thr_sq) {
    int nnz = 0;
    for (int s = 0; s < dl; s++) {
        for (int r = 0; r < dk; r++) {
            const int64_t sr = (int64_t)(s * dk + r) * dj;
            for (int q = 0; q < dj; q++) {
                const int64_t base = (sr + q) * di;
                for (int p = 0; p < di; p++) {
                    const double vr = buf[2 * (base + p)], vi = buf[2 * (base + p) + 1];
                    if (vr * vr + vi * vi >= thr_sq) nnz++;
                }
            }
        }
    }
    if (nnz == 0) return 0;
    const int r_ci = (int)(sl->nq / _DCB_REC_CHUNK), r_lo = (int)(sl->nq % _DCB_REC_CHUNK);
    if (r_ci >= sl->n_rchk) {
        if (sl->n_rchk == sl->r_cap) {
            const int ncap = sl->r_cap ? sl->r_cap * 2 : 16;
            dcb_qrec **nr = (dcb_qrec **)realloc(sl->r_chunks, (size_t)ncap * sizeof(dcb_qrec *));
            if (!nr) return -1;
            sl->r_chunks = nr; sl->r_cap = ncap;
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
            sl->i_chunks = ni; sl->d_cap = ncap;
        }
        const int64_t alloc_len = (nnz > _DCB_DAT_CHUNK) ? nnz : _DCB_DAT_CHUNK;
        double *dchk = (double *)malloc((size_t)(2 * alloc_len) * sizeof(double));
        uint32_t *ichk = (uint32_t *)malloc((size_t)alloc_len * sizeof(uint32_t));
        if (!dchk || !ichk) { free(dchk); free(ichk); return -1; }
        sl->d_chunks[sl->n_dchk] = dchk; sl->i_chunks[sl->n_dchk] = ichk;
        sl->n_dchk++; sl->d_cur_len = 0;
    }
    const int d_ci = sl->n_dchk - 1, d_lo = sl->d_cur_len;
    double *restrict dst_v = sl->d_chunks[d_ci] + 2 * (int64_t)d_lo;
    uint32_t *restrict dst_i = sl->i_chunks[d_ci] + d_lo;
    int pos = 0;
    for (int s = 0; s < dl; s++) {
        for (int r = 0; r < dk; r++) {
            const int64_t sr = (int64_t)(s * dk + r) * dj;
            const uint32_t rs_pk = ((uint32_t)r << 8) | (uint32_t)s;
            for (int q = 0; q < dj; q++) {
                const int64_t base = (sr + q) * di;
                const uint32_t qrs_pk = ((uint32_t)q << 16) | rs_pk;
                for (int p = 0; p < di; p++) {
                    const double vr = buf[2 * (base + p)], vi = buf[2 * (base + p) + 1];
                    if (vr * vr + vi * vi >= thr_sq) {
                        dst_v[2 * pos] = vr; dst_v[2 * pos + 1] = vi;
                        dst_i[pos] = ((uint32_t)p << 24) | qrs_pk;
                        pos++;
                    }
                }
            }
        }
    }
    sl->d_cur_len += nnz;
    sl->r_chunks[r_ci][r_lo] = (dcb_qrec){ (uint16_t)ish, (uint16_t)jsh, (uint16_t)ksh, (uint16_t)lsh, d_ci, d_lo, nnz };
    sl->nq++;
    return 0;
}

static void dcb_qslabs_destroy(dcb_qslab *slabs, int nth) {
    if (!slabs) return;
    for (int t = 0; t < nth; t++) {
        for (int c = 0; c < slabs[t].n_rchk; c++) free(slabs[t].r_chunks[c]);
        free(slabs[t].r_chunks);
        for (int c = 0; c < slabs[t].n_dchk; c++) { free(slabs[t].d_chunks[c]); free(slabs[t].i_chunks[c]); }
        free(slabs[t].d_chunks); free(slabs[t].i_chunks);
    }
    free(slabs);
}

static int dcb_qcache_finalize(dcb_qcache *qc, dcb_qslab *slabs, int nth) {
    int64_t *pref = (int64_t *)malloc((size_t)(nth + 1) * sizeof(int64_t));
    if (!pref) { dcb_qslabs_destroy(slabs, nth); return -4; }
    int64_t tot = 0;
    size_t bytes = 0;
    for (int t = 0; t < nth; t++) {
        pref[t] = tot; tot += slabs[t].nq;
        bytes += (size_t)slabs[t].n_rchk * _DCB_REC_CHUNK * sizeof(dcb_qrec);
        bytes += (size_t)slabs[t].n_dchk * _DCB_DAT_CHUNK * (2 * sizeof(double) + sizeof(uint32_t));
    }
    pref[nth] = tot;
    qc->slabs = slabs; qc->prefix = pref; qc->nslab = nth; qc->nq = tot; qc->bytes = bytes;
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

/* Build compact sparse quartet table for Gaunt/Breit (LSLS or LSSL). */
static int dcb_qcache_build_gb(dcb_intor_fn fn, void *opt, int is_lssl, int natm, int nbas, const int *atm,
    const int *bas, const double *env, const int *sh_dim, int maxd, double pref, const double *q_ls,
    int nth, double *tl_buf, double *tl_cache, size_t cache_len, dcb_qcache *qc) {
    GDFT_SPAN_STAGE(sp_qb, "rel", "dcb_qbuild_gb");
    memset(qc, 0, sizeof(*qc));
    if (!fn || pref == 0.0) return 0;
    const double q_thr = _DCB_QTABLE_TOL / fabs(pref);
    const double v_thr_sq = q_thr * q_thr;
    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const int npair = nbas * nbas;
    dcb_qslab *slabs = (dcb_qslab *)calloc((size_t)nth, sizeof(dcb_qslab));
    if (!slabs) return -4;
    _Atomic int err = 0;

#pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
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
            if (!fn(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, (double *)env, opt, cache))
                continue;
            if (dcb_qslab_push_nz(sl, ish, jsh, ksh, lsh, di, dj, sh_dim[ksh], sh_dim[lsh], buf, v_thr_sq) != 0)
                atomic_store_explicit(&err, 1, memory_order_relaxed);
        }
    }
    if (err) { dcb_qslabs_destroy(slabs, nth); return -4; }
    return dcb_qcache_finalize(qc, slabs, nth);
}

static inline void dcb_contract_gb_lsls_block(int n2c, int oi, int oj, int ok, int ol,
    int sym_swap, double pref, int nnz, const double *restrict val, const uint32_t *restrict idx,
    const double *restrict d_sl_r, const double *restrict d_sl_i,
    double *restrict ljr, double *restrict lji, double *restrict lkr, double *restrict lki) {
    if (sym_swap) {
        for (int m = 0; m < nnz; m++) {
            const uint32_t pk = idx[m];
            const int64_t ip = oi + (int)(pk >> 24), jq = oj + (int)((pk >> 16) & 0xFFu);
            const int64_t kr = ok + (int)((pk >> 8) & 0xFFu), ls = ol + (int)(pk & 0xFFu);
            const double vr = pref * val[2 * m], vi = pref * val[2 * m + 1];
            const int64_t ij = ip * n2c + jq, kl = kr * n2c + ls, ji = jq * n2c + ip, lk = ls * n2c + kr;
            const int64_t il = ip * n2c + ls, kj = kr * n2c + jq, jk = jq * n2c + kr, li = ls * n2c + ip;
            ljr[ij] += vr * d_sl_r[lk] - vi * d_sl_i[lk]; lji[ij] += vr * d_sl_i[lk] + vi * d_sl_r[lk];
            ljr[kl] += vr * d_sl_r[ji] - vi * d_sl_i[ji]; lji[kl] += vr * d_sl_i[ji] + vi * d_sl_r[ji];
            lkr[il] += vr * d_sl_r[jk] - vi * d_sl_i[jk]; lki[il] += vr * d_sl_i[jk] + vi * d_sl_r[jk];
            lkr[kj] += vr * d_sl_r[li] - vi * d_sl_i[li]; lki[kj] += vr * d_sl_i[li] + vi * d_sl_r[li];
        }
    } else {
        for (int m = 0; m < nnz; m++) {
            const uint32_t pk = idx[m];
            const int64_t ip = oi + (int)(pk >> 24), jq = oj + (int)((pk >> 16) & 0xFFu);
            const int64_t kr = ok + (int)((pk >> 8) & 0xFFu), ls = ol + (int)(pk & 0xFFu);
            const double vr = pref * val[2 * m], vi = pref * val[2 * m + 1];
            const int64_t ij = ip * n2c + jq, lk = ls * n2c + kr, il = ip * n2c + ls, jk = jq * n2c + kr;
            ljr[ij] += vr * d_sl_r[lk] - vi * d_sl_i[lk]; lji[ij] += vr * d_sl_i[lk] + vi * d_sl_r[lk];
            lkr[il] += vr * d_sl_r[jk] - vi * d_sl_i[jk]; lki[il] += vr * d_sl_i[jk] + vi * d_sl_r[jk];
        }
    }
}

static void dcb_jk_gb_lsls(int nbas, const int *sh_off, int n2c, double pref,
    const double *q_ls, const double *dmax_sl, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_acc, const dcb_qcache *qc,
    double *tj_r, double *tj_i, double *tk_r, double *tk_i) {
    if (!qc || !qc->slabs || qc->nq <= 0 || pref == 0.0) return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(pref);
    memset(tl_acc, 0, (size_t)nth * 4 * (size_t)n22 * sizeof(double));
#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
    for (int64_t q = 0; q < qc->nq; q++) {
        const dcb_qrec *rc = NULL; const double *dat = NULL; const uint32_t *idx = NULL;
        dcb_qcache_loc(qc, q, &rc, &dat, &idx);
        const int ish = rc->ish, jsh = rc->jsh, ksh = rc->ksh, lsh = rc->lsh;
        double dm = dmax_sl[jsh * nbas + ish];
        const double d1 = dmax_sl[lsh * nbas + ksh], d2 = dmax_sl[jsh * nbas + ksh], d3 = dmax_sl[lsh * nbas + ish];
        if (d1 > dm) dm = d1;
        if (d2 > dm) dm = d2;
        if (d3 > dm) dm = d3;
        if (q_ls[ish * nbas + jsh] * q_ls[ksh * nbas + lsh] * dm < q_thr) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *acc = tl_acc + (size_t)tid * 4 * (size_t)n22;
        dcb_contract_gb_lsls_block(n2c, sh_off[ish], sh_off[jsh], sh_off[ksh], sh_off[lsh],
            ish != ksh || jsh != lsh, pref, rc->nnz, dat, idx, d_sl_r, d_sl_i,
            acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22);
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 4 * (size_t)n22;
        for (int64_t k = 0; k < n22; k++) {
            tj_r[k] += acc[0 * n22 + k]; tj_i[k] += acc[1 * n22 + k];
            tk_r[k] += acc[2 * n22 + k]; tk_i[k] += acc[3 * n22 + k];
        }
    }
}

static inline void dcb_contract_gb_lssl_block(int n2c, int oi, int oj, int ok, int ol,
    int sym_conj, double pref, double wk, int nnz, const double *restrict val, const uint32_t *restrict idx,
    const double *restrict d_ll_r, const double *restrict d_ll_i,
    const double *restrict d_ss_r, const double *restrict d_ss_i,
    const double *restrict d_ls_r, const double *restrict d_ls_i,
    double *restrict ljr, double *restrict lji, double *restrict kllr, double *restrict klli,
    double *restrict kssr, double *restrict kssi) {
    for (int m = 0; m < nnz; m++) {
        const uint32_t pk = idx[m];
        const int64_t ip = oi + (int)(pk >> 24), jq = oj + (int)((pk >> 16) & 0xFFu);
        const int64_t kr = ok + (int)((pk >> 8) & 0xFFu), ls = ol + (int)(pk & 0xFFu);
        const double br = val[2 * m], bi = val[2 * m + 1];
        const double vr = pref * br, vi = pref * bi, vkr = wk * br, vki = wk * bi;
        const int64_t ij = ip * n2c + jq, lk = ls * n2c + kr, il = ip * n2c + ls, li = ls * n2c + ip;
        const int64_t jk = jq * n2c + kr, kj = kr * n2c + jq;
        ljr[ij] += vr * d_ls_r[lk] - vi * d_ls_i[lk]; lji[ij] += vr * d_ls_i[lk] + vi * d_ls_r[lk];
        if (sym_conj) {
            ljr[lk] += vr * d_ls_r[ij] + vi * d_ls_i[ij]; lji[lk] += vr * d_ls_i[ij] - vi * d_ls_r[ij];
        }
        kllr[il] += vkr * d_ss_r[jk] - vki * d_ss_i[jk]; klli[il] += vkr * d_ss_i[jk] + vki * d_ss_r[jk];
        kssr[kj] += vkr * d_ll_r[li] - vki * d_ll_i[li]; kssi[kj] += vkr * d_ll_i[li] + vki * d_ll_r[li];
    }
}

static void dcb_jk_gb_lssl(int nbas, const int *sh_off, int n2c, double pref,
    const double *q_ls, const double *dmax_ll, const double *dmax_ss, const double *dmax_ls,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i, int nth, double *tl_acc, const dcb_qcache *qc,
    double *tj_r, double *tj_i, double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i) {
    if (!qc || !qc->slabs || qc->nq <= 0 || pref == 0.0) return;
    const int64_t n22 = (int64_t)n2c * n2c;
    const double q_thr = _DCB_SCHWARZ_TOL / fabs(pref);
    memset(tl_acc, 0, (size_t)nth * 6 * (size_t)n22 * sizeof(double));
#pragma omp parallel for schedule(dynamic, 32) num_threads(nth)
    for (int64_t q = 0; q < qc->nq; q++) {
        const dcb_qrec *rc = NULL; const double *dat = NULL; const uint32_t *idx = NULL;
        dcb_qcache_loc(qc, q, &rc, &dat, &idx);
        const int ish = rc->ish, jsh = rc->jsh, ksh = rc->ksh, lsh = rc->lsh;
        double dm = dmax_ls[lsh * nbas + ksh];
        const double d1 = dmax_ls[ish * nbas + jsh], d2 = dmax_ss[jsh * nbas + ksh], d3 = dmax_ll[lsh * nbas + ish];
        if (d1 > dm) dm = d1;
        if (d2 > dm) dm = d2;
        if (d3 > dm) dm = d3;
        if (q_ls[ish * nbas + jsh] * q_ls[lsh * nbas + ksh] * dm < q_thr) continue;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *acc = tl_acc + (size_t)tid * 6 * (size_t)n22;
        const int sym_conj = (ish != lsh || jsh != ksh);
        dcb_contract_gb_lssl_block(n2c, sh_off[ish], sh_off[jsh], sh_off[ksh], sh_off[lsh],
            sym_conj, pref, sym_conj ? pref : 0.5 * pref, rc->nnz, dat, idx,
            d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i,
            acc + 0 * n22, acc + 1 * n22, acc + 2 * n22, acc + 3 * n22, acc + 4 * n22, acc + 5 * n22);
    }
    for (int t = 0; t < nth; t++) {
        const double *acc = tl_acc + (size_t)t * 6 * (size_t)n22;
        for (int64_t k = 0; k < n22; k++) {
            tj_r[k] += acc[0 * n22 + k]; tj_i[k] += acc[1 * n22 + k];
        }
        for (int p = 0; p < n2c; p++) {
            for (int q = 0; q < n2c; q++) {
                const int64_t pq = (int64_t)p * n2c + q, qp = (int64_t)q * n2c + p;
                k_ll_r[pq] += acc[2 * n22 + pq] + acc[2 * n22 + qp];
                k_ll_i[pq] += acc[3 * n22 + pq] - acc[3 * n22 + qp];
                k_ss_r[pq] += acc[4 * n22 + pq] + acc[4 * n22 + qp];
                k_ss_i[pq] += acc[5 * n22 + pq] - acc[5 * n22 + qp];
            }
        }
    }
}

/* Contract Gaunt or Breit interaction blocks from sparse quartet tables. */
static int dcb_jk_gaunt_breit(int nbas, const int *sh_off, int n2c, double pref,
    const double *q_ls, const double *dm_ll, const double *dm_ss, const double *dm_ls, const double *dm_sl,
    const double *d_ll_r, const double *d_ll_i, const double *d_ss_r, const double *d_ss_i,
    const double *d_ls_r, const double *d_ls_i, const double *d_sl_r, const double *d_sl_i,
    int nth, double *tl_acc, const dcb_qcache *qc_lsls, const dcb_qcache *qc_lssl,
    double *j_ls_r, double *j_ls_i, double *j_sl_r, double *j_sl_i,
    double *k_ll_r, double *k_ll_i, double *k_ss_r, double *k_ss_i,
    double *k_ls_r, double *k_ls_i, double *k_sl_r, double *k_sl_i) {
    const int64_t n22 = (int64_t)n2c * n2c;
    const gdft_mark mk = gdft_arena_mark();
    double *tj_r = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tj_i = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tk_r = gdft_take_zeros((size_t)n22 * sizeof(double));
    double *tk_i = gdft_take_zeros((size_t)n22 * sizeof(double));
    if (!tj_r || !tj_i || !tk_r || !tk_i) { gdft_arena_free(mk); return -4; }
    dcb_jk_gb_lsls(nbas, sh_off, n2c, pref, q_ls, dm_sl, d_sl_r, d_sl_i, nth, tl_acc, qc_lsls, tj_r, tj_i, tk_r, tk_i);
    dcb_jk_gb_lssl(nbas, sh_off, n2c, pref, q_ls, dm_ll, dm_ss, dm_ls,
        d_ll_r, d_ll_i, d_ss_r, d_ss_i, d_ls_r, d_ls_i, nth, tl_acc, qc_lssl,
        tj_r, tj_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i);
    for (int p = 0; p < n2c; p++) {
        for (int q = 0; q < n2c; q++) {
            const int64_t pq = (int64_t)p * n2c + q, qp = (int64_t)q * n2c + p;
            j_ls_r[pq] += tj_r[pq]; j_ls_i[pq] += tj_i[pq];
            j_sl_r[qp] += tj_r[pq]; j_sl_i[qp] -= tj_i[pq];
            k_ls_r[pq] += tk_r[pq]; k_ls_i[pq] += tk_i[pq];
            k_sl_r[qp] += tk_r[pq]; k_sl_i[qp] -= tk_i[pq];
        }
    }
    gdft_arena_free(mk);
    return 0;
}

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
    const double c1_sq = 0.25 / (c * c);
    const gdft_mark mk = gdft_arena_mark();
    double *s_ll_r = gdft_take((size_t)n22 * sizeof(double)), *s_ll_i = gdft_take((size_t)n22 * sizeof(double));
    double *v_r = gdft_take((size_t)n22 * sizeof(double)), *v_i = gdft_take((size_t)n22 * sizeof(double));
    double *t_r = gdft_take((size_t)n22 * sizeof(double)), *t_i = gdft_take((size_t)n22 * sizeof(double));
    double *w_r = gdft_take((size_t)n22 * sizeof(double)), *w_i = gdft_take((size_t)n22 * sizeof(double));
    double *xl_r = gdft_take((size_t)n22 * sizeof(double)), *xl_i = gdft_take((size_t)n22 * sizeof(double));
    double *xs_r = gdft_take((size_t)n22 * sizeof(double)), *xs_i = gdft_take((size_t)n22 * sizeof(double));
    if (!s_ll_r || !s_ll_i || !v_r || !v_i || !t_r || !t_i || !w_r || !w_i || !xl_r || !xl_i || !xs_r || !xs_i) {
        gdft_arena_free(mk); return -4;
    }
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->ovlp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 1.0, s_ll_r, s_ll_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->nuc_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 1.0, v_r, v_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->spsp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, 0.5, t_r, t_i);
    dcb_eval_1e((dcb_intor_fn)(uintptr_t)ci->spnucsp_spinor, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, c1_sq, w_r, w_i);

    dcb_put_block(n2c, 0, 0, v_r, v_i, h4_r, h4_i);
    dcb_put_block(n2c, 0, n2c, t_r, t_i, h4_r, h4_i);
    dcb_put_block(n2c, n2c, 0, t_r, t_i, h4_r, h4_i);
    for (int64_t k = 0; k < n22; k++) { w_r[k] -= t_r[k]; w_i[k] -= t_i[k]; }
    dcb_put_block(n2c, n2c, n2c, w_r, w_i, h4_r, h4_i);

    dcb_put_block(n2c, 0, 0, s_ll_r, s_ll_i, s4_r, s4_i);
    for (int64_t k = 0; k < n22; k++) { w_r[k] = t_r[k] * (0.5 / (c * c)); w_i[k] = t_i[k] * (0.5 / (c * c)); }
    dcb_put_block(n2c, n2c, n2c, w_r, w_i, s4_r, s4_i);

    if (dcb_metric_pow(bl, n2c, s_ll_r, s_ll_i, -0.5, ltol, xl_r, xl_i) != 0
        || dcb_metric_pow(bl, n2c, t_r, t_i, -0.5, ltol, xs_r, xs_i) != 0) {
        gdft_arena_free(mk); return -6;
    }
    const double s_fac = sqrt(2.0) * c;
    for (int64_t k = 0; k < n22; k++) { xs_r[k] *= s_fac; xs_i[k] *= s_fac; }
    dcb_put_block(n2c, 0, 0, xl_r, xl_i, x4_r, x4_i);
    dcb_put_block(n2c, n2c, n2c, xs_r, xs_i, x4_r, x4_i);
    gdft_arena_free(mk);
    return 0;
}

/* Diagonalize 4c Fock matrix and extract positive-energy occupied spinors C_occ and density D_4c. */
static int dcb_diag_density(const gdft_blas *bl, int n4c, int nelec, double c,
    const double *f4_r, const double *f4_i, const double *x4_r, const double *x4_i,
    double *tmp_r, double *tmp_i, double *fo_r, double *fo_i, double *c4_r, double *c4_i,
    double *ev, double *d4_r, double *d4_i,
    double *c_lr, double *c_li, double *c_sr, double *c_si) {
    const int n2c = n4c / 2;
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, f4_r, f4_i, n4c, x4_r, x4_i, n4c, 0.0, tmp_r, tmp_i, n4c);
    dcb_zgemm(bl, _DCB_OP_H, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, fo_r, fo_i, n4c);
    if (gdft_zheev(bl, n4c, fo_r, fo_i, ev, tmp_r, tmp_i) != 0) return -1;
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_N, n4c, n4c, n4c, 1.0, x4_r, x4_i, n4c, tmp_r, tmp_i, n4c, 0.0, c4_r, c4_i, n4c);
    int n_pos = 0;
    const double e_cut = -c * c;
    while (n_pos < n4c && ev[n_pos] < e_cut) n_pos++;
    if (n_pos + nelec > n4c) n_pos = n4c - nelec;
    for (int p = 0; p < n2c; p++) {
        memcpy(c_lr + (int64_t)p * nelec, c4_r + (int64_t)p * n4c + n_pos, (size_t)nelec * sizeof(double));
        memcpy(c_li + (int64_t)p * nelec, c4_i + (int64_t)p * n4c + n_pos, (size_t)nelec * sizeof(double));
        memcpy(c_sr + (int64_t)p * nelec, c4_r + (int64_t)(n2c + p) * n4c + n_pos, (size_t)nelec * sizeof(double));
        memcpy(c_si + (int64_t)p * nelec, c4_i + (int64_t)(n2c + p) * n4c + n_pos, (size_t)nelec * sizeof(double));
    }
    dcb_zgemm(bl, _DCB_OP_N, _DCB_OP_H, n4c, n4c, nelec, 1.0,
        c4_r + n_pos, c4_i + n_pos, n4c, c4_r + n_pos, c4_i + n_pos, n4c, 0.0, d4_r, d4_i, n4c);
    return 0;
}

/* Assemble 4c two-electron matrix G = J - K via Cholesky + optional Gaunt/Breit. */
static int dcb_build_g(const gdft_blas *bl, const gdft_dcb_cfg *cfg, const dcb_cd *cd,
    const int *sh_off, const int *sh_dim, const int *kbar, const double *ksgn,
    int n2c, double c1_sq, const double *q_ls,
    const dcb_qcache *qc_gb_lsls, const dcb_qcache *qc_gb_lssl,
    const double *d4_r, const double *d4_i,
    const double *c_lr, const double *c_li, const double *c_sr, const double *c_si,
    int nth, double *b_buf, double *dmax_buf, double *tl_acc,
    double *g4_r, double *g4_i) {
    GDFT_SPAN_STAGE(sp_g, "rel", "dcb_build_g");
    const int64_t n22 = (int64_t)n2c * n2c, nb2 = (int64_t)cfg->nbas * cfg->nbas;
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
    memset(j_ls_r, 0, (size_t)(4 * n22) * sizeof(double));
    if (dcb_cd_jk(bl, cd, kbar, ksgn, cfg->nelec, nth, d_ll_r, d_ll_i, d_ss_r, d_ss_i,
            c_lr, c_li, c_sr, c_si, j_ll_r, j_ll_i, j_ss_r, j_ss_i,
            k_ll_r, k_ll_i, k_ss_r, k_ss_i, k_ls_r, k_ls_i, k_sl_r, k_sl_i) != 0)
        return -4;

    if (cfg->mode == GDFT_DCB_GAUNT || cfg->mode == GDFT_DCB_BREIT) {
        dcb_get_block(n2c, 0, n2c, d4_r, d4_i, d_ls_r, d_ls_i);
        dcb_get_block(n2c, n2c, 0, d4_r, d4_i, d_sl_r, d_sl_i);
        double *dm_ll = dmax_buf + 0 * nb2, *dm_ss = dmax_buf + 1 * nb2;
        double *dm_ls = dmax_buf + 2 * nb2, *dm_sl = dmax_buf + 3 * nb2;
        dcb_dmax_block(cfg->nbas, sh_off, sh_dim, n2c, d_ll_r, d_ll_i, dm_ll);
        dcb_dmax_block(cfg->nbas, sh_off, sh_dim, n2c, d_ss_r, d_ss_i, dm_ss);
        dcb_dmax_block(cfg->nbas, sh_off, sh_dim, n2c, d_ls_r, d_ls_i, dm_ls);
        dcb_dmax_block(cfg->nbas, sh_off, sh_dim, n2c, d_sl_r, d_sl_i, dm_sl);
        const double gb_pref = (cfg->mode == GDFT_DCB_GAUNT) ? -c1_sq : c1_sq;
        if (dcb_jk_gaunt_breit(cfg->nbas, sh_off, n2c, gb_pref, q_ls,
                dm_ll, dm_ss, dm_ls, dm_sl, d_ll_r, d_ll_i, d_ss_r, d_ss_i,
                d_ls_r, d_ls_i, d_sl_r, d_sl_i, nth, tl_acc, qc_gb_lsls, qc_gb_lssl,
                j_ls_r, j_ls_i, j_sl_r, j_sl_i, k_ll_r, k_ll_i, k_ss_r, k_ss_i,
                k_ls_r, k_ls_i, k_sl_r, k_sl_i) != 0)
            return -4;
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
    return 0;
}

/* Merge contiguous shells sharing (atom, l, nprim, kappa, exponents) into general contractions. */
static int dcb_merge_gc(int natm, int nbas, const int *atm, const int *bas, const double *env,
    int *nbas_out, int **bas_out, double **env_out) {
    int env_len = 20;
    for (int a = 0; a < natm; a++) {
        const int pc = atm[a * 6 + 1] + 3, pz = atm[a * 6 + 3] + 1;
        if (pc > env_len) env_len = pc;
        if (pz > env_len) env_len = pz;
    }
    int extra_c = 0;
    for (int s = 0; s < nbas; s++) {
        const int nprim = bas[s * 8 + 2], nctr = bas[s * 8 + 3];
        const int pe = bas[s * 8 + 5] + nprim, pc = bas[s * 8 + 6] + nprim * nctr;
        if (pe > env_len) env_len = pe;
        if (pc > env_len) env_len = pc;
        extra_c += nprim * nctr;
    }
    int *bgc = (int *)malloc((size_t)nbas * 8 * sizeof(int));
    double *egc = (double *)malloc((size_t)(env_len + extra_c) * sizeof(double));
    if (!bgc || !egc) { free(bgc); free(egc); return -4; }
    memcpy(egc, env, (size_t)env_len * sizeof(double));
    int epos = env_len, ng = 0;
    for (int i = 0; i < nbas; ) {
        const int a0 = bas[i * 8 + 0], l0 = bas[i * 8 + 1], np0 = bas[i * 8 + 2], k0 = bas[i * 8 + 4];
        const int pe0 = bas[i * 8 + 5];
        int j = i + 1;
        while (j < nbas && bas[j * 8 + 0] == a0 && bas[j * 8 + 1] == l0
               && bas[j * 8 + 2] == np0 && bas[j * 8 + 4] == k0) {
            const int pe1 = bas[j * 8 + 5];
            int same = 1;
            for (int p = 0; p < np0; p++) {
                if (env[pe0 + p] != env[pe1 + p]) { same = 0; break; }
            }
            if (!same) break;
            j++;
        }
        memcpy(bgc + ng * 8, bas + i * 8, 8 * sizeof(int));
        if (j > i + 1) {
            int nctr_tot = 0;
            bgc[ng * 8 + 6] = epos;
            for (int k = i; k < j; k++) {
                const int nc = bas[k * 8 + 3], pck = bas[k * 8 + 6];
                memcpy(egc + epos, env + pck, (size_t)(np0 * nc) * sizeof(double));
                epos += np0 * nc;
                nctr_tot += nc;
            }
            bgc[ng * 8 + 3] = nctr_tot;
        }
        ng++;
        i = j;
    }
    *nbas_out = ng;
    *bas_out = bgc;
    *env_out = egc;
    return 0;
}

int gdft_dcb_scf(const void *blas_v, const gdft_dcb_cint *ci, const int *atm, const int *bas,
    const double *env, const gdft_dcb_cfg *cfg, gdft_dcb_res *res,
    double *mo_energy_out, double *dm_re_out, double *dm_im_out) {
    GDFT_SPAN_STAGE(sp_dcb, "rel", "dcb_scf");
    if (!blas_v || !ci || !atm || !bas || !env || !cfg || !res) return -1;
    if (cfg->natm <= 0 || cfg->nbas <= 0 || cfg->nelec <= 0) return -2;
    if (!ci->cgto_spinor || !ci->ovlp_spinor || !ci->nuc_spinor || !ci->spsp_spinor || !ci->spnucsp_spinor
        || !ci->eri_llll || !ci->eri_ssll || !ci->eri_ssss) return -3;
    memset(res, 0, sizeof(*res));

    const gdft_blas *bl = (const gdft_blas *)blas_v;
    const int natm = cfg->natm, nelec = cfg->nelec;
    int nbas = cfg->nbas;
    int *bas_gc = NULL;
    double *env_gc = NULL;
    if (dcb_merge_gc(natm, cfg->nbas, atm, bas, env, &nbas, &bas_gc, &env_gc) != 0) return -4;
    bas = bas_gc;
    env = env_gc;
    gdft_dcb_cfg cfg_gc = *cfg;
    cfg_gc.nbas = nbas;
    cfg = &cfg_gc;
    const int maxit = cfg->max_iter > 0 ? cfg->max_iter : _DCB_DEFAULT_MAXIT;
    const int nth = cfg->nthreads > 0 ? cfg->nthreads : 1;
    const double c = cfg->light_speed > 0.0 ? cfg->light_speed : _DCB_LIGHT_SPEED;
    const double tol = cfg->conv_tol > 0.0 ? cfg->conv_tol : 1e-9;
    const double ltol = cfg->lin_dep_tol > 0.0 ? cfg->lin_dep_tol : 1e-10;
    const double c1_sq = 0.25 / (c * c), c1_q4 = c1_sq * c1_sq;

    dcb_cgto_fn cgto = (dcb_cgto_fn)(uintptr_t)ci->cgto_spinor;
    const gdft_mark mk = gdft_arena_mark();
    int *sh_off = gdft_take((size_t)(nbas + 1) * sizeof(int));
    int *sh_dim = gdft_take((size_t)nbas * sizeof(int));
    if (!sh_off || !sh_dim) { free(bas_gc); free(env_gc); gdft_arena_free(mk); return -4; }
    int n2c = 0, maxd = 1;
    for (int s = 0; s < nbas; s++) {
        sh_off[s] = n2c;
        sh_dim[s] = cgto(s, bas);
        if (sh_dim[s] > maxd) maxd = sh_dim[s];
        n2c += sh_dim[s];
    }
    sh_off[nbas] = n2c;
    const int n4c = 2 * n2c;
    if (nelec > n2c) { free(bas_gc); free(env_gc); gdft_arena_free(mk); return -5; }
    const int64_t n22 = (int64_t)n2c * n2c, n42 = (int64_t)n4c * n4c;

    double *s4_r = gdft_take_zeros((size_t)n42 * sizeof(double)), *s4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *x4_r = gdft_take_zeros((size_t)n42 * sizeof(double)), *x4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    double *h4_r = gdft_take_zeros((size_t)n42 * sizeof(double)), *h4_i = gdft_take_zeros((size_t)n42 * sizeof(double));
    if (!s4_r || !s4_i || !x4_r || !x4_i || !h4_r || !h4_i) { free(bas_gc); free(env_gc); gdft_arena_free(mk); return -4; }
    const int rc1 = dcb_build_1e_metric(bl, ci, natm, nbas, atm, bas, env, sh_off, sh_dim, n2c, c, ltol,
        s4_r, s4_i, x4_r, x4_i, h4_r, h4_i);
    if (rc1 != 0) { free(bas_gc); free(env_gc); gdft_arena_free(mk); return rc1; }

    dcb_intor_fn fn_llll = (dcb_intor_fn)(uintptr_t)ci->eri_llll;
    dcb_intor_fn fn_ssll = (dcb_intor_fn)(uintptr_t)ci->eri_ssll;
    dcb_intor_fn fn_ssss = (dcb_intor_fn)(uintptr_t)ci->eri_ssss;
    dcb_intor_fn fn_gb_lsls = NULL, fn_gb_lssl = NULL;
    if (cfg->mode == GDFT_DCB_GAUNT) {
        fn_gb_lsls = (dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lsls;
        fn_gb_lssl = (dcb_intor_fn)(uintptr_t)ci->eri_gaunt_lssl;
    } else if (cfg->mode == GDFT_DCB_BREIT) {
        fn_gb_lsls = (dcb_intor_fn)(uintptr_t)ci->eri_breit_lsls;
        fn_gb_lssl = (dcb_intor_fn)(uintptr_t)ci->eri_breit_lssl;
    }

    size_t cache_len = dcb_cint_cache_len(fn_llll, natm, nbas, atm, bas, env);
    const size_t c_ssll = dcb_cint_cache_len(fn_ssll, natm, nbas, atm, bas, env);
    const size_t c_ssss = dcb_cint_cache_len(fn_ssss, natm, nbas, atm, bas, env);
    if (c_ssll > cache_len) cache_len = c_ssll;
    if (c_ssss > cache_len) cache_len = c_ssss;
    if (fn_gb_lsls) {
        const size_t c_g1 = dcb_cint_cache_len(fn_gb_lsls, natm, nbas, atm, bas, env);
        const size_t c_g2 = dcb_cint_cache_len(fn_gb_lssl, natm, nbas, atm, bas, env);
        if (c_g1 > cache_len) cache_len = c_g1;
        if (c_g2 > cache_len) cache_len = c_g2;
    }

    const size_t bsz = (size_t)2 * (size_t)maxd * (size_t)maxd * (size_t)maxd * (size_t)maxd;
    const int64_t nb2 = (int64_t)nbas * nbas;
    int *kbar = gdft_take((size_t)n2c * sizeof(int));
    double *ksgn = gdft_take((size_t)n2c * sizeof(double));
    double *q_ls = gdft_take_zeros((size_t)nb2 * sizeof(double));
    double *dmax_buf = gdft_take((size_t)(4 * nb2) * sizeof(double));
    double *tl_buf = gdft_take((size_t)nth * bsz * sizeof(double));
    double *tl_cache = gdft_take((size_t)nth * cache_len * sizeof(double));
    double *tl_acc = (fn_gb_lsls && fn_gb_lssl) ? gdft_take((size_t)nth * 6 * (size_t)n22 * sizeof(double)) : NULL;
    double *f4_r = gdft_take((size_t)n42 * sizeof(double)), *f4_i = gdft_take((size_t)n42 * sizeof(double));
    double *g4_r = gdft_take((size_t)n42 * sizeof(double)), *g4_i = gdft_take((size_t)n42 * sizeof(double));
    double *fo_r = gdft_take((size_t)n42 * sizeof(double)), *fo_i = gdft_take((size_t)n42 * sizeof(double));
    double *tmp_r = gdft_take((size_t)n42 * sizeof(double)), *tmp_i = gdft_take((size_t)n42 * sizeof(double));
    double *c4_r = gdft_take((size_t)n42 * sizeof(double)), *c4_i = gdft_take((size_t)n42 * sizeof(double));
    double *d4_r = gdft_take((size_t)n42 * sizeof(double)), *d4_i = gdft_take((size_t)n42 * sizeof(double));
    double *c_lr = gdft_take((size_t)n2c * (size_t)nelec * sizeof(double)), *c_li = gdft_take((size_t)n2c * (size_t)nelec * sizeof(double));
    double *c_sr = gdft_take((size_t)n2c * (size_t)nelec * sizeof(double)), *c_si = gdft_take((size_t)n2c * (size_t)nelec * sizeof(double));
    double *ev = gdft_take((size_t)n4c * sizeof(double));
    double *f_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *f_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hr = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *e_hi = gdft_take((size_t)_DCB_MAX_DIIS * (size_t)n42 * sizeof(double));
    double *b_buf = gdft_take((size_t)(24 * n22) * sizeof(double));
    if (!kbar || !ksgn || !q_ls || !dmax_buf || !tl_buf || !tl_cache
        || ((fn_gb_lsls && fn_gb_lssl) && !tl_acc)
        || !f4_r || !f4_i || !g4_r || !g4_i || !fo_r || !fo_i || !tmp_r || !tmp_i
        || !c4_r || !c4_i || !d4_r || !d4_i || !c_lr || !c_li || !c_sr || !c_si
        || !ev || !f_hr || !f_hi || !e_hr || !e_hi || !b_buf) {
        free(bas_gc); free(env_gc); gdft_arena_free(mk); return -4;
    }

    dcb_kramers_init(nbas, bas, sh_off, sh_dim, kbar, ksgn);

    dcb_cd cd = { 0 };
    if (dcb_cd_build(bl, fn_llll, fn_ssll, fn_ssss, natm, nbas, atm, bas, env,
            sh_off, sh_dim, kbar, ksgn, n2c, maxd, c1_sq, c1_q4, nth, tl_buf, tl_cache, cache_len, &cd) != 0) {
        free(bas_gc); free(env_gc); gdft_arena_free(mk); return -4;
    }

    dcb_qcache qc_gb_lsls = { 0 }, qc_gb_lssl = { 0 };
    if (fn_gb_lsls && fn_gb_lssl) {
        CINTOpt *opt_g1 = NULL, *opt_g2 = NULL;
        if (cfg->mode == GDFT_DCB_GAUNT) {
            int2e_ssp1ssp2_optimizer(&opt_g1, (int *)atm, natm, (int *)bas, nbas, (double *)env);
            int2e_ssp1sps2_optimizer(&opt_g2, (int *)atm, natm, (int *)bas, nbas, (double *)env);
        }
        dcb_schwarz_lssl(fn_gb_lssl, opt_g2, natm, nbas, atm, bas, env, sh_dim, maxd, nth, tl_buf, tl_cache, cache_len, q_ls);
        const double gb_pref = (cfg->mode == GDFT_DCB_GAUNT) ? -c1_sq : c1_sq;
        int qrc = dcb_qcache_build_gb(fn_gb_lsls, opt_g1, 0, natm, nbas, atm, bas, env, sh_dim, maxd, gb_pref, q_ls, nth, tl_buf, tl_cache, cache_len, &qc_gb_lsls);
        qrc |= dcb_qcache_build_gb(fn_gb_lssl, opt_g2, 1, natm, nbas, atm, bas, env, sh_dim, maxd, gb_pref, q_ls, nth, tl_buf, tl_cache, cache_len, &qc_gb_lssl);
        CINTdel_optimizer(&opt_g1); CINTdel_optimizer(&opt_g2);
        if (qrc != 0) {
            dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls); dcb_cd_free(&cd);
            free(bas_gc); free(env_gc); gdft_arena_free(mk); return -4;
        }
    }

    if (dcb_diag_density(bl, n4c, nelec, c, h4_r, h4_i, x4_r, x4_i, tmp_r, tmp_i, fo_r, fo_i,
            c4_r, c4_i, ev, d4_r, d4_i, c_lr, c_li, c_sr, c_si) != 0) {
        dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls); dcb_cd_free(&cd);
        free(bas_gc); free(env_gc); gdft_arena_free(mk); return -7;
    }

    double e_prev = 0.0, e_1e = 0.0, e_2e = 0.0, e_elec = 0.0;
    int converged = 0, niter = 0, diis_cnt = 0;
    for (int it = 0; it < maxit; it++) {
        niter = it + 1;
        if (dcb_build_g(bl, cfg, &cd, sh_off, sh_dim, kbar, ksgn, n2c, c1_sq, q_ls,
                &qc_gb_lsls, &qc_gb_lssl, d4_r, d4_i, c_lr, c_li, c_sr, c_si,
                nth, b_buf, dmax_buf, tl_acc, g4_r, g4_i) != 0) {
            dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls); dcb_cd_free(&cd);
            free(bas_gc); free(env_gc); gdft_arena_free(mk); return -4;
        }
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
        const double *fr_p[_DCB_MAX_DIIS], *fi_p[_DCB_MAX_DIIS];
        const double *er_p[_DCB_MAX_DIIS], *ei_p[_DCB_MAX_DIIS];
        for (int h = 0; h < m_cur; h++) {
            fr_p[h] = f_hr + (int64_t)h * n42; fi_p[h] = f_hi + (int64_t)h * n42;
            er_p[h] = e_hr + (int64_t)h * n42; ei_p[h] = e_hi + (int64_t)h * n42;
        }
        (void)gdft_diis_extrap(bl, m_cur, n42, fr_p, fi_p, er_p, ei_p, 0.0, 0.0, f4_r, f4_i);
        if (dcb_diag_density(bl, n4c, nelec, c, f4_r, f4_i, x4_r, x4_i, tmp_r, tmp_i, fo_r, fo_i,
                c4_r, c4_i, ev, d4_r, d4_i, c_lr, c_li, c_sr, c_si) != 0) {
            dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls); dcb_cd_free(&cd);
            free(bas_gc); free(env_gc); gdft_arena_free(mk); return -7;
        }
    }

    res->e_1e = e_1e; res->e_2e = e_2e; res->e_elec = e_elec; res->e_tot = e_elec + cfg->e_nuc;
    res->n2c = n2c; res->n4c = n4c; res->niter = niter; res->converged = converged;
    if (mo_energy_out) memcpy(mo_energy_out, ev, (size_t)n4c * sizeof(double));
    if (dm_re_out) memcpy(dm_re_out, d4_r, (size_t)n42 * sizeof(double));
    if (dm_im_out) memcpy(dm_im_out, d4_i, (size_t)n42 * sizeof(double));
    dcb_qcache_free(&qc_gb_lssl); dcb_qcache_free(&qc_gb_lsls); dcb_cd_free(&cd);
    free(bas_gc); free(env_gc); gdft_arena_free(mk);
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
