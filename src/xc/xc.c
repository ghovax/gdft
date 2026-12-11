#include "../../include/gdft/gdft_vmath.h"
#include "../../include/gdft/gdft_becke.h"
#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft_drv.h"
#include "gdft/gdft_align.h"
#include "gdft_align.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_contract.h"
#include "gdft_hint.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include <math.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

/* Types, limits, and small helpers shared by every unit of the library.
 *
 * One thread owns one spatially compact grid block at a time: it screens shells, evaluates the basis, contracts
 * densities, evaluates the functional, and accumulates its results privately. BLAS runs single-threaded inside each
 * worker. libxc and CBLAS (ILP64) entry points are passed in as function pointers.
 */

#define INTERNAL __attribute__((visibility("hidden")))
#define MAX_ORDER 8 /* derivative order + 1 */
#define MAX_POWER 24 /* highest momentum + derivative order + 1 */
#define CHUNK 256 /* upper bound on points per block */
#define SIMD _Pragma("omp simd")
#define _XC_ALIGN __attribute__((aligned(GDFT_CACHE_LINE)))

static const double _XC_DENS_CUT = 1.0e-12;
static const double _XC_OCC_CUT = 1.0e-7;
static const double _XC_EXP_CUT = -87.0;
static const double _XC_VPOT_ROW_CUT = 1.0e-11;
static const double _XC_VPOT_INC_ROW_CUT = 1.0e-13;
static const double _XC_INC_DW_CUT = 1.0e-13;
static const double _XC_INC_DD_CUT = 1.0e-12;
static const double _XC_WT_SCALE_REF = 0.1;
static const double _XC_WT_SCALE_MIN = 1.0e-5;
static const double _XC_RHO_SKIP = 1.0e-14;
static const double _XC_CHOL_DIAG_NEG = -1.0e-12;
static const double _XC_CHOL_TOL = 1.0e-14;
static const double _XC_CHOL_NEG_TOL = -1.0e-11;
static const double _XC_DIST_INF = 1.0e300;
static const double _XC_FAR_R2 = 1.0e6;
enum {
    _XC_PAIR_OCC_NUM = 1,
    _XC_PAIR_OCC_DEN = 3,
    _XC_RUN_CAP = 512,
    _XC_MASK_CAP = 64,
    _XC_RADIAL_STK = 4,
    _XC_THR_CAP = 256,
    _TB = 8,
    _EXP_CACHE = 16
};

enum { LDA = 0,
    GGA = 1,
    MGGA = 2 }; /* quadrature level */

/* Block layout shared by every pass: grid blocks, their points, and an optional basis-value cache. */

static inline int64_t comp_cnt(int order) { return (order + 1) * (order + 2) * (order + 3) / 6; }

/* Shell screening, basis evaluation on a block of points, and the per-worker block evaluator. */

typedef struct {
    double *phi, *mono;
    int64_t *fns, *shs, *geom; /* geometric: functions of the screened shells */
} eval_t;

INTERNAL int64_t scr_blk(const gdft_xcbas *b, const double *xyz, int64_t np, int64_t *fns, int64_t *shs,
    int64_t *nshell);
INTERNAL void eval_blk(const gdft_xcbas *b, const double *xyz, int64_t np, int order, double *restrict phi,
    int64_t cs, int64_t fs, const int64_t *shs, int64_t nact_sh,
    double *restrict monos);
INTERNAL int eval_scr(eval_t *e, const gdft_xcbas *b, int order);
INTERNAL void blk_pts(const gdft_xcgrid *g, int64_t blk, double *xyz, int64_t *np);
INTERNAL const double *blk_bas(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t blk, int order, int64_t *na,
    int64_t *np);

/* Densities of one block. */

typedef struct {
    double *dsub, *x, *csub, *psi, *cmax;
    int64_t *cols;
} dens_t;

typedef struct {
    double rho[CHUNK], grad[3][CHUNK], tau[CHUNK];
} vals_t _XC_ALIGN;

INTERNAL void xc_gather(const double *d, int64_t n, const int64_t *fns, int64_t na, double *out);
INTERNAL int blk_dens(const gdft_blas *blas, const eval_t *e, dens_t *s, const double *phi, int64_t n, int64_t na,
    int64_t np, int level, const double *d, const double *d_row_max, double d_max, const double *occ, int64_t no,
    const uint64_t *occ_mask, int64_t occ_nw, vals_t *v);
INTERNAL int dens_scr(dens_t *s, int64_t n);

/* Functional component table, its kernels, and pointwise evaluation. */

typedef struct {
    double lda_ex, wigner, fermi, gamma, beta_over_gamma, curv, two_four_thirds;
} const_t;

typedef struct {
    double exc[CHUNK], vr[2 * CHUNK], vs[3 * CHUNK], vt[2 * CHUNK];
} deriv_t;

INTERNAL const_t consts(void);
INTERNAL void slater(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho,
    double *restrict exc, double *restrict vr);
INTERNAL void pw92(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho,
    double *restrict exc, double *restrict vr);
INTERNAL void pbe_x(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho,
    const double *sigma, double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void pbe_c(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho,
    const double *sigma, double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void pbe_xc_unpol(const const_t *k, int64_t np, double wx, double wc, const double *rho,
    const double *sigma, double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void pbe_xc_spin(const const_t *k, int64_t np, double wx, double wc, const double *rho,
    const double *sigma, double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void pbe_xc_spin_soa(const const_t *k, int64_t np, double wx, double wc, const double *restrict ra_in,
    const double *restrict rb_in, const double *restrict saa_in, const double *restrict sab_in,
    const double *restrict sbb_in, double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void b3lyp(const const_t *k, int64_t np, double wt, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void b3lyp_spin(const const_t *k, int64_t np, double wt, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs);
INTERNAL void r2scan_xc_unpol(const const_t *k, int64_t np, double wx, double wc,
    const double *rho, const double *sigma, const double *tau,
    double *restrict exc, double *restrict vr, double *restrict vs, double *restrict vt);
INTERNAL void r2scan_xc_spin(const const_t *k, int64_t np, double wx, double wc,
    const double *rho, const double *sigma, const double *tau,
    double *restrict exc, double *restrict vr, double *restrict vs, double *restrict vt);
INTERNAL void blk_xcfun(const gdft_xcfun *xc, const const_t *k, int64_t nspin, int level, int64_t np,
    const vals_t *v, deriv_t *d);

/* Weighted pointwise potentials of one block. */

/* Weighted potential of one block: v0 = w dF/drho, vg = w dF/dgrad, vt = w dF/dtau. */
typedef struct {
    double v0[CHUNK], vg[3][CHUNK], vt[CHUNK];
} wtd_t _XC_ALIGN;

INTERNAL void blk_wts(int64_t nspin, int64_t spin, int level, int64_t np, const double *w, const deriv_t *d,
    const vals_t *v, wtd_t *out);
INTERNAL void field_wts(const double *fields, int64_t npt, int64_t h0, int level, int64_t np, const double *w,
    wtd_t *out);

/* Arguments shared by the grid passes and the BLAS thread discipline around them. */

/* Arguments of every grid pass. */
typedef struct {
    const gdft_xcbas *basis;
    const gdft_xcgrid *grid;
    const gdft_xcfun *xc;
    const gdft_blas *blas;
    const_t k;
    int64_t nmat;
    int level;
    const double *dens, *fields;
    const double *d_row_max;
    double d_max;
    const double *const *occ;
    const int64_t *nocc;
    const uint64_t *occ_mask[2];
    int64_t occ_nwords[2];
    double *out, *parts;
    double *sums; /* (nthreads, GDFT_PAD_DBL) */
    int64_t stride;
    int64_t max_na, max_np;
    double dens_cut;
    int any_uncached;
    int thrs;
    _Alignas(GDFT_CACHELINE) int64_t next;
    _Alignas(GDFT_CACHELINE) int failed;
} pass_t;

INTERNAL void run_pass(pass_t *job, int nthreads, wrk_fn wrk);

/* Small dense helpers for the nuclear Hessian. */

/* out[i, f, p] = sum_k values[k, f, p] weights[i, k, p] over the leading ncomp components. */
void gdft_xc_combine(const double *restrict vals, int64_t ncomp, int64_t nf, int64_t np, const double *restrict wts, int64_t nitem,
    double *restrict out) {
    GDFT_SPAN_FN("xc");
    for (int64_t i = 0; i < nitem; i++)
        for (int64_t f = 0; f < nf; f++) {
            double *restrict tgt = out + (i * nf + f) * np;
            for (int64_t k = 0; k < ncomp; k++) {
                const double *restrict v = vals + (k * nf + f) * np;
                const double *restrict w = wts + (i * ncomp + k) * np;
                if (k == 0) {
                    SIMD for (int64_t p = 0; p < np; p++) tgt[p] = v[p] * w[p];
                } else {
                    SIMD for (int64_t p = 0; p < np; p++) tgt[p] += v[p] * w[p];
                }
            }
        }
}

/* target[ix_(indices, indices)] += block for every matrix of a stack. */
void gdft_xc_sadd(double *tgt, int64_t n, const int64_t *restrict idx, int64_t m, const double *blk,
    int64_t count) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("count", count);
    for (int64_t c = 0; c < count; c++)
        for (int64_t i = 0; i < m; i++) {
            double *row = tgt + (c * n + idx[i]) * n;
            const double *src = blk + (c * m + i) * m;
            for (int64_t j = 0; j < m; j++)
                row[idx[j]] += src[j];
        }
}

/* Densities, gradients, and kinetic-energy densities, per block and on the whole grid. */

/* The screened functions of a block come in runs of consecutive indices, so that gathers and scatters are contiguous
 * copies and additions instead of indexed accesses. */
static inline int64_t run_end(const int64_t *fns, int64_t na, int64_t r0) {
    int64_t r1 = r0 + 1;
    while (r1 < na && fns[r1] == fns[r1 - 1] + 1)
        r1++;
    return r1;
}

/* out[j] = row[fns[j]] */
static inline void gather_cols(const int64_t *restrict fns, int64_t na, const double *restrict row, double *restrict out) {
    for (int64_t r0 = 0, r1; r0 < na; r0 = r1) {
        r1 = run_end(fns, na, r0);
        const double *restrict src = row + fns[r0];
        double *restrict dst = out + r0;
        SIMD for (int64_t k = 0; k < r1 - r0; k++) dst[k] = src[k];
    }
}

/* row[fns[j]] += src[j] */
static inline void add_cols(const int64_t *restrict fns, int64_t na, const double *restrict src, double *restrict row) {
    for (int64_t r0 = 0, r1; r0 < na; r0 = r1) {
        r1 = run_end(fns, na, r0);
        double *restrict dst = row + fns[r0];
        const double *restrict add = src + r0;
        SIMD for (int64_t k = 0; k < r1 - r0; k++) dst[k] += add[k];
    }
}

/* out[i] = occ[fns[i]] for rows of no occupied coefficients */
static inline void occ_rows(const int64_t *fns, int64_t na, int64_t no, const double *occ, double *out) {
    for (int64_t i = 0; i < na; i++) {
        const double *restrict src = occ + fns[i] * no;
        double *restrict dst = out + i * no;
        SIMD for (int64_t k = 0; k < no; k++) dst[k] = src[k];
    }
}

/* Identify columns k of occ[fns[0..na-1], k] with max_r |C[r, k]| > tol; returns active column count. */
static int64_t occ_cols_active(const int64_t *restrict fns, int64_t na, int64_t no,
    const double *restrict occ, double tol, double *restrict cmax, int64_t *restrict cols) {
    memset(cmax, 0, (size_t)no * sizeof(double));
    for (int64_t r = 0; r < na; r++) {
        const double *restrict src = occ + fns[r] * no;
        SIMD for (int64_t k = 0; k < no; k++) {
            const double a = fabs(src[k]);
            if (a > cmax[k])
                cmax[k] = a;
        }
    }
    int64_t nact = 0;
    for (int64_t k = 0; k < no; k++)
        if (cmax[k] > tol)
            cols[nact++] = k;
    return nact;
}

/* Gather active rows fns[0..na-1] and compact columns with max_r |C[r, k]| > tol in-place in L1. */
static int64_t occ_rows_screen(const int64_t *restrict fns, int64_t na, int64_t no,
    const double *restrict occ, double tol, double *restrict out, double *restrict cmax, int64_t *restrict cols) {
    memset(cmax, 0, (size_t)no * sizeof(double));
    for (int64_t r = 0; r < na; r++) {
        const double *restrict src = occ + fns[r] * no;
        double *restrict dst = out + r * no;
        SIMD for (int64_t k = 0; k < no; k++) {
            const double v = src[k];
            dst[k] = v;
            const double a = fabs(v);
            if (a > cmax[k])
                cmax[k] = a;
        }
    }
    int64_t nact = 0;
    for (int64_t k = 0; k < no; k++)
        if (cmax[k] > tol)
            cols[nact++] = k;
    if (nact == 0)
        return 0;
    if (nact * 8 >= no * 7)
        return no;
    /* Collapse active column indices into contiguous runs (stored in cols + no) for vectorized memmove. */
    int64_t *restrict rinfo = cols + no;
    int64_t nrun = 0;
    for (int64_t j = 0; j < nact;) {
        int64_t s0 = cols[j], e0 = s0 + 1;
        j++;
        while (j < nact && cols[j] == e0) {
            e0++;
            j++;
        }
        rinfo[2 * nrun] = s0;
        rinfo[2 * nrun + 1] = e0 - s0;
        nrun++;
    }
    for (int64_t r = 0; r < na; r++) {
        const double *src = out + r * no;
        double *dst = out + r * nact;
        int64_t pos = 0;
        for (int64_t m = 0; m < nrun; m++) {
            const int64_t len = rinfo[2 * m + 1];
            memmove(dst + pos, src + rinfo[2 * m], (size_t)len * sizeof(double));
            pos += len;
        }
    }
    return nact;
}

/* Early-exit active column screening: returns -1 as soon as active count exceeds cap, else compacts active columns. */
static int64_t occ_rows_screen_cap(const int64_t *restrict fns, int64_t na, int64_t no,
    const double *restrict occ, double tol, int64_t cap, double *restrict out, double *restrict cmax, int64_t *restrict cols) {
    if (cap <= 0)
        return -1;
    memset(cmax, 0, (size_t)no * sizeof(double));
    for (int64_t r = 0; r < na; r++) {
        const double *restrict s = occ + fns[r] * no;
        SIMD for (int64_t k = 0; k < no; k++) {
            const double a = fabs(s[k]);
            if (a > cmax[k])
                cmax[k] = a;
        }
        if ((r == 3 || (r & 15) == 15) && r + 1 < na) {
            int64_t cnt = 0;
            for (int64_t k = 0; k < no; k++)
                cnt += (cmax[k] > tol);
            if (cnt > cap)
                return -1;
        }
    }
    int64_t nact = 0;
    for (int64_t k = 0; k < no; k++)
        if (cmax[k] > tol)
            cols[nact++] = k;
    if (nact == 0)
        return 0;
    if (nact > cap)
        return -1;
    if (nact == no) {
        for (int64_t r = 0; r < na; r++)
            memcpy(out + r * no, occ + fns[r] * no, (size_t)no * sizeof(double));
        return no;
    }
    int64_t *restrict rinfo = cols + no;
    int64_t nrun = 0;
    for (int64_t j = 0; j < nact;) {
        int64_t s0 = cols[j], e0 = s0 + 1;
        j++;
        while (j < nact && cols[j] == e0) {
            e0++;
            j++;
        }
        rinfo[2 * nrun] = s0;
        rinfo[2 * nrun + 1] = e0 - s0;
        nrun++;
    }
    for (int64_t r = 0; r < na; r++) {
        const double *s = occ + fns[r] * no;
        double *dst = out + r * nact;
        int64_t pos = 0;
        for (int64_t m = 0; m < nrun; m++) {
            const int64_t len = rinfo[2 * m + 1];
            memcpy(dst + pos, s + rinfo[2 * m], (size_t)len * sizeof(double));
            pos += len;
        }
    }
    return nact;
}

static inline int64_t xc_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (int64_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int64_t)((((x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL) * 0x0101010101010101ULL) >> 56);
#endif
}

static inline int64_t xc_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (int64_t)__builtin_ctzll(x);
#else
    int64_t n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static void occ_build_mask(int64_t n, int64_t no, const double *restrict occ, double tol, uint64_t *restrict mask) {
    const int64_t nw = (no + 63) >> 6;
    for (int64_t r = 0; r < n; r++) {
        const double *restrict row = occ + r * no;
        uint64_t *restrict dst = mask + r * nw;
        for (int64_t w = 0; w < nw; w++) {
            const int64_t k0 = w << 6;
            const int64_t k1 = k0 + 64 < no ? k0 + 64 : no;
            uint64_t bits = 0ULL;
            for (int64_t k = k0; k < k1; k++) {
                if (fabs(row[k]) > tol)
                    bits |= (1ULL << (k - k0));
            }
            dst[w] = bits;
        }
    }
}

static int64_t occ_mask_union(const int64_t *restrict fns, int64_t na, const uint64_t *restrict mask, int64_t nw,
    uint64_t *restrict umask) {
    if (nw == 1) {
        uint64_t m0 = 0ULL;
        for (int64_t r = 0; r < na; r++)
            m0 |= mask[fns[r]];
        umask[0] = m0;
        return xc_popcnt64(m0);
    }
    if (nw == 2) {
        uint64_t m0 = 0ULL, m1 = 0ULL;
        for (int64_t r = 0; r < na; r++) {
            const int64_t base = fns[r] << 1;
            m0 |= mask[base];
            m1 |= mask[base + 1];
        }
        umask[0] = m0;
        umask[1] = m1;
        return xc_popcnt64(m0) + xc_popcnt64(m1);
    }
    memset(umask, 0, (size_t)nw * sizeof(uint64_t));
    for (int64_t r = 0; r < na; r++) {
        const uint64_t *restrict src = mask + fns[r] * nw;
        for (int64_t w = 0; w < nw; w++)
            umask[w] |= src[w];
    }
    int64_t cnt = 0;
    for (int64_t w = 0; w < nw; w++)
        cnt += xc_popcnt64(umask[w]);
    return cnt;
}

static void occ_pack_masked(const int64_t *restrict fns, int64_t na, int64_t no, const double *restrict occ,
    const uint64_t *restrict umask, int64_t nw, int64_t nact, int64_t *restrict rinfo, double *restrict out,
    int64_t ld_out) {
    if (nact == no) {
        if (ld_out == no) {
            for (int64_t r = 0; r < na;) {
                const int64_t f0 = fns[r];
                int64_t r1 = r + 1;
                while (r1 < na && fns[r1] == f0 + (r1 - r))
                    r1++;
                memcpy(out + r * no, occ + f0 * no, (size_t)((r1 - r) * no) * sizeof(double));
                r = r1;
            }
        } else {
            for (int64_t r = 0; r < na; r++)
                memcpy(out + r * ld_out, occ + fns[r] * no, (size_t)no * sizeof(double));
        }
        return;
    }
    int64_t nrun = 0;
    int64_t cur_s = -1, cur_e = -1;
    for (int64_t w = 0; w < nw; w++) {
        uint64_t bits = umask[w];
        const int64_t base = w << 6;
        while (bits) {
            const int64_t b = xc_ctz64(bits);
            const int64_t k = base + b;
            bits &= bits - 1ULL;
            if (cur_s < 0) {
                cur_s = k;
                cur_e = k + 1;
            } else if (k == cur_e) {
                cur_e++;
            } else {
                rinfo[2 * nrun] = cur_s;
                rinfo[2 * nrun + 1] = cur_e - cur_s;
                nrun++;
                cur_s = k;
                cur_e = k + 1;
            }
        }
    }
    if (cur_s >= 0) {
        rinfo[2 * nrun] = cur_s;
        rinfo[2 * nrun + 1] = cur_e - cur_s;
        nrun++;
    }
    for (int64_t r = 0; r < na; r++) {
        const double *restrict s = occ + fns[r] * no;
        double *restrict dst = out + r * ld_out;
        int64_t pos = 0;
        for (int64_t m = 0; m < nrun; m++) {
            const int64_t len = rinfo[2 * m + 1];
            memcpy(dst + pos, s + rinfo[2 * m], (size_t)len * sizeof(double));
            pos += len;
        }
    }
}

/* Pivoted Cholesky localization of occupied factor C (n, no): produces L (n, r) with L L^T = C C^T. */
static int64_t localize_occ_chol(const gdft_blas *restrict blas, int64_t n, int64_t no,
    const double *restrict C, double *restrict L_out) {
    const gdft_mark mk = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    double *L_col = gdft_take((size_t)(no * n) * sizeof(double));
    double *g = gdft_take((size_t)n * sizeof(double));
    if (!diag || !L_col || !g) {
        gdft_arena_free(mk);
        return 0;
    }
    double tr = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double *restrict ci = C + i * no;
        double sum = 0.0;
        SIMD for (int64_t k = 0; k < no; k++) sum += ci[k] * ci[k];
        diag[i] = sum;
        tr += sum;
    }
    const double tol = 1.0e-14 * (tr > 1.0 ? tr : 1.0);
    int64_t r = 0;
    for (int64_t step = 0; step < no; step++) {
        int64_t piv = 0;
        double dmax = diag[0];
        for (int64_t i = 1; i < n; i++) {
            if (diag[i] > dmax) {
                dmax = diag[i];
                piv = i;
            }
        }
        if (dmax <= tol)
            break;
        (void)blas;
        const double *restrict cp = C + piv * no;
        for (int64_t i = 0; i < n; i++) {
            const double *restrict ci = C + i * no;
            double s = 0.0;
            SIMD for (int64_t k = 0; k < no; k++) s += ci[k] * cp[k];
            g[i] = s;
        }
        for (int64_t j = 0; j < r; j++) {
            const double scale = L_col[j * n + piv];
            if (scale == 0.0)
                continue;
            const double *restrict lj = L_col + j * n;
            SIMD for (int64_t i = 0; i < n; i++) g[i] -= scale * lj[i];
        }
        const double dp = g[piv];
        if (dp <= tol)
            break;
        const double inv_s = 1.0 / sqrt(dp);
        double *restrict lk = L_col + r * n;
        SIMD for (int64_t i = 0; i < n; i++) {
            const double v = g[i] * inv_s;
            lk[i] = v;
            const double dn = diag[i] - v * v;
            diag[i] = dn > 0.0 ? dn : 0.0;
        }
        diag[piv] = 0.0;
        r++;
    }
    for (int64_t i = 0; i < n; i++) {
        double *restrict dst = L_out + i * r;
        for (int64_t k = 0; k < r; k++)
            dst[k] = L_col[k * n + i];
    }
    gdft_arena_free(mk);
    return r;
}

/* Pivoted Cholesky directly on symmetric PSD density matrix D (n x n); returns rank r <= max_r or 0 if indefinite/high-rank. */
static int64_t localize_dens_chol(int64_t n, const double *restrict D, int64_t max_r, double *restrict L_out) {
    if (max_r <= 0 || max_r > n)
        return 0;
    const gdft_mark mk = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    double *L_col = gdft_take((size_t)(max_r * n) * sizeof(double));
    double *g = gdft_take((size_t)n * sizeof(double));
    if (!diag || !L_col || !g) {
        gdft_arena_free(mk);
        return 0;
    }
    double tr = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double d = D[i * n + i];
        if (d < _XC_CHOL_DIAG_NEG) {
            gdft_arena_free(mk);
            return 0;
        }
        diag[i] = d > 0.0 ? d : 0.0;
        tr += diag[i];
    }
    const double tol = _XC_CHOL_TOL * (tr > 1.0 ? tr : 1.0);
    const double neg_tol = _XC_CHOL_NEG_TOL * (tr > 1.0 ? tr : 1.0);
    int64_t r = 0;
    while (1) {
        int64_t piv = 0;
        double dmax = diag[0];
        for (int64_t i = 1; i < n; i++) {
            if (diag[i] > dmax) {
                dmax = diag[i];
                piv = i;
            }
        }
        if (dmax <= tol)
            break;
        if (r >= max_r) {
            gdft_arena_free(mk);
            return 0;
        }
        const double *restrict drow = D + piv * n;
        SIMD for (int64_t i = 0; i < n; i++) g[i] = drow[i];
        for (int64_t j = 0; j < r; j++) {
            const double scale = L_col[j * n + piv];
            if (scale == 0.0)
                continue;
            const double *restrict lj = L_col + j * n;
            SIMD for (int64_t i = 0; i < n; i++) g[i] -= scale * lj[i];
        }
        const double dp = g[piv];
        if (dp <= tol) {
            if (dp < neg_tol) {
                gdft_arena_free(mk);
                return 0;
            }
            diag[piv] = 0.0;
            continue;
        }
        const double inv_s = 1.0 / sqrt(dp);
        double *restrict lk = L_col + r * n;
        int bad = 0;
        for (int64_t i = 0; i < n; i++) {
            const double v = g[i] * inv_s;
            lk[i] = v;
            const double dn = diag[i] - v * v;
            if (dn < neg_tol)
                bad = 1;
            diag[i] = dn > 0.0 ? dn : 0.0;
        }
        if (bad) {
            gdft_arena_free(mk);
            return 0;
        }
        diag[piv] = 0.0;
        r++;
    }
    /* Verify residual Frobenius/max error on a fast trace/diagonal check already passed; transpose L_col -> L_out. */
    for (int64_t i = 0; i < n; i++) {
        double *restrict dst = L_out + i * r;
        for (int64_t k = 0; k < r; k++)
            dst[k] = L_col[k * n + i];
    }
    gdft_arena_free(mk);
    return r;
}

static int64_t fn_runs(const int64_t *restrict fns, int64_t na, int64_t *restrict r0, int64_t *restrict rlen) {
    int64_t nr = 0;
    for (int64_t i = 0; i < na;) {
        const int64_t e = run_end(fns, na, i);
        r0[nr] = i;
        rlen[nr] = e - i;
        nr++;
        i = e;
    }
    return nr;
}

static void scatter_square(const int64_t *restrict fns, int64_t na, int64_t n, const double *blk, double *tgt) {
    int64_t r0_stk[_XC_RUN_CAP], rlen_stk[_XC_RUN_CAP];
    int64_t *rbuf = na <= _XC_RUN_CAP ? NULL : (int64_t *)iscr(13, 2 * na);
    if (na > _XC_RUN_CAP && !rbuf) {
        for (int64_t i = 0; i < na; i++) {
            double *restrict row = tgt + fns[i] * n;
            const double *restrict src = blk + i * na;
            for (int64_t j = 0; j < na; j++) row[fns[j]] += src[j];
        }
        return;
    }
    int64_t *r0 = rbuf ? rbuf : r0_stk;
    int64_t *rlen = rbuf ? rbuf + na : rlen_stk;
    const int64_t nr = fn_runs(fns, na, r0, rlen);
    for (int64_t i = 0; i < na; i++) {
        double *restrict row = tgt + fns[i] * n;
        const double *restrict src = blk + i * na;
        for (int64_t r = 0; r < nr; r++) {
            const int64_t j0 = r0[r], len = rlen[r];
            double *restrict dst = row + fns[j0];
            const double *restrict s = src + j0;
            SIMD for (int64_t k = 0; k < len; k++) dst[k] += s[k];
        }
    }
}

static void scatter_lower(const int64_t *restrict fns, int64_t na, int64_t n, const double *blk, double *tgt) {
    int64_t r0_stk[_XC_RUN_CAP], rlen_stk[_XC_RUN_CAP];
    int64_t *rbuf = na <= _XC_RUN_CAP ? NULL : (int64_t *)iscr(13, 2 * na);
    if (na > _XC_RUN_CAP && !rbuf) {
        for (int64_t i = 0; i < na; i++) {
            double *restrict row = tgt + fns[i] * n;
            const double *restrict src = blk + i * na;
            for (int64_t j = 0; j <= i; j++) row[fns[j]] += src[j];
        }
        return;
    }
    int64_t *r0 = rbuf ? rbuf : r0_stk;
    int64_t *rlen = rbuf ? rbuf + na : rlen_stk;
    const int64_t nr = fn_runs(fns, na, r0, rlen);
    for (int64_t i = 0; i < na; i++) {
        double *restrict row = tgt + fns[i] * n;
        const double *restrict src = blk + i * na;
        for (int64_t r = 0; r < nr && r0[r] <= i; r++) {
            const int64_t j0 = r0[r];
            const int64_t len = (j0 + rlen[r] <= i + 1) ? rlen[r] : (i + 1 - j0);
            double *restrict dst = row + fns[j0];
            const double *restrict s = src + j0;
            SIMD for (int64_t k = 0; k < len; k++) dst[k] += s[k];
        }
    }
}

/* Cache-blocked in-place lower-triangle symmetrization: blk[i, j] += blk[j, i] for i >= j. */
static void sym_lower_add(double *restrict blk, int64_t na) {
    for (int64_t bi = 0; bi < na; bi += _TB) {
        const int64_t imax = bi + _TB < na ? bi + _TB : na;
        for (int64_t bj = 0; bj < bi; bj += _TB) {
            double tr[_TB][_TB] _XC_ALIGN;
            for (int64_t tj = 0; tj < _TB; tj++) {
                const double *restrict src = blk + (bj + tj) * na + bi;
                for (int64_t ti = 0; ti < imax - bi; ti++)
                    tr[ti][tj] = src[ti];
            }
            for (int64_t ti = 0; ti < imax - bi; ti++) {
                double *restrict dst = blk + (bi + ti) * na + bj;
                const double *restrict t = tr[ti];
                SIMD for (int64_t tj = 0; tj < _TB; tj++) dst[tj] += t[tj];
            }
        }
        for (int64_t i = bi; i < imax; i++) {
            double *restrict ri = blk + i * na;
            for (int64_t j = bi; j <= i; j++)
                ri[j] += blk[j * na + i];
        }
    }
}

/* Fused cache-blocked lower-triangle symmetrization and accumulation into full n x n target. */

static inline void sym_tile4x4_add(const double *restrict lo0, const double *restrict lo1,
    const double *restrict lo2, const double *restrict lo3,
    const double *restrict up0, const double *restrict up1,
    const double *restrict up2, const double *restrict up3,
    double *restrict d0, double *restrict d1, double *restrict d2, double *restrict d3) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t u0a = vld1q_f64(up0), u0b = vld1q_f64(up0 + 2);
    const float64x2_t u1a = vld1q_f64(up1), u1b = vld1q_f64(up1 + 2);
    const float64x2_t u2a = vld1q_f64(up2), u2b = vld1q_f64(up2 + 2);
    const float64x2_t u3a = vld1q_f64(up3), u3b = vld1q_f64(up3 + 2);
    const float64x2_t t0a = vtrn1q_f64(u0a, u1a), t1a = vtrn2q_f64(u0a, u1a);
    const float64x2_t t0b = vtrn1q_f64(u2a, u3a), t1b = vtrn2q_f64(u2a, u3a);
    const float64x2_t t2a = vtrn1q_f64(u0b, u1b), t3a = vtrn2q_f64(u0b, u1b);
    const float64x2_t t2b = vtrn1q_f64(u2b, u3b), t3b = vtrn2q_f64(u2b, u3b);
    vst1q_f64(d0, vaddq_f64(vld1q_f64(d0), vaddq_f64(vld1q_f64(lo0), t0a)));
    vst1q_f64(d0 + 2, vaddq_f64(vld1q_f64(d0 + 2), vaddq_f64(vld1q_f64(lo0 + 2), t0b)));
    vst1q_f64(d1, vaddq_f64(vld1q_f64(d1), vaddq_f64(vld1q_f64(lo1), t1a)));
    vst1q_f64(d1 + 2, vaddq_f64(vld1q_f64(d1 + 2), vaddq_f64(vld1q_f64(lo1 + 2), t1b)));
    vst1q_f64(d2, vaddq_f64(vld1q_f64(d2), vaddq_f64(vld1q_f64(lo2), t2a)));
    vst1q_f64(d2 + 2, vaddq_f64(vld1q_f64(d2 + 2), vaddq_f64(vld1q_f64(lo2 + 2), t2b)));
    vst1q_f64(d3, vaddq_f64(vld1q_f64(d3), vaddq_f64(vld1q_f64(lo3), t3a)));
    vst1q_f64(d3 + 2, vaddq_f64(vld1q_f64(d3 + 2), vaddq_f64(vld1q_f64(lo3 + 2), t3b)));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d u0 = _mm256_loadu_pd(up0), u1 = _mm256_loadu_pd(up1);
    const __m256d u2 = _mm256_loadu_pd(up2), u3 = _mm256_loadu_pd(up3);
    const __m256d a0 = _mm256_unpacklo_pd(u0, u1), a1 = _mm256_unpackhi_pd(u0, u1);
    const __m256d a2 = _mm256_unpacklo_pd(u2, u3), a3 = _mm256_unpackhi_pd(u2, u3);
    const __m256d t0 = _mm256_permute2f128_pd(a0, a2, 0x20);
    const __m256d t1 = _mm256_permute2f128_pd(a1, a3, 0x20);
    const __m256d t2 = _mm256_permute2f128_pd(a0, a2, 0x31);
    const __m256d t3 = _mm256_permute2f128_pd(a1, a3, 0x31);
    _mm256_storeu_pd(d0, _mm256_add_pd(_mm256_loadu_pd(d0), _mm256_add_pd(_mm256_loadu_pd(lo0), t0)));
    _mm256_storeu_pd(d1, _mm256_add_pd(_mm256_loadu_pd(d1), _mm256_add_pd(_mm256_loadu_pd(lo1), t1)));
    _mm256_storeu_pd(d2, _mm256_add_pd(_mm256_loadu_pd(d2), _mm256_add_pd(_mm256_loadu_pd(lo2), t2)));
    _mm256_storeu_pd(d3, _mm256_add_pd(_mm256_loadu_pd(d3), _mm256_add_pd(_mm256_loadu_pd(lo3), t3)));
#else
    d0[0] += lo0[0] + up0[0]; d0[1] += lo0[1] + up1[0]; d0[2] += lo0[2] + up2[0]; d0[3] += lo0[3] + up3[0];
    d1[0] += lo1[0] + up0[1]; d1[1] += lo1[1] + up1[1]; d1[2] += lo1[2] + up2[1]; d1[3] += lo1[3] + up3[1];
    d2[0] += lo2[0] + up0[2]; d2[1] += lo2[1] + up1[2]; d2[2] += lo2[2] + up2[2]; d2[3] += lo2[3] + up3[2];
    d3[0] += lo3[0] + up0[3]; d3[1] += lo3[1] + up1[3]; d3[2] += lo3[2] + up2[3]; d3[3] += lo3[3] + up3[3];
#endif
}

static void scatter_sym_lower_full(int64_t n, const double *restrict blk, double *restrict tgt) {
    for (int64_t bi = 0; bi < n; bi += _TB) {
        const int64_t imax = bi + _TB < n ? bi + _TB : n;
        if (imax - bi == _TB) {
            for (int64_t bj = 0; bj < bi; bj += _TB) {
                for (int64_t si = 0; si < _TB; si += 4) {
                    for (int64_t sj = 0; sj < _TB; sj += 4) {
                        const int64_t ri = bi + si, rj = bj + sj;
                        sym_tile4x4_add(
                            blk + ri * n + rj, blk + (ri + 1) * n + rj, blk + (ri + 2) * n + rj, blk + (ri + 3) * n + rj,
                            blk + rj * n + ri, blk + (rj + 1) * n + ri, blk + (rj + 2) * n + ri, blk + (rj + 3) * n + ri,
                            tgt + ri * n + rj, tgt + (ri + 1) * n + rj, tgt + (ri + 2) * n + rj, tgt + (ri + 3) * n + rj);
                    }
                }
            }
        } else {
            for (int64_t bj = 0; bj < bi; bj += _TB) {
                double tr[_TB][_TB] _XC_ALIGN;
                for (int64_t tj = 0; tj < _TB; tj++) {
                    const double *restrict src = blk + (bj + tj) * n + bi;
                    for (int64_t ti = 0; ti < imax - bi; ti++)
                        tr[ti][tj] = src[ti];
                }
                for (int64_t ti = 0; ti < imax - bi; ti++) {
                    double *restrict dst = tgt + (bi + ti) * n + bj;
                    const double *restrict lo = blk + (bi + ti) * n + bj;
                    const double *restrict t = tr[ti];
                    SIMD for (int64_t tj = 0; tj < _TB; tj++) dst[tj] += lo[tj] + t[tj];
                }
            }
        }
        for (int64_t i = bi; i < imax; i++) {
            double *restrict dst = tgt + i * n;
            const double *restrict ri = blk + i * n;
            for (int64_t j = bi; j <= i; j++)
                dst[j] += ri[j] + blk[j * n + i];
        }
    }
}

/* Fused cache-blocked lower-triangle symmetrization and scatter into n x n target. */
static void scatter_sym_lower(const int64_t *restrict fns, int64_t na, int64_t n, const double *restrict blk,
    double *restrict tgt) {
    for (int64_t bi = 0; bi < na; bi += _TB) {
        const int64_t imax = bi + _TB < na ? bi + _TB : na;
        const int full_i = (imax - bi == _TB);
        for (int64_t bj = 0; bj < bi; bj += _TB) {
            const int64_t fj0 = fns[bj];
            if (full_i && fns[bj + _TB - 1] == fj0 + _TB - 1) {
                for (int64_t si = 0; si < _TB; si += 4) {
                    const int64_t ri = bi + si;
                    double *d0 = tgt + fns[ri] * n + fj0;
                    double *d1 = tgt + fns[ri + 1] * n + fj0;
                    double *d2 = tgt + fns[ri + 2] * n + fj0;
                    double *d3 = tgt + fns[ri + 3] * n + fj0;
                    sym_tile4x4_add(
                        blk + ri * na + bj, blk + (ri + 1) * na + bj, blk + (ri + 2) * na + bj, blk + (ri + 3) * na + bj,
                        blk + bj * na + ri, blk + (bj + 1) * na + ri, blk + (bj + 2) * na + ri, blk + (bj + 3) * na + ri,
                        d0, d1, d2, d3);
                    sym_tile4x4_add(
                        blk + ri * na + bj + 4, blk + (ri + 1) * na + bj + 4, blk + (ri + 2) * na + bj + 4, blk + (ri + 3) * na + bj + 4,
                        blk + (bj + 4) * na + ri, blk + (bj + 5) * na + ri, blk + (bj + 6) * na + ri, blk + (bj + 7) * na + ri,
                        d0 + 4, d1 + 4, d2 + 4, d3 + 4);
                }
            } else {
                double tr[_TB][_TB] _XC_ALIGN;
                for (int64_t tj = 0; tj < _TB; tj++) {
                    const double *restrict src = blk + (bj + tj) * na + bi;
                    for (int64_t ti = 0; ti < imax - bi; ti++)
                        tr[ti][tj] = src[ti];
                }
                if (fns[bj + _TB - 1] == fj0 + _TB - 1) {
                    for (int64_t ti = 0; ti < imax - bi; ti++) {
                        double *restrict dst = tgt + fns[bi + ti] * n + fj0;
                        const double *restrict lo = blk + (bi + ti) * na + bj;
                        const double *restrict t = tr[ti];
                        SIMD for (int64_t tj = 0; tj < _TB; tj++) dst[tj] += lo[tj] + t[tj];
                    }
                } else {
                    for (int64_t ti = 0; ti < imax - bi; ti++) {
                        double *restrict row = tgt + fns[bi + ti] * n;
                        const double *restrict lo = blk + (bi + ti) * na + bj;
                        const double *restrict t = tr[ti];
                        for (int64_t tj = 0; tj < _TB; tj++)
                            row[fns[bj + tj]] += lo[tj] + t[tj];
                    }
                }
            }
        }
        for (int64_t i = bi; i < imax; i++) {
            double *restrict row = tgt + fns[i] * n;
            const double *restrict ri = blk + i * na;
            for (int64_t j = bi; j <= i; j++)
                row[fns[j]] += ri[j] + blk[j * na + i];
        }
    }
}

static void xc_gather_rect(const double *d, int64_t n, const int64_t *restrict rfns, int64_t nr_rows,
    const int64_t *restrict cfns, int64_t nc_cols, double *out) {
    int64_t r0_stk[_XC_RUN_CAP], rlen_stk[_XC_RUN_CAP];
    int64_t *rbuf = nc_cols <= _XC_RUN_CAP ? NULL : (int64_t *)iscr(13, 2 * nc_cols);
    if (nc_cols > _XC_RUN_CAP && !rbuf) {
        for (int64_t i = 0; i < nr_rows; i++) {
            const double *restrict row = d + rfns[i] * n;
            double *restrict dst = out + i * nc_cols;
            for (int64_t j = 0; j < nc_cols; j++) dst[j] = row[cfns[j]];
        }
        return;
    }
    int64_t *r0 = rbuf ? rbuf : r0_stk;
    int64_t *rlen = rbuf ? rbuf + nc_cols : rlen_stk;
    const int64_t nr = fn_runs(cfns, nc_cols, r0, rlen);
    for (int64_t i = 0; i < nr_rows; i++) {
        const double *restrict row = d + rfns[i] * n;
        double *restrict dst = out + i * nc_cols;
        for (int64_t r = 0; r < nr; r++) {
            const int64_t j0 = r0[r], len = rlen[r];
            const double *restrict s = row + cfns[j0];
            double *restrict o = dst + j0;
            SIMD for (int64_t k = 0; k < len; k++) o[k] = s[k];
        }
    }
}

static void xc_gather_pair_rect(const double *d0, const double *d1, int64_t n, const int64_t *restrict rfns,
    int64_t nr_rows, const int64_t *restrict cfns, int64_t nc_cols, double *out0, double *out1) {
    int64_t r0_stk[_XC_RUN_CAP], rlen_stk[_XC_RUN_CAP];
    int64_t *rbuf = nc_cols <= _XC_RUN_CAP ? NULL : (int64_t *)iscr(13, 2 * nc_cols);
    if (nc_cols > _XC_RUN_CAP && !rbuf) {
        for (int64_t i = 0; i < nr_rows; i++) {
            const int64_t fi = rfns[i] * n;
            const double *restrict row0 = d0 + fi, *restrict row1 = d1 + fi;
            double *restrict dst0 = out0 + i * nc_cols, *restrict dst1 = out1 + i * nc_cols;
            for (int64_t j = 0; j < nc_cols; j++) {
                dst0[j] = row0[cfns[j]];
                dst1[j] = row1[cfns[j]];
            }
        }
        return;
    }
    int64_t *r0 = rbuf ? rbuf : r0_stk;
    int64_t *rlen = rbuf ? rbuf + nc_cols : rlen_stk;
    const int64_t nr = fn_runs(cfns, nc_cols, r0, rlen);
    for (int64_t i = 0; i < nr_rows; i++) {
        const int64_t fi = rfns[i] * n;
        const double *restrict row0 = d0 + fi, *restrict row1 = d1 + fi;
        double *restrict dst0 = out0 + i * nc_cols, *restrict dst1 = out1 + i * nc_cols;
        for (int64_t r = 0; r < nr; r++) {
            const int64_t j0 = r0[r], len = rlen[r], fj = cfns[j0];
            const double *restrict s0 = row0 + fj, *restrict s1 = row1 + fj;
            double *restrict o0 = dst0 + j0, *restrict o1 = dst1 + j0;
            SIMD for (int64_t k = 0; k < len; k++) { o0[k] = s0[k]; o1[k] = s1[k]; }
        }
    }
}

void xc_gather(const double *d, int64_t n, const int64_t *restrict fns, int64_t na, double *out) {
    xc_gather_rect(d, n, fns, na, fns, na, out);
}

static void xc_rho_sq_accum(int64_t no, int64_t np, const double *restrict psi, double *restrict rho) {
    int64_t i = 0;
    for (; i + 4 <= no; i += 4) {
        const double *restrict p0 = psi + i * np, *restrict p1 = p0 + np, *restrict p2 = p1 + np, *restrict p3 = p2 + np;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; p + 4 <= np; p += 4) {
            float64x2_t r0 = vld1q_f64(rho + p), r1 = vld1q_f64(rho + p + 2);
            float64x2_t a0 = vld1q_f64(p0 + p), a1 = vld1q_f64(p0 + p + 2);
            float64x2_t b0 = vld1q_f64(p1 + p), b1 = vld1q_f64(p1 + p + 2);
            float64x2_t c0 = vld1q_f64(p2 + p), c1 = vld1q_f64(p2 + p + 2);
            float64x2_t d0 = vld1q_f64(p3 + p), d1 = vld1q_f64(p3 + p + 2);
            r0 = vfmaq_f64(r0, a0, a0); r1 = vfmaq_f64(r1, a1, a1);
            r0 = vfmaq_f64(r0, b0, b0); r1 = vfmaq_f64(r1, b1, b1);
            r0 = vfmaq_f64(r0, c0, c0); r1 = vfmaq_f64(r1, c1, c1);
            r0 = vfmaq_f64(r0, d0, d0); r1 = vfmaq_f64(r1, d1, d1);
            vst1q_f64(rho + p, r0); vst1q_f64(rho + p + 2, r1);
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= np; p += 4) {
            __m256d r0 = _mm256_loadu_pd(rho + p);
            __m256d a0 = _mm256_loadu_pd(p0 + p), b0 = _mm256_loadu_pd(p1 + p);
            __m256d c0 = _mm256_loadu_pd(p2 + p), d0 = _mm256_loadu_pd(p3 + p);
            r0 = _mm256_fmadd_pd(a0, a0, r0);
            r0 = _mm256_fmadd_pd(b0, b0, r0);
            r0 = _mm256_fmadd_pd(c0, c0, r0);
            r0 = _mm256_fmadd_pd(d0, d0, r0);
            _mm256_storeu_pd(rho + p, r0);
        }
#endif
        for (; p < np; p++)
            rho[p] += p0[p] * p0[p] + p1[p] * p1[p] + p2[p] * p2[p] + p3[p] * p3[p];
    }
    for (; i < no; i++) {
        const double *restrict p0 = psi + i * np;
        SIMD for (int64_t p = 0; p < np; p++) rho[p] += p0[p] * p0[p];
    }
}

static void xc_gga_grad_accum(int64_t na, int64_t np, const double *restrict x, const double *restrict gxb,
    const double *restrict gyb, const double *restrict gzb, double *restrict gx_out, double *restrict gy_out,
    double *restrict gz_out) {
    int64_t r = 0;
    for (; r + 4 <= na; r += 4) {
        const double *restrict x0 = x + r * np, *restrict x1 = x0 + np, *restrict x2 = x1 + np, *restrict x3 = x2 + np;
        const double *restrict gx0 = gxb + r * np, *restrict gx1 = gx0 + np, *restrict gx2 = gx1 + np, *restrict gx3 = gx2 + np;
        const double *restrict gy0 = gyb + r * np, *restrict gy1 = gy0 + np, *restrict gy2 = gy1 + np, *restrict gy3 = gy2 + np;
        const double *restrict gz0 = gzb + r * np, *restrict gz1 = gz0 + np, *restrict gz2 = gz1 + np, *restrict gz3 = gz2 + np;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; p + 2 <= np; p += 2) {
            const float64x2_t a0 = vld1q_f64(x0 + p), a1 = vld1q_f64(x1 + p);
            const float64x2_t a2 = vld1q_f64(x2 + p), a3 = vld1q_f64(x3 + p);
            float64x2_t vx = vld1q_f64(gx_out + p), vy = vld1q_f64(gy_out + p), vz = vld1q_f64(gz_out + p);
            vx = vfmaq_f64(vx, a0, vld1q_f64(gx0 + p));
            vy = vfmaq_f64(vy, a0, vld1q_f64(gy0 + p));
            vz = vfmaq_f64(vz, a0, vld1q_f64(gz0 + p));
            vx = vfmaq_f64(vx, a1, vld1q_f64(gx1 + p));
            vy = vfmaq_f64(vy, a1, vld1q_f64(gy1 + p));
            vz = vfmaq_f64(vz, a1, vld1q_f64(gz1 + p));
            vx = vfmaq_f64(vx, a2, vld1q_f64(gx2 + p));
            vy = vfmaq_f64(vy, a2, vld1q_f64(gy2 + p));
            vz = vfmaq_f64(vz, a2, vld1q_f64(gz2 + p));
            vx = vfmaq_f64(vx, a3, vld1q_f64(gx3 + p));
            vy = vfmaq_f64(vy, a3, vld1q_f64(gy3 + p));
            vz = vfmaq_f64(vz, a3, vld1q_f64(gz3 + p));
            vst1q_f64(gx_out + p, vx);
            vst1q_f64(gy_out + p, vy);
            vst1q_f64(gz_out + p, vz);
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= np; p += 4) {
            const __m256d a0 = _mm256_loadu_pd(x0 + p), a1 = _mm256_loadu_pd(x1 + p);
            const __m256d a2 = _mm256_loadu_pd(x2 + p), a3 = _mm256_loadu_pd(x3 + p);
            __m256d vx = _mm256_loadu_pd(gx_out + p), vy = _mm256_loadu_pd(gy_out + p), vz = _mm256_loadu_pd(gz_out + p);
            vx = _mm256_fmadd_pd(a0, _mm256_loadu_pd(gx0 + p), vx);
            vy = _mm256_fmadd_pd(a0, _mm256_loadu_pd(gy0 + p), vy);
            vz = _mm256_fmadd_pd(a0, _mm256_loadu_pd(gz0 + p), vz);
            vx = _mm256_fmadd_pd(a1, _mm256_loadu_pd(gx1 + p), vx);
            vy = _mm256_fmadd_pd(a1, _mm256_loadu_pd(gy1 + p), vy);
            vz = _mm256_fmadd_pd(a1, _mm256_loadu_pd(gz1 + p), vz);
            vx = _mm256_fmadd_pd(a2, _mm256_loadu_pd(gx2 + p), vx);
            vy = _mm256_fmadd_pd(a2, _mm256_loadu_pd(gy2 + p), vy);
            vz = _mm256_fmadd_pd(a2, _mm256_loadu_pd(gz2 + p), vz);
            vx = _mm256_fmadd_pd(a3, _mm256_loadu_pd(gx3 + p), vx);
            vy = _mm256_fmadd_pd(a3, _mm256_loadu_pd(gy3 + p), vy);
            vz = _mm256_fmadd_pd(a3, _mm256_loadu_pd(gz3 + p), vz);
            _mm256_storeu_pd(gx_out + p, vx);
            _mm256_storeu_pd(gy_out + p, vy);
            _mm256_storeu_pd(gz_out + p, vz);
        }
#endif
        for (; p < np; p++) {
            const double a0 = x0[p], a1 = x1[p], a2 = x2[p], a3 = x3[p];
            gx_out[p] += a0 * gx0[p] + a1 * gx1[p] + a2 * gx2[p] + a3 * gx3[p];
            gy_out[p] += a0 * gy0[p] + a1 * gy1[p] + a2 * gy2[p] + a3 * gy3[p];
            gz_out[p] += a0 * gz0[p] + a1 * gz1[p] + a2 * gz2[p] + a3 * gz3[p];
        }
    }
    for (; r < na; r++) {
        const double *restrict xr = x + r * np;
        const double *restrict gx = gxb + r * np, *restrict gy = gyb + r * np, *restrict gz = gzb + r * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double a0 = xr[p];
            gx_out[p] += a0 * gx[p];
            gy_out[p] += a0 * gy[p];
            gz_out[p] += a0 * gz[p];
        }
    }
}

static void xc_gga_pair_grad_accum(int64_t na, int64_t np, const double *restrict x0_base, const double *restrict x1_base,
    const double *restrict gxb, const double *restrict gyb, const double *restrict gzb, double *restrict g0x,
    double *restrict g0y, double *restrict g0z, double *restrict g1x, double *restrict g1y, double *restrict g1z) {
    int64_t r = 0;
    for (; r + 2 <= na; r += 2) {
        const double *restrict a0 = x0_base + r * np, *restrict a1 = a0 + np;
        const double *restrict b0 = x1_base + r * np, *restrict b1 = b0 + np;
        const double *restrict gx0 = gxb + r * np, *restrict gx1 = gx0 + np;
        const double *restrict gy0 = gyb + r * np, *restrict gy1 = gy0 + np;
        const double *restrict gz0 = gzb + r * np, *restrict gz1 = gz0 + np;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; p + 2 <= np; p += 2) {
            const float64x2_t xa0 = vld1q_f64(a0 + p), xa1 = vld1q_f64(a1 + p);
            const float64x2_t xb0 = vld1q_f64(b0 + p), xb1 = vld1q_f64(b1 + p);
            const float64x2_t vgx0 = vld1q_f64(gx0 + p), vgx1 = vld1q_f64(gx1 + p);
            const float64x2_t vgy0 = vld1q_f64(gy0 + p), vgy1 = vld1q_f64(gy1 + p);
            const float64x2_t vgz0 = vld1q_f64(gz0 + p), vgz1 = vld1q_f64(gz1 + p);
            vst1q_f64(g0x + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g0x + p), vgx0, xa0), vgx1, xa1));
            vst1q_f64(g0y + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g0y + p), vgy0, xa0), vgy1, xa1));
            vst1q_f64(g0z + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g0z + p), vgz0, xa0), vgz1, xa1));
            vst1q_f64(g1x + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g1x + p), vgx0, xb0), vgx1, xb1));
            vst1q_f64(g1y + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g1y + p), vgy0, xb0), vgy1, xb1));
            vst1q_f64(g1z + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g1z + p), vgz0, xb0), vgz1, xb1));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= np; p += 4) {
            const __m256d xa0 = _mm256_loadu_pd(a0 + p), xa1 = _mm256_loadu_pd(a1 + p);
            const __m256d xb0 = _mm256_loadu_pd(b0 + p), xb1 = _mm256_loadu_pd(b1 + p);
            const __m256d vgx0 = _mm256_loadu_pd(gx0 + p), vgx1 = _mm256_loadu_pd(gx1 + p);
            const __m256d vgy0 = _mm256_loadu_pd(gy0 + p), vgy1 = _mm256_loadu_pd(gy1 + p);
            const __m256d vgz0 = _mm256_loadu_pd(gz0 + p), vgz1 = _mm256_loadu_pd(gz1 + p);
            _mm256_storeu_pd(g0x + p, _mm256_fmadd_pd(vgx1, xa1, _mm256_fmadd_pd(vgx0, xa0, _mm256_loadu_pd(g0x + p))));
            _mm256_storeu_pd(g0y + p, _mm256_fmadd_pd(vgy1, xa1, _mm256_fmadd_pd(vgy0, xa0, _mm256_loadu_pd(g0y + p))));
            _mm256_storeu_pd(g0z + p, _mm256_fmadd_pd(vgz1, xa1, _mm256_fmadd_pd(vgz0, xa0, _mm256_loadu_pd(g0z + p))));
            _mm256_storeu_pd(g1x + p, _mm256_fmadd_pd(vgx1, xb1, _mm256_fmadd_pd(vgx0, xb0, _mm256_loadu_pd(g1x + p))));
            _mm256_storeu_pd(g1y + p, _mm256_fmadd_pd(vgy1, xb1, _mm256_fmadd_pd(vgy0, xb0, _mm256_loadu_pd(g1y + p))));
            _mm256_storeu_pd(g1z + p, _mm256_fmadd_pd(vgz1, xb1, _mm256_fmadd_pd(vgz0, xb0, _mm256_loadu_pd(g1z + p))));
        }
#endif
        for (; p < np; p++) {
            const double xa0 = a0[p], xa1 = a1[p], xb0 = b0[p], xb1 = b1[p];
            g0x[p] += gx0[p] * xa0 + gx1[p] * xa1;
            g0y[p] += gy0[p] * xa0 + gy1[p] * xa1;
            g0z[p] += gz0[p] * xa0 + gz1[p] * xa1;
            g1x[p] += gx0[p] * xb0 + gx1[p] * xb1;
            g1y[p] += gy0[p] * xb0 + gy1[p] * xb1;
            g1z[p] += gz0[p] * xb0 + gz1[p] * xb1;
        }
    }
    for (; r < na; r++) {
        const double *restrict a0 = x0_base + r * np, *restrict b0 = x1_base + r * np;
        const double *restrict gx0 = gxb + r * np, *restrict gy0 = gyb + r * np, *restrict gz0 = gzb + r * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double xa0 = a0[p], xb0 = b0[p];
            g0x[p] += gx0[p] * xa0; g0y[p] += gy0[p] * xa0; g0z[p] += gz0[p] * xa0;
            g1x[p] += gx0[p] * xb0; g1y[p] += gy0[p] * xb0; g1z[p] += gz0[p] * xb0;
        }
    }
}

static void xc_gga_rho_grad_accum(int64_t na, int64_t np, const double *restrict x, const double *restrict phi,
    const double *restrict gxb, const double *restrict gyb, const double *restrict gzb, double *restrict rho_out,
    double *restrict gx_out, double *restrict gy_out, double *restrict gz_out) {
    int64_t r = 0;
    for (; r + 4 <= na; r += 4) {
        const double *restrict x0 = x + r * np, *restrict x1 = x0 + np, *restrict x2 = x1 + np, *restrict x3 = x2 + np;
        const double *restrict v0 = phi + r * np, *restrict v1 = v0 + np, *restrict v2 = v1 + np, *restrict v3 = v2 + np;
        const double *restrict gx0 = gxb + r * np, *restrict gx1 = gx0 + np, *restrict gx2 = gx1 + np, *restrict gx3 = gx2 + np;
        const double *restrict gy0 = gyb + r * np, *restrict gy1 = gy0 + np, *restrict gy2 = gy1 + np, *restrict gy3 = gy2 + np;
        const double *restrict gz0 = gzb + r * np, *restrict gz1 = gz0 + np, *restrict gz2 = gz1 + np, *restrict gz3 = gz2 + np;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; p + 4 <= np; p += 4) {
            const float64x2_t a0 = vld1q_f64(x0 + p), a1 = vld1q_f64(x1 + p);
            const float64x2_t a2 = vld1q_f64(x2 + p), a3 = vld1q_f64(x3 + p);
            const float64x2_t b0 = vld1q_f64(x0 + p + 2), b1 = vld1q_f64(x1 + p + 2);
            const float64x2_t b2 = vld1q_f64(x2 + p + 2), b3 = vld1q_f64(x3 + p + 2);
            float64x2_t vra = vld1q_f64(rho_out + p), vrb = vld1q_f64(rho_out + p + 2);
            float64x2_t vxa = vld1q_f64(gx_out + p), vxb = vld1q_f64(gx_out + p + 2);
            float64x2_t vya = vld1q_f64(gy_out + p), vyb = vld1q_f64(gy_out + p + 2);
            float64x2_t vza = vld1q_f64(gz_out + p), vzb = vld1q_f64(gz_out + p + 2);
            vra = vfmaq_f64(vra, a0, vld1q_f64(v0 + p)); vrb = vfmaq_f64(vrb, b0, vld1q_f64(v0 + p + 2));
            vxa = vfmaq_f64(vxa, a0, vld1q_f64(gx0 + p)); vxb = vfmaq_f64(vxb, b0, vld1q_f64(gx0 + p + 2));
            vya = vfmaq_f64(vya, a0, vld1q_f64(gy0 + p)); vyb = vfmaq_f64(vyb, b0, vld1q_f64(gy0 + p + 2));
            vza = vfmaq_f64(vza, a0, vld1q_f64(gz0 + p)); vzb = vfmaq_f64(vzb, b0, vld1q_f64(gz0 + p + 2));
            vra = vfmaq_f64(vra, a1, vld1q_f64(v1 + p)); vrb = vfmaq_f64(vrb, b1, vld1q_f64(v1 + p + 2));
            vxa = vfmaq_f64(vxa, a1, vld1q_f64(gx1 + p)); vxb = vfmaq_f64(vxb, b1, vld1q_f64(gx1 + p + 2));
            vya = vfmaq_f64(vya, a1, vld1q_f64(gy1 + p)); vyb = vfmaq_f64(vyb, b1, vld1q_f64(gy1 + p + 2));
            vza = vfmaq_f64(vza, a1, vld1q_f64(gz1 + p)); vzb = vfmaq_f64(vzb, b1, vld1q_f64(gz1 + p + 2));
            vra = vfmaq_f64(vra, a2, vld1q_f64(v2 + p)); vrb = vfmaq_f64(vrb, b2, vld1q_f64(v2 + p + 2));
            vxa = vfmaq_f64(vxa, a2, vld1q_f64(gx2 + p)); vxb = vfmaq_f64(vxb, b2, vld1q_f64(gx2 + p + 2));
            vya = vfmaq_f64(vya, a2, vld1q_f64(gy2 + p)); vyb = vfmaq_f64(vyb, b2, vld1q_f64(gy2 + p + 2));
            vza = vfmaq_f64(vza, a2, vld1q_f64(gz2 + p)); vzb = vfmaq_f64(vzb, b2, vld1q_f64(gz2 + p + 2));
            vra = vfmaq_f64(vra, a3, vld1q_f64(v3 + p)); vrb = vfmaq_f64(vrb, b3, vld1q_f64(v3 + p + 2));
            vxa = vfmaq_f64(vxa, a3, vld1q_f64(gx3 + p)); vxb = vfmaq_f64(vxb, b3, vld1q_f64(gx3 + p + 2));
            vya = vfmaq_f64(vya, a3, vld1q_f64(gy3 + p)); vyb = vfmaq_f64(vyb, b3, vld1q_f64(gy3 + p + 2));
            vza = vfmaq_f64(vza, a3, vld1q_f64(gz3 + p)); vzb = vfmaq_f64(vzb, b3, vld1q_f64(gz3 + p + 2));
            vst1q_f64(rho_out + p, vra); vst1q_f64(rho_out + p + 2, vrb);
            vst1q_f64(gx_out + p, vxa); vst1q_f64(gx_out + p + 2, vxb);
            vst1q_f64(gy_out + p, vya); vst1q_f64(gy_out + p + 2, vyb);
            vst1q_f64(gz_out + p, vza); vst1q_f64(gz_out + p + 2, vzb);
        }
        for (; p + 2 <= np; p += 2) {
            const float64x2_t a0 = vld1q_f64(x0 + p), a1 = vld1q_f64(x1 + p);
            const float64x2_t a2 = vld1q_f64(x2 + p), a3 = vld1q_f64(x3 + p);
            float64x2_t vr = vld1q_f64(rho_out + p);
            float64x2_t vx = vld1q_f64(gx_out + p), vy = vld1q_f64(gy_out + p), vz = vld1q_f64(gz_out + p);
            vr = vfmaq_f64(vr, a0, vld1q_f64(v0 + p)); vx = vfmaq_f64(vx, a0, vld1q_f64(gx0 + p));
            vy = vfmaq_f64(vy, a0, vld1q_f64(gy0 + p)); vz = vfmaq_f64(vz, a0, vld1q_f64(gz0 + p));
            vr = vfmaq_f64(vr, a1, vld1q_f64(v1 + p)); vx = vfmaq_f64(vx, a1, vld1q_f64(gx1 + p));
            vy = vfmaq_f64(vy, a1, vld1q_f64(gy1 + p)); vz = vfmaq_f64(vz, a1, vld1q_f64(gz1 + p));
            vr = vfmaq_f64(vr, a2, vld1q_f64(v2 + p)); vx = vfmaq_f64(vx, a2, vld1q_f64(gx2 + p));
            vy = vfmaq_f64(vy, a2, vld1q_f64(gy2 + p)); vz = vfmaq_f64(vz, a2, vld1q_f64(gz2 + p));
            vr = vfmaq_f64(vr, a3, vld1q_f64(v3 + p)); vx = vfmaq_f64(vx, a3, vld1q_f64(gx3 + p));
            vy = vfmaq_f64(vy, a3, vld1q_f64(gy3 + p)); vz = vfmaq_f64(vz, a3, vld1q_f64(gz3 + p));
            vst1q_f64(rho_out + p, vr); vst1q_f64(gx_out + p, vx);
            vst1q_f64(gy_out + p, vy); vst1q_f64(gz_out + p, vz);
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= np; p += 4) {
            const __m256d a0 = _mm256_loadu_pd(x0 + p), a1 = _mm256_loadu_pd(x1 + p);
            const __m256d a2 = _mm256_loadu_pd(x2 + p), a3 = _mm256_loadu_pd(x3 + p);
            __m256d vr = _mm256_loadu_pd(rho_out + p);
            __m256d vx = _mm256_loadu_pd(gx_out + p), vy = _mm256_loadu_pd(gy_out + p), vz = _mm256_loadu_pd(gz_out + p);
            vr = _mm256_fmadd_pd(a0, _mm256_loadu_pd(v0 + p), vr);
            vx = _mm256_fmadd_pd(a0, _mm256_loadu_pd(gx0 + p), vx);
            vy = _mm256_fmadd_pd(a0, _mm256_loadu_pd(gy0 + p), vy);
            vz = _mm256_fmadd_pd(a0, _mm256_loadu_pd(gz0 + p), vz);
            vr = _mm256_fmadd_pd(a1, _mm256_loadu_pd(v1 + p), vr);
            vx = _mm256_fmadd_pd(a1, _mm256_loadu_pd(gx1 + p), vx);
            vy = _mm256_fmadd_pd(a1, _mm256_loadu_pd(gy1 + p), vy);
            vz = _mm256_fmadd_pd(a1, _mm256_loadu_pd(gz1 + p), vz);
            vr = _mm256_fmadd_pd(a2, _mm256_loadu_pd(v2 + p), vr);
            vx = _mm256_fmadd_pd(a2, _mm256_loadu_pd(gx2 + p), vx);
            vy = _mm256_fmadd_pd(a2, _mm256_loadu_pd(gy2 + p), vy);
            vz = _mm256_fmadd_pd(a2, _mm256_loadu_pd(gz2 + p), vz);
            vr = _mm256_fmadd_pd(a3, _mm256_loadu_pd(v3 + p), vr);
            vx = _mm256_fmadd_pd(a3, _mm256_loadu_pd(gx3 + p), vx);
            vy = _mm256_fmadd_pd(a3, _mm256_loadu_pd(gy3 + p), vy);
            vz = _mm256_fmadd_pd(a3, _mm256_loadu_pd(gz3 + p), vz);
            _mm256_storeu_pd(rho_out + p, vr);
            _mm256_storeu_pd(gx_out + p, vx);
            _mm256_storeu_pd(gy_out + p, vy);
            _mm256_storeu_pd(gz_out + p, vz);
        }
#endif
        for (; p < np; p++) {
            const double a0 = x0[p], a1 = x1[p], a2 = x2[p], a3 = x3[p];
            rho_out[p] += a0 * v0[p] + a1 * v1[p] + a2 * v2[p] + a3 * v3[p];
            gx_out[p] += a0 * gx0[p] + a1 * gx1[p] + a2 * gx2[p] + a3 * gx3[p];
            gy_out[p] += a0 * gy0[p] + a1 * gy1[p] + a2 * gy2[p] + a3 * gy3[p];
            gz_out[p] += a0 * gz0[p] + a1 * gz1[p] + a2 * gz2[p] + a3 * gz3[p];
        }
    }
    for (; r < na; r++) {
        const double *restrict xr = x + r * np, *restrict vr = phi + r * np;
        const double *restrict gx = gxb + r * np, *restrict gy = gyb + r * np, *restrict gz = gzb + r * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double a0 = xr[p];
            rho_out[p] += a0 * vr[p];
            gx_out[p] += a0 * gx[p];
            gy_out[p] += a0 * gy[p];
            gz_out[p] += a0 * gz[p];
        }
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        gx_out[p] *= 2.0;
        gy_out[p] *= 2.0;
        gz_out[p] *= 2.0;
    }
}

static void xc_gga_pair_accum(int64_t na, int64_t np, const double *restrict x0_base,
    const double *restrict x1_base, const double *restrict phi, const double *restrict gxb,
    const double *restrict gyb, const double *restrict gzb, double *restrict r0, double *restrict r1,
    double *restrict g0x, double *restrict g0y, double *restrict g0z, double *restrict g1x, double *restrict g1y,
    double *restrict g1z) {
    int64_t r = 0;
    for (; r + 2 <= na; r += 2) {
        const double *restrict a0 = x0_base + r * np, *restrict a1 = a0 + np;
        const double *restrict b0 = x1_base + r * np, *restrict b1 = b0 + np;
        const double *restrict v0 = phi + r * np, *restrict v1 = v0 + np;
        const double *restrict gx0 = gxb + r * np, *restrict gx1 = gx0 + np;
        const double *restrict gy0 = gyb + r * np, *restrict gy1 = gy0 + np;
        const double *restrict gz0 = gzb + r * np, *restrict gz1 = gz0 + np;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; p + 2 <= np; p += 2) {
            const float64x2_t xa0 = vld1q_f64(a0 + p), xa1 = vld1q_f64(a1 + p);
            const float64x2_t xb0 = vld1q_f64(b0 + p), xb1 = vld1q_f64(b1 + p);
            const float64x2_t vp0 = vld1q_f64(v0 + p), vp1 = vld1q_f64(v1 + p);
            const float64x2_t vgx0 = vld1q_f64(gx0 + p), vgx1 = vld1q_f64(gx1 + p);
            const float64x2_t vgy0 = vld1q_f64(gy0 + p), vgy1 = vld1q_f64(gy1 + p);
            const float64x2_t vgz0 = vld1q_f64(gz0 + p), vgz1 = vld1q_f64(gz1 + p);
            vst1q_f64(r0 + p, vfmaq_f64(vfmaq_f64(vld1q_f64(r0 + p), vp0, xa0), vp1, xa1));
            vst1q_f64(r1 + p, vfmaq_f64(vfmaq_f64(vld1q_f64(r1 + p), vp0, xb0), vp1, xb1));
            vst1q_f64(g0x + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g0x + p), vgx0, xa0), vgx1, xa1));
            vst1q_f64(g0y + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g0y + p), vgy0, xa0), vgy1, xa1));
            vst1q_f64(g0z + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g0z + p), vgz0, xa0), vgz1, xa1));
            vst1q_f64(g1x + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g1x + p), vgx0, xb0), vgx1, xb1));
            vst1q_f64(g1y + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g1y + p), vgy0, xb0), vgy1, xb1));
            vst1q_f64(g1z + p, vfmaq_f64(vfmaq_f64(vld1q_f64(g1z + p), vgz0, xb0), vgz1, xb1));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= np; p += 4) {
            const __m256d xa0 = _mm256_loadu_pd(a0 + p), xa1 = _mm256_loadu_pd(a1 + p);
            const __m256d xb0 = _mm256_loadu_pd(b0 + p), xb1 = _mm256_loadu_pd(b1 + p);
            const __m256d vp0 = _mm256_loadu_pd(v0 + p), vp1 = _mm256_loadu_pd(v1 + p);
            const __m256d vgx0 = _mm256_loadu_pd(gx0 + p), vgx1 = _mm256_loadu_pd(gx1 + p);
            const __m256d vgy0 = _mm256_loadu_pd(gy0 + p), vgy1 = _mm256_loadu_pd(gy1 + p);
            const __m256d vgz0 = _mm256_loadu_pd(gz0 + p), vgz1 = _mm256_loadu_pd(gz1 + p);
            _mm256_storeu_pd(r0 + p, _mm256_fmadd_pd(vp1, xa1, _mm256_fmadd_pd(vp0, xa0, _mm256_loadu_pd(r0 + p))));
            _mm256_storeu_pd(r1 + p, _mm256_fmadd_pd(vp1, xb1, _mm256_fmadd_pd(vp0, xb0, _mm256_loadu_pd(r1 + p))));
            _mm256_storeu_pd(g0x + p, _mm256_fmadd_pd(vgx1, xa1, _mm256_fmadd_pd(vgx0, xa0, _mm256_loadu_pd(g0x + p))));
            _mm256_storeu_pd(g0y + p, _mm256_fmadd_pd(vgy1, xa1, _mm256_fmadd_pd(vgy0, xa0, _mm256_loadu_pd(g0y + p))));
            _mm256_storeu_pd(g0z + p, _mm256_fmadd_pd(vgz1, xa1, _mm256_fmadd_pd(vgz0, xa0, _mm256_loadu_pd(g0z + p))));
            _mm256_storeu_pd(g1x + p, _mm256_fmadd_pd(vgx1, xb1, _mm256_fmadd_pd(vgx0, xb0, _mm256_loadu_pd(g1x + p))));
            _mm256_storeu_pd(g1y + p, _mm256_fmadd_pd(vgy1, xb1, _mm256_fmadd_pd(vgy0, xb0, _mm256_loadu_pd(g1y + p))));
            _mm256_storeu_pd(g1z + p, _mm256_fmadd_pd(vgz1, xb1, _mm256_fmadd_pd(vgz0, xb0, _mm256_loadu_pd(g1z + p))));
        }
#endif
        for (; p < np; p++) {
            const double xa0 = a0[p], xa1 = a1[p], xb0 = b0[p], xb1 = b1[p];
            const double vp0 = v0[p], vp1 = v1[p];
            r0[p] += vp0 * xa0 + vp1 * xa1;
            r1[p] += vp0 * xb0 + vp1 * xb1;
            g0x[p] += gx0[p] * xa0 + gx1[p] * xa1;
            g0y[p] += gy0[p] * xa0 + gy1[p] * xa1;
            g0z[p] += gz0[p] * xa0 + gz1[p] * xa1;
            g1x[p] += gx0[p] * xb0 + gx1[p] * xb1;
            g1y[p] += gy0[p] * xb0 + gy1[p] * xb1;
            g1z[p] += gz0[p] * xb0 + gz1[p] * xb1;
        }
    }
    for (; r < na; r++) {
        const double *restrict a0 = x0_base + r * np, *restrict b0 = x1_base + r * np;
        const double *restrict v0 = phi + r * np;
        const double *restrict gx0 = gxb + r * np, *restrict gy0 = gyb + r * np, *restrict gz0 = gzb + r * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double xa0 = a0[p], xb0 = b0[p];
            r0[p] += v0[p] * xa0; r1[p] += v0[p] * xb0;
            g0x[p] += gx0[p] * xa0; g0y[p] += gy0[p] * xa0; g0z[p] += gz0[p] * xa0;
            g1x[p] += gx0[p] * xb0; g1y[p] += gy0[p] * xb0; g1z[p] += gz0[p] * xb0;
        }
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        g0x[p] *= 2.0; g0y[p] *= 2.0; g0z[p] *= 2.0;
        g1x[p] *= 2.0; g1y[p] *= 2.0; g1z[p] *= 2.0;
    }
}

static double xc_row_absmax(const double *restrict a, int64_t m, int64_t np, double *restrict out) {
    double top = 0.0;
    for (int64_t i = 0; i < m; i++) {
        const double *restrict row = a + i * np;
        double mx = 0.0;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t vm0 = vdupq_n_f64(0.0), vm1 = vdupq_n_f64(0.0);
        for (; p + 4 <= np; p += 4) {
            vm0 = vmaxq_f64(vm0, vabsq_f64(vld1q_f64(row + p)));
            vm1 = vmaxq_f64(vm1, vabsq_f64(vld1q_f64(row + p + 2)));
        }
        vm0 = vmaxq_f64(vm0, vm1);
        mx = fmax(vgetq_lane_f64(vm0, 0), vgetq_lane_f64(vm0, 1));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256d amask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
        __m256d vm = _mm256_setzero_pd();
        for (; p + 4 <= np; p += 4)
            vm = _mm256_max_pd(vm, _mm256_and_pd(_mm256_loadu_pd(row + p), amask));
        double tmp[4];
        _mm256_storeu_pd(tmp, vm);
        mx = fmax(fmax(tmp[0], tmp[1]), fmax(tmp[2], tmp[3]));
#endif
        for (; p < np; p++) {
            const double av = fabs(row[p]);
            if (av > mx) mx = av;
        }
        out[i] = mx;
        if (mx > top) top = mx;
    }
    return top;
}

static int64_t xc_prune_mo_psi(int64_t na, int64_t no, int64_t ldc, int64_t np, const double *restrict cmat,
    double *restrict psi, double *restrict cmax, int64_t *restrict cols, double *restrict cdst,
    const double **c_out, int64_t *ld_out) {
    *c_out = cmat;
    *ld_out = ldc;
    if (no <= 8)
        return no;
    xc_row_absmax(psi, no, np, cmax);
    int64_t nact = 0;
    for (int64_t k = 0; k < no; k++)
        if (cmax[k] >= _XC_VPOT_ROW_CUT)
            cols[nact++] = k;
    if (nact == 0 || nact * 16 >= no * 15)
        return nact == 0 ? 0 : no;
    for (int64_t q = 0; q < nact; q++) {
        const int64_t k = cols[q];
        if (q != k)
            memmove(psi + q * np, psi + k * np, (size_t)np * sizeof(double));
    }
    for (int64_t r = 0; r < na; r++) {
        const double *restrict src = cmat + r * ldc;
        double *restrict out = cdst + r * nact;
        for (int64_t q = 0; q < nact; q++)
            out[q] = src[cols[q]];
    }
    *c_out = cdst;
    *ld_out = nact;
    return nact;
}

/* Screen columns of D_sub using precomputed row maxima; returns 0 (skip), <na (compacted), or na (full). */
static int64_t xc_prune_d_cols(const double *restrict phi, int64_t na, int64_t np,
    const int64_t *restrict fns, const double *restrict d_row_max, double d_max,
    double *restrict pmax, int64_t *restrict cidx, int64_t *restrict cfns) {
    const double ptop = xc_row_absmax(phi, na, np, pmax);
    double sd = 0.0;
    for (int64_t j = 0; j < na; j++)
        sd += pmax[j] * d_row_max[fns[j]];
    if (ptop * sd < _XC_RHO_SKIP && d_max > 0.0)
        return 0;
    const double ctol = 1.0e-15 / (double)(na > 0 ? na : 1);
    int64_t nc_act = 0;
    for (int64_t j = 0; j < na; j++) {
        const int64_t gj = fns[j];
        if (pmax[j] * d_row_max[gj] >= ctol) {
            cidx[nc_act] = j;
            cfns[nc_act] = gj;
            nc_act++;
        }
    }
    return nc_act;
}

int blk_dens(const gdft_blas *restrict blas, const eval_t *restrict e, dens_t *restrict s,
    const double *phi, int64_t n, int64_t na, int64_t np, int level, const double *d,
    const double *restrict d_row_max, double d_max, const double *occ, int64_t no,
    const uint64_t *restrict occ_mask, int64_t occ_nw, vals_t *restrict v) {
    const int ncomp = level ? 4 : 1;
    memset(v->rho, 0, sizeof(double) * (size_t)np);
    if (level >= GGA)
        for (int a = 0; a < 3; a++)
            memset(v->grad[a], 0, sizeof(double) * (size_t)np);
    if (level == MGGA)
        memset(v->tau, 0, sizeof(double) * (size_t)np);
    if (occ && no > 0) {
        const double *cmat = na == n ? occ : s->csub;
        if (level == GGA) {
            if (na == n) {
                if (no * _XC_PAIR_OCC_DEN > na * _XC_PAIR_OCC_NUM)
                    goto dense_path;
            } else if (occ_mask && occ_nw > 0) {
                uint64_t umask_stk[_XC_MASK_CAP];
                uint64_t *umask = occ_nw <= _XC_MASK_CAP ? umask_stk : (uint64_t *)iscr(13, occ_nw);
                if (!umask)
                    goto dense_path;
                const int64_t nact = occ_mask_union(e->fns, na, occ_mask, occ_nw, umask);
                if (nact == 0)
                    return 0;
                if (nact * _XC_PAIR_OCC_DEN > na * _XC_PAIR_OCC_NUM)
                    goto dense_path;
                occ_pack_masked(e->fns, na, no, occ, umask, occ_nw, nact, s->cols, s->csub, nact);
                no = nact;
            } else {
                no = occ_rows_screen_cap(e->fns, na, no, occ, _XC_OCC_CUT, (na * _XC_PAIR_OCC_NUM) / _XC_PAIR_OCC_DEN, s->csub, s->cmax, s->cols);
                if (no == 0)
                    return 0;
                if (no < 0)
                    goto dense_path;
            }
        } else if (na != n) {
            if (occ_mask && occ_nw > 0) {
                uint64_t umask_stk[_XC_MASK_CAP];
                uint64_t *umask = occ_nw <= _XC_MASK_CAP ? umask_stk : (uint64_t *)iscr(13, occ_nw);
                if (!umask)
                    goto dense_path;
                const int64_t nact = occ_mask_union(e->fns, na, occ_mask, occ_nw, umask);
                if (nact == 0)
                    return 0;
                occ_pack_masked(e->fns, na, no, occ, umask, occ_nw, nact, s->cols, s->csub, nact);
                no = nact;
            } else {
                no = occ_rows_screen(e->fns, na, no, occ, _XC_OCC_CUT, s->csub, s->cmax, s->cols);
                if (no == 0)
                    return 0;
            }
        }
        if (level == LDA) {
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, np, na, 1.0, cmat, no, phi, np, 0.0, s->psi, np);
            xc_rho_sq_accum(no, np, s->psi, v->rho);
            return 0;
        } else if (level == GGA) {
            /* Factored GGA density: psi = C^T @ phi; skip X = C @ psi and grad when rho is below floor. */
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, np, na, 1.0, cmat, no, phi, np, 0.0, s->psi, np);
            xc_rho_sq_accum(no, np, s->psi, v->rho);
            double rmax = 0.0;
#pragma omp simd reduction(max : rmax)
            for (int64_t p = 0; p < np; p++)
                rmax = fmax(rmax, v->rho[p]);
            if (rmax < _XC_RHO_SKIP)
                return 0;
            const double *c_use;
            int64_t ld_use;
            const int64_t no_use = xc_prune_mo_psi(na, no, no, np, cmat, s->psi, s->cmax, s->cols, s->dsub, &c_use, &ld_use);
            if (no_use == 0)
                return 0;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, no_use, 1.0, c_use, ld_use, s->psi, np, 0.0, s->x, np);
            const int64_t cs = na * np;
            xc_gga_grad_accum(na, np, s->x, phi + cs, phi + 2 * cs, phi + 3 * cs, v->grad[0], v->grad[1], v->grad[2]);
            SIMD for (int64_t p = 0; p < np; p++) {
                v->grad[0][p] *= 2.0;
                v->grad[1][p] *= 2.0;
                v->grad[2][p] *= 2.0;
            }
            return 1;
        } else {
            for (int c = 0; c < ncomp; c++)
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, np, na, 1.0, cmat, no, phi + c * na * np, np, 0.0,
                    s->psi + c * no * np, np);
            const int64_t s1 = no * np;
            int64_t i = 0;
            for (; i + 2 <= no; i += 2) {
                const double *restrict p0 = s->psi + i * np, *restrict p1 = p0 + np;
                const double *restrict gx0 = p0 + s1, *restrict gx1 = p1 + s1;
                const double *restrict gy0 = gx0 + s1, *restrict gy1 = gx1 + s1;
                const double *restrict gz0 = gy0 + s1, *restrict gz1 = gy1 + s1;
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double a0 = p0[p], a1 = p1[p], t0 = 2.0 * a0, t1 = 2.0 * a1;
                    const double x0 = gx0[p], y0 = gy0[p], z0 = gz0[p];
                    const double x1 = gx1[p], y1 = gy1[p], z1 = gz1[p];
                    v->rho[p] += a0 * a0 + a1 * a1;
                    v->grad[0][p] += t0 * x0 + t1 * x1;
                    v->grad[1][p] += t0 * y0 + t1 * y1;
                    v->grad[2][p] += t0 * z0 + t1 * z1;
                    v->tau[p] += 0.5 * (x0 * x0 + y0 * y0 + z0 * z0 + x1 * x1 + y1 * y1 + z1 * z1);
                }
            }
            for (; i < no; i++) {
                const double *restrict psi = s->psi + i * np;
                const double *restrict gx = psi + s1, *restrict gy = gx + s1, *restrict gz = gy + s1;
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double vp = psi[p], vp2 = 2.0 * vp;
                    const double dx = gx[p], dy = gy[p], dz = gz[p];
                    v->rho[p] += vp * vp;
                    v->grad[0][p] += vp2 * dx;
                    v->grad[1][p] += vp2 * dy;
                    v->grad[2][p] += vp2 * dz;
                    v->tau[p] += 0.5 * (dx * dx + dy * dy + dz * dz);
                }
            }
        }
        return 0;
    }
dense_path:;
    if (d_row_max && d_max == 0.0)
        return 0;
    if (level == LDA && d_row_max) {
        int64_t *cidx = s->cols, *cfns = s->cols + na;
        const int64_t nc_act = xc_prune_d_cols(phi, na, np, e->fns, d_row_max, d_max, s->cmax, cidx, cfns);
        if (nc_act == 0)
            return 0;
        if (nc_act * 16 < na * 15) {
            double *phi_c = s->psi;
            for (int64_t c = 0; c < nc_act; c++)
                memcpy(phi_c + c * np, phi + cidx[c] * np, (size_t)np * sizeof(double));
            if (level == LDA) {
                xc_gather(d, n, cfns, nc_act, s->dsub);
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nc_act, np, nc_act, 1.0, s->dsub, nc_act, phi_c, np, 0.0, s->x, np);
                for (int64_t i = 0; i < nc_act; i++) {
                    const double *restrict xr = s->x + i * np, *restrict val = phi_c + i * np;
                    SIMD for (int64_t p = 0; p < np; p++) v->rho[p] += val[p] * xr[p];
                }
                return 0;
            }
            xc_gather_rect(d, n, e->fns, na, cfns, nc_act, s->dsub);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, nc_act, 1.0, s->dsub, nc_act, phi_c, np, 0.0, s->x, np);
            const int64_t cs = na * np;
            xc_gga_rho_grad_accum(na, np, s->x, phi, phi + cs, phi + 2 * cs, phi + 3 * cs,
                v->rho, v->grad[0], v->grad[1], v->grad[2]);
            return 1;
        }
    }
    const double *dmat = na == n ? d : s->dsub;
    if (na != n)
        xc_gather(d, n, e->fns, na, s->dsub);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, dmat, na, phi, np, 0.0, s->x, np);
    if (level) {
        const int64_t cs = na * np;
        xc_gga_rho_grad_accum(na, np, s->x, phi, phi + cs, phi + 2 * cs, phi + 3 * cs,
            v->rho, v->grad[0], v->grad[1], v->grad[2]);
    } else {
        int64_t i = 0;
        for (; i + 4 <= na; i += 4) {
            const double *restrict x0 = s->x + i * np, *restrict x1 = x0 + np, *restrict x2 = x1 + np, *restrict x3 = x2 + np;
            const double *restrict v0 = phi + i * np, *restrict v1 = v0 + np, *restrict v2 = v1 + np, *restrict v3 = v2 + np;
            SIMD for (int64_t p = 0; p < np; p++)
                v->rho[p] += v0[p] * x0[p] + v1[p] * x1[p] + v2[p] * x2[p] + v3[p] * x3[p];
        }
        for (; i < na; i++) {
            const double *restrict xr = s->x + i * np;
            const double *restrict value = phi + i * np;
            SIMD for (int64_t p = 0; p < np; p++) v->rho[p] += value[p] * xr[p];
        }
    }
    if (level != MGGA)
        return 1;
    for (int b = 1; b <= 3; b++) {
        const double *deriv = phi + b * na * np;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, dmat, na, deriv, np, 0.0, s->x, np);
        int64_t i = 0;
        for (; i + 4 <= na; i += 4) {
            const double *restrict x0 = s->x + i * np, *restrict x1 = x0 + np, *restrict x2 = x1 + np, *restrict x3 = x2 + np;
            const double *restrict g0 = deriv + i * np, *restrict g1 = g0 + np, *restrict g2 = g1 + np, *restrict g3 = g2 + np;
            SIMD for (int64_t p = 0; p < np; p++)
                v->tau[p] += 0.5 * (g0[p] * x0[p] + g1[p] * x1[p] + g2[p] * x2[p] + g3[p] * x3[p]);
        }
        for (; i < na; i++) {
            const double *restrict xr = s->x + i * np;
            const double *restrict g = deriv + i * np;
            SIMD for (int64_t p = 0; p < np; p++) v->tau[p] += 0.5 * g[p] * xr[p];
        }
    }
    return 0;
}

static void blk_dens_pair_dense(const gdft_blas *restrict blas, const eval_t *restrict e, dens_t *restrict s,
    const double *phi, int64_t n, int64_t na, int64_t np, const double *dens,
    const double *restrict d_row_max, double d_max, vals_t *restrict v) {
    const int64_t n2 = n * n;
    for (int64_t sp = 0; sp < 2; sp++) {
        memset(v[sp].rho, 0, sizeof(double) * (size_t)np);
        for (int a = 0; a < 3; a++)
            memset(v[sp].grad[a], 0, sizeof(double) * (size_t)np);
    }
    int64_t nc_use = na;
    const double *dmat = dens, *phi_use = phi;
    if (d_row_max) {
        int64_t *cidx = s->cols, *cfns = s->cols + na;
        const int64_t nc_act = xc_prune_d_cols(phi, na, np, e->fns, d_row_max, d_max, s->cmax, cidx, cfns);
        if (nc_act == 0)
            return;
        if (nc_act * 16 < na * 15) {
            double *phi_c = s->psi;
            for (int64_t c = 0; c < nc_act; c++)
                memcpy(phi_c + c * np, phi + cidx[c] * np, (size_t)np * sizeof(double));
            xc_gather_pair_rect(dens, dens + n2, n, e->fns, na, cfns, nc_act, s->dsub, s->dsub + na * nc_act);
            dmat = s->dsub; phi_use = phi_c; nc_use = nc_act;
        }
    }
    if (nc_use == na && na != n) {
        xc_gather_pair_rect(dens, dens + n2, n, e->fns, na, e->fns, na, s->dsub, s->dsub + na * na);
        dmat = s->dsub;
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 2 * na, np, nc_use, 1.0, dmat, nc_use, phi_use, np, 0.0, s->x, np);
    const int64_t cs = na * np;
    xc_gga_pair_accum(na, np, s->x, s->x + cs, phi, phi + cs, phi + 2 * cs, phi + 3 * cs,
        v[0].rho, v[1].rho, v[0].grad[0], v[0].grad[1], v[0].grad[2],
        v[1].grad[0], v[1].grad[1], v[1].grad[2]);
}

/* Fused two-spin density evaluation reading basis gradients once for both spin channels. */
static void blk_dens_pair(const gdft_blas *restrict blas, const eval_t *restrict e, dens_t *restrict s,
    const double *phi, int64_t n, int64_t na, int64_t np, int level, const double *dens,
    const double *restrict d_row_max, double d_max,
    const double *const *occ, const int64_t *nocc, const uint64_t *const *occ_mask, const int64_t *occ_nw,
    double *restrict x1_buf, vals_t *restrict v) {
    const int64_t n2 = n * n;
    const int have_occ = occ && occ[0] && occ[1] && nocc[0] > 0 && nocc[1] > 0;
    if (!have_occ && level != GGA) {
        for (int64_t sp = 0; sp < 2; sp++)
            blk_dens(blas, e, s, phi, n, na, np, level, dens + sp * n2, d_row_max, d_max,
                occ ? occ[sp] : NULL, occ ? nocc[sp] : 0, NULL, 0, &v[sp]);
        return;
    }
    if (level == GGA) {
        const int64_t cap = (na * _XC_PAIR_OCC_NUM) / _XC_PAIR_OCC_DEN;
        int64_t no_eff[2] = { -1, -1 };
        int direct_packed = 0;
        const int use_mask = have_occ && na != n && occ_mask && occ_nw && occ_mask[0] && occ_mask[1]
            && occ_nw[0] > 0 && occ_nw[1] > 0;
        if (use_mask) {
            const int64_t nw0 = occ_nw[0], nw1 = occ_nw[1];
            uint64_t um0_stk[_XC_MASK_CAP], um1_stk[_XC_MASK_CAP];
            uint64_t *umbuf = (nw0 <= _XC_MASK_CAP && nw1 <= _XC_MASK_CAP) ? NULL : (uint64_t *)iscr(13, nw0 + nw1);
            uint64_t *um0 = umbuf ? umbuf : um0_stk;
            uint64_t *um1 = umbuf ? umbuf + nw0 : um1_stk;
            const int64_t c0 = ((nw0 <= _XC_MASK_CAP && nw1 <= _XC_MASK_CAP) || umbuf)
                ? occ_mask_union(e->fns, na, occ_mask[0], nw0, um0) : cap + 1;
            const int64_t c1 = ((nw0 <= _XC_MASK_CAP && nw1 <= _XC_MASK_CAP) || umbuf)
                ? occ_mask_union(e->fns, na, occ_mask[1], nw1, um1) : cap + 1;
            no_eff[0] = c0 <= cap ? c0 : -1;
            no_eff[1] = c1 <= cap ? c1 : -1;
            if (no_eff[0] >= 0 || no_eff[1] >= 0) {
                for (int64_t sp = 0; sp < 2; sp++) {
                    memset(v[sp].rho, 0, sizeof(double) * (size_t)np);
                    for (int a = 0; a < 3; a++)
                        memset(v[sp].grad[a], 0, sizeof(double) * (size_t)np);
                }
                if (no_eff[0] > 0 && no_eff[1] > 0 && no_eff[0] + no_eff[1] <= n) {
                    const int64_t mt = no_eff[0] + no_eff[1];
                    occ_pack_masked(e->fns, na, nocc[0], occ[0], um0, nw0, no_eff[0], s->cols, s->dsub, mt);
                    occ_pack_masked(e->fns, na, nocc[1], occ[1], um1, nw1, no_eff[1], s->cols, s->dsub + no_eff[0], mt);
                    direct_packed = 1;
                } else {
                    if (no_eff[0] > 0)
                        occ_pack_masked(e->fns, na, nocc[0], occ[0], um0, nw0, no_eff[0], s->cols, s->csub, no_eff[0]);
                    if (no_eff[1] > 0)
                        occ_pack_masked(e->fns, na, nocc[1], occ[1], um1, nw1, no_eff[1], s->cols, s->dsub + n2, no_eff[1]);
                }
            }
        } else if (have_occ) {
            for (int64_t sp = 0; sp < 2; sp++) {
                memset(v[sp].rho, 0, sizeof(double) * (size_t)np);
                for (int a = 0; a < 3; a++)
                    memset(v[sp].grad[a], 0, sizeof(double) * (size_t)np);
                if (na == n) {
                    no_eff[sp] = nocc[sp] <= cap ? nocc[sp] : -1;
                } else {
                    no_eff[sp] = occ_rows_screen_cap(e->fns, na, nocc[sp], occ[sp], _XC_OCC_CUT, cap,
                        sp == 0 ? s->csub : s->dsub + n2, s->cmax, s->cols);
                }
            }
        }
        if (no_eff[0] < 0 && no_eff[1] < 0) {
            blk_dens_pair_dense(blas, e, s, phi, n, na, np, dens, d_row_max, d_max, v);
            return;
        }
        int has[2] = { 0, 0 };
        if (no_eff[0] > 0 && no_eff[1] > 0 && no_eff[0] + no_eff[1] <= n) {
            const int64_t m0 = no_eff[0], m1 = no_eff[1], mt = m0 + m1;
            double *cb = s->dsub;
            if (!direct_packed) {
                const double *c0 = na == n ? occ[0] : s->csub;
                const double *c1 = na == n ? occ[1] : s->dsub + n2;
                for (int64_t r = 0; r < na; r++) {
                    memcpy(cb + r * mt, c0 + r * m0, (size_t)m0 * sizeof(double));
                    memcpy(cb + r * mt + m0, c1 + r * m1, (size_t)m1 * sizeof(double));
                }
            }
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mt, np, na, 1.0, cb, mt, phi, np, 0.0, s->psi, np);
            const double *psi0 = s->psi, *psi1 = s->psi + m0 * np;
            xc_rho_sq_accum(m0, np, psi0, v[0].rho);
            xc_rho_sq_accum(m1, np, psi1, v[1].rho);
            double rmax = 0.0;
            const double *restrict r0p = v[0].rho, *restrict r1p = v[1].rho;
#pragma omp simd reduction(max : rmax)
            for (int64_t p = 0; p < np; p++)
                rmax = fmax(rmax, r0p[p] + r1p[p]);
            if (rmax < _XC_RHO_SKIP)
                return;
            double *psi0_m = s->psi, *psi1_m = s->psi + m0 * np;
            const double *c0_u, *c1_u;
            int64_t ld0, ld1;
            const int64_t m0_u = xc_prune_mo_psi(na, m0, mt, np, cb, psi0_m, s->cmax, s->cols, s->csub, &c0_u, &ld0);
            if (m0_u > 0)
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, m0_u, 1.0, c0_u, ld0, psi0_m, np, 0.0, s->x, np);
            else
                memset(s->x, 0, (size_t)(na * np) * sizeof(double));
            const int64_t m1_u = xc_prune_mo_psi(na, m1, mt, np, cb + m0, psi1_m, s->cmax, s->cols, s->csub, &c1_u, &ld1);
            if (m1_u > 0)
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, m1_u, 1.0, c1_u, ld1, psi1_m, np, 0.0, x1_buf, np);
            else
                memset(x1_buf, 0, (size_t)(na * np) * sizeof(double));
            const int64_t cs = na * np;
            xc_gga_pair_grad_accum(na, np, s->x, x1_buf, phi + cs, phi + 2 * cs, phi + 3 * cs,
                v[0].grad[0], v[0].grad[1], v[0].grad[2], v[1].grad[0], v[1].grad[1], v[1].grad[2]);
            SIMD for (int64_t p = 0; p < np; p++) {
                v[0].grad[0][p] *= 2.0; v[0].grad[1][p] *= 2.0; v[0].grad[2][p] *= 2.0;
                v[1].grad[0][p] *= 2.0; v[1].grad[1][p] *= 2.0; v[1].grad[2][p] *= 2.0;
            }
            return;
        } else {
            for (int64_t sp = 0; sp < 2; sp++) {
                const int64_t no = no_eff[sp];
                if (no == 0)
                    continue;
                has[sp] = 1;
                double *xsp = sp == 0 ? s->x : x1_buf;
                if (no > 0) {
                    const double *cmat = na == n ? occ[sp] : (sp == 0 ? s->csub : s->dsub + n2);
                    double *psi_buf = s->psi;
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, np, na, 1.0, cmat, no, phi, np, 0.0, psi_buf, np);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, no, 1.0, cmat, no, psi_buf, np, 0.0, xsp, np);
                    xc_rho_sq_accum(no, np, psi_buf, v[sp].rho);
                } else {
                    const double *dmat = dens + sp * n2;
                    if (na != n) {
                        xc_gather(dmat, n, e->fns, na, s->dsub);
                        dmat = s->dsub;
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, dmat, na, phi, np, 0.0, xsp, np);
                    for (int64_t r = 0; r < na; r++) {
                        const double *restrict xr = xsp + r * np, *restrict pr = phi + r * np;
                        SIMD for (int64_t p = 0; p < np; p++) v[sp].rho[p] += pr[p] * xr[p];
                    }
                }
            }
        }
        const int64_t cs = na * np;
        const double *restrict gxb = phi + cs, *restrict gyb = gxb + cs, *restrict gzb = gyb + cs;
        if (has[0] && has[1]) {
            xc_gga_pair_grad_accum(na, np, s->x, x1_buf, gxb, gyb, gzb,
                v[0].grad[0], v[0].grad[1], v[0].grad[2], v[1].grad[0], v[1].grad[1], v[1].grad[2]);
            SIMD for (int64_t p = 0; p < np; p++) {
                v[0].grad[0][p] *= 2.0; v[0].grad[1][p] *= 2.0; v[0].grad[2][p] *= 2.0;
                v[1].grad[0][p] *= 2.0; v[1].grad[1][p] *= 2.0; v[1].grad[2][p] *= 2.0;
            }
        } else {
            for (int64_t sp = 0; sp < 2; sp++) {
                if (!has[sp])
                    continue;
                const double *xsp = sp == 0 ? s->x : x1_buf;
                xc_gga_grad_accum(na, np, xsp, gxb, gyb, gzb, v[sp].grad[0], v[sp].grad[1], v[sp].grad[2]);
                SIMD for (int64_t p = 0; p < np; p++) {
                    v[sp].grad[0][p] *= 2.0; v[sp].grad[1][p] *= 2.0; v[sp].grad[2][p] *= 2.0;
                }
            }
        }
        return;
    }
    const int64_t no0 = nocc[0], no1 = nocc[1], no_tot = no0 + no1;
    if (level == MGGA && no_tot <= n) {
        for (int64_t sp = 0; sp < 2; sp++) {
            memset(v[sp].rho, 0, sizeof(double) * (size_t)np);
            for (int a = 0; a < 3; a++)
                memset(v[sp].grad[a], 0, sizeof(double) * (size_t)np);
            memset(v[sp].tau, 0, sizeof(double) * (size_t)np);
        }
        int64_t na0 = no0, na1 = no1;
        int64_t *cols0 = s->cols, *cols1 = s->cols + no0;
        if (na != n) {
            na0 = occ_cols_active(e->fns, na, no0, occ[0], _XC_OCC_CUT, s->cmax, cols0);
            na1 = occ_cols_active(e->fns, na, no1, occ[1], _XC_OCC_CUT, s->cmax, cols1);
        }
        const int64_t nt_act = na0 + na1;
        if (nt_act == 0)
            return;
        for (int64_t r = 0; r < na; r++) {
            const int64_t fi = na == n ? r : e->fns[r];
            double *restrict dst = s->csub + r * nt_act;
            const double *restrict s0 = occ[0] + fi * no0;
            const double *restrict s1 = occ[1] + fi * no1;
            if (na0 == no0) {
                SIMD for (int64_t k = 0; k < no0; k++) dst[k] = s0[k];
            } else {
                for (int64_t j = 0; j < na0; j++) dst[j] = s0[cols0[j]];
            }
            if (na1 == no1) {
                SIMD for (int64_t k = 0; k < no1; k++) dst[na0 + k] = s1[k];
            } else {
                for (int64_t j = 0; j < na1; j++) dst[na0 + j] = s1[cols1[j]];
            }
        }
        for (int c = 0; c < 4; c++)
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nt_act, np, na, 1.0, s->csub, nt_act,
                phi + (int64_t)c * na * np, np, 0.0, s->psi + (int64_t)c * nt_act * np, np);
        const int64_t s1 = nt_act * np;
        const int64_t nact[2] = { na0, na1 };
        for (int64_t sp = 0; sp < 2; sp++) {
            const int64_t off = sp == 0 ? 0 : na0;
            const int64_t no = nact[sp];
            int64_t i = 0;
            for (; i + 2 <= no; i += 2) {
                const double *restrict p0 = s->psi + (off + i) * np, *restrict p1 = p0 + np;
                const double *restrict gx0 = p0 + s1, *restrict gx1 = p1 + s1;
                const double *restrict gy0 = gx0 + s1, *restrict gy1 = gx1 + s1;
                const double *restrict gz0 = gy0 + s1, *restrict gz1 = gy1 + s1;
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double a0 = p0[p], a1 = p1[p], t0 = 2.0 * a0, t1 = 2.0 * a1;
                    const double x0 = gx0[p], y0 = gy0[p], z0 = gz0[p];
                    const double x1 = gx1[p], y1 = gy1[p], z1 = gz1[p];
                    v[sp].rho[p] += a0 * a0 + a1 * a1;
                    v[sp].grad[0][p] += t0 * x0 + t1 * x1;
                    v[sp].grad[1][p] += t0 * y0 + t1 * y1;
                    v[sp].grad[2][p] += t0 * z0 + t1 * z1;
                    v[sp].tau[p] += 0.5 * (x0 * x0 + y0 * y0 + z0 * z0 + x1 * x1 + y1 * y1 + z1 * z1);
                }
            }
            for (; i < no; i++) {
                const double *restrict psi = s->psi + (off + i) * np;
                const double *restrict gx = psi + s1, *restrict gy = gx + s1, *restrict gz = gy + s1;
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double vp = psi[p], vp2 = 2.0 * vp;
                    const double dx = gx[p], dy = gy[p], dz = gz[p];
                    v[sp].rho[p] += vp * vp;
                    v[sp].grad[0][p] += vp2 * dx;
                    v[sp].grad[1][p] += vp2 * dy;
                    v[sp].grad[2][p] += vp2 * dz;
                    v[sp].tau[p] += 0.5 * (dx * dx + dy * dy + dz * dz);
                }
            }
        }
        return;
    }
    for (int64_t sp = 0; sp < 2; sp++)
        blk_dens(blas, e, s, phi, n, na, np, level, dens + sp * n2, d_row_max, d_max, occ[sp], nocc[sp], NULL, 0, &v[sp]);
}

int dens_scr(dens_t *s, int64_t n) {
    const int64_t ccap = n * CHUNK > n * n ? n * CHUNK : n * n;
    s->dsub = fscr(8, 2 * n * n);
    s->csub = fscr(9, ccap + 4 * n);
    s->x = fscr(10, 2 * n * CHUNK);
    s->psi = fscr(11, 4 * n * CHUNK);
    s->cmax = s->csub ? s->csub + ccap : NULL;
    s->cols = s->csub ? (int64_t *)(s->csub + ccap + n) : NULL;
    return s->dsub && s->csub && s->x && s->psi;
}

static int64_t dens_scr_need(int64_t max_na, int64_t max_np, int64_t max_no, int64_t nspin, int level) {
    const int64_t na = max_na > 0 ? max_na : 1;
    const int64_t np = max_np > 0 ? max_np : 1;
    const int64_t mc = max_no > na ? max_no : na;
    const int64_t ccap = na * np > na * na ? na * np : na * na;
    const int64_t dcap = nspin * na * na;
    const int64_t xcap = nspin * na * np;
    const int64_t pcap = (level == MGGA ? 4 : (nspin > 1 ? 2 : 1)) * na * np;
    return dcap + (ccap + 3 * mc + 8) + xcap + pcap;
}

static double *dens_scr_bind(dens_t *s, double *buf, int64_t max_na, int64_t max_np, int64_t max_no, int64_t nspin, int level) {
    const int64_t na = max_na > 0 ? max_na : 1;
    const int64_t np = max_np > 0 ? max_np : 1;
    const int64_t mc = max_no > na ? max_no : na;
    const int64_t ccap = na * np > na * na ? na * np : na * na;
    const int64_t dcap = nspin * na * na;
    const int64_t xcap = nspin * na * np;
    const int64_t pcap = (level == MGGA ? 4 : (nspin > 1 ? 2 : 1)) * na * np;
    s->dsub = buf; buf += dcap;
    s->csub = buf; buf += ccap + 3 * mc + 8;
    s->x = buf; buf += xcap;
    s->psi = buf; buf += pcap;
    s->cmax = s->csub + ccap;
    s->cols = (int64_t *)(s->csub + ccap + mc);
    return buf;
}

static void dens_wrk(void *ctx, int thr) {
    (void)thr;
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, npt = grid->blks[grid->nblk];
    const int level = job->level, order = level ? 1 : 0;
    eval_t e;
    dens_t s;
    if (!eval_scr(&e, job->basis, order) || !dens_scr(&s, n)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na, np;
        const double *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        vals_t v;
        for (int64_t m = 0; m < job->nmat; m++) {
            blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens + m * n * n, NULL, 0.0, NULL, 0, NULL, 0, &v);
            double *out = job->out + m * 5 * npt;
            memcpy(out + h0, v.rho, (size_t)np * sizeof(double));
            for (int a = 0; a < 3; a++)
                memcpy(out + (a + 1) * npt + h0, v.grad[a], (size_t)np * sizeof(double));
            memcpy(out + 4 * npt + h0, v.tau, (size_t)np * sizeof(double));
        }
    }
}

/* Densities, gradients, and kinetic-energy densities of symmetric matrices: output (nmat, 5, npoint). */
int gdft_xc_dens(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nmat, int level,
    const double *dens, int nthreads, double *output) {
    GDFT_SPAN_FN("xc");
    memset(output, 0, (size_t)(nmat * 5 * grid->blks[grid->nblk]) * sizeof(double));
    pass_t job = { .basis = basis, .grid = grid, .blas = blas, .nmat = nmat, .level = level, .dens = dens, .out = output };
    run_pass(&job, nthreads, dens_wrk);
    return job.failed;
}

/* Basis values on arbitrary points, and projections of their derivatives without storing them. */

typedef struct {
    const gdft_xcbas *b;
    const double *pts; /* (3, npoint) */
    int64_t npt, wid, nact_sh, nact;
    const int64_t *shs;
    int ord;
    double *out;
    /* projections */
    const int64_t *axes; /* (ncomp, 2) or pair splits (ncomp, 3, 2) */
    int64_t nspin;
    const double *grad, *hess, *wts, *axis_tgts;
    double *parts;
    int64_t next;
    int thrs; /* stripe width of the accumulating projection loop */
    int failed;
} direct_job_t;

static void direct_pts(const direct_job_t *job, int64_t batch, double *xyz, int64_t *restrict h0, int64_t *restrict np) {
    *h0 = batch * job->wid;
    *np = job->npt - *h0 < job->wid ? job->npt - *h0 : job->wid;
    for (int a = 0; a < 3; a++)
        memcpy(xyz + a * CHUNK, job->pts + a * job->npt + *h0, (size_t)*np * sizeof(double));
}

static void eval_wrk(void *ctx, int thr) {
    (void)thr;
    direct_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    double *monos = fscr(0, b->nmono_tot * CHUNK);
    if (!monos) {
        job->failed = 1;
        return;
    }
    const int64_t nbatch = (job->npt + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        double xyz[3 * CHUNK] _XC_ALIGN;
        int64_t h0, np;
        direct_pts(job, batch, xyz, &h0, &np);
        eval_blk(b, xyz, np, job->ord, job->out + h0, job->nact * job->npt, job->npt, job->shs,
            job->nact_sh, monos);
    }
}

/* out: (ncomp, nactive, npoint); points: (3, npoint). */
int gdft_xc_bas_eval(const gdft_xcbas *restrict b, const double *pts, int64_t npt, int64_t width, int order,
    const int64_t *restrict shs, int64_t nact_sh, int64_t nact, int nthreads, double *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("npt", npt);
    direct_job_t job = { .b = b, .pts = pts, .npt = npt, .wid = width < CHUNK ? width : CHUNK, .nact_sh = nact_sh, .nact = nact, .shs = shs, .ord = order, .out = out };
    parallel_run(nthreads, eval_wrk, &job);
    return job.failed;
}

/* Rows of one atom's shells are evaluated into a private buffer and contracted at once. */
static void proj_wrk_gen(direct_job_t *job, int thr, int h1) {
    const gdft_xcbas *b = job->b;
    const int order = job->ord;
    const int64_t ncomp = comp_cnt(order), nrow = h1 ? 6 : 3, na = job->nact, npt = job->npt;
    int64_t most = 0;
    for (int64_t k = 0; k < job->nact_sh;) {
        int64_t end = k, count = 0, atom = b->atoms[job->shs[k]];
        while (end < job->nact_sh && b->atoms[job->shs[end]] == atom)
            count += b->nfn[job->shs[end++]];
        if (count > most)
            most = count;
        k = end;
    }
    const size_t rstr = gdft_rows((size_t)(nrow * na));
    double *rows = job->parts + (size_t)thr * rstr;
    memset(rows, 0, rstr * sizeof(double));
    double *phi = fscr(1, ncomp * most * CHUNK);
    double *monos = fscr(0, b->nmono_tot * CHUNK);
    if (!phi || !monos) {
        job->failed = 1;
        return;
    }
    const int has_axis = job->axis_tgts != NULL;
    const int64_t nbatch = (npt + job->wid - 1) / job->wid;
    FOR_EACH_STRIPED(batch, nbatch, thr, job->thrs) {
        double xyz[3 * CHUNK] _XC_ALIGN;
        int64_t h0, np;
        direct_pts(job, batch, xyz, &h0, &np);
        int64_t base = 0;
        for (int64_t k = 0; k < job->nact_sh;) {
            int64_t end = k, count = 0, atom = b->atoms[job->shs[k]];
            while (end < job->nact_sh && b->atoms[job->shs[end]] == atom)
                count += b->nfn[job->shs[end++]];
            eval_blk(b, xyz, np, order, phi, count * CHUNK, CHUNK, job->shs + k, end - k, monos);
            for (int64_t local = 0; local < count; local++) {
                const int64_t f = base + local;
                for (int64_t spin = 0; spin < job->nspin; spin++) {
                    const double *a = job->grad + (spin * na + f) * npt + h0;
                    const double *h = job->hess ? job->hess + (spin * na + f) * npt + h0 : NULL;
                    for (int64_t comp = h1 ? 4 : 1; comp < ncomp; comp++) {
                        const double *restrict v = phi + (comp * count + local) * CHUNK;
                        if (h1) {
                            for (int row = 0; row < 3; row++) {
                                const int64_t pair = job->axes[(comp * 3 + row) * 2];
                                if (pair < 0)
                                    break;
                                const int64_t axis = job->axes[(comp * 3 + row) * 2 + 1];
                                if (axis < 0) {
                                    rows[pair * na + f] += fdot(v, a, np);
                                } else {
                                    GDFT_ASSUME(h);
                                    const double *restrict w = job->wts + (spin * 3 + axis) * npt + h0;
                                    double tot = 0.0;
#pragma omp simd reduction(+ : tot)
                                    for (int64_t p = 0; p < np; p++)
                                        tot += v[p] * h[p] * w[p];
                                    rows[pair * na + f] += tot;
                                }
                            }
                            continue;
                        }
                        const int64_t axis = job->axes[2 * comp], other = job->axes[2 * comp + 1];
                        if (other < 0) {
                            rows[axis * na + f] += fdot(v, a, np);
                            continue;
                        }
                        const double *restrict wo = job->wts + (spin * 3 + other) * npt + h0;
                        const double *restrict wa = job->wts + (spin * 3 + axis) * npt + h0;
                        double along = 0.0, across = 0.0;
#pragma omp simd reduction(+ : along, across)
                        for (int64_t p = 0; p < np; p++) {
                            const double tgt = v[p] * h[p];
                            along += tgt * wo[p];
                            across += tgt * wa[p];
                        }
                        if (has_axis) {
                            along += fdot(v, job->axis_tgts + ((spin * 3 + other) * na + f) * npt + h0, np);
                            across += fdot(v, job->axis_tgts + ((spin * 3 + axis) * na + f) * npt + h0, np);
                        }
                        rows[axis * na + f] += along;
                        if (other != axis)
                            rows[other * na + f] += across;
                    }
                }
            }
            base += count;
            k = end;
        }
    }
}

static void proj1_wrk(void *ctx, int thr) { proj_wrk_gen(ctx, thr, 0); }
static void proj2_wrk(void *ctx, int thr) { proj_wrk_gen(ctx, thr, 1); }

/* second = 0: rows (3, nactive) of first (and, order 2, second) derivative sums;
 * second = 1: rows (6, nactive) of second (and, order 3, third) derivative sums. */
int gdft_xc_bas_proj(const gdft_xcbas *restrict b, const double *pts, int64_t npt, int64_t width, int order, int h1,
    const int64_t *restrict shs, int64_t nact_sh, int64_t nact, const int64_t *restrict axes,
    int64_t nspin, const double *grad, const double *hess, const double *wts,
    const double *axis_tgts, int nthreads, double *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("npt", npt);
    const int64_t count = (h1 ? 6 : 3) * nact;
    const size_t stride = gdft_rows((size_t)count);
    double *parts = fscr(2, (int64_t)((size_t)nthreads * stride));
    if (!parts)
        return 1;
    direct_job_t job = { .b = b, .pts = pts, .npt = npt, .wid = width < CHUNK ? width : CHUNK, .nact_sh = nact_sh, .nact = nact, .shs = shs, .ord = order, .axes = axes, .nspin = nspin, .grad = grad, .hess = hess, .wts = wts, .axis_tgts = axis_tgts, .parts = parts, .thrs = nthreads };
    parallel_run(nthreads, h1 ? proj2_wrk : proj1_wrk, &job);
    memset(out, 0, (size_t)count * sizeof(double));
    for (int t = 0; t < nthreads; t++) {
        const double *restrict pt = parts + (size_t)t * stride;
#pragma omp simd
        for (int64_t i = 0; i < count; i++)
            out[i] += pt[i];
    }
    return job.failed;
}

/* Sum of weighted functional components (own kernels, libxc, custom callbacks) over points. */

/* libxc is a third-party library whose interface is fixed at double, exactly like libcint's: these typedefs describe
 * its ABI, and the buffers handed to it are the only wide ones in the engine. */
typedef void (*lda_fn)(const void *, size_t, const double *, double *, double *);
typedef void (*gga_fn)(const void *, size_t, const double *, const double *, double *, double *, double *);
typedef void (*mgga_fn)(const void *, size_t, const double *, const double *, const double *, const double *, double *,
    double *, double *, double *, double *);
typedef void (*lda_fxc_fn)(const void *, size_t, const double *, double *);
typedef void (*gga_vxc_fn)(const void *, size_t, const double *, const double *, double *, double *);
typedef void (*gga_fxc_fn)(const void *, size_t, const double *, const double *, double *, double *, double *);
typedef void (*custom_fn)(int64_t, int64_t, const double *, const double *, const double *, double *, double *,
    double *, double *);

/* Sum the functional components on np <= CHUNK points; point-major (np, nspin or nsigma) arrays as libxc uses. */
typedef struct { int number; } xc_libxc_info_t;
typedef struct { const xc_libxc_info_t *info; } xc_libxc_func_t;
enum { _XC_ID_R2SCAN_X = 497, _XC_ID_R2SCAN_C = 498 };

static inline int libxc_id(const void *handle) {
    if (!handle)
        return 0;
    const xc_libxc_func_t *f = (const xc_libxc_func_t *)handle;
    return f->info ? f->info->number : 0;
}

static void eval_xcfun(const gdft_xcfun *xc, const const_t *k, int64_t nspin, int64_t np,
    const double *rho, const double *sigma, const double *tau, double *restrict exc,
    double *restrict vr, double *restrict vs, double *restrict vt) {
    const int64_t nsigma = nspin == 1 ? 1 : 3;
    if (xc->cnt == 1) {
        const int64_t kind = xc->kind[0];
        const double w = xc->wt[0];
        if (kind == GDFT_XC_B3LYP && (nspin == 1 || xc->handle[0] != NULL || !xc->fn[0])) {
            memset(exc, 0, sizeof(double) * (size_t)np);
            memset(vr, 0, sizeof(double) * (size_t)(np * nspin));
            memset(vs, 0, sizeof(double) * (size_t)(np * nsigma));
            if (vt)
                memset(vt, 0, sizeof(double) * (size_t)(np * nspin));
            if (nspin == 1)
                b3lyp(k, np, w, rho, sigma, exc, vr, vs);
            else
                b3lyp_spin(k, np, w, rho, sigma, exc, vr, vs);
            return;
        }
        if (kind == GDFT_XC_LDA || kind == GDFT_XC_GGA || kind == GDFT_XC_MGGA
            || (kind == GDFT_XC_B3LYP && nspin == 2)) {
            if (kind == GDFT_XC_LDA) {
                ((lda_fn)xc->fn[0])(xc->handle[0], (size_t)np, rho, exc, vr);
                if (vs) memset(vs, 0, sizeof(double) * (size_t)(np * nsigma));
                if (vt) memset(vt, 0, sizeof(double) * (size_t)(np * nspin));
            } else if (kind == GDFT_XC_GGA || kind == GDFT_XC_B3LYP) {
                ((gga_fn)xc->fn[0])(xc->handle[0], (size_t)np, rho, sigma, exc, vr, vs);
                if (vt) memset(vt, 0, sizeof(double) * (size_t)(np * nspin));
                if (w != 1.0)
                    SIMD for (int64_t i = 0; i < np * nsigma; i++) vs[i] *= w;
            } else {
                double lapl[2 * CHUNK], vlapl[2 * CHUNK];
                memset(lapl, 0, sizeof(double) * (size_t)(np * nspin));
                memset(vlapl, 0, sizeof(double) * (size_t)(np * nspin));
                ((mgga_fn)xc->fn[0])(xc->handle[0], (size_t)np, rho, sigma, lapl, tau, exc, vr, vs, vlapl, vt);
                if (w != 1.0) {
                    SIMD for (int64_t i = 0; i < np * nsigma; i++) vs[i] *= w;
                    SIMD for (int64_t i = 0; i < np * nspin; i++) vt[i] *= w;
                }
            }
            if (w != 1.0) {
                SIMD for (int64_t i = 0; i < np; i++) exc[i] *= w;
                SIMD for (int64_t i = 0; i < np * nspin; i++) vr[i] *= w;
            }
            return;
        }
    }
    if (xc->cnt == 2 && !xc->fn[0] && !xc->fn[1]) {
        const int64_t k0 = xc->kind[0], k1 = xc->kind[1];
        if ((k0 == GDFT_XC_PBE_X && k1 == GDFT_XC_PBE_C) || (k0 == GDFT_XC_PBE_C && k1 == GDFT_XC_PBE_X)) {
            const double wx = k0 == GDFT_XC_PBE_X ? xc->wt[0] : xc->wt[1];
            const double wc = k0 == GDFT_XC_PBE_C ? xc->wt[0] : xc->wt[1];
            if (vt)
                memset(vt, 0, sizeof(double) * (size_t)(np * nspin));
            if (nspin == 1)
                pbe_xc_unpol(k, np, wx, wc, rho, sigma, exc, vr, vs);
            else
                pbe_xc_spin(k, np, wx, wc, rho, sigma, exc, vr, vs);
            return;
        }
    }
    if (xc->cnt == 2 && xc->kind[0] == GDFT_XC_MGGA && xc->kind[1] == GDFT_XC_MGGA) {
        const int id0 = libxc_id(xc->handle[0]), id1 = libxc_id(xc->handle[1]);
        if ((id0 == _XC_ID_R2SCAN_X && id1 == _XC_ID_R2SCAN_C) || (id0 == _XC_ID_R2SCAN_C && id1 == _XC_ID_R2SCAN_X)) {
            const double wx = id0 == _XC_ID_R2SCAN_X ? xc->wt[0] : xc->wt[1];
            const double wc = id0 == _XC_ID_R2SCAN_C ? xc->wt[0] : xc->wt[1];
            if (nspin == 1)
                r2scan_xc_unpol(k, np, wx, wc, rho, sigma, tau, exc, vr, vs, vt);
            else
                r2scan_xc_spin(k, np, wx, wc, rho, sigma, tau, exc, vr, vs, vt);
            return;
        }
    }
    double tmp_e[CHUNK], tmp_r[2 * CHUNK], tmp_s[3 * CHUNK], tmp_t[2 * CHUNK];
    double lapl[2 * CHUNK], vlapl[2 * CHUNK];
    memset(exc, 0, sizeof(double) * (size_t)np);
    memset(vr, 0, sizeof(double) * (size_t)(np * nspin));
    memset(vs, 0, sizeof(double) * (size_t)(np * nsigma));
    memset(vt, 0, sizeof(double) * (size_t)(np * nspin));
    for (int64_t c = 0; c < xc->cnt; c++) {
        const double w = xc->wt[c];
        switch (xc->kind[c]) {
        case GDFT_XC_SLATER:
            slater(k, nspin, np, w, rho, exc, vr);
            continue;
        case GDFT_XC_PW92:
            pw92(k, nspin, np, w, rho, exc, vr);
            continue;
        case GDFT_XC_PBE_X:
            pbe_x(k, nspin, np, w, rho, sigma, exc, vr, vs);
            continue;
        case GDFT_XC_PBE_C:
            pbe_c(k, nspin, np, w, rho, sigma, exc, vr, vs);
            continue;
        case GDFT_XC_CUSTOM:
            ((custom_fn)xc->fn[c])(np, nspin, rho, sigma, tau, exc, vr, vs, vt);
            continue;
        case GDFT_XC_B3LYP:
            if (nspin == 1) {
                b3lyp(k, np, w, rho, sigma, exc, vr, vs);
                continue;
            }
            if (xc->handle[c] != NULL || !xc->fn[c]) {
                b3lyp_spin(k, np, w, rho, sigma, exc, vr, vs);
                continue;
            }
            /* fall through */
        case GDFT_XC_LDA:
            if (xc->kind[c] == GDFT_XC_LDA) {
                ((lda_fn)xc->fn[c])(xc->handle[c], (size_t)np, rho, tmp_e, tmp_r);
                break;
            }
            /* fall through */
        case GDFT_XC_GGA:
            ((gga_fn)xc->fn[c])(xc->handle[c], (size_t)np, rho, sigma, tmp_e, tmp_r, tmp_s);
            SIMD for (int64_t i = 0; i < np * nsigma; i++) vs[i] += w * tmp_s[i];
            break;
        default:
            memset(lapl, 0, sizeof(double) * (size_t)(np * nspin));
            memset(vlapl, 0, sizeof(double) * (size_t)(np * nspin));
            ((mgga_fn)xc->fn[c])(xc->handle[c], (size_t)np, rho, sigma, lapl, tau,
                tmp_e, tmp_r, tmp_s, vlapl, tmp_t);
            SIMD for (int64_t i = 0; i < np * nsigma; i++) vs[i] += w * tmp_s[i];
            SIMD for (int64_t i = 0; i < np * nspin; i++) vt[i] += w * tmp_t[i];
            break;
        }
        SIMD for (int64_t i = 0; i < np; i++) exc[i] += w * tmp_e[i];
        SIMD for (int64_t i = 0; i < np * nspin; i++) vr[i] += w * tmp_r[i];
    }
}

typedef struct {
    const gdft_xcfun *xc;
    const_t k;
    int64_t nspin, np;
    const double *rho, *sigma, *tau;
    double *exc, *vr, *vs, *vt;
    int64_t next;
} func_job_t;

static void xcfun_wrk(void *ctx, int thr) {
    (void)thr;
    func_job_t *job = ctx;
    const int64_t nspin = job->nspin, nsigma = nspin == 1 ? 1 : 3;
    FOR_EACH(chunk, job->next, (job->np + CHUNK - 1) / CHUNK) {
        const int64_t h0 = chunk * CHUNK, np = job->np - h0 < CHUNK ? job->np - h0 : CHUNK;
        eval_xcfun(job->xc, &job->k, nspin, np, job->rho + h0 * nspin, job->sigma + h0 * nsigma,
            job->tau + h0 * nspin, job->exc + h0, job->vr + h0 * nspin,
            job->vs + h0 * nsigma, job->vt + h0 * nspin);
    }
}

/* Functional values on a whole grid, point-major. */
void gdft_xc_eval(const gdft_xcfun *restrict xc, int64_t nspin, int64_t np, const double *rho, const double *sigma,
    const double *tau, double *exc, double *vr, double *vs, double *vt, int nthreads) {
    GDFT_SPAN_FN("xc");
    func_job_t job = { xc, consts(), nspin, np, rho, sigma, tau, exc, vr, vs, vt, 0 };
    parallel_run(nthreads, xcfun_wrk, &job);
}

/* Spin-resolved first and second derivatives of one libxc component on np points, in libxc's polarized layout:
 * rho (np, 2) and sigma (np, 3) in, and the potential (np, 2), gradient derivative (np, 3), density second
 * derivative (np, 3), density-gradient derivative (np, 6), and gradient second derivative (np, 6) out. The caller
 * zeroes what a level does not fill. The wide array below is the only double staging, forced by libxc's ABI. */
int gdft_xc_kernel(const void *restrict handle, int gga, int64_t np, const double *rho, const double *sigma,
    const void *restrict vxc_fn, const void *restrict fxc_fn, double *vpot, double *grad_deriv,
    double *d2rho, double *drho_dsig,
    double *d2sig) {
    GDFT_SPAN_FN("xc");
    const size_t pts = (size_t)np;
    if (gga) {
        const double *sig = sigma;
        if (!sig) {
            double *zsig = gdft_scr(2, 3 * pts * sizeof(double));
            if (!zsig)
                return 1;
            memset(zsig, 0, 3 * pts * sizeof(double));
            sig = zsig;
        }
        ((gga_vxc_fn)vxc_fn)(handle, pts, rho, sig, vpot, grad_deriv);
        ((gga_fxc_fn)fxc_fn)(handle, pts, rho, sig, d2rho, drho_dsig, d2sig);
    } else {
        if (vxc_fn)
            ((lda_fxc_fn)vxc_fn)(handle, pts, rho, vpot);
        else
            memset(vpot, 0, 2 * pts * sizeof(double));
        ((lda_fxc_fn)fxc_fn)(handle, pts, rho, d2rho);
    }
    /* A second derivative of an LDA or GGA grows like a power of the inverse density, so on the far points of a grid
     * (total density near 1e-30) it overflows single precision and the pointwise map becomes infinite or NaN. Those
     * points carry no weight in any quadrature, and the potential pass skips blocks below this same floor, so the
     * derivatives there are zeroed rather than left to poison sums whose weights are zero. */
    for (size_t p = 0; p < pts; p++)
        if (rho[2 * p] + rho[2 * p + 1] < _XC_DENS_CUT) {
            vpot[2 * p] = vpot[2 * p + 1] = 0.0;
            for (int c = 0; c < 3; c++)
                d2rho[3 * p + c] = grad_deriv[3 * p + c] = 0.0;
            for (int c = 0; c < 6; c++) {
                drho_dsig[6 * p + c] = 0.0;
                d2sig[6 * p + c] = 0.0;
            }
        }
    return 0;
}

typedef void (*lda_kxc_fn)(const void *, size_t, const double *, double *);
typedef void (*gga_kxc_fn)(const void *, size_t, const double *, const double *, double *, double *, double *, double *);

/* kxc contracted with one change of (rho, sigma), in libxc's polarized layout; the double staging is libxc's ABI */
int gdft_xc_kxc_dir(const void *restrict handle, int gga, int64_t np, const double *rho, const double *sigma, const double *drho,
    const double *dsig, const void *restrict kxc_fn, double *d_rr, double *d_rs, double *d_ss) {
    GDFT_SPAN_FN("xc");
    static const int R3[3][2] = { { 0, 1 }, { 1, 2 }, { 2, 3 } };
    static const int SYM[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
    static const int TRI[6][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 }, { 3, 6, 7 }, { 4, 7, 8 }, { 5, 8, 9 } };
    const size_t pts = (size_t)np;
    double *wide = gdft_scr(2, pts * 38 * sizeof(double));
    if (!wide)
        return 1;
    double *rrr = wide, *rrs = rrr + 4 * pts, *rss = rrs + 9 * pts, *sss = rss + 12 * pts, *zsig = sss + 10 * pts;
    memset(rrr, 0, 35 * pts * sizeof(double));
    if (gga) {
        const double *sig = sigma;
        if (!sig) {
            memset(zsig, 0, 3 * pts * sizeof(double));
            sig = zsig;
        }
        ((gga_kxc_fn)kxc_fn)(handle, pts, rho, sig, rrr, rrs, rss, sss);
    } else
        ((lda_kxc_fn)kxc_fn)(handle, pts, rho, rrr);
    for (size_t p = 0; p < pts; p++) {
        const int keep = rho[2 * p] + rho[2 * p + 1] >= _XC_DENS_CUT;
        const double a = drho[2 * p], b = drho[2 * p + 1];
        const double g[3] = { gga ? dsig[3 * p] : 0.0, gga ? dsig[3 * p + 1] : 0.0, gga ? dsig[3 * p + 2] : 0.0 };
        for (int u = 0; u < 3; u++) {
            double v = rrr[4 * p + R3[u][0]] * a + rrr[4 * p + R3[u][1]] * b;
            for (int s = 0; s < 3; s++)
                v += rrs[9 * p + 3 * u + s] * g[s];
            d_rr[3 * p + u] = keep ? (double)v : 0.0;
        }
        for (int r = 0; r < 2; r++)
            for (int s = 0; s < 3; s++) {
                double v = rrs[9 * p + 3 * r + s] * a + rrs[9 * p + 3 * (r + 1) + s] * b;
                for (int t = 0; t < 3; t++)
                    v += rss[12 * p + 6 * r + SYM[s][t]] * g[t];
                d_rs[6 * p + 3 * r + s] = keep ? (double)v : 0.0;
            }
        for (int s = 0; s < 3; s++)
            for (int t = s; t < 3; t++) {
                const int q = SYM[s][t];
                double v = rss[12 * p + q] * a + rss[12 * p + 6 + q] * b;
                for (int u = 0; u < 3; u++)
                    v += sss[10 * p + TRI[q][u]] * g[u];
                d_ss[6 * p + q] = keep ? (double)v : 0.0;
            }
    }
    return 0;
}

/* Directional derivative of fxc along (drho, dsig) via double-precision central FD of libxc fxc (libxc ABI exception). */
int gdft_xc_kxc_dir_fd(const void *restrict handle, int gga, int64_t np, const double *rho, const double *sigma, const double *drho,
    const double *dsig, const void *restrict fxc_fn, double *d_rr, double *d_rs, double *d_ss) {
    GDFT_SPAN_FN("xc");
    const size_t pts = (size_t)np;
    /* Buffers: rp(2), rm(2), sp(3), sm(3), h(1), rr_p(3), rr_m(3), rs_p(6), rs_m(6), ss_p(6), ss_m(6) = 41 doubles/pt */
    double *wide = gdft_scr(2, pts * 41 * sizeof(double));
    if (!wide)
        return 1;
    double *rp = wide, *rm = rp + 2 * pts, *sp = rm + 2 * pts, *sm = sp + 3 * pts, *hv = sm + 3 * pts;
    double *rr_p = hv + pts, *rr_m = rr_p + 3 * pts;
    double *rs_p = rr_m + 3 * pts, *rs_m = rs_p + 6 * pts;
    double *ss_p = rs_m + 6 * pts, *ss_m = ss_p + 6 * pts;
    static const double _FD_REL = 1.0e-5, _FD_FLR = 1.0e-12;
    for (size_t p = 0; p < pts; p++) {
        const double ra = (double)rho[2 * p], rb = (double)rho[2 * p + 1];
        if (ra + rb < _FD_FLR) {
            hv[p] = 0.0;
            rp[2 * p] = rm[2 * p] = 0.0;
            rp[2 * p + 1] = rm[2 * p + 1] = 0.0;
            for (int q = 0; q < 3; q++)
                sp[3 * p + q] = sm[3 * p + q] = 0.0;
            continue;
        }
        double dra = (double)drho[2 * p], drb = (double)drho[2 * p + 1];
        double scl = 1.0;
        const double a_ra = fabs(dra) / (ra > _FD_FLR ? ra : _FD_FLR);
        const double a_rb = fabs(drb) / (rb > _FD_FLR ? rb : _FD_FLR);
        if (a_ra > scl)
            scl = a_ra;
        if (a_rb > scl)
            scl = a_rb;
        double s0[3] = { 0.0, 0.0, 0.0 }, ds0[3] = { 0.0, 0.0, 0.0 };
        if (gga && sigma && dsig) {
            for (int q = 0; q < 3; q++) {
                s0[q] = (double)sigma[3 * p + q];
                ds0[q] = (double)dsig[3 * p + q];
                const double ref = fabs(s0[q]) > _FD_FLR ? fabs(s0[q]) : _FD_FLR;
                const double as = fabs(ds0[q]) / ref;
                if (as > scl)
                    scl = as;
            }
        }
        double h = _FD_REL / scl;
        if (ra > 0.0 && h * fabs(dra) > 0.25 * ra)
            h = 0.25 * ra / fabs(dra);
        if (rb > 0.0 && h * fabs(drb) > 0.25 * rb)
            h = 0.25 * rb / fabs(drb);
        if (ra <= 0.0)
            dra = 0.0;
        if (rb <= 0.0)
            drb = 0.0;
        if (gga) {
            if (s0[0] > 0.0 && h * fabs(ds0[0]) > 0.25 * s0[0])
                h = 0.25 * s0[0] / fabs(ds0[0]);
            if (s0[2] > 0.0 && h * fabs(ds0[2]) > 0.25 * s0[2])
                h = 0.25 * s0[2] / fabs(ds0[2]);
            if (s0[0] <= 0.0)
                ds0[0] = 0.0;
            if (s0[2] <= 0.0)
                ds0[2] = 0.0;
        }
        hv[p] = h;
        rp[2 * p] = ra + h * dra;
        rm[2 * p] = ra - h * dra;
        rp[2 * p + 1] = rb + h * drb;
        rm[2 * p + 1] = rb - h * drb;
        for (int q = 0; q < 3; q++) {
            sp[3 * p + q] = s0[q] + h * ds0[q];
            sm[3 * p + q] = s0[q] - h * ds0[q];
        }
    }
    memset(rr_p, 0, 30 * pts * sizeof(double));
    if (gga) {
        ((gga_fxc_fn)fxc_fn)(handle, pts, rp, sp, rr_p, rs_p, ss_p);
        ((gga_fxc_fn)fxc_fn)(handle, pts, rm, sm, rr_m, rs_m, ss_m);
    } else {
        ((lda_fxc_fn)fxc_fn)(handle, pts, rp, rr_p);
        ((lda_fxc_fn)fxc_fn)(handle, pts, rm, rr_m);
    }
    for (size_t p = 0; p < pts; p++) {
        const double inv2h = hv[p] > 0.0 ? 0.5 / hv[p] : 0.0;
        for (int u = 0; u < 3; u++)
            d_rr[3 * p + u] = (double)((rr_p[3 * p + u] - rr_m[3 * p + u]) * inv2h);
        if (gga) {
            for (int u = 0; u < 6; u++) {
                d_rs[6 * p + u] = (double)((rs_p[6 * p + u] - rs_m[6 * p + u]) * inv2h);
                d_ss[6 * p + u] = (double)((ss_p[6 * p + u] - ss_m[6 * p + u]) * inv2h);
            }
        }
    }
    return 0;
}

typedef void (*mgga_vxc_fn)(const void *, size_t, const double *, const double *, const double *, const double *,
    double *, double *, double *, double *);
typedef void (*mgga_fxc_fn)(const void *, size_t, const double *, const double *, const double *, const double *,
    double *, double *, double *, double *, double *, double *, double *, double *, double *, double *);

int gdft_xc_mgga_kernel(const void *restrict handle, int64_t np, const double *rho, const double *sigma, const double *tau,
    const void *restrict vxc_fn, const void *restrict fxc_fn, double *vpot, double *grad_deriv, double *vtau, double *d2rho,
    double *drho_dsig, double *d2rhotau, double *d2sig, double *d2sigtau, double *d2tau2) {
    GDFT_SPAN_FN("xc");
    const size_t pts = (size_t)np;
    const double *sig = sigma, *t_in = tau;
    if (!sig || !t_in) {
        double *zbuf = gdft_scr(2, 5 * pts * sizeof(double));
        if (!zbuf)
            return 1;
        memset(zbuf, 0, 5 * pts * sizeof(double));
        if (!sig) sig = zbuf;
        if (!t_in) t_in = zbuf + 3 * pts;
    }
    ((mgga_vxc_fn)vxc_fn)(handle, pts, rho, sig, NULL, t_in, vpot, grad_deriv, NULL, vtau);
    ((mgga_fxc_fn)fxc_fn)(handle, pts, rho, sig, NULL, t_in, d2rho, drho_dsig, NULL, d2rhotau, d2sig, NULL, d2sigtau, NULL, NULL, d2tau2);
    for (size_t p = 0; p < pts; p++)
        if (rho[2 * p] + rho[2 * p + 1] < _XC_DENS_CUT) {
            vpot[2 * p] = vpot[2 * p + 1] = vtau[2 * p] = vtau[2 * p + 1] = 0.0;
            for (int c = 0; c < 3; c++)
                d2rho[3 * p + c] = grad_deriv[3 * p + c] = d2tau2[3 * p + c] = 0.0;
            for (int c = 0; c < 4; c++)
                d2rhotau[4 * p + c] = 0.0;
            for (int c = 0; c < 6; c++)
                drho_dsig[6 * p + c] = d2sig[6 * p + c] = d2sigtau[6 * p + c] = 0.0;
        }
    return 0;
}

void blk_xcfun(const gdft_xcfun *restrict xc, const const_t *k, int64_t nspin, int level, int64_t np,
    const vals_t *restrict v, deriv_t *restrict d) {
    if (nspin == 2 && level == GGA && xc->cnt == 2 && !xc->fn[0] && !xc->fn[1]) {
        const int64_t k0 = xc->kind[0], k1 = xc->kind[1];
        if ((k0 == GDFT_XC_PBE_X && k1 == GDFT_XC_PBE_C) || (k0 == GDFT_XC_PBE_C && k1 == GDFT_XC_PBE_X)) {
            const double wx = k0 == GDFT_XC_PBE_X ? xc->wt[0] : xc->wt[1];
            const double wc = k0 == GDFT_XC_PBE_C ? xc->wt[0] : xc->wt[1];
            double saa[CHUNK] _XC_ALIGN, sab[CHUNK] _XC_ALIGN, sbb[CHUNK] _XC_ALIGN;
            const double *restrict g0x = v[0].grad[0], *restrict g0y = v[0].grad[1], *restrict g0z = v[0].grad[2];
            const double *restrict g1x = v[1].grad[0], *restrict g1y = v[1].grad[1], *restrict g1z = v[1].grad[2];
            SIMD for (int64_t p = 0; p < np; p++) {
                saa[p] = g0x[p] * g0x[p] + g0y[p] * g0y[p] + g0z[p] * g0z[p];
                sab[p] = g0x[p] * g1x[p] + g0y[p] * g1y[p] + g0z[p] * g1z[p];
                sbb[p] = g1x[p] * g1x[p] + g1y[p] * g1y[p] + g1z[p] * g1z[p];
            }
            pbe_xc_spin_soa(k, np, wx, wc, v[0].rho, v[1].rho, saa, sab, sbb, d->exc, d->vr, d->vs);
            return;
        }
    }
    double rho_buf[2 * CHUNK], sigma[3 * CHUNK], tau_buf[2 * CHUNK];
    const double *rho = v[0].rho, *tau = v[0].tau;
    if (nspin == 2) {
        SIMD for (int64_t p = 0; p < np; p++) {
            rho_buf[2 * p] = v[0].rho[p];
            rho_buf[2 * p + 1] = v[1].rho[p];
        }
        rho = rho_buf;
        if (level == MGGA) {
            SIMD for (int64_t p = 0; p < np; p++) {
                tau_buf[2 * p] = v[0].tau[p];
                tau_buf[2 * p + 1] = v[1].tau[p];
            }
            tau = tau_buf;
        }
    }
    if (level) {
        if (nspin == 1) {
            SIMD for (int64_t p = 0; p < np; p++)
                sigma[p] = v[0].grad[0][p] * v[0].grad[0][p] + v[0].grad[1][p] * v[0].grad[1][p] + v[0].grad[2][p] * v[0].grad[2][p];
        } else {
            SIMD for (int64_t p = 0; p < np; p++) {
                sigma[3 * p] = v[0].grad[0][p] * v[0].grad[0][p] + v[0].grad[1][p] * v[0].grad[1][p] + v[0].grad[2][p] * v[0].grad[2][p];
                sigma[3 * p + 1] = v[0].grad[0][p] * v[1].grad[0][p] + v[0].grad[1][p] * v[1].grad[1][p] + v[0].grad[2][p] * v[1].grad[2][p];
                sigma[3 * p + 2] = v[1].grad[0][p] * v[1].grad[0][p] + v[1].grad[1][p] * v[1].grad[1][p] + v[1].grad[2][p] * v[1].grad[2][p];
            }
        }
    }
    eval_xcfun(xc, k, nspin, np, rho, level ? sigma : NULL, level == MGGA ? tau : NULL, d->exc, d->vr, d->vs, d->vt);
}

/* Nuclear-derivative rows of grid integrals without grid-weight derivatives. */

/* Second-derivative components follow value and x, y, z as xx, xy, xz, yy, yz, zz. */
static const int GRAD_PAIR[3][3] = { { 4, 5, 6 }, { 5, 7, 8 }, { 6, 8, 9 } };

/* r_{mu a} += sum_p d_a phi_mu (D z)_mu + sum_b d_a d_b phi_mu (vg_b (D phi)_mu + vt/2 (D d_b phi)_mu).
 * s->dsub holds the block of D; z, t, h: (na, np); u: (3, na, np). */
static void grad_blk(const gdft_blas *restrict blas, const eval_t *restrict e, const dens_t *restrict s, const double *phi, int64_t na,
    int64_t np, int level, const wtd_t *restrict w, double *z, double *t, double *h, double *u,
    double *rows) {
    for (int64_t i = 0; i < na; i++) {
        double *restrict zr = z + i * np;
        const double *restrict v = phi + i * np;
        if (level) {
            const double *restrict gx = v + na * np, *restrict gy = gx + na * np, *restrict gz = gy + na * np;
            const double *restrict w0 = w->v0, *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
            SIMD for (int64_t p = 0; p < np; p++)
                zr[p] = w0[p] * v[p] + wx[p] * gx[p] + wy[p] * gy[p] + wz[p] * gz[p];
        } else {
            const double *restrict w0 = w->v0;
            SIMD for (int64_t p = 0; p < np; p++) zr[p] = w0[p] * v[p];
        }
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->dsub, na, z, np, 0.0, t, np);
    for (int64_t i = 0; i < na; i++) {
        double *out = rows + 3 * e->fns[i];
        for (int a = 0; a < 3; a++)
            out[a] += fdot(phi + ((a + 1) * na + i) * np, t + i * np, np);
    }
    if (!level)
        return;
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->dsub, na, phi, np, 0.0, h, np);
    if (level == MGGA)
        for (int b = 0; b < 3; b++)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->dsub, na, phi + (b + 1) * na * np, np, 0.0,
                u + b * na * np, np);
    for (int64_t i = 0; i < na; i++) {
        double *out = rows + 3 * e->fns[i];
        const double *restrict hr = h + i * np;
        double wtd[3][CHUNK] _XC_ALIGN;
        for (int b = 0; b < 3; b++) {
            SIMD for (int64_t p = 0; p < np; p++) wtd[b][p] = w->vg[b][p] * hr[p];
            if (level == MGGA) {
                const double *restrict ur = u + (b * na + i) * np;
                SIMD for (int64_t p = 0; p < np; p++) wtd[b][p] += 0.5 * w->vt[p] * ur[p];
            }
        }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                out[a] += fdot(phi + (GRAD_PAIR[a][b] * na + i) * np, wtd[b], np);
    }
}

/* With a functional (job->xc): rows of its energy at the nmat spin densities. Otherwise rows of nmat terms, each a
 * density and the fields it is projected with. */
static void grad_wrk(void *ctx, int thr) {
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n, npt = grid->blks[grid->nblk];
    const int level = job->level, order = level ? 2 : 1;
    double *mine = job->parts + (size_t)thr * job->stride;
    memset(mine, 0, (size_t)job->stride * sizeof(double));
    eval_t e;
    dens_t s;
    double *z = fscr(0, 6 * n * CHUNK);
    if (!eval_scr(&e, job->basis, order) || !dens_scr(&s, n) || !z) {
        job->failed = 1;
        return;
    }
    double *t = z + n * CHUNK, *h = z + 2 * n * CHUNK, *u = z + 3 * n * CHUNK;
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na, np;
        const double *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        const double *w = grid->wts + h0;
        vals_t v[2];
        deriv_t d;
        if (job->xc) {
            for (int64_t spin = 0; spin < job->nmat; spin++)
                blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens + spin * n2, NULL, 0.0,
                    job->occ ? job->occ[spin] : NULL, job->occ ? job->nocc[spin] : 0, NULL, 0, &v[spin]);
            blk_xcfun(job->xc, &job->k, job->nmat, level, np, v, &d);
        }
        for (int64_t m = 0; m < job->nmat; m++) {
            wtd_t wtd;
            if (job->xc)
                blk_wts(job->nmat, m, level, np, w, &d, v, &wtd);
            else
                field_wts(job->fields + m * 5 * npt, npt, h0, level, np, w, &wtd);
            xc_gather(job->dens + m * n2, n, e.fns, na, s.dsub);
            grad_blk(job->blas, &e, &s, phi, na, np, level, &wtd, z, t, h, u, mine);
        }
    }
}

static int run_grad(pass_t *restrict job, int nthreads, double *rows) {
    const int64_t count = job->basis->nao * 3;
    job->parts = fscr(1, nthreads * count);
    job->stride = count;
    if (!job->parts)
        return 1;
    run_pass(job, nthreads, grad_wrk);
    freduce(rows, job->parts, count, nthreads);
    return job->failed;
}

/* Nuclear-gradient rows (n, 3) of the XC energy without grid-weight derivatives. */
int gdft_xc_grad(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin,
    int level, const double *dens, const double *const *occ_ptrs, const int64_t *restrict nocc, int nthreads,
    double *rows) {
    GDFT_SPAN_FN("xc");
    pass_t job = { .basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin, .level = level, .dens = dens, .occ = occ_ptrs, .nocc = nocc };
    return run_grad(&job, nthreads, rows);
}

/* The same projection of nterm pairs of densities (nterm, n, n) and fields (nterm, 5, npoint). */
int gdft_xc_gfld(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nterm, int level,
    const double *dens, const double *fields, int nthreads, double *rows) {
    GDFT_SPAN_FN("xc");
    pass_t job = { .basis = basis, .grid = grid, .blas = blas, .nmat = nterm, .level = level, .dens = dens, .fields = fields };
    return run_grad(&job, nthreads, rows);
}

typedef struct {
    pass_t pass;
    int64_t natom;
    const int64_t *fn_atm, *own;
} grad_mol_t;

static void grad_mol_blk(const gdft_blas *restrict blas, const eval_t *restrict e, const dens_t *restrict s,
    const double *phi, int64_t na, int64_t np, int level, const wtd_t *restrict w,
    const int64_t *restrict fn_atm, const int64_t *restrict own_blk,
    double *z, double *t, double *h, int have_h, double *u, double *grad) {
    for (int64_t i = 0; i < na; i++) {
        double *restrict zr = z + i * np;
        const double *restrict v = phi + i * np;
        if (level) {
            const double *restrict gx = v + na * np, *restrict gy = gx + na * np, *restrict gz = gy + na * np;
            const double *restrict w0 = w->v0, *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
            SIMD for (int64_t p = 0; p < np; p++)
                zr[p] = w0[p] * v[p] + wx[p] * gx[p] + wy[p] * gy[p] + wz[p] * gz[p];
        } else {
            const double *restrict w0 = w->v0;
            SIMD for (int64_t p = 0; p < np; p++) zr[p] = w0[p] * v[p];
        }
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->dsub, na, z, np, 0.0, t, np);
    if (level) {
        if (!have_h)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->dsub, na, phi, np, 0.0, h, np);
        if (level == MGGA)
            for (int b = 0; b < 3; b++)
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->dsub, na, phi + (b + 1) * na * np, np, 0.0,
                    u + b * na * np, np);
    }
    const int64_t O0 = np > 0 ? own_blk[0] : -1;
    int uniform_own = 1;
    for (int64_t p = 1; p < np; p++) {
        if (own_blk[p] != O0) {
            uniform_own = 0;
            break;
        }
    }
    /* Exact Johnson-Gill-Pople (1993) owner-atom grid-point motion: for each point p owned by O = own_blk[p]
     * and AO i on atom A = fn_atm[e->fns[i]], if A != O accumulate -2*val on A and +2*val on O (A == O cancels). */
    for (int64_t i = 0; i < na; i++) {
        const int64_t A = fn_atm[e->fns[i]];
        if (uniform_own && A == O0)
            continue;
        const double *restrict ti = t + i * np;
        const double *restrict gx = phi + (1 * na + i) * np;
        const double *restrict gy = phi + (2 * na + i) * np;
        const double *restrict gz = phi + (3 * na + i) * np;
        double wtd[3][CHUNK] _XC_ALIGN;
        if (level) {
            const double *restrict hr = h + i * np;
            for (int b = 0; b < 3; b++) {
                SIMD for (int64_t p = 0; p < np; p++) wtd[b][p] = w->vg[b][p] * hr[p];
                if (level == MGGA) {
                    const double *restrict ur = u + (b * na + i) * np;
                    SIMD for (int64_t p = 0; p < np; p++) wtd[b][p] += 0.5 * w->vt[p] * ur[p];
                }
            }
        }
        if (uniform_own) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            if (level) {
                const double *restrict hxx = phi + (GRAD_PAIR[0][0] * na + i) * np;
                const double *restrict hxy = phi + (GRAD_PAIR[0][1] * na + i) * np;
                const double *restrict hxz = phi + (GRAD_PAIR[0][2] * na + i) * np;
                const double *restrict hyy = phi + (GRAD_PAIR[1][1] * na + i) * np;
                const double *restrict hyz = phi + (GRAD_PAIR[1][2] * na + i) * np;
                const double *restrict hzz = phi + (GRAD_PAIR[2][2] * na + i) * np;
#pragma omp simd reduction(+ : s0, s1, s2)
                for (int64_t p = 0; p < np; p++) {
                    const double tp = ti[p], wx = wtd[0][p], wy = wtd[1][p], wz = wtd[2][p];
                    s0 += 2.0 * (gx[p] * tp + hxx[p] * wx + hxy[p] * wy + hxz[p] * wz);
                    s1 += 2.0 * (gy[p] * tp + hxy[p] * wx + hyy[p] * wy + hyz[p] * wz);
                    s2 += 2.0 * (gz[p] * tp + hxz[p] * wx + hyz[p] * wy + hzz[p] * wz);
                }
            } else {
#pragma omp simd reduction(+ : s0, s1, s2)
                for (int64_t p = 0; p < np; p++) {
                    const double tp = 2.0 * ti[p];
                    s0 += gx[p] * tp;
                    s1 += gy[p] * tp;
                    s2 += gz[p] * tp;
                }
            }
            grad[3 * A + 0] -= s0;
            grad[3 * A + 1] -= s1;
            grad[3 * A + 2] -= s2;
            grad[3 * O0 + 0] += s0;
            grad[3 * O0 + 1] += s1;
            grad[3 * O0 + 2] += s2;
            continue;
        }
        double fv0[CHUNK] _XC_ALIGN;
        double fv1[CHUNK] _XC_ALIGN;
        double fv2[CHUNK] _XC_ALIGN;
        if (level) {
            const double *restrict hxx = phi + (GRAD_PAIR[0][0] * na + i) * np;
            const double *restrict hxy = phi + (GRAD_PAIR[0][1] * na + i) * np;
            const double *restrict hxz = phi + (GRAD_PAIR[0][2] * na + i) * np;
            const double *restrict hyy = phi + (GRAD_PAIR[1][1] * na + i) * np;
            const double *restrict hyz = phi + (GRAD_PAIR[1][2] * na + i) * np;
            const double *restrict hzz = phi + (GRAD_PAIR[2][2] * na + i) * np;
            SIMD for (int64_t p = 0; p < np; p++) {
                const double tp = ti[p], wx = wtd[0][p], wy = wtd[1][p], wz = wtd[2][p];
                fv0[p] = 2.0 * (gx[p] * tp + hxx[p] * wx + hxy[p] * wy + hxz[p] * wz);
                fv1[p] = 2.0 * (gy[p] * tp + hxy[p] * wx + hyy[p] * wy + hyz[p] * wz);
                fv2[p] = 2.0 * (gz[p] * tp + hxz[p] * wx + hyz[p] * wy + hzz[p] * wz);
            }
        } else {
            SIMD for (int64_t p = 0; p < np; p++) {
                const double tp = 2.0 * ti[p];
                fv0[p] = gx[p] * tp;
                fv1[p] = gy[p] * tp;
                fv2[p] = gz[p] * tp;
            }
        }
        double ga0 = 0.0, ga1 = 0.0, ga2 = 0.0;
        for (int64_t p = 0; p < np; p++) {
            const int64_t O = own_blk[p];
            if (O == A)
                continue;
            const double d0 = fv0[p], d1 = fv1[p], d2 = fv2[p];
            ga0 -= d0;
            ga1 -= d1;
            ga2 -= d2;
            grad[3 * O + 0] += d0;
            grad[3 * O + 1] += d1;
            grad[3 * O + 2] += d2;
        }
        grad[3 * A + 0] += ga0;
        grad[3 * A + 1] += ga1;
        grad[3 * A + 2] += ga2;
    }
}

static void grad_mol_wrk(void *ctx, int thr) {
    grad_mol_t *gm = ctx;
    pass_t *job = &gm->pass;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n;
    const int level = job->level, order = level ? 2 : 1;
    double *mine = job->parts + (size_t)thr * job->stride;
    memset(mine, 0, (size_t)job->stride * sizeof(double));
    eval_t e;
    dens_t s;
    double *z = fscr(0, 6 * n * CHUNK);
    if (!eval_scr(&e, job->basis, order) || !dens_scr(&s, n) || !z) {
        job->failed = 1;
        return;
    }
    double *t = z + n * CHUNK, *h = z + 2 * n * CHUNK, *u = z + 3 * n * CHUNK;
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na, np;
        const double *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        const double *w = grid->wts + h0;
        if (job->fields) {
            const int64_t ntot = grid->blks[grid->nblk];
            for (int64_t m = 0; m < job->nmat; m++) {
                wtd_t wtd;
                const double *f = job->fields + m * 5 * ntot + h0;
                SIMD for (int64_t p = 0; p < np; p++) wtd.v0[p] = w[p] * f[p];
                if (level) {
                    for (int a = 0; a < 3; a++) {
                        const double *fa = f + (a + 1) * ntot;
                        SIMD for (int64_t p = 0; p < np; p++) wtd.vg[a][p] = w[p] * fa[p];
                    }
                    if (level == MGGA) {
                        const double *ft = f + 4 * ntot;
                        SIMD for (int64_t p = 0; p < np; p++) wtd.vt[p] = w[p] * ft[p];
                    }
                }
                xc_gather(job->dens + m * n2, n, e.fns, na, s.dsub);
                grad_mol_blk(job->blas, &e, &s, phi, na, np, level, &wtd, gm->fn_atm, gm->own + h0, z, t, h, 0, u, mine);
            }
        } else {
            vals_t v[2];
            deriv_t d;
            int have_x = 0;
            for (int64_t spin = 0; spin < job->nmat; spin++)
                have_x = blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens + spin * n2, NULL, 0.0,
                    job->occ ? job->occ[spin] : NULL, job->occ ? job->nocc[spin] : 0, NULL, 0, &v[spin]);
            blk_xcfun(job->xc, &job->k, job->nmat, level, np, v, &d);
            for (int64_t m = 0; m < job->nmat; m++) {
                wtd_t wtd;
                blk_wts(job->nmat, m, level, np, w, &d, v, &wtd);
                xc_gather(job->dens + m * n2, n, e.fns, na, s.dsub);
                const int use_x = (job->nmat == 1 && level == GGA && have_x);
                grad_mol_blk(job->blas, &e, &s, phi, na, np, level, &wtd, gm->fn_atm, gm->own + h0, z, t, use_x ? s.x : h, use_x, u, mine);
            }
        }
    }
}

int gdft_xc_grad_mol(const void *restrict basis, const void *restrict grid, const void *restrict xc,
    const void *restrict blas, int64_t nspin, int level, int64_t natom, const int64_t *restrict fn_atm,
    const int64_t *restrict own, const double *restrict dens, const double *restrict fields,
    const double *const *restrict occ_ptrs, const int64_t *restrict nocc, int nthreads, double *restrict grad) {
    GDFT_SPAN_FN("xc");
    if (natom <= 0)
        return 0;
    grad_mol_t gm = {
        .pass = { .basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(),
                  .nmat = nspin, .level = level, .dens = dens, .fields = fields, .occ = occ_ptrs, .nocc = nocc,
                  .stride = 3 * natom },
        .natom = natom,
        .fn_atm = fn_atm,
        .own = own
    };
    gm.pass.parts = fscr(1, nthreads * 3 * natom);
    if (!gm.pass.parts)
        return 1;
    run_pass(&gm.pass, nthreads, grad_mol_wrk);
    if (!gm.pass.failed) {
        double *tot = fscr(2, 3 * natom);
        if (!tot)
            return 1;
        freduce(tot, gm.pass.parts, 3 * natom, nthreads);
        for (int64_t i = 0; i < 3 * natom; i++)
            grad[i] += tot[i];
    }
    return gm.pass.failed;
}

/* Block access to the grid: screening every block, selecting its significant functions, and filling the basis-value
 * cache. A block carries the functions whose value or gradient exceeds the value cutoff somewhere on it; every pass
 * works on that list, whether it reads the values from the cache or evaluates them. */

int eval_scr(eval_t *restrict e, const gdft_xcbas *restrict b, int order) {
    e->phi = fscr(4, comp_cnt(order) * b->nao * CHUNK);
    e->mono = fscr(5, b->nmono_tot * CHUNK);
    e->fns = (int64_t *)iscr(6, b->nao);
    e->shs = (int64_t *)iscr(7, b->nshell);
    e->geom = (int64_t *)iscr(12, b->nao);
    return e->phi && e->mono && e->fns && e->shs && e->geom;
}

static int64_t eval_scr_need(const gdft_xcbas *restrict b, int order, int64_t max_na, int64_t max_np, int any_uncached) {
    const int64_t np = max_np > 0 ? max_np : 1;
    const int64_t na_phi = any_uncached ? b->nao : (max_na > 0 ? max_na : 1);
    const int64_t nphi = comp_cnt(order) * na_phi * np;
    const int64_t nmono = any_uncached ? b->nmono_tot * np : 1;
    const int64_t nsh = any_uncached && b->nshell > 0 ? b->nshell : 1;
    const int64_t nfn = b->nao > 0 ? b->nao : 1;
    return (nphi > 0 ? nphi : 1) + (nmono > 0 ? nmono : 1) + 2 * nfn + nsh;
}

static double *eval_scr_bind(eval_t *restrict e, double *buf, const gdft_xcbas *restrict b, int order, int64_t max_na,
    int64_t max_np, int any_uncached) {
    const int64_t np = max_np > 0 ? max_np : 1;
    const int64_t na_phi = any_uncached ? b->nao : (max_na > 0 ? max_na : 1);
    const int64_t nphi = comp_cnt(order) * na_phi * np;
    const int64_t nmono = any_uncached ? b->nmono_tot * np : 1;
    const int64_t nsh = any_uncached && b->nshell > 0 ? b->nshell : 1;
    const int64_t nfn = b->nao > 0 ? b->nao : 1;
    e->phi = buf; buf += (nphi > 0 ? nphi : 1);
    e->mono = buf; buf += (nmono > 0 ? nmono : 1);
    e->fns = (int64_t *)buf; buf += nfn;
    e->shs = (int64_t *)buf; buf += nsh;
    e->geom = (int64_t *)buf; buf += nfn;
    return buf;
}

void blk_pts(const gdft_xcgrid *restrict g, int64_t blk, double *xyz, int64_t *restrict np) {
    const int64_t h0 = g->blks[blk];
    *np = g->blks[blk + 1] - h0;
    for (int64_t p = 0; p < *np; p++)
        for (int a = 0; a < 3; a++)
            xyz[a * CHUNK + p] = g->pts[3 * (h0 + p) + a];
}

/* Move the kept rows of every component of phi (ncomp, from, np) to the front: (ncomp, to, np), kept a subsequence of
 * the evaluated list, so destinations never pass sources. */
/* Evaluate one block into out (ncomp, kept, np), going through the wider geometric list when it differs. */
static void eval_blk_kept(const gdft_xcbas *b, const double *xyz, int64_t np, int order, double *restrict phi,
    const int64_t *shs, int64_t nact_sh, const int64_t *restrict keep_fns, int64_t kept, double *restrict monos);

static void eval_kept(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, eval_t *restrict e, int64_t blk, int order, double *out) {
    double xyz[3 * CHUNK] _XC_ALIGN;
    int64_t np, nshell = 0, geom = 0, fi = 0;
    blk_pts(g, blk, xyz, &np);
    const int64_t kept = g->act[blk];
    int64_t s0 = 0, hi = b->nshell;
    if (kept > 0) {
        const int64_t first = e->fns[0];
        while (s0 < hi) {
            const int64_t mid = s0 + (hi - s0) / 2;
            if (b->fn0[mid] + b->nfn[mid] <= first)
                s0 = mid + 1;
            else
                hi = mid;
        }
    }
    for (int64_t s = s0; s < b->nshell && fi < kept; s++) {
        const int64_t f0 = b->fn0[s], nf = b->nfn[s], f1 = f0 + nf;
        if (e->fns[fi] < f1) {
            e->shs[nshell++] = s;
            for (int64_t f = 0; f < nf; f++)
                e->geom[geom++] = f0 + f;
            while (fi < kept && e->fns[fi] < f1)
                fi++;
        }
    }
    if (geom == kept) {
        eval_blk(b, xyz, np, order, out, kept * np, np, e->shs, nshell, e->mono);
        return;
    }
    eval_blk_kept(b, xyz, np, order, out, e->shs, nshell, e->fns, kept, e->mono);
}

/* Basis values of one block with derivatives up to order (component stride na * np) and its function list in
 * e->functions, from the cache when it holds them. */
const double *blk_bas(const gdft_xcbas *b, const gdft_xcgrid *g, eval_t *e, int64_t blk, int order, int64_t *na,
    int64_t *np) {
    *np = g->blks[blk + 1] - g->blks[blk];
    *na = g->act[blk];
    if (*na == 0)
        return NULL;
    memcpy(e->fns, g->fns + g->starts[blk], (size_t)*na * sizeof(int64_t));
    if (g->cache && order <= g->cache_ord && g->offs[blk] >= 0)
        return g->cache + g->offs[blk];
    eval_kept(b, g, e, blk, order, e->phi);
    return e->phi;
}

typedef struct {
    const gdft_xcbas *b;
    const gdft_xcgrid *g;
    int64_t *act, *fns;
    double cut;
    int64_t next;
    int failed;
} grid_job_t;

static void scr_wrk(void *ctx, int thr) {
    (void)thr;
    grid_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    eval_t e;
    if (!eval_scr(&e, b, 0)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, job->g->nblk) {
        double xyz[3 * CHUNK];
        int64_t np;
        blk_pts(job->g, blk, xyz, &np);
        job->act[blk] = scr_blk(b, xyz, np, e.fns, e.shs, NULL);
    }
}

/* Geometric screening: the function count of the shells reaching every block. */
int gdft_xc_scr(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads, int64_t *restrict act) {
    GDFT_SPAN_FN("xc");
    grid_job_t job = { .b = b, .g = g, .act = act };
    parallel_run(nthreads, scr_wrk, &job);
    return job.failed;
}

static void select_wrk(void *ctx, int thr) {
    (void)thr;
    grid_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    const int order = g->cache_ord > 0 ? 1 : 0;
    const int ncomp = (int)comp_cnt(order);
    eval_t e;
    if (!eval_scr(&e, b, order)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, g->nblk) {
        double xyz[3 * CHUNK] _XC_ALIGN;
        int64_t np, nshell = 0, kept = 0;
        blk_pts(g, blk, xyz, &np);
        const int64_t na = scr_blk(b, xyz, np, e.geom, e.shs, &nshell);
        if (na)
            eval_blk(b, xyz, np, order, e.phi, na * np, np, e.shs, nshell, e.mono);
        int64_t *list = job->fns + g->starts[blk];
        for (int64_t i = 0; i < na; i++) {
            double max = 0.0;
            for (int c = 0; c < ncomp; c++) {
                const double *restrict v = e.phi + (c * na + i) * np;
#pragma omp simd reduction(max : max)
                for (int64_t p = 0; p < np; p++)
                    max = fmax(max, fabs(v[p]));
            }
            if (max > job->cut)
                list[kept++] = e.geom[i];
        }
        job->act[blk] = kept;
    }
}

/* Keep, per block, the functions whose value or gradient exceeds cutoff somewhere: functions (sum of geometric counts,
 * each block's list at g->starts[block]) and their counts in active. */
int gdft_xc_select(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads, double cut, int64_t *restrict fns, int64_t *restrict act) {
    GDFT_SPAN_FN("xc");
    grid_job_t job = { .b = b, .g = g, .act = act, .fns = fns, .cut = cut };
    parallel_run(nthreads, select_wrk, &job);
    return job.failed;
}

static void fill_wrk(void *ctx, int thr) {
    (void)thr;
    grid_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    eval_t e;
    if (!eval_scr(&e, b, (int)g->cache_ord)) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, g->nblk) {
        if (g->offs[blk] < 0 || !g->act[blk])
            continue;
        memcpy(e.fns, g->fns + g->starts[blk], (size_t)g->act[blk] * sizeof(int64_t));
        eval_kept(b, g, &e, blk, (int)g->cache_ord, g->cache + g->offs[blk]);
    }
}

int gdft_xc_cache(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads) {
    GDFT_SPAN_FN("xc");
    grid_job_t job = { .b = b, .g = g };
    parallel_run(nthreads, fill_wrk, &job);
    return job.failed;
}

typedef struct {
    const gdft_xcbas *b;
    const gdft_xcgrid *g;
    int64_t *act, *tmp_fns, *offs;
    double cut;
    int64_t next;
    int failed;
} sel_cache_job_t;

static void sel_cache_wrk(void *ctx, int thr) {
    (void)thr;
    sel_cache_job_t *job = ctx;
    const gdft_xcbas *b = job->b;
    const gdft_xcgrid *g = job->g;
    const int order = g->cache_ord > 0 ? 1 : 0;
    const int ncomp = (int)comp_cnt(order);
    eval_t e;
    double *wbuf = fscr(0, eval_scr_need(b, order, b->nao, CHUNK, 1));
    if (!wbuf) {
        job->failed = 1;
        return;
    }
    eval_scr_bind(&e, wbuf, b, order, b->nao, CHUNK, 1);
    FOR_EACH(blk, job->next, g->nblk) {
        double xyz[3 * CHUNK] _XC_ALIGN;
        int64_t np, nshell = 0, kept = 0;
        blk_pts(g, blk, xyz, &np);
        const int64_t na = scr_blk(b, xyz, np, e.geom, e.shs, &nshell);
        if (na)
            eval_blk(b, xyz, np, order, e.phi, na * np, np, e.shs, nshell, e.mono);
        int64_t *list = job->tmp_fns + g->starts[blk];
        double wscl = 1.0;
        if (g->wts) {
            const double *w = g->wts + g->blks[blk];
            double wsum = 0.0;
#pragma omp simd reduction(+ : wsum)
            for (int64_t p = 0; p < np; p++) wsum += w[p];
            if (wsum < _XC_WT_SCALE_REF)
                wscl = fmax(wsum / _XC_WT_SCALE_REF, _XC_WT_SCALE_MIN);
        }
        const double cut = job->cut / wscl;
        for (int64_t i = 0; i < na; i++) {
            double max = 0.0;
            for (int c = 0; c < ncomp; c++) {
                const double *restrict v = e.phi + (c * na + i) * np;
#pragma omp simd reduction(max : max)
                for (int64_t p = 0; p < np; p++)
                    max = fmax(max, fabs(v[p]));
                if (max > cut)
                    break;
            }
            if (max > cut)
                list[kept++] = e.geom[i];
        }
        job->act[blk] = kept;
        job->offs[blk] = -1;
    }
}

int gdft_xc_select_cache(const gdft_xcbas *restrict b, const gdft_xcgrid *restrict g, int nthreads, double cut,
    int64_t *restrict tmp_fns, int64_t *restrict act, int64_t *restrict starts,
    int64_t *restrict offs, int64_t **fns_out, double **cache_out) {
    GDFT_SPAN_FN("xc");
    const int nth = nthreads > 0 ? nthreads : 1;
    const int64_t nblk = g->nblk;
    sel_cache_job_t job = {
        .b = b, .g = g, .act = act, .tmp_fns = tmp_fns, .offs = offs, .cut = cut
    };
    parallel_run(nth, sel_cache_wrk, &job);
    if (job.failed)
        return 1;
    int64_t tot_fns = 0;
    for (int64_t blk = 0; blk < nblk; blk++) {
        starts[blk] = tot_fns;
        tot_fns += act[blk];
    }
    int64_t *fns = malloc((size_t)(tot_fns > 0 ? tot_fns : 1) * sizeof(int64_t));
    if (!fns)
        return 1;
    for (int64_t blk = 0; blk < nblk; blk++) {
        const int64_t kept = act[blk];
        if (kept)
            memcpy(fns + starts[blk], tmp_fns + blk * b->nao, (size_t)kept * sizeof(int64_t));
    }
    *fns_out = fns;
    *cache_out = NULL;
    return 0;
}

/* Vectorized Slater, Perdew-Wang 92, and PBE energies and first derivatives. */

#define PI 3.14159265358979323846
#define FLOOR 1.0e-15

static const double KERNEL_THIRD = 1.0 / 3.0, _XC_FOUR_THIRDS = 4.0 / 3.0;

const_t consts(void) {
    const_t c;
    c.lda_ex = -0.73855876638202241; /* -3/4 (3 / pi)^(1/3) */
    c.wigner = 0.62035049089940002; /* (3 / 4 pi)^(1/3) */
    c.fermi = 3.0936677262801355; /* (3 pi^2)^(1/3) */
    c.gamma = 0.031090690869654895; /* (1 - ln 2) / pi^2 */
    c.beta_over_gamma = 2.1461263975837497;
    c.curv = 1.7099209341613654; /* 4 / (9 (2^(1/3) - 1)) */
    c.two_four_thirds = 0.51984209978974633; /* 2^(4/3) - 2 */
    return c;
}

#define KAPPA 0.804
#define BETA_X 0.2195149727645171
#define BETA_C 0.06672455060314922

__attribute__((always_inline)) static inline void pw92_branch(double r, double amp, double alpha, double c1, double c2, double c3, double c4,
    double *energy, double *deriv) {
    const double h = sqrt(r), th = r * h, r2 = r * r;
    const double poly = 2.0 * amp * (c1 * h + c2 * r + c3 * th + c4 * r2);
    const double dpoly = 2.0 * amp * (0.5 * c1 / h + c2 + 1.5 * c3 * h + 2.0 * c4 * r);
    /* The argument is a unit plus a small term, so adding the unit first would lose the term's leading digits. */
    const double logarithm = gdft_log1p_d(1.0 / poly);
    *energy = -2.0 * amp * (1.0 + alpha * r) * logarithm;
    *deriv = -2.0 * amp * alpha * logarithm + 2.0 * amp * (1.0 + alpha * r) * dpoly / (poly * (poly + 1.0));
}

/* lda_c_pw keeps the published amplitudes and curvature; gga_c_pbe uses libxc's pw_mod digits. */
#define PW92P_PARA 0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
#define PW92P_FERRO 0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517
#define PW92P_STIFF 0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671
#define PW92_CURV 1.709921
#define PW92_PARA 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
#define PW92_FERRO 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517
#define PW92_STIFF 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671

__attribute__((always_inline)) static inline void pw92_spin(const const_t *k, int mod, double r, double z, double *energy, double *dr,
    double *dz) {
    double e0, d0, e1, d1, a, da;
    if (mod) {
        pw92_branch(r, PW92_PARA, &e0, &d0);
        pw92_branch(r, PW92_FERRO, &e1, &d1);
        pw92_branch(r, PW92_STIFF, &a, &da);
    } else {
        pw92_branch(r, PW92P_PARA, &e0, &d0);
        pw92_branch(r, PW92P_FERRO, &e1, &d1);
        pw92_branch(r, PW92P_STIFF, &a, &da);
    }
    const double curv = mod ? k->curv : PW92_CURV;
    const double stiff = -a, dstiffness = -da;
    const double plus = 1.0 + z, minus = 1.0 - z, cp = gdft_cbrt_d(plus), cm = gdft_cbrt_d(minus);
    const double f = (plus * cp + minus * cm - 2.0) / k->two_four_thirds;
    const double df = _XC_FOUR_THIRDS * (cp - cm) / k->two_four_thirds;
    const double z3 = z * z * z, z4 = z3 * z, diff = e1 - e0;
    *energy = e0 + stiff * f * (1.0 - z4) / curv + diff * f * z4;
    *dr = d0 + dstiffness * f * (1.0 - z4) / curv + (d1 - d0) * f * z4;
    *dz = stiff * (df * (1.0 - z4) - 4.0 * f * z3) / curv + diff * (df * z4 + 4.0 * f * z3);
}

/* The sigma derivative is a ratio whose denominator, the gradient invariant, goes subnormal on the far tail of a grid
 * while the numerator stays small enough that the ratio itself is ordinary. Under -ffast-math a division may become a
 * reciprocal multiplication, and the reciprocal of a subnormal gradient overflows to infinity, which then poisons the
 * whole matrix; flooring the denominator keeps the ratio finite. Points this far out carry quadrature weights many
 * orders of magnitude below the sum they feed, so the flooring cannot move any integral. */
#define GRAD_FLR 1.0e-30

/* Sigma times the inverse square of the density scale: the reduced gradient at the heart of PBE. On the far tail of a
 * grid (density near 1e-15) that scale underflows before the gradient does, so the reciprocal alone reaches infinity in
 * single precision and the products of it become not-a-number. The enhancement is saturated far below this cap, and the
 * cap keeps every ratio that follows finite; a zero gradient stays exactly zero. */
#define RED_MAX 1.0e30

__attribute__((always_inline)) static inline double red_grad(double product) {
    return product < RED_MAX ? product : RED_MAX;
}

/* exp(x) - 1 by its series near zero, where the subtraction loses the leading digits: the correlation variable below
 * is a difference of an exponential and one, and its clamp used to send every derivative that follows to infinity.
 * Both forms are evaluated and one selected, so the point loop stays vectorizable. */
__attribute__((always_inline)) static inline double pbe_expm1(double x) {
    const int ok = x > -0.5 && x < 0.5;
    const double y = ok ? x : 0.0;
    const double ser = y * (1.0 + y * (0.5 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y * (1.0 / 120.0 + y * (1.0 / 720.0 + y * (1.0 / 5040.0)))))));
    const double ex = gdft_exp_d(x) - 1.0;
    return ok ? ser : ex;
}

/* Enhancement and its two derivatives of the PBE correlation term.
 *
 * The published form is R = P (1 + u) / (1 + u + u^2) with u = P / Q, P = (beta/gamma) t^2 and Q = expm1(-eps_c/gamma).
 * Both P and Q are unbounded in different regimes, and forming u, u^2 and u^4 in single precision overflows to infinity
 * on a compiler that keeps the association, which is what gcc did on a cluster node while clang folded it away.
 * Multiplying numerator and denominator by Q^2 gives R = P Q (P + Q) / (P^2 + P Q + Q^2), which is bounded for any
 * density and any gradient once P and Q are scaled by the larger of the two: with d = p^2 + p q + q^2 and the larger
 * of p and q equal to one, every product stays below four. slope is dR/dt^2 at fixed Q, energy is dR/deps_c. */
typedef struct {
    double val, slp, e;
} enh_t;

__attribute__((always_inline)) static inline enh_t pbe_corr(const const_t *k, double P, double Q,
    double gamma) {
    const int on = P > 0.0 && Q > 0.0;
    const double p = on ? P : 1.0, q = on ? Q : 1.0;
    const int gt = p > q;
    const double hi = gt ? p : q, lo = gt ? q : p;
    const double t = lo / hi, d = 1.0 + t * (1.0 + t), rd = 1.0 / (d * d);
    const double c3 = t * t * t * (2.0 + t), c1 = 1.0 + 2.0 * t;
    enh_t out;
    out.val = on ? lo * ((1.0 + t) / d) : 0.0;
    out.slp = on ? k->beta_over_gamma * (gt ? c3 : c1) * rd : 0.0;
    out.e = on ? -(1.0 + q) / gamma * (gt ? c1 : c3) * rd : 0.0;
    return out;
}

void slater(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho, double *restrict exc,
    double *restrict vr) {
    /* The coefficient is loaded once: a member access inside the loop body keeps the vectorizer from proving the
     * loop is a pure pointwise map. */
    const double coeff = k->lda_ex;
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const double e = on ? coeff * gdft_cbrt_d(on ? rho[p] : 1.0) : 0.0;
            exc[p] += wt * e;
            vr[p] += wt * _XC_FOUR_THIRDS * e;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const double a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR, ona = a >= FLOOR, onb = b >= FLOOR;
        const double ea = on && ona ? coeff * gdft_cbrt_d(ona ? 2.0 * a : 1.0) : 0.0;
        const double eb = on && onb ? coeff * gdft_cbrt_d(onb ? 2.0 * b : 1.0) : 0.0;
        exc[p] += on ? wt * (a * ea + b * eb) / (on ? total : 1.0) : 0.0;
        vr[2 * p] += wt * _XC_FOUR_THIRDS * ea;
        vr[2 * p + 1] += wt * _XC_FOUR_THIRDS * eb;
    }
}

void pw92(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho, double *restrict exc,
    double *restrict vr) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const double w = on ? wt : 0.0, rad = k->wigner / gdft_cbrt_d(on ? rho[p] : 1.0);
            double e, d;
            pw92_branch(rad, PW92P_PARA, &e, &d);
            exc[p] += w * e;
            vr[p] += w * (e - KERNEL_THIRD * rad * d);
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const double a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR;
        const double w = on ? wt : 0.0, safe = on ? total : 1.0;
        double z = (a - b) / safe;
        z = z > 0.999999999999 ? 0.999999999999 : (z < -0.999999999999 ? -0.999999999999 : z);
        const double rad = k->wigner / gdft_cbrt_d(safe);
        double e, dr, dz;
        pw92_spin(k, 0, rad, z, &e, &dr, &dz);
        const double com = e - KERNEL_THIRD * rad * dr;
        exc[p] += w * e;
        vr[2 * p] += w * (com + (1.0 - z) * dz);
        vr[2 * p + 1] += w * (com - (1.0 + z) * dz);
    }
}

/* Exchange of one spin from its density and gradient invariant: energy per electron, potential, sigma derivative. */
__attribute__((always_inline)) static inline void pbe_x_spin(const const_t *k, double dens, double sigma, double *e, double *vr, double *vs) {
    const int on = dens >= FLOOR;
    const double doubled = on ? 2.0 * dens : 1.0, c = gdft_cbrt_d(doubled);
    const double denom = 2.0 * k->fermi * c * doubled, inv = 1.0 / (denom * denom);
    const double s2 = sigma > 0.0 ? red_grad(4.0 * sigma * inv) : 0.0;
    const double d = KAPPA + BETA_X * s2, r = 1.0 / d;
    const double f = 1.0 + KAPPA - KAPPA * KAPPA * r, dfs = KAPPA * KAPPA * BETA_X * s2 * r * r;
    const double local = k->lda_ex * c, energy = local * f;
    *e = on ? energy : 0.0;
    *vr = on ? _XC_FOUR_THIRDS * energy - (8.0 / 3.0) * local * dfs : 0.0;
    *vs = on && sigma > 0.0 ? dens * local * dfs / (sigma > GRAD_FLR ? sigma : GRAD_FLR) : 0.0;
}

void pbe_x(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const double w = on ? wt : 0.0, dens = on ? rho[p] : 1.0, c = gdft_cbrt_d(dens);
            const double denom = 2.0 * k->fermi * c * dens, inv = 1.0 / (denom * denom);
            const double s2 = sigma[p] > 0.0 ? red_grad(sigma[p] * inv) : 0.0;
            const double d = KAPPA + BETA_X * s2, r = 1.0 / d;
            /* The derivative products are formed against s2 and divided by sigma at the end, so neither df nor the
             * reciprocal scale has to be finite on its own. */
            const double f = 1.0 + KAPPA - KAPPA * KAPPA * r, dfs = KAPPA * KAPPA * BETA_X * s2 * r * r;
            const double local = k->lda_ex * c, energy = local * f;
            exc[p] += w * energy;
            vr[p] += w * (_XC_FOUR_THIRDS * energy - (8.0 / 3.0) * local * dfs);
            vs[p] += sigma[p] > 0.0 ? w * dens * local * dfs / (sigma[p] > GRAD_FLR ? sigma[p] : GRAD_FLR) : 0.0;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const double a = rho[2 * p], b = rho[2 * p + 1], total = a + b;
        const int on = total >= FLOOR;
        const double w = on ? wt : 0.0;
        double ea, pa, sa, eb, pb, sb;
        pbe_x_spin(k, a, sigma[3 * p], &ea, &pa, &sa);
        pbe_x_spin(k, b, sigma[3 * p + 2], &eb, &pb, &sb);
        exc[p] += w * (a * ea + b * eb) / (on ? total : 1.0);
        vr[2 * p] += w * pa;
        vr[2 * p + 1] += w * pb;
        vs[3 * p] += w * sa;
        vs[3 * p + 2] += w * sb;
    }
}

void pbe_c(const const_t *k, int64_t nspin, int64_t np, double wt, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs) {
    if (nspin == 1) {
        SIMD for (int64_t p = 0; p < np; p++) {
            const int on = rho[p] >= FLOOR;
            const double w = on ? wt : 0.0, dens = on ? rho[p] : 1.0, c = gdft_cbrt_d(dens);
            const double rad = k->wigner / c;
            double local, dlocal;
            pw92_branch(rad, PW92_PARA, &local, &dlocal);
            const double scr = sqrt(4.0 * k->fermi * c / PI);
            const double denom = 2.0 * scr * dens, inv = 1.0 / (denom * denom);
            const double t2 = sigma[p] > 0.0 ? red_grad(sigma[p] * inv) : 0.0;
            const enh_t enh = pbe_corr(k, k->beta_over_gamma * t2,
                pbe_expm1(-local / k->gamma), k->gamma);
            const double scl = 1.0 / (1.0 + enh.val);
            const double h = k->gamma * gdft_log1p_d(enh.val);
            const double dh_dt = k->gamma * enh.slp * scl;
            const double dh_dr = k->gamma * enh.e * scl * dlocal, energy = local + h;
            exc[p] += w * energy;
            vr[p] += w * (energy - KERNEL_THIRD * rad * (dlocal + dh_dr) - (7.0 / 3.0) * t2 * dh_dt);
            vs[p] += sigma[p] > 0.0 ? w * dens * dh_dt * t2 / (sigma[p] > GRAD_FLR ? sigma[p] : GRAD_FLR) : 0.0;
        }
        return;
    }
    SIMD for (int64_t p = 0; p < np; p++) {
        const double alpha = rho[2 * p], beta = rho[2 * p + 1], sum = alpha + beta;
        const int on = sum >= FLOOR;
        const double w = on ? wt : 0.0, tot = on ? sum : 1.0;
        const double grad = sigma[3 * p] + 2.0 * sigma[3 * p + 1] + sigma[3 * p + 2];
        double z = (alpha - beta) / tot;
        z = z > 0.999999999999 ? 0.999999999999 : (z < -0.999999999999 ? -0.999999999999 : z);
        const double c = gdft_cbrt_d(tot), rad = k->wigner / c;
        double local, dlocal, dz_local;
        pw92_spin(k, 1, rad, z, &local, &dlocal, &dz_local);
        const double cp = gdft_cbrt_d(1.0 + z), cm = gdft_cbrt_d(1.0 - z);
        const double phi = 0.5 * (cp * cp + cm * cm), dphi = KERNEL_THIRD * (1.0 / cp - 1.0 / cm);
        const double phi3 = phi * phi * phi;
        const double scr = sqrt(4.0 * k->fermi * c / PI);
        const double denom = 2.0 * phi * scr * tot, inv = 1.0 / (denom * denom);
        const double t2 = grad > 0.0 ? red_grad(grad * inv) : 0.0, gp = k->gamma * phi3;
        const enh_t enh = pbe_corr(k, k->beta_over_gamma * t2, pbe_expm1(-local / gp), gp);
        const double scl = 1.0 / (1.0 + enh.val);
        const double h = gp * gdft_log1p_d(enh.val);
        const double dh_dt = gp * enh.slp * scl;
        const double dh_de = gp * enh.e * scl;
        const double dh_dr = dh_de * dlocal;
        /* phi enters through gp in the exponential only, and that dependence cancels against gp: dR/dphi =
         * -3 eps_c dR/deps_c / phi, so the phi derivative needs no further narrowing. */
        const double dh_dphi = 3.0 * h / phi - 3.0 * local * dh_de / phi - 2.0 * t2 * dh_dt / phi;
        const double dh_dz = dh_de * dz_local + dh_dphi * dphi;
        const double energy = local + h;
        const double com = energy - KERNEL_THIRD * rad * (dlocal + dh_dr) - (7.0 / 3.0) * t2 * dh_dt;
        const double dz = dz_local + dh_dz,
                    s = grad > 0.0 ? w * tot * dh_dt * t2 / (grad > GRAD_FLR ? grad : GRAD_FLR) : 0.0;
        exc[p] += w * energy;
        vr[2 * p] += w * (com + (1.0 - z) * dz);
        vr[2 * p + 1] += w * (com - (1.0 + z) * dz);
        vs[3 * p] += s;
        vs[3 * p + 1] += 2.0 * s;
        vs[3 * p + 2] += s;
    }
}

/* Dual-ISA float64 SIMD primitives (AVX2/FMA3 4-wide, ARM64 NEON 2-wide, scalar fallback) for fused PBE. */
#if defined(__AVX2__) && defined(__FMA__)
#define XC_VLEN 4
typedef __m256d xc_vd;
typedef __m256d xc_vm;
static inline xc_vd vd_set1(double x) { return _mm256_set1_pd(x); }
static inline xc_vd vd_loadu(const double *p) { return _mm256_loadu_pd(p); }
static inline void vd_storeu(double *p, xc_vd v) { _mm256_storeu_pd(p, v); }
static inline xc_vd vd_add(xc_vd a, xc_vd b) { return _mm256_add_pd(a, b); }
static inline xc_vd vd_sub(xc_vd a, xc_vd b) { return _mm256_sub_pd(a, b); }
static inline xc_vd vd_mul(xc_vd a, xc_vd b) { return _mm256_mul_pd(a, b); }
static inline xc_vd vd_div(xc_vd a, xc_vd b) { return _mm256_div_pd(a, b); }
static inline xc_vd vd_fma(xc_vd a, xc_vd b, xc_vd c) { return _mm256_fmadd_pd(a, b, c); }
static inline xc_vd vd_sqrt(xc_vd a) { return _mm256_sqrt_pd(a); }
static inline xc_vd vd_max(xc_vd a, xc_vd b) { return _mm256_max_pd(a, b); }
static inline xc_vd vd_min(xc_vd a, xc_vd b) { return _mm256_min_pd(a, b); }
static inline xc_vm vd_ge(xc_vd a, xc_vd b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
static inline xc_vm vd_gt(xc_vd a, xc_vd b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
static inline xc_vm vd_lt(xc_vd a, xc_vd b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
static inline xc_vm vd_and(xc_vm a, xc_vm b) { return _mm256_and_pd(a, b); }
static inline xc_vd vd_sel(xc_vm m, xc_vd a, xc_vd b) { return _mm256_blendv_pd(b, a, m); }
static inline int vd_any(xc_vm m) { return _mm256_movemask_pd(m) != 0; }

static inline xc_vd vd_exp(xc_vd x) {
    x = vd_min(vd_max(x, vd_set1(-708.0)), vd_set1(709.0));
    const xc_vd k = _mm256_round_pd(vd_mul(x, vd_set1(1.44269504088896340736)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const xc_vd r = vd_fma(k, vd_set1(-6.93147180559945286227e-01), x);
    const xc_vd rem = vd_fma(k, vd_set1(-2.31904681384629955842e-17), r);
    xc_vd p = vd_set1(2.50521083854417187751e-08);
    p = vd_fma(p, rem, vd_set1(2.75573192239858906526e-07));
    p = vd_fma(p, rem, vd_set1(2.75573192239858906526e-06));
    p = vd_fma(p, rem, vd_set1(2.48015873015873015873e-05));
    p = vd_fma(p, rem, vd_set1(1.98412698412698412698e-04));
    p = vd_fma(p, rem, vd_set1(1.38888888888888888889e-03));
    p = vd_fma(p, rem, vd_set1(8.33333333333333333333e-03));
    p = vd_fma(p, rem, vd_set1(4.16666666666666666667e-02));
    p = vd_fma(p, rem, vd_set1(1.66666666666666666667e-01));
    p = vd_fma(p, rem, vd_set1(5.00000000000000000000e-01));
    p = vd_fma(p, rem, vd_set1(1.0));
    p = vd_fma(p, rem, vd_set1(1.0));
    /* IEEE-754 magic add puts (int32)k + 1023 in low bits of each 64-bit lane. */
    const __m256i ki = _mm256_castpd_si256(vd_add(k, vd_set1(6755399441055744.0 + 1023.0)));
    const xc_vd scale = _mm256_castsi256_pd(_mm256_slli_epi64(ki, 52));
    return vd_mul(p, scale);
}

static inline xc_vd vd_log(xc_vd x) {
    const __m256i bits = _mm256_castpd_si256(x);
    const __m256i shft = _mm256_add_epi64(_mm256_sub_epi64(bits, _mm256_set1_epi64x((long long)0x3fe6a09e667f3bcdULL)),
        _mm256_set1_epi64x((long long)(1023ULL << 52)));
    const __m256i expu = _mm256_srli_epi64(shft, 52);
    const __m256i expn_i = _mm256_sub_epi64(expu, _mm256_set1_epi64x(1023));
    const xc_vd m = _mm256_castsi256_pd(_mm256_sub_epi64(bits, _mm256_slli_epi64(expn_i, 52)));
    /* Convert small signed int64 expn_i in [-1023, 1023] to double via magic bias. */
    const xc_vd expn = vd_sub(_mm256_castsi256_pd(_mm256_or_si256(expu, _mm256_set1_epi64x((long long)0x4330000000000000ULL))),
        vd_set1(4503599627370496.0 + 1023.0));
    const xc_vd f = vd_div(vd_sub(m, vd_set1(1.0)), vd_add(m, vd_set1(1.0)));
    const xc_vd s = vd_mul(f, f);
    xc_vd p = vd_set1(1.0 / 23.0);
    p = vd_fma(p, s, vd_set1(1.0 / 21.0));
    p = vd_fma(p, s, vd_set1(1.0 / 19.0));
    p = vd_fma(p, s, vd_set1(1.0 / 17.0));
    p = vd_fma(p, s, vd_set1(1.0 / 15.0));
    p = vd_fma(p, s, vd_set1(1.0 / 13.0));
    p = vd_fma(p, s, vd_set1(1.0 / 11.0));
    p = vd_fma(p, s, vd_set1(1.0 / 9.0));
    p = vd_fma(p, s, vd_set1(1.0 / 7.0));
    p = vd_fma(p, s, vd_set1(1.0 / 5.0));
    p = vd_fma(p, s, vd_set1(1.0 / 3.0));
    const xc_vd ser = vd_fma(vd_mul(vd_set1(2.0), vd_mul(f, s)), p, vd_mul(vd_set1(2.0), f));
    return vd_fma(expn, vd_set1(6.93147180559945286227e-01), vd_fma(expn, vd_set1(2.31904681384629955842e-17), ser));
}

static inline xc_vd vd_cbrt(xc_vd x) {
    const __m256i bits = _mm256_castpd_si256(x);
    const __m256i u = _mm256_srli_epi64(bits, 52);
    const __m256i qu = _mm256_srli_epi32(_mm256_mullo_epi32(u, _mm256_set1_epi32(21846)), 16);
    const __m256i rem = _mm256_sub_epi64(u, _mm256_add_epi64(qu, _mm256_slli_epi64(qu, 1)));
    const __m256i nexp = _mm256_slli_epi64(_mm256_add_epi64(qu, _mm256_set1_epi64x(682)), 52);
    const xc_vd m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi64x((long long)0x000fffffffffffffULL)),
        _mm256_set1_epi64x((long long)0x3ff0000000000000ULL)));
    xc_vd y = vd_set1(-1.018009265e-02);
    y = vd_fma(y, m, vd_set1(9.247481104e-02));
    y = vd_fma(y, m, vd_set1(-3.575452490e-01));
    y = vd_fma(y, m, vd_set1(8.526681042e-01));
    y = vd_fma(y, m, vd_set1(4.225824271e-01));
    const xc_vd m2 = vd_add(m, m);
    for (int it = 0; it < 2; it++) {
        const xc_vd y3 = vd_mul(vd_mul(y, y), y);
        y = vd_mul(y, vd_div(vd_add(y3, m2), vd_add(vd_add(y3, y3), m)));
    }
    const xc_vm r1 = _mm256_castsi256_pd(_mm256_cmpeq_epi64(rem, _mm256_set1_epi64x(1)));
    const xc_vm r2 = _mm256_castsi256_pd(_mm256_cmpeq_epi64(rem, _mm256_set1_epi64x(2)));
    xc_vd rf = vd_sel(r1, vd_set1(1.2599210498948732), vd_set1(1.0));
    rf = vd_sel(r2, vd_set1(1.5874010519681994), rf);
    return vd_mul(vd_mul(y, rf), _mm256_castsi256_pd(nexp));
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
#define XC_VLEN 2
typedef float64x2_t xc_vd;
typedef uint64x2_t xc_vm;
static inline xc_vd vd_set1(double x) { return vdupq_n_f64(x); }
static inline xc_vd vd_loadu(const double *p) { return vld1q_f64(p); }
static inline void vd_storeu(double *p, xc_vd v) { vst1q_f64(p, v); }
static inline xc_vd vd_add(xc_vd a, xc_vd b) { return vaddq_f64(a, b); }
static inline xc_vd vd_sub(xc_vd a, xc_vd b) { return vsubq_f64(a, b); }
static inline xc_vd vd_mul(xc_vd a, xc_vd b) { return vmulq_f64(a, b); }
static inline xc_vd vd_div(xc_vd a, xc_vd b) { return vdivq_f64(a, b); }
static inline xc_vd vd_fma(xc_vd a, xc_vd b, xc_vd c) { return vfmaq_f64(c, a, b); }
static inline xc_vd vd_sqrt(xc_vd a) { return vsqrtq_f64(a); }
static inline xc_vd vd_max(xc_vd a, xc_vd b) { return vmaxq_f64(a, b); }
static inline xc_vd vd_min(xc_vd a, xc_vd b) { return vminq_f64(a, b); }
static inline xc_vm vd_ge(xc_vd a, xc_vd b) { return vcgeq_f64(a, b); }
static inline xc_vm vd_gt(xc_vd a, xc_vd b) { return vcgtq_f64(a, b); }
static inline xc_vm vd_lt(xc_vd a, xc_vd b) { return vcltq_f64(a, b); }
static inline xc_vm vd_and(xc_vm a, xc_vm b) { return vandq_u64(a, b); }
static inline xc_vd vd_sel(xc_vm m, xc_vd a, xc_vd b) { return vbslq_f64(m, a, b); }
static inline int vd_any(xc_vm m) { return (vgetq_lane_u64(m, 0) | vgetq_lane_u64(m, 1)) != 0; }

static inline xc_vd vd_exp(xc_vd x) {
    x = vd_min(vd_max(x, vd_set1(-708.0)), vd_set1(709.0));
    const xc_vd k = vrndnq_f64(vd_mul(x, vd_set1(1.44269504088896340736)));
    const xc_vd r = vd_fma(k, vd_set1(-6.93147180559945286227e-01), x);
    const xc_vd rem = vd_fma(k, vd_set1(-2.31904681384629955842e-17), r);
    xc_vd p = vd_set1(2.50521083854417187751e-08);
    p = vd_fma(p, rem, vd_set1(2.75573192239858906526e-07));
    p = vd_fma(p, rem, vd_set1(2.75573192239858906526e-06));
    p = vd_fma(p, rem, vd_set1(2.48015873015873015873e-05));
    p = vd_fma(p, rem, vd_set1(1.98412698412698412698e-04));
    p = vd_fma(p, rem, vd_set1(1.38888888888888888889e-03));
    p = vd_fma(p, rem, vd_set1(8.33333333333333333333e-03));
    p = vd_fma(p, rem, vd_set1(4.16666666666666666667e-02));
    p = vd_fma(p, rem, vd_set1(1.66666666666666666667e-01));
    p = vd_fma(p, rem, vd_set1(5.00000000000000000000e-01));
    p = vd_fma(p, rem, vd_set1(1.0));
    p = vd_fma(p, rem, vd_set1(1.0));
    const int64x2_t ki = vaddq_s64(vcvtq_s64_f64(k), vdupq_n_s64(1023));
    const xc_vd scale = vreinterpretq_f64_u64(vshlq_n_u64(vreinterpretq_u64_s64(ki), 52));
    return vd_mul(p, scale);
}

static inline xc_vd vd_log(xc_vd x) {
    const uint64x2_t bits = vreinterpretq_u64_f64(x);
    const uint64x2_t shft = vaddq_u64(vsubq_u64(bits, vdupq_n_u64(0x3fe6a09e667f3bcdULL)), vdupq_n_u64(1023ULL << 52));
    const int64x2_t expn_i = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(shft, 52)), vdupq_n_s64(1023));
    const xc_vd m = vreinterpretq_f64_u64(vsubq_u64(bits, vshlq_n_u64(vreinterpretq_u64_s64(expn_i), 52)));
    const xc_vd expn = vcvtq_f64_s64(expn_i);
    const xc_vd f = vd_div(vd_sub(m, vd_set1(1.0)), vd_add(m, vd_set1(1.0)));
    const xc_vd s = vd_mul(f, f);
    xc_vd p = vd_set1(1.0 / 23.0);
    p = vd_fma(p, s, vd_set1(1.0 / 21.0));
    p = vd_fma(p, s, vd_set1(1.0 / 19.0));
    p = vd_fma(p, s, vd_set1(1.0 / 17.0));
    p = vd_fma(p, s, vd_set1(1.0 / 15.0));
    p = vd_fma(p, s, vd_set1(1.0 / 13.0));
    p = vd_fma(p, s, vd_set1(1.0 / 11.0));
    p = vd_fma(p, s, vd_set1(1.0 / 9.0));
    p = vd_fma(p, s, vd_set1(1.0 / 7.0));
    p = vd_fma(p, s, vd_set1(1.0 / 5.0));
    p = vd_fma(p, s, vd_set1(1.0 / 3.0));
    const xc_vd ser = vd_fma(vd_mul(vd_set1(2.0), vd_mul(f, s)), p, vd_mul(vd_set1(2.0), f));
    return vd_fma(expn, vd_set1(6.93147180559945286227e-01), vd_fma(expn, vd_set1(2.31904681384629955842e-17), ser));
}

static inline xc_vd vd_cbrt(xc_vd x) {
    const uint64x2_t bits = vreinterpretq_u64_f64(x);
    const uint64x2_t u = vshrq_n_u64(bits, 52);
    const uint32x4_t u32 = vreinterpretq_u32_u64(u);
    const uint64x2_t qu = vshrq_n_u64(vreinterpretq_u64_u32(vmulq_u32(u32, vdupq_n_u32(21846u))), 16);
    const uint64x2_t rem = vsubq_u64(u, vaddq_u64(qu, vshlq_n_u64(qu, 1)));
    const uint64x2_t nexp = vshlq_n_u64(vaddq_u64(qu, vdupq_n_u64(682ULL)), 52);
    const xc_vd m = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(bits, vdupq_n_u64(0x000fffffffffffffULL)),
        vdupq_n_u64(0x3ff0000000000000ULL)));
    xc_vd y = vd_set1(-1.018009265e-02);
    y = vd_fma(y, m, vd_set1(9.247481104e-02));
    y = vd_fma(y, m, vd_set1(-3.575452490e-01));
    y = vd_fma(y, m, vd_set1(8.526681042e-01));
    y = vd_fma(y, m, vd_set1(4.225824271e-01));
    const xc_vd m2 = vd_add(m, m);
    for (int it = 0; it < 2; it++) {
        const xc_vd y3 = vd_mul(vd_mul(y, y), y);
        y = vd_mul(y, vd_div(vd_add(y3, m2), vd_add(vd_add(y3, y3), m)));
    }
    const xc_vm r1 = vceqq_u64(rem, vdupq_n_u64(1ULL));
    const xc_vm r2 = vceqq_u64(rem, vdupq_n_u64(2ULL));
    xc_vd rf = vd_sel(r1, vd_set1(1.2599210498948732), vd_set1(1.0));
    rf = vd_sel(r2, vd_set1(1.5874010519681994), rf);
    return vd_mul(vd_mul(y, rf), vreinterpretq_f64_u64(nexp));
}
#else
#define XC_VLEN 1
typedef double xc_vd;
typedef int xc_vm;
static inline xc_vd vd_set1(double x) { return x; }
static inline xc_vd vd_loadu(const double *p) { return *p; }
static inline void vd_storeu(double *p, xc_vd v) { *p = v; }
static inline xc_vd vd_add(xc_vd a, xc_vd b) { return a + b; }
static inline xc_vd vd_sub(xc_vd a, xc_vd b) { return a - b; }
static inline xc_vd vd_mul(xc_vd a, xc_vd b) { return a * b; }
static inline xc_vd vd_div(xc_vd a, xc_vd b) { return a / b; }
static inline xc_vd vd_fma(xc_vd a, xc_vd b, xc_vd c) { return __builtin_fma(a, b, c); }
static inline xc_vd vd_sqrt(xc_vd a) { return sqrt(a); }
static inline xc_vd vd_max(xc_vd a, xc_vd b) { return a > b ? a : b; }
static inline xc_vd vd_min(xc_vd a, xc_vd b) { return a < b ? a : b; }
static inline xc_vm vd_ge(xc_vd a, xc_vd b) { return a >= b; }
static inline xc_vm vd_gt(xc_vd a, xc_vd b) { return a > b; }
static inline xc_vm vd_lt(xc_vd a, xc_vd b) { return a < b; }
static inline xc_vm vd_and(xc_vm a, xc_vm b) { return a && b; }
static inline xc_vd vd_sel(xc_vm m, xc_vd a, xc_vd b) { return m ? a : b; }
static inline int vd_any(xc_vm m) { return m != 0; }
static inline xc_vd vd_exp(xc_vd x) { return gdft_exp_d(x); }
static inline xc_vd vd_log(xc_vd x) { return gdft_log_d(x); }
static inline xc_vd vd_cbrt(xc_vd x) { return gdft_cbrt_d(x); }
#endif

static inline xc_vd vd_log1p(xc_vd x) {
    const xc_vm ok = vd_and(vd_gt(x, vd_set1(-0.29)), vd_lt(x, vd_set1(0.41)));
    const xc_vd f = vd_sel(ok, vd_div(x, vd_add(vd_set1(2.0), x)), vd_set1(0.0));
    const xc_vd f2 = vd_mul(f, f);
    xc_vd p = vd_set1(1.0 / 19.0);
    p = vd_fma(p, f2, vd_set1(1.0 / 17.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 15.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 13.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 11.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 9.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 7.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 5.0));
    p = vd_fma(p, f2, vd_set1(1.0 / 3.0));
    const xc_vd ser = vd_fma(vd_mul(vd_set1(2.0), vd_mul(f, f2)), p, vd_mul(vd_set1(2.0), f));
    const xc_vd lg = vd_log(vd_sel(ok, vd_set1(2.0), vd_add(vd_set1(1.0), x)));
    return vd_sel(ok, ser, lg);
}

static inline xc_vd vd_expm1(xc_vd x) {
    const xc_vm ok = vd_and(vd_gt(x, vd_set1(-0.5)), vd_lt(x, vd_set1(0.5)));
    const xc_vd y = vd_sel(ok, x, vd_set1(0.0));
    xc_vd p = vd_set1(1.0 / 39916800.0);
    p = vd_fma(p, y, vd_set1(1.0 / 3628800.0));
    p = vd_fma(p, y, vd_set1(1.0 / 362880.0));
    p = vd_fma(p, y, vd_set1(1.0 / 40320.0));
    p = vd_fma(p, y, vd_set1(1.0 / 5040.0));
    p = vd_fma(p, y, vd_set1(1.0 / 720.0));
    p = vd_fma(p, y, vd_set1(1.0 / 120.0));
    p = vd_fma(p, y, vd_set1(1.0 / 24.0));
    p = vd_fma(p, y, vd_set1(1.0 / 6.0));
    p = vd_fma(p, y, vd_set1(0.5));
    p = vd_fma(p, y, vd_set1(1.0));
    const xc_vd ser = vd_mul(y, p);
    const xc_vd ex = vd_sub(vd_exp(x), vd_set1(1.0));
    return vd_sel(ok, ser, ex);
}

static inline void vd_pw92_branch(xc_vd r, xc_vd h, double amp, double alpha, double c1, double c2, double c3, double c4,
    xc_vd *energy, xc_vd *deriv) {
    const xc_vd th = vd_mul(r, h), r2 = vd_mul(r, r);
    const xc_vd a2 = vd_set1(2.0 * amp);
    const xc_vd poly = vd_mul(a2, vd_fma(vd_set1(c4), r2, vd_fma(vd_set1(c3), th, vd_fma(vd_set1(c2), r, vd_mul(vd_set1(c1), h)))));
    const xc_vd dpoly = vd_mul(a2, vd_fma(vd_set1(2.0 * c4), r, vd_fma(vd_set1(1.5 * c3), h, vd_add(vd_set1(c2), vd_div(vd_set1(0.5 * c1), h)))));
    const xc_vd lg = vd_log1p(vd_div(vd_set1(1.0), poly));
    const xc_vd m2a = vd_set1(-2.0 * amp);
    const xc_vd fac = vd_fma(vd_set1(alpha), r, vd_set1(1.0));
    *energy = vd_mul(vd_mul(m2a, fac), lg);
    *deriv = vd_fma(vd_mul(m2a, vd_set1(alpha)), lg,
        vd_div(vd_mul(vd_mul(a2, fac), dpoly), vd_mul(poly, vd_add(poly, vd_set1(1.0)))));
}

static inline void vd_pbe_corr(xc_vd b_over_g, xc_vd P, xc_vd Q, xc_vd gamma, xc_vd *val, xc_vd *slp, xc_vd *de) {
    const xc_vd z0 = vd_set1(0.0), z1 = vd_set1(1.0);
    const xc_vm on = vd_and(vd_gt(P, z0), vd_gt(Q, z0));
    const xc_vd p = vd_sel(on, P, z1), q = vd_sel(on, Q, z1);
    const xc_vm gt = vd_gt(p, q);
    const xc_vd hi = vd_sel(gt, p, q), lo = vd_sel(gt, q, p);
    const xc_vd t = vd_div(lo, hi);
    const xc_vd t1 = vd_add(z1, t);
    const xc_vd d = vd_fma(t, t1, z1);
    const xc_vd rd = vd_div(z1, vd_mul(d, d));
    const xc_vd c3 = vd_mul(vd_mul(vd_mul(t, t), t), vd_add(vd_set1(2.0), t));
    const xc_vd c1 = vd_fma(vd_set1(2.0), t, z1);
    *val = vd_sel(on, vd_mul(lo, vd_div(t1, d)), z0);
    *slp = vd_sel(on, vd_mul(b_over_g, vd_mul(vd_sel(gt, c3, c1), rd)), z0);
    *de = vd_sel(on, vd_mul(vd_div(vd_sub(vd_set1(-1.0), q), gamma), vd_mul(vd_sel(gt, c1, c3), rd)), z0);
}

static inline void vd_pbe_x_lane(const const_t *k, xc_vd dens, xc_vd sig, xc_vd c, xc_vd *ex, xc_vd *vrx, xc_vd *vsx) {
    const xc_vd z0 = vd_set1(0.0);
    const xc_vm on = vd_ge(dens, vd_set1(FLOOR));
    const xc_vd d = vd_sel(on, dens, vd_set1(1.0));
    const xc_vd denom = vd_mul(vd_set1(2.0 * k->fermi), vd_mul(c, d));
    const xc_vd inv = vd_div(vd_set1(1.0), vd_mul(denom, denom));
    const xc_vm gs = vd_gt(sig, z0);
    const xc_vd s2 = vd_sel(gs, vd_min(vd_mul(sig, inv), vd_set1(RED_MAX)), z0);
    const xc_vd den = vd_fma(vd_set1(BETA_X), s2, vd_set1(KAPPA));
    const xc_vd r = vd_div(vd_set1(1.0), den);
    const xc_vd f = vd_sub(vd_set1(1.0 + KAPPA), vd_mul(vd_set1(KAPPA * KAPPA), r));
    const xc_vd dfs = vd_mul(vd_set1(KAPPA * KAPPA * BETA_X), vd_mul(s2, vd_mul(r, r)));
    const xc_vd local = vd_mul(vd_set1(k->lda_ex), c);
    const xc_vd e = vd_mul(local, f);
    *ex = vd_sel(on, e, z0);
    *vrx = vd_sel(on, vd_fma(vd_set1(_XC_FOUR_THIRDS), e, vd_mul(vd_set1(-8.0 / 3.0), vd_mul(local, dfs))), z0);
    const xc_vd sden = vd_max(sig, vd_set1(GRAD_FLR));
    *vsx = vd_sel(vd_and(on, gs), vd_div(vd_mul(d, vd_mul(local, dfs)), sden), z0);
}

/* Fused SIMD float64 unpolarized PBE (exchange weight wx + correlation weight wc), matching libxc 101+130. */
void pbe_xc_unpol(const const_t *k, int64_t np, double wx, double wc, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs) {
    const xc_vd vwx = vd_set1(wx), vwc = vd_set1(wc), z0 = vd_set1(0.0), z1 = vd_set1(1.0);
    const xc_vd vgam = vd_set1(k->gamma), vbg = vd_set1(k->beta_over_gamma);
    const xc_vd vscr_c = vd_set1(4.0 * k->fermi / PI);
    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN) {
        const xc_vd rv = vd_loadu(rho + p), sv = vd_loadu(sigma + p);
        const xc_vm on = vd_ge(rv, vd_set1(FLOOR));
        const xc_vd dens = vd_sel(on, rv, z1);
        const xc_vd c = vd_cbrt(dens);
        xc_vd ex, vrx, vsx;
        vd_pbe_x_lane(k, rv, sv, c, &ex, &vrx, &vsx);
        const xc_vd rad = vd_div(vd_set1(k->wigner), c);
        const xc_vd hrad = vd_sqrt(rad);
        xc_vd local, dlocal;
        vd_pw92_branch(rad, hrad, PW92_PARA, &local, &dlocal);
        const xc_vd scr = vd_sqrt(vd_mul(vscr_c, c));
        const xc_vd denom = vd_mul(vd_set1(2.0), vd_mul(scr, dens));
        const xc_vd inv = vd_div(z1, vd_mul(denom, denom));
        const xc_vm gs = vd_gt(sv, z0);
        const xc_vd t2 = vd_sel(gs, vd_min(vd_mul(sv, inv), vd_set1(RED_MAX)), z0);
        xc_vd eval, eslp, ee;
        vd_pbe_corr(vbg, vd_mul(vbg, t2), vd_expm1(vd_div(vd_sub(z0, local), vgam)), vgam, &eval, &eslp, &ee);
        const xc_vd scl = vd_div(z1, vd_add(z1, eval));
        const xc_vd h = vd_mul(vgam, vd_log1p(eval));
        const xc_vd dh_dt = vd_mul(vgam, vd_mul(eslp, scl));
        const xc_vd dh_dr = vd_mul(vgam, vd_mul(ee, vd_mul(scl, dlocal)));
        const xc_vd ec = vd_add(local, h);
        const xc_vd vrc = vd_sub(vd_sub(ec, vd_mul(vd_set1(KERNEL_THIRD), vd_mul(rad, vd_add(dlocal, dh_dr)))),
            vd_mul(vd_set1(7.0 / 3.0), vd_mul(t2, dh_dt)));
        const xc_vd sden = vd_max(sv, vd_set1(GRAD_FLR));
        const xc_vd vsc = vd_sel(vd_and(on, gs), vd_div(vd_mul(dens, vd_mul(dh_dt, t2)), sden), z0);
        const xc_vd wc_m = vd_sel(on, vwc, z0);
        vd_storeu(exc + p, vd_fma(vwx, ex, vd_mul(wc_m, ec)));
        vd_storeu(vr + p, vd_fma(vwx, vrx, vd_mul(wc_m, vrc)));
        vd_storeu(vs + p, vd_fma(vwx, vsx, vd_mul(wc_m, vsc)));
    }
    if (p < np) {
        const int64_t rem = np - p;
        memset(exc + p, 0, sizeof(double) * (size_t)rem);
        memset(vr + p, 0, sizeof(double) * (size_t)rem);
        memset(vs + p, 0, sizeof(double) * (size_t)rem);
        pbe_x(k, 1, rem, wx, rho + p, sigma + p, exc + p, vr + p, vs + p);
        pbe_c(k, 1, rem, wc, rho + p, sigma + p, exc + p, vr + p, vs + p);
    }
}

static inline void pbe_xc_spin_lanes(const const_t *k, xc_vd vwx, xc_vd vwc, xc_vd a, xc_vd b,
    xc_vd saa, xc_vd sab, xc_vd sbb, double *restrict exc_p, double *restrict vr_p, double *restrict vs_p) {
    const xc_vd z0 = vd_set1(0.0), z1 = vd_set1(1.0), z2 = vd_set1(2.0);
    const xc_vd vgam = vd_set1(k->gamma), vbg = vd_set1(k->beta_over_gamma);
    const xc_vd vscr_c = vd_set1(4.0 * k->fermi / PI);
    const xc_vd zmax = vd_set1(0.999999999999), zmin = vd_set1(-0.999999999999);
    const xc_vd inv_t43 = vd_set1(1.0 / k->two_four_thirds), inv_curv = vd_set1(1.0 / k->curv);
    const xc_vd sum = vd_add(a, b);
    const xc_vm on = vd_ge(sum, vd_set1(FLOOR));
    const xc_vd tot = vd_sel(on, sum, z1);
    const xc_vd grad = vd_add(vd_add(saa, sbb), vd_add(sab, sab));
    const xc_vd z = vd_min(vd_max(vd_div(vd_sub(a, b), tot), zmin), zmax);
    const xc_vd c = vd_cbrt(tot);
    const xc_vd plus = vd_add(z1, z), minus = vd_sub(z1, z);
    const xc_vd cp = vd_cbrt(plus), cm = vd_cbrt(minus);
    const xc_vd a2 = vd_add(a, a), b2 = vd_add(b, b);
    const xc_vd ca = vd_mul(c, cp), cb = vd_mul(c, cm);
    xc_vd exa, vra_x, vsa_x, exb, vrb_x, vsb_x;
    vd_pbe_x_lane(k, a2, vd_mul(vd_set1(4.0), saa), ca, &exa, &vra_x, &vsa_x);
    vd_pbe_x_lane(k, b2, vd_mul(vd_set1(4.0), sbb), cb, &exb, &vrb_x, &vsb_x);
    const xc_vd ex_tot = vd_sel(on, vd_div(vd_fma(a, exa, vd_mul(b, exb)), tot), z0);
    const xc_vd vsaa_x = vd_mul(z2, vsa_x), vsbb_x = vd_mul(z2, vsb_x);
    const xc_vd rad = vd_div(vd_set1(k->wigner), c);
    const xc_vd hrad = vd_sqrt(rad);
    xc_vd e0, d0, e1, d1, sa, dsa;
    vd_pw92_branch(rad, hrad, PW92_PARA, &e0, &d0);
    vd_pw92_branch(rad, hrad, PW92_FERRO, &e1, &d1);
    vd_pw92_branch(rad, hrad, PW92_STIFF, &sa, &dsa);
    const xc_vd stiff = vd_sub(z0, sa), dstiff = vd_sub(z0, dsa);
    const xc_vd fz = vd_mul(vd_sub(vd_fma(plus, cp, vd_mul(minus, cm)), z2), inv_t43);
    const xc_vd dfz = vd_mul(vd_mul(vd_set1(_XC_FOUR_THIRDS), vd_sub(cp, cm)), inv_t43);
    const xc_vd z3 = vd_mul(vd_mul(z, z), z), z4 = vd_mul(z3, z), omz4 = vd_sub(z1, z4);
    const xc_vd diff = vd_sub(e1, e0);
    const xc_vd local = vd_fma(vd_mul(stiff, inv_curv), vd_mul(fz, omz4), vd_fma(diff, vd_mul(fz, z4), e0));
    const xc_vd dlocal = vd_fma(vd_mul(dstiff, inv_curv), vd_mul(fz, omz4), vd_fma(vd_sub(d1, d0), vd_mul(fz, z4), d0));
    const xc_vd dz_local = vd_fma(vd_mul(stiff, inv_curv), vd_sub(vd_mul(dfz, omz4), vd_mul(vd_set1(4.0), vd_mul(fz, z3))),
        vd_mul(diff, vd_fma(vd_set1(4.0), vd_mul(fz, z3), vd_mul(dfz, z4))));
    const xc_vd phi = vd_mul(vd_set1(0.5), vd_fma(cp, cp, vd_mul(cm, cm)));
    const xc_vd inv_phi = vd_div(z1, phi);
    const xc_vd dphi = vd_mul(vd_set1(KERNEL_THIRD), vd_sub(vd_div(z1, cp), vd_div(z1, cm)));
    const xc_vd phi3 = vd_mul(vd_mul(phi, phi), phi);
    const xc_vd scr = vd_sqrt(vd_mul(vscr_c, c));
    const xc_vd denom = vd_mul(z2, vd_mul(phi, vd_mul(scr, tot)));
    const xc_vd inv = vd_div(z1, vd_mul(denom, denom));
    const xc_vm gs = vd_gt(grad, z0);
    const xc_vd t2 = vd_sel(gs, vd_min(vd_mul(grad, inv), vd_set1(RED_MAX)), z0);
    const xc_vd gp = vd_mul(vgam, phi3);
    xc_vd eval, eslp, ee;
    vd_pbe_corr(vbg, vd_mul(vbg, t2), vd_expm1(vd_div(vd_sub(z0, local), gp)), gp, &eval, &eslp, &ee);
    const xc_vd scl = vd_div(z1, vd_add(z1, eval));
    const xc_vd h = vd_mul(gp, vd_log1p(eval));
    const xc_vd dh_dt = vd_mul(gp, vd_mul(eslp, scl));
    const xc_vd dh_de = vd_mul(gp, vd_mul(ee, scl));
    const xc_vd dh_dr = vd_mul(dh_de, dlocal);
    const xc_vd dh_dphi = vd_mul(vd_sub(vd_sub(vd_mul(vd_set1(3.0), h), vd_mul(vd_set1(3.0), vd_mul(local, dh_de))),
        vd_mul(z2, vd_mul(t2, dh_dt))), inv_phi);
    const xc_vd dh_dz = vd_fma(dh_de, dz_local, vd_mul(dh_dphi, dphi));
    const xc_vd ec = vd_add(local, h);
    const xc_vd com = vd_sub(vd_sub(ec, vd_mul(vd_set1(KERNEL_THIRD), vd_mul(rad, vd_add(dlocal, dh_dr)))),
        vd_mul(vd_set1(7.0 / 3.0), vd_mul(t2, dh_dt)));
    const xc_vd dz = vd_add(dz_local, dh_dz);
    const xc_vd gden = vd_max(grad, vd_set1(GRAD_FLR));
    const xc_vd wc_m = vd_sel(on, vwc, z0), wx_m = vd_sel(on, vwx, z0);
    const xc_vd sc = vd_sel(vd_and(on, gs), vd_div(vd_mul(wc_m, vd_mul(tot, vd_mul(dh_dt, t2))), gden), z0);
    vd_storeu(exc_p, vd_fma(wx_m, ex_tot, vd_mul(wc_m, ec)));
    double vra_s[XC_VLEN], vrb_s[XC_VLEN], vsaa_s[XC_VLEN], vsab_s[XC_VLEN], vsbb_s[XC_VLEN];
    vd_storeu(vra_s, vd_fma(wx_m, vra_x, vd_mul(wc_m, vd_fma(minus, dz, com))));
    vd_storeu(vrb_s, vd_fma(wx_m, vrb_x, vd_mul(wc_m, vd_sub(com, vd_mul(plus, dz)))));
    vd_storeu(vsaa_s, vd_fma(wx_m, vsaa_x, sc));
    vd_storeu(vsab_s, vd_add(sc, sc));
    vd_storeu(vsbb_s, vd_fma(wx_m, vsbb_x, sc));
    for (int l = 0; l < XC_VLEN; l++) {
        vr_p[2 * l] = vra_s[l];
        vr_p[2 * l + 1] = vrb_s[l];
        vs_p[3 * l] = vsaa_s[l];
        vs_p[3 * l + 1] = vsab_s[l];
        vs_p[3 * l + 2] = vsbb_s[l];
    }
}

void pbe_xc_spin_soa(const const_t *k, int64_t np, double wx, double wc, const double *restrict ra_in,
    const double *restrict rb_in, const double *restrict saa_in, const double *restrict sab_in,
    const double *restrict sbb_in, double *restrict exc, double *restrict vr, double *restrict vs) {
    const xc_vd vwx = vd_set1(wx), vwc = vd_set1(wc);
    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN)
        pbe_xc_spin_lanes(k, vwx, vwc, vd_loadu(ra_in + p), vd_loadu(rb_in + p),
            vd_loadu(saa_in + p), vd_loadu(sab_in + p), vd_loadu(sbb_in + p),
            exc + p, vr + 2 * p, vs + 3 * p);
    if (p < np) {
        const int64_t rem = np - p;
        double rt[2 * XC_VLEN], st[3 * XC_VLEN];
        for (int64_t q = 0; q < rem; q++) {
            rt[2 * q] = ra_in[p + q]; rt[2 * q + 1] = rb_in[p + q];
            st[3 * q] = saa_in[p + q]; st[3 * q + 1] = sab_in[p + q]; st[3 * q + 2] = sbb_in[p + q];
        }
        memset(exc + p, 0, sizeof(double) * (size_t)rem);
        memset(vr + 2 * p, 0, sizeof(double) * (size_t)(2 * rem));
        memset(vs + 3 * p, 0, sizeof(double) * (size_t)(3 * rem));
        pbe_x(k, 2, rem, wx, rt, st, exc + p, vr + 2 * p, vs + 3 * p);
        pbe_c(k, 2, rem, wc, rt, st, exc + p, vr + 2 * p, vs + 3 * p);
    }
}

/* Fused SIMD float64 spin-polarized PBE (exchange weight wx + correlation weight wc), matching libxc 101+130. */
void pbe_xc_spin(const const_t *k, int64_t np, double wx, double wc, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs) {
    const xc_vd vwx = vd_set1(wx), vwc = vd_set1(wc);
    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN) {
        double ra_a[XC_VLEN], rb_a[XC_VLEN], saa_a[XC_VLEN], sab_a[XC_VLEN], sbb_a[XC_VLEN];
        for (int l = 0; l < XC_VLEN; l++) {
            ra_a[l] = rho[2 * (p + l)];
            rb_a[l] = rho[2 * (p + l) + 1];
            saa_a[l] = sigma[3 * (p + l)];
            sab_a[l] = sigma[3 * (p + l) + 1];
            sbb_a[l] = sigma[3 * (p + l) + 2];
        }
        pbe_xc_spin_lanes(k, vwx, vwc, vd_loadu(ra_a), vd_loadu(rb_a),
            vd_loadu(saa_a), vd_loadu(sab_a), vd_loadu(sbb_a),
            exc + p, vr + 2 * p, vs + 3 * p);
    }
    if (p < np) {
        const int64_t rem = np - p;
        memset(exc + p, 0, sizeof(double) * (size_t)rem);
        memset(vr + 2 * p, 0, sizeof(double) * (size_t)(2 * rem));
        memset(vs + 3 * p, 0, sizeof(double) * (size_t)(3 * rem));
        pbe_x(k, 2, rem, wx, rho + 2 * p, sigma + 3 * p, exc + p, vr + 2 * p, vs + 3 * p);
        pbe_c(k, 2, rem, wc, rho + 2 * p, sigma + 3 * p, exc + p, vr + 2 * p, vs + 3 * p);
    }
}

/* B3LYP (libxc 402) for a closed shell: 0.08 Slater + 0.72 Becke 88 + 0.19 VWN (RPA fit) + 0.81 Lee-Yang-Parr.
 * Each part is reduced to the restricted density, so no spin resolution is formed. */
#define B88_BETA 0.0042
#define B88_LDA 0.93052573634910002 /* 3/2 (3 / 4 pi)^(1/3) */
#define B88_CAP 1.0e15 /* reduced gradient of the far tail, where x^2 would overflow */
#define VWN_A 0.0310907
#define VWN_B 13.0720
#define VWN_C 42.7198
#define VWN_X0 (-0.409286)
#define VWN_QQ 0.002016 /* 4 c - b^2, formed from the decimals: single precision loses it to cancellation */
#define LYP_A 0.04918
#define LYP_B 0.132
#define LYP_C 0.2533
#define LYP_D 0.349
#define LYP_CF 2.8712340001881911 /* 3/10 (3 pi^2)^(2/3) */

/* Machine-epsilon atan(x) / x for |x| <= 0.06 (max error < 1e-18, used in VWN-RPA). */
static inline xc_vd vd_atan_small_over_x(xc_vd x2) {
    xc_vd p = vd_set1(1.0 / 13.0);
    p = vd_fma(p, x2, vd_set1(-1.0 / 11.0));
    p = vd_fma(p, x2, vd_set1(1.0 / 9.0));
    p = vd_fma(p, x2, vd_set1(-1.0 / 7.0));
    p = vd_fma(p, x2, vd_set1(1.0 / 5.0));
    p = vd_fma(p, x2, vd_set1(-1.0 / 3.0));
    return vd_fma(p, x2, vd_set1(1.0));
}

/* Vectorized VWN RPA auxiliary correlation energy and dy derivative (libxc XC_LDA_C_VWN_RPA). */
static inline void vd_vwn_rpa_branch(xc_vd y, double a, double b, double c, double x0,
    double q2, double mx, xc_vd *e, xc_vd *de_dy) {
    const xc_vd va = vd_set1(a), vb = vd_set1(b), vc = vd_set1(c), vmx = vd_set1(mx);
    const xc_vd vbx = vd_set1(b + 2.0 * x0), vq2 = vd_set1(q2), v2 = vd_set1(2.0);
    const xc_vd y2 = vd_mul(y, y);
    const xc_vd qy = vd_fma(vb, y, vd_add(y2, vc));
    const xc_vd ty = vd_fma(v2, y, vb);
    const xc_vd inv_ty = vd_div(vd_set1(1.0), ty);
    const xc_vd at_over_q = vd_mul(inv_ty, vd_atan_small_over_x(vd_mul(vq2, vd_mul(inv_ty, inv_ty))));
    const xc_vd yx = vd_sub(y, vd_set1(x0));
    const xc_vd inv_qy = vd_div(vd_set1(1.0), qy);
    const xc_vd l0 = vd_log(vd_mul(y2, inv_qy));
    const xc_vd l1 = vd_log(vd_mul(vd_mul(yx, yx), inv_qy));
    const xc_vd t0 = vd_fma(vd_mul(vd_set1(2.0 * b), at_over_q), vd_set1(1.0), l0);
    const xc_vd t1 = vd_fma(vd_mul(vd_set1(2.0 * (b + 2.0 * x0)), at_over_q), vd_set1(1.0), l1);
    *e = vd_mul(va, vd_sub(t0, vd_mul(vmx, t1)));
    const xc_vd pl = vd_div(vd_set1(4.0), vd_fma(ty, ty, vq2));
    const xc_vd d0 = vd_sub(vd_div(vd_fma(vb, y, vd_set1(2.0 * c)), vd_mul(y, qy)), vd_mul(vb, pl));
    const xc_vd d1 = vd_sub(vd_div(vd_fma(vbx, y, vd_set1(2.0 * c + b * x0)), vd_mul(yx, qy)), vd_mul(vbx, pl));
    *de_dy = vd_mul(va, vd_sub(d0, vd_mul(vmx, d1)));
}

/* Dual-arch SIMD unpolarized B3LYP: 0.08 Slater + 0.72 Becke 88 + 0.19 VWN (RPA) + 0.81 LYP. */
void b3lyp(const const_t *k, int64_t np, double wt, const double *rho, const double *sigma, double *restrict exc,
    double *restrict vr, double *restrict vs) {
    const double lda = k->lda_ex, wigner = k->wigner;
    const double xx0 = VWN_X0 * VWN_X0 + VWN_B * VWN_X0 + VWN_C, mx = VWN_B * VWN_X0 / xx0;
    const double bx = VWN_B + 2.0 * VWN_X0;
    const xc_vd z0 = vd_set1(0.0), z1 = vd_set1(1.0), vwt = vd_set1(wt);
    const xc_vd vfloor = vd_set1(FLOOR), vlda = vd_set1(lda), vwig = vd_set1(wigner);
    const xc_vd vcs = vd_set1(0.79370052598409974), vcap = vd_set1(B88_CAP);
    const xc_vd vb_beta = vd_set1(B88_BETA), vb_6beta = vd_set1(6.0 * B88_BETA), vb_lda = vd_set1(B88_LDA);
    const xc_vd v43 = vd_set1(_XC_FOUR_THIRDS), v13 = vd_set1(KERNEL_THIRD);
    const xc_vd vwn_a = vd_set1(VWN_A), vwn_b = vd_set1(VWN_B), vwn_c = vd_set1(VWN_C);
    const xc_vd vwn_qq = vd_set1(VWN_QQ), vwn_x0 = vd_set1(VWN_X0), vmx = vd_set1(mx), vbx = vd_set1(bx);
    const xc_vd vlyp_a = vd_set1(LYP_A), vlyp_ab = vd_set1(LYP_A * LYP_B);
    (void)vlyp_a;
    const xc_vd vlyp_c = vd_set1(LYP_C), vlyp_d = vd_set1(LYP_D), vlyp_cf = vd_set1(LYP_CF);
    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN) {
        const xc_vd rv = vd_loadu(rho + p), sv = vd_loadu(sigma + p);
        const xc_vm on = vd_ge(rv, vfloor);
        const xc_vd w = vd_sel(on, vwt, z0), n = vd_sel(on, rv, z1);
        const xc_vd sg = vd_max(sv, z0);
        const xc_vd c = vd_cbrt(n);
        const xc_vd es = vd_mul(vlda, c);

        const xc_vd cs = vd_mul(vcs, c);
        const xc_vd inv43 = vd_div(z1, vd_mul(vd_set1(0.5), vd_mul(n, cs)));
        const xc_vd xr = vd_mul(vd_set1(0.5), vd_mul(vd_sqrt(sg), inv43));
        const xc_vd x = vd_min(xr, vcap), x2 = vd_mul(x, x);
        const xc_vd sq = vd_sqrt(vd_add(z1, x2));
        const xc_vd ash = vd_log1p(vd_add(x, vd_div(x2, vd_add(z1, sq))));
        const xc_vd bxa = vd_mul(vb_6beta, vd_mul(x, ash));
        const xc_vd rd = vd_div(z1, vd_add(z1, bxa));
        const xc_vd fx = vd_sub(vd_sub(z0, vb_lda), vd_mul(vb_beta, vd_mul(x2, rd)));
        const xc_vd fpx = vd_mul(vd_sub(z0, vb_beta), vd_mul(vd_sub(vd_add(vd_set1(2.0), bxa), vd_div(vd_mul(vb_6beta, x2), sq)), vd_mul(rd, rd)));
        const xc_vd eb = vd_mul(cs, fx);
        const xc_vd vb = vd_mul(v43, vd_mul(cs, vd_sub(fx, vd_mul(x2, fpx))));
        const xc_vd sb = vd_mul(vd_set1(0.25), vd_mul(fpx, inv43));

        const xc_vd rs = vd_div(vwig, c), y = vd_sqrt(rs), y2 = vd_mul(y, y);
        const xc_vd qy = vd_fma(vwn_b, y, vd_add(y2, vwn_c));
        const xc_vd ty = vd_fma(vd_set1(2.0), y, vwn_b);
        const xc_vd inv_ty = vd_div(z1, ty);
        const xc_vd at = vd_sub(z1, vd_mul(vd_set1(VWN_QQ / 3.0), vd_mul(inv_ty, inv_ty)));
        const xc_vd yx = vd_sub(y, vwn_x0);
        const xc_vd l0 = vd_sub(z0, vd_log1p(vd_div(vd_fma(vwn_b, y, vwn_c), y2)));
        const xc_vd l1 = vd_log1p(vd_div(vd_sub(vd_set1(VWN_X0 * VWN_X0 - VWN_C), vd_mul(vbx, y)), qy));
        const xc_vd ev = vd_mul(vwn_a, vd_sub(vd_fma(vd_mul(vd_set1(2.0 * VWN_B), inv_ty), at, l0),
            vd_mul(vmx, vd_fma(vd_mul(vd_set1(2.0 * bx), inv_ty), at, l1))));
        const xc_vd pl = vd_div(vd_set1(4.0), vd_fma(ty, ty, vwn_qq));
        const xc_vd dev = vd_mul(vwn_a, vd_sub(vd_sub(vd_div(vd_fma(vwn_b, y, vd_set1(2.0 * VWN_C)), vd_mul(y, qy)), vd_mul(vwn_b, pl)),
            vd_mul(vmx, vd_sub(vd_div(vd_fma(vbx, y, vd_set1(2.0 * VWN_C + VWN_B * VWN_X0)), vd_mul(yx, qy)), vd_mul(vbx, pl)))));
        const xc_vd vv = vd_sub(ev, vd_mul(vd_set1(1.0 / 6.0), vd_mul(y, dev)));

        const xc_vd r = vd_div(z1, c), q0 = vd_div(z1, vd_fma(vlyp_d, r, z1));
        const xc_vm ok = vd_lt(vd_mul(vlyp_c, r), vd_set1(87.0));
        const xc_vd rn = vd_sel(ok, r, z1);
        const xc_vd q = vd_div(z1, vd_fma(vlyp_d, rn, z1));
        const xc_vd g = vd_sel(ok, vd_mul(vd_exp(vd_mul(vd_set1(-LYP_C), rn)), q), z0);
        const xc_vd dl = vd_fma(vlyp_d, vd_mul(rn, q), vd_mul(vlyp_c, rn));
        const xc_vd r2 = vd_mul(rn, rn), r4 = vd_mul(r2, r2);
        const xc_vd s_val = vd_sel(ok, vd_mul(sg, vd_mul(r4, r4)), z0);
        const xc_vd pd = vd_mul(vd_set1(1.0 / 72.0), vd_fma(vd_set1(7.0), dl, vd_set1(3.0)));
        const xc_vd wl = vd_sub(vlyp_cf, vd_mul(s_val, pd));
        const xc_vd el = vd_sub(vd_mul(vd_set1(-LYP_A), q0), vd_mul(vlyp_ab, vd_mul(g, wl)));
        const xc_vd vl_t1 = vd_add(q0, vd_mul(vlyp_d, vd_mul(r, vd_mul(vd_mul(q0, q0), v13))));
        const xc_vd vl_t2 = vd_fma(wl, vd_fma(dl, v13, z1),
            vd_mul(s_val, vd_mul(vd_set1(1.0 / 216.0), vd_fma(vd_set1(7.0), vd_mul(rn, vd_fma(vlyp_d, vd_mul(q, q), vlyp_c)), vd_fma(vd_set1(56.0), dl, vd_set1(24.0))))));
        const xc_vd vl = vd_sub(vd_mul(vd_set1(-LYP_A), vl_t1), vd_mul(vlyp_ab, vd_mul(g, vl_t2)));
        const xc_vd sl = vd_mul(vlyp_ab, vd_mul(g, vd_mul(r4, vd_mul(rn, pd))));

        const xc_vd e_tot = vd_fma(vd_set1(0.08), es, vd_fma(vd_set1(0.72), eb, vd_fma(vd_set1(0.19), ev, vd_mul(vd_set1(0.81), el))));
        const xc_vd vr_tot = vd_fma(vd_set1(0.08 * _XC_FOUR_THIRDS), es, vd_fma(vd_set1(0.72), vb, vd_fma(vd_set1(0.19), vv, vd_mul(vd_set1(0.81), vl))));
        const xc_vd vs_tot = vd_fma(vd_set1(0.72), sb, vd_mul(vd_set1(0.81), sl));
        vd_storeu(exc + p, vd_fma(w, e_tot, vd_loadu(exc + p)));
        vd_storeu(vr + p, vd_fma(w, vr_tot, vd_loadu(vr + p)));
        vd_storeu(vs + p, vd_fma(w, vs_tot, vd_loadu(vs + p)));
    }
    for (; p < np; p++) {
        const int on = rho[p] >= FLOOR;
        const double w = on ? wt : 0.0, n = on ? rho[p] : 1.0, sg = sigma[p] > 0.0 ? sigma[p] : 0.0;
        const double c = gdft_cbrt_d(n);
        const double es = lda * c;
        const double cs = 0.79370052598409974 * c, inv43 = 1.0 / (0.5 * n * cs);
        const double xr = 0.5 * sqrt(sg) * inv43, x = xr < B88_CAP ? xr : B88_CAP, x2 = x * x;
        const double sq = sqrt(1.0 + x2), ash = gdft_log1p_d(x + x2 / (1.0 + sq));
        const double bxa = 6.0 * B88_BETA * x * ash, rd = 1.0 / (1.0 + bxa);
        const double fx = -B88_LDA - B88_BETA * x2 * rd;
        const double fpx = -B88_BETA * (2.0 + bxa - 6.0 * B88_BETA * x2 / sq) * rd * rd;
        const double eb = cs * fx, vb = _XC_FOUR_THIRDS * cs * (fx - x2 * fpx), sb = 0.25 * fpx * inv43;
        const double rs = wigner / c, y = sqrt(rs), qy = y * y + VWN_B * y + VWN_C, ty = 2.0 * y + VWN_B;
        const double at = 1.0 - VWN_QQ / (3.0 * ty * ty);
        const double yx = y - VWN_X0;
        const double l0 = -gdft_log1p_d((VWN_B * y + VWN_C) / (y * y));
        const double l1 = gdft_log1p_d((VWN_X0 * VWN_X0 - VWN_C - bx * y) / qy);
        const double ev = VWN_A * (l0 + 2.0 * VWN_B / ty * at - mx * (l1 + 2.0 * bx / ty * at));
        const double pl = 4.0 / (ty * ty + VWN_QQ);
        const double dev = VWN_A * ((VWN_B * y + 2.0 * VWN_C) / (y * qy) - VWN_B * pl - mx * ((bx * y + 2.0 * VWN_C + VWN_B * VWN_X0) / (yx * qy) - bx * pl));
        const double vv = ev - y * dev * (1.0 / 6.0);
        const double r = 1.0 / c, q0 = 1.0 / (1.0 + LYP_D * r);
        const int ok = LYP_C * r < 87.0;
        const double rn = ok ? r : 1.0, q = 1.0 / (1.0 + LYP_D * rn);
        const double g = ok ? gdft_exp_d(-LYP_C * rn) * q : 0.0;
        const double dl = LYP_C * rn + LYP_D * rn * q;
        const double r2 = rn * rn, r4 = r2 * r2, s_val = ok ? sg * r4 * r4 : 0.0;
        const double pd = (3.0 + 7.0 * dl) * (1.0 / 72.0), wl = LYP_CF - s_val * pd;
        const double el = -LYP_A * q0 - LYP_A * LYP_B * g * wl;
        const double vl = -LYP_A * (q0 + LYP_D * r * q0 * q0 * KERNEL_THIRD) - LYP_A * LYP_B * g * (wl * (1.0 + dl * KERNEL_THIRD) + s_val * (1.0 / 216.0) * (24.0 + 56.0 * dl + 7.0 * rn * (LYP_C + LYP_D * q * q)));
        const double sl = LYP_A * LYP_B * g * r4 * rn * pd;
        exc[p] += w * (0.08 * es + 0.72 * eb + 0.19 * ev + 0.81 * el);
        vr[p] += w * (0.08 * _XC_FOUR_THIRDS * es + 0.72 * vb + 0.19 * vv + 0.81 * vl);
        vs[p] += w * (0.72 * sb + 0.81 * sl);
    }
}

/* Scalar tail for spin-polarized B3LYP (libxc 402) over grid points [p0, np). */
static void b3lyp_spin_tail(const const_t *k, int64_t p0, int64_t np, double wt, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs) {
    const double lda = k->lda_ex, wigner = k->wigner;
    const double cbrt2 = gdft_cbrt_d(2.0);
    const double fz_den = 1.0 / (2.0 * (cbrt2 - 1.0));
    const double c_kin = 8.0 * cbrt2 * cbrt2 * LYP_CF;
    const double q2_p = VWN_QQ;
    const double mx_p = VWN_B * VWN_X0 / (VWN_X0 * VWN_X0 + VWN_B * VWN_X0 + VWN_C);
    const double vwn_af = 0.01554535, vwn_bf = 20.1231, vwn_cf = 101.578, vwn_x0f = -0.743294;
    const double q2_f = 4.0 * vwn_cf - vwn_bf * vwn_bf;
    const double mx_f = vwn_bf * vwn_x0f / (vwn_x0f * vwn_x0f + vwn_bf * vwn_x0f + vwn_cf);
    for (int64_t p = p0; p < np; p++) {
        const double ra0 = rho[2 * p] > 0.0 ? rho[2 * p] : 0.0;
        const double rb0 = rho[2 * p + 1] > 0.0 ? rho[2 * p + 1] : 0.0;
        const double r0 = ra0 + rb0;
        const int live = r0 >= 1e-15;
        const double w = live ? wt : 0.0;
        const double r = live ? r0 : 1.0;
        const double ra = live ? ra0 : 0.5;
        const double rb = live ? rb0 : 0.5;
        const double saa = sigma[3 * p] > 0.0 ? sigma[3 * p] : 0.0;
        const double sab = sigma[3 * p + 1];
        const double sbb = sigma[3 * p + 2] > 0.0 ? sigma[3 * p + 2] : 0.0;
        const int la = ra > 1e-15, lb = rb > 1e-15;
        const double ca_all = ra > 0.0 ? gdft_cbrt_d(ra) : 0.0;
        const double cb_all = rb > 0.0 ? gdft_cbrt_d(rb) : 0.0;
        const double c_tot = gdft_cbrt_d(r);
        const double ras = la ? ra : 1.0, rbs = lb ? rb : 1.0;
        const double ca = la ? ca_all : 1.0, cb = lb ? cb_all : 1.0;
        const double c4a = ras * ca, c4b = rbs * cb;
        const double esa = la ? lda * cbrt2 * ca : 0.0;
        const double esb = lb ? lda * cbrt2 * cb : 0.0;
        const double vx_sa = _XC_FOUR_THIRDS * esa, vx_sb = _XC_FOUR_THIRDS * esb;
        const double xsa = sqrt(saa) / c4a, xa = xsa < B88_CAP ? xsa : B88_CAP;
        const double xa2 = xa * xa, rta = sqrt(1.0 + xa2), asha = gdft_log_d(xa + rta);
        const double dena = 1.0 + 6.0 * B88_BETA * xa * asha;
        const double ga = B88_LDA + B88_BETA * xa2 / dena;
        const double gpa = B88_BETA * xa * (2.0 + 6.0 * B88_BETA * xa * (asha - xa / rta)) / (dena * dena);
        const double eba = la ? -ga * ca : 0.0;
        const double vx_ba = la ? (xa * gpa - ga) * _XC_FOUR_THIRDS * ca : 0.0;
        const double vs_ba = la ? (xa > 0.0 ? -0.5 * gpa / (xa * c4a) : -B88_BETA / c4a) : 0.0;
        const double xsb = sqrt(sbb) / c4b, xb = xsb < B88_CAP ? xsb : B88_CAP;
        const double xb2 = xb * xb, rtb = sqrt(1.0 + xb2), ashb = gdft_log_d(xb + rtb);
        const double denb = 1.0 + 6.0 * B88_BETA * xb * ashb;
        const double gb = B88_LDA + B88_BETA * xb2 / denb;
        const double gpb = B88_BETA * xb * (2.0 + 6.0 * B88_BETA * xb * (ashb - xb / rtb)) / (denb * denb);
        const double ebb = lb ? -gb * cb : 0.0;
        const double vx_bb = lb ? (xb * gpb - gb) * _XC_FOUR_THIRDS * cb : 0.0;
        const double vs_bb = lb ? (xb > 0.0 ? -0.5 * gpb / (xb * c4b) : -B88_BETA / c4b) : 0.0;
        const double inv_r = 1.0 / r;
        const double ex_s = (ra * esa + rb * esb) * inv_r;
        const double ex_b = (ra * eba + rb * ebb) * inv_r;
        const double rm13 = 1.0 / c_tot;
        const double y = sqrt(wigner * rm13);
        const double ty_p = 2.0 * y + VWN_B, qy_p = y * y + VWN_B * y + VWN_C, yx_p = y - VWN_X0, bx_p = VWN_B + 2.0 * VWN_X0;
        const double q_p = sqrt(q2_p), at_p = gdft_atan_d(q_p / ty_p);
        const double ep = VWN_A * (gdft_log_d((y * y) / qy_p) + (2.0 * VWN_B / q_p) * at_p - mx_p * (gdft_log_d((yx_p * yx_p) / qy_p) + (2.0 * bx_p / q_p) * at_p));
        const double pl_p = 4.0 / (ty_p * ty_p + q2_p);
        const double dep = VWN_A * ((VWN_B * y + 2.0 * VWN_C) / (y * qy_p) - VWN_B * pl_p - mx_p * ((bx_p * y + 2.0 * VWN_C + VWN_B * VWN_X0) / (yx_p * qy_p) - bx_p * pl_p));
        const double ty_f = 2.0 * y + vwn_bf, qy_f = y * y + vwn_bf * y + vwn_cf, yx_f = y - vwn_x0f, bx_f = vwn_bf + 2.0 * vwn_x0f;
        const double q_f = sqrt(q2_f), at_f = gdft_atan_d(q_f / ty_f);
        const double ef = vwn_af * (gdft_log_d((y * y) / qy_f) + (2.0 * vwn_bf / q_f) * at_f - mx_f * (gdft_log_d((yx_f * yx_f) / qy_f) + (2.0 * bx_f / q_f) * at_f));
        const double pl_f = 4.0 / (ty_f * ty_f + q2_f);
        const double def = vwn_af * ((vwn_bf * y + 2.0 * vwn_cf) / (y * qy_f) - vwn_bf * pl_f - mx_f * ((bx_f * y + 2.0 * vwn_cf + vwn_bf * vwn_x0f) / (yx_f * qy_f) - bx_f * pl_f));
        const double z = (ra - rb) * inv_r;
        const double zp1 = 1.0 + z, zm1 = 1.0 - z;
        const double zp1_13 = cbrt2 * ca_all * rm13;
        const double zm1_13 = cbrt2 * cb_all * rm13;
        const double fz = (zp1 * zp1_13 + zm1 * zm1_13 - 2.0) * fz_den;
        const double dfz = _XC_FOUR_THIRDS * (zp1_13 - zm1_13) * fz_den;
        const double ev = ep + (ef - ep) * fz;
        const double dev_dy = dep + (def - dep) * fz;
        const double dev_dz = (ef - ep) * dfz;
        const double vv_base = ev - y * dev_dy * (1.0 / 6.0);
        const double vv_a = vv_base + dev_dz * (1.0 - z);
        const double vv_b = vv_base - dev_dz * (1.0 + z);
        const double q0 = 1.0 / (1.0 + LYP_D * rm13);
        const double dq0_dr = KERNEL_THIRD * LYP_D * rm13 * inv_r * q0 * q0;
        const double f0 = -4.0 * LYP_A * q0 * inv_r;
        const double df0_dr = -4.0 * LYP_A * (dq0_dr * inv_r - q0 * inv_r * inv_r);
        const int ok = LYP_C * rm13 < 87.0;
        const double rm13s = ok ? rm13 : 1.0;
        const double exp_c = ok ? gdft_exp_d(-LYP_C * rm13s) : 0.0;
        const double inv_rs = ok ? inv_r : 1.0;
        const double q0s = ok ? q0 : 1.0;
        const double rm113 = inv_rs * inv_rs * inv_rs * rm13s * rm13s;
        const double omega = exp_c * q0s * rm113;
        const double delta = LYP_C * rm13s + LYP_D * rm13s * q0s;
        const double domega_dr = omega * inv_rs * (KERNEL_THIRD * delta - 11.0 / 3.0);
        const double ddelta_dr = -KERNEL_THIRD * inv_rs * (delta - LYP_D * LYP_D * rm13s * rm13s * q0s * q0s);
        const double pre = -LYP_A * LYP_B;
        const double ra13 = la ? ca : 0.0, rb13 = lb ? cb : 0.0;
        const double ra2 = ra * ra, rb2 = rb * rb;
        const double ra83 = ra2 * ra13 * ra13, rb83 = rb2 * rb13 * rb13;
        const double ra53 = ra * ra13 * ra13, rb53 = rb * rb13 * rb13;
        const double kin = c_kin * (ra83 + rb83);
        const double inv_r2 = inv_rs * inv_rs;
        const double c_aa = (1.0 / 9.0) * ra * rb * (1.0 - 3.0 * delta - (delta - 11.0) * ra * inv_rs) - rb2;
        const double c_bb = (1.0 / 9.0) * ra * rb * (1.0 - 3.0 * delta - (delta - 11.0) * rb * inv_rs) - ra2;
        const double c_ab = (1.0 / 9.0) * ra * rb * (47.0 - 7.0 * delta) - (4.0 / 3.0) * r * r;
        const double bval = ra * rb * kin + c_aa * saa + c_ab * sab + c_bb * sbb;
        const double el = f0 * ra * rb * inv_r + pre * omega * bval * inv_rs;
        const double sl_aa = pre * omega * c_aa;
        const double sl_ab = pre * omega * c_ab;
        const double sl_bb = pre * omega * c_bb;
        const double db_dra_kin = rb * kin + ra * rb * c_kin * (8.0 / 3.0) * ra53;
        const double db_drb_kin = ra * kin + ra * rb * c_kin * (8.0 / 3.0) * rb53;
        const double db_dd = (1.0 / 9.0) * ra * rb * ((-3.0 - ra * inv_rs) * saa - 7.0 * sab + (-3.0 - rb * inv_rs) * sbb);
        const double dcaa_dra = (1.0 / 9.0) * rb * (1.0 - 3.0 * delta - (delta - 11.0) * (2.0 * ra * r - ra2) * inv_r2);
        const double dcbb_dra = (1.0 / 9.0) * rb * (1.0 - 3.0 * delta - (delta - 11.0) * rb2 * inv_r2) - 2.0 * ra;
        const double dcab_dra = (1.0 / 9.0) * rb * (47.0 - 7.0 * delta) - (8.0 / 3.0) * r;
        const double dcbb_drb = (1.0 / 9.0) * ra * (1.0 - 3.0 * delta - (delta - 11.0) * (2.0 * rb * r - rb2) * inv_r2);
        const double dcaa_drb = (1.0 / 9.0) * ra * (1.0 - 3.0 * delta - (delta - 11.0) * ra2 * inv_r2) - 2.0 * rb;
        const double dcab_drb = (1.0 / 9.0) * ra * (47.0 - 7.0 * delta) - (8.0 / 3.0) * r;
        const double db_dra = db_dra_kin + dcaa_dra * saa + dcab_dra * sab + dcbb_dra * sbb + db_dd * ddelta_dr;
        const double db_drb = db_drb_kin + dcaa_drb * saa + dcab_drb * sab + dcbb_drb * sbb + db_dd * ddelta_dr;
        const double vl_a = f0 * rb + df0_dr * ra * rb + pre * (domega_dr * bval + omega * db_dra);
        const double vl_b = f0 * ra + df0_dr * ra * rb + pre * (domega_dr * bval + omega * db_drb);
        exc[p] += w * (0.08 * ex_s + 0.72 * ex_b + 0.19 * ev + 0.81 * el);
        vr[2 * p] += w * (0.08 * vx_sa + 0.72 * vx_ba + 0.19 * vv_a + 0.81 * vl_a);
        vr[2 * p + 1] += w * (0.08 * vx_sb + 0.72 * vx_bb + 0.19 * vv_b + 0.81 * vl_b);
        vs[3 * p] += w * (0.72 * vs_ba + 0.81 * sl_aa);
        vs[3 * p + 1] += w * (0.81 * sl_ab);
        vs[3 * p + 2] += w * (0.72 * vs_bb + 0.81 * sl_bb);
    }
}

/* Dual-arch SIMD spin-polarized B3LYP (libxc 402): 0.08 Slater + 0.72 Becke 88 + 0.19 VWN (RPA) + 0.81 LYP. */
void b3lyp_spin(const const_t *k, int64_t np, double wt, const double *rho, const double *sigma,
    double *restrict exc, double *restrict vr, double *restrict vs) {
    const double lda = k->lda_ex, wigner = k->wigner;
    const double cbrt2 = gdft_cbrt_d(2.0);
    const double fz_den = 1.0 / (2.0 * (cbrt2 - 1.0));
    const double c_kin = 8.0 * cbrt2 * cbrt2 * LYP_CF;
    const double q2_p = VWN_QQ;
    const double mx_p = VWN_B * VWN_X0 / (VWN_X0 * VWN_X0 + VWN_B * VWN_X0 + VWN_C);
    const double vwn_af = 0.01554535, vwn_bf = 20.1231, vwn_cf = 101.578, vwn_x0f = -0.743294;
    const double q2_f = 4.0 * vwn_cf - vwn_bf * vwn_bf;
    const double mx_f = vwn_bf * vwn_x0f / (vwn_x0f * vwn_x0f + vwn_bf * vwn_x0f + vwn_cf);

    const xc_vd z0 = vd_set1(0.0), z1 = vd_set1(1.0), z2 = vd_set1(2.0), vhalf = vd_set1(0.5);
    const xc_vd vwt = vd_set1(wt), vfl = vd_set1(1.0e-15);
    const xc_vd vlda2 = vd_set1(lda * cbrt2), v43 = vd_set1(_XC_FOUR_THIRDS), v13 = vd_set1(KERNEL_THIRD);
    const xc_vd vcap = vd_set1(B88_CAP), vb_beta = vd_set1(B88_BETA), vb_6beta = vd_set1(6.0 * B88_BETA), vb_lda = vd_set1(B88_LDA);
    const xc_vd vcbrt2 = vd_set1(cbrt2), vfz_den = vd_set1(fz_den), vwig = vd_set1(wigner);
    const xc_vd vlyp_a = vd_set1(LYP_A), vlyp_c = vd_set1(LYP_C), vlyp_d = vd_set1(LYP_D);
    (void)vlyp_a;
    const xc_vd vpre = vd_set1(-LYP_A * LYP_B), vckin = vd_set1(c_kin), v19 = vd_set1(1.0 / 9.0);

    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN) {
        double ra_a[XC_VLEN], rb_a[XC_VLEN], saa_a[XC_VLEN], sab_a[XC_VLEN], sbb_a[XC_VLEN];
        for (int l = 0; l < XC_VLEN; l++) {
            ra_a[l] = rho[2 * (p + l)];
            rb_a[l] = rho[2 * (p + l) + 1];
            saa_a[l] = sigma[3 * (p + l)];
            sab_a[l] = sigma[3 * (p + l) + 1];
            sbb_a[l] = sigma[3 * (p + l) + 2];
        }
        const xc_vd ra0 = vd_max(vd_loadu(ra_a), z0), rb0 = vd_max(vd_loadu(rb_a), z0);
        const xc_vd r0 = vd_add(ra0, rb0);
        const xc_vm live = vd_ge(r0, vfl);
        const xc_vd w = vd_sel(live, vwt, z0);
        const xc_vd r = vd_sel(live, r0, z1);
        const xc_vd ra = vd_sel(live, ra0, vhalf);
        const xc_vd rb = vd_sel(live, rb0, vhalf);
        const xc_vd saa = vd_max(vd_loadu(saa_a), z0);
        const xc_vd sab = vd_loadu(sab_a);
        const xc_vd sbb = vd_max(vd_loadu(sbb_a), z0);

        const xc_vm la = vd_gt(ra, vfl), lb = vd_gt(rb, vfl);
        const xc_vm pa_pos = vd_gt(ra, z0), pb_pos = vd_gt(rb, z0);
        const xc_vd ras_all = vd_sel(pa_pos, ra, z1), rbs_all = vd_sel(pb_pos, rb, z1);
        const xc_vd ca_all = vd_cbrt(ras_all), cb_all = vd_cbrt(rbs_all);
        const xc_vd c_tot = vd_cbrt(r);

        const xc_vd ca = vd_sel(la, ca_all, z1), cb = vd_sel(lb, cb_all, z1);
        const xc_vd ras = vd_sel(la, ra, z1), rbs = vd_sel(lb, rb, z1);
        const xc_vd c4a = vd_mul(ras, ca), c4b = vd_mul(rbs, cb);
        const xc_vd esa = vd_sel(la, vd_mul(vlda2, ca), z0);
        const xc_vd esb = vd_sel(lb, vd_mul(vlda2, cb), z0);
        const xc_vd vx_sa = vd_mul(v43, esa), vx_sb = vd_mul(v43, esb);

        const xc_vd xa = vd_min(vd_div(vd_sqrt(saa), c4a), vcap);
        const xc_vd xa2 = vd_mul(xa, xa), rta = vd_sqrt(vd_add(z1, xa2));
        const xc_vd asha = vd_log(vd_add(xa, rta));
        const xc_vd dena = vd_fma(vb_6beta, vd_mul(xa, asha), z1);
        const xc_vd inv_dena = vd_div(z1, dena);
        const xc_vd ga = vd_fma(vb_beta, vd_mul(xa2, inv_dena), vb_lda);
        const xc_vd gpa = vd_mul(vd_mul(vb_beta, xa), vd_mul(vd_fma(vb_6beta, vd_mul(xa, vd_sub(asha, vd_div(xa, rta))), z2), vd_mul(inv_dena, inv_dena)));
        const xc_vd eba = vd_sel(la, vd_sub(z0, vd_mul(ga, ca)), z0);
        const xc_vd vx_ba = vd_sel(la, vd_mul(vd_sub(vd_mul(xa, gpa), ga), vd_mul(v43, ca)), z0);
        const xc_vd vs_ba = vd_sel(la, vd_sel(vd_gt(xa, z0), vd_div(vd_mul(vd_set1(-0.5), gpa), vd_mul(xa, c4a)), vd_div(vd_sub(z0, vb_beta), c4a)), z0);

        const xc_vd xb = vd_min(vd_div(vd_sqrt(sbb), c4b), vcap);
        const xc_vd xb2 = vd_mul(xb, xb), rtb = vd_sqrt(vd_add(z1, xb2));
        const xc_vd ashb = vd_log(vd_add(xb, rtb));
        const xc_vd denb = vd_fma(vb_6beta, vd_mul(xb, ashb), z1);
        const xc_vd inv_denb = vd_div(z1, denb);
        const xc_vd gb = vd_fma(vb_beta, vd_mul(xb2, inv_denb), vb_lda);
        const xc_vd gpb = vd_mul(vd_mul(vb_beta, xb), vd_mul(vd_fma(vb_6beta, vd_mul(xb, vd_sub(ashb, vd_div(xb, rtb))), z2), vd_mul(inv_denb, inv_denb)));
        const xc_vd ebb = vd_sel(lb, vd_sub(z0, vd_mul(gb, cb)), z0);
        const xc_vd vx_bb = vd_sel(lb, vd_mul(vd_sub(vd_mul(xb, gpb), gb), vd_mul(v43, cb)), z0);
        const xc_vd vs_bb = vd_sel(lb, vd_sel(vd_gt(xb, z0), vd_div(vd_mul(vd_set1(-0.5), gpb), vd_mul(xb, c4b)), vd_div(vd_sub(z0, vb_beta), c4b)), z0);

        const xc_vd inv_r = vd_div(z1, r);
        const xc_vd ex_s = vd_mul(vd_fma(ra, esa, vd_mul(rb, esb)), inv_r);
        const xc_vd ex_b = vd_mul(vd_fma(ra, eba, vd_mul(rb, ebb)), inv_r);

        const xc_vd rm13 = vd_div(z1, c_tot);
        const xc_vd y = vd_sqrt(vd_mul(vwig, rm13));
        xc_vd ep, dep, ef, def;
        vd_vwn_rpa_branch(y, VWN_A, VWN_B, VWN_C, VWN_X0, q2_p, mx_p, &ep, &dep);
        vd_vwn_rpa_branch(y, vwn_af, vwn_bf, vwn_cf, vwn_x0f, q2_f, mx_f, &ef, &def);
        const xc_vd z = vd_mul(vd_sub(ra, rb), inv_r);
        const xc_vd zp1 = vd_add(z1, z), zm1 = vd_sub(z1, z);
        const xc_vd zp1_13 = vd_sel(pa_pos, vd_mul(vcbrt2, vd_mul(ca_all, rm13)), z0);
        const xc_vd zm1_13 = vd_sel(pb_pos, vd_mul(vcbrt2, vd_mul(cb_all, rm13)), z0);
        const xc_vd fz = vd_mul(vd_sub(vd_fma(zp1, zp1_13, vd_mul(zm1, zm1_13)), z2), vfz_den);
        const xc_vd dfz = vd_mul(vd_mul(v43, vd_sub(zp1_13, zm1_13)), vfz_den);
        const xc_vd ev = vd_fma(vd_sub(ef, ep), fz, ep);
        const xc_vd dev_dy = vd_fma(vd_sub(def, dep), fz, dep);
        const xc_vd dev_dz = vd_mul(vd_sub(ef, ep), dfz);
        const xc_vd vv_base = vd_sub(ev, vd_mul(vd_set1(1.0 / 6.0), vd_mul(y, dev_dy)));
        const xc_vd vv_a = vd_fma(dev_dz, zm1, vv_base);
        const xc_vd vv_b = vd_sub(vv_base, vd_mul(dev_dz, zp1));

        const xc_vd q0 = vd_div(z1, vd_fma(vlyp_d, rm13, z1));
        const xc_vd dq0_dr = vd_mul(v13, vd_mul(vlyp_d, vd_mul(rm13, vd_mul(inv_r, vd_mul(q0, q0)))));
        const xc_vd f0 = vd_mul(vd_set1(-4.0 * LYP_A), vd_mul(q0, inv_r));
        const xc_vd df0_dr = vd_mul(vd_set1(-4.0 * LYP_A), vd_sub(vd_mul(dq0_dr, inv_r), vd_mul(q0, vd_mul(inv_r, inv_r))));
        const xc_vm ok = vd_lt(vd_mul(vlyp_c, rm13), vd_set1(87.0));
        const xc_vd rm13s = vd_sel(ok, rm13, z1);
        const xc_vd exp_c = vd_sel(ok, vd_exp(vd_mul(vd_set1(-LYP_C), rm13s)), z0);
        const xc_vd inv_rs = vd_sel(ok, inv_r, z1);
        const xc_vd q0s = vd_sel(ok, q0, z1);
        const xc_vd inv_r2 = vd_mul(inv_rs, inv_rs);
        const xc_vd rm113 = vd_mul(inv_r2, vd_mul(inv_rs, vd_mul(rm13s, rm13s)));
        const xc_vd omega = vd_mul(exp_c, vd_mul(q0s, rm113));
        const xc_vd delta = vd_fma(vlyp_d, vd_mul(rm13s, q0s), vd_mul(vlyp_c, rm13s));
        const xc_vd domega_dr = vd_mul(omega, vd_mul(inv_rs, vd_fma(v13, delta, vd_set1(-11.0 / 3.0))));
        const xc_vd ddelta_dr = vd_mul(vd_set1(-KERNEL_THIRD), vd_mul(inv_rs, vd_sub(delta, vd_mul(vd_set1(LYP_D * LYP_D), vd_mul(vd_mul(rm13s, rm13s), vd_mul(q0s, q0s))))));
        const xc_vd ra13 = vd_sel(la, ca, z0), rb13 = vd_sel(lb, cb, z0);
        const xc_vd ra2 = vd_mul(ra, ra), rb2 = vd_mul(rb, rb);
        const xc_vd ra13_2 = vd_mul(ra13, ra13), rb13_2 = vd_mul(rb13, rb13);
        const xc_vd ra83 = vd_mul(ra2, ra13_2), rb83 = vd_mul(rb2, rb13_2);
        const xc_vd ra53 = vd_mul(ra, ra13_2), rb53 = vd_mul(rb, rb13_2);
        const xc_vd kin = vd_mul(vckin, vd_add(ra83, rb83));
        const xc_vd rarb = vd_mul(ra, rb), rarb9 = vd_mul(v19, rarb);
        const xc_vd t1m3d = vd_sub(z1, vd_mul(vd_set1(3.0), delta));
        const xc_vd dm11 = vd_sub(delta, vd_set1(11.0));
        const xc_vd c_aa = vd_sub(vd_mul(rarb9, vd_sub(t1m3d, vd_mul(dm11, vd_mul(ra, inv_rs)))), rb2);
        const xc_vd c_bb = vd_sub(vd_mul(rarb9, vd_sub(t1m3d, vd_mul(dm11, vd_mul(rb, inv_rs)))), ra2);
        const xc_vd c_ab = vd_sub(vd_mul(rarb9, vd_sub(vd_set1(47.0), vd_mul(vd_set1(7.0), delta))), vd_mul(v43, vd_mul(r, r)));
        const xc_vd bval = vd_fma(rarb, kin, vd_fma(c_aa, saa, vd_fma(c_ab, sab, vd_mul(c_bb, sbb))));
        const xc_vd pre_om = vd_mul(vpre, omega);
        const xc_vd el = vd_fma(f0, vd_mul(rarb, inv_r), vd_mul(pre_om, vd_mul(bval, inv_rs)));
        const xc_vd sl_aa = vd_mul(pre_om, c_aa);
        const xc_vd sl_ab = vd_mul(pre_om, c_ab);
        const xc_vd sl_bb = vd_mul(pre_om, c_bb);
        const xc_vd v83ck = vd_mul(vckin, vd_set1(8.0 / 3.0));
        const xc_vd db_dra_kin = vd_fma(rb, kin, vd_mul(rarb, vd_mul(v83ck, ra53)));
        const xc_vd db_drb_kin = vd_fma(ra, kin, vd_mul(rarb, vd_mul(v83ck, rb53)));
        const xc_vd db_dd = vd_mul(rarb9, vd_fma(vd_sub(vd_set1(-3.0), vd_mul(ra, inv_rs)), saa,
            vd_fma(vd_set1(-7.0), sab, vd_mul(vd_sub(vd_set1(-3.0), vd_mul(rb, inv_rs)), sbb))));
        const xc_vd rb9 = vd_mul(v19, rb), ra9 = vd_mul(v19, ra);
        const xc_vd dcaa_dra = vd_mul(rb9, vd_sub(t1m3d, vd_mul(dm11, vd_mul(vd_sub(vd_mul(z2, vd_mul(ra, r)), ra2), inv_r2))));
        const xc_vd dcbb_dra = vd_sub(vd_mul(rb9, vd_sub(t1m3d, vd_mul(dm11, vd_mul(rb2, inv_r2)))), vd_mul(z2, ra));
        const xc_vd dcab_dra = vd_sub(vd_mul(rb9, vd_sub(vd_set1(47.0), vd_mul(vd_set1(7.0), delta))), vd_mul(vd_set1(8.0 / 3.0), r));
        const xc_vd dcbb_drb = vd_mul(ra9, vd_sub(t1m3d, vd_mul(dm11, vd_mul(vd_sub(vd_mul(z2, vd_mul(rb, r)), rb2), inv_r2))));
        const xc_vd dcaa_drb = vd_sub(vd_mul(ra9, vd_sub(t1m3d, vd_mul(dm11, vd_mul(ra2, inv_r2)))), vd_mul(z2, rb));
        const xc_vd dcab_drb = vd_sub(vd_mul(ra9, vd_sub(vd_set1(47.0), vd_mul(vd_set1(7.0), delta))), vd_mul(vd_set1(8.0 / 3.0), r));
        const xc_vd db_dra = vd_fma(db_dd, ddelta_dr, vd_fma(dcaa_dra, saa, vd_fma(dcab_dra, sab, vd_fma(dcbb_dra, sbb, db_dra_kin))));
        const xc_vd db_drb = vd_fma(db_dd, ddelta_dr, vd_fma(dcaa_drb, saa, vd_fma(dcab_drb, sab, vd_fma(dcbb_drb, sbb, db_drb_kin))));
        const xc_vd vl_a = vd_fma(vpre, vd_fma(domega_dr, bval, vd_mul(omega, db_dra)), vd_fma(df0_dr, rarb, vd_mul(f0, rb)));
        const xc_vd vl_b = vd_fma(vpre, vd_fma(domega_dr, bval, vd_mul(omega, db_drb)), vd_fma(df0_dr, rarb, vd_mul(f0, ra)));

        const xc_vd e_v = vd_mul(w, vd_fma(vd_set1(0.08), ex_s, vd_fma(vd_set1(0.72), ex_b, vd_fma(vd_set1(0.19), ev, vd_mul(vd_set1(0.81), el)))));
        const xc_vd vra_v = vd_mul(w, vd_fma(vd_set1(0.08), vx_sa, vd_fma(vd_set1(0.72), vx_ba, vd_fma(vd_set1(0.19), vv_a, vd_mul(vd_set1(0.81), vl_a)))));
        const xc_vd vrb_v = vd_mul(w, vd_fma(vd_set1(0.08), vx_sb, vd_fma(vd_set1(0.72), vx_bb, vd_fma(vd_set1(0.19), vv_b, vd_mul(vd_set1(0.81), vl_b)))));
        const xc_vd vsaa_v = vd_mul(w, vd_fma(vd_set1(0.72), vs_ba, vd_mul(vd_set1(0.81), sl_aa)));
        const xc_vd vsab_v = vd_mul(w, vd_mul(vd_set1(0.81), sl_ab));
        const xc_vd vsbb_v = vd_mul(w, vd_fma(vd_set1(0.72), vs_bb, vd_mul(vd_set1(0.81), sl_bb)));

        double eo[XC_VLEN], vra_o[XC_VLEN], vrb_o[XC_VLEN], vsaa_o[XC_VLEN], vsab_o[XC_VLEN], vsbb_o[XC_VLEN];
        vd_storeu(eo, e_v);
        vd_storeu(vra_o, vra_v); vd_storeu(vrb_o, vrb_v);
        vd_storeu(vsaa_o, vsaa_v); vd_storeu(vsab_o, vsab_v); vd_storeu(vsbb_o, vsbb_v);
        for (int l = 0; l < XC_VLEN; l++) {
            const int64_t q = p + l;
            exc[q] += eo[l];
            vr[2 * q] += vra_o[l];
            vr[2 * q + 1] += vrb_o[l];
            vs[3 * q] += vsaa_o[l];
            vs[3 * q + 1] += vsab_o[l];
            vs[3 * q + 2] += vsbb_o[l];
        }
    }
    if (p < np)
        b3lyp_spin_tail(k, p, np, wt, rho, sigma, exc, vr, vs);
}

/* Second nuclear derivatives of the XC energy and nuclear derivatives of the XC potential on a fixed grid.
 *
 * With d phi_mu / d R_Aa = -[mu in A] d_a phi_mu, one pass over the blocks forms: the same-function term from second
 * and third basis derivatives, the pair term sum_{mu in A, nu in B} D_mu,nu M^ab_mu,nu, the basis-derivative part of the
 * potential derivative, and the density changes of all 3N nuclear coordinates, which the pointwise second-derivative
 * map turns into the response Hessian and the 3N potential responses. */

typedef struct {
    pass_t pass;
    int64_t natom, nspin;
    const int64_t *atoms; /* (nfunction,) */
    const int64_t *own; /* optional (npoint,) owner atom per grid point for moving-grid frame */
    const double *h0, *map; /* (nspin, nc, npoint), (npoint, d, d) */
    int64_t vpots, basis, pair, diag, resp, size; /* offsets into a part, and its size */
    /* Double-precision per-thread accumulators for O(natm^2) XC Hessian terms (avoids float32 cancellation). */
    double *h_parts;
    size_t h_stride, h_resp, h_diag;
} nuc_job_t;

/* Second derivative pair index of (a, b), and the third derivative component of a pair and an axis. */
static const int NUC_PAIR[3][3] = { { 0, 1, 2 }, { 1, 3, 4 }, { 2, 4, 5 } };
static const int NUC_THIRD[6][3] = { { 10, 11, 12 }, { 11, 13, 14 }, { 12, 14, 15 }, { 13, 16, 17 }, { 14, 17, 18 }, { 15, 18, 19 } };

typedef struct {
    double *loc, *c, *t, *dt, *curv, *u, *dc, *prod, *z, *rho, *change, *vpot, *resp_blk;
} nuc_scr_t;

/* components of two spin channels at gradient level, the largest kernel map */
enum { MAP_DIM = 10 };

/* out[mu, p] = sum_{k < nk} w[k][p] phi[k][mu][p] */
/* Vectorized float64 r2SCAN (Furness et al. 2020), matching libxc 497+498. */

static inline void vd_pw92_branch2(xc_vd r, xc_vd h, double amp, double alpha, double c1, double c2, double c3,
    double c4, xc_vd *energy, xc_vd *deriv, xc_vd *deriv2) {
    const xc_vd va = vd_set1(amp), val = vd_set1(alpha), z1 = vd_set1(1.0);
    const xc_vd vc1 = vd_set1(c1), vc2 = vd_set1(c2), vc3 = vd_set1(c3), vc4 = vd_set1(c4);
    const xc_vd q = vd_mul(vd_set1(2.0 * amp),
        vd_fma(r, vd_fma(h, vd_fma(vc4, h, vc3), vc2), vd_mul(vc1, h)));
    const xc_vd inv_h = vd_div(z1, h);
    const xc_vd dq = vd_mul(va,
        vd_fma(vd_set1(4.0 * c4), r, vd_fma(vd_set1(3.0 * c3), h, vd_fma(vc1, inv_h, vd_set1(2.0 * c2)))));
    const xc_vd d2q = vd_mul(va,
        vd_fma(vd_set1(-0.5 * c1), vd_div(inv_h, r), vd_fma(vd_set1(1.5 * c3), inv_h, vd_set1(4.0 * c4))));
    const xc_vd lin = vd_fma(val, r, z1);
    const xc_vd l = vd_log1p(vd_div(z1, q));
    const xc_vd qq1 = vd_mul(q, vd_add(q, z1));
    const xc_vd inv_qq1 = vd_div(z1, qq1);
    const xc_vd m2a = vd_set1(-2.0 * amp);
    *energy = vd_mul(m2a, vd_mul(lin, l));
    *deriv = vd_mul(m2a, vd_sub(vd_mul(val, l), vd_mul(vd_mul(lin, dq), inv_qq1)));
    const xc_vd t1 = vd_mul(vd_mul(vd_set1(-2.0), val), vd_mul(dq, inv_qq1));
    const xc_vd num2 = vd_sub(vd_mul(d2q, qq1), vd_mul(vd_mul(dq, dq), vd_fma(vd_set1(2.0), q, z1)));
    *deriv2 = vd_mul(m2a, vd_sub(t1, vd_mul(lin, vd_mul(num2, vd_mul(inv_qq1, inv_qq1)))));
}

static inline void vd_r2scan_interp(xc_vd a, const double c[8], double c1, double c2, double d,
    xc_vd *f_out, xc_vd *df_out) {
    const xc_vd z0 = vd_set1(0.0), z1 = vd_set1(1.0);
    const xc_vm m_neg = vd_lt(a, z0);
    const xc_vm m_hi = vd_gt(a, vd_set1(2.5));
    xc_vd fp = vd_set1(c[7]), dfp = z0;
    for (int i = 6; i >= 0; i--) {
        dfp = vd_fma(dfp, a, fp);
        fp = vd_fma(fp, a, vd_set1(c[i]));
    }
    if (!vd_any(m_neg) && !vd_any(m_hi)) {
        *f_out = fp;
        *df_out = dfp;
        return;
    }
    if (vd_any(m_hi)) {
        const xc_vd om_hi = vd_sel(m_hi, vd_sub(z1, a), vd_set1(-1.5));
        const xc_vd inv_omh = vd_div(z1, om_hi);
        const xc_vd f_hi = vd_mul(vd_set1(-d), vd_exp(vd_mul(vd_set1(c2), inv_omh)));
        const xc_vd df_hi = vd_mul(vd_mul(vd_set1(c2), vd_mul(inv_omh, inv_omh)), f_hi);
        fp = vd_sel(m_hi, f_hi, fp);
        dfp = vd_sel(m_hi, df_hi, dfp);
    }
    if (vd_any(m_neg)) {
        const xc_vd om_neg = vd_sel(m_neg, vd_sub(z1, a), z1);
        const xc_vd a_neg = vd_sel(m_neg, a, z0);
        const xc_vd inv_omn = vd_div(z1, om_neg);
        const xc_vd e_neg = vd_exp(vd_mul(vd_set1(-c1), vd_mul(a_neg, inv_omn)));
        const xc_vd df_neg = vd_mul(vd_mul(vd_set1(-c1), vd_mul(inv_omn, inv_omn)), e_neg);
        fp = vd_sel(m_neg, e_neg, fp);
        dfp = vd_sel(m_neg, df_neg, dfp);
    }
    *f_out = fp;
    *df_out = dfp;
}

static const double _R2SCAN_CX[8] = {
    1.0, -0.667, -0.4445555, -0.663086601049, 1.451297044490, -0.887998041597, 0.234528941479, -0.023185843322
};
static const double _R2SCAN_CC[8] = {
    1.0, -0.64, -0.4352, -1.535685604549, 3.061560252175, -1.915710236206, 0.516884468372, -0.051848879792
};
#define _R2SCAN_ETA 0.001
#define _R2SCAN_DP2_4 (0.361 * 0.361 * 0.361 * 0.361)
#define _R2SCAN_K1 0.065
#define _R2SCAN_HX0 1.174
#define _R2SCAN_A1 4.9479
#define _R2SCAN_MU (10.0 / 81.0)
#define _R2SCAN_C_ETA (20.0 / 27.0 + _R2SCAN_ETA * (5.0 / 3.0))
#define _R2SCAN_DF2_X (-0.935300087552)
#define _R2SCAN_DF2_C (-0.711402334289)
#define _R2SCAN_C2X (0.174 * _R2SCAN_DF2_X)

static inline void vd_r2scan_x_lane(const const_t *k, xc_vd dens, xc_vd sig, xc_vd tau, xc_vd n13,
    xc_vd *ex, xc_vd *vrx, xc_vd *vsx, xc_vd *vtx) {
    const xc_vd z0 = vd_set1(0.0), z1 = vd_set1(1.0);
    const xc_vm on = vd_ge(dens, vd_set1(FLOOR));
    const xc_vd d = vd_sel(on, dens, z1);
    const xc_vd c = vd_sel(on, n13, z1);
    const xc_vd inv_d = vd_div(z1, d);
    const xc_vd kf = vd_mul(vd_set1(k->fermi), c);
    const xc_vd kf2 = vd_mul(kf, kf);
    const xc_vd ex_u = vd_mul(vd_set1(k->lda_ex), c);
    const xc_vd p_den = vd_mul(vd_set1(4.0), vd_mul(kf2, vd_mul(d, d)));
    const xc_vd inv_pden = vd_div(z1, p_den);
    const xc_vd s_pos = vd_max(sig, z0);
    const xc_vd p = vd_mul(s_pos, inv_pden);
    const xc_vd dp_dn = vd_mul(vd_set1(-8.0 / 3.0), vd_mul(p, inv_d));
    const xc_vd tau_w = vd_mul(s_pos, vd_mul(vd_set1(0.125), inv_d));
    const xc_vd tau_u = vd_mul(vd_set1(0.3), vd_mul(kf2, d));
    const xc_vd dtw_dn = vd_sub(z0, vd_mul(tau_w, inv_d));
    const xc_vd dtw_ds = vd_mul(vd_set1(0.125), inv_d);
    const xc_vd dtu_dn = vd_mul(vd_set1(5.0 / 3.0), vd_mul(tau_u, inv_d));
    const xc_vd denom = vd_fma(vd_set1(_R2SCAN_ETA), tau_w, tau_u);
    const xc_vd inv_den = vd_div(z1, denom);
    const xc_vd alpha = vd_mul(vd_sub(tau, tau_w), inv_den);
    const xc_vd dal_ds = vd_mul(vd_sub(z0, vd_mul(dtw_ds, vd_fma(vd_set1(_R2SCAN_ETA), alpha, z1))), inv_den);
    const xc_vd dal_dn = vd_mul(vd_sub(vd_sub(z0, dtw_dn),
        vd_mul(alpha, vd_fma(vd_set1(_R2SCAN_ETA), dtw_dn, dtu_dn))), inv_den);

    const xc_vd p2_dp = vd_mul(vd_mul(p, p), vd_set1(1.0 / _R2SCAN_DP2_4));
    const xc_vd ep = vd_exp(vd_sub(z0, vd_min(p2_dp, vd_set1(700.0))));
    const xc_vd cec2 = vd_mul(vd_set1(_R2SCAN_C_ETA * _R2SCAN_C2X), ep);
    const xc_vd x = vd_mul(vd_add(cec2, vd_set1(_R2SCAN_MU)), p);
    const xc_vd dx_dp = vd_fma(cec2, vd_sub(z1, vd_add(p2_dp, p2_dp)), vd_set1(_R2SCAN_MU));
    const xc_vd inv_1xk = vd_div(z1, vd_fma(x, vd_set1(1.0 / _R2SCAN_K1), z1));
    const xc_vd hx1 = vd_sub(vd_set1(1.0 + _R2SCAN_K1), vd_mul(vd_set1(_R2SCAN_K1), inv_1xk));
    const xc_vd dhx1_dp = vd_mul(vd_mul(inv_1xk, inv_1xk), dx_dp);

    const xc_vm p_gt = vd_gt(p, vd_set1(1.0e-30));
    const xc_vd p_safe = vd_sel(p_gt, p, z1);
    const xc_vd p14 = vd_sqrt(vd_sqrt(p_safe));
    const xc_vd arg_g = vd_div(vd_set1(_R2SCAN_A1), p14);
    const xc_vd eg = vd_sel(p_gt, vd_exp(vd_sub(z0, vd_min(arg_g, vd_set1(700.0)))), z0);
    const xc_vd gx = vd_sub(z1, eg);
    const xc_vd dgx_dp = vd_sel(p_gt, vd_div(vd_mul(vd_set1(-0.25 * _R2SCAN_A1), eg), vd_mul(p_safe, p14)), z0);

    xc_vd fx, dfx;
    vd_r2scan_interp(alpha, _R2SCAN_CX, 0.667, 0.8, 1.24, &fx, &dfx);
    const xc_vd diff_h = vd_sub(vd_set1(_R2SCAN_HX0), hx1);
    const xc_vd h = vd_fma(fx, diff_h, hx1);
    const xc_vd Fx = vd_mul(h, gx);
    const xc_vd dFx_dp = vd_fma(vd_mul(vd_sub(z1, fx), dhx1_dp), gx, vd_mul(h, dgx_dp));
    const xc_vd dFx_da = vd_mul(vd_mul(dfx, diff_h), gx);

    const xc_vd e = vd_mul(ex_u, Fx);
    const xc_vd d_exu = vd_mul(d, ex_u);
    *ex = vd_sel(on, e, z0);
    *vrx = vd_sel(on, vd_fma(vd_set1(_XC_FOUR_THIRDS), e,
        vd_mul(d_exu, vd_fma(dFx_dp, dp_dn, vd_mul(dFx_da, dal_dn)))), z0);
    *vsx = vd_sel(on, vd_mul(d_exu, vd_fma(dFx_dp, inv_pden, vd_mul(dFx_da, dal_ds))), z0);
    *vtx = vd_sel(on, vd_mul(d_exu, vd_mul(dFx_da, inv_den)), z0);
}

void r2scan_xc_unpol(const const_t *k, int64_t np, double wx, double wc,
    const double *rho, const double *sigma, const double *tau, double *restrict exc,
    double *restrict vr, double *restrict vs, double *restrict vt) {
    const xc_vd vwx = vd_set1(wx), vwc = vd_set1(wc), z0 = vd_set1(0.0), z1 = vd_set1(1.0);
    const xc_vd vgam = vd_set1(k->gamma);
    const xc_vd t2_c = vd_set1(1.5073033983379012); /* (3 pi^2 / 16)^(2/3) */
    const xc_vd chi_inf = vd_set1(0.12802585262625815);
    const xc_vd b1c = vd_set1(0.0285764), b2c = vd_set1(0.0889), b3c = vd_set1(0.125541);
    const xc_vd inv_b1c = vd_set1(1.0 / 0.0285764);
    const xc_vd inv_gam = vd_set1(1.0 / k->gamma);
    const xc_vd c_dy_base = vd_set1(-_R2SCAN_DF2_C / (27.0 * k->gamma));

    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN) {
        const xc_vd r_in = vd_loadu(rho + p);
        const xc_vd s_in = vd_loadu(sigma + p);
        const xc_vd t_in = vd_loadu(tau + p);
        const xc_vm on = vd_ge(r_in, vd_set1(FLOOR));
        const xc_vd d = vd_sel(on, r_in, z1);
        const xc_vd inv_d = vd_div(z1, d);
        const xc_vd n13 = vd_cbrt(d);

        xc_vd ex = z0, vrx = z0, vsx = z0, vtx = z0;
        if (wx != 0.0)
            vd_r2scan_x_lane(k, r_in, s_in, t_in, n13, &ex, &vrx, &vsx, &vtx);

        xc_vd ec = z0, vrc = z0, vsc = z0, vtc = z0;
        if (wc != 0.0) {
            const xc_vd rs = vd_div(vd_set1(k->wigner), n13);
            const xc_vd hrs = vd_sqrt(rs);
            const xc_vd drs_dn = vd_mul(vd_set1(-KERNEL_THIRD), vd_mul(rs, inv_d));
            const xc_vd kf = vd_mul(vd_set1(k->fermi), n13);
            const xc_vd kf2 = vd_mul(kf, kf);
            const xc_vd p_den = vd_mul(vd_set1(4.0), vd_mul(kf2, vd_mul(d, d)));
            const xc_vd inv_pden = vd_div(z1, p_den);
            const xc_vd s_pos = vd_max(s_in, z0);
            const xc_vd pv = vd_mul(s_pos, inv_pden);
            const xc_vd dp_dn = vd_mul(vd_set1(-8.0 / 3.0), vd_mul(pv, inv_d));
            const xc_vd tau_w = vd_mul(s_pos, vd_mul(vd_set1(0.125), inv_d));
            const xc_vd tau_u = vd_mul(vd_set1(0.3), vd_mul(kf2, d));
            const xc_vd dtw_dn = vd_sub(z0, vd_mul(tau_w, inv_d));
            const xc_vd dtw_ds = vd_mul(vd_set1(0.125), inv_d);
            const xc_vd dtu_dn = vd_mul(vd_set1(5.0 / 3.0), vd_mul(tau_u, inv_d));
            const xc_vd denom = vd_fma(vd_set1(_R2SCAN_ETA), tau_w, tau_u);
            const xc_vd inv_den = vd_div(z1, denom);
            const xc_vd alpha = vd_mul(vd_sub(t_in, tau_w), inv_den);
            const xc_vd dal_ds = vd_mul(vd_sub(z0, vd_mul(dtw_ds, vd_fma(vd_set1(_R2SCAN_ETA), alpha, z1))), inv_den);
            const xc_vd dal_dn = vd_mul(vd_sub(vd_sub(z0, dtw_dn),
                vd_mul(alpha, vd_fma(vd_set1(_R2SCAN_ETA), dtw_dn, dtu_dn))), inv_den);

            /* ec0 (unpolarized: gc = 1) */
            const xc_vd d_l0 = vd_fma(b3c, rs, vd_fma(b2c, hrs, z1));
            const xc_vd inv_dl0 = vd_div(z1, d_l0);
            const xc_vd inv_hrs = vd_div(z1, hrs);
            const xc_vd dd_l0 = vd_fma(vd_set1(0.5 * 0.0889), inv_hrs, b3c);
            const xc_vd d2d_l0 = vd_mul(vd_set1(-0.25 * 0.0889), vd_div(inv_hrs, rs));
            const xc_vd ec_lda0 = vd_mul(vd_sub(z0, b1c), inv_dl0);
            const xc_vd inv_dl0_2 = vd_mul(inv_dl0, inv_dl0);
            const xc_vd dec_lda0_drs = vd_mul(b1c, vd_mul(dd_l0, inv_dl0_2));
            const xc_vd d2ec_lda0_drs2 = vd_mul(b1c, vd_mul(
                vd_sub(vd_mul(d2d_l0, d_l0), vd_mul(vd_set1(2.0), vd_mul(dd_l0, dd_l0))),
                vd_mul(inv_dl0_2, inv_dl0)));
            const xc_vd w0 = vd_expm1(vd_mul(vd_sub(z0, ec_lda0), inv_b1c));
            const xc_vd dw0_drs = vd_mul(vd_sub(z0, vd_add(w0, z1)), vd_mul(dec_lda0_drs, inv_b1c));
            const xc_vd ginf_arg = vd_fma(vd_set1(4.0 * 0.12802585262625815), pv, z1);
            const xc_vd ginf = vd_div(z1, vd_sqrt(vd_sqrt(ginf_arg)));
            const xc_vd dginf_dp = vd_div(vd_mul(vd_sub(z0, chi_inf), ginf), ginf_arg);
            const xc_vd om_ginf = vd_sub(z1, ginf);
            const xc_vd h0_arg = vd_mul(w0, om_ginf);
            const xc_vd inv_1h0 = vd_div(z1, vd_add(z1, h0_arg));
            const xc_vd h0 = vd_mul(b1c, vd_log1p(h0_arg));
            const xc_vd dh0_drs = vd_mul(b1c, vd_mul(vd_mul(om_ginf, dw0_drs), inv_1h0));
            const xc_vd dh0_dp = vd_mul(vd_sub(z0, b1c), vd_mul(vd_mul(w0, dginf_dp), inv_1h0));
            const xc_vd ec0 = vd_add(ec_lda0, h0);
            const xc_vd dec0_drs = vd_add(dec_lda0_drs, dh0_drs);
            const xc_vd dec0_dp = dh0_dp;

            /* ec1 (unpolarized: phi = 1, ds = 1, z = 0) */
            xc_vd ec_l1, dec_l1, d2ec_l1;
            vd_pw92_branch2(rs, hrs, PW92_PARA, &ec_l1, &dec_l1, &d2ec_l1);
            const xc_vd beta_num = vd_fma(vd_set1(0.1), rs, z1);
            const xc_vd beta_den = vd_fma(vd_set1(0.1778), rs, z1);
            const xc_vd inv_bden = vd_div(z1, beta_den);
            const xc_vd beta = vd_mul(vd_set1(BETA_C), vd_mul(beta_num, inv_bden));
            const xc_vd dbeta_drs = vd_mul(vd_set1(BETA_C),
                vd_mul(vd_sub(vd_mul(vd_set1(0.1), beta_den), vd_mul(vd_set1(0.1778), beta_num)),
                    vd_mul(inv_bden, inv_bden)));
            const xc_vd w1 = vd_expm1(vd_mul(vd_sub(z0, ec_l1), inv_gam));
            const xc_vd inv_w1 = vd_div(z1, w1);
            const xc_vd dw1_drs = vd_mul(vd_sub(z0, vd_add(w1, z1)), vd_mul(dec_l1, inv_gam));
            const xc_vd A = vd_mul(beta, vd_mul(inv_gam, inv_w1));
            const xc_vd dA_drs = vd_mul(vd_sub(vd_mul(dbeta_drs, w1), vd_mul(beta, dw1_drs)),
                vd_mul(inv_gam, vd_mul(inv_w1, inv_w1)));
            const xc_vd inv_rs = vd_div(z1, rs);
            const xc_vd dt2_dp = vd_mul(t2_c, inv_rs);
            const xc_vd t2 = vd_mul(dt2_dp, pv);
            const xc_vd dt2_drs = vd_sub(z0, vd_mul(t2, inv_rs));
            const xc_vd y = vd_mul(A, t2);
            const xc_vd dy_dp = vd_mul(A, dt2_dp);
            const xc_vd dy_drs = vd_fma(dA_drs, t2, vd_mul(A, dt2_drs));

            const xc_vd p2_dp = vd_mul(vd_mul(pv, pv), vd_set1(1.0 / _R2SCAN_DP2_4));
            const xc_vd ep = vd_exp(vd_sub(z0, vd_min(p2_dp, vd_set1(700.0))));
            const xc_vd pep = vd_mul(pv, ep);
            const xc_vd dpep_dp = vd_mul(ep, vd_sub(z1, vd_add(p2_dp, p2_dp)));
            const xc_vd diff_e = vd_sub(ec_l1, ec_lda0);
            const xc_vd ddiff_drs = vd_sub(dec_l1, dec_lda0_drs);
            const xc_vd d2diff_drs2 = vd_sub(d2ec_l1, d2ec_lda0_drs2);
            const xc_vd num = vd_sub(vd_mul(vd_set1(20.0), vd_mul(rs, ddiff_drs)), vd_mul(vd_set1(45.0 * _R2SCAN_ETA), diff_e));
            const xc_vd dnum_drs = vd_fma(vd_set1(20.0), vd_mul(rs, d2diff_drs2),
                vd_mul(vd_set1(20.0 - 45.0 * _R2SCAN_ETA), ddiff_drs));
            const xc_vd c_dy = vd_mul(c_dy_base, inv_w1);
            const xc_vd dy_c = vd_mul(c_dy, vd_mul(num, pep));
            const xc_vd ddyc_dp = vd_mul(c_dy, vd_mul(num, dpep_dp));
            const xc_vd ddyc_drs = vd_mul(vd_mul(c_dy, pep), vd_sub(dnum_drs, vd_mul(num, vd_mul(dw1_drs, inv_w1))));

            const xc_vd ym = vd_sub(y, dy_c);
            const xc_vd dym_dp = vd_sub(dy_dp, ddyc_dp);
            const xc_vd dym_drs = vd_sub(dy_drs, ddyc_drs);
            const xc_vd gy_arg = vd_max(vd_fma(vd_set1(4.0), ym, z1), vd_set1(1.0e-30));
            const xc_vd gy = vd_div(z1, vd_sqrt(vd_sqrt(gy_arg)));
            const xc_vd dgy_dym = vd_div(vd_sub(z0, gy), gy_arg);
            const xc_vd om_gy = vd_sub(z1, gy);
            const xc_vd h1_arg = vd_mul(w1, om_gy);
            const xc_vd inv_1h1 = vd_div(z1, vd_add(z1, h1_arg));
            const xc_vd h1 = vd_mul(vgam, vd_log1p(h1_arg));
            const xc_vd dh1_dp = vd_mul(vgam, vd_mul(inv_1h1, vd_mul(vd_sub(z0, w1), vd_mul(dgy_dym, dym_dp))));
            const xc_vd dh1_drs = vd_mul(vgam, vd_mul(inv_1h1,
                vd_sub(vd_mul(dw1_drs, om_gy), vd_mul(w1, vd_mul(dgy_dym, dym_drs)))));
            const xc_vd ec1 = vd_add(ec_l1, h1);
            const xc_vd dec1_drs = vd_add(dec_l1, dh1_drs);

            xc_vd fc, dfc;
            vd_r2scan_interp(alpha, _R2SCAN_CC, 0.64, 1.5, 0.7, &fc, &dfc);
            const xc_vd ec_diff = vd_sub(ec0, ec1);
            const xc_vd ec_v = vd_fma(fc, ec_diff, ec1);
            const xc_vd dec_dp = vd_fma(fc, vd_sub(dec0_dp, dh1_dp), dh1_dp);
            const xc_vd dec_drs = vd_fma(fc, vd_sub(dec0_drs, dec1_drs), dec1_drs);
            const xc_vd dec_da = vd_mul(dfc, ec_diff);
            const xc_vd dec_dn = vd_fma(dec_drs, drs_dn, vd_fma(dec_dp, dp_dn, vd_mul(dec_da, dal_dn)));
            ec = vd_sel(on, ec_v, z0);
            vrc = vd_sel(on, vd_fma(d, dec_dn, ec_v), z0);
            vsc = vd_sel(on, vd_mul(d, vd_fma(dec_dp, inv_pden, vd_mul(dec_da, dal_ds))), z0);
            vtc = vd_sel(on, vd_mul(d, vd_mul(dec_da, inv_den)), z0);
        }
        vd_storeu(exc + p, vd_fma(vwx, ex, vd_mul(vwc, ec)));
        vd_storeu(vr + p, vd_fma(vwx, vrx, vd_mul(vwc, vrc)));
        vd_storeu(vs + p, vd_fma(vwx, vsx, vd_mul(vwc, vsc)));
        vd_storeu(vt + p, vd_fma(vwx, vtx, vd_mul(vwc, vtc)));
    }
    if (p < np) {
        double rb[XC_VLEN] = { 0 }, sb[XC_VLEN] = { 0 }, tb[XC_VLEN] = { 0 };
        double eb[XC_VLEN], vrb[XC_VLEN], vsb[XC_VLEN], vtb[XC_VLEN];
        const int64_t rem = np - p;
        for (int64_t i = 0; i < rem; i++) {
            rb[i] = rho[p + i];
            sb[i] = sigma[p + i];
            tb[i] = tau[p + i];
        }
        r2scan_xc_unpol(k, XC_VLEN, wx, wc, rb, sb, tb, eb, vrb, vsb, vtb);
        for (int64_t i = 0; i < rem; i++) {
            exc[p + i] = eb[i];
            vr[p + i] = vrb[i];
            vs[p + i] = vsb[i];
            vt[p + i] = vtb[i];
        }
    }
}

void r2scan_xc_spin(const const_t *k, int64_t np, double wx, double wc,
    const double *rho, const double *sigma, const double *tau, double *restrict exc,
    double *restrict vr, double *restrict vs, double *restrict vt) {
    const xc_vd vwx = vd_set1(wx), vwc = vd_set1(wc), z0 = vd_set1(0.0), z1 = vd_set1(1.0), z2 = vd_set1(2.0);
    const xc_vd vgam = vd_set1(k->gamma);
    const xc_vd zmax = vd_set1(0.999999999999), zmin = vd_set1(-0.999999999999);
    const xc_vd inv_t43 = vd_set1(1.0 / k->two_four_thirds), inv_curv = vd_set1(1.0 / k->curv);
    const xc_vd t2_c = vd_set1(1.5073033983379012);
    const xc_vd chi_inf = vd_set1(0.12802585262625815);
    const xc_vd b1c = vd_set1(0.0285764), b2c = vd_set1(0.0889), b3c = vd_set1(0.125541);
    const xc_vd inv_b1c = vd_set1(1.0 / 0.0285764);
    const xc_vd inv_gam = vd_set1(1.0 / k->gamma);
    const xc_vd c_dy_base = vd_set1(-_R2SCAN_DF2_C / (27.0 * k->gamma));

    int64_t p = 0;
    for (; p + XC_VLEN <= np; p += XC_VLEN) {
        double ra_a[XC_VLEN], rb_a[XC_VLEN], saa_a[XC_VLEN], sab_a[XC_VLEN], sbb_a[XC_VLEN], ta_a[XC_VLEN], tb_a[XC_VLEN];
        for (int l = 0; l < XC_VLEN; l++) {
            ra_a[l] = rho[2 * (p + l)];
            rb_a[l] = rho[2 * (p + l) + 1];
            saa_a[l] = sigma[3 * (p + l)];
            sab_a[l] = sigma[3 * (p + l) + 1];
            sbb_a[l] = sigma[3 * (p + l) + 2];
            ta_a[l] = tau[2 * (p + l)];
            tb_a[l] = tau[2 * (p + l) + 1];
        }
        const xc_vd a = vd_loadu(ra_a), b = vd_loadu(rb_a), sum = vd_add(a, b);
        const xc_vd saa = vd_loadu(saa_a), sab = vd_loadu(sab_a), sbb = vd_loadu(sbb_a);
        const xc_vd ta = vd_loadu(ta_a), tb = vd_loadu(tb_a);
        const xc_vm on = vd_ge(sum, vd_set1(FLOOR));
        const xc_vd tot = vd_sel(on, sum, z1);
        const xc_vd inv_tot = vd_div(z1, tot);
        const xc_vd z = vd_min(vd_max(vd_mul(vd_sub(a, b), inv_tot), zmin), zmax);
        const xc_vd n13 = vd_cbrt(tot);
        const xc_vd plus = vd_add(z1, z), minus = vd_sub(z1, z);
        const xc_vd cp = vd_cbrt(plus), cm = vd_cbrt(minus);

        xc_vd ex_tot = z0, vra_x = z0, vrb_x = z0, vsaa_x = z0, vsbb_x = z0, vta_x = z0, vtb_x = z0;
        if (wx != 0.0) {
            xc_vd exa, vsa_x, exb, vsb_x;
            vd_r2scan_x_lane(k, vd_add(a, a), vd_mul(vd_set1(4.0), saa), vd_add(ta, ta), vd_mul(n13, cp),
                &exa, &vra_x, &vsa_x, &vta_x);
            vd_r2scan_x_lane(k, vd_add(b, b), vd_mul(vd_set1(4.0), sbb), vd_add(tb, tb), vd_mul(n13, cm),
                &exb, &vrb_x, &vsb_x, &vtb_x);
            ex_tot = vd_sel(on, vd_mul(vd_fma(a, exa, vd_mul(b, exb)), inv_tot), z0);
            vsaa_x = vd_mul(z2, vsa_x);
            vsbb_x = vd_mul(z2, vsb_x);
        }

        xc_vd ec = z0, vra_c = z0, vrb_c = z0, vs_c = z0, vt_c = z0;
        if (wc != 0.0) {
            const xc_vd cp2 = vd_mul(cp, cp), cm2 = vd_mul(cm, cm);
            const xc_vd phi = vd_mul(vd_set1(0.5), vd_add(cp2, cm2));
            const xc_vd dphi_dz = vd_mul(vd_set1(KERNEL_THIRD), vd_sub(vd_div(z1, cp), vd_div(z1, cm)));
            const xc_vd ds = vd_mul(vd_set1(0.5), vd_fma(plus, cp2, vd_mul(minus, cm2)));
            const xc_vd dds_dz = vd_mul(vd_set1(5.0 / 6.0), vd_sub(cp2, cm2));
            const xc_vd dx = vd_mul(vd_set1(0.5), vd_fma(plus, cp, vd_mul(minus, cm)));
            const xc_vd ddx_dz = vd_mul(vd_set1(2.0 / 3.0), vd_sub(cp, cm));

            const xc_vd rs = vd_div(vd_set1(k->wigner), n13);
            const xc_vd hrs = vd_sqrt(rs);
            const xc_vd drs_dn = vd_mul(vd_set1(-KERNEL_THIRD), vd_mul(rs, inv_tot));
            const xc_vd kf = vd_mul(vd_set1(k->fermi), n13);
            const xc_vd kf2 = vd_mul(kf, kf);
            const xc_vd p_den = vd_mul(vd_set1(4.0), vd_mul(kf2, vd_mul(tot, tot)));
            const xc_vd inv_pden = vd_div(z1, p_den);
            const xc_vd sig_tot = vd_max(vd_add(vd_add(saa, sbb), vd_add(sab, sab)), z0);
            const xc_vd pv = vd_mul(sig_tot, inv_pden);
            const xc_vd dp_dn = vd_mul(vd_set1(-8.0 / 3.0), vd_mul(pv, inv_tot));
            const xc_vd tau_w = vd_mul(sig_tot, vd_mul(vd_set1(0.125), inv_tot));
            const xc_vd tau_u = vd_mul(vd_set1(0.3), vd_mul(kf2, tot));
            const xc_vd dtw_dn = vd_sub(z0, vd_mul(tau_w, inv_tot));
            const xc_vd dtw_ds = vd_mul(vd_set1(0.125), inv_tot);
            const xc_vd dtu_dn = vd_mul(vd_set1(5.0 / 3.0), vd_mul(tau_u, inv_tot));
            const xc_vd denom = vd_fma(vd_set1(_R2SCAN_ETA), tau_w, vd_mul(tau_u, ds));
            const xc_vd inv_den = vd_div(z1, denom);
            const xc_vd alpha = vd_mul(vd_sub(vd_add(ta, tb), tau_w), inv_den);
            const xc_vd dal_ds = vd_mul(vd_sub(z0, vd_mul(dtw_ds, vd_fma(vd_set1(_R2SCAN_ETA), alpha, z1))), inv_den);
            const xc_vd dal_dn = vd_mul(vd_sub(vd_sub(z0, dtw_dn),
                vd_mul(alpha, vd_fma(vd_set1(_R2SCAN_ETA), dtw_dn, vd_mul(dtu_dn, ds)))), inv_den);
            const xc_vd dal_dz = vd_mul(vd_sub(z0, vd_mul(alpha, vd_mul(tau_u, dds_dz))), inv_den);

            /* ec0 */
            const xc_vd d_l0 = vd_fma(b3c, rs, vd_fma(b2c, hrs, z1));
            const xc_vd inv_dl0 = vd_div(z1, d_l0);
            const xc_vd inv_hrs = vd_div(z1, hrs);
            const xc_vd dd_l0 = vd_fma(vd_set1(0.5 * 0.0889), inv_hrs, b3c);
            const xc_vd d2d_l0 = vd_mul(vd_set1(-0.25 * 0.0889), vd_div(inv_hrs, rs));
            const xc_vd ec_lda0 = vd_mul(vd_sub(z0, b1c), inv_dl0);
            const xc_vd inv_dl0_2 = vd_mul(inv_dl0, inv_dl0);
            const xc_vd dec_lda0_drs = vd_mul(b1c, vd_mul(dd_l0, inv_dl0_2));
            const xc_vd d2ec_lda0_drs2 = vd_mul(b1c, vd_mul(
                vd_sub(vd_mul(d2d_l0, d_l0), vd_mul(vd_set1(2.0), vd_mul(dd_l0, dd_l0))),
                vd_mul(inv_dl0_2, inv_dl0)));
            const xc_vd z2v = vd_mul(z, z), z3 = vd_mul(z2v, z), z4 = vd_mul(z2v, z2v);
            const xc_vd z8 = vd_mul(z4, z4), z11 = vd_mul(z8, z3), z12 = vd_mul(z8, z4);
            const xc_vd om_z12 = vd_sub(z1, z12);
            const xc_vd g_c1 = vd_sub(z1, vd_mul(vd_set1(2.363), vd_sub(dx, z1)));
            const xc_vd gc = vd_mul(g_c1, om_z12);
            const xc_vd dgc_dz = vd_sub(vd_mul(vd_mul(vd_set1(-2.363), ddx_dz), om_z12),
                vd_mul(vd_set1(12.0), vd_mul(g_c1, z11)));
            const xc_vd w0 = vd_expm1(vd_mul(vd_sub(z0, ec_lda0), inv_b1c));
            const xc_vd dw0_drs = vd_mul(vd_sub(z0, vd_add(w0, z1)), vd_mul(dec_lda0_drs, inv_b1c));
            const xc_vd ginf_arg = vd_fma(vd_set1(4.0 * 0.12802585262625815), pv, z1);
            const xc_vd ginf = vd_div(z1, vd_sqrt(vd_sqrt(ginf_arg)));
            const xc_vd dginf_dp = vd_div(vd_mul(vd_sub(z0, chi_inf), ginf), ginf_arg);
            const xc_vd om_ginf = vd_sub(z1, ginf);
            const xc_vd h0_arg = vd_mul(w0, om_ginf);
            const xc_vd inv_1h0 = vd_div(z1, vd_add(z1, h0_arg));
            const xc_vd h0 = vd_mul(b1c, vd_log1p(h0_arg));
            const xc_vd dh0_drs = vd_mul(b1c, vd_mul(vd_mul(om_ginf, dw0_drs), inv_1h0));
            const xc_vd dh0_dp = vd_mul(vd_sub(z0, b1c), vd_mul(vd_mul(w0, dginf_dp), inv_1h0));
            const xc_vd ec0_sum = vd_add(ec_lda0, h0);
            const xc_vd ec0 = vd_mul(ec0_sum, gc);
            const xc_vd dec0_drs = vd_mul(vd_add(dec_lda0_drs, dh0_drs), gc);
            const xc_vd dec0_dp = vd_mul(dh0_dp, gc);
            const xc_vd dec0_dz = vd_mul(ec0_sum, dgc_dz);

            /* ec1 (spin-polarized PW92 + r2SCAN) */
            xc_vd e0, d0, d20, e1, d1, d21, sa, dsa, d2sa;
            vd_pw92_branch2(rs, hrs, PW92_PARA, &e0, &d0, &d20);
            vd_pw92_branch2(rs, hrs, PW92_FERRO, &e1, &d1, &d21);
            vd_pw92_branch2(rs, hrs, PW92_STIFF, &sa, &dsa, &d2sa);
            const xc_vd stiff = vd_sub(z0, sa), dstiff = vd_sub(z0, dsa), d2stiff = vd_sub(z0, d2sa);
            const xc_vd fz = vd_mul(vd_sub(vd_fma(plus, cp, vd_mul(minus, cm)), z2), inv_t43);
            const xc_vd dfz = vd_mul(vd_mul(vd_set1(_XC_FOUR_THIRDS), vd_sub(cp, cm)), inv_t43);
            const xc_vd omz4 = vd_sub(z1, z4);
            const xc_vd w_st = vd_mul(vd_mul(fz, omz4), inv_curv);
            const xc_vd dw_st = vd_mul(vd_sub(vd_mul(dfz, omz4), vd_mul(vd_set1(4.0), vd_mul(fz, z3))), inv_curv);
            const xc_vd w_fe = vd_mul(fz, z4);
            const xc_vd dw_fe = vd_fma(vd_set1(4.0), vd_mul(fz, z3), vd_mul(dfz, z4));
            const xc_vd e10 = vd_sub(e1, e0), d10 = vd_sub(d1, d0), d210 = vd_sub(d21, d20);
            const xc_vd ec_l1 = vd_fma(e10, w_fe, vd_fma(stiff, w_st, e0));
            const xc_vd dec_l1_drs = vd_fma(d10, w_fe, vd_fma(dstiff, w_st, d0));
            const xc_vd d2ec_l1_drs2 = vd_fma(d210, w_fe, vd_fma(d2stiff, w_st, d20));
            const xc_vd dec_l1_dz = vd_fma(e10, dw_fe, vd_mul(stiff, dw_st));
            const xc_vd d2ec_l1_drsdz = vd_fma(d10, dw_fe, vd_mul(dstiff, dw_st));

            const xc_vd beta_num = vd_fma(vd_set1(0.1), rs, z1);
            const xc_vd beta_den = vd_fma(vd_set1(0.1778), rs, z1);
            const xc_vd inv_bden = vd_div(z1, beta_den);
            const xc_vd beta = vd_mul(vd_set1(BETA_C), vd_mul(beta_num, inv_bden));
            const xc_vd dbeta_drs = vd_mul(vd_set1(BETA_C),
                vd_mul(vd_sub(vd_mul(vd_set1(0.1), beta_den), vd_mul(vd_set1(0.1778), beta_num)),
                    vd_mul(inv_bden, inv_bden)));
            const xc_vd phi2 = vd_mul(phi, phi), phi3 = vd_mul(phi2, phi);
            const xc_vd dphi3_dz = vd_mul(vd_set1(3.0), vd_mul(phi2, dphi_dz));
            const xc_vd inv_phi = vd_div(z1, phi), inv_phi3 = vd_mul(vd_mul(inv_phi, inv_phi), inv_phi);
            const xc_vd inv_gp3 = vd_mul(inv_gam, inv_phi3);
            const xc_vd w1 = vd_expm1(vd_mul(vd_sub(z0, ec_l1), inv_gp3));
            const xc_vd inv_w1 = vd_div(z1, w1);
            const xc_vd mw1p1 = vd_sub(z0, vd_add(w1, z1));
            const xc_vd dw1_drs = vd_mul(mw1p1, vd_mul(dec_l1_drs, inv_gp3));
            const xc_vd dw1_dz = vd_mul(mw1p1, vd_mul(vd_sub(vd_mul(dec_l1_dz, phi3), vd_mul(ec_l1, dphi3_dz)),
                vd_mul(inv_gp3, inv_phi3)));
            const xc_vd A = vd_mul(beta, vd_mul(inv_gam, inv_w1));
            const xc_vd inv_gw12 = vd_mul(inv_gam, vd_mul(inv_w1, inv_w1));
            const xc_vd dA_drs = vd_mul(vd_sub(vd_mul(dbeta_drs, w1), vd_mul(beta, dw1_drs)), inv_gw12);
            const xc_vd dA_dz = vd_mul(vd_sub(z0, vd_mul(beta, dw1_dz)), inv_gw12);
            const xc_vd inv_rs = vd_div(z1, rs);
            const xc_vd dt2_dp = vd_mul(t2_c, vd_mul(vd_mul(inv_phi, inv_phi), inv_rs));
            const xc_vd t2 = vd_mul(dt2_dp, pv);
            const xc_vd dt2_drs = vd_sub(z0, vd_mul(t2, inv_rs));
            const xc_vd dt2_dz = vd_mul(vd_set1(-2.0), vd_mul(t2, vd_mul(dphi_dz, inv_phi)));
            const xc_vd y = vd_mul(A, t2);
            const xc_vd dy_dp = vd_mul(A, dt2_dp);
            const xc_vd dy_drs = vd_fma(dA_drs, t2, vd_mul(A, dt2_drs));
            const xc_vd dy_dz = vd_fma(dA_dz, t2, vd_mul(A, dt2_dz));

            const xc_vd p2_dp = vd_mul(vd_mul(pv, pv), vd_set1(1.0 / _R2SCAN_DP2_4));
            const xc_vd ep = vd_exp(vd_sub(z0, vd_min(p2_dp, vd_set1(700.0))));
            const xc_vd pep = vd_mul(pv, ep);
            const xc_vd dpep_dp = vd_mul(ep, vd_sub(z1, vd_add(p2_dp, p2_dp)));
            const xc_vd diff_e = vd_sub(ec_l1, vd_mul(ec_lda0, gc));
            const xc_vd ddiff_drs = vd_sub(dec_l1_drs, vd_mul(dec_lda0_drs, gc));
            const xc_vd d2diff_drs2 = vd_sub(d2ec_l1_drs2, vd_mul(d2ec_lda0_drs2, gc));
            const xc_vd ddiff_dz = vd_sub(dec_l1_dz, vd_mul(ec_lda0, dgc_dz));
            const xc_vd d2diff_drsdz = vd_sub(d2ec_l1_drsdz, vd_mul(dec_lda0_drs, dgc_dz));
            const xc_vd num = vd_sub(vd_mul(vd_set1(20.0), vd_mul(rs, ddiff_drs)), vd_mul(vd_set1(45.0 * _R2SCAN_ETA), diff_e));
            const xc_vd dnum_drs = vd_fma(vd_set1(20.0), vd_mul(rs, d2diff_drs2),
                vd_mul(vd_set1(20.0 - 45.0 * _R2SCAN_ETA), ddiff_drs));
            const xc_vd dnum_dz = vd_sub(vd_mul(vd_set1(20.0), vd_mul(rs, d2diff_drsdz)),
                vd_mul(vd_set1(45.0 * _R2SCAN_ETA), ddiff_dz));
            const xc_vd inv_ds = vd_div(z1, ds);
            const xc_vd c_dy = vd_mul(c_dy_base, vd_mul(inv_ds, vd_mul(inv_phi3, inv_w1)));
            const xc_vd dy_c = vd_mul(c_dy, vd_mul(num, pep));
            const xc_vd ddyc_dp = vd_mul(c_dy, vd_mul(num, dpep_dp));
            const xc_vd c_dypep = vd_mul(c_dy, pep);
            const xc_vd ddyc_drs = vd_mul(c_dypep, vd_sub(dnum_drs, vd_mul(num, vd_mul(dw1_drs, inv_w1))));
            const xc_vd ddyc_dz = vd_mul(c_dypep, vd_sub(dnum_dz, vd_mul(num,
                vd_add(vd_add(vd_mul(dds_dz, inv_ds), vd_mul(dphi3_dz, inv_phi3)), vd_mul(dw1_dz, inv_w1)))));

            const xc_vd ym = vd_sub(y, dy_c);
            const xc_vd dym_dp = vd_sub(dy_dp, ddyc_dp);
            const xc_vd dym_drs = vd_sub(dy_drs, ddyc_drs);
            const xc_vd dym_dz = vd_sub(dy_dz, ddyc_dz);
            const xc_vd gy_arg = vd_max(vd_fma(vd_set1(4.0), ym, z1), vd_set1(1.0e-30));
            const xc_vd gy = vd_div(z1, vd_sqrt(vd_sqrt(gy_arg)));
            const xc_vd dgy_dym = vd_div(vd_sub(z0, gy), gy_arg);
            const xc_vd om_gy = vd_sub(z1, gy);
            const xc_vd h1_arg = vd_mul(w1, om_gy);
            const xc_vd inv_1h1 = vd_div(z1, vd_add(z1, h1_arg));
            const xc_vd ln1h1 = vd_log1p(h1_arg);
            const xc_vd gp3 = vd_mul(vgam, phi3);
            const xc_vd gp3_inv = vd_mul(gp3, inv_1h1);
            const xc_vd h1 = vd_mul(gp3, ln1h1);
            const xc_vd dh1_dp = vd_mul(gp3_inv, vd_mul(vd_sub(z0, w1), vd_mul(dgy_dym, dym_dp)));
            const xc_vd dh1_drs = vd_mul(gp3_inv, vd_sub(vd_mul(dw1_drs, om_gy), vd_mul(w1, vd_mul(dgy_dym, dym_drs))));
            const xc_vd dh1_dz = vd_fma(vd_mul(vgam, dphi3_dz), ln1h1,
                vd_mul(gp3_inv, vd_sub(vd_mul(dw1_dz, om_gy), vd_mul(w1, vd_mul(dgy_dym, dym_dz)))));
            const xc_vd ec1 = vd_add(ec_l1, h1);
            const xc_vd dec1_drs = vd_add(dec_l1_drs, dh1_drs);
            const xc_vd dec1_dz = vd_add(dec_l1_dz, dh1_dz);

            xc_vd fc, dfc;
            vd_r2scan_interp(alpha, _R2SCAN_CC, 0.64, 1.5, 0.7, &fc, &dfc);
            const xc_vd ec_diff = vd_sub(ec0, ec1);
            const xc_vd ec_v = vd_fma(fc, ec_diff, ec1);
            const xc_vd dec_dp = vd_fma(fc, vd_sub(dec0_dp, dh1_dp), dh1_dp);
            const xc_vd dec_drs = vd_fma(fc, vd_sub(dec0_drs, dec1_drs), dec1_drs);
            const xc_vd dec_dz = vd_fma(fc, vd_sub(dec0_dz, dec1_dz), dec1_dz);
            const xc_vd dec_da = vd_mul(dfc, ec_diff);

            const xc_vd dec_dn = vd_fma(dec_drs, drs_dn, vd_fma(dec_dp, dp_dn, vd_mul(dec_da, dal_dn)));
            const xc_vd dec_dz_t = vd_fma(dec_da, dal_dz, dec_dz);
            const xc_vd vr_base = vd_fma(tot, dec_dn, ec_v);
            ec = vd_sel(on, ec_v, z0);
            vra_c = vd_sel(on, vd_fma(minus, dec_dz_t, vr_base), z0);
            vrb_c = vd_sel(on, vd_sub(vr_base, vd_mul(plus, dec_dz_t)), z0);
            vs_c = vd_sel(on, vd_mul(tot, vd_fma(dec_dp, inv_pden, vd_mul(dec_da, dal_ds))), z0);
            vt_c = vd_sel(on, vd_mul(tot, vd_mul(dec_da, inv_den)), z0);
        }

        const xc_vd e_tot = vd_fma(vwx, ex_tot, vd_mul(vwc, ec));
        const xc_vd vra_t = vd_fma(vwx, vra_x, vd_mul(vwc, vra_c));
        const xc_vd vrb_t = vd_fma(vwx, vrb_x, vd_mul(vwc, vrb_c));
        const xc_vd vsaa_t = vd_fma(vwx, vsaa_x, vd_mul(vwc, vs_c));
        const xc_vd vsab_t = vd_mul(z2, vd_mul(vwc, vs_c));
        const xc_vd vsbb_t = vd_fma(vwx, vsbb_x, vd_mul(vwc, vs_c));
        const xc_vd vta_t = vd_fma(vwx, vta_x, vd_mul(vwc, vt_c));
        const xc_vd vtb_t = vd_fma(vwx, vtb_x, vd_mul(vwc, vt_c));

        double eo[XC_VLEN], vra_o[XC_VLEN], vrb_o[XC_VLEN], vsaa_o[XC_VLEN], vsab_o[XC_VLEN], vsbb_o[XC_VLEN], vta_o[XC_VLEN], vtb_o[XC_VLEN];
        vd_storeu(eo, e_tot);
        vd_storeu(vra_o, vra_t);
        vd_storeu(vrb_o, vrb_t);
        vd_storeu(vsaa_o, vsaa_t);
        vd_storeu(vsab_o, vsab_t);
        vd_storeu(vsbb_o, vsbb_t);
        vd_storeu(vta_o, vta_t);
        vd_storeu(vtb_o, vtb_t);
        for (int l = 0; l < XC_VLEN; l++) {
            exc[p + l] = eo[l];
            vr[2 * (p + l)] = vra_o[l];
            vr[2 * (p + l) + 1] = vrb_o[l];
            vs[3 * (p + l)] = vsaa_o[l];
            vs[3 * (p + l) + 1] = vsab_o[l];
            vs[3 * (p + l) + 2] = vsbb_o[l];
            vt[2 * (p + l)] = vta_o[l];
            vt[2 * (p + l) + 1] = vtb_o[l];
        }
    }
    if (p < np) {
        double rb[2 * XC_VLEN] = { 0 }, sb[3 * XC_VLEN] = { 0 }, tb[2 * XC_VLEN] = { 0 };
        double eb[XC_VLEN], vrb[2 * XC_VLEN], vsb[3 * XC_VLEN], vtb[2 * XC_VLEN];
        const int64_t rem = np - p;
        memcpy(rb, rho + 2 * p, (size_t)(2 * rem) * sizeof(double));
        memcpy(sb, sigma + 3 * p, (size_t)(3 * rem) * sizeof(double));
        memcpy(tb, tau + 2 * p, (size_t)(2 * rem) * sizeof(double));
        r2scan_xc_spin(k, XC_VLEN, wx, wc, rb, sb, tb, eb, vrb, vsb, vtb);
        memcpy(exc + p, eb, (size_t)rem * sizeof(double));
        memcpy(vr + 2 * p, vrb, (size_t)(2 * rem) * sizeof(double));
        memcpy(vs + 3 * p, vsb, (size_t)(3 * rem) * sizeof(double));
        memcpy(vt + 2 * p, vtb, (size_t)(2 * rem) * sizeof(double));
    }
}

static void wtd_sum(int nk, int64_t na, int64_t np, const double *const *w, const double *const *phi, double *restrict out) {
    for (int64_t i = 0; i < na; i++) {
        double *restrict r = out + i * np;
        for (int k = 0; k < nk; k++) {
            const double *restrict a = w[k], *restrict b = phi[k] + i * np;
            if (k == 0)
                SIMD for (int64_t p = 0; p < np; p++) r[p] = a[p] * b[p];
            else
                SIMD for (int64_t p = 0; p < np; p++) r[p] += a[p] * b[p];
        }
    }
}
/* All terms of one density channel on one block; its density changes go to s->rho (3 natom, nc, CHUNK). */
static void spin_terms_vxc(const nuc_job_t *restrict job, const eval_t *restrict e, nuc_scr_t *restrict s, int64_t spin, const double *phi,
    int64_t na, int64_t np, const double *wts, const double *h0, int64_t own_C, double *mine, double *h_loc) {
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0, mgga = level == 2;
    const int64_t n = job->pass.basis->nao, natom = job->natom, area = na * np, count = 3 * natom;
    const int64_t npt = job->pass.grid->blks[job->pass.grid->nblk];
    const int64_t *fns = e->fns, *atoms = job->atoms;
    double wv[CHUNK] _XC_ALIGN, wg[3][CHUNK] _XC_ALIGN;
    memset(wg, 0, sizeof(wg));
    SIMD for (int64_t p = 0; p < np; p++) wv[p] = wts[p] * h0[p];
    for (int a = 0; gga && a < 3; a++)
        SIMD for (int64_t p = 0; p < np; p++) wg[a][p] = wts[p] * h0[(a + 1) * npt + p];
    const double *val_wts[4] = { wv, wg[0], wg[1], wg[2] };
    const double *val_rows[4] = { phi, phi + area, phi + 2 * area, phi + 3 * area };
    wtd_sum(gga ? 4 : 1, na, np, val_wts, val_rows, s->t);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->loc, na, s->t, np, 0.0, s->dt, np);
    for (int a = 0; a < 3; a++) {
        const double *deriv = phi + (a + 1) * area;
        double *curv = s->curv + a * area;
        if (gga) {
            const double *w[3] = { wg[0], wg[1], wg[2] };
            const double *rows[3] = { phi + (4 + NUC_PAIR[a][0]) * area, phi + (4 + NUC_PAIR[a][1]) * area,
                phi + (4 + NUC_PAIR[a][2]) * area };
            wtd_sum(3, na, np, w, rows, curv);
        } else {
            memset(curv, 0, (size_t)area * sizeof(double));
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, deriv, np, s->t, np, 0.0, s->prod, na);
        if (gga)
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, curv, np, phi, np, 1.0, s->prod, na);
        if (mgga) {
            double wt_t[CHUNK] _XC_ALIGN;
            SIMD for (int64_t p = 0; p < np; p++) wt_t[p] = 0.5 * wts[p] * h0[4 * npt + p];
            for (int k = 0; k < 3; k++) {
                const double *d2 = phi + (4 + NUC_PAIR[a][k]) * area;
                const double *dk = phi + (1 + k) * area;
                for (int64_t i = 0; i < na; i++) {
                    double *restrict r = s->z + i * np;
                    const double *restrict d = d2 + i * np;
                    SIMD for (int64_t p = 0; p < np; p++) r[p] = wt_t[p] * d[p];
                }
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, s->z, np, dk, np, 1.0, s->prod, na);
            }
        }
        if (own_C < 0) {
            scatter_square(fns, na, n, s->prod, mine + job->basis + (spin * 3 + a) * n * n);
        } else {
            double *vc = mine + job->vpots + (spin * count + 3 * own_C + a) * n * n;
            for (int64_t i = 0; i < na; i++) {
                const int64_t A = atoms[fns[i]];
                if (A == own_C) continue;
                double *va = mine + job->vpots + (spin * count + 3 * A + a) * n * n;
                const double *row = s->prod + i * na;
                const int64_t gi = fns[i];
                for (int64_t j = 0; j < na; j++) {
                    const double v = row[j];
                    const int64_t gj = fns[j];
                    va[gi * n + gj] -= v;
                    vc[gi * n + gj] += v;
                }
            }
        }
        double *u = s->u + a * area;
        for (int64_t i = 0; i < na; i++) {
            double *restrict r = u + i * np;
            const double *restrict d = deriv + i * np, *restrict k = curv + i * np;
            SIMD for (int64_t p = 0; p < np; p++) r[p] = wv[p] * d[p] + k[p];
        }
    }
    const gdft_mark hmk = gdft_arena_mark();
    const int use_hf = (own_C >= 0);
    double *h_fix = use_hf ? gdft_take_zeros((size_t)(9 * natom * natom) * sizeof(double)) : NULL;
    double *diag_d = h_loc + job->h_diag;
    for (int pair = 0; pair < 6; pair++)
        for (int64_t i = 0; i < na; i++) {
            if (use_hf && atoms[fns[i]] == own_C) continue;
            const double *restrict p2 = phi + (4 + pair) * area + i * np;
            const double *restrict dt = s->dt + i * np;
            double sum = 0.0;
            for (int64_t p = 0; p < np; p++)
                sum += (double)p2[p] * (double)dt[p];
            const double *restrict c = s->c + i * np;
            for (int k = 0; gga && k < 3; k++) {
                const double *restrict h2 = phi + NUC_THIRD[pair][k] * area + i * np, *restrict w = wg[k];
                double tot = 0.0;
                for (int64_t p = 0; p < np; p++)
                    tot += (double)h2[p] * (double)w[p] * (double)c[p];
                sum += tot;
            }
            if (mgga) {
                for (int k = 0; k < 3; k++) {
                    const double *restrict h2 = phi + NUC_THIRD[pair][k] * area + i * np;
                    const double *restrict dk_i = s->dc + (3 + k) * area + i * np;
                    double tot = 0.0;
                    for (int64_t p = 0; p < np; p++)
                        tot += (double)h2[p] * (0.5 * (double)wts[p] * (double)h0[4 * npt + p]) * (double)dk_i[p];
                    sum += tot;
                }
            }
            if (!use_hf) {
                diag_d[fns[i] * 6 + pair] += sum;
            } else {
                const int64_t A = atoms[fns[i]];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        if (NUC_PAIR[a][b] == pair)
                            h_fix[((A * natom + A) * 3 + a) * 3 + b] += 2.0 * sum;
            }
        }
    double *pair_d = use_hf ? h_fix : h_loc;
    for (int a = 0; a < 3; a++)
        for (int b = a; b < 3; b++) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, phi + (a + 1) * area, np, s->u + b * area, np,
                0.0, s->prod, na);
            if (gga)
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, s->curv + a * area, np,
                    phi + (b + 1) * area, np, 1.0, s->prod, na);
            if (mgga) {
                double wt_t[CHUNK] _XC_ALIGN;
                SIMD for (int64_t p = 0; p < np; p++) wt_t[p] = 0.5 * wts[p] * h0[4 * npt + p];
                for (int k = 0; k < 3; k++) {
                    const double *da = phi + (4 + NUC_PAIR[a][k]) * area;
                    const double *db = phi + (4 + NUC_PAIR[b][k]) * area;
                    for (int64_t i = 0; i < na; i++) {
                        double *restrict r = s->z + i * np;
                        const double *restrict d = da + i * np;
                        SIMD for (int64_t p = 0; p < np; p++) r[p] = wt_t[p] * d[p];
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, s->z, np, db, np, 1.0, s->prod, na);
                }
            }
            for (int64_t i = 0; i < na; i++) {
                const int64_t atom = atoms[fns[i]];
                if (use_hf && atom == own_C) continue;
                const double *restrict m = s->prod + i * na, *restrict d = s->loc + i * na;
                for (int64_t j = 0, end; j < na; j = end) {
                    const int64_t other = atoms[fns[j]];
                    for (end = j + 1; end < na && atoms[fns[end]] == other; end++) {
                    }
                    if (use_hf && other == own_C) continue;
                    double dot = 0.0;
                    for (int64_t k = j; k < end; k++)
                        dot += (double)d[k] * (double)m[k];
                    const double term = 2.0 * dot;
                    pair_d[((atom * natom + other) * 3 + a) * 3 + b] += term;
                    if (a != b)
                        pair_d[((other * natom + atom) * 3 + b) * 3 + a] += term;
                }
            }
        }
    if (use_hf && h_fix) {
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double sum_cc = 0.0;
                for (int64_t A = 0; A < natom; A++) {
                    if (A == own_C) continue;
                    double sum_ac = 0.0, sum_ca = 0.0;
                    for (int64_t B = 0; B < natom; B++) {
                        if (B == own_C) continue;
                        const double v = h_fix[((A * natom + B) * 3 + a) * 3 + b];
                        h_loc[((A * natom + B) * 3 + a) * 3 + b] += v;
                        sum_ac += v;
                        sum_ca += h_fix[((B * natom + A) * 3 + a) * 3 + b];
                    }
                    h_loc[((A * natom + own_C) * 3 + a) * 3 + b] -= sum_ac;
                    h_loc[((own_C * natom + A) * 3 + a) * 3 + b] -= sum_ca;
                    sum_cc += sum_ac;
                }
                h_loc[((own_C * natom + own_C) * 3 + a) * 3 + b] += sum_cc;
            }
    }
    gdft_arena_free(hmk);
}

static void spin_terms(const nuc_job_t *restrict job, const eval_t *restrict e, nuc_scr_t *restrict s, int64_t spin, const double *phi,
    int64_t na, int64_t np, int64_t h0_off, const double *wts, const double *h0, double *mine, double *h_loc) {
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0, mgga = level == 2;
    const int64_t n = job->pass.basis->nao, natom = job->natom, area = na * np;
    const int64_t *fns = e->fns, *atoms = job->atoms;
    xc_gather(job->pass.dens + spin * n * n, n, fns, na, s->loc);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->loc, na, phi, np, 0.0, s->c, np);
    if (mgga)
        for (int k = 0; k < 3; k++)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->loc, na, phi + (1 + k) * area, np, 0.0,
                s->dc + (3 + k) * area, np);
    for (int a = 0; a < 3; a++) {
        const double *deriv = phi + (a + 1) * area;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, s->loc, na, deriv, np, 0.0,
            s->dc + a * area, np);
    }
    if (job->own && natom > 1) {
        const int64_t *own_b = job->own + h0_off;
        int64_t owners[CHUNK];
        int nown = 0;
        for (int64_t p = 0; p < np; p++) {
            const int64_t C = own_b[p];
            int found = 0;
            for (int k = 0; k < nown; k++)
                if (owners[k] == C) { found = 1; break; }
            if (!found) owners[nown++] = C;
        }
        double wts_c[CHUNK] _XC_ALIGN;
        for (int oi = 0; oi < nown; oi++) {
            const int64_t C = owners[oi];
            for (int64_t p = 0; p < np; p++)
                wts_c[p] = (own_b[p] == C) ? wts[p] : 0.0;
            spin_terms_vxc(job, e, s, spin, phi, na, np, wts_c, h0, C, mine, h_loc);
        }
    } else {
        spin_terms_vxc(job, e, s, spin, phi, na, np, wts, h0, -1, mine, h_loc);
    }
    /* density changes of every nuclear coordinate */
    const int nc = mgga ? 5 : (gga ? 4 : 1);
    double *rho = s->rho + spin * 3 * natom * nc * CHUNK;
    memset(rho, 0, (size_t)(3 * natom * nc * CHUNK) * sizeof(double));
    for (int a = 0; a < 3; a++)
        for (int64_t i = 0; i < na; i++) {
            double *restrict out = rho + (atoms[fns[i]] * 3 + a) * nc * CHUNK;
            const double *restrict d = phi + (a + 1) * area + i * np, *restrict c = s->c + i * np;
            SIMD for (int64_t p = 0; p < np; p++) out[p] -= 2.0 * d[p] * c[p];
            for (int b = 0; gga && b < 3; b++) {
                double *restrict grad = out + (b + 1) * CHUNK;
                const double *restrict h1 = phi + (4 + NUC_PAIR[a][b]) * area + i * np;
                const double *restrict ctr = s->dc + b * area + i * np;
                SIMD for (int64_t p = 0; p < np; p++)
                    grad[p]
                    -= 2.0 * (h1[p] * c[p] + d[p] * ctr[p]);
            }
            if (mgga) {
                double *restrict dtau = out + 4 * CHUNK;
                for (int k = 0; k < 3; k++) {
                    const double *restrict h1 = phi + (4 + NUC_PAIR[a][k]) * area + i * np;
                    const double *restrict dk_i = s->dc + (3 + k) * area + i * np;
                    SIMD for (int64_t p = 0; p < np; p++) dtau[p] -= h1[p] * dk_i[p];
                }
            }
        }
    if (job->own && natom > 1) {
        const int64_t *own_b = job->own + h0_off;
        for (int64_t p = 0; p < np; p++) {
            const int64_t C = own_b[p];
            for (int a = 0; a < 3; a++)
                for (int c = 0; c < nc; c++) {
                    double sum = 0.0;
                    for (int64_t D = 0; D < natom; D++)
                        if (D != C)
                            sum += rho[(D * 3 + a) * nc * CHUNK + c * CHUNK + p];
                    rho[(C * 3 + a) * nc * CHUNK + c * CHUNK + p] = -sum;
                }
        }
    }
}

void gdft_xc_map(int64_t dim, int64_t np, const double *restrict map, int64_t mstride, const double *const *in,
    double *const *out) {
    for (int64_t u = 0; u < dim; u++) {
        double *restrict y = out[u];
        memset(y, 0, (size_t)np * sizeof(double));
        for (int64_t v = 0; v < dim; v++) {
            const double *restrict x = in[v], *restrict slab = map + (u * dim + v) * mstride;
            SIMD for (int64_t p = 0; p < np; p++) y[p] += slab[p] * x[p];
        }
    }
}

/* The potential responses of one block: apply the pointwise map to the density changes, add the response Hessian, and
 * accumulate M_x (the potential derivative is M_x + M_x^T) for every coordinate with a change on this block. */
static void respond(const nuc_job_t *restrict job, const eval_t *restrict e, nuc_scr_t *restrict s, const double *phi, int64_t na,
    int64_t np, const double *map, int64_t mstride, const double *wts, double *mine, double *h_loc) {
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, nc = level == 2 ? 5 : (level ? 4 : 1);
    const int64_t n = job->pass.basis->nao, nspin = job->nspin, count = 3 * job->natom, area = na * np;
    const int64_t dim = nspin * nc, stride = nc * CHUNK;
    const double scl = nspin == 1 ? 0.5 : 1.0;
    double *ksub = fscr(3, dim * dim * np);
    if (!ksub)
        return;
    double ksum = 0.0;
    for (int64_t u = 0; u < dim; u++) {
        for (int64_t v = 0; v < dim; v++) {
            const double *restrict src = map + (u * dim + v) * mstride;
            double *restrict dst = ksub + (u * dim + v) * np;
            for (int64_t p = 0; p < np; p++) {
                const double val = scl * wts[p] * src[p];
                dst[p] = val;
                ksum += fabs(val);
            }
        }
    }
    if (ksum == 0.0)
        return;
    for (int64_t x = 0; x < count; x++) {
        for (int64_t u = 0; u < dim; u++) {
            const int64_t u_at = ((u / nc) * count + x) * stride + (u % nc) * CHUNK;
            double *restrict y = s->vpot + u_at;
            const double *restrict k0 = ksub + (u * dim) * np;
            const double *restrict x0 = s->rho + x * stride;
            SIMD for (int64_t p = 0; p < np; p++) y[p] = k0[p] * x0[p];
            for (int64_t v = 1; v < dim; v++) {
                const int64_t v_at = ((v / nc) * count + x) * stride + (v % nc) * CHUNK;
                const double *restrict kv = ksub + (u * dim + v) * np;
                const double *restrict xv = s->rho + v_at;
                SIMD for (int64_t p = 0; p < np; p++) y[p] += kv[p] * xv[p];
            }
        }
    }
    double *resp_d = h_loc + job->h_resp;
    for (int64_t spin = 0; spin < nspin; spin++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, count, count, stride, 1.0, s->vpot + spin * count * stride, stride,
            s->rho + spin * count * stride, stride, 0.0, s->resp_blk, count);
        for (int64_t e_i = 0; e_i < count * count; e_i++)
            resp_d[e_i] += (double)s->resp_blk[e_i];
    }
    for (int64_t spin = 0; spin < nspin; spin++)
        for (int64_t x = 0; x < count; x++) {
            const double *vpot = s->vpot + (spin * count + x) * stride;
            double half[CHUNK] _XC_ALIGN;
            int nonzero = 0;
            for (int k = 0; k < nc; k++)
                for (int64_t p = 0; p < np; p++)
                    nonzero |= vpot[k * CHUNK + p] != 0.0;
            if (!nonzero)
                continue;
            SIMD for (int64_t p = 0; p < np; p++) half[p] = 0.5 * vpot[p];
            const double *w[4] = { half, vpot + CHUNK, vpot + 2 * CHUNK, vpot + 3 * CHUNK };
            const double *rows[4] = { phi, phi + area, phi + 2 * area, phi + 3 * area };
            wtd_sum(nc < 4 ? nc : 4, na, np, w, rows, s->z);
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, s->z, np, phi, np, 0.0, s->prod, na);
            if (level == 2) {
                const double *vt = vpot + 4 * CHUNK;
                for (int k = 0; k < 3; k++) {
                    const double *dk = phi + (1 + k) * area;
                    for (int64_t i = 0; i < na; i++) {
                        double *restrict r = s->z + i * np;
                        const double *restrict d = dk + i * np;
                        SIMD for (int64_t p = 0; p < np; p++) r[p] = 0.25 * vt[p] * d[p];
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, s->z, np, dk, np, 1.0, s->prod, na);
                }
            }
            scatter_square(e->fns, na, n, s->prod, mine + job->vpots + (spin * count + x) * n * n);
        }
}

static void nuc_wrk(void *ctx, int thr) {
    nuc_job_t *job = ctx;
    const gdft_xcgrid *grid = job->pass.grid;
    const int gga = job->pass.level, order = gga ? 3 : 2, nc = gga == 2 ? 5 : (gga ? 4 : 1);
    const int64_t n = job->pass.basis->nao, nspin = job->nspin, count = 3 * job->natom;
    const int64_t npt = grid->blks[grid->nblk];
    double *mine = job->pass.parts + (size_t)thr * job->pass.stride;
    double *h_loc = job->h_parts + (size_t)thr * job->h_stride;
    memset(mine, 0, (size_t)job->pass.stride * sizeof(double));
    memset(h_loc, 0, (size_t)job->h_stride * sizeof(double));
    eval_t e;
    nuc_scr_t s;
    double *base = fscr(0, 2 * n * n + 16 * n * CHUNK + 2 * nspin * count * nc * CHUNK + count * count);
    if (!eval_scr(&e, job->pass.basis, order) || !base) {
        job->pass.failed = 1;
        return;
    }
    s.loc = base, s.prod = s.loc + n * n, s.c = s.prod + n * n, s.t = s.c + n * CHUNK;
    s.dt = s.t + n * CHUNK, s.curv = s.dt + n * CHUNK, s.u = s.curv + 3 * n * CHUNK;
    s.dc = s.u + 3 * n * CHUNK, s.z = s.dc + 6 * n * CHUNK;
    s.rho = s.z + n * CHUNK, s.vpot = s.rho + nspin * count * nc * CHUNK;
    s.resp_blk = s.vpot + nspin * count * nc * CHUNK;
    FOR_EACH_STRIPED(blk, grid->nblk, thr, job->pass.thrs) {
        int64_t na, np;
        const double *phi = blk_bas(job->pass.basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        const double *wts = grid->wts + h0;
        for (int64_t spin = 0; spin < nspin; spin++)
            spin_terms(job, &e, &s, spin, phi, na, np, h0, wts, job->h0 + spin * nc * npt + h0, mine, h_loc);
        respond(job, &e, &s, phi, na, np, job->map + h0, npt, wts, mine, h_loc);
    }
}

/* Assemble the Hessian (natom, natom, 3, 3) and the potential derivatives (nspin, 3 natom, n, n) from the sums. */
static void finish(const nuc_job_t *restrict job, const double *tot, int nthreads, double *hess, double *vpot) {
    (void)nthreads;
    const int64_t n = job->pass.basis->nao, natom = job->natom, nspin = job->nspin, count = 3 * natom;
    const gdft_mark fmark = gdft_arena_mark();
    /* Double-precision reduction of pair + resp + 2*diag before casting cancelled O(1) Hessian to float. */
    double *h_acc = gdft_take_zeros((size_t)(9 * natom * natom) * sizeof(double));
    const int nth = job->pass.thrs > 0 ? job->pass.thrs : 1;
    for (int t = 0; t < nth; t++) {
        const double *h_loc = job->h_parts + (size_t)t * job->h_stride;
        const double *pair_d = h_loc, *resp_d = h_loc + job->h_resp, *diag_d = h_loc + job->h_diag;
        for (int64_t A = 0; A < natom; A++)
            for (int64_t B = 0; B < natom; B++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        h_acc[((A * natom + B) * 3 + a) * 3 + b] += pair_d[((A * natom + B) * 3 + a) * 3 + b]
                            + resp_d[(3 * A + a) * count + 3 * B + b];
        for (int64_t mu = 0; mu < n; mu++) {
            const int64_t A = job->atoms[mu];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    h_acc[((A * natom + A) * 3 + a) * 3 + b] += 2.0 * diag_d[mu * 6 + NUC_PAIR[a][b]];
        }
    }
    if (natom > 1) {
        /* Komornicki-Fitzgerald exact translational invariance: symmetrize off-diagonal blocks
         * and set diagonal blocks H_AA = -sum_{B!=A} H_AB (eliminates nuclear-cusp grid noise). */
        for (int64_t A = 0; A < natom; A++)
            for (int64_t B = A + 1; B < natom; B++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        const int64_t iab = ((A * natom + B) * 3 + a) * 3 + b;
                        const int64_t iba = ((B * natom + A) * 3 + b) * 3 + a;
                        const double v = 0.5 * (h_acc[iab] + h_acc[iba]);
                        h_acc[iab] = v;
                        h_acc[iba] = v;
                    }

    } else if (natom == 1) {
        for (int e = 0; e < 9; e++)
            h_acc[e] = 0.0;
    }
    for (int64_t e = 0; e < 9 * natom * natom; e++)
        hess[e] = (double)h_acc[e];
    gdft_arena_free(fmark);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("xc");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t spin = 0; spin < nspin; spin++)
            for (int64_t x = 0; x < count; x++) {
                const double *m = tot + job->vpots + (spin * count + x) * n * n;
                const double *basis = tot + job->basis + (spin * 3 + x % 3) * n * n;
                double *out = vpot + (spin * count + x) * n * n;
                const int64_t atom = x / 3;
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++) {
                        double value = m[i * n + j] + m[j * n + i];
                        if (job->atoms[i] == atom)
                            value -= basis[i * n + j];
                        if (job->atoms[j] == atom)
                            value -= basis[j * n + i];
                        out[i * n + j] = value;
                    }
            }
    }
}

/* Floats of one worker's private sums, which bounds the worker count a memory budget allows. */
int64_t gdft_xc_nsz(int64_t n, int64_t natom, int64_t nspin) {
    return nspin * 3 * natom * n * n + nspin * 3 * n * n + 9 * natom * natom + 6 * n + 9 * natom * natom;
}

/* first: (nspin, nc, npoint) dF/drho and dF/dgrad per spin; map: (nspin * nc, nspin * nc, npoint) second-derivative
 * map of density changes (closed shell: alpha changes to alpha potentials). hessian: (natom, natom, 3, 3);
 * potentials: (nspin, 3 natom, n, n). */
int gdft_xc_nuc_mov(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nspin, int gga, int64_t natom,
    const int64_t *restrict atoms, const int64_t *restrict own, const double *dens, const double *h0, const double *map, int nthreads,
    double *hess, double *vpot) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("natom", natom);
    const int64_t n = basis->nao, size = gdft_xc_nsz(n, natom, nspin);
    nuc_job_t job = { .pass = { .basis = basis, .grid = grid, .blas = blas, .level = gga, .dens = dens },
        .natom = natom,
        .nspin = nspin,
        .atoms = atoms,
        .own = own,
        .h0 = h0,
        .map = map };
    job.vpots = 0;
    job.basis = nspin * 3 * natom * n * n;
    job.pair = job.basis + nspin * 3 * n * n;
    job.diag = job.pair + 9 * natom * natom;
    job.resp = job.diag + 6 * n;
    double *parts = fscr(1, nthreads * size);
    double *tot = fscr(2, size);
    if (!parts || !tot)
        return 1;
    const size_t h_resp = (size_t)(9 * natom * natom);
    const size_t h_diag = h_resp + (size_t)(9 * natom * natom);
    const size_t h_stride = ((h_diag + (size_t)(6 * n)) + 7u) & ~(size_t)7u;
    const gdft_mark hmark = gdft_arena_mark();
    double *h_parts = gdft_take((size_t)(nthreads > 0 ? nthreads : 1) * h_stride * sizeof(double));
    if (!h_parts) {
        gdft_arena_free(hmark);
        return 1;
    }
    job.pass.parts = parts;
    job.pass.stride = size;
    job.h_parts = h_parts;
    job.h_stride = h_stride;
    job.h_resp = h_resp;
    job.h_diag = h_diag;
    run_pass(&job.pass, nthreads, nuc_wrk);
    if (job.pass.failed) {
        gdft_arena_free(hmark);
        return 1;
    }
    freduce(tot, parts, size, nthreads);
    finish(&job, tot, nthreads, hess, vpot);
    gdft_arena_free(hmark);
    return 0;
}

int gdft_xc_nuc(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nspin, int gga, int64_t natom,
    const int64_t *restrict atoms, const double *dens, const double *h0, const double *map, int nthreads,
    double *hess, double *vpot) {
    return gdft_xc_nuc_mov(basis, grid, blas, nspin, gga, natom, atoms, NULL, dens, h0, map, nthreads, hess, vpot);
}

/* Run one grid pass with single-threaded BLAS inside each worker. */

void run_pass(pass_t *job, int nthreads, wrk_fn wrk) {
    const gdft_blas *blas = job->blas;
    job->thrs = nthreads;
    int threads = 0;
    if (blas->get_threads)
        threads = blas->get_threads();
    if (blas->set_threads)
        blas->set_threads(1);
    parallel_run(nthreads, wrk, job);
    if (blas->set_threads && threads > 0)
        blas->set_threads(threads);
}

/* XC potential matrices: from a functional at given densities, or from pointwise fields. */

/* Build weighted basis contraction z = (v0/2) phi + vg . grad(phi) for one spin channel. */
static void vpot_z_scan(const double *phi, int64_t na, int64_t np, int level, const wtd_t *restrict w,
    double *restrict z, double *restrict pmax, double *restrict zmax) {
    double hv0[CHUNK] _XC_ALIGN;
    SIMD for (int64_t p = 0; p < np; p++) hv0[p] = 0.5 * w->v0[p];
    if (level) {
        const double *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
        const int64_t cs = na * np;
        int64_t i = 0;
        for (; i + 2 <= na; i += 2) {
            double *restrict zr0 = z + i * np, *restrict zr1 = zr0 + np;
            const double *restrict v0 = phi + i * np, *restrict v1 = v0 + np;
            const double *restrict gx0 = v0 + cs, *restrict gx1 = v1 + cs;
            const double *restrict gy0 = gx0 + cs, *restrict gy1 = gx1 + cs;
            const double *restrict gz0 = gy0 + cs, *restrict gz1 = gy1 + cs;
            double pm0 = 0.0, zm0 = 0.0, pm1 = 0.0, zm1 = 0.0;
            int64_t p = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
            float64x2_t vpm0 = vdupq_n_f64(0.0), vzm0 = vdupq_n_f64(0.0);
            float64x2_t vpm1 = vdupq_n_f64(0.0), vzm1 = vdupq_n_f64(0.0);
            for (; p + 2 <= np; p += 2) {
                const float64x2_t h = vld1q_f64(hv0 + p), x = vld1q_f64(wx + p);
                const float64x2_t y = vld1q_f64(wy + p), g = vld1q_f64(wz + p);
                const float64x2_t vp0 = vld1q_f64(v0 + p), vp1 = vld1q_f64(v1 + p);
                float64x2_t zv0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(h, vp0), x, vld1q_f64(gx0 + p)), y, vld1q_f64(gy0 + p)), g, vld1q_f64(gz0 + p));
                float64x2_t zv1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(h, vp1), x, vld1q_f64(gx1 + p)), y, vld1q_f64(gy1 + p)), g, vld1q_f64(gz1 + p));
                vst1q_f64(zr0 + p, zv0);
                vst1q_f64(zr1 + p, zv1);
                vpm0 = vmaxq_f64(vpm0, vabsq_f64(vp0));
                vzm0 = vmaxq_f64(vzm0, vabsq_f64(zv0));
                vpm1 = vmaxq_f64(vpm1, vabsq_f64(vp1));
                vzm1 = vmaxq_f64(vzm1, vabsq_f64(zv1));
            }
            pm0 = fmax(vgetq_lane_f64(vpm0, 0), vgetq_lane_f64(vpm0, 1));
            zm0 = fmax(vgetq_lane_f64(vzm0, 0), vgetq_lane_f64(vzm0, 1));
            pm1 = fmax(vgetq_lane_f64(vpm1, 0), vgetq_lane_f64(vpm1, 1));
            zm1 = fmax(vgetq_lane_f64(vzm1, 0), vgetq_lane_f64(vzm1, 1));
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d amask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
            __m256d vpm0 = _mm256_setzero_pd(), vzm0 = _mm256_setzero_pd();
            __m256d vpm1 = _mm256_setzero_pd(), vzm1 = _mm256_setzero_pd();
            for (; p + 4 <= np; p += 4) {
                const __m256d h = _mm256_loadu_pd(hv0 + p), x = _mm256_loadu_pd(wx + p);
                const __m256d y = _mm256_loadu_pd(wy + p), g = _mm256_loadu_pd(wz + p);
                const __m256d vp0 = _mm256_loadu_pd(v0 + p), vp1 = _mm256_loadu_pd(v1 + p);
                __m256d zv0 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz0 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy0 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx0 + p), _mm256_mul_pd(h, vp0))));
                __m256d zv1 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz1 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy1 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx1 + p), _mm256_mul_pd(h, vp1))));
                _mm256_storeu_pd(zr0 + p, zv0);
                _mm256_storeu_pd(zr1 + p, zv1);
                vpm0 = _mm256_max_pd(vpm0, _mm256_and_pd(vp0, amask));
                vzm0 = _mm256_max_pd(vzm0, _mm256_and_pd(zv0, amask));
                vpm1 = _mm256_max_pd(vpm1, _mm256_and_pd(vp1, amask));
                vzm1 = _mm256_max_pd(vzm1, _mm256_and_pd(zv1, amask));
            }
            double tp[4], tz[4];
            _mm256_storeu_pd(tp, vpm0); _mm256_storeu_pd(tz, vzm0);
            pm0 = fmax(fmax(tp[0], tp[1]), fmax(tp[2], tp[3]));
            zm0 = fmax(fmax(tz[0], tz[1]), fmax(tz[2], tz[3]));
            _mm256_storeu_pd(tp, vpm1); _mm256_storeu_pd(tz, vzm1);
            pm1 = fmax(fmax(tp[0], tp[1]), fmax(tp[2], tp[3]));
            zm1 = fmax(fmax(tz[0], tz[1]), fmax(tz[2], tz[3]));
#endif
            for (; p < np; p++) {
                const double hp = hv0[p], xp = wx[p], yp = wy[p], zp = wz[p];
                const double a0 = v0[p], a1 = v1[p];
                const double r0 = hp * a0 + xp * gx0[p] + yp * gy0[p] + zp * gz0[p];
                const double r1 = hp * a1 + xp * gx1[p] + yp * gy1[p] + zp * gz1[p];
                zr0[p] = r0; zr1[p] = r1;
                if (fabs(a0) > pm0) pm0 = fabs(a0);
                if (fabs(r0) > zm0) zm0 = fabs(r0);
                if (fabs(a1) > pm1) pm1 = fabs(a1);
                if (fabs(r1) > zm1) zm1 = fabs(r1);
            }
            pmax[i] = pm0; zmax[i] = zm0;
            pmax[i + 1] = pm1; zmax[i + 1] = zm1;
        }
        for (; i < na; i++) {
            double *restrict zr = z + i * np;
            const double *restrict v = phi + i * np;
            const double *restrict gx = v + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
            double pm = 0.0, zm = 0.0;
            for (int64_t p = 0; p < np; p++) {
                const double vp = v[p];
                const double zv = hv0[p] * vp + wx[p] * gx[p] + wy[p] * gy[p] + wz[p] * gz[p];
                zr[p] = zv;
                if (fabs(vp) > pm) pm = fabs(vp);
                if (fabs(zv) > zm) zm = fabs(zv);
            }
            pmax[i] = pm;
            zmax[i] = zm;
        }
    } else {
        for (int64_t i = 0; i < na; i++) {
            double *restrict zr = z + i * np;
            const double *restrict v = phi + i * np;
            double pm = 0.0, zm = 0.0;
            for (int64_t p = 0; p < np; p++) {
                const double vp = v[p], zv = hv0[p] * vp;
                zr[p] = zv;
                if (fabs(vp) > pm) pm = fabs(vp);
                if (fabs(zv) > zm) zm = fabs(zv);
            }
            pmax[i] = pm;
            zmax[i] = zm;
        }
    }
}

static void vpot_z_scan_mgga(const double *phi, int64_t na, int64_t np, const wtd_t *restrict w,
    double *restrict z, double *restrict pmax, double *restrict zmax, double *restrict gmax) {
    double hv0[CHUNK] _XC_ALIGN;
    SIMD for (int64_t p = 0; p < np; p++) hv0[p] = 0.5 * w->v0[p];
    const double *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
    const int64_t cs = na * np;
    for (int64_t i = 0; i < na; i++) {
        double *restrict zr = z + i * np;
        const double *restrict v = phi + i * np;
        const double *restrict gx = v + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
        double pm = 0.0, zm = 0.0, gm = 0.0;
        int64_t p = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
        float64x2_t vpm = vdupq_n_f64(0.0), vzm = vdupq_n_f64(0.0), vgm = vdupq_n_f64(0.0);
        for (; p + 2 <= np; p += 2) {
            const float64x2_t vp = vld1q_f64(v + p);
            const float64x2_t gxv = vld1q_f64(gx + p), gyv = vld1q_f64(gy + p), gzv = vld1q_f64(gz + p);
            float64x2_t zv = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(hv0 + p), vp), vld1q_f64(wx + p), gxv), vld1q_f64(wy + p), gyv), vld1q_f64(wz + p), gzv);
            vst1q_f64(zr + p, zv);
            vpm = vmaxq_f64(vpm, vabsq_f64(vp));
            vzm = vmaxq_f64(vzm, vabsq_f64(zv));
            vgm = vmaxq_f64(vgm, vmaxq_f64(vabsq_f64(gxv), vmaxq_f64(vabsq_f64(gyv), vabsq_f64(gzv))));
        }
        pm = fmax(vgetq_lane_f64(vpm, 0), vgetq_lane_f64(vpm, 1));
        zm = fmax(vgetq_lane_f64(vzm, 0), vgetq_lane_f64(vzm, 1));
        gm = fmax(vgetq_lane_f64(vgm, 0), vgetq_lane_f64(vgm, 1));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256d amask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
        __m256d vpm = _mm256_setzero_pd(), vzm = _mm256_setzero_pd(), vgm = _mm256_setzero_pd();
        for (; p + 4 <= np; p += 4) {
            const __m256d vp = _mm256_loadu_pd(v + p);
            const __m256d gxv = _mm256_loadu_pd(gx + p), gyv = _mm256_loadu_pd(gy + p), gzv = _mm256_loadu_pd(gz + p);
            __m256d zv = _mm256_fmadd_pd(_mm256_loadu_pd(wz + p), gzv, _mm256_fmadd_pd(_mm256_loadu_pd(wy + p), gyv, _mm256_fmadd_pd(_mm256_loadu_pd(wx + p), gxv, _mm256_mul_pd(_mm256_loadu_pd(hv0 + p), vp))));
            _mm256_storeu_pd(zr + p, zv);
            vpm = _mm256_max_pd(vpm, _mm256_and_pd(vp, amask));
            vzm = _mm256_max_pd(vzm, _mm256_and_pd(zv, amask));
            vgm = _mm256_max_pd(vgm, _mm256_max_pd(_mm256_and_pd(gxv, amask), _mm256_max_pd(_mm256_and_pd(gyv, amask), _mm256_and_pd(gzv, amask))));
        }
        double tp[4], tz[4], tg[4];
        _mm256_storeu_pd(tp, vpm); _mm256_storeu_pd(tz, vzm); _mm256_storeu_pd(tg, vgm);
        pm = fmax(fmax(tp[0], tp[1]), fmax(tp[2], tp[3]));
        zm = fmax(fmax(tz[0], tz[1]), fmax(tz[2], tz[3]));
        gm = fmax(fmax(tg[0], tg[1]), fmax(tg[2], tg[3]));
#endif
        for (; p < np; p++) {
            const double vp = v[p], gxp = gx[p], gyp = gy[p], gzp = gz[p];
            const double zv = hv0[p] * vp + wx[p] * gxp + wy[p] * gyp + wz[p] * gzp;
            zr[p] = zv;
            if (fabs(vp) > pm) pm = fabs(vp);
            if (fabs(zv) > zm) zm = fabs(zv);
            const double ag = fmax(fabs(gxp), fmax(fabs(gyp), fabs(gzp)));
            if (ag > gm) gm = ag;
        }
        pmax[i] = pm;
        zmax[i] = zm;
        gmax[i] = gm;
    }
}

static void vpot_z_pair_scan(const double *phi, int64_t na, int64_t np, int level,
    const wtd_t *restrict w0, const wtd_t *restrict w1, double *restrict z0, double *restrict z1,
    double *restrict pmax, double *restrict zmax) {
    double h0[CHUNK] _XC_ALIGN, h1[CHUNK] _XC_ALIGN;
    SIMD for (int64_t p = 0; p < np; p++) {
        h0[p] = 0.5 * w0->v0[p];
        h1[p] = 0.5 * w1->v0[p];
    }
    if (level) {
        const double *restrict x0 = w0->vg[0], *restrict y0 = w0->vg[1], *restrict g0 = w0->vg[2];
        const double *restrict x1 = w1->vg[0], *restrict y1 = w1->vg[1], *restrict g1 = w1->vg[2];
        const int64_t cs = na * np;
        for (int64_t i = 0; i < na; i++) {
            double *restrict o0 = z0 + i * np, *restrict o1 = z1 + i * np;
            const double *restrict v = phi + i * np;
            const double *restrict gx = v + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
            double pm = 0.0, zm = 0.0;
            int64_t p = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
            float64x2_t vpm = vdupq_n_f64(0.0), vzm = vdupq_n_f64(0.0);
            for (; p + 2 <= np; p += 2) {
                const float64x2_t vp = vld1q_f64(v + p);
                const float64x2_t gxp = vld1q_f64(gx + p), gyp = vld1q_f64(gy + p), gzp = vld1q_f64(gz + p);
                float64x2_t a0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(h0 + p), vp), vld1q_f64(x0 + p), gxp), vld1q_f64(y0 + p), gyp), vld1q_f64(g0 + p), gzp);
                float64x2_t a1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vld1q_f64(h1 + p), vp), vld1q_f64(x1 + p), gxp), vld1q_f64(y1 + p), gyp), vld1q_f64(g1 + p), gzp);
                vst1q_f64(o0 + p, a0);
                vst1q_f64(o1 + p, a1);
                vpm = vmaxq_f64(vpm, vabsq_f64(vp));
                vzm = vmaxq_f64(vzm, vmaxq_f64(vabsq_f64(a0), vabsq_f64(a1)));
            }
            pm = fmax(vgetq_lane_f64(vpm, 0), vgetq_lane_f64(vpm, 1));
            zm = fmax(vgetq_lane_f64(vzm, 0), vgetq_lane_f64(vzm, 1));
#elif defined(__AVX2__) && defined(__FMA__)
            const __m256d amask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
            __m256d vpm = _mm256_setzero_pd(), vzm = _mm256_setzero_pd();
            for (; p + 4 <= np; p += 4) {
                const __m256d vp = _mm256_loadu_pd(v + p);
                const __m256d gxp = _mm256_loadu_pd(gx + p), gyp = _mm256_loadu_pd(gy + p), gzp = _mm256_loadu_pd(gz + p);
                __m256d a0 = _mm256_fmadd_pd(_mm256_loadu_pd(g0 + p), gzp, _mm256_fmadd_pd(_mm256_loadu_pd(y0 + p), gyp, _mm256_fmadd_pd(_mm256_loadu_pd(x0 + p), gxp, _mm256_mul_pd(_mm256_loadu_pd(h0 + p), vp))));
                __m256d a1 = _mm256_fmadd_pd(_mm256_loadu_pd(g1 + p), gzp, _mm256_fmadd_pd(_mm256_loadu_pd(y1 + p), gyp, _mm256_fmadd_pd(_mm256_loadu_pd(x1 + p), gxp, _mm256_mul_pd(_mm256_loadu_pd(h1 + p), vp))));
                _mm256_storeu_pd(o0 + p, a0);
                _mm256_storeu_pd(o1 + p, a1);
                vpm = _mm256_max_pd(vpm, _mm256_and_pd(vp, amask));
                vzm = _mm256_max_pd(vzm, _mm256_max_pd(_mm256_and_pd(a0, amask), _mm256_and_pd(a1, amask)));
            }
            double tp[4], tz[4];
            _mm256_storeu_pd(tp, vpm);
            _mm256_storeu_pd(tz, vzm);
            pm = fmax(fmax(tp[0], tp[1]), fmax(tp[2], tp[3]));
            zm = fmax(fmax(tz[0], tz[1]), fmax(tz[2], tz[3]));
#endif
            for (; p < np; p++) {
                const double vp = v[p], gxp = gx[p], gyp = gy[p], gzp = gz[p];
                const double a0 = h0[p] * vp + x0[p] * gxp + y0[p] * gyp + g0[p] * gzp;
                const double a1 = h1[p] * vp + x1[p] * gxp + y1[p] * gyp + g1[p] * gzp;
                o0[p] = a0;
                o1[p] = a1;
                const double ap = fabs(vp), az = fmax(fabs(a0), fabs(a1));
                if (ap > pm) pm = ap;
                if (az > zm) zm = az;
            }
            pmax[i] = pm;
            zmax[i] = zm;
        }
    } else {
        for (int64_t i = 0; i < na; i++) {
            double *restrict o0 = z0 + i * np, *restrict o1 = z1 + i * np;
            const double *restrict v = phi + i * np;
            double pm = 0.0, zm = 0.0;
            for (int64_t p = 0; p < np; p++) {
                const double vp = v[p], a0 = h0[p] * vp, a1 = h1[p] * vp;
                o0[p] = a0;
                o1[p] = a1;
                const double ap = fabs(vp), az = fmax(fabs(a0), fabs(a1));
                if (ap > pm) pm = ap;
                if (az > zm) zm = az;
            }
            pmax[i] = pm;
            zmax[i] = zm;
        }
    }
}

static void vpot_z_build_hv(const double *phi, int64_t na, int64_t np, int level, const double *restrict hv0,
    const wtd_t *restrict w, double *restrict z) {
    if (level) {
        const double *restrict wx = w->vg[0], *restrict wy = w->vg[1], *restrict wz = w->vg[2];
        const int64_t cs = na * np;
        int64_t i = 0;
        for (; i + 2 <= na; i += 2) {
            double *restrict zr0 = z + i * np, *restrict zr1 = zr0 + np;
            const double *restrict v0 = phi + i * np, *restrict v1 = v0 + np;
            const double *restrict gx0 = v0 + cs, *restrict gx1 = v1 + cs;
            const double *restrict gy0 = gx0 + cs, *restrict gy1 = gx1 + cs;
            const double *restrict gz0 = gy0 + cs, *restrict gz1 = gy1 + cs;
            int64_t p = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
            for (; p + 4 <= np; p += 4) {
                const float64x2_t ha = vld1q_f64(hv0 + p), hb = vld1q_f64(hv0 + p + 2);
                const float64x2_t xa = vld1q_f64(wx + p), xb = vld1q_f64(wx + p + 2);
                const float64x2_t ya = vld1q_f64(wy + p), yb = vld1q_f64(wy + p + 2);
                const float64x2_t za = vld1q_f64(wz + p), zb = vld1q_f64(wz + p + 2);
                float64x2_t a0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(ha, vld1q_f64(v0 + p)), xa, vld1q_f64(gx0 + p)), ya, vld1q_f64(gy0 + p)), za, vld1q_f64(gz0 + p));
                float64x2_t b0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(hb, vld1q_f64(v0 + p + 2)), xb, vld1q_f64(gx0 + p + 2)), yb, vld1q_f64(gy0 + p + 2)), zb, vld1q_f64(gz0 + p + 2));
                float64x2_t a1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(ha, vld1q_f64(v1 + p)), xa, vld1q_f64(gx1 + p)), ya, vld1q_f64(gy1 + p)), za, vld1q_f64(gz1 + p));
                float64x2_t b1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(hb, vld1q_f64(v1 + p + 2)), xb, vld1q_f64(gx1 + p + 2)), yb, vld1q_f64(gy1 + p + 2)), zb, vld1q_f64(gz1 + p + 2));
                vst1q_f64(zr0 + p, a0); vst1q_f64(zr0 + p + 2, b0);
                vst1q_f64(zr1 + p, a1); vst1q_f64(zr1 + p + 2, b1);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            for (; p + 4 <= np; p += 4) {
                const __m256d h = _mm256_loadu_pd(hv0 + p), x = _mm256_loadu_pd(wx + p);
                const __m256d y = _mm256_loadu_pd(wy + p), g = _mm256_loadu_pd(wz + p);
                __m256d r0 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz0 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy0 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx0 + p), _mm256_mul_pd(h, _mm256_loadu_pd(v0 + p)))));
                __m256d r1 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz1 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy1 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx1 + p), _mm256_mul_pd(h, _mm256_loadu_pd(v1 + p)))));
                _mm256_storeu_pd(zr0 + p, r0);
                _mm256_storeu_pd(zr1 + p, r1);
            }
#endif
            for (; p < np; p++) {
                const double hp = hv0[p], xp = wx[p], yp = wy[p], zp = wz[p];
                zr0[p] = hp * v0[p] + xp * gx0[p] + yp * gy0[p] + zp * gz0[p];
                zr1[p] = hp * v1[p] + xp * gx1[p] + yp * gy1[p] + zp * gz1[p];
            }
        }
        for (; i < na; i++) {
            double *restrict zr = z + i * np;
            const double *restrict v = phi + i * np;
            const double *restrict gx = v + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
            SIMD for (int64_t p = 0; p < np; p++)
                zr[p] = hv0[p] * v[p] + wx[p] * gx[p] + wy[p] * gy[p] + wz[p] * gz[p];
        }
    } else {
        for (int64_t i = 0; i < na; i++) {
            double *restrict zr = z + i * np;
            const double *restrict v = phi + i * np;
            SIMD for (int64_t p = 0; p < np; p++) zr[p] = hv0[p] * v[p];
        }
    }
}

static void vpot_z_build(const double *phi, int64_t na, int64_t np, int level, const wtd_t *restrict w, double *restrict z) {
    double hv0[CHUNK] _XC_ALIGN;
    SIMD for (int64_t p = 0; p < np; p++) hv0[p] = 0.5 * w->v0[p];
    vpot_z_build_hv(phi, na, np, level, hv0, w, z);
}

/* Build weighted basis contractions z0, z1 for both spins in one pass over phi and grad(phi). */
static void vpot_z_pair_hv(const double *phi, int64_t na, int64_t np, int level,
    const double *restrict h0, const double *restrict h1,
    const wtd_t *restrict w0, const wtd_t *restrict w1, double *restrict z0, double *restrict z1) {
    if (level) {
        const double *restrict x0 = w0->vg[0], *restrict y0 = w0->vg[1], *restrict g0 = w0->vg[2];
        const double *restrict x1 = w1->vg[0], *restrict y1 = w1->vg[1], *restrict g1 = w1->vg[2];
        const int64_t cs = na * np;
        int64_t i = 0;
        for (; i + 2 <= na; i += 2) {
            double *restrict o0a = z0 + i * np, *restrict o0b = o0a + np;
            double *restrict o1a = z1 + i * np, *restrict o1b = o1a + np;
            const double *restrict va = phi + i * np, *restrict vb = va + np;
            const double *restrict gxa = va + cs, *restrict gxb = vb + cs;
            const double *restrict gya = gxa + cs, *restrict gyb = gxb + cs;
            const double *restrict gza = gya + cs, *restrict gzb = gyb + cs;
            int64_t p = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
            for (; p + 2 <= np; p += 2) {
                const float64x2_t vh0 = vld1q_f64(h0 + p), vx0 = vld1q_f64(x0 + p), vy0 = vld1q_f64(y0 + p), vg0 = vld1q_f64(g0 + p);
                const float64x2_t vh1 = vld1q_f64(h1 + p), vx1 = vld1q_f64(x1 + p), vy1 = vld1q_f64(y1 + p), vg1 = vld1q_f64(g1 + p);
                const float64x2_t vpa = vld1q_f64(va + p), xa = vld1q_f64(gxa + p), ya = vld1q_f64(gya + p), za = vld1q_f64(gza + p);
                const float64x2_t vpb = vld1q_f64(vb + p), xb = vld1q_f64(gxb + p), yb = vld1q_f64(gyb + p), zb = vld1q_f64(gzb + p);
                vst1q_f64(o0a + p, vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vh0, vpa), vx0, xa), vy0, ya), vg0, za));
                vst1q_f64(o1a + p, vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vh1, vpa), vx1, xa), vy1, ya), vg1, za));
                vst1q_f64(o0b + p, vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vh0, vpb), vx0, xb), vy0, yb), vg0, zb));
                vst1q_f64(o1b + p, vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vh1, vpb), vx1, xb), vy1, yb), vg1, zb));
            }
#elif defined(__AVX2__) && defined(__FMA__)
            for (; p + 4 <= np; p += 4) {
                const __m256d vh0 = _mm256_loadu_pd(h0 + p), vx0 = _mm256_loadu_pd(x0 + p), vy0 = _mm256_loadu_pd(y0 + p), vg0 = _mm256_loadu_pd(g0 + p);
                const __m256d vh1 = _mm256_loadu_pd(h1 + p), vx1 = _mm256_loadu_pd(x1 + p), vy1 = _mm256_loadu_pd(y1 + p), vg1 = _mm256_loadu_pd(g1 + p);
                const __m256d vpa = _mm256_loadu_pd(va + p), xa = _mm256_loadu_pd(gxa + p), ya = _mm256_loadu_pd(gya + p), za = _mm256_loadu_pd(gza + p);
                const __m256d vpb = _mm256_loadu_pd(vb + p), xb = _mm256_loadu_pd(gxb + p), yb = _mm256_loadu_pd(gyb + p), zb = _mm256_loadu_pd(gzb + p);
                _mm256_storeu_pd(o0a + p, _mm256_fmadd_pd(vg0, za, _mm256_fmadd_pd(vy0, ya, _mm256_fmadd_pd(vx0, xa, _mm256_mul_pd(vh0, vpa)))));
                _mm256_storeu_pd(o1a + p, _mm256_fmadd_pd(vg1, za, _mm256_fmadd_pd(vy1, ya, _mm256_fmadd_pd(vx1, xa, _mm256_mul_pd(vh1, vpa)))));
                _mm256_storeu_pd(o0b + p, _mm256_fmadd_pd(vg0, zb, _mm256_fmadd_pd(vy0, yb, _mm256_fmadd_pd(vx0, xb, _mm256_mul_pd(vh0, vpb)))));
                _mm256_storeu_pd(o1b + p, _mm256_fmadd_pd(vg1, zb, _mm256_fmadd_pd(vy1, yb, _mm256_fmadd_pd(vx1, xb, _mm256_mul_pd(vh1, vpb)))));
            }
#endif
            for (; p < np; p++) {
                const double ph0 = h0[p], px0 = x0[p], py0 = y0[p], pg0 = g0[p];
                const double ph1 = h1[p], px1 = x1[p], py1 = y1[p], pg1 = g1[p];
                o0a[p] = ph0 * va[p] + px0 * gxa[p] + py0 * gya[p] + pg0 * gza[p];
                o1a[p] = ph1 * va[p] + px1 * gxa[p] + py1 * gya[p] + pg1 * gza[p];
                o0b[p] = ph0 * vb[p] + px0 * gxb[p] + py0 * gyb[p] + pg0 * gzb[p];
                o1b[p] = ph1 * vb[p] + px1 * gxb[p] + py1 * gyb[p] + pg1 * gzb[p];
            }
        }
        for (; i < na; i++) {
            double *restrict o0 = z0 + i * np, *restrict o1 = z1 + i * np;
            const double *restrict v = phi + i * np;
            const double *restrict gx = v + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
            SIMD for (int64_t p = 0; p < np; p++) {
                const double vp = v[p], gxp = gx[p], gyp = gy[p], gzp = gz[p];
                o0[p] = h0[p] * vp + x0[p] * gxp + y0[p] * gyp + g0[p] * gzp;
                o1[p] = h1[p] * vp + x1[p] * gxp + y1[p] * gyp + g1[p] * gzp;
            }
        }
    } else {
        for (int64_t i = 0; i < na; i++) {
            double *restrict o0 = z0 + i * np, *restrict o1 = z1 + i * np;
            const double *restrict v = phi + i * np;
            SIMD for (int64_t p = 0; p < np; p++) {
                const double vp = v[p];
                o0[p] = h0[p] * vp;
                o1[p] = h1[p] * vp;
            }
        }
    }
}

static void vpot_z_pair(const double *phi, int64_t na, int64_t np, int level,
    const wtd_t *restrict w0, const wtd_t *restrict w1, double *restrict z0, double *restrict z1) {
    double h0[CHUNK] _XC_ALIGN, h1[CHUNK] _XC_ALIGN;
    SIMD for (int64_t p = 0; p < np; p++) {
        h0[p] = 0.5 * w0->v0[p];
        h1[p] = 0.5 * w1->v0[p];
    }
    vpot_z_pair_hv(phi, na, np, level, h0, h1, w0, w1, z0, z1);
}

static void mgga_syrk_contig(const gdft_blas *restrict blas, const double *restrict phi, int64_t na_phi,
    const int64_t *restrict row_idx, int64_t na_use, int64_t np, const double *restrict scl, double alpha,
    double *restrict z, double *restrict out) {
    const int64_t k3 = 3 * np, cs = na_phi * np;
    const double *restrict gx0 = phi + cs, *restrict gy0 = gx0 + cs, *restrict gz0 = gy0 + cs;
    for (int64_t r = 0; r < na_use; r++) {
        const int64_t i = row_idx ? row_idx[r] : r;
        double *restrict zr = z + r * k3;
        const double *restrict gx = gx0 + i * np, *restrict gy = gy0 + i * np, *restrict gz = gz0 + i * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double s = scl[p];
            zr[p] = s * gx[p];
            zr[np + p] = s * gy[p];
            zr[2 * np + p] = s * gz[p];
        }
    }
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, na_use, k3, alpha, z, k3, 1.0, out, na_use);
}

/* Sign-filtered dsyrk for MGGA when kinetic weights change sign within a block. */
static void mgga_syrk_masked(const gdft_blas *restrict blas, const double *restrict phi, int64_t na_phi,
    const int64_t *restrict row_idx, int64_t na_use, int64_t np, int64_t nsub, const int64_t *restrict idx,
    const double *restrict scl, double alpha, double *restrict z, double *restrict out) {
    const int64_t k3 = 3 * nsub, cs = na_phi * np;
    const double *restrict gx0 = phi + cs, *restrict gy0 = gx0 + cs, *restrict gz0 = gy0 + cs;
    for (int64_t r = 0; r < na_use; r++) {
        const int64_t i = row_idx ? row_idx[r] : r;
        double *restrict zr = z + r * k3;
        const double *restrict gx = gx0 + i * np, *restrict gy = gy0 + i * np, *restrict gz = gz0 + i * np;
        for (int64_t k = 0; k < nsub; k++) {
            const int64_t p = idx[k];
            const double s = scl[k];
            zr[k] = s * gx[p];
            zr[nsub + k] = s * gy[p];
            zr[2 * nsub + k] = s * gz[p];
        }
    }
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, na_use, k3, alpha, z, k3, 1.0, out, na_use);
}

/* Accumulate symmetric lower-triangle phi @ z^T + z @ phi^T (+ 0.5 * sum_b phi_b @ (vt * phi_b)^T for MGGA) into tgt. */
static void vpot_accum(const gdft_blas *restrict blas, const eval_t *restrict e, const double *phi,
    int64_t n, int64_t na, int64_t np, int level, int sym_lower, const wtd_t *restrict w, double *z, double *vsub, double *tgt) {
    if (sym_lower) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, phi, np, z, np, 0.0, vsub, na);
        sym_lower_add(vsub, na);
        if (level != MGGA) {
            if (na == n) {
                for (int64_t i = 0; i < n; i++) {
                    double *restrict dst = tgt + i * n;
                    const double *restrict src = vsub + i * n;
                    SIMD for (int64_t j = 0; j <= i; j++) dst[j] += src[j];
                }
            } else {
                scatter_lower(e->fns, na, n, vsub, tgt);
            }
            return;
        }
        if (level == MGGA) {
            double scl[CHUNK] _XC_ALIGN;
            int64_t npos = 0, nneg = 0;
            for (int64_t p = 0; p < np; p++) {
                const double vt = 0.5 * w->vt[p];
                if (vt > 0.0) npos++;
                else if (vt < 0.0) nneg++;
            }
            if (nneg == 0 && npos > 0) {
                SIMD for (int64_t p = 0; p < np; p++) scl[p] = sqrt(w->vt[p] > 0.0 ? 0.5 * w->vt[p] : 0.0);
                mgga_syrk_contig(blas, phi, na, NULL, na, np, scl, 1.0, z, vsub);
            } else if (npos == 0 && nneg > 0) {
                SIMD for (int64_t p = 0; p < np; p++) scl[p] = sqrt(w->vt[p] < 0.0 ? -0.5 * w->vt[p] : 0.0);
                mgga_syrk_contig(blas, phi, na, NULL, na, np, scl, -1.0, z, vsub);
            } else if (npos > 0 || nneg > 0) {
                int64_t pos_idx[CHUNK], neg_idx[CHUNK];
                double pos_s[CHUNK] _XC_ALIGN, neg_s[CHUNK] _XC_ALIGN;
                int64_t np_c = 0, nn_c = 0;
                for (int64_t p = 0; p < np; p++) {
                    const double vt = 0.5 * w->vt[p];
                    if (vt > 0.0) { pos_idx[np_c] = p; pos_s[np_c++] = sqrt(vt); }
                    else if (vt < 0.0) { neg_idx[nn_c] = p; neg_s[nn_c++] = sqrt(-vt); }
                }
                if (np_c > 0) mgga_syrk_masked(blas, phi, na, NULL, na, np, np_c, pos_idx, pos_s, 1.0, z, vsub);
                if (nn_c > 0) mgga_syrk_masked(blas, phi, na, NULL, na, np, nn_c, neg_idx, neg_s, -1.0, z, vsub);
            }
        }
        if (na == n) {
            for (int64_t i = 0; i < n; i++) {
                double *restrict dst = tgt + i * n;
                const double *restrict src = vsub + i * n;
                SIMD for (int64_t j = 0; j <= i; j++) dst[j] += src[j];
            }
        } else {
            scatter_lower(e->fns, na, n, vsub, tgt);
        }
    } else {
        double *out = na == n ? tgt : vsub;
        const double beta0 = na == n ? 1.0 : 0.0;
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, phi, np, z, np, beta0, out, na);
        if (level == MGGA) {
            double qvt[CHUNK] _XC_ALIGN;
            SIMD for (int64_t p = 0; p < np; p++) qvt[p] = 0.25 * w->vt[p];
            for (int b = 1; b <= 3; b++) {
                const double *deriv = phi + (int64_t)b * na * np;
                for (int64_t i = 0; i < na; i++) {
                    double *restrict zr = z + i * np;
                    const double *restrict g = deriv + i * np;
                    SIMD for (int64_t p = 0; p < np; p++) zr[p] = qvt[p] * g[p];
                }
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, deriv, np, z, np, 1.0, out, na);
            }
        }
        if (na != n)
            scatter_square(e->fns, na, n, vsub, tgt);
    }
}

/* Pairwise float32 accumulation of block values: part[k] holds the sum of 2^k blocks while bit k of count is set, so the
 * rounding grows with the logarithm of the block count; a running sum over a molecular grid drifts by up to 1e-3. */
typedef struct {
    double part[40];
    uint64_t count;
} pair_sum;

static inline void pair_add(pair_sum *s, double val) {
    int k = 0;
    for (; s->count >> k & 1u; k++)
        val += s->part[k];
    s->part[k] = val, s->count++;
}

static inline double pair_total(const pair_sum *s) {
    double val = 0.0;
    for (int k = 0; k < 40; k++)
        if (s->count >> k & 1u)
            val += s->part[k];
    return val;
}

static void vpot_mgga_blk(const gdft_blas *restrict blas, eval_t *restrict e, dens_t *restrict s,
    const double *phi, int64_t n, int64_t na, int64_t np_use, const wtd_t *restrict wtd,
    double *z, double *vsub, double *mine) {
    double *pmax = s->cmax, *zmax = s->psi, *gmax = s->psi + na;
    vpot_z_scan_mgga(phi, na, np_use, wtd, z, pmax, zmax, gmax);
    double ptop = 0.0, ztop = 0.0, gtop = 0.0, vtmax = 0.0;
    for (int64_t p = 0; p < np_use; p++) {
        const double av = fabs(0.5 * wtd->vt[p]);
        if (av > vtmax) vtmax = av;
    }
    for (int64_t i = 0; i < na; i++) {
        if (pmax[i] > ptop) ptop = pmax[i];
        if (zmax[i] > ztop) ztop = zmax[i];
        if (gmax[i] > gtop) gtop = gmax[i];
    }
    const double thr_r = _XC_VPOT_ROW_CUT / (double)np_use, gcoef = vtmax * gtop;
    int64_t na_act = 0;
    int64_t *idx = s->cols;
    for (int64_t i = 0; i < na; i++)
        if (pmax[i] * ztop + zmax[i] * ptop + gcoef * gmax[i] >= thr_r)
            idx[na_act++] = i;
    if (na_act == 0)
        return;
    const double *phi_use = phi;
    const int64_t *fns_use = e->fns, *row_idx = NULL;
    int64_t n_use = na;
    if (na_act * 16 < na * 15) {
        double *phi_c = s->x;
        int64_t *fns_c = e->geom;
        for (int64_t k = 0; k < na_act; k++) {
            const int64_t i = idx[k];
            fns_c[k] = e->fns[i];
            memcpy(phi_c + k * np_use, phi + i * np_use, (size_t)np_use * sizeof(double));
            if (k != i)
                memmove(z + k * np_use, z + i * np_use, (size_t)np_use * sizeof(double));
        }
        phi_use = phi_c; fns_use = fns_c; row_idx = idx; n_use = na_act;
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_use, n_use, np_use, 1.0, phi_use, np_use, z, np_use, 0.0, vsub, n_use);
    sym_lower_add(vsub, n_use);
    if (vtmax * gtop * gtop >= thr_r) {
        const double vt_pt_cut = (gtop > 0.0) ? (thr_r / (gtop * gtop)) : 0.0;
        double scl[CHUNK] _XC_ALIGN;
        int64_t npos = 0, nneg = 0;
        for (int64_t p = 0; p < np_use; p++) {
            const double vt = 0.5 * wtd->vt[p];
            if (vt >= vt_pt_cut) npos++;
            else if (vt <= -vt_pt_cut) nneg++;
        }
        if (nneg == 0 && npos == np_use) {
            SIMD for (int64_t p = 0; p < np_use; p++) scl[p] = sqrt(0.5 * wtd->vt[p]);
            mgga_syrk_contig(blas, phi, na, row_idx, n_use, np_use, scl, 1.0, z, vsub);
        } else if (npos == 0 && nneg == np_use) {
            SIMD for (int64_t p = 0; p < np_use; p++) scl[p] = sqrt(-0.5 * wtd->vt[p]);
            mgga_syrk_contig(blas, phi, na, row_idx, n_use, np_use, scl, -1.0, z, vsub);
        } else if (npos > 0 || nneg > 0) {
            int64_t pos_idx[CHUNK], neg_idx[CHUNK];
            double pos_s[CHUNK] _XC_ALIGN, neg_s[CHUNK] _XC_ALIGN;
            int64_t np_c = 0, nn_c = 0;
            for (int64_t p = 0; p < np_use; p++) {
                const double vt = 0.5 * wtd->vt[p];
                if (vt >= vt_pt_cut) { pos_idx[np_c] = p; pos_s[np_c++] = sqrt(vt); }
                else if (vt <= -vt_pt_cut) { neg_idx[nn_c] = p; neg_s[nn_c++] = sqrt(-vt); }
            }
            if (np_c > 0) mgga_syrk_masked(blas, phi, na, row_idx, n_use, np_use, np_c, pos_idx, pos_s, 1.0, z, vsub);
            if (nn_c > 0) mgga_syrk_masked(blas, phi, na, row_idx, n_use, np_use, nn_c, neg_idx, neg_s, -1.0, z, vsub);
        }
    }
    if (n_use == n) {
        for (int64_t i = 0; i < n; i++) {
            double *restrict dst = mine + i * n;
            const double *restrict src = vsub + i * n;
            SIMD for (int64_t j = 0; j <= i; j++) dst[j] += src[j];
        }
    } else {
        scatter_lower(fns_use, n_use, n, vsub, mine);
    }
}

static void vpot_wrk(void *ctx, int thr) {
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n, nspin = job->nmat;
    const int level = job->level, order = level ? 1 : 0;
    GDFT_ASSUME(nspin >= 1 && nspin <= 2);
    double *mine = job->parts + (size_t)thr * job->stride;
    memset(mine, 0, (size_t)job->stride * sizeof(double));
    pair_sum energy = { .count = 0 }, electrons = { .count = 0 };
    eval_t e;
    dens_t s;
    const int sym_lower = job->blas->dsyrk != NULL;
    const int64_t max_na = job->max_na > 0 ? job->max_na : n;
    const int64_t max_np = job->max_np > 0 ? job->max_np : CHUNK;
    int64_t max_no = 0;
    if (job->nocc)
        for (int64_t sp = 0; sp < nspin; sp++)
            if (job->nocc[sp] > max_no) max_no = job->nocc[sp];
    const int64_t zcap = (level == MGGA ? 3 : 1) * nspin;
    const int64_t zlen = zcap * max_na * max_np;
    const int64_t vlen = nspin * max_na * max_na;
    const int64_t wneed = zlen + vlen + eval_scr_need(job->basis, order, max_na, max_np, job->any_uncached)
        + dens_scr_need(max_na, max_np, max_no, nspin, level);
    double *wbuf = fscr(0, wneed);
    if (!wbuf) {
        job->failed = 1;
        return;
    }
    double *z = wbuf;
    double *vsub = z + zlen;
    double *cur = eval_scr_bind(&e, vsub + vlen, job->basis, order, max_na, max_np, job->any_uncached);
    dens_scr_bind(&s, cur, max_na, max_np, max_no, nspin, level);
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na, np;
        const double *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const double *w = grid->wts + grid->blks[blk];
        vals_t v[2];
        if (nspin == 1)
            blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens,
                job->d_row_max, job->d_max,
                job->occ ? job->occ[0] : NULL, job->occ ? job->nocc[0] : 0,
                job->occ_mask[0], job->occ_nwords[0], &v[0]);
        else
            blk_dens_pair(job->blas, &e, &s, phi, n, na, np, level, job->dens,
                job->d_row_max, job->d_max,
                job->occ, job->nocc, job->occ_mask, job->occ_nwords, z, v);
        double max = 0.0, min_r = _XC_DIST_INF;
        const double *restrict r0_in = v[0].rho;
        const double *restrict r1_in = nspin == 2 ? v[1].rho : NULL;
        for (int64_t p = 0; p < np; p++) {
            const double t = r0_in[p] + (r1_in ? r1_in[p] : 0.0);
            max = fmax(max, t);
            min_r = fmin(min_r, t);
        }
        const double dcut = job->dens_cut > 0.0 ? job->dens_cut : _XC_DENS_CUT;
        if (max < dcut)
            continue;
        double w_c[CHUNK] _XC_ALIGN;
        int64_t np_use = np;
        if (min_r < dcut) {
            int64_t pidx[CHUNK];
            int64_t np_act = 0;
            for (int64_t p = 0; p < np; p++) {
                if (r0_in[p] + (r1_in ? r1_in[p] : 0.0) >= dcut)
                    pidx[np_act++] = p;
            }
            if (np_act == 0)
                continue;
            if (np_act * 4 < np * 3) {
                for (int64_t q = 0; q < np_act; q++)
                    w_c[q] = w[pidx[q]];
                w = w_c;
                for (int64_t sp = 0; sp < nspin; sp++) {
                    for (int64_t q = 0; q < np_act; q++)
                        v[sp].rho[q] = v[sp].rho[pidx[q]];
                    if (level >= GGA) {
                        for (int a = 0; a < 3; a++)
                            for (int64_t q = 0; q < np_act; q++)
                                v[sp].grad[a][q] = v[sp].grad[a][pidx[q]];
                    }
                    if (level == MGGA) {
                        for (int64_t q = 0; q < np_act; q++)
                            v[sp].tau[q] = v[sp].tau[pidx[q]];
                    }
                }
                const int64_t nrows = (level ? 4 : 1) * na;
                for (int64_t r = 0; r < nrows; r++) {
                    const double *src = phi + r * np;
                    double *dst = e.phi + r * np_act;
                    for (int64_t q = 0; q < np_act; q++)
                        dst[q] = src[pidx[q]];
                }
                phi = e.phi;
                np_use = np_act;
            }
        }
        const double *restrict r0 = v[0].rho;
        const double *restrict r1 = nspin == 2 ? v[1].rho : NULL;
        deriv_t d;
        blk_xcfun(job->xc, &job->k, nspin, level, np_use, v, &d);
        double blk_e = 0.0, blk_n = 0.0;
        const double *restrict exc = d.exc;
#pragma omp simd reduction(+ : blk_e, blk_n)
        for (int64_t p = 0; p < np_use; p++) {
            const double t = r0[p] + (r1 ? r1[p] : 0.0);
            const double wt = w[p] * t;
            blk_e += wt * exc[p];
            blk_n += wt;
        }
        pair_add(&energy, blk_e), pair_add(&electrons, blk_n);
        if (nspin == 1) {
            wtd_t wtd;
            if (level != MGGA && sym_lower) {
                const double *phi_use = phi;
                const int64_t *fns_use = e.fns;
                int64_t n_use = na;
                blk_wts(1, 0, level, np_use, w, &d, v, &wtd);
                double *pmax = s.cmax;
                double *zmax = s.psi;
                vpot_z_scan(phi, na, np_use, level, &wtd, z, pmax, zmax);
                double ptop = 0.0, ztop = 0.0;
                for (int64_t i = 0; i < na; i++) {
                    if (pmax[i] > ptop) ptop = pmax[i];
                    if (zmax[i] > ztop) ztop = zmax[i];
                }
                const double thr_r = _XC_VPOT_ROW_CUT;
                int64_t na_act = 0;
                int64_t *idx = s.cols;
                for (int64_t i = 0; i < na; i++)
                    if (pmax[i] * ztop + zmax[i] * ptop >= thr_r)
                        idx[na_act++] = i;
                if (na_act == 0)
                    continue;
                if (na_act * 16 < na * 15) {
                    double *phi_c = s.x;
                    int64_t *fns_c = e.geom;
                    for (int64_t k = 0; k < na_act; k++) {
                        const int64_t i = idx[k];
                        fns_c[k] = e.fns[i];
                        memcpy(phi_c + k * np_use, phi + i * np_use, (size_t)np_use * sizeof(double));
                        if (k != i)
                            memmove(z + k * np_use, z + i * np_use, (size_t)np_use * sizeof(double));
                    }
                    phi_use = phi_c;
                    fns_use = fns_c;
                    n_use = na_act;
                }
                job->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_use, n_use, np_use, 1.0, phi_use, np_use, z, np_use, 0.0, vsub, n_use);
                if (n_use == n)
                    scatter_sym_lower_full(n, vsub, mine);
                else
                    scatter_sym_lower(fns_use, n_use, n, vsub, mine);
            } else if (level == MGGA && sym_lower) {
                blk_wts(1, 0, level, np_use, w, &d, v, &wtd);
                vpot_mgga_blk(job->blas, &e, &s, phi, n, na, np_use, &wtd, z, vsub, mine);
            } else {
                blk_wts(1, 0, level, np_use, w, &d, v, &wtd);
                vpot_z_build(phi, na, np_use, level, &wtd, z);
                vpot_accum(job->blas, &e, phi, n, na, np_use, level, sym_lower, &wtd, z, vsub, mine);
            }
        } else {
            wtd_t wtd[2];
            if (level != MGGA && sym_lower) {
                double *z1 = z + na * np_use;
                const double *phi_use = phi;
                const int64_t *fns_use = e.fns;
                int64_t n_use = na;
                blk_wts(2, 0, level, np_use, w, &d, v, &wtd[0]);
                blk_wts(2, 1, level, np_use, w, &d, v, &wtd[1]);
                double *pmax = s.cmax;
                double *zmax = s.psi;
                vpot_z_pair_scan(phi, na, np_use, level, &wtd[0], &wtd[1], z, z1, pmax, zmax);
                double ptop = 0.0, ztop = 0.0;
                for (int64_t i = 0; i < na; i++) {
                    if (pmax[i] > ptop) ptop = pmax[i];
                    if (zmax[i] > ztop) ztop = zmax[i];
                }
                const double thr_r = _XC_VPOT_ROW_CUT;
                int64_t na_act = 0;
                int64_t *idx = s.cols;
                for (int64_t i = 0; i < na; i++)
                    if (pmax[i] * ztop + zmax[i] * ptop >= thr_r)
                        idx[na_act++] = i;
                if (na_act == 0)
                    continue;
                if (na_act * 16 < na * 15) {
                    double *phi_c = s.x;
                    int64_t *fns_c = e.geom;
                    for (int64_t k = 0; k < na_act; k++) {
                        const int64_t i = idx[k];
                        fns_c[k] = e.fns[i];
                        memcpy(phi_c + k * np_use, phi + i * np_use, (size_t)np_use * sizeof(double));
                        if (k != i)
                            memmove(z + k * np_use, z + i * np_use, (size_t)np_use * sizeof(double));
                    }
                    double *z1_dst = z + na_act * np_use;
                    for (int64_t k = 0; k < na_act; k++) {
                        const int64_t i = idx[k];
                        memmove(z1_dst + k * np_use, z1 + i * np_use, (size_t)np_use * sizeof(double));
                    }
                    phi_use = phi_c;
                    fns_use = fns_c;
                    n_use = na_act;
                }
                job->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 2 * n_use, n_use, np_use, 1.0, z, np_use, phi_use, np_use, 0.0, vsub, n_use);
                for (int64_t sp = 0; sp < 2; sp++) {
                    const double *vb = vsub + sp * n_use * n_use;
                    double *tgt = mine + sp * n2;
                    if (n_use == n)
                        scatter_sym_lower_full(n, vb, tgt);
                    else
                        scatter_sym_lower(fns_use, n_use, n, vb, tgt);
                }
            } else {
                blk_wts(2, 0, level, np_use, w, &d, v, &wtd[0]);
                blk_wts(2, 1, level, np_use, w, &d, v, &wtd[1]);
                double *z1 = z + (level == MGGA ? 3 : 1) * max_na * max_np;
                vpot_z_pair(phi, na, np_use, level, &wtd[0], &wtd[1], z, z1);
                vpot_accum(job->blas, &e, phi, n, na, np_use, level, sym_lower, &wtd[0], z, vsub, mine);
                vpot_accum(job->blas, &e, phi, n, na, np_use, level, sym_lower, &wtd[1], z1, vsub, mine + n2);
            }
        }
    }
    job->sums[GDFT_PAD_DBL * thr] = pair_total(&energy);
    job->sums[GDFT_PAD_DBL * thr + 1] = pair_total(&electrons);
}

/* Becke weight-derivative cross Hessian (dw_x * de_xc_y + sym) and skeleton Fock (dw_x * v_xc * phi_mu * phi_nu). */
int gdft_xc_wt_hess(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nspin, int level,
    int64_t natom, const int64_t *restrict atoms, const double *atom_xyz, const int64_t *restrict own, const double *rad_wts,
    const double *inv_dist, const double *adj, const double *dens, const double *pot, int nthreads,
    double *hess, double *vpot) {
    GDFT_SPAN_FN("xc");
    if (natom <= 1 || grid->nblk <= 0)
        return 0;
    const int64_t n = basis->nao, nn = n * n, nx = 3 * natom;
    const int64_t npt = grid->blks[grid->nblk];
    const int nc = level == 2 ? 5 : (level ? 4 : 1);
    const int order = level ? 2 : 1;
    const int par_thr = (blas->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads && par_thr > 1)
        blas->set_threads(1);
    int failed = 0;
    const int nth = par_thr > 1 ? par_thr : 1;
    int64_t max_na = 1;
    for (int64_t blk = 0; blk < grid->nblk; blk++)
        if (grid->act[blk] > max_na) max_na = grid->act[blk];
    const size_t h_stride = ((size_t)(nx * nx) + 7u) & ~(size_t)7u;
    const int64_t nv_locks = nspin * nx;
    (void)nv_locks;
    const gdft_mark wmark = gdft_arena_mark();
    double *h_parts = gdft_take((size_t)nth * h_stride * sizeof(double));
#ifdef _OPENMP
    omp_lock_t *v_locks = nth > 1 ? gdft_take((size_t)nv_locks * sizeof(omp_lock_t)) : NULL;
    if (!h_parts || (nth > 1 && !v_locks)) {
        gdft_arena_free(wmark);
        if (blas->set_threads && saved > 0 && par_thr > 1)
            blas->set_threads(saved);
        return -1;
    }
    if (v_locks)
        for (int64_t lk = 0; lk < nv_locks; lk++)
            omp_init_lock(&v_locks[lk]);
#else
    if (!h_parts) {
        gdft_arena_free(wmark);
        if (blas->set_threads && saved > 0 && par_thr > 1)
            blas->set_threads(saved);
        return -1;
    }
#endif
    int started = 1;
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("xc");
        const int tid = gdft_tid();
#ifdef _OPENMP
        if (tid == 0)
            started = omp_get_num_threads();
#endif
        double *h_loc = h_parts + (size_t)tid * h_stride;
        memset(h_loc, 0, h_stride * sizeof(double));
        const gdft_mark am = gdft_arena_mark();
        eval_t e;
        const int eval_ok = eval_scr(&e, basis, order);
        double *dw = eval_ok ? gdft_take((size_t)(nx * CHUNK) * sizeof(double)) : NULL;
        double *de_xc = eval_ok ? gdft_take((size_t)(nx * CHUNK) * sizeof(double)) : NULL;
        double *h_blk = eval_ok ? gdft_take((size_t)(nx * nx) * sizeof(double)) : NULL;
        double *psub = eval_ok ? gdft_take((size_t)(max_na * max_na) * sizeof(double)) : NULL;
        double *a0 = eval_ok ? gdft_take((size_t)(max_na * CHUNK) * sizeof(double)) : NULL;
        double *ak = (eval_ok && level) ? gdft_take((size_t)(3 * max_na * CHUNK) * sizeof(double)) : NULL;
        double *z = eval_ok ? gdft_take((size_t)(max_na * CHUNK) * sizeof(double)) : NULL;
        double *prod = eval_ok ? gdft_take((size_t)(max_na * max_na) * sizeof(double)) : NULL;
        const int scr_ok = eval_ok && dw && de_xc && h_blk && psub && a0 && (!level || ak) && z && prod;
        if (!scr_ok)
            __atomic_store_n(&failed, 1, __ATOMIC_RELAXED);
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (!scr_ok) { continue; }
            int64_t na, np;
                const double *phi = blk_bas(basis, grid, &e, blk, order, &na, &np);
                if (!phi || na <= 0 || np <= 0)
                    continue;
                const int64_t h0 = grid->blks[blk], area = na * np;
                gdft_becke_pts_d1(grid->pts + 3 * h0, own + h0, rad_wts + h0, np, atom_xyz, natom, inv_dist, adj, 3, dw);
                memset(de_xc, 0, (size_t)(nx * np) * sizeof(double));
                for (int64_t sp = 0; sp < nspin; sp++) {
                    const double *ds = dens + sp * nn;
                    const double *ps = pot + sp * nc * npt + h0;
                    for (int64_t i = 0; i < na; i++)
                        gather_cols(e.fns, na, ds + e.fns[i] * n, psub + i * na);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, psub, na, phi, np, 0.0, a0, np);
                    if (level) {
                        for (int k = 0; k < 3; k++)
                            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, np, na, 1.0, psub, na, phi + (1 + k) * area, np, 0.0, ak + k * area, np);
                    }
                    /* Term 2: de_xc[y, p] = sum_s (v_rho * drho_y + v_grad . d(grad rho)_y + v_tau * dtau_y) */
                    for (int64_t mu = 0; mu < na; mu++) {
                        const int64_t B = atoms[e.fns[mu]];
                        const double *a0m = a0 + mu * np;
                        for (int beta = 0; beta < 3; beta++) {
                            const int64_t y = 3 * B + beta;
                            double *restrict dey = de_xc + y * np;
                            const double *restrict dphib = phi + (1 + beta) * area + mu * np;
                            const double *restrict vr = ps;
                            SIMD for (int64_t p = 0; p < np; p++)
                                dey[p]
                                -= 2.0 * vr[p] * dphib[p] * a0m[p];
                            if (level) {
                                for (int k = 0; k < 3; k++) {
                                    const double *restrict vk = ps + (1 + k) * npt;
                                    const double *restrict d2 = phi + (4 + NUC_PAIR[beta][k]) * area + mu * np;
                                    const double *restrict akm = ak + k * area + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        dey[p]
                                        -= 2.0 * vk[p] * (d2[p] * a0m[p] + dphib[p] * akm[p]);
                                }
                            }
                            if (level == 2) {
                                const double *restrict vt = ps + 4 * npt;
                                for (int k = 0; k < 3; k++) {
                                    const double *restrict d2 = phi + (4 + NUC_PAIR[beta][k]) * area + mu * np;
                                    const double *restrict akm = ak + k * area + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        dey[p]
                                        -= vt[p] * d2[p] * akm[p];
                                }
                            }
                        }
                    }
                    /* Term 3: skeleton Fock vx[sp, x] += sum_p dw[x, p] * v_xc[sp, p] * phi_mu * phi_nu */
                    for (int64_t x = 0; x < nx; x++) {
                        const double *restrict dwx = dw + x * np;
                        int nz = 0;
                        for (int64_t p = 0; p < np; p++)
                            nz |= dwx[p] != 0.0;
                        if (!nz)
                            continue;
                        const double *restrict vr = ps;
                        for (int64_t mu = 0; mu < na; mu++) {
                            double *restrict zm = z + mu * np;
                            const double *restrict pm = phi + mu * np;
                            SIMD for (int64_t p = 0; p < np; p++)
                                zm[p]
                                = 0.5 * dwx[p] * vr[p] * pm[p];
                        }
                        if (level) {
                            for (int k = 0; k < 3; k++) {
                                const double *restrict vk = ps + (1 + k) * npt;
                                const double *phik = phi + (1 + k) * area;
                                for (int64_t mu = 0; mu < na; mu++) {
                                    double *restrict zm = z + mu * np;
                                    const double *restrict pkm = phik + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        zm[p]
                                        += dwx[p] * vk[p] * pkm[p];
                                }
                            }
                        }
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, z, np, phi, np, 0.0, prod, na);
                        if (level == 2) {
                            const double *restrict vt = ps + 4 * npt;
                            for (int k = 0; k < 3; k++) {
                                const double *phik = phi + (1 + k) * area;
                                for (int64_t mu = 0; mu < na; mu++) {
                                    double *restrict zm = z + mu * np;
                                    const double *restrict pkm = phik + mu * np;
                                    SIMD for (int64_t p = 0; p < np; p++)
                                        zm[p]
                                        = 0.25 * dwx[p] * vt[p] * pkm[p];
                                }
                                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, na, np, 1.0, z, np, phik, np, 1.0, prod, na);
                            }
                        }
                        const int64_t lk = sp * nx + x;
                        double *dst = vpot + lk * nn;
#ifdef _OPENMP
                        if (v_locks)
                            omp_set_lock(&v_locks[lk]);
#endif
                        for (int64_t i = 0; i < na; i++) {
                            const int64_t gi = e.fns[i];
                            for (int64_t j = 0; j < na; j++) {
                                const int64_t gj = e.fns[j];
                                const double val = prod[i * na + j];
                                dst[gi * n + gj] += val;
                                dst[gj * n + gi] += val;
                            }
                        }
#ifdef _OPENMP
                        if (v_locks)
                            omp_unset_lock(&v_locks[lk]);
#endif
                    }
                }
                /* Transform de_xc to exact moving-grid frame at each point p owned by atom C = own[h0 + p]. */
                if (natom > 1) {
                    const int64_t *own_b = own + h0;
                    for (int64_t p = 0; p < np; p++) {
                        const int64_t C = own_b[p];
                        for (int beta = 0; beta < 3; beta++) {
                            double sum = 0.0;
                            for (int64_t D = 0; D < natom; D++)
                                if (D != C)
                                    sum += de_xc[(3 * D + beta) * np + p];
                            de_xc[(3 * C + beta) * np + p] = -sum;
                        }
                    }
                }
                /* H_blk = dw (nx, np) @ de_xc^T (np, nx) */
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, np, 1.0, dw, np, de_xc, np, 0.0, h_blk, nx);
                for (int64_t x = 0; x < nx; x++)
                    for (int64_t y = 0; y < nx; y++)
                        h_loc[x * nx + y] += (double)h_blk[x * nx + y] + (double)h_blk[y * nx + x];
            }
        gdft_arena_free(am);
    }
#ifdef _OPENMP
    if (v_locks)
        for (int64_t lk = 0; lk < nv_locks; lk++)
            omp_destroy_lock(&v_locks[lk]);
#endif
    if (!failed) {
        for (int t = 0; t < started; t++) {
            const double *h_loc = h_parts + (size_t)t * h_stride;
            for (int64_t A = 0; A < natom; A++)
                for (int64_t B = 0; B < natom; B++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            hess[((A * natom + B) * 3 + a) * 3 + b] += h_loc[(3 * A + a) * nx + (3 * B + b)];
        }
    }
    gdft_arena_free(wmark);
    if (blas->set_threads && saved > 0 && par_thr > 1)
        blas->set_threads(saved);
    return failed;
}

/* Evaluate the XC potential on a grid
 * density: (nspin, n, n); occupied[s]: (n, nocc[s]) or NULL. potential: (nspin, n, n); totals: {energy, electrons}. */
/* Parallel reduction of padded per-thread partial matrices fused with M + M^T symmetrization. */
static void vpot_reduce_sym(double *restrict vpot, const double *restrict parts, int64_t nspin, int64_t n,
    int64_t stride, int sym_lower, int nthreads) {
    const int64_t n2 = n * n;
    const int nth = nthreads > 1 ? nthreads : 1;
#pragma omp parallel for schedule(guided) num_threads(nth)
    for (int64_t i = 0; i < n; i++) {
        for (int64_t spin = 0; spin < nspin; spin++) {
            const int64_t s0 = spin * n2;
            double *restrict out = vpot + s0;
            if (sym_lower) {
                for (int64_t j = 0; j <= i; j++) {
                    double s = 0.0;
                    const int64_t ij = s0 + i * n + j;
                    for (int t = 0; t < nth; t++)
                        s += parts[(int64_t)t * stride + ij];
                    out[i * n + j] = s;
                    out[j * n + i] = s;
                }
            } else {
                for (int64_t j = 0; j <= i; j++) {
                    double s = 0.0;
                    const int64_t ij = s0 + i * n + j, ji = s0 + j * n + i;
                    for (int t = 0; t < nth; t++) {
                        const double *restrict pt = parts + (int64_t)t * stride;
                        s += pt[ij] + pt[ji];
                    }
                    out[i * n + j] = s;
                    out[j * n + i] = s;
                }
            }
        }
    }
}

int gdft_xc_vpot_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin,
    int level, const double *dens, const double *const *occ_ptrs, const int64_t *restrict nocc, double dens_cut,
    int nthreads, double *vpot, double *tot) {
    GDFT_SPAN_FN("xc");
    const int64_t n = basis->nao, n2 = n * n;
    const int64_t stride = gdft_pad_dbl(nspin * n2);
    const int order = level ? 1 : 0;
    int64_t max_na = 0, max_np = 0;
    int any_uncached = 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t na = grid->act[blk];
        const int64_t np = grid->blks[blk + 1] - grid->blks[blk];
        if (na > max_na) max_na = na;
        if (np > max_np) max_np = np;
        if (na > 0 && (!grid->cache || order > grid->cache_ord || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    if (n == 0 || max_na == 0 || max_np == 0) {
        if (n > 0)
            memset(vpot, 0, (size_t)(nspin * n2) * sizeof(double));
        tot[0] = tot[1] = 0.0;
        return 0;
    }
    const gdft_mark lmark = gdft_arena_mark();
    double *parts = gdft_take((size_t)nthreads * (size_t)stride * sizeof(double));
    double sums_stk[GDFT_PAD_DBL * _XC_THR_CAP];
    const int64_t nsum = (int64_t)GDFT_PAD_DBL * nthreads;
    double *sums = nthreads <= _XC_THR_CAP ? sums_stk : (double *)gdft_take((size_t)nsum * sizeof(double));
    if (!parts || !sums) {
        gdft_arena_free(lmark);
        return 1;
    }
    memset(sums, 0, (size_t)nsum * sizeof(double));
    const double *loc_ptrs[2] = { NULL, NULL };
    int64_t loc_nocc[2] = { 0, 0 };
    const double *const *use_occ = occ_ptrs;
    const int64_t *use_nocc = nocc;
    if (parts && n > 0) {
        const int64_t max_dr = (n * _XC_PAIR_OCC_NUM) / _XC_PAIR_OCC_DEN;
        int64_t tot_loc = 0;
        for (int64_t sp = 0; sp < nspin; sp++) {
            if (occ_ptrs && nocc && occ_ptrs[sp] && nocc[sp] > 0 && nocc[sp] <= n)
                tot_loc += n * nocc[sp];
            else if (dens && max_dr > 0)
                tot_loc += n * max_dr;
        }
        double *lbuf = tot_loc > 0 ? gdft_take((size_t)tot_loc * sizeof(double)) : NULL;
        if (lbuf) {
            int64_t off = 0;
            int any_loc = 0;
            for (int64_t sp = 0; sp < nspin; sp++) {
                if (occ_ptrs && nocc && occ_ptrs[sp] && nocc[sp] > 0 && nocc[sp] <= n) {
                    const int64_t r = localize_occ_chol(blas, n, nocc[sp], occ_ptrs[sp], lbuf + off);
                    if (r > 0) {
                        loc_ptrs[sp] = lbuf + off;
                        loc_nocc[sp] = r;
                        any_loc = 1;
                    } else {
                        loc_ptrs[sp] = occ_ptrs[sp];
                        loc_nocc[sp] = nocc[sp];
                        any_loc = 1;
                    }
                    off += n * nocc[sp];
                } else if (dens && max_dr > 0) {
                    const int64_t r = localize_dens_chol(n, dens + sp * n2, max_dr, lbuf + off);
                    if (r > 0) {
                        loc_ptrs[sp] = lbuf + off;
                        loc_nocc[sp] = r;
                        any_loc = 1;
                    }
                    off += n * max_dr;
                }
            }
            if (any_loc) {
                use_occ = loc_ptrs;
                use_nocc = loc_nocc;
            }
        }
    }
    double *d_row_max = (dens && n > 0) ? gdft_take((size_t)n * sizeof(double)) : NULL;
    double d_max = 0.0;
    if (d_row_max) {
        d_max = xc_row_absmax(dens, n, n, d_row_max);
        if (nspin == 2) {
            for (int64_t i = 0; i < n; i++) {
                const double *restrict row = dens + n2 + i * n;
                double mx = d_row_max[i];
                for (int64_t j = 0; j < n; j++) {
                    const double av = fabs(row[j]);
                    if (av > mx) mx = av;
                }
                d_row_max[i] = mx;
                if (mx > d_max) d_max = mx;
            }
        }
    }
    pass_t job = { .basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin, .level = level, .dens = dens, .d_row_max = d_row_max, .d_max = d_max, .occ = use_occ, .nocc = use_nocc, .parts = parts, .sums = sums, .stride = stride, .max_na = max_na, .max_np = max_np, .dens_cut = dens_cut > 0.0 ? dens_cut : _XC_DENS_CUT, .any_uncached = any_uncached, .failed = !parts };
    if (!job.failed && use_occ && use_nocc && n > 0) {
        int64_t tot_w = 0;
        int64_t nw[2] = { 0, 0 };
        for (int64_t sp = 0; sp < nspin; sp++) {
            if (use_occ[sp] && use_nocc[sp] > 0) {
                nw[sp] = (use_nocc[sp] + 63) >> 6;
                tot_w += n * nw[sp];
            }
        }
        uint64_t *mbuf = tot_w > 0 ? gdft_take((size_t)tot_w * sizeof(uint64_t)) : NULL;
        if (mbuf) {
            int64_t moff = 0;
            for (int64_t sp = 0; sp < nspin; sp++) {
                if (nw[sp] > 0) {
                    occ_build_mask(n, use_nocc[sp], use_occ[sp], _XC_OCC_CUT, mbuf + moff);
                    int64_t min_bits = use_nocc[sp];
                    if (level == GGA && max_na > 0) {
                        for (int64_t r = 0; r < n; r++) {
                            const uint64_t *rm = mbuf + moff + r * nw[sp];
                            int64_t bc = 0;
                            for (int64_t w = 0; w < nw[sp]; w++) bc += xc_popcnt64(rm[w]);
                            if (bc < min_bits) min_bits = bc;
                        }
                    }
                    if (level == GGA && max_na > 0 && min_bits * _XC_PAIR_OCC_DEN > max_na * _XC_PAIR_OCC_NUM) {
                        for (int64_t s2 = 0; s2 < nspin; s2++) {
                            if (s2 != sp) {
                                loc_ptrs[s2] = job.occ[s2];
                                loc_nocc[s2] = job.nocc[s2];
                            }
                        }
                        loc_ptrs[sp] = NULL;
                        loc_nocc[sp] = 0;
                        job.occ = loc_ptrs;
                        job.nocc = loc_nocc;
                    } else {
                        job.occ_mask[sp] = mbuf + moff;
                        job.occ_nwords[sp] = nw[sp];
                    }
                    moff += n * nw[sp];
                }
            }
        }
    }
    if (!job.failed)
        run_pass(&job, nthreads, vpot_wrk);
    if (!job.failed) {
        vpot_reduce_sym(vpot, parts, nspin, n, stride, blas->dsyrk != NULL, nthreads);
        tot[0] = tot[1] = 0.0;
        for (int t = 0; t < nthreads; t++) {
            tot[0] += sums[GDFT_PAD_DBL * t];
            tot[1] += sums[GDFT_PAD_DBL * t + 1];
        }
    }
    gdft_arena_free(lmark);
    return job.failed;
}


typedef struct gdft_xc_inc {
    int valid;
    int steps;
    int nspin;
    int level;
    int64_t n;
    int64_t npt;
    int64_t nblk;
    double *d_prev;
    double *v_prev;
    double *wv0_prev;
    double *wvg_prev;
    double *wvt_prev;
    double *blk_exc;
    double *blk_nel;
    double *blk_pmax;
    double *blk_dd;
} gdft_xc_inc;

typedef struct {
    pass_t base;
    gdft_xc_inc *inc;
    const double *dd_row_max;
    int inc_mode;
} pass_inc_t;

static double blk_phi_absmax(const double *restrict phi, int64_t na, int64_t np, int level) {
    double s_pt[CHUNK];
    const int64_t nlim = np <= CHUNK ? np : CHUNK;
    memset(s_pt, 0, (size_t)nlim * sizeof(double));
    const int ncomp = level >= GGA ? 4 : 1;
    const int64_t cs = na * np;
    for (int c = 0; c < ncomp; c++) {
        const double *restrict pc = phi + (int64_t)c * cs;
        for (int64_t i = 0; i < na; i++) {
            const double *restrict row = pc + i * np;
            for (int64_t pt = 0; pt < nlim; pt++)
                s_pt[pt] += fabs(row[pt]);
        }
    }
    double mx = 0.0;
    for (int64_t pt = 0; pt < nlim; pt++)
        if (s_pt[pt] > mx) mx = s_pt[pt];
    return mx;
}

static void vpot_inc_accum_blk(const pass_t *job, eval_t *e, dens_t *s, double *zmax_buf,
    const double *phi, int64_t n, int64_t na, int64_t np, int nspin, int level, int sym_lower,
    double row_cut, const wtd_t wuse[2], double *z, double *vsub, double *mine) {
    const int64_t n2 = n * n;
    if (nspin == 1) {
        if (level != MGGA && sym_lower) {
            const double *phi_use = phi;
            const int64_t *fns_use = e->fns;
            int64_t n_use = na;
            double *pmax = s->cmax, *zmax = zmax_buf;
            vpot_z_scan(phi, na, np, level, &wuse[0], z, pmax, zmax);
            double ptop = 0.0, ztop = 0.0;
            for (int64_t i = 0; i < na; i++) {
                if (pmax[i] > ptop) ptop = pmax[i];
                if (zmax[i] > ztop) ztop = zmax[i];
            }
            int64_t na_act = 0;
            int64_t *idx = s->cols;
            for (int64_t i = 0; i < na; i++)
                if (pmax[i] * ztop + zmax[i] * ptop >= row_cut)
                    idx[na_act++] = i;
            if (na_act == 0)
                return;
            if (na_act * 16 < na * 15) {
                double *phi_c = s->x;
                int64_t *fns_c = e->geom;
                for (int64_t k = 0; k < na_act; k++) {
                    const int64_t i = idx[k];
                    fns_c[k] = e->fns[i];
                    memcpy(phi_c + k * np, phi + i * np, (size_t)np * sizeof(double));
                    if (k != i)
                        memmove(z + k * np, z + i * np, (size_t)np * sizeof(double));
                }
                phi_use = phi_c;
                fns_use = fns_c;
                n_use = na_act;
            }
            job->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_use, n_use, np, 1.0, phi_use, np, z, np, 0.0, vsub, n_use);
            if (n_use == n)
                scatter_sym_lower_full(n, vsub, mine);
            else
                scatter_sym_lower(fns_use, n_use, n, vsub, mine);
        } else if (level == MGGA && sym_lower) {
            vpot_mgga_blk(job->blas, e, s, phi, n, na, np, &wuse[0], z, vsub, mine);
        } else {
            vpot_z_build(phi, na, np, level, &wuse[0], z);
            vpot_accum(job->blas, e, phi, n, na, np, level, sym_lower, &wuse[0], z, vsub, mine);
        }
    } else {
        if (level != MGGA && sym_lower) {
            double *z1 = z + na * np;
            const double *phi_use = phi;
            const int64_t *fns_use = e->fns;
            int64_t n_use = na;
            double *pmax = s->cmax, *zmax = zmax_buf;
            vpot_z_pair_scan(phi, na, np, level, &wuse[0], &wuse[1], z, z1, pmax, zmax);
            double ptop = 0.0, ztop = 0.0;
            for (int64_t i = 0; i < na; i++) {
                if (pmax[i] > ptop) ptop = pmax[i];
                if (zmax[i] > ztop) ztop = zmax[i];
            }
            int64_t na_act = 0;
            int64_t *idx = s->cols;
            for (int64_t i = 0; i < na; i++)
                if (pmax[i] * ztop + zmax[i] * ptop >= row_cut)
                    idx[na_act++] = i;
            if (na_act == 0)
                return;
            if (na_act * 16 < na * 15) {
                double *phi_c = s->x;
                int64_t *fns_c = e->geom;
                for (int64_t k = 0; k < na_act; k++) {
                    const int64_t i = idx[k];
                    fns_c[k] = e->fns[i];
                    memcpy(phi_c + k * np, phi + i * np, (size_t)np * sizeof(double));
                    if (k != i)
                        memmove(z + k * np, z + i * np, (size_t)np * sizeof(double));
                }
                double *z1_dst = z + na_act * np;
                for (int64_t k = 0; k < na_act; k++)
                    memmove(z1_dst + k * np, z1 + idx[k] * np, (size_t)np * sizeof(double));
                phi_use = phi_c;
                fns_use = fns_c;
                n_use = na_act;
            }
            job->blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 2 * n_use, n_use, np, 1.0, z, np, phi_use, np, 0.0, vsub, n_use);
            for (int sp = 0; sp < 2; sp++) {
                const double *vb = vsub + (int64_t)sp * n_use * n_use;
                double *tgt = mine + (int64_t)sp * n2;
                if (n_use == n)
                    scatter_sym_lower_full(n, vb, tgt);
                else
                    scatter_sym_lower(fns_use, n_use, n, vb, tgt);
            }
        } else {
            double *z1 = z + (level == MGGA ? 3 : 1) * job->max_na * job->max_np;
            vpot_z_pair(phi, na, np, level, &wuse[0], &wuse[1], z, z1);
            vpot_accum(job->blas, e, phi, n, na, np, level, sym_lower, &wuse[0], z, vsub, mine);
            vpot_accum(job->blas, e, phi, n, na, np, level, sym_lower, &wuse[1], z1, vsub, mine + n2);
        }
    }
}

static void vpot_inc_wrk(void *ctx, int thr) {
    pass_inc_t *ijob = ctx;
    pass_t *job = &ijob->base;
    gdft_xc_inc *inc = ijob->inc;
    const int inc_mode = ijob->inc_mode;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, nspin = job->nmat, npt = inc->npt;
    const int level = job->level, order = level ? 1 : 0;
    GDFT_ASSUME(nspin >= 1 && nspin <= 2);
    double *mine = job->parts + (size_t)thr * job->stride;
    memset(mine, 0, (size_t)job->stride * sizeof(double));
    pair_sum energy = { .count = 0 }, electrons = { .count = 0 };
    eval_t e;
    dens_t s;
    const int sym_lower = job->blas->dsyrk != NULL;
    const int64_t max_na = job->max_na > 0 ? job->max_na : n;
    const int64_t max_np = job->max_np > 0 ? job->max_np : CHUNK;
    int64_t max_no = 0;
    if (job->nocc)
        for (int64_t sp = 0; sp < nspin; sp++)
            if (job->nocc[sp] > max_no) max_no = job->nocc[sp];
    const int64_t zcap = (level == MGGA ? 3 : 1) * nspin;
    const int64_t zlen = zcap * max_na * max_np;
    const int64_t vlen = nspin * max_na * max_na;
    const int64_t wneed = zlen + vlen + max_na + eval_scr_need(job->basis, order, max_na, max_np, job->any_uncached)
        + dens_scr_need(max_na, max_np, max_no, nspin, level);
    double *wbuf = fscr(0, wneed);
    if (!wbuf) {
        job->failed = 1;
        return;
    }
    double *z = wbuf;
    double *vsub = z + zlen;
    double *zmax_buf = vsub + vlen;
    double *cur = eval_scr_bind(&e, zmax_buf + max_na, job->basis, order, max_na, max_np, job->any_uncached);
    dens_scr_bind(&s, cur, max_na, max_np, max_no, nspin, level);
    const double dcut = job->dens_cut > 0.0 ? job->dens_cut : _XC_DENS_CUT;
    FOR_EACH(blk, job->next, grid->nblk) {
        const int64_t p0 = grid->blks[blk];
        const int64_t np_blk = grid->blks[blk + 1] - p0;
        const int64_t na_blk = grid->act[blk];
        if (na_blk == 0 || np_blk == 0)
            continue;
        if (inc_mode) {
            const int64_t *bfns = grid->fns + grid->starts[blk];
            double bdd = 0.0;
            for (int64_t i = 0; i < na_blk; i++) {
                const double rv = ijob->dd_row_max[bfns[i]];
                if (rv > bdd) bdd = rv;
            }
            const double eff_dd = inc->blk_dd[blk] + bdd;
            const double pm = inc->blk_pmax[blk];
            if (eff_dd * pm * pm < _XC_INC_DD_CUT) {
                inc->blk_dd[blk] = eff_dd;
                pair_add(&energy, inc->blk_exc[blk]);
                pair_add(&electrons, inc->blk_nel[blk]);
                continue;
            }
            inc->blk_dd[blk] = 0.0;
        } else {
            inc->blk_dd[blk] = 0.0;
        }
        int64_t na, np;
        const double *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const double *w = grid->wts + p0;
        const double pmax = inc_mode ? inc->blk_pmax[blk] : blk_phi_absmax(phi, na, np, level);
        if (!inc_mode)
            inc->blk_pmax[blk] = pmax;
        vals_t v[2];
        if (nspin == 1)
            blk_dens(job->blas, &e, &s, phi, n, na, np, level, job->dens,
                job->d_row_max, job->d_max,
                job->occ ? job->occ[0] : NULL, job->occ ? job->nocc[0] : 0,
                job->occ_mask[0], job->occ_nwords[0], &v[0]);
        else
            blk_dens_pair(job->blas, &e, &s, phi, n, na, np, level, job->dens,
                job->d_row_max, job->d_max,
                job->occ, job->nocc, job->occ_mask, job->occ_nwords, z, v);
        double rmax = 0.0, rmin = _XC_DIST_INF;
        const double *restrict r0 = v[0].rho;
        const double *restrict r1 = nspin == 2 ? v[1].rho : NULL;
        for (int64_t p = 0; p < np; p++) {
            const double t = r0[p] + (r1 ? r1[p] : 0.0);
            if (t > rmax) rmax = t;
            if (t < rmin) rmin = t;
        }
        wtd_t wnew[2], wuse[2];
        double blk_e = 0.0, blk_n = 0.0;
        if (rmax >= dcut) {
            int64_t pidx[CHUNK];
            int64_t np_act = np;
            int compacted = 0;
            if (rmin < dcut) {
                np_act = 0;
                for (int64_t p = 0; p < np; p++)
                    if (r0[p] + (r1 ? r1[p] : 0.0) >= dcut)
                        pidx[np_act++] = p;
                if (np_act > 0 && np_act * 4 < np * 3)
                    compacted = 1;
            }
            if (compacted) {
                vals_t vc[2];
                double wc[CHUNK] _XC_ALIGN;
                for (int64_t q = 0; q < np_act; q++)
                    wc[q] = w[pidx[q]];
                for (int64_t sp = 0; sp < nspin; sp++) {
                    for (int64_t q = 0; q < np_act; q++)
                        vc[sp].rho[q] = v[sp].rho[pidx[q]];
                    if (level >= GGA)
                        for (int a = 0; a < 3; a++)
                            for (int64_t q = 0; q < np_act; q++)
                                vc[sp].grad[a][q] = v[sp].grad[a][pidx[q]];
                    if (level == MGGA)
                        for (int64_t q = 0; q < np_act; q++)
                            vc[sp].tau[q] = v[sp].tau[pidx[q]];
                }
                deriv_t d;
                blk_xcfun(job->xc, &job->k, nspin, level, np_act, vc, &d);
                for (int64_t q = 0; q < np_act; q++) {
                    const double t = vc[0].rho[q] + (nspin == 2 ? vc[1].rho[q] : 0.0);
                    const double wt = wc[q] * t;
                    blk_e += wt * d.exc[q];
                    blk_n += wt;
                }
                for (int64_t sp = 0; sp < nspin; sp++) {
                    wtd_t wtmp;
                    blk_wts(nspin, sp, level, np_act, wc, &d, vc, &wtmp);
                    memset(wnew[sp].v0, 0, (size_t)np * sizeof(double));
                    for (int64_t q = 0; q < np_act; q++)
                        wnew[sp].v0[pidx[q]] = wtmp.v0[q];
                    if (level >= GGA) {
                        for (int a = 0; a < 3; a++) {
                            memset(wnew[sp].vg[a], 0, (size_t)np * sizeof(double));
                            for (int64_t q = 0; q < np_act; q++)
                                wnew[sp].vg[a][pidx[q]] = wtmp.vg[a][q];
                        }
                    }
                    if (level == MGGA) {
                        memset(wnew[sp].vt, 0, (size_t)np * sizeof(double));
                        for (int64_t q = 0; q < np_act; q++)
                            wnew[sp].vt[pidx[q]] = wtmp.vt[q];
                    }
                }
            } else {
                deriv_t d;
                blk_xcfun(job->xc, &job->k, nspin, level, np, v, &d);
                const double *restrict exc = d.exc;
                for (int64_t p = 0; p < np; p++) {
                    const double t = r0[p] + (r1 ? r1[p] : 0.0);
                    if (t >= dcut) {
                        const double wt = w[p] * t;
                        blk_e += wt * exc[p];
                        blk_n += wt;
                    }
                }
                for (int64_t sp = 0; sp < nspin; sp++) {
                    blk_wts(nspin, sp, level, np, w, &d, v, &wnew[sp]);
                    if (rmin < dcut) {
                        for (int64_t p = 0; p < np; p++) {
                            if (r0[p] + (r1 ? r1[p] : 0.0) < dcut) {
                                wnew[sp].v0[p] = 0.0;
                                if (level >= GGA)
                                    wnew[sp].vg[0][p] = wnew[sp].vg[1][p] = wnew[sp].vg[2][p] = 0.0;
                                if (level == MGGA)
                                    wnew[sp].vt[p] = 0.0;
                            }
                        }
                    }
                }
            }
        } else {
            for (int64_t sp = 0; sp < nspin; sp++) {
                memset(wnew[sp].v0, 0, (size_t)np * sizeof(double));
                if (level >= GGA)
                    for (int a = 0; a < 3; a++) memset(wnew[sp].vg[a], 0, (size_t)np * sizeof(double));
                if (level == MGGA)
                    memset(wnew[sp].vt, 0, (size_t)np * sizeof(double));
            }
        }
        inc->blk_exc[blk] = blk_e;
        inc->blk_nel[blk] = blk_n;
        pair_add(&energy, blk_e);
        pair_add(&electrons, blk_n);
        if (!inc_mode) {
            for (int64_t sp = 0; sp < nspin; sp++) {
                memcpy(inc->wv0_prev + sp * npt + p0, wnew[sp].v0, (size_t)np * sizeof(double));
                wuse[sp] = wnew[sp];
                if (level >= GGA)
                    for (int a = 0; a < 3; a++)
                        memcpy(inc->wvg_prev + (sp * 3 + a) * npt + p0, wnew[sp].vg[a], (size_t)np * sizeof(double));
                if (level == MGGA)
                    memcpy(inc->wvt_prev + sp * npt + p0, wnew[sp].vt, (size_t)np * sizeof(double));
            }
            if (rmax < dcut)
                continue;
        } else {
            double dw_max = 0.0;
            for (int64_t sp = 0; sp < nspin; sp++) {
                const double *p0v = inc->wv0_prev + sp * npt + p0;
                for (int64_t p = 0; p < np; p++) {
                    const double dv0 = wnew[sp].v0[p] - p0v[p];
                    wuse[sp].v0[p] = dv0;
                    const double av = fabs(dv0);
                    if (av > dw_max) dw_max = av;
                }
                if (level >= GGA) {
                    for (int a = 0; a < 3; a++) {
                        const double *pgv = inc->wvg_prev + (sp * 3 + a) * npt + p0;
                        for (int64_t p = 0; p < np; p++) {
                            const double dvg = wnew[sp].vg[a][p] - pgv[p];
                            wuse[sp].vg[a][p] = dvg;
                            const double av = fabs(dvg);
                            if (av > dw_max) dw_max = av;
                        }
                    }
                }
                if (level == MGGA) {
                    const double *ptv = inc->wvt_prev + sp * npt + p0;
                    for (int64_t p = 0; p < np; p++) {
                        const double dvt = wnew[sp].vt[p] - ptv[p];
                        wuse[sp].vt[p] = dvt;
                        const double av = fabs(dvt);
                        if (av > dw_max) dw_max = av;
                    }
                }
            }
            if (dw_max * pmax * pmax * (double)np < _XC_INC_DW_CUT)
                continue;
            for (int64_t sp = 0; sp < nspin; sp++) {
                memcpy(inc->wv0_prev + sp * npt + p0, wnew[sp].v0, (size_t)np * sizeof(double));
                if (level >= GGA)
                    for (int a = 0; a < 3; a++)
                        memcpy(inc->wvg_prev + (sp * 3 + a) * npt + p0, wnew[sp].vg[a], (size_t)np * sizeof(double));
                if (level == MGGA)
                    memcpy(inc->wvt_prev + sp * npt + p0, wnew[sp].vt, (size_t)np * sizeof(double));
            }
        }
        vpot_inc_accum_blk(job, &e, &s, zmax_buf, phi, n, na, np, (int)nspin, level, sym_lower,
            inc_mode ? _XC_VPOT_INC_ROW_CUT : _XC_VPOT_ROW_CUT, wuse, z, vsub, mine);
    }
    job->sums[GDFT_PAD_DBL * thr] = pair_total(&energy);
    job->sums[GDFT_PAD_DBL * thr + 1] = pair_total(&electrons);
}

int gdft_xc_vpot_inc_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid,
    const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin, int level,
    const double *dens, const double *const *occ_ptrs, const int64_t *restrict nocc, double dens_cut,
    int inc_max, gdft_xc_inc *inc, int nthreads, double *vpot, double *tot) {
    if (!inc || !inc->d_prev || !inc->v_prev || !inc->wv0_prev
        || !inc->blk_exc || !inc->blk_nel || !inc->blk_pmax || !inc->blk_dd)
        return gdft_xc_vpot_cut(basis, grid, xc, blas, nspin, level, dens, occ_ptrs, nocc, dens_cut, nthreads, vpot, tot);
    GDFT_SPAN_FN("xc");
    const int64_t n = basis->nao, n2 = n * n, npt = grid->nblk > 0 ? grid->blks[grid->nblk] : 0;
    const int64_t stride = gdft_pad_dbl(nspin * n2);
    const int order = level ? 1 : 0;
    int64_t max_na = 0, max_np = 0;
    int any_uncached = 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t na = grid->act[blk];
        const int64_t np = grid->blks[blk + 1] - grid->blks[blk];
        if (na > max_na) max_na = na;
        if (np > max_np) max_np = np;
        if (na > 0 && (!grid->cache || order > grid->cache_ord || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    if (n == 0 || max_na == 0 || max_np == 0 || npt == 0) {
        if (n > 0)
            memset(vpot, 0, (size_t)(nspin * n2) * sizeof(double));
        tot[0] = tot[1] = 0.0;
        return 0;
    }
    const gdft_mark lmark = gdft_arena_mark();
    const int lim = inc_max > 0 ? inc_max : 16;
    int inc_mode = (inc->valid && inc->n == n && inc->nspin == (int)nspin && inc->level == level
        && inc->npt == npt && inc->nblk == grid->nblk && inc->steps < lim);
    double *dd_row_max = NULL;
    if (inc_mode) {
        dd_row_max = gdft_take_zeros((size_t)n * sizeof(double));
        if (!dd_row_max) {
            gdft_arena_free(lmark);
            return 1;
        }
        double dd_max = 0.0;
        for (int64_t sp = 0; sp < nspin; sp++) {
            const double *ds = dens + sp * n2, *dp = inc->d_prev + sp * n2;
            for (int64_t i = 0; i < n; i++) {
                double mx = dd_row_max[i];
                for (int64_t j = 0; j < n; j++) {
                    const double av = fabs(ds[i * n + j] - dp[i * n + j]);
                    if (av > mx) mx = av;
                }
                dd_row_max[i] = mx;
                if (mx > dd_max) dd_max = mx;
            }
        }
        if (dd_max > 0.25)
            inc_mode = 0;
    }
    double *parts = gdft_take((size_t)nthreads * (size_t)stride * sizeof(double));
    double sums_stk[GDFT_PAD_DBL * _XC_THR_CAP];
    const int64_t nsum = (int64_t)GDFT_PAD_DBL * nthreads;
    double *sums = nthreads <= _XC_THR_CAP ? sums_stk : (double *)gdft_take((size_t)nsum * sizeof(double));
    double *d_row_max = gdft_take((size_t)n * sizeof(double));
    if (!parts || !sums || !d_row_max) {
        gdft_arena_free(lmark);
        return 1;
    }
    memset(sums, 0, (size_t)nsum * sizeof(double));
    double d_max = xc_row_absmax(dens, n, n, d_row_max);
    if (nspin == 2) {
        for (int64_t i = 0; i < n; i++) {
            const double *restrict row = dens + n2 + i * n;
            double mx = d_row_max[i];
            for (int64_t j = 0; j < n; j++) {
                const double av = fabs(row[j]);
                if (av > mx) mx = av;
            }
            d_row_max[i] = mx;
            if (mx > d_max) d_max = mx;
        }
    }
    const double *loc_ptrs[2] = { NULL, NULL };
    int64_t loc_nocc[2] = { 0, 0 };
    const double *const *use_occ = occ_ptrs;
    const int64_t *use_nocc = nocc;
    if (n > 0) {
        const int64_t max_dr = (n * _XC_PAIR_OCC_NUM) / _XC_PAIR_OCC_DEN;
        int64_t tot_loc = 0;
        for (int64_t sp = 0; sp < nspin; sp++) {
            if (occ_ptrs && nocc && occ_ptrs[sp] && nocc[sp] > 0 && nocc[sp] <= n)
                tot_loc += n * nocc[sp];
            else if (dens && max_dr > 0)
                tot_loc += n * max_dr;
        }
        double *lbuf = tot_loc > 0 ? gdft_take((size_t)tot_loc * sizeof(double)) : NULL;
        if (lbuf) {
            int64_t off = 0, any_loc = 0;
            for (int64_t sp = 0; sp < nspin; sp++) {
                if (occ_ptrs && nocc && occ_ptrs[sp] && nocc[sp] > 0 && nocc[sp] <= n) {
                    const int64_t r = localize_occ_chol(blas, n, nocc[sp], occ_ptrs[sp], lbuf + off);
                    loc_ptrs[sp] = r > 0 ? (lbuf + off) : occ_ptrs[sp];
                    loc_nocc[sp] = r > 0 ? r : nocc[sp];
                    any_loc = 1;
                    off += n * nocc[sp];
                } else if (dens && max_dr > 0) {
                    const int64_t r = localize_dens_chol(n, dens + sp * n2, max_dr, lbuf + off);
                    if (r > 0) { loc_ptrs[sp] = lbuf + off; loc_nocc[sp] = r; any_loc = 1; }
                    off += n * max_dr;
                }
            }
            if (any_loc) { use_occ = loc_ptrs; use_nocc = loc_nocc; }
        }
    }
    pass_inc_t ijob = {
        .base = { .basis = basis, .grid = grid, .xc = xc, .blas = blas, .k = consts(), .nmat = nspin,
            .level = level, .dens = dens, .d_row_max = d_row_max, .d_max = d_max, .occ = use_occ,
            .nocc = use_nocc, .parts = parts, .sums = sums, .stride = stride, .max_na = max_na,
            .max_np = max_np, .dens_cut = dens_cut > 0.0 ? dens_cut : _XC_DENS_CUT,
            .any_uncached = any_uncached, .failed = 0 },
        .inc = inc,
        .dd_row_max = dd_row_max,
        .inc_mode = inc_mode
    };
    if (use_occ && use_nocc && n > 0) {
        int64_t tot_w = 0, nw[2] = { 0, 0 };
        for (int64_t sp = 0; sp < nspin; sp++) {
            if (use_occ[sp] && use_nocc[sp] > 0) {
                nw[sp] = (use_nocc[sp] + 63) >> 6;
                tot_w += n * nw[sp];
            }
        }
        uint64_t *mbuf = tot_w > 0 ? gdft_take((size_t)tot_w * sizeof(uint64_t)) : NULL;
        if (mbuf) {
            int64_t moff = 0;
            for (int64_t sp = 0; sp < nspin; sp++) {
                if (nw[sp] > 0) {
                    occ_build_mask(n, use_nocc[sp], use_occ[sp], _XC_OCC_CUT, mbuf + moff);
                    ijob.base.occ_mask[sp] = mbuf + moff;
                    ijob.base.occ_nwords[sp] = nw[sp];
                    moff += n * nw[sp];
                }
            }
        }
    }
    inc->npt = npt;
    inc->nblk = grid->nblk;
    run_pass(&ijob.base, nthreads, vpot_inc_wrk);
    if (!ijob.base.failed) {
        vpot_reduce_sym(vpot, parts, nspin, n, stride, blas->dsyrk != NULL, nthreads);
        if (inc_mode) {
#pragma omp simd
            for (int64_t i = 0; i < nspin * n2; i++)
                vpot[i] += inc->v_prev[i];
            inc->steps++;
        } else {
            inc->valid = 1;
            inc->steps = 0;
            inc->n = n;
            inc->nspin = (int)nspin;
            inc->level = level;
            inc->npt = npt;
            inc->nblk = grid->nblk;
        }
        memcpy(inc->d_prev, dens, (size_t)(nspin * n2) * sizeof(double));
        memcpy(inc->v_prev, vpot, (size_t)(nspin * n2) * sizeof(double));
        tot[0] = tot[1] = 0.0;
        for (int t = 0; t < nthreads; t++) {
            tot[0] += sums[GDFT_PAD_DBL * t];
            tot[1] += sums[GDFT_PAD_DBL * t + 1];
        }
    }
    gdft_arena_free(lmark);
    return ijob.base.failed;
}

int gdft_xc_vpot(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin,
    int level, const double *dens, const double *const *occ_ptrs, const int64_t *restrict nocc,
    int nthreads, double *vpot, double *tot) {
    return gdft_xc_vpot_cut(basis, grid, xc, blas, nspin, level, dens, occ_ptrs, nocc, _XC_DENS_CUT, nthreads, vpot, tot);
}

static void integ_wrk(void *ctx, int thr) {
    pass_t *job = ctx;
    const gdft_xcgrid *grid = job->grid;
    const int64_t n = job->basis->nao, n2 = n * n, npt = grid->blks[grid->nblk];
    const int level = job->level, order = level ? 1 : 0;
    double *mine = job->parts + (size_t)thr * job->stride;
    memset(mine, 0, (size_t)job->stride * sizeof(double));
    eval_t e;
    double *z = fscr(0, (level == MGGA ? 3 : 1) * n * CHUNK);
    double *vsub = fscr(1, n2);
    if (!eval_scr(&e, job->basis, order) || !z || !vsub) {
        job->failed = 1;
        return;
    }
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na, np;
        const double *phi = blk_bas(job->basis, grid, &e, blk, order, &na, &np);
        if (!phi)
            continue;
        const int64_t h0 = grid->blks[blk];
        for (int64_t m = 0; m < job->nmat; m++) {
            wtd_t wtd;
            field_wts(job->fields + m * 5 * npt, npt, h0, level, np, grid->wts + h0, &wtd);
            vpot_z_build(phi, na, np, level, &wtd, z);
            vpot_accum(job->blas, &e, phi, n, na, np, level, 0, &wtd, z, vsub, mine + m * n2);
        }
    }
}

/* Matrices sum_p w_p [v0 phi phi + vg . grad(phi phi) + vt/2 grad phi . grad phi] of fields (nmat, 5, npoint). */
int gdft_xc_integrate(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int64_t nmat, int level,
    const double *fields, int nthreads, double *out) {
    GDFT_SPAN_FN("xc");
    const int64_t n = basis->nao, n2 = n * n;
    const gdft_mark imk = gdft_arena_mark();
    double *parts = gdft_take((size_t)nthreads * (size_t)(nmat * n2) * sizeof(double));
    if (!parts) {
        gdft_arena_free(imk);
        return 1;
    }
    pass_t job = { .basis = basis, .grid = grid, .blas = blas, .nmat = nmat, .level = level, .fields = fields, .parts = parts, .stride = nmat * n2 };
    run_pass(&job, nthreads, integ_wrk);
    freduce(out, parts, nmat * n2, nthreads);
    gdft_arena_free(imk);
    for (int64_t m = 0; m < nmat; m++)
        gdft_symz(n, out + m * n2, 1.0, 1.0, 0, out + m * n2, nthreads);
    return job.failed;
}

/* Linear response of the XC potential in the occupied-orbital by atomic-orbital space.
 *
 * Per grid block the occupied orbitals psi (and their gradients) are formed once. A batch of trial vectors then needs
 * only the values of the trial orbitals a_i = sum_mu L_i,mu phi_mu on the block: the gradient of the density change is
 * sum_i grad psi_i a_i + sum_mu grad phi_mu M_mu with M = L^T psi, and the potential projection is
 * q0 phi^T + psi Z^T with q0_i = 2 s0 psi_i + s . grad psi_i and Z_mu = s . grad phi_mu. Each trial vector therefore
 * costs four matrix products of size (occupied, active, points) instead of the eight of a component-wise transform. */

typedef struct {
    const int64_t *no;
    int64_t cnt, nchan, most, bat, max_na, max_np;
    const double *const *occ, *const *left;
    const double *kernel;
    int64_t off[3];
} resp_t;

typedef struct {
    pass_t pass;
    resp_t r;
    int64_t next;
} resp_job_t;

/* Scan block kernel [h0..h0+np) with weights w[0..np), build active-point map pidx, and pack
 * weighted kernel ksub[(u * dim + v) * np_out + q] = half_u * w[p] * kernel[(u * dim + v) * npt + h0 + p].
 * Returns np_out (0 if the entire block has zero kernel or weight, < np when compacted, np otherwise). */
static int64_t resp_pack_kernel(int64_t dim, int64_t nc, int64_t np, int64_t h0, int64_t npt, int pack_full,
    const double *restrict kernel, const double *restrict w, double *restrict ksub, int64_t *restrict pidx) {
    double ksum[CHUNK] _XC_ALIGN;
    memset(ksum, 0, (size_t)np * sizeof(double));
    const int64_t d2 = dim * dim;
    for (int64_t uv = 0; uv < d2; uv++) {
        const double *restrict slab = kernel + uv * npt + h0;
        SIMD for (int64_t p = 0; p < np; p++) ksum[p] += fabs(slab[p]);
    }
    int64_t np_act = 0;
    for (int64_t p = 0; p < np; p++) {
        if (ksum[p] > 0.0 && w[p] != 0.0)
            pidx[np_act++] = p;
    }
    if (np_act == 0)
        return 0;
    const int compact = (np_act * 4 < np * 3);
    if (!compact && !pack_full)
        return np;
    const int64_t n_out = compact ? np_act : np;
    for (int64_t u = 0; u < dim; u++) {
        const double half = (u % nc == 0) ? 0.5 : 1.0;
        for (int64_t v = 0; v < dim; v++) {
            const double *restrict src = kernel + (u * dim + v) * npt + h0;
            double *restrict dst = ksub + (u * dim + v) * n_out;
            if (compact) {
                for (int64_t q = 0; q < np_act; q++) {
                    const int64_t p = pidx[q];
                    dst[q] = half * w[p] * src[p];
                }
            } else {
                SIMD for (int64_t p = 0; p < np; p++)
                    dst[p] = half * w[p] * src[p];
            }
        }
    }
    return n_out;
}

static void resp_apply_direct(int64_t dim, int64_t nc, int64_t span, int64_t np, int64_t h0, int64_t npt,
    const double *restrict kernel, const double *restrict w, const double *restrict drho, double *restrict vpot) {
    for (int64_t t = 0; t < span; t++) {
        for (int64_t u = 0; u < dim; u++) {
            const double half = (u % nc == 0) ? 0.5 : 1.0;
            const int64_t u_at = ((u / nc) * span + t) * nc + (u % nc);
            double *restrict y = vpot + u_at * np;
            const double *restrict k0 = kernel + (u * dim) * npt + h0;
            const double *restrict x0 = drho + (t * nc) * np;
            SIMD for (int64_t p = 0; p < np; p++) y[p] = k0[p] * x0[p];
            for (int64_t v = 1; v < dim; v++) {
                const int64_t v_at = ((v / nc) * span + t) * nc + (v % nc);
                const double *restrict kv = kernel + (u * dim + v) * npt + h0;
                const double *restrict xv = drho + v_at * np;
                SIMD for (int64_t p = 0; p < np; p++) y[p] += kv[p] * xv[p];
            }
            SIMD for (int64_t p = 0; p < np; p++) y[p] *= half * w[p];
        }
    }
}

static void resp_compact_phi(const double *src, int64_t nphi, int64_t na, int64_t np,
    const int64_t *restrict pidx, int64_t np_act, double *dst) {
    const int64_t rows = nphi * na;
    for (int64_t r = 0; r < rows; r++) {
        const double *s = src + r * np;
        double *d = dst + r * np_act;
        for (int64_t q = 0; q < np_act; q++)
            d[q] = s[pidx[q]];
    }
}

static void resp_apply_ksub(int64_t dim, int64_t nc, int64_t span, int64_t np,
    const double *restrict ksub, const double *restrict drho, double *restrict vpot) {
    for (int64_t t = 0; t < span; t++) {
        for (int64_t u = 0; u < dim; u++) {
            const int64_t u_at = ((u / nc) * span + t) * nc + (u % nc);
            double *restrict y = vpot + u_at * np;
            const double *restrict k0 = ksub + (u * dim) * np;
            const double *restrict x0 = drho + (t * nc) * np;
            SIMD for (int64_t p = 0; p < np; p++) y[p] = k0[p] * x0[p];
            for (int64_t v = 1; v < dim; v++) {
                const int64_t v_at = ((v / nc) * span + t) * nc + (v % nc);
                const double *restrict kv = ksub + (u * dim + v) * np;
                const double *restrict xv = drho + v_at * np;
                SIMD for (int64_t p = 0; p < np; p++) y[p] += kv[p] * xv[p];
            }
        }
    }
}

static void resp_occ_dens1(int64_t o, int64_t np, const double *restrict a, const double *restrict p0, double *restrict out) {
    int64_t i = 0;
    for (; i + 4 <= o; i += 4) {
        const double *restrict a0 = a + i * np, *restrict a1 = a0 + np, *restrict a2 = a1 + np, *restrict a3 = a2 + np;
        const double *restrict b0 = p0 + i * np, *restrict b1 = b0 + np, *restrict b2 = b1 + np, *restrict b3 = b2 + np;
        SIMD for (int64_t x = 0; x < np; x++)
            out[x] += a0[x] * b0[x] + a1[x] * b1[x] + a2[x] * b2[x] + a3[x] * b3[x];
    }
    for (; i < o; i++) {
        const double *restrict a0 = a + i * np, *restrict b0 = p0 + i * np;
        SIMD for (int64_t x = 0; x < np; x++) out[x] += a0[x] * b0[x];
    }
}

/* Fused 4-component accumulation: d[k][p] += sum_i a[i][p] * psi[k][i][p] for k = 0..3. */
static void resp_occ_dens4(int64_t o, int64_t np, const double *restrict a, const double *restrict psi, double *restrict d) {
    double *restrict d0 = d, *restrict dx = d + np, *restrict dy = d + 2 * np, *restrict dz = d + 3 * np;
    const int64_t cs = o * np;
    const double *restrict px = psi + cs, *restrict py = psi + 2 * cs, *restrict pz = psi + 3 * cs;
    int64_t i = 0;
    for (; i + 4 <= o; i += 4) {
        const double *restrict a0 = a + i * np, *restrict a1 = a0 + np, *restrict a2 = a1 + np, *restrict a3 = a2 + np;
        const double *restrict p0 = psi + i * np, *restrict p1 = p0 + np, *restrict p2 = p1 + np, *restrict p3 = p2 + np;
        const double *restrict x0 = px + i * np, *restrict x1 = x0 + np, *restrict x2 = x1 + np, *restrict x3 = x2 + np;
        const double *restrict y0 = py + i * np, *restrict y1 = y0 + np, *restrict y2 = y1 + np, *restrict y3 = y2 + np;
        const double *restrict z0 = pz + i * np, *restrict z1 = z0 + np, *restrict z2 = z1 + np, *restrict z3 = z2 + np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double v0 = a0[p], v1 = a1[p], v2 = a2[p], v3 = a3[p];
            d0[p] += v0 * p0[p] + v1 * p1[p] + v2 * p2[p] + v3 * p3[p];
            dx[p] += v0 * x0[p] + v1 * x1[p] + v2 * x2[p] + v3 * x3[p];
            dy[p] += v0 * y0[p] + v1 * y1[p] + v2 * y2[p] + v3 * y3[p];
            dz[p] += v0 * z0[p] + v1 * z1[p] + v2 * z2[p] + v3 * z3[p];
        }
    }
    for (; i < o; i++) {
        const double *restrict a0 = a + i * np;
        const double *restrict p0 = psi + i * np, *restrict x0 = px + i * np, *restrict y0 = py + i * np, *restrict z0 = pz + i * np;
        SIMD for (int64_t p = 0; p < np; p++) {
            const double v0 = a0[p];
            d0[p] += v0 * p0[p];
            dx[p] += v0 * x0[p];
            dy[p] += v0 * y0[p];
            dz[p] += v0 * z0[p];
        }
    }
}

/* q_i[p] = sx[p] * psx[i,p] + sy[p] * psy[i,p] + sz[p] * psz[i,p]. */
static void resp_occ_grad_dot(int64_t o, int64_t np, const double *restrict sg, const double *restrict psg, double *restrict q) {
    const double *restrict sx = sg, *restrict sy = sg + np, *restrict sz = sg + 2 * np;
    const int64_t cs = o * np;
    for (int64_t i = 0; i < o; i++) {
        double *restrict out = q + i * np;
        const double *restrict px = psg + i * np, *restrict py = px + cs, *restrict pz = py + cs;
        SIMD for (int64_t p = 0; p < np; p++)
            out[p] = sx[p] * px[p] + sy[p] * py[p] + sz[p] * pz[p];
    }
}

/* q_i[p] = 2 s0[p] psi_i[p] + sx[p] psx_i[p] + sy[p] psy_i[p] + sz[p] psz_i[p]. */
static void resp_occ_wts(int ncomp, int64_t o, int64_t np, const double *restrict s, const double *restrict psi, double *restrict q) {
    for (int64_t i = 0; i < o; i++) {
        double *restrict out = q + i * np;
        const double *restrict p0 = psi + i * np;
        if (ncomp == 1) {
            SIMD for (int64_t p = 0; p < np; p++) out[p] = 2.0 * s[p] * p0[p];
            continue;
        }
        const double *restrict sx = s + np, *restrict sy = s + 2 * np, *restrict sz = s + 3 * np;
        const double *restrict px = psi + (o + i) * np, *restrict py = psi + (2 * o + i) * np;
        const double *restrict pz = psi + (3 * o + i) * np;
        SIMD for (int64_t p = 0; p < np; p++)
            out[p] = 2.0 * s[p] * p0[p] + sx[p] * px[p] + sy[p] * py[p] + sz[p] * pz[p];
    }
}

static void resp_occ_scl(int64_t o, int64_t np, const double *restrict s, const double *restrict psi, double *restrict q) {
    for (int64_t i = 0; i < o; i++) {
        double *restrict out = q + i * np;
        const double *restrict p0 = psi + i * np;
        SIMD for (int64_t p = 0; p < np; p++) out[p] = s[p] * p0[p];
    }
}

/* Vectorized z[mu, p] = v0[p] * phi[mu, p] + vx[p] * phix[mu, p] + vy[p] * phiy[mu, p] + vz[p] * phiz[mu, p]. */
static void resp_z_build(const double *phi, int64_t na, int64_t np, int gga, const double *restrict v0,
    const double *restrict vx, const double *restrict vy, const double *restrict vz, double *restrict z) {
    if (!gga) {
        for (int64_t i = 0; i < na; i++) {
            double *restrict zr = z + i * np;
            const double *restrict p0 = phi + i * np;
            SIMD for (int64_t p = 0; p < np; p++) zr[p] = v0[p] * p0[p];
        }
        return;
    }
    const int64_t cs = na * np;
    int64_t i = 0;
    for (; i + 2 <= na; i += 2) {
        double *restrict zr0 = z + i * np, *restrict zr1 = zr0 + np;
        const double *restrict p0 = phi + i * np, *restrict p1 = p0 + np;
        const double *restrict gx0 = p0 + cs, *restrict gx1 = p1 + cs;
        const double *restrict gy0 = gx0 + cs, *restrict gy1 = gx1 + cs;
        const double *restrict gz0 = gy0 + cs, *restrict gz1 = gy1 + cs;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; p + 4 <= np; p += 4) {
            const float64x2_t ha = vld1q_f64(v0 + p), hb = vld1q_f64(v0 + p + 2);
            const float64x2_t xa = vld1q_f64(vx + p), xb = vld1q_f64(vx + p + 2);
            const float64x2_t ya = vld1q_f64(vy + p), yb = vld1q_f64(vy + p + 2);
            const float64x2_t za = vld1q_f64(vz + p), zb = vld1q_f64(vz + p + 2);
            float64x2_t a0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(ha, vld1q_f64(p0 + p)), xa, vld1q_f64(gx0 + p)), ya, vld1q_f64(gy0 + p)), za, vld1q_f64(gz0 + p));
            float64x2_t b0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(hb, vld1q_f64(p0 + p + 2)), xb, vld1q_f64(gx0 + p + 2)), yb, vld1q_f64(gy0 + p + 2)), zb, vld1q_f64(gz0 + p + 2));
            float64x2_t a1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(ha, vld1q_f64(p1 + p)), xa, vld1q_f64(gx1 + p)), ya, vld1q_f64(gy1 + p)), za, vld1q_f64(gz1 + p));
            float64x2_t b1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(hb, vld1q_f64(p1 + p + 2)), xb, vld1q_f64(gx1 + p + 2)), yb, vld1q_f64(gy1 + p + 2)), zb, vld1q_f64(gz1 + p + 2));
            vst1q_f64(zr0 + p, a0); vst1q_f64(zr0 + p + 2, b0);
            vst1q_f64(zr1 + p, a1); vst1q_f64(zr1 + p + 2, b1);
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; p + 4 <= np; p += 4) {
            const __m256d h = _mm256_loadu_pd(v0 + p), x = _mm256_loadu_pd(vx + p);
            const __m256d y = _mm256_loadu_pd(vy + p), g = _mm256_loadu_pd(vz + p);
            __m256d r0 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz0 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy0 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx0 + p), _mm256_mul_pd(h, _mm256_loadu_pd(p0 + p)))));
            __m256d r1 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz1 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy1 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx1 + p), _mm256_mul_pd(h, _mm256_loadu_pd(p1 + p)))));
            _mm256_storeu_pd(zr0 + p, r0);
            _mm256_storeu_pd(zr1 + p, r1);
        }
#endif
        for (; p < np; p++) {
            const double hp = v0[p], xp = vx[p], yp = vy[p], zp = vz[p];
            zr0[p] = hp * p0[p] + xp * gx0[p] + yp * gy0[p] + zp * gz0[p];
            zr1[p] = hp * p1[p] + xp * gx1[p] + yp * gy1[p] + zp * gz1[p];
        }
    }
    for (; i < na; i++) {
        double *restrict zr = z + i * np;
        const double *restrict p0 = phi + i * np;
        const double *restrict gx = p0 + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
        SIMD for (int64_t p = 0; p < np; p++)
            zr[p] = v0[p] * p0[p] + vx[p] * gx[p] + vy[p] * gy[p] + vz[p] * gz[p];
    }
}

static void resp_z_scan(const double *phi, int64_t na, int64_t np, int gga, const double *restrict v0,
    const double *restrict vx, const double *restrict vy, const double *restrict vz,
    double *restrict z, double *restrict pmax, double *restrict zmax, int accum);

static void resp_wrk(void *ctx, int thr) {
    resp_job_t *job = ctx;
    const gdft_xcbas *b = job->pass.basis;
    const gdft_xcgrid *grid = job->pass.grid;
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0;
    const resp_t *r = &job->r;
    const int64_t nchan = r->nchan, count = r->cnt, most = r->most, batch = r->bat;
    const int64_t n = b->nao, nc = level == 2 ? 5 : (gga ? 4 : 1), nphi = gga ? 4 : 1, dim = nc * nchan;
    const int64_t max_na = r->max_na, max_np = r->max_np, rows = batch * most;
    const int64_t *no = r->no, *offs = r->off;
    double *mine = (double *)job->pass.parts + (size_t)thr * job->pass.stride;
    memset(mine, 0, (size_t)job->pass.stride * sizeof(double));
    eval_t e;
    const int64_t a_cap = (level == 2 ? nphi : 1) * rows * max_np;
    const int64_t lt_cap = (level == 1) ? batch * max_na * most : 0;
    const int64_t mz_cap = (level == 1) ? batch * max_na * max_np : 0;
    const int64_t kv_cap = nchan * nc * batch * max_np;
    const int64_t ksub_cap = dim * dim * max_np;
    const int64_t zscr = (level == 1) ? 3 * max_na : 0;
    const int64_t work = most * max_na + nchan * nphi * most * max_np + 2 * rows * max_na
        + lt_cap + a_cap + mz_cap + 2 * kv_cap + ksub_cap + zscr;
    const int64_t eneed = eval_scr_need(b, gga, max_na, max_np, job->pass.any_uncached);
    double *base = fscr(0, work + eneed);
    if (!base) {
        job->pass.failed = 1;
        return;
    }
    eval_scr_bind(&e, base + work, b, gga, max_na, max_np, job->pass.any_uncached);
    double *csub = base;
    double *psi = csub + most * max_na;
    double *lsub = psi + nchan * nphi * most * max_np;
    double *rsub = lsub + rows * max_na;
    double *lt = rsub + rows * max_na;
    double *a = lt + lt_cap;
    double *mz = a + a_cap;
    double *drho = mz + mz_cap;
    double *vpot = drho + kv_cap;
    double *ksub = vpot + kv_cap;
    double *pmax = ksub + ksub_cap;
    double *zmax = pmax + max_na;
    int64_t *ridx = (int64_t *)(zmax + max_na);
    const int64_t npt = grid->blks[grid->nblk];
    int64_t pidx[CHUNK];
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na = grid->act[blk];
        int64_t np = grid->blks[blk + 1] - grid->blks[blk];
        if (na == 0 || np == 0)
            continue;
        const int64_t h0 = grid->blks[blk];
        const int64_t np_use = resp_pack_kernel(dim, nc, np, h0, npt, count > 2, r->kernel, grid->wts + h0, ksub, pidx);
        if (np_use == 0)
            continue;
        const double *phi = blk_bas(b, grid, &e, blk, gga, &na, &np);
        if (!phi)
            continue;
        if (np_use < np) {
            resp_compact_phi(phi, nphi, na, np, pidx, np_use, e.phi);
            phi = e.phi;
        }
        const int64_t cs = na * np_use;
        for (int64_t c = 0; c < nchan; c++) {
            const int64_t o = no[c];
            if (o == 0)
                continue;
            occ_rows(e.fns, na, o, r->occ[c], csub);
            for (int64_t k = 0; k < nphi; k++)
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, np_use, na, 1.0, csub, o, phi + k * cs, np_use, 0.0,
                    psi + (c * nphi * most + k * o) * np_use, np_use);
        }
        for (int64_t t0 = 0; t0 < count; t0 += batch) {
            const int64_t span = count - t0 < batch ? count - t0 : batch;
            memset(drho, 0, (size_t)(nchan * nc * span * np_use) * sizeof(double));
            for (int64_t c = 0; c < nchan; c++) {
                const int64_t o = no[c], mrows = span * o;
                if (o == 0)
                    continue;
                const double *ps = psi + c * nphi * most * np_use;
                double lmax = 0.0;
                for (int64_t t = 0; t < mrows; t++) {
                    double *restrict dst = lsub + t * na;
                    gather_cols(e.fns, na, r->left[c] + (t0 * o + t) * n, dst);
                    for (int64_t mu = 0; mu < na; mu++) {
                        const double av = fabs(dst[mu]);
                        if (av > lmax) lmax = av;
                    }
                }
                if (lmax < _XC_RHO_SKIP)
                    continue;
                if (level == 1) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np_use, na, 1.0, lsub, na, phi, np_use, 0.0, a, np_use);
                    for (int64_t t = 0; t < span; t++)
                        resp_occ_dens4(o, np_use, a + t * o * np_use, ps, drho + (c * span + t) * 4 * np_use);
                    if (span == 1) {
                        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, np_use, o, 1.0, lsub, na, ps, np_use, 0.0, mz, np_use);
                    } else {
                        for (int64_t t = 0; t < span; t++) {
                            const double *restrict ls = lsub + t * o * na;
                            double *restrict ld = lt + t * na * o;
                            for (int64_t i = 0; i < o; i++)
                                for (int64_t mu = 0; mu < na; mu++)
                                    ld[mu * o + i] = ls[i * na + mu];
                        }
                        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, span * na, np_use, o, 1.0, lt, o, ps, np_use, 0.0, mz, np_use);
                    }
                    for (int64_t t = 0; t < span; t++) {
                        double *d = drho + (c * span + t) * 4 * np_use;
                        xc_gga_grad_accum(na, np_use, mz + t * cs, phi + cs, phi + 2 * cs, phi + 3 * cs,
                            d + np_use, d + 2 * np_use, d + 3 * np_use);
                    }
                } else if (level == 0) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np_use, na, 1.0, lsub, na, phi, np_use, 0.0, a, np_use);
                    for (int64_t t = 0; t < span; t++)
                        resp_occ_dens1(o, np_use, a + t * o * np_use, ps, drho + (c * span + t) * np_use);
                } else {
                    const int64_t alen = mrows * np_use;
                    for (int64_t k = 0; k < nphi; k++)
                        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np_use, na, 1.0, lsub, na, phi + k * cs, np_use,
                            0.0, a + k * alen, np_use);
                    for (int64_t t = 0; t < span; t++) {
                        double *d = drho + (c * span + t) * nc * np_use;
                        resp_occ_dens4(o, np_use, a + t * o * np_use, ps, d);
                        for (int64_t k = 1; k < 4; k++)
                            resp_occ_dens1(o, np_use, a + k * alen + t * o * np_use, ps, d + k * np_use);
                        for (int64_t k = 1; k < 4; k++)
                            resp_occ_dens1(o, np_use, a + k * alen + t * o * np_use, ps + k * o * np_use, d + 4 * np_use);
                        double *restrict dtau = d + 4 * np_use;
                        SIMD for (int64_t p = 0; p < np_use; p++) dtau[p] *= 0.5;
                    }
                }
            }
            if (count > 2 || np_use < np) resp_apply_ksub(dim, nc, span, np_use, ksub, drho, vpot); else resp_apply_direct(dim, nc, span, np_use, h0, npt, r->kernel, grid->wts + h0, drho, vpot);
            for (int64_t c = 0; c < nchan; c++) {
                const int64_t o = no[c], mrows = span * o;
                if (o == 0)
                    continue;
                const double *ps = psi + c * nphi * most * np_use;
                if (level == 1) {
                    for (int64_t t = 0; t < span; t++) {
                        const double *restrict s = vpot + (c * span + t) * 4 * np_use;
                        resp_occ_grad_dot(o, np_use, s + np_use, ps + o * np_use, a + t * o * np_use);
                        double s0_2[CHUNK] _XC_ALIGN;
                        SIMD for (int64_t p = 0; p < np_use; p++) s0_2[p] = 2.0 * s[p];
                        resp_z_scan(phi, na, np_use, 1, s0_2, s + np_use, s + 2 * np_use, s + 3 * np_use,
                            mz + t * cs, pmax, zmax, t > 0);
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np_use, 1.0, a, np_use, phi, np_use, 0.0, rsub, na);
                    double ps_top = 0.0;
                    for (int64_t ip = 0; ip < o * np_use; ip++) {
                        const double av = fabs(ps[ip]);
                        if (av > ps_top) ps_top = av;
                    }
                    const double zthr = _XC_VPOT_ROW_CUT / (double)np_use;
                    int64_t na_act = 0;
                    for (int64_t mu = 0; mu < na; mu++)
                        if (zmax[mu] * ps_top >= zthr)
                            ridx[na_act++] = mu;
                    if (na_act > 0) {
                        const int compact = na_act * 16 < na * 15;
                        const int64_t n_use = compact ? na_act : na;
                        if (compact) {
                            for (int64_t t = 0; t < span; t++) {
                                double *zd = mz + t * n_use * np_use;
                                const double *zs = mz + t * cs;
                                for (int64_t k = 0; k < n_use; k++) {
                                    const int64_t mu = ridx[k];
                                    if (zd + k * np_use != zs + mu * np_use)
                                        memmove(zd + k * np_use, zs + mu * np_use, (size_t)np_use * sizeof(double));
                                }
                            }
                        }
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, span * n_use, o, np_use, 1.0, mz, np_use, ps, np_use, 0.0, lt, o);
                        for (int64_t t = 0; t < span; t++) {
                            const double *restrict lt_t = lt + t * n_use * o;
                            double *restrict rs_t = rsub + t * o * na;
                            for (int64_t k = 0; k < n_use; k++) {
                                const int64_t mu = compact ? ridx[k] : k;
                                for (int64_t i = 0; i < o; i++)
                                    rs_t[i * na + mu] += lt_t[k * o + i];
                            }
                        }
                    }
                } else if (level == 0) {
                    for (int64_t t = 0; t < span; t++)
                        resp_occ_wts(1, o, np_use, vpot + (c * span + t) * np_use, ps, a + t * o * np_use);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np_use, 1.0, a, np_use, phi, np_use, 0.0, rsub, na);
                } else {
                    const int64_t alen = mrows * np_use;
                    for (int64_t t = 0; t < span; t++) {
                        const double *s = vpot + (c * span + t) * nc * np_use;
                        resp_occ_wts(4, o, np_use, s, ps, a + t * o * np_use);
                        for (int64_t k = 1; k < 4; k++)
                            resp_occ_scl(o, np_use, s + k * np_use, ps, a + k * alen + t * o * np_use);
                        const double *restrict vt = s + 4 * np_use;
                        for (int64_t k = 1; k < 4; k++) {
                            for (int64_t ii = 0; ii < o; ii++) {
                                double *restrict dst = a + k * alen + (t * o + ii) * np_use;
                                const double *restrict pk = ps + (k * o + ii) * np_use;
                                SIMD for (int64_t p = 0; p < np_use; p++) dst[p] += 0.5 * vt[p] * pk[p];
                            }
                        }
                    }
                    for (int64_t k = 0; k < nphi; k++)
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np_use, 1.0, a + k * alen, np_use, phi + k * cs,
                            np_use, k ? 1.0 : 0.0, rsub, na);
                }
                for (int64_t x = 0; x < mrows; x++)
                    add_cols(e.fns, na, rsub + x * na, mine + offs[c] + (t0 * o + x) * n);
            }
        }
    }
}

/* Linear response in the occupied-AO space.
 * For channel c: occupied[c] (n, no[c]), left[c] (count * no[c], n) holds b C_v^T, output[c] (count * no[c], n)
 * receives sum_p (2 s0 psi + s_a psi_a) phi + s_a psi phi_a (to be contracted with C_v by the caller).
 * kernel: (nc * nchannel, nc * nchannel, npoint), nc = 4 (GGA) or 1, at most two channels; maps (drho, dgrad) of all channels to the
 * (potential, vector) of all channels. Weights are applied here, the potential halved; batch is the number of trial
 * vectors streamed together. */
int gdft_xc_resp(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int gga, int64_t nchan,
    const double *const *occ_ptrs, const int64_t *restrict no, int64_t count, const double *const *left,
    const double *kernel, int nthreads, int64_t batch, double *const *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("count", count);
    const int64_t n = basis->nao;
    int64_t max_na = 0, max_np = 0;
    int any_uncached = 0;
    const int order = gga > 0 ? 1 : 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t na = grid->act[blk];
        if (na > max_na) max_na = na;
        const int64_t np = grid->blks[blk + 1] - grid->blks[blk];
        if (np > max_np) max_np = np;
        if (na > 0 && (!grid->cache || order > grid->cache_ord || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    resp_job_t job = { .pass = { .basis = basis, .grid = grid, .blas = blas, .level = gga, .any_uncached = any_uncached },
        .r = { .no = no, .cnt = count, .nchan = nchan, .occ = occ_ptrs, .left = left, .kernel = kernel,
            .bat = (batch > 0 && batch < count ? batch : count) > 32 ? 32 : (batch > 0 && batch < count ? batch : count), .max_na = max_na, .max_np = max_np } };
    for (int64_t c = 0; c < nchan; c++) {
        job.r.off[c + 1] = job.r.off[c] + count * no[c] * n;
        if (no[c] > job.r.most)
            job.r.most = no[c];
    }
    const int64_t tot = job.r.off[nchan];
    if (tot == 0 || max_na == 0 || max_np == 0) {
        for (int64_t c = 0; c < nchan; c++) {
            const int64_t len = job.r.off[c + 1] - job.r.off[c];
            if (len > 0)
                memset(out[c], 0, (size_t)len * sizeof(double));
        }
        return 0;
    }
    const gdft_mark rmk = gdft_arena_mark();
    job.pass.parts = gdft_take((size_t)nthreads * (size_t)tot * sizeof(double));
    job.pass.stride = tot;
    if (!job.pass.parts) {
        gdft_arena_free(rmk);
        return 1;
    }
    run_pass(&job.pass, nthreads, resp_wrk);
    const double *part = (const double *)job.pass.parts;
    for (int64_t c = 0; c < nchan; c++) {
        const int64_t start = job.r.off[c], len = job.r.off[c + 1] - start;
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("xc");
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < len; i++) {
                double sum = 0.0;
                for (int t = 0; t < nthreads; t++)
                    sum += part[t * tot + start + i];
                out[c][i] = sum;
            }
        }
    }
    gdft_arena_free(rmk);
    return job.pass.failed;
}

/* AO-basis linear response for symmetric transition densities sym (nspin, count, n, n). */
typedef struct {
    const double *sym, *kernel;
    int64_t cnt, bat, max_na, max_np;
    int ns;
} resp_ao_t;

typedef struct {
    pass_t pass;
    resp_ao_t r;
    int64_t next;
} resp_ao_job_t;

static void resp_z_scan(const double *phi, int64_t na, int64_t np, int gga, const double *restrict v0,
    const double *restrict vx, const double *restrict vy, const double *restrict vz, double *restrict z,
    double *restrict pmax, double *restrict zmax, int accum_max) {
    if (!gga) {
        for (int64_t i = 0; i < na; i++) {
            double *restrict zr = z + i * np;
            const double *restrict p0 = phi + i * np;
            double pm = accum_max ? pmax[i] : 0.0, zm = accum_max ? zmax[i] : 0.0;
            for (int64_t p = 0; p < np; p++) {
                const double vp = p0[p], zv = v0[p] * vp;
                zr[p] = zv;
                if (fabs(vp) > pm) pm = fabs(vp);
                if (fabs(zv) > zm) zm = fabs(zv);
            }
            pmax[i] = pm;
            zmax[i] = zm;
        }
        return;
    }
    const int64_t cs = na * np;
    int64_t i = 0;
    for (; i + 2 <= na; i += 2) {
        double *restrict zr0 = z + i * np, *restrict zr1 = zr0 + np;
        const double *restrict p0 = phi + i * np, *restrict p1 = p0 + np;
        const double *restrict gx0 = p0 + cs, *restrict gx1 = p1 + cs;
        const double *restrict gy0 = gx0 + cs, *restrict gy1 = gx1 + cs;
        const double *restrict gz0 = gy0 + cs, *restrict gz1 = gy1 + cs;
        double pm0 = accum_max ? pmax[i] : 0.0, zm0 = accum_max ? zmax[i] : 0.0;
        double pm1 = accum_max ? pmax[i + 1] : 0.0, zm1 = accum_max ? zmax[i + 1] : 0.0;
        int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float64x2_t vpm0 = vdupq_n_f64(pm0), vzm0 = vdupq_n_f64(zm0);
        float64x2_t vpm1 = vdupq_n_f64(pm1), vzm1 = vdupq_n_f64(zm1);
        for (; p + 2 <= np; p += 2) {
            const float64x2_t ha = vld1q_f64(v0 + p), xa = vld1q_f64(vx + p);
            const float64x2_t ya = vld1q_f64(vy + p), za = vld1q_f64(vz + p);
            const float64x2_t vp0 = vld1q_f64(p0 + p), vp1 = vld1q_f64(p1 + p);
            float64x2_t a0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(ha, vp0), xa, vld1q_f64(gx0 + p)), ya, vld1q_f64(gy0 + p)), za, vld1q_f64(gz0 + p));
            float64x2_t a1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(ha, vp1), xa, vld1q_f64(gx1 + p)), ya, vld1q_f64(gy1 + p)), za, vld1q_f64(gz1 + p));
            vst1q_f64(zr0 + p, a0);
            vst1q_f64(zr1 + p, a1);
            vpm0 = vmaxq_f64(vpm0, vabsq_f64(vp0));
            vzm0 = vmaxq_f64(vzm0, vabsq_f64(a0));
            vpm1 = vmaxq_f64(vpm1, vabsq_f64(vp1));
            vzm1 = vmaxq_f64(vzm1, vabsq_f64(a1));
        }
        pm0 = fmax(vgetq_lane_f64(vpm0, 0), vgetq_lane_f64(vpm0, 1));
        zm0 = fmax(vgetq_lane_f64(vzm0, 0), vgetq_lane_f64(vzm0, 1));
        pm1 = fmax(vgetq_lane_f64(vpm1, 0), vgetq_lane_f64(vpm1, 1));
        zm1 = fmax(vgetq_lane_f64(vzm1, 0), vgetq_lane_f64(vzm1, 1));
#elif defined(__AVX2__) && defined(__FMA__)
        const __m256d amask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
        __m256d vpm0 = _mm256_set1_pd(pm0), vzm0 = _mm256_set1_pd(zm0);
        __m256d vpm1 = _mm256_set1_pd(pm1), vzm1 = _mm256_set1_pd(zm1);
        for (; p + 4 <= np; p += 4) {
            const __m256d h = _mm256_loadu_pd(v0 + p), x = _mm256_loadu_pd(vx + p);
            const __m256d y = _mm256_loadu_pd(vy + p), g = _mm256_loadu_pd(vz + p);
            const __m256d vp0 = _mm256_loadu_pd(p0 + p), vp1 = _mm256_loadu_pd(p1 + p);
            __m256d r0 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz0 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy0 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx0 + p), _mm256_mul_pd(h, vp0))));
            __m256d r1 = _mm256_fmadd_pd(g, _mm256_loadu_pd(gz1 + p), _mm256_fmadd_pd(y, _mm256_loadu_pd(gy1 + p), _mm256_fmadd_pd(x, _mm256_loadu_pd(gx1 + p), _mm256_mul_pd(h, vp1))));
            _mm256_storeu_pd(zr0 + p, r0);
            _mm256_storeu_pd(zr1 + p, r1);
            vpm0 = _mm256_max_pd(vpm0, _mm256_and_pd(vp0, amask));
            vzm0 = _mm256_max_pd(vzm0, _mm256_and_pd(r0, amask));
            vpm1 = _mm256_max_pd(vpm1, _mm256_and_pd(vp1, amask));
            vzm1 = _mm256_max_pd(vzm1, _mm256_and_pd(r1, amask));
        }
        double tp[4], tz[4];
        _mm256_storeu_pd(tp, vpm0); _mm256_storeu_pd(tz, vzm0);
        pm0 = fmax(fmax(tp[0], tp[1]), fmax(tp[2], tp[3]));
        zm0 = fmax(fmax(tz[0], tz[1]), fmax(tz[2], tz[3]));
        _mm256_storeu_pd(tp, vpm1); _mm256_storeu_pd(tz, vzm1);
        pm1 = fmax(fmax(tp[0], tp[1]), fmax(tp[2], tp[3]));
        zm1 = fmax(fmax(tz[0], tz[1]), fmax(tz[2], tz[3]));
#endif
        for (; p < np; p++) {
            const double hp = v0[p], xp = vx[p], yp = vy[p], zp = vz[p];
            const double a0 = p0[p], a1 = p1[p];
            const double r0 = hp * a0 + xp * gx0[p] + yp * gy0[p] + zp * gz0[p];
            const double r1 = hp * a1 + xp * gx1[p] + yp * gy1[p] + zp * gz1[p];
            zr0[p] = r0; zr1[p] = r1;
            if (fabs(a0) > pm0) pm0 = fabs(a0);
            if (fabs(r0) > zm0) zm0 = fabs(r0);
            if (fabs(a1) > pm1) pm1 = fabs(a1);
            if (fabs(r1) > zm1) zm1 = fabs(r1);
        }
        pmax[i] = pm0; zmax[i] = zm0;
        pmax[i + 1] = pm1; zmax[i + 1] = zm1;
    }
    for (; i < na; i++) {
        double *restrict zr = z + i * np;
        const double *restrict p0 = phi + i * np;
        const double *restrict gx = p0 + cs, *restrict gy = gx + cs, *restrict gz = gy + cs;
        double pm = accum_max ? pmax[i] : 0.0, zm = accum_max ? zmax[i] : 0.0;
        for (int64_t p = 0; p < np; p++) {
            const double vp = p0[p];
            const double zv = v0[p] * vp + vx[p] * gx[p] + vy[p] * gy[p] + vz[p] * gz[p];
            zr[p] = zv;
            if (fabs(vp) > pm) pm = fabs(vp);
            if (fabs(zv) > zm) zm = fabs(zv);
        }
        pmax[i] = pm;
        zmax[i] = zm;
    }
}

static void resp_ao_wrk(void *ctx, int thr) {
    resp_ao_job_t *job = ctx;
    const gdft_xcbas *b = job->pass.basis;
    const gdft_xcgrid *grid = job->pass.grid;
    const gdft_blas *blas = job->pass.blas;
    const int level = job->pass.level, gga = level > 0;
    const resp_ao_t *r = &job->r;
    const int ns = r->ns;
    const int64_t count = r->cnt, batch = r->bat, n = b->nao, nn = n * n;
    const int64_t nc = level == 2 ? 5 : (gga ? 4 : 1), nphi = gga ? 4 : 1, dim = (int64_t)ns * nc;
    const int64_t max_na = r->max_na, max_np = r->max_np;
    double *mine = (double *)job->pass.parts + (size_t)thr * job->pass.stride;
    memset(mine, 0, (size_t)job->pass.stride * sizeof(double));
    eval_t e;
    const int64_t alen = batch * max_na * max_np;
    const int64_t flen = dim * batch * max_np;
    const int64_t ksub_cap = dim * dim * max_np;
    const int64_t ak_cap = (level == 2) ? alen : 0;
    const int64_t work = batch * max_na * max_na + 2 * alen + ak_cap + 2 * flen + ksub_cap + 3 * max_na;
    const int64_t eneed = eval_scr_need(b, gga, max_na, max_np, job->pass.any_uncached);
    double *base = fscr(0, work + eneed);
    if (!base) {
        job->pass.failed = 1;
        return;
    }
    eval_scr_bind(&e, base + work, b, gga, max_na, max_np, job->pass.any_uncached);
    double *psub = base;
    double *a = psub + batch * max_na * max_na;
    double *z = a + alen;
    double *ak = z + alen;
    double *drho = ak + ak_cap;
    double *vpot = drho + flen;
    double *ksub = vpot + flen;
    double *pmax = ksub + ksub_cap;
    double *zmax = pmax + max_na;
    int64_t *ridx = (int64_t *)(zmax + max_na);
    const int64_t npt = grid->blks[grid->nblk];
    int64_t pidx[CHUNK];
    FOR_EACH(blk, job->next, grid->nblk) {
        int64_t na = grid->act[blk];
        int64_t np = grid->blks[blk + 1] - grid->blks[blk];
        if (na == 0 || np == 0)
            continue;
        const int64_t h0 = grid->blks[blk];
        const int64_t np_use = resp_pack_kernel(dim, nc, np, h0, npt, count > 2, r->kernel, grid->wts + h0, ksub, pidx);
        if (np_use == 0)
            continue;
        const double *phi = blk_bas(b, grid, &e, blk, gga, &na, &np);
        if (!phi)
            continue;
        if (np_use < np) {
            resp_compact_phi(phi, nphi, na, np, pidx, np_use, e.phi);
            phi = e.phi;
        }
        const int64_t cs = na * np_use;
        for (int64_t t0 = 0; t0 < count; t0 += batch) {
            const int64_t span = count - t0 < batch ? count - t0 : batch;
            const int64_t mrows = span * na;
            int any_nz = 0;
            for (int sp = 0; sp < ns; sp++) {
                double pmax_d = 0.0;
                for (int64_t t = 0; t < span; t++) {
                    const double *st = r->sym + (sp * count + t0 + t) * nn;
                    double *dt = psub + t * na * na;
                    if (na == n) {
                        memcpy(dt, st, (size_t)nn * sizeof(double));
                    } else {
                        xc_gather(st, n, e.fns, na, dt);
                    }
                    const int64_t n2a = na * na;
                    for (int64_t q = 0; q < n2a; q++) {
                        const double av = fabs(dt[q]);
                        if (av > pmax_d) pmax_d = av;
                    }
                }
                if (pmax_d < _XC_RHO_SKIP) {
                    memset(drho + sp * span * nc * np_use, 0, (size_t)(span * nc * np_use) * sizeof(double));
                    continue;
                }
                any_nz = 1;
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np_use, na, 1.0, psub, na, phi, np_use, 0.0, a, np_use);
                for (int64_t t = 0; t < span; t++) {
                    double *restrict d0 = drho + (sp * span + t) * nc * np_use;
                    memset(d0, 0, (size_t)(nc * np_use) * sizeof(double));
                    const double *at = a + t * cs;
                    if (gga) {
                        xc_gga_rho_grad_accum(na, np_use, at, phi, phi + cs, phi + 2 * cs, phi + 3 * cs,
                            d0, d0 + np_use, d0 + 2 * np_use, d0 + 3 * np_use);
                    } else {
                        for (int64_t mu = 0; mu < na; mu++) {
                            const double *restrict am = at + mu * np_use;
                            const double *restrict pm = phi + mu * np_use;
                            SIMD for (int64_t p = 0; p < np_use; p++) d0[p] += am[p] * pm[p];
                        }
                    }
                }
                if (level == 2) {
                    for (int64_t k = 1; k < 4; k++) {
                        const double *phik = phi + k * cs;
                        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mrows, np_use, na, 1.0, psub, na, phik, np_use, 0.0, ak, np_use);
                        for (int64_t t = 0; t < span; t++) {
                            double *restrict dtau = drho + (sp * span + t) * nc * np_use + 4 * np_use;
                            const double *akt = ak + t * cs;
                            for (int64_t mu = 0; mu < na; mu++) {
                                const double *restrict akm = akt + mu * np_use, *restrict pk = phik + mu * np_use;
                                SIMD for (int64_t p = 0; p < np_use; p++) dtau[p] += 0.5 * akm[p] * pk[p];
                            }
                        }
                    }
                }
            }
            if (!any_nz)
                continue;
            if (count > 2 || np_use < np) resp_apply_ksub(dim, nc, span, np_use, ksub, drho, vpot); else resp_apply_direct(dim, nc, span, np_use, h0, npt, r->kernel, grid->wts + h0, drho, vpot);
            for (int sp = 0; sp < ns; sp++) {
                if (level < 2) {
                    for (int64_t t = 0; t < span; t++) {
                        const double *restrict v0 = vpot + (sp * span + t) * nc * np_use;
                        resp_z_scan(phi, na, np_use, gga, v0, v0 + np_use, v0 + 2 * np_use, v0 + 3 * np_use,
                            z + t * cs, pmax, zmax, t > 0);
                    }
                    double ptop = 0.0, ztop = 0.0;
                    for (int64_t i = 0; i < na; i++) {
                        if (pmax[i] > ptop) ptop = pmax[i];
                        if (zmax[i] > ztop) ztop = zmax[i];
                    }
                    const double thr_r = _XC_VPOT_ROW_CUT;
                    int64_t na_act = 0;
                    for (int64_t i = 0; i < na; i++)
                        if (pmax[i] * ztop + zmax[i] * ptop >= thr_r)
                            ridx[na_act++] = i;
                    if (na_act == 0)
                        continue;
                    const double *phi_use = phi;
                    const int64_t *fns_use = e.fns;
                    int64_t n_use = na;
                    if (na_act * 16 < na * 15) {
                        double *phi_c = a;
                        int64_t *fns_c = e.geom;
                        for (int64_t k = 0; k < na_act; k++) {
                            const int64_t i = ridx[k];
                            fns_c[k] = e.fns[i];
                            memcpy(phi_c + k * np_use, phi + i * np_use, (size_t)np_use * sizeof(double));
                        }
                        for (int64_t t = 0; t < span; t++) {
                            double *zd = z + t * na_act * np_use;
                            const double *zs = z + t * cs;
                            for (int64_t k = 0; k < na_act; k++) {
                                const int64_t i = ridx[k];
                                if (zd + k * np_use != zs + i * np_use)
                                    memmove(zd + k * np_use, zs + i * np_use, (size_t)np_use * sizeof(double));
                            }
                        }
                        phi_use = phi_c;
                        fns_use = fns_c;
                        n_use = na_act;
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, span * n_use, n_use, np_use, 1.0, z, np_use, phi_use, np_use, 0.0, psub, n_use);
                    for (int64_t t = 0; t < span; t++) {
                        const double *blk_m = psub + t * n_use * n_use;
                        double *tgt = mine + (sp * count + t0 + t) * nn;
                        if (n_use == n)
                            scatter_sym_lower_full(n, blk_m, tgt);
                        else
                            scatter_sym_lower(fns_use, n_use, n, blk_m, tgt);
                    }
                } else {
                    for (int64_t t = 0; t < span; t++) {
                        const double *restrict v0 = vpot + (sp * span + t) * nc * np_use;
                        resp_z_build(phi, na, np_use, gga, v0, v0 + np_use, v0 + 2 * np_use, v0 + 3 * np_use, z + t * cs);
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np_use, 1.0, z, np_use, phi, np_use, 0.0, psub, na);
                    for (int64_t k = 1; k < 4; k++) {
                        const double *phik = phi + k * cs;
                        for (int64_t t = 0; t < span; t++) {
                            const double *restrict vt = vpot + (sp * span + t) * nc * np_use + 4 * np_use;
                            double *zt = z + t * cs;
                            for (int64_t mu = 0; mu < na; mu++) {
                                double *restrict zm = zt + mu * np_use;
                                const double *restrict pk = phik + mu * np_use;
                                SIMD for (int64_t p = 0; p < np_use; p++) zm[p] = 0.25 * vt[p] * pk[p];
                            }
                        }
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mrows, na, np_use, 1.0, z, np_use, phik, np_use, 1.0, psub, na);
                    }
                    for (int64_t t = 0; t < span; t++) {
                        const double *blk_m = psub + t * na * na;
                        double *tgt = mine + (sp * count + t0 + t) * nn;
                        if (na == n)
                            scatter_sym_lower_full(n, blk_m, tgt);
                        else
                            scatter_sym_lower(e.fns, na, n, blk_m, tgt);
                    }
                }
            }
        }
    }
}

int gdft_xc_resp_ao(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_blas *restrict blas, int gga, int nspin,
    int64_t count, const double *sym, const double *kernel, int nthreads, int64_t batch, double *out) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("count", count);
    const int64_t n = basis->nao, nn = n * n, nmat = (int64_t)nspin * count, tot = nmat * nn;
    int64_t max_na = 0, max_np = 0;
    int any_uncached = 0;
    const int order = gga > 0 ? 1 : 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t na = grid->act[blk];
        if (na > max_na) max_na = na;
        const int64_t np = grid->blks[blk + 1] - grid->blks[blk];
        if (np > max_np) max_np = np;
        if (na > 0 && (!grid->cache || order > grid->cache_ord || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    if (tot == 0 || max_na == 0 || max_np == 0) {
        if (tot > 0)
            memset(out, 0, (size_t)tot * sizeof(double));
        return 0;
    }
    const gdft_mark rmk = gdft_arena_mark();
    resp_ao_job_t job = { .pass = { .basis = basis, .grid = grid, .blas = blas, .level = gga, .any_uncached = any_uncached },
        .r = { .sym = sym, .kernel = kernel, .cnt = count, .bat = (batch > 0 && batch < count ? batch : count) > 4 ? 4 : (batch > 0 && batch < count ? batch : count),
            .max_na = max_na, .max_np = max_np, .ns = nspin } };
    job.pass.parts = gdft_take((size_t)nthreads * (size_t)tot * sizeof(double));
    job.pass.stride = tot;
    if (!job.pass.parts) {
        gdft_arena_free(rmk);
        return 1;
    }
    run_pass(&job.pass, nthreads, resp_ao_wrk);
    if (!job.pass.failed)
        vpot_reduce_sym(out, (const double *)job.pass.parts, nmat, n, tot, 1, nthreads);
    gdft_arena_free(rmk);
    return job.pass.failed;
}

/* Pointwise GGA response potentials and gradient vectors. */

typedef struct {
    const double *h0, *rr, *rs, *ss; /* (3, np), (3, np), (6, np), (6, np) */
    const double *ground; /* (2, 3, np) */
    const double *rho, *grad; /* (nin, count, np), (nin, count, 3, np) */
    double *vpot, *vec; /* (nin, count, np), (nin, count, 3, np) */
    int64_t cnt, np, nin;
    double sign;
    int64_t next;
} vec_job_t;

static void vecs_wrk(void *ctx, int thr) {
    (void)thr;
    vec_job_t *job = ctx;
    const int64_t np = job->np, count = job->cnt, nbatch = (np + CHUNK - 1) / CHUNK;
    const int rhf = job->nin == 1;
    const double sign = job->sign;
    const double *f = job->h0, *rr = job->rr, *rs = job->rs, *ss = job->ss;
    FOR_EACH(task, job->next, count * nbatch) {
        const int64_t item = task / nbatch, start = (task % nbatch) * CHUNK;
        const int64_t stop = np < start + CHUNK ? np : start + CHUNK;
        const double *ra = job->rho + item * np;
        const double *rb = rhf ? ra : job->rho + (count + item) * np;
        const double *da = job->grad + item * 3 * np;
        const double *db = rhf ? da : job->grad + (count + item) * 3 * np;
        const double *ga = job->ground, *gb = rhf ? job->ground : job->ground + 3 * np;
        const double scl = rhf ? sign : 1.0;
        double *pa = job->vpot + item * np, *va = job->vec + item * 3 * np;
        double *pb = rhf ? NULL : job->vpot + (count + item) * np;
        double *vb = rhf ? NULL : job->vec + (count + item) * 3 * np;
        SIMD for (int64_t p = start; p < stop; p++) {
            const double drho_a = ra[p], drho_b = scl * rb[p];
            double aa = 0.0, ab = 0.0, ba = 0.0, bb = 0.0;
            for (int x = 0; x < 3; x++) {
                const double ga_x = ga[x * np + p], gb_x = gb[x * np + p];
                aa += ga_x * da[x * np + p];
                ab += ga_x * (scl * db[x * np + p]);
                ba += gb_x * da[x * np + p];
                bb += gb_x * (scl * db[x * np + p]);
            }
            const double saa = 2.0 * aa, sab = ab + ba, sbb = 2.0 * bb;
            pa[p] = rr[p] * drho_a + rr[np + p] * drho_b + rs[p] * saa + rs[np + p] * sab + rs[2 * np + p] * sbb;
            const double vaa = rs[p] * drho_a + rs[3 * np + p] * drho_b + ss[p] * saa + ss[np + p] * sab + ss[2 * np + p] * sbb;
            const double vab = rs[np + p] * drho_a + rs[4 * np + p] * drho_b + ss[np + p] * saa + ss[3 * np + p] * sab + ss[4 * np + p] * sbb;
            for (int x = 0; x < 3; x++)
                va[x * np + p] = 2.0 * vaa * ga[x * np + p] + 2.0 * f[p] * da[x * np + p] + vab * gb[x * np + p] + f[np + p] * (scl * db[x * np + p]);
        }
        if (rhf)
            continue;
        SIMD for (int64_t p = start; p < stop; p++) {
            const double drho_a = ra[p], drho_b = rb[p];
            double aa = 0.0, ab = 0.0, ba = 0.0, bb = 0.0;
            for (int x = 0; x < 3; x++) {
                aa += ga[x * np + p] * da[x * np + p];
                ab += ga[x * np + p] * db[x * np + p];
                ba += gb[x * np + p] * da[x * np + p];
                bb += gb[x * np + p] * db[x * np + p];
            }
            const double saa = 2.0 * aa, sab = ab + ba, sbb = 2.0 * bb;
            pb[p] = rr[np + p] * drho_a + rr[2 * np + p] * drho_b + rs[3 * np + p] * saa + rs[4 * np + p] * sab + rs[5 * np + p] * sbb;
            const double vbb = rs[2 * np + p] * drho_a + rs[5 * np + p] * drho_b + ss[2 * np + p] * saa + ss[4 * np + p] * sab + ss[5 * np + p] * sbb;
            const double vab = rs[np + p] * drho_a + rs[4 * np + p] * drho_b + ss[np + p] * saa + ss[3 * np + p] * sab + ss[4 * np + p] * sbb;
            for (int x = 0; x < 3; x++)
                vb[x * np + p] = 2.0 * vbb * gb[x * np + p] + 2.0 * f[2 * np + p] * db[x * np + p] + vab * ga[x * np + p] + f[np + p] * da[x * np + p];
        }
    }
}

/* GGA response potentials and gradient vectors. nin = 2: independent alpha and beta changes; nin = 1: closed shell
 * with beta = sign * alpha, alpha outputs only. */
void gdft_xc_rvec(const double *restrict h0, const double *restrict rr, const double *restrict rs, const double *restrict ss,
    const double *restrict ground, int64_t nin, int64_t count, int64_t np, double sign,
    const double *restrict rho, const double *restrict grad, int nthreads, double *restrict vpot,
    double *restrict vec) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("count", count);
    vec_job_t job = { h0, rr, rs, ss, ground, rho, grad, vpot, vec, count, np, nin, sign, 0 };
    parallel_run(nthreads, vecs_wrk, &job);
}

/* Shell screening and evaluation of contracted spherical Gaussians and their derivatives. */

/* Shells whose bounding-sphere distance passes the exponent cutoff; returns the active function count. */
int64_t scr_blk(const gdft_xcbas *b, const double *xyz, int64_t np, int64_t *fns, int64_t *shs,
    int64_t *nshell) {
    if (np <= 0) {
        if (nshell)
            *nshell = 0;
        return 0;
    }
    const double *restrict px = xyz, *restrict py = xyz + CHUNK, *restrict pz = xyz + 2 * CHUNK;
    double x0 = px[0], x1 = px[0], y0 = py[0], y1 = py[0], z0 = pz[0], z1 = pz[0];
    for (int64_t p = 1; p < np; p++) {
        const double vx = px[p], vy = py[p], vz = pz[p];
        x0 = fmin(x0, vx); x1 = fmax(x1, vx);
        y0 = fmin(y0, vy); y1 = fmax(y1, vy);
        z0 = fmin(z0, vz); z1 = fmax(z1, vz);
    }
    int64_t nact_sh = 0, nact = 0;
    const double ecut = b->exp_cut;
    for (int64_t s = 0; s < b->nshell; s++) {
        const double cx = b->ctrs[3 * s + 0], cy = b->ctrs[3 * s + 1], cz = b->ctrs[3 * s + 2];
        const double dx = cx < x0 ? x0 - cx : (cx > x1 ? cx - x1 : 0.0);
        const double dy = cy < y0 ? y0 - cy : (cy > y1 ? cy - y1 : 0.0);
        const double dz = cz < z0 ? z0 - cz : (cz > z1 ? cz - z1 : 0.0);
        if (b->min_exp[s] * (dx * dx + dy * dy + dz * dz) <= ecut) {
            shs[nact_sh++] = s;
            const int64_t f0 = b->fn0[s], nf = b->nfn[s];
            for (int64_t f = 0; f < nf; f++)
                fns[nact++] = f0 + f;
        }
    }
    if (nshell)
        *nshell = nact_sh;
    return nact;
}

/* Evaluate screened shells into phi[component * cs + function * fs + point], np <= CHUNK points.
 * monomials: (nmonomial, CHUNK) scratch. */
/* 4-wide pipelined branchless exp(-alpha * r2) with -87.0 zero cutoff (full FP64 accuracy). */
static inline void vexp_neg_r2(int64_t np, double alpha, int no_cut, const double *restrict r2, double *restrict e) {
    int64_t p = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t valpha = vdupq_n_f64(-alpha);
    const float64x2_t cut = vdupq_n_f64(_XC_EXP_CUT);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(6.93147180369123816490e-1);
    const float64x2_t ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t c1 = vdupq_n_f64(1.0), c2 = vdupq_n_f64(0.5);
    const float64x2_t c3 = vdupq_n_f64(1.66666666666666657415e-1), c4 = vdupq_n_f64(4.16666666666666643537e-2);
    const float64x2_t c5 = vdupq_n_f64(8.33333333333333321769e-3), c6 = vdupq_n_f64(1.38888888888888894190e-3);
    const float64x2_t c7 = vdupq_n_f64(1.98412698412698412698e-4), c8 = vdupq_n_f64(2.48015873015873015873e-5);
    const float64x2_t c9 = vdupq_n_f64(2.75573192239858906526e-6), c10 = vdupq_n_f64(2.75573192239858906526e-7);
    const float64x2_t c11 = vdupq_n_f64(2.50521083854417187751e-8);
    const int64x2_t bias = vdupq_n_s64(1023);
    if (no_cut) {
        for (; p + 4 <= np; p += 4) {
            const float64x2_t a0 = vmulq_f64(valpha, vld1q_f64(r2 + p));
            const float64x2_t a1 = vmulq_f64(valpha, vld1q_f64(r2 + p + 2));
            const float64x2_t k0 = vrndnq_f64(vmulq_f64(a0, inv_ln2));
            const float64x2_t k1 = vrndnq_f64(vmulq_f64(a1, inv_ln2));
            const float64x2_t r0 = vfmsq_f64(vfmsq_f64(a0, k0, ln2_hi), k0, ln2_lo);
            const float64x2_t r1 = vfmsq_f64(vfmsq_f64(a1, k1, ln2_hi), k1, ln2_lo);
            const float64x2_t r02 = vmulq_f64(r0, r0), r12 = vmulq_f64(r1, r1);
            const float64x2_t r04 = vmulq_f64(r02, r02), r14 = vmulq_f64(r12, r12);
            const float64x2_t r08 = vmulq_f64(r04, r04), r18 = vmulq_f64(r14, r14);
            const float64x2_t u0a = vfmaq_f64(vfmaq_f64(c1, c1, r0), vfmaq_f64(c2, c3, r0), r02);
            const float64x2_t u1a = vfmaq_f64(vfmaq_f64(c1, c1, r1), vfmaq_f64(c2, c3, r1), r12);
            const float64x2_t u0b = vfmaq_f64(vfmaq_f64(c4, c5, r0), vfmaq_f64(c6, c7, r0), r02);
            const float64x2_t u1b = vfmaq_f64(vfmaq_f64(c4, c5, r1), vfmaq_f64(c6, c7, r1), r12);
            const float64x2_t u0c = vfmaq_f64(vfmaq_f64(c8, c9, r0), vfmaq_f64(c10, c11, r0), r02);
            const float64x2_t u1c = vfmaq_f64(vfmaq_f64(c8, c9, r1), vfmaq_f64(c10, c11, r1), r12);
            const float64x2_t p0 = vfmaq_f64(vfmaq_f64(u0a, u0b, r04), u0c, r08);
            const float64x2_t p1 = vfmaq_f64(vfmaq_f64(u1a, u1b, r14), u1c, r18);
            const float64x2_t s0 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(k0), bias), 52));
            const float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(k1), bias), 52));
            vst1q_f64(e + p, vmulq_f64(p0, s0));
            vst1q_f64(e + p + 2, vmulq_f64(p1, s1));
        }
    } else {
        for (; p + 4 <= np; p += 4) {
            float64x2_t a0 = vmulq_f64(valpha, vld1q_f64(r2 + p));
            float64x2_t a1 = vmulq_f64(valpha, vld1q_f64(r2 + p + 2));
            const uint64x2_t m0 = vcgeq_f64(a0, cut), m1 = vcgeq_f64(a1, cut);
            a0 = vmaxq_f64(a0, cut); a1 = vmaxq_f64(a1, cut);
            const float64x2_t k0 = vrndnq_f64(vmulq_f64(a0, inv_ln2));
            const float64x2_t k1 = vrndnq_f64(vmulq_f64(a1, inv_ln2));
            const float64x2_t r0 = vfmsq_f64(vfmsq_f64(a0, k0, ln2_hi), k0, ln2_lo);
            const float64x2_t r1 = vfmsq_f64(vfmsq_f64(a1, k1, ln2_hi), k1, ln2_lo);
            const float64x2_t r02 = vmulq_f64(r0, r0), r12 = vmulq_f64(r1, r1);
            const float64x2_t r04 = vmulq_f64(r02, r02), r14 = vmulq_f64(r12, r12);
            const float64x2_t r08 = vmulq_f64(r04, r04), r18 = vmulq_f64(r14, r14);
            const float64x2_t u0a = vfmaq_f64(vfmaq_f64(c1, c1, r0), vfmaq_f64(c2, c3, r0), r02);
            const float64x2_t u1a = vfmaq_f64(vfmaq_f64(c1, c1, r1), vfmaq_f64(c2, c3, r1), r12);
            const float64x2_t u0b = vfmaq_f64(vfmaq_f64(c4, c5, r0), vfmaq_f64(c6, c7, r0), r02);
            const float64x2_t u1b = vfmaq_f64(vfmaq_f64(c4, c5, r1), vfmaq_f64(c6, c7, r1), r12);
            const float64x2_t u0c = vfmaq_f64(vfmaq_f64(c8, c9, r0), vfmaq_f64(c10, c11, r0), r02);
            const float64x2_t u1c = vfmaq_f64(vfmaq_f64(c8, c9, r1), vfmaq_f64(c10, c11, r1), r12);
            const float64x2_t p0 = vfmaq_f64(vfmaq_f64(u0a, u0b, r04), u0c, r08);
            const float64x2_t p1 = vfmaq_f64(vfmaq_f64(u1a, u1b, r14), u1c, r18);
            const float64x2_t s0 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(k0), bias), 52));
            const float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(k1), bias), 52));
            vst1q_f64(e + p, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vmulq_f64(p0, s0)), m0)));
            vst1q_f64(e + p + 2, vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(vmulq_f64(p1, s1)), m1)));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d valpha = _mm256_set1_pd(-alpha);
    const __m256d cut = _mm256_set1_pd(_XC_EXP_CUT);
    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(6.93147180369123816490e-1);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
    const __m256d c1 = _mm256_set1_pd(1.0), c2 = _mm256_set1_pd(0.5);
    const __m256d c3 = _mm256_set1_pd(1.66666666666666657415e-1), c4 = _mm256_set1_pd(4.16666666666666643537e-2);
    const __m256d c5 = _mm256_set1_pd(8.33333333333333321769e-3), c6 = _mm256_set1_pd(1.38888888888888894190e-3);
    const __m256d c7 = _mm256_set1_pd(1.98412698412698412698e-4), c8 = _mm256_set1_pd(2.48015873015873015873e-5);
    const __m256d c9 = _mm256_set1_pd(2.75573192239858906526e-6), c10 = _mm256_set1_pd(2.75573192239858906526e-7);
    const __m256d c11 = _mm256_set1_pd(2.50521083854417187751e-8);
    const __m128i bias32 = _mm_set1_epi32(1023);
    for (; p + 8 <= np; p += 8) {
        __m256d a0 = _mm256_mul_pd(valpha, _mm256_loadu_pd(r2 + p));
        __m256d a1 = _mm256_mul_pd(valpha, _mm256_loadu_pd(r2 + p + 4));
        __m256d m0 = _mm256_cmp_pd(a0, cut, _CMP_GE_OQ), m1 = _mm256_cmp_pd(a1, cut, _CMP_GE_OQ);
        if (!no_cut) { a0 = _mm256_max_pd(a0, cut); a1 = _mm256_max_pd(a1, cut); }
        const __m256d k0 = _mm256_round_pd(_mm256_mul_pd(a0, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256d k1 = _mm256_round_pd(_mm256_mul_pd(a1, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256d r0 = _mm256_fnmadd_pd(k0, ln2_lo, _mm256_fnmadd_pd(k0, ln2_hi, a0));
        const __m256d r1 = _mm256_fnmadd_pd(k1, ln2_lo, _mm256_fnmadd_pd(k1, ln2_hi, a1));
        const __m256d r02 = _mm256_mul_pd(r0, r0), r12 = _mm256_mul_pd(r1, r1);
        const __m256d r04 = _mm256_mul_pd(r02, r02), r14 = _mm256_mul_pd(r12, r12);
        const __m256d r08 = _mm256_mul_pd(r04, r04), r18 = _mm256_mul_pd(r14, r14);
        const __m256d u0a = _mm256_fmadd_pd(_mm256_fmadd_pd(c3, r0, c2), r02, _mm256_fmadd_pd(c1, r0, c1));
        const __m256d u1a = _mm256_fmadd_pd(_mm256_fmadd_pd(c3, r1, c2), r12, _mm256_fmadd_pd(c1, r1, c1));
        const __m256d u0b = _mm256_fmadd_pd(_mm256_fmadd_pd(c7, r0, c6), r02, _mm256_fmadd_pd(c5, r0, c4));
        const __m256d u1b = _mm256_fmadd_pd(_mm256_fmadd_pd(c7, r1, c6), r12, _mm256_fmadd_pd(c5, r1, c4));
        const __m256d u0c = _mm256_fmadd_pd(_mm256_fmadd_pd(c11, r0, c10), r02, _mm256_fmadd_pd(c9, r0, c8));
        const __m256d u1c = _mm256_fmadd_pd(_mm256_fmadd_pd(c11, r1, c10), r12, _mm256_fmadd_pd(c9, r1, c8));
        const __m256d p0 = _mm256_fmadd_pd(u0c, r08, _mm256_fmadd_pd(u0b, r04, u0a));
        const __m256d p1 = _mm256_fmadd_pd(u1c, r18, _mm256_fmadd_pd(u1b, r14, u1a));
        const __m256i s0 = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm_add_epi32(_mm256_cvtpd_epi32(k0), bias32)), 52);
        const __m256i s1 = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm_add_epi32(_mm256_cvtpd_epi32(k1), bias32)), 52);
        __m256d y0 = _mm256_mul_pd(p0, _mm256_castsi256_pd(s0));
        __m256d y1 = _mm256_mul_pd(p1, _mm256_castsi256_pd(s1));
        if (!no_cut) { y0 = _mm256_and_pd(y0, m0); y1 = _mm256_and_pd(y1, m1); }
        _mm256_storeu_pd(e + p, y0);
        _mm256_storeu_pd(e + p + 4, y1);
    }
#else
    (void)no_cut;
#endif
    for (; p < np; p++) {
        const double arg = -alpha * r2[p];
        e[p] = arg < _XC_EXP_CUT ? 0.0 : gdft_exp_d(arg);
    }
}

static void eval_l0_g1(int64_t np, double c0, double s0, double s1, const double *restrict rx,
    const double *restrict ry, const double *restrict rz, const double *restrict r0, const double *restrict r1,
    double *restrict o0, double *restrict ox, double *restrict oy, double *restrict oz) {
    const double k0 = c0 * s0, k1 = c0 * s1;
    int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t vk0 = vdupq_n_f64(k0), vk1 = vdupq_n_f64(k1);
    for (; p + 4 <= np; p += 4) {
        const float64x2_t v0a = vmulq_f64(vk0, vld1q_f64(r0 + p));
        const float64x2_t v0b = vmulq_f64(vk0, vld1q_f64(r0 + p + 2));
        const float64x2_t v1a = vmulq_f64(vk1, vld1q_f64(r1 + p));
        const float64x2_t v1b = vmulq_f64(vk1, vld1q_f64(r1 + p + 2));
        vst1q_f64(o0 + p, v0a);
        vst1q_f64(o0 + p + 2, v0b);
        vst1q_f64(ox + p, vmulq_f64(vld1q_f64(rx + p), v1a));
        vst1q_f64(ox + p + 2, vmulq_f64(vld1q_f64(rx + p + 2), v1b));
        vst1q_f64(oy + p, vmulq_f64(vld1q_f64(ry + p), v1a));
        vst1q_f64(oy + p + 2, vmulq_f64(vld1q_f64(ry + p + 2), v1b));
        vst1q_f64(oz + p, vmulq_f64(vld1q_f64(rz + p), v1a));
        vst1q_f64(oz + p + 2, vmulq_f64(vld1q_f64(rz + p + 2), v1b));
    }
    for (; p + 2 <= np; p += 2) {
        const float64x2_t v0 = vmulq_f64(vk0, vld1q_f64(r0 + p));
        const float64x2_t v1 = vmulq_f64(vk1, vld1q_f64(r1 + p));
        vst1q_f64(o0 + p, v0);
        vst1q_f64(ox + p, vmulq_f64(vld1q_f64(rx + p), v1));
        vst1q_f64(oy + p, vmulq_f64(vld1q_f64(ry + p), v1));
        vst1q_f64(oz + p, vmulq_f64(vld1q_f64(rz + p), v1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vk0 = _mm256_set1_pd(k0), vk1 = _mm256_set1_pd(k1);
    for (; p + 4 <= np; p += 4) {
        const __m256d v0 = _mm256_mul_pd(vk0, _mm256_loadu_pd(r0 + p));
        const __m256d v1 = _mm256_mul_pd(vk1, _mm256_loadu_pd(r1 + p));
        _mm256_storeu_pd(o0 + p, v0);
        _mm256_storeu_pd(ox + p, _mm256_mul_pd(_mm256_loadu_pd(rx + p), v1));
        _mm256_storeu_pd(oy + p, _mm256_mul_pd(_mm256_loadu_pd(ry + p), v1));
        _mm256_storeu_pd(oz + p, _mm256_mul_pd(_mm256_loadu_pd(rz + p), v1));
    }
#endif
    for (; p < np; p++) {
        const double v1 = k1 * r1[p];
        o0[p] = k0 * r0[p];
        ox[p] = rx[p] * v1;
        oy[p] = ry[p] * v1;
        oz[p] = rz[p] * v1;
    }
}

static void eval_l1_g1(int64_t np, double c0, double s0, double s1, const double *restrict rx,
    const double *restrict ry, const double *restrict rz, const double *restrict r0, const double *restrict r1,
    double *restrict p0, double *restrict p1, double *restrict p2, int64_t cs) {
    const double k0 = c0 * s0, k1 = c0 * s1;
    double *restrict x0 = p0 + cs, *restrict x1 = p1 + cs, *restrict x2 = p2 + cs;
    double *restrict y0 = x0 + cs, *restrict y1 = x1 + cs, *restrict y2 = x2 + cs;
    double *restrict z0 = y0 + cs, *restrict z1 = y1 + cs, *restrict z2 = y2 + cs;
    int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t vk0 = vdupq_n_f64(k0), vk1 = vdupq_n_f64(k1);
    for (; p + 4 <= np; p += 4) {
        const float64x2_t xa = vld1q_f64(rx + p), ya = vld1q_f64(ry + p), za = vld1q_f64(rz + p);
        const float64x2_t xb = vld1q_f64(rx + p + 2), yb = vld1q_f64(ry + p + 2), zb = vld1q_f64(rz + p + 2);
        const float64x2_t v0a = vmulq_f64(vk0, vld1q_f64(r0 + p)), v0b = vmulq_f64(vk0, vld1q_f64(r0 + p + 2));
        const float64x2_t v1a = vmulq_f64(vk1, vld1q_f64(r1 + p)), v1b = vmulq_f64(vk1, vld1q_f64(r1 + p + 2));
        const float64x2_t xv1a = vmulq_f64(xa, v1a), yv1a = vmulq_f64(ya, v1a), zv1a = vmulq_f64(za, v1a);
        const float64x2_t xv1b = vmulq_f64(xb, v1b), yv1b = vmulq_f64(yb, v1b), zv1b = vmulq_f64(zb, v1b);
        const float64x2_t xya = vmulq_f64(ya, xv1a), xza = vmulq_f64(za, xv1a), yza = vmulq_f64(za, yv1a);
        const float64x2_t xyb = vmulq_f64(yb, xv1b), xzb = vmulq_f64(zb, xv1b), yzb = vmulq_f64(zb, yv1b);
        vst1q_f64(p0 + p, vmulq_f64(xa, v0a)); vst1q_f64(p0 + p + 2, vmulq_f64(xb, v0b));
        vst1q_f64(p1 + p, vmulq_f64(ya, v0a)); vst1q_f64(p1 + p + 2, vmulq_f64(yb, v0b));
        vst1q_f64(p2 + p, vmulq_f64(za, v0a)); vst1q_f64(p2 + p + 2, vmulq_f64(zb, v0b));
        vst1q_f64(x0 + p, vfmaq_f64(v0a, xa, xv1a)); vst1q_f64(x0 + p + 2, vfmaq_f64(v0b, xb, xv1b));
        vst1q_f64(x1 + p, xya); vst1q_f64(x1 + p + 2, xyb);
        vst1q_f64(x2 + p, xza); vst1q_f64(x2 + p + 2, xzb);
        vst1q_f64(y0 + p, xya); vst1q_f64(y0 + p + 2, xyb);
        vst1q_f64(y1 + p, vfmaq_f64(v0a, ya, yv1a)); vst1q_f64(y1 + p + 2, vfmaq_f64(v0b, yb, yv1b));
        vst1q_f64(y2 + p, yza); vst1q_f64(y2 + p + 2, yzb);
        vst1q_f64(z0 + p, xza); vst1q_f64(z0 + p + 2, xzb);
        vst1q_f64(z1 + p, yza); vst1q_f64(z1 + p + 2, yzb);
        vst1q_f64(z2 + p, vfmaq_f64(v0a, za, zv1a)); vst1q_f64(z2 + p + 2, vfmaq_f64(v0b, zb, zv1b));
    }
    for (; p + 2 <= np; p += 2) {
        const float64x2_t x = vld1q_f64(rx + p), y = vld1q_f64(ry + p), z = vld1q_f64(rz + p);
        const float64x2_t v0 = vmulq_f64(vk0, vld1q_f64(r0 + p));
        const float64x2_t v1 = vmulq_f64(vk1, vld1q_f64(r1 + p));
        const float64x2_t xv1 = vmulq_f64(x, v1), yv1 = vmulq_f64(y, v1), zv1 = vmulq_f64(z, v1);
        const float64x2_t xy = vmulq_f64(y, xv1), xz = vmulq_f64(z, xv1), yz = vmulq_f64(z, yv1);
        vst1q_f64(p0 + p, vmulq_f64(x, v0));
        vst1q_f64(p1 + p, vmulq_f64(y, v0));
        vst1q_f64(p2 + p, vmulq_f64(z, v0));
        vst1q_f64(x0 + p, vfmaq_f64(v0, x, xv1));
        vst1q_f64(x1 + p, xy);
        vst1q_f64(x2 + p, xz);
        vst1q_f64(y0 + p, xy);
        vst1q_f64(y1 + p, vfmaq_f64(v0, y, yv1));
        vst1q_f64(y2 + p, yz);
        vst1q_f64(z0 + p, xz);
        vst1q_f64(z1 + p, yz);
        vst1q_f64(z2 + p, vfmaq_f64(v0, z, zv1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vk0 = _mm256_set1_pd(k0), vk1 = _mm256_set1_pd(k1);
    for (; p + 4 <= np; p += 4) {
        const __m256d x = _mm256_loadu_pd(rx + p), y = _mm256_loadu_pd(ry + p), z = _mm256_loadu_pd(rz + p);
        const __m256d v0 = _mm256_mul_pd(vk0, _mm256_loadu_pd(r0 + p));
        const __m256d v1 = _mm256_mul_pd(vk1, _mm256_loadu_pd(r1 + p));
        const __m256d xv1 = _mm256_mul_pd(x, v1), yv1 = _mm256_mul_pd(y, v1), zv1 = _mm256_mul_pd(z, v1);
        const __m256d xy = _mm256_mul_pd(y, xv1), xz = _mm256_mul_pd(z, xv1), yz = _mm256_mul_pd(z, yv1);
        _mm256_storeu_pd(p0 + p, _mm256_mul_pd(x, v0));
        _mm256_storeu_pd(p1 + p, _mm256_mul_pd(y, v0));
        _mm256_storeu_pd(p2 + p, _mm256_mul_pd(z, v0));
        _mm256_storeu_pd(x0 + p, _mm256_fmadd_pd(x, xv1, v0));
        _mm256_storeu_pd(x1 + p, xy);
        _mm256_storeu_pd(x2 + p, xz);
        _mm256_storeu_pd(y0 + p, xy);
        _mm256_storeu_pd(y1 + p, _mm256_fmadd_pd(y, yv1, v0));
        _mm256_storeu_pd(y2 + p, yz);
        _mm256_storeu_pd(z0 + p, xz);
        _mm256_storeu_pd(z1 + p, yz);
        _mm256_storeu_pd(z2 + p, _mm256_fmadd_pd(z, zv1, v0));
    }
#endif
    for (; p < np; p++) {
        const double x = rx[p], y = ry[p], z = rz[p];
        const double v0 = k0 * r0[p], v1 = k1 * r1[p];
        const double xv1 = x * v1, yv1 = y * v1, zv1 = z * v1;
        const double xy = y * xv1, xz = z * xv1, yz = z * yv1;
        p0[p] = x * v0; p1[p] = y * v0; p2[p] = z * v0;
        x0[p] = v0 + x * xv1; x1[p] = xy; x2[p] = xz;
        y0[p] = xy; y1[p] = v0 + y * yv1; y2[p] = yz;
        z0[p] = xz; z1[p] = yz; z2[p] = v0 + z * zv1;
    }
}

static void eval_l2_g1(int64_t np, double c_xy, double c_z2, double s0, double s1, const double *restrict rx,
    const double *restrict ry, const double *restrict rz, const double *restrict r0, const double *restrict r1,
    double *restrict d0, double *restrict d1, double *restrict d2, double *restrict d3, double *restrict d4, int64_t cs) {
    const double c_z2h = -0.5 * c_z2, c_x2 = 0.5 * c_xy;
    double *restrict dx0 = d0 + cs, *restrict dx1 = d1 + cs, *restrict dx2 = d2 + cs, *restrict dx3 = d3 + cs, *restrict dx4 = d4 + cs;
    double *restrict dy0 = dx0 + cs, *restrict dy1 = dx1 + cs, *restrict dy2 = dx2 + cs, *restrict dy3 = dx3 + cs, *restrict dy4 = dx4 + cs;
    double *restrict dz0 = dy0 + cs, *restrict dz1 = dy1 + cs, *restrict dz2 = dy2 + cs, *restrict dz3 = dy3 + cs, *restrict dz4 = dy4 + cs;
    int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t vs0 = vdupq_n_f64(s0), vs1 = vdupq_n_f64(s1);
    const float64x2_t vc_xy = vdupq_n_f64(c_xy), vc_z2 = vdupq_n_f64(c_z2);
    const float64x2_t vc_z2h = vdupq_n_f64(c_z2h), vc_x2 = vdupq_n_f64(c_x2);
    const float64x2_t v2c_z2 = vdupq_n_f64(2.0 * c_z2), vmc_z2 = vdupq_n_f64(-c_z2);
    for (; p + 2 <= np; p += 2) {
        const float64x2_t x = vld1q_f64(rx + p), y = vld1q_f64(ry + p), z = vld1q_f64(rz + p);
        const float64x2_t v0 = vmulq_f64(vs0, vld1q_f64(r0 + p));
        const float64x2_t v1 = vmulq_f64(vs1, vld1q_f64(r1 + p));
        const float64x2_t xx = vmulq_f64(x, x), yy = vmulq_f64(y, y), zz = vmulq_f64(z, z);
        const float64x2_t xy = vmulq_f64(x, y), yz = vmulq_f64(y, z), xz = vmulq_f64(x, z);
        const float64x2_t q2 = vfmaq_f64(vmulq_f64(vc_z2h, vaddq_f64(xx, yy)), vc_z2, zz);
        const float64x2_t q4 = vmulq_f64(vc_x2, vsubq_f64(xx, yy));
        const float64x2_t cxy0 = vmulq_f64(vc_xy, v0), cxy1 = vmulq_f64(vc_xy, v1);
        const float64x2_t xyz1 = vmulq_f64(cxy1, vmulq_f64(xy, z));
        const float64x2_t q2_1 = vmulq_f64(q2, v1), q4_1 = vmulq_f64(q4, v1);
        const float64x2_t cxy1_xx = vmulq_f64(cxy1, xx), cxy1_yy = vmulq_f64(cxy1, yy), cxy1_zz = vmulq_f64(cxy1, zz);
        vst1q_f64(d0 + p, vmulq_f64(cxy0, xy));
        vst1q_f64(d1 + p, vmulq_f64(cxy0, yz));
        vst1q_f64(d2 + p, vmulq_f64(q2, v0));
        vst1q_f64(d3 + p, vmulq_f64(cxy0, xz));
        vst1q_f64(d4 + p, vmulq_f64(q4, v0));
        vst1q_f64(dx0 + p, vmulq_f64(y, vaddq_f64(cxy0, cxy1_xx)));
        vst1q_f64(dx1 + p, xyz1);
        vst1q_f64(dx2 + p, vmulq_f64(x, vfmaq_f64(q2_1, vmc_z2, v0)));
        vst1q_f64(dx3 + p, vmulq_f64(z, vaddq_f64(cxy0, cxy1_xx)));
        vst1q_f64(dx4 + p, vmulq_f64(x, vaddq_f64(cxy0, q4_1)));
        vst1q_f64(dy0 + p, vmulq_f64(x, vaddq_f64(cxy0, cxy1_yy)));
        vst1q_f64(dy1 + p, vmulq_f64(z, vaddq_f64(cxy0, cxy1_yy)));
        vst1q_f64(dy2 + p, vmulq_f64(y, vfmaq_f64(q2_1, vmc_z2, v0)));
        vst1q_f64(dy3 + p, xyz1);
        vst1q_f64(dy4 + p, vmulq_f64(y, vsubq_f64(q4_1, cxy0)));
        vst1q_f64(dz0 + p, xyz1);
        vst1q_f64(dz1 + p, vmulq_f64(y, vaddq_f64(cxy0, cxy1_zz)));
        vst1q_f64(dz2 + p, vmulq_f64(z, vfmaq_f64(q2_1, v2c_z2, v0)));
        vst1q_f64(dz3 + p, vmulq_f64(x, vaddq_f64(cxy0, cxy1_zz)));
        vst1q_f64(dz4 + p, vmulq_f64(z, q4_1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vs0 = _mm256_set1_pd(s0), vs1 = _mm256_set1_pd(s1);
    const __m256d vc_xy = _mm256_set1_pd(c_xy), vc_z2 = _mm256_set1_pd(c_z2);
    const __m256d vc_z2h = _mm256_set1_pd(c_z2h), vc_x2 = _mm256_set1_pd(c_x2);
    const __m256d v2c_z2 = _mm256_set1_pd(2.0 * c_z2), vmc_z2 = _mm256_set1_pd(-c_z2);
    for (; p + 4 <= np; p += 4) {
        const __m256d x = _mm256_loadu_pd(rx + p), y = _mm256_loadu_pd(ry + p), z = _mm256_loadu_pd(rz + p);
        const __m256d v0 = _mm256_mul_pd(vs0, _mm256_loadu_pd(r0 + p));
        const __m256d v1 = _mm256_mul_pd(vs1, _mm256_loadu_pd(r1 + p));
        const __m256d xx = _mm256_mul_pd(x, x), yy = _mm256_mul_pd(y, y), zz = _mm256_mul_pd(z, z);
        const __m256d xy = _mm256_mul_pd(x, y), yz = _mm256_mul_pd(y, z), xz = _mm256_mul_pd(x, z);
        const __m256d q2 = _mm256_fmadd_pd(vc_z2, zz, _mm256_mul_pd(vc_z2h, _mm256_add_pd(xx, yy)));
        const __m256d q4 = _mm256_mul_pd(vc_x2, _mm256_sub_pd(xx, yy));
        const __m256d cxy0 = _mm256_mul_pd(vc_xy, v0), cxy1 = _mm256_mul_pd(vc_xy, v1);
        const __m256d xyz1 = _mm256_mul_pd(cxy1, _mm256_mul_pd(xy, z));
        const __m256d q2_1 = _mm256_mul_pd(q2, v1), q4_1 = _mm256_mul_pd(q4, v1);
        const __m256d cxy1_xx = _mm256_mul_pd(cxy1, xx), cxy1_yy = _mm256_mul_pd(cxy1, yy), cxy1_zz = _mm256_mul_pd(cxy1, zz);
        _mm256_storeu_pd(d0 + p, _mm256_mul_pd(cxy0, xy));
        _mm256_storeu_pd(d1 + p, _mm256_mul_pd(cxy0, yz));
        _mm256_storeu_pd(d2 + p, _mm256_mul_pd(q2, v0));
        _mm256_storeu_pd(d3 + p, _mm256_mul_pd(cxy0, xz));
        _mm256_storeu_pd(d4 + p, _mm256_mul_pd(q4, v0));
        _mm256_storeu_pd(dx0 + p, _mm256_mul_pd(y, _mm256_add_pd(cxy0, cxy1_xx)));
        _mm256_storeu_pd(dx1 + p, xyz1);
        _mm256_storeu_pd(dx2 + p, _mm256_mul_pd(x, _mm256_fmadd_pd(vmc_z2, v0, q2_1)));
        _mm256_storeu_pd(dx3 + p, _mm256_mul_pd(z, _mm256_add_pd(cxy0, cxy1_xx)));
        _mm256_storeu_pd(dx4 + p, _mm256_mul_pd(x, _mm256_add_pd(cxy0, q4_1)));
        _mm256_storeu_pd(dy0 + p, _mm256_mul_pd(x, _mm256_add_pd(cxy0, cxy1_yy)));
        _mm256_storeu_pd(dy1 + p, _mm256_mul_pd(z, _mm256_add_pd(cxy0, cxy1_yy)));
        _mm256_storeu_pd(dy2 + p, _mm256_mul_pd(y, _mm256_fmadd_pd(vmc_z2, v0, q2_1)));
        _mm256_storeu_pd(dy3 + p, xyz1);
        _mm256_storeu_pd(dy4 + p, _mm256_mul_pd(y, _mm256_sub_pd(q4_1, cxy0)));
        _mm256_storeu_pd(dz0 + p, xyz1);
        _mm256_storeu_pd(dz1 + p, _mm256_mul_pd(y, _mm256_add_pd(cxy0, cxy1_zz)));
        _mm256_storeu_pd(dz2 + p, _mm256_mul_pd(z, _mm256_fmadd_pd(v2c_z2, v0, q2_1)));
        _mm256_storeu_pd(dz3 + p, _mm256_mul_pd(x, _mm256_add_pd(cxy0, cxy1_zz)));
        _mm256_storeu_pd(dz4 + p, _mm256_mul_pd(z, q4_1));
    }
#endif
    for (; p < np; p++) {
        const double x = rx[p], y = ry[p], z = rz[p];
        const double v0 = s0 * r0[p], v1 = s1 * r1[p];
        const double xx = x * x, yy = y * y, zz = z * z;
        const double xy = x * y, yz = y * z, xz = x * z;
        const double q2 = c_z2h * (xx + yy) + c_z2 * zz;
        const double q4 = c_x2 * (xx - yy);
        const double cxy0 = c_xy * v0, cxy1 = c_xy * v1;
        const double xyz1 = cxy1 * xy * z;
        const double q2_1 = q2 * v1, q4_1 = q4 * v1;
        d0[p] = cxy0 * xy; d1[p] = cxy0 * yz; d2[p] = q2 * v0; d3[p] = cxy0 * xz; d4[p] = q4 * v0;
        dx0[p] = y * (cxy0 + cxy1 * xx); dx1[p] = xyz1; dx2[p] = x * (-c_z2 * v0 + q2_1);
        dx3[p] = z * (cxy0 + cxy1 * xx); dx4[p] = x * (cxy0 + q4_1);
        dy0[p] = x * (cxy0 + cxy1 * yy); dy1[p] = z * (cxy0 + cxy1 * yy); dy2[p] = y * (-c_z2 * v0 + q2_1);
        dy3[p] = xyz1; dy4[p] = y * (-cxy0 + q4_1);
        dz0[p] = xyz1; dz1[p] = y * (cxy0 + cxy1 * zz); dz2[p] = z * (2.0 * c_z2 * v0 + q2_1);
        dz3[p] = x * (cxy0 + cxy1 * zz); dz4[p] = z * q4_1;
    }
}
static void eval_l3_g1(int64_t np, double c0, double c1, double c2, double c3, double s0, double s1,
    const double *restrict rx, const double *restrict ry, const double *restrict rz,
    const double *restrict r0, const double *restrict r1,
    double *restrict f0, double *restrict f1, double *restrict f2, double *restrict f3,
    double *restrict f4, double *restrict f5, double *restrict f6, int64_t cs) {
    const double c1h = 0.5 * c1;
    double *restrict x0 = f0 + cs, *restrict x1 = f1 + cs, *restrict x2 = f2 + cs, *restrict x3 = f3 + cs;
    double *restrict x4 = f4 + cs, *restrict x5 = f5 + cs, *restrict x6 = f6 + cs;
    double *restrict y0 = x0 + cs, *restrict y1 = x1 + cs, *restrict y2 = x2 + cs, *restrict y3 = x3 + cs;
    double *restrict y4 = x4 + cs, *restrict y5 = x5 + cs, *restrict y6 = x6 + cs;
    double *restrict z0 = y0 + cs, *restrict z1 = y1 + cs, *restrict z2 = y2 + cs, *restrict z3 = y3 + cs;
    double *restrict z4 = y4 + cs, *restrict z5 = y5 + cs, *restrict z6 = y6 + cs;
    int64_t p = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t vs0 = vdupq_n_f64(s0), vs1 = vdupq_n_f64(s1);
    const float64x2_t vc0 = vdupq_n_f64(c0), vc1 = vdupq_n_f64(c1), vc1h = vdupq_n_f64(c1h);
    const float64x2_t vc2 = vdupq_n_f64(c2), vc3 = vdupq_n_f64(c3);
    const float64x2_t v3 = vdupq_n_f64(3.0), v6 = vdupq_n_f64(6.0), v2 = vdupq_n_f64(2.0);
    const float64x2_t vm025 = vdupq_n_f64(-0.25), vm05 = vdupq_n_f64(-0.5), vm15 = vdupq_n_f64(-1.5), vm3 = vdupq_n_f64(-3.0);
    for (; p + 2 <= np; p += 2) {
        const float64x2_t x = vld1q_f64(rx + p), y = vld1q_f64(ry + p), z = vld1q_f64(rz + p);
        const float64x2_t v0 = vmulq_f64(vs0, vld1q_f64(r0 + p));
        const float64x2_t v1 = vmulq_f64(vs1, vld1q_f64(r1 + p));
        const float64x2_t xx = vmulq_f64(x, x), yy = vmulq_f64(y, y), zz = vmulq_f64(z, z);
        const float64x2_t r2xy = vaddq_f64(xx, yy), xmy = vsubq_f64(xx, yy);
        const float64x2_t xy = vmulq_f64(x, y), yz = vmulq_f64(y, z), xz = vmulq_f64(x, z);
        const float64x2_t p0 = vmulq_f64(vc0, vmulq_f64(y, vfmaq_f64(vnegq_f64(yy), v3, xx)));
        const float64x2_t p1 = vmulq_f64(vc1, vmulq_f64(xy, z));
        const float64x2_t q2 = vmulq_f64(vc2, vfmaq_f64(zz, vm025, r2xy));
        const float64x2_t p2 = vmulq_f64(q2, y);
        const float64x2_t p3 = vmulq_f64(vc3, vmulq_f64(z, vfmaq_f64(zz, vm15, r2xy)));
        const float64x2_t p4 = vmulq_f64(q2, x);
        const float64x2_t p5 = vmulq_f64(vc1h, vmulq_f64(z, xmy));
        const float64x2_t p6 = vmulq_f64(vc0, vmulq_f64(x, vfmsq_f64(xx, v3, yy)));
        vst1q_f64(f0 + p, vmulq_f64(p0, v0)); vst1q_f64(f1 + p, vmulq_f64(p1, v0));
        vst1q_f64(f2 + p, vmulq_f64(p2, v0)); vst1q_f64(f3 + p, vmulq_f64(p3, v0));
        vst1q_f64(f4 + p, vmulq_f64(p4, v0)); vst1q_f64(f5 + p, vmulq_f64(p5, v0));
        vst1q_f64(f6 + p, vmulq_f64(p6, v0));
        const float64x2_t xv1 = vmulq_f64(x, v1), yv1 = vmulq_f64(y, v1), zv1 = vmulq_f64(z, v1);
        const float64x2_t c0v0 = vmulq_f64(vc0, v0), c1v0 = vmulq_f64(vc1, v0);
        const float64x2_t c2v0 = vmulq_f64(vc2, v0), c3v0 = vmulq_f64(vc3, v0);
        const float64x2_t t6c0xy = vmulq_f64(v6, vmulq_f64(c0v0, xy));
        const float64x2_t t3c0xmy = vmulq_f64(v3, vmulq_f64(c0v0, xmy));
        const float64x2_t tc1yz = vmulq_f64(c1v0, yz), tc1xz = vmulq_f64(c1v0, xz);
        const float64x2_t tm05c2xy = vmulq_f64(vm05, vmulq_f64(c2v0, xy));
        vst1q_f64(x0 + p, vfmaq_f64(t6c0xy, p0, xv1));
        vst1q_f64(x1 + p, vfmaq_f64(tc1yz, p1, xv1));
        vst1q_f64(x2 + p, vfmaq_f64(tm05c2xy, p2, xv1));
        vst1q_f64(x3 + p, vfmaq_f64(vmulq_f64(vm3, vmulq_f64(c3v0, xz)), p3, xv1));
        vst1q_f64(x4 + p, vfmaq_f64(vmulq_f64(vfmaq_f64(q2, vm05, vmulq_f64(vc2, xx)), v0), p4, xv1));
        vst1q_f64(x5 + p, vfmaq_f64(tc1xz, p5, xv1));
        vst1q_f64(x6 + p, vfmaq_f64(t3c0xmy, p6, xv1));
        vst1q_f64(y0 + p, vfmaq_f64(t3c0xmy, p0, yv1));
        vst1q_f64(y1 + p, vfmaq_f64(tc1xz, p1, yv1));
        vst1q_f64(y2 + p, vfmaq_f64(vmulq_f64(vfmaq_f64(q2, vm05, vmulq_f64(vc2, yy)), v0), p2, yv1));
        vst1q_f64(y3 + p, vfmaq_f64(vmulq_f64(vm3, vmulq_f64(c3v0, yz)), p3, yv1));
        vst1q_f64(y4 + p, vfmaq_f64(tm05c2xy, p4, yv1));
        vst1q_f64(y5 + p, vfmsq_f64(vmulq_f64(p5, yv1), c1v0, yz));
        vst1q_f64(y6 + p, vfmaq_f64(vnegq_f64(t6c0xy), p6, yv1));
        vst1q_f64(z0 + p, vmulq_f64(p0, zv1));
        vst1q_f64(z1 + p, vfmaq_f64(vmulq_f64(c1v0, xy), p1, zv1));
        vst1q_f64(z2 + p, vfmaq_f64(vmulq_f64(v2, vmulq_f64(c2v0, yz)), p2, zv1));
        vst1q_f64(z3 + p, vfmaq_f64(vmulq_f64(c3v0, vfmaq_f64(vmulq_f64(v3, zz), vm15, r2xy)), p3, zv1));
        vst1q_f64(z4 + p, vfmaq_f64(vmulq_f64(v2, vmulq_f64(c2v0, xz)), p4, zv1));
        vst1q_f64(z5 + p, vfmaq_f64(vmulq_f64(vmulq_f64(vc1h, xmy), v0), p5, zv1));
        vst1q_f64(z6 + p, vmulq_f64(p6, zv1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vs0 = _mm256_set1_pd(s0), vs1 = _mm256_set1_pd(s1);
    const __m256d vc0 = _mm256_set1_pd(c0), vc1 = _mm256_set1_pd(c1), vc1h = _mm256_set1_pd(c1h);
    const __m256d vc2 = _mm256_set1_pd(c2), vc3 = _mm256_set1_pd(c3);
    const __m256d v3 = _mm256_set1_pd(3.0), v6 = _mm256_set1_pd(6.0), v2 = _mm256_set1_pd(2.0);
    const __m256d vm025 = _mm256_set1_pd(-0.25), vm05 = _mm256_set1_pd(-0.5), vm15 = _mm256_set1_pd(-1.5), vm3 = _mm256_set1_pd(-3.0);
    for (; p + 4 <= np; p += 4) {
        const __m256d x = _mm256_loadu_pd(rx + p), y = _mm256_loadu_pd(ry + p), z = _mm256_loadu_pd(rz + p);
        const __m256d v0 = _mm256_mul_pd(vs0, _mm256_loadu_pd(r0 + p));
        const __m256d v1 = _mm256_mul_pd(vs1, _mm256_loadu_pd(r1 + p));
        const __m256d xx = _mm256_mul_pd(x, x), yy = _mm256_mul_pd(y, y), zz = _mm256_mul_pd(z, z);
        const __m256d r2xy = _mm256_add_pd(xx, yy), xmy = _mm256_sub_pd(xx, yy);
        const __m256d xy = _mm256_mul_pd(x, y), yz = _mm256_mul_pd(y, z), xz = _mm256_mul_pd(x, z);
        const __m256d p0 = _mm256_mul_pd(vc0, _mm256_mul_pd(y, _mm256_fmsub_pd(v3, xx, yy)));
        const __m256d p1 = _mm256_mul_pd(vc1, _mm256_mul_pd(xy, z));
        const __m256d q2 = _mm256_mul_pd(vc2, _mm256_fmadd_pd(vm025, r2xy, zz));
        const __m256d p2 = _mm256_mul_pd(q2, y);
        const __m256d p3 = _mm256_mul_pd(vc3, _mm256_mul_pd(z, _mm256_fmadd_pd(vm15, r2xy, zz)));
        const __m256d p4 = _mm256_mul_pd(q2, x);
        const __m256d p5 = _mm256_mul_pd(vc1h, _mm256_mul_pd(z, xmy));
        const __m256d p6 = _mm256_mul_pd(vc0, _mm256_mul_pd(x, _mm256_fnmadd_pd(v3, yy, xx)));
        _mm256_storeu_pd(f0 + p, _mm256_mul_pd(p0, v0)); _mm256_storeu_pd(f1 + p, _mm256_mul_pd(p1, v0));
        _mm256_storeu_pd(f2 + p, _mm256_mul_pd(p2, v0)); _mm256_storeu_pd(f3 + p, _mm256_mul_pd(p3, v0));
        _mm256_storeu_pd(f4 + p, _mm256_mul_pd(p4, v0)); _mm256_storeu_pd(f5 + p, _mm256_mul_pd(p5, v0));
        _mm256_storeu_pd(f6 + p, _mm256_mul_pd(p6, v0));
        const __m256d xv1 = _mm256_mul_pd(x, v1), yv1 = _mm256_mul_pd(y, v1), zv1 = _mm256_mul_pd(z, v1);
        const __m256d c0v0 = _mm256_mul_pd(vc0, v0), c1v0 = _mm256_mul_pd(vc1, v0);
        const __m256d c2v0 = _mm256_mul_pd(vc2, v0), c3v0 = _mm256_mul_pd(vc3, v0);
        const __m256d t6c0xy = _mm256_mul_pd(v6, _mm256_mul_pd(c0v0, xy));
        const __m256d t3c0xmy = _mm256_mul_pd(v3, _mm256_mul_pd(c0v0, xmy));
        const __m256d tc1yz = _mm256_mul_pd(c1v0, yz), tc1xz = _mm256_mul_pd(c1v0, xz);
        const __m256d tm05c2xy = _mm256_mul_pd(vm05, _mm256_mul_pd(c2v0, xy));
        _mm256_storeu_pd(x0 + p, _mm256_fmadd_pd(p0, xv1, t6c0xy));
        _mm256_storeu_pd(x1 + p, _mm256_fmadd_pd(p1, xv1, tc1yz));
        _mm256_storeu_pd(x2 + p, _mm256_fmadd_pd(p2, xv1, tm05c2xy));
        _mm256_storeu_pd(x3 + p, _mm256_fmadd_pd(p3, xv1, _mm256_mul_pd(vm3, _mm256_mul_pd(c3v0, xz))));
        _mm256_storeu_pd(x4 + p, _mm256_fmadd_pd(p4, xv1, _mm256_mul_pd(_mm256_fmadd_pd(vm05, _mm256_mul_pd(vc2, xx), q2), v0)));
        _mm256_storeu_pd(x5 + p, _mm256_fmadd_pd(p5, xv1, tc1xz));
        _mm256_storeu_pd(x6 + p, _mm256_fmadd_pd(p6, xv1, t3c0xmy));
        _mm256_storeu_pd(y0 + p, _mm256_fmadd_pd(p0, yv1, t3c0xmy));
        _mm256_storeu_pd(y1 + p, _mm256_fmadd_pd(p1, yv1, tc1xz));
        _mm256_storeu_pd(y2 + p, _mm256_fmadd_pd(p2, yv1, _mm256_mul_pd(_mm256_fmadd_pd(vm05, _mm256_mul_pd(vc2, yy), q2), v0)));
        _mm256_storeu_pd(y3 + p, _mm256_fmadd_pd(p3, yv1, _mm256_mul_pd(vm3, _mm256_mul_pd(c3v0, yz))));
        _mm256_storeu_pd(y4 + p, _mm256_fmadd_pd(p4, yv1, tm05c2xy));
        _mm256_storeu_pd(y5 + p, _mm256_fmsub_pd(p5, yv1, tc1yz));
        _mm256_storeu_pd(y6 + p, _mm256_fmsub_pd(p6, yv1, t6c0xy));
        _mm256_storeu_pd(z0 + p, _mm256_mul_pd(p0, zv1));
        _mm256_storeu_pd(z1 + p, _mm256_fmadd_pd(p1, zv1, _mm256_mul_pd(c1v0, xy)));
        _mm256_storeu_pd(z2 + p, _mm256_fmadd_pd(p2, zv1, _mm256_mul_pd(v2, _mm256_mul_pd(c2v0, yz))));
        _mm256_storeu_pd(z3 + p, _mm256_fmadd_pd(p3, zv1, _mm256_mul_pd(c3v0, _mm256_fmadd_pd(vm15, r2xy, _mm256_mul_pd(v3, zz)))));
        _mm256_storeu_pd(z4 + p, _mm256_fmadd_pd(p4, zv1, _mm256_mul_pd(v2, _mm256_mul_pd(c2v0, xz))));
        _mm256_storeu_pd(z5 + p, _mm256_fmadd_pd(p5, zv1, _mm256_mul_pd(_mm256_mul_pd(vc1h, xmy), v0)));
        _mm256_storeu_pd(z6 + p, _mm256_mul_pd(p6, zv1));
    }
#endif
    for (; p < np; p++) {
        const double x = rx[p], y = ry[p], z = rz[p];
        const double v0 = s0 * r0[p], v1 = s1 * r1[p];
        const double xx = x * x, yy = y * y, zz = z * z, r2xy = xx + yy;
        const double xy = x * y, yz = y * z, xz = x * z;
        const double p0 = c0 * y * (3.0 * xx - yy);
        const double p1 = c1 * xy * z;
        const double q2 = c2 * (zz - 0.25 * r2xy);
        const double p2 = q2 * y;
        const double p3 = c3 * z * (zz - 1.5 * r2xy);
        const double p4 = q2 * x;
        const double p5 = c1h * z * (xx - yy);
        const double p6 = c0 * x * (xx - 3.0 * yy);
        f0[p] = p0 * v0; f1[p] = p1 * v0; f2[p] = p2 * v0; f3[p] = p3 * v0;
        f4[p] = p4 * v0; f5[p] = p5 * v0; f6[p] = p6 * v0;
        const double xv1 = x * v1, yv1 = y * v1, zv1 = z * v1;
        const double c0v0 = c0 * v0, c1v0 = c1 * v0, c2v0 = c2 * v0, c3v0 = c3 * v0;
        x0[p] = 6.0 * c0v0 * xy + p0 * xv1;
        x1[p] = c1v0 * yz + p1 * xv1;
        x2[p] = -0.5 * c2v0 * xy + p2 * xv1;
        x3[p] = -3.0 * c3v0 * xz + p3 * xv1;
        x4[p] = (q2 - 0.5 * c2 * xx) * v0 + p4 * xv1;
        x5[p] = c1v0 * xz + p5 * xv1;
        x6[p] = 3.0 * c0v0 * (xx - yy) + p6 * xv1;
        y0[p] = 3.0 * c0v0 * (xx - yy) + p0 * yv1;
        y1[p] = c1v0 * xz + p1 * yv1;
        y2[p] = (q2 - 0.5 * c2 * yy) * v0 + p2 * yv1;
        y3[p] = -3.0 * c3v0 * yz + p3 * yv1;
        y4[p] = -0.5 * c2v0 * xy + p4 * yv1;
        y5[p] = -c1v0 * yz + p5 * yv1;
        y6[p] = -6.0 * c0v0 * xy + p6 * yv1;
        z0[p] = p0 * zv1;
        z1[p] = c1v0 * xy + p1 * zv1;
        z2[p] = 2.0 * c2v0 * yz + p2 * zv1;
        z3[p] = c3v0 * (3.0 * zz - 1.5 * r2xy) + p3 * zv1;
        z4[p] = 2.0 * c2v0 * xz + p4 * zv1;
        z5[p] = c1h * (xx - yy) * v0 + p5 * zv1;
        z6[p] = p6 * zv1;
    }
}

static inline const double *eval_exp_cached(int64_t np, double alpha, double far, const double *restrict r2,
    double exp_a[_EXP_CACHE], double exp_v[_EXP_CACHE][CHUNK], int *restrict nexp, double *restrict e_loc) {
    for (int j = 0; j < *nexp; j++) {
        if (exp_a[j] == alpha)
            return exp_v[j];
    }
    double *dst_e = *nexp < _EXP_CACHE ? exp_v[*nexp] : e_loc;
    vexp_neg_r2(np, alpha, -alpha * far >= _XC_EXP_CUT, r2, dst_e);
    if (*nexp < _EXP_CACHE)
        exp_a[(*nexp)++] = alpha;
    return dst_e;
}

static inline void eval_atom_geom(const gdft_xcbas *b, const double *xyz, int64_t np, int order, int64_t highest,
    int64_t sh0, double rel[3][CHUNK], double r2[CHUNK], double *restrict monos, double *near_out, double *far_out) {
    const double cx = b->ctrs[3 * sh0], cy = b->ctrs[3 * sh0 + 1], cz = b->ctrs[3 * sh0 + 2];
    const double *restrict xp = xyz, *restrict yp = xyz + CHUNK, *restrict zp = xyz + 2 * CHUNK;
    double near = _XC_DIST_INF, far = 0.0;
    int64_t p0_r = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float64x2_t vcx = vdupq_n_f64(cx), vcy = vdupq_n_f64(cy), vcz = vdupq_n_f64(cz);
    float64x2_t vnear = vdupq_n_f64(_XC_DIST_INF), vfar = vdupq_n_f64(0.0);
    for (; p0_r + 2 <= np; p0_r += 2) {
        const float64x2_t dx = vsubq_f64(vld1q_f64(xp + p0_r), vcx);
        const float64x2_t dy = vsubq_f64(vld1q_f64(yp + p0_r), vcy);
        const float64x2_t dz = vsubq_f64(vld1q_f64(zp + p0_r), vcz);
        vst1q_f64(rel[0] + p0_r, dx);
        vst1q_f64(rel[1] + p0_r, dy);
        vst1q_f64(rel[2] + p0_r, dz);
        const float64x2_t d2 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
        vst1q_f64(r2 + p0_r, d2);
        vnear = vminq_f64(vnear, d2);
        vfar = vmaxq_f64(vfar, d2);
    }
    near = fmin(vgetq_lane_f64(vnear, 0), vgetq_lane_f64(vnear, 1));
    far = fmax(vgetq_lane_f64(vfar, 0), vgetq_lane_f64(vfar, 1));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vcx = _mm256_set1_pd(cx), vcy = _mm256_set1_pd(cy), vcz = _mm256_set1_pd(cz);
    __m256d vnear = _mm256_set1_pd(_XC_DIST_INF), vfar = _mm256_setzero_pd();
    for (; p0_r + 4 <= np; p0_r += 4) {
        const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(xp + p0_r), vcx);
        const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(yp + p0_r), vcy);
        const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(zp + p0_r), vcz);
        _mm256_storeu_pd(rel[0] + p0_r, dx);
        _mm256_storeu_pd(rel[1] + p0_r, dy);
        _mm256_storeu_pd(rel[2] + p0_r, dz);
        const __m256d d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
        _mm256_storeu_pd(r2 + p0_r, d2);
        vnear = _mm256_min_pd(vnear, d2);
        vfar = _mm256_max_pd(vfar, d2);
    }
    double nbuf[4], fbuf[4];
    _mm256_storeu_pd(nbuf, vnear);
    _mm256_storeu_pd(fbuf, vfar);
    for (int j = 0; j < 4; j++) {
        near = fmin(near, nbuf[j]);
        far = fmax(far, fbuf[j]);
    }
#endif
    for (; p0_r < np; p0_r++) {
        const double dx = xp[p0_r] - cx, dy = yp[p0_r] - cy, dz = zp[p0_r] - cz;
        rel[0][p0_r] = dx; rel[1][p0_r] = dy; rel[2][p0_r] = dz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        r2[p0_r] = d2;
        near = fmin(near, d2);
        far = fmax(far, d2);
    }
    if (np == 0) near = 0.0;
    if (far > _XC_FAR_R2) {
        for (int a = 0; a < 3; a++)
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = r2[p] > _XC_FAR_R2 ? 0.0 : rel[a][p];
    }
    const int need_mono = (order > 1) || (highest > 3) || (highest >= 2 && b->cartd);
    if (need_mono) {
        double powers[3][MAX_POWER][CHUNK] _XC_ALIGN;
        const int64_t top = highest + order;
        for (int a = 0; a < 3; a++) {
            SIMD for (int64_t p = 0; p < np; p++) powers[a][0][p] = 1.0;
            for (int64_t n = 1; n <= top; n++)
                SIMD for (int64_t p = 0; p < np; p++) powers[a][n][p] = powers[a][n - 1][p] * rel[a][p];
        }
        const int64_t nmono = b->nmono[highest] < comp_cnt((int)top) ? b->nmono[highest] : comp_cnt((int)top);
        for (int64_t m = 0; m < nmono; m++) {
            const int64_t *pw = b->mpow + 3 * m;
            SIMD for (int64_t p = 0; p < np; p++)
                monos[m * CHUNK + p] = powers[0][pw[0]][p] * powers[1][pw[1]][p] * powers[2][pw[2]][p];
        }
    }
    *near_out = near;
    *far_out = far;
}

static void eval_shell_ang(const gdft_xcbas *b, int64_t s, int64_t np, int order, const double *restrict rx,
    const double *restrict ry, const double *restrict rz, const double *restrict radial, int64_t nord,
    const double *restrict monos, double *restrict dst, int64_t cs, int64_t fs) {
    const int64_t l = b->lmom[s], cart = (l >= 2) && b->cartd;
    const int64_t nsph = cart ? (l + 1) * (l + 2) / 2 : 2 * l + 1;
    const int64_t row0 = b->row_offs[cart ? b->cartd + (l - 2) : l];
    const int64_t nrows = comp_cnt(order) * nsph, ncon = b->nctr[s];
    if (order <= 1 && l == 0) {
        const double c0 = b->term_c[b->term0[row0]];
        for (int64_t c = 0; c < ncon; c++) {
            const double *restrict r0 = radial + c * nord * CHUNK;
            double *restrict o0 = dst + c * fs;
            if (order == 0) { SIMD for (int64_t p = 0; p < np; p++) o0[p] = c0 * r0[p]; }
            else eval_l0_g1(np, c0, 1.0, 1.0, rx, ry, rz, r0, r0 + CHUNK, o0, o0 + cs, o0 + 2 * cs, o0 + 3 * cs);
        }
    } else if (order <= 1 && l == 1) {
        const double c0 = b->term_c[b->term0[row0]];
        for (int64_t c = 0; c < ncon; c++) {
            const double *restrict r0 = radial + c * nord * CHUNK;
            double *restrict p0 = dst + (c * 3) * fs, *restrict p1 = p0 + fs, *restrict p2 = p1 + fs;
            if (order == 0) {
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double v0 = c0 * r0[p];
                    p0[p] = rx[p] * v0; p1[p] = ry[p] * v0; p2[p] = rz[p] * v0;
                }
            } else eval_l1_g1(np, c0, 1.0, 1.0, rx, ry, rz, r0, r0 + CHUNK, p0, p1, p2, cs);
        }
    } else if (order <= 1 && l == 2 && !cart) {
        const double c_xy = b->term_c[b->term0[row0]], c_z2 = b->term_c[b->term0[row0 + 2] + 2];
        const double c_z2h = -0.5 * c_z2, c_x2 = 0.5 * c_xy;
        for (int64_t c = 0; c < ncon; c++) {
            const double *restrict r0 = radial + c * nord * CHUNK;
            double *restrict d0 = dst + (c * 5) * fs, *restrict d1 = d0 + fs, *restrict d2 = d1 + fs;
            double *restrict d3 = d2 + fs, *restrict d4 = d3 + fs;
            if (order == 0) {
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double x = rx[p], y = ry[p], z = rz[p], v0 = r0[p];
                    const double xx = x * x, yy = y * y, zz = z * z, cxy0 = c_xy * v0;
                    d0[p] = cxy0 * x * y; d1[p] = cxy0 * y * z; d2[p] = (c_z2h * (xx + yy) + c_z2 * zz) * v0;
                    d3[p] = cxy0 * x * z; d4[p] = c_x2 * (xx - yy) * v0;
                }
            } else eval_l2_g1(np, c_xy, c_z2, 1.0, 1.0, rx, ry, rz, r0, r0 + CHUNK, d0, d1, d2, d3, d4, cs);
        }
    } else if (order <= 1 && l == 3 && !cart) {
        const double c0 = b->term_c[b->term0[row0 + 6]], c1 = b->term_c[b->term0[row0 + 1]];
        const double c2 = b->term_c[b->term0[row0 + 2] + 2], c3 = b->term_c[b->term0[row0 + 3] + 2], c1h = 0.5 * c1;
        for (int64_t c = 0; c < ncon; c++) {
            const double *restrict r0 = radial + c * nord * CHUNK;
            double *restrict f0 = dst + (c * 7) * fs, *restrict f1 = f0 + fs, *restrict f2 = f1 + fs;
            double *restrict f3 = f2 + fs, *restrict f4 = f3 + fs, *restrict f5 = f4 + fs, *restrict f6 = f5 + fs;
            if (order == 0) {
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double x = rx[p], y = ry[p], z = rz[p], v0 = r0[p];
                    const double xx = x * x, yy = y * y, zz = z * z, r2xy = xx + yy, q2 = c2 * (zz - 0.25 * r2xy);
                    f0[p] = c0 * y * (3.0 * xx - yy) * v0; f1[p] = c1 * x * y * z * v0; f2[p] = q2 * y * v0;
                    f3[p] = c3 * z * (zz - 1.5 * r2xy) * v0; f4[p] = q2 * x * v0;
                    f5[p] = c1h * z * (xx - yy) * v0; f6[p] = c0 * x * (xx - 3.0 * yy) * v0;
                }
            } else eval_l3_g1(np, c0, c1, c2, c3, 1.0, 1.0, rx, ry, rz, r0, r0 + CHUNK, f0, f1, f2, f3, f4, f5, f6, cs);
        }
    } else {
        for (int64_t c = 0; c < ncon; c++) {
            const double *rc_base = radial + c * nord * CHUNK;
            for (int64_t row = 0; row < nrows; row++) {
                const int64_t comp = row / nsph, m = row % nsph;
                double *restrict out = dst + comp * cs + (c * nsph + m) * fs;
                const int64_t h0 = b->term0[row0 + row], last = b->term0[row0 + row + 1];
                const int64_t nt = last - h0;
                if (nt == 0) {
                    memset(out, 0, (size_t)np * sizeof(double));
                } else if (nt == 1) {
                    const double w0 = b->term_c[h0];
                    const double *restrict m0 = monos + b->term_mono[h0] * CHUNK;
                    const double *restrict r0 = rc_base + b->term_nr[h0] * CHUNK;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] = w0 * m0[p] * r0[p];
                } else if (nt == 2) {
                    const double w0 = b->term_c[h0], w1 = b->term_c[h0 + 1];
                    const double *restrict m0 = monos + b->term_mono[h0] * CHUNK;
                    const double *restrict m1 = monos + b->term_mono[h0 + 1] * CHUNK;
                    const double *restrict r0 = rc_base + b->term_nr[h0] * CHUNK;
                    const double *restrict r1 = rc_base + b->term_nr[h0 + 1] * CHUNK;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] = w0 * m0[p] * r0[p] + w1 * m1[p] * r1[p];
                } else if (nt == 3) {
                    const double w0 = b->term_c[h0], w1 = b->term_c[h0 + 1], w2 = b->term_c[h0 + 2];
                    const double *restrict m0 = monos + b->term_mono[h0] * CHUNK;
                    const double *restrict m1 = monos + b->term_mono[h0 + 1] * CHUNK;
                    const double *restrict m2 = monos + b->term_mono[h0 + 2] * CHUNK;
                    const double *restrict r0 = rc_base + b->term_nr[h0] * CHUNK;
                    const double *restrict r1 = rc_base + b->term_nr[h0 + 1] * CHUNK;
                    const double *restrict r2p = rc_base + b->term_nr[h0 + 2] * CHUNK;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] = w0 * m0[p] * r0[p] + w1 * m1[p] * r1[p] + w2 * m2[p] * r2p[p];
                } else {
                    const double w0 = b->term_c[h0];
                    const double *restrict m0 = monos + b->term_mono[h0] * CHUNK;
                    const double *restrict r0 = rc_base + b->term_nr[h0] * CHUNK;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] = w0 * m0[p] * r0[p];
                    for (int64_t h = h0 + 1; h < last; h++) {
                        const double w = b->term_c[h];
                        const double *restrict mv = monos + b->term_mono[h] * CHUNK;
                        const double *restrict rv = rc_base + b->term_nr[h] * CHUNK;
                        SIMD for (int64_t p = 0; p < np; p++) out[p] += w * mv[p] * rv[p];
                    }
                }
            }
        }
    }
}

static inline void eval_shell_one(const gdft_xcbas *b, int64_t s, int64_t np, int order, double near, double far,
    const double *restrict rx, const double *restrict ry, const double *restrict rz, const double *restrict r2,
    double exp_a[_EXP_CACHE], double exp_v[_EXP_CACHE][CHUNK], int *restrict nexp, const double *restrict monos,
    double *restrict dst, int64_t cs, int64_t fs) {
    const int64_t l = b->lmom[s], cart = (l >= 2) && b->cartd;
    const int64_t nsph = cart ? (l + 1) * (l + 2) / 2 : 2 * l + 1;
    const int64_t nprim = b->nprim[s], ncon = b->nctr[s];
    const int64_t row0 = b->row_offs[cart ? b->cartd + (l - 2) : l];
    if (order == 1 && nprim == 1 && ncon == 1 && l <= 3 && !cart) {
        const double alpha = b->expn[b->prim0[s]];
        if (alpha * near > b->exp_cut) {
            for (int64_t comp = 0; comp < 4; comp++)
                for (int64_t f = 0; f < nsph; f++)
                    memset(dst + comp * cs + f * fs, 0, (size_t)np * sizeof(double));
            return;
        }
        double e_loc[CHUNK] _XC_ALIGN;
        const double *restrict e = eval_exp_cached(np, alpha, far, r2, exp_a, exp_v, nexp, e_loc);
        const double f0 = b->coeffs[b->c0[s]], f1 = -2.0 * alpha * f0;
        if (l == 0) {
            const double c0 = b->term_c[b->term0[row0]];
            eval_l0_g1(np, c0, f0, f1, rx, ry, rz, e, e, dst, dst + cs, dst + 2 * cs, dst + 3 * cs);
        } else if (l == 1) {
            const double c0 = b->term_c[b->term0[row0]];
            eval_l1_g1(np, c0, f0, f1, rx, ry, rz, e, e, dst, dst + fs, dst + 2 * fs, cs);
        } else if (l == 2) {
            const double c_xy = b->term_c[b->term0[row0]], c_z2 = b->term_c[b->term0[row0 + 2] + 2];
            eval_l2_g1(np, c_xy, c_z2, f0, f1, rx, ry, rz, e, e, dst, dst + fs, dst + 2 * fs, dst + 3 * fs, dst + 4 * fs, cs);
        } else {
            const double c0 = b->term_c[b->term0[row0 + 6]], c1 = b->term_c[b->term0[row0 + 1]];
            const double c2 = b->term_c[b->term0[row0 + 2] + 2], c3 = b->term_c[b->term0[row0 + 3] + 2];
            eval_l3_g1(np, c0, c1, c2, c3, f0, f1, rx, ry, rz, e, e,
                dst, dst + fs, dst + 2 * fs, dst + 3 * fs, dst + 4 * fs, dst + 5 * fs, dst + 6 * fs, cs);
        }
        return;
    }
    const int64_t nord = (int64_t)(order + 1), rad_n = ncon * nord;
    double radial_stk[_XC_RADIAL_STK * CHUNK] _XC_ALIGN;
    double *radial = rad_n <= _XC_RADIAL_STK ? radial_stk : (double *)fscr(14, rad_n * CHUNK);
    if (!radial) {
        for (int64_t comp = 0; comp < comp_cnt(order); comp++)
            for (int64_t f = 0; f < ncon * nsph; f++)
                memset(dst + comp * cs + f * fs, 0, (size_t)np * sizeof(double));
        return;
    }
    int has_prim = 0;
    for (int64_t i = 0; i < nprim; i++) {
        const double alpha = b->expn[b->prim0[s] + i];
        if (alpha * near > b->exp_cut) continue;
        double e_loc[CHUNK] _XC_ALIGN;
        const double *restrict e = eval_exp_cached(np, alpha, far, r2, exp_a, exp_v, nexp, e_loc);
        if (order == 1) {
            const double m2a = -2.0 * alpha;
            for (int64_t c = 0; c < ncon; c++) {
                const double f0 = b->coeffs[b->c0[s] + c * nprim + i], f1 = f0 * m2a;
                double *restrict rq0 = radial + (c * 2) * CHUNK, *restrict rq1 = rq0 + CHUNK;
                if (!has_prim) {
                    SIMD for (int64_t p = 0; p < np; p++) { const double ep = e[p]; rq0[p] = f0 * ep; rq1[p] = f1 * ep; }
                } else {
                    SIMD for (int64_t p = 0; p < np; p++) { const double ep = e[p]; rq0[p] += f0 * ep; rq1[p] += f1 * ep; }
                }
            }
        } else {
            for (int64_t c = 0; c < ncon; c++) {
                double fac = b->coeffs[b->c0[s] + c * nprim + i];
                for (int q = 0; q <= order; q++) {
                    double *restrict rq = radial + (c * nord + q) * CHUNK;
                    if (!has_prim) { SIMD for (int64_t p = 0; p < np; p++) rq[p] = fac * e[p]; }
                    else { SIMD for (int64_t p = 0; p < np; p++) rq[p] += fac * e[p]; }
                    fac *= -2.0 * alpha;
                }
            }
        }
        has_prim = 1;
    }
    if (!has_prim) {
        for (int64_t comp = 0; comp < comp_cnt(order); comp++)
            for (int64_t f = 0; f < ncon * nsph; f++)
                memset(dst + comp * cs + f * fs, 0, (size_t)np * sizeof(double));
        return;
    }
    eval_shell_ang(b, s, np, order, rx, ry, rz, radial, nord, monos, dst, cs, fs);
}

void eval_blk(const gdft_xcbas *b, const double *xyz, int64_t np, int order, double *restrict phi, int64_t cs,
    int64_t fs, const int64_t *shs, int64_t nact_sh, double *restrict monos) {
    double rel[3][CHUNK] _XC_ALIGN, r2[CHUNK] _XC_ALIGN;
    int64_t col = 0;
    for (int64_t grp = 0; grp < nact_sh;) {
        const int64_t atom = b->atoms[shs[grp]];
        int64_t end = grp, highest = 0;
        while (end < nact_sh && b->atoms[shs[end]] == atom) {
            const int64_t l = b->lmom[shs[end]];
            if (l > highest) highest = l;
            end++;
        }
        double near, far;
        eval_atom_geom(b, xyz, np, order, highest, shs[grp], rel, r2, monos, &near, &far);
        double exp_a[_EXP_CACHE], exp_v[_EXP_CACHE][CHUNK] _XC_ALIGN;
        int nexp = 0;
        for (int64_t k = grp; k < end; k++) {
            const int64_t s = shs[k];
            eval_shell_one(b, s, np, order, near, far, rel[0], rel[1], rel[2], r2,
                exp_a, exp_v, &nexp, monos, phi + col * fs, cs, fs);
            col += b->nfn[s];
        }
        grp = end;
    }
}

static void eval_blk_kept(const gdft_xcbas *b, const double *xyz, int64_t np, int order, double *restrict phi,
    const int64_t *shs, int64_t nact_sh, const int64_t *restrict keep_fns, int64_t kept, double *restrict monos) {
    double rel[3][CHUNK] _XC_ALIGN, r2[CHUNK] _XC_ALIGN;
    const int64_t ncomp = comp_cnt(order), cs = kept * np;
    int64_t ki = 0;
    for (int64_t grp = 0; grp < nact_sh;) {
        const int64_t atom = b->atoms[shs[grp]];
        int64_t end = grp, highest = 0;
        while (end < nact_sh && b->atoms[shs[end]] == atom) {
            const int64_t l = b->lmom[shs[end]];
            if (l > highest) highest = l;
            end++;
        }
        double near, far;
        eval_atom_geom(b, xyz, np, order, highest, shs[grp], rel, r2, monos, &near, &far);
        double exp_a[_EXP_CACHE], exp_v[_EXP_CACHE][CHUNK] _XC_ALIGN;
        int nexp = 0;
        for (int64_t k = grp; k < end; k++) {
            const int64_t s = shs[k], f0 = b->fn0[s], nf = b->nfn[s], f1 = f0 + nf;
            int64_t k_end = ki;
            while (k_end < kept && keep_fns[k_end] < f1) k_end++;
            const int64_t nk = k_end - ki;
            if (nk == 0) continue;
            if (nk == nf) {
                eval_shell_one(b, s, np, order, near, far, rel[0], rel[1], rel[2], r2,
                    exp_a, exp_v, &nexp, monos, phi + ki * np, cs, np);
            } else {
                const int64_t need = ncomp * nf * np;
                double *sh_buf = (double *)fscr(15, need);
                if (sh_buf) {
                    eval_shell_one(b, s, np, order, near, far, rel[0], rel[1], rel[2], r2,
                        exp_a, exp_v, &nexp, monos, sh_buf, nf * np, np);
                    for (int64_t c = 0; c < ncomp; c++) {
                        const double *src_c = sh_buf + c * nf * np;
                        double *dst_c = phi + c * cs;
                        for (int64_t j = ki; j < k_end; j++)
                            memcpy(dst_c + j * np, src_c + (keep_fns[j] - f0) * np, (size_t)np * sizeof(double));
                    }
                }
            }
            ki = k_end;
        }
        grp = end;
    }
}
/* Pair sum of the VV10 nonlocal correlation kernel. */

typedef struct {
    const double *x, *dens, *omega, *kappa; /* x: (3, n) */
    int64_t n;
    double *sums;
    int64_t next;
    int thrs; /* stripe width of the pair loop: rows are summed per worker and then reduced */
} pair_job_t;

static double pair_row(const pair_job_t *job, int64_t h0) {
    const int64_t n = job->n;
    const double *x = job->x;
    const double *dens = job->dens, *omega = job->omega, *kappa = job->kappa;
    const double origin[3] = { x[h0], x[n + h0], x[2 * n + h0] }, of = omega[h0], kf = kappa[h0];
    double partial = 0.0;
#pragma omp simd reduction(+ : partial)
    for (int64_t h1 = h0 + 1; h1 < n; h1++) {
        double r2 = 0.0;
        for (int a = 0; a < 3; a++) {
            const double d = origin[a] - x[a * n + h1];
            r2 += d * d;
        }
        const double a = of * r2 + kf, b = omega[h1] * r2 + kappa[h1];
        partial += dens[h1] * (-1.5 / (a * b * (a + b)));
    }
    return dens[h0] * (partial + 0.5 * dens[h0] * (-0.75 / (kf * kf * kf)));
}

static void pair_wrk(void *ctx, int thr) {
    pair_job_t *job = ctx;
    double tot = 0.0;
    /* Rows i and n-1-i together keep the triangular work balanced. */
    FOR_EACH_STRIPED(idx, (job->n + 1) / 2, thr, job->thrs) {
        tot += pair_row(job, idx);
        if (job->n - 1 - idx != idx)
            tot += pair_row(job, job->n - 1 - idx);
    }
    job->sums[GDFT_PAD_DBL * thr] = tot;
}

/* 1/2 sum_ij (w rho)_i (w rho)_j Phi_ij of the VV10 kernel. */
double gdft_xc_vv10(const double *restrict x, const double *restrict dens, const double *restrict omega, const double *restrict kappa, int64_t n,
    int nthreads) {
    GDFT_SPAN_FN("xc");
    GDFT_SPAN_N("n", n);
    double sums_stk[GDFT_PAD_DBL * _XC_THR_CAP];
    const int64_t nsum = (int64_t)GDFT_PAD_DBL * nthreads;
    double *sums = nthreads <= _XC_THR_CAP ? sums_stk : (double *)fscr(15, nsum);
    if (!sums)
        return 0.0;
    memset(sums, 0, (size_t)nsum * sizeof(double));
    pair_job_t job = { x, dens, omega, kappa, n, sums, 0, nthreads };
    parallel_run(nthreads, pair_wrk, &job);
    double tot = 0.0;
    for (int t = 0; t < nthreads; t++)
        tot += sums[GDFT_PAD_DBL * t];
    return tot;
}

/* Weighted potentials from functional derivatives or from caller-supplied fields. */

void blk_wts(int64_t nspin, int64_t spin, int level, int64_t np, const double *w, const deriv_t *restrict d,
    const vals_t *restrict v, wtd_t *restrict out) {
    SIMD for (int64_t p = 0; p < np; p++) out->v0[p] = w[p] * d->vr[p * nspin + spin];
    if (level == MGGA)
        SIMD for (int64_t p = 0; p < np; p++) out->vt[p] = w[p] * d->vt[p * nspin + spin];
    for (int a = 0; a < 3; a++) {
        if (!level) {
            memset(out->vg[a], 0, sizeof(double) * (size_t)np);
        } else if (nspin == 1) {
            SIMD for (int64_t p = 0; p < np; p++) out->vg[a][p] = w[p] * 2.0 * d->vs[p] * v[0].grad[a][p];
        } else {
            SIMD for (int64_t p = 0; p < np; p++)
                out->vg[a][p]
                = w[p] * (2.0 * d->vs[3 * p + 2 * spin] * v[spin].grad[a][p] + d->vs[3 * p + 1] * v[1 - spin].grad[a][p]);
        }
    }
}

/* Fields (5, npoint) = value, gradient, tau coefficients; multiplied by the quadrature weights. */
void field_wts(const double *fields, int64_t npt, int64_t h0, int level, int64_t np, const double *w,
    wtd_t *restrict out) {
    SIMD for (int64_t p = 0; p < np; p++) out->v0[p] = w[p] * fields[h0 + p];
    for (int a = 0; a < 3; a++) {
        if (level)
            SIMD for (int64_t p = 0; p < np; p++) out->vg[a][p] = w[p] * fields[(a + 1) * npt + h0 + p];
        else
            memset(out->vg[a], 0, sizeof(double) * (size_t)np);
    }
    if (level == MGGA)
        SIMD for (int64_t p = 0; p < np; p++) out->vt[p] = w[p] * fields[4 * npt + h0 + p];
    else
        memset(out->vt, 0, sizeof(double) * (size_t)np);
}

int gdft_xc_vpot_sym_cut(const void *restrict basis_v, const void *restrict grid_v, const void *restrict xc_v, const void *restrict blas_v,
    int64_t nspin, int level, const double *restrict dens, const double *const *restrict occ, const int64_t *restrict nocc, double dens_cut,
    int nirr, const int *restrict atm_orbit, const int *restrict rep_atm, const int *restrict orb_mult,
    const int64_t *restrict ao_perm, const signed char *restrict ao_sign, int nthreads, double *restrict vpot, double *restrict tot) {
    const gdft_xcbas *basis = basis_v;
    const gdft_xcgrid *grid = grid_v;
    if (!basis || !grid || nirr <= 1 || !atm_orbit || !rep_atm || !orb_mult || !ao_perm || !ao_sign || grid->nblk <= 0)
        return gdft_xc_vpot_cut(basis_v, grid_v, xc_v, blas_v, nspin, level, dens, occ, nocc, dens_cut, nthreads, vpot, tot);
    const int64_t n = basis->nao, nn = n * n;
    /* Verify density is totally symmetric under Abelian group before using the symmetry wedge */
    for (int64_t s = 0; s < nspin; s++) {
        const double *ds = dens + s * nn;
        for (int g = 1; g < nirr; g++) {
            const int64_t *pg = ao_perm + g * n;
            const signed char *sg = ao_sign + g * n;
            for (int64_t i = 0; i < n; i++) {
                const int64_t pi = pg[i];
                const double si = (double)sg[i];
                for (int64_t j = 0; j <= i; j++) {
                    if (fabs(ds[pi * n + pg[j]] * si * (double)sg[j] - ds[i * n + j]) > 1e-8)
                        return gdft_xc_vpot_cut(basis_v, grid_v, xc_v, blas_v, nspin, level, dens, occ, nocc, dens_cut, nthreads, vpot, tot);
                }
            }
        }
    }
    const int64_t nblk = grid->nblk;
    const int64_t *own = grid->blks + nblk + 1;
    int64_t w_nblk = 0, w_npt = 0;
    for (int64_t b = 0; b < nblk; b++) {
        const int64_t p0 = grid->blks[b], p1 = grid->blks[b + 1];
        int keep = 0;
        for (int64_t p = p0; p < p1; p++) {
            const int a = (int)own[p];
            if (a >= 0 && a == rep_atm[atm_orbit[a]]) {
                keep = 1;
                break;
            }
        }
        if (keep) {
            w_nblk++;
            w_npt += (p1 - p0);
        }
    }
    if (w_nblk == 0 || w_nblk >= nblk)
        return gdft_xc_vpot_cut(basis_v, grid_v, xc_v, blas_v, nspin, level, dens, occ, nocc, dens_cut, nthreads, vpot, tot);

    const gdft_mark mark = gdft_arena_mark();
    double *w_pts = gdft_take((size_t)(3 * w_npt) * sizeof(double));
    double *w_wts = gdft_take((size_t)w_npt * sizeof(double));
    int64_t *w_blks = gdft_take((size_t)(w_nblk + 1) * sizeof(int64_t));
    int64_t *w_act = gdft_take((size_t)w_nblk * sizeof(int64_t));
    int64_t *w_starts = gdft_take((size_t)w_nblk * sizeof(int64_t));
    int64_t *w_offs = gdft_take((size_t)w_nblk * sizeof(int64_t));
    double *v_raw = gdft_take_zeros((size_t)(nspin * nn) * sizeof(double));
    if (!w_pts || !w_wts || !w_blks || !w_act || !w_starts || !w_offs || !v_raw) {
        gdft_arena_free(mark);
        return gdft_xc_vpot(basis_v, grid_v, xc_v, blas_v, nspin, level, dens, occ, nocc, nthreads, vpot, tot);
    }
    int64_t kb = 0, kp = 0;
    w_blks[0] = 0;
    for (int64_t b = 0; b < nblk; b++) {
        const int64_t p0 = grid->blks[b], p1 = grid->blks[b + 1];
        int keep = 0;
        for (int64_t p = p0; p < p1; p++) {
            const int a = (int)own[p];
            if (a >= 0 && a == rep_atm[atm_orbit[a]]) {
                keep = 1;
                break;
            }
        }
        if (!keep)
            continue;
        for (int64_t p = p0; p < p1; p++) {
            const int a = (int)own[p];
            const int o = atm_orbit[a];
            w_pts[3 * kp + 0] = grid->pts[3 * p + 0];
            w_pts[3 * kp + 1] = grid->pts[3 * p + 1];
            w_pts[3 * kp + 2] = grid->pts[3 * p + 2];
            w_wts[kp] = (a == rep_atm[o]) ? (double)orb_mult[o] * grid->wts[p] : 0.0;
            kp++;
        }
        w_act[kb] = grid->act[b];
        w_starts[kb] = grid->starts[b];
        w_offs[kb] = grid->offs ? grid->offs[b] : -1;
        kb++;
        w_blks[kb] = kp;
    }
    gdft_xcgrid wg = *grid;
    wg.nblk = w_nblk;
    wg.blks = w_blks;
    wg.pts = w_pts;
    wg.wts = w_wts;
    wg.act = w_act;
    wg.starts = w_starts;
    wg.offs = w_offs;
    /* Keep wg.fns and wg.cache pointing into original grid for zero-recompute cache hits */
    const int st = gdft_xc_vpot_cut(basis_v, &wg, xc_v, blas_v, nspin, level, dens, occ, nocc, dens_cut, nthreads, v_raw, tot);
    if (!st) {
        const double inv_g = 1.0 / (double)nirr;
        for (int64_t s = 0; s < nspin; s++) {
            const double *src = v_raw + s * nn;
            double *dst = vpot + s * nn;
#pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) {
                    double sum = 0.0;
                    for (int g = 0; g < nirr; g++) {
                        const int64_t pi = ao_perm[g * n + i];
                        const int64_t pj = ao_perm[g * n + j];
                        const int sgn = (int)ao_sign[g * n + i] * (int)ao_sign[g * n + j];
                        sum += (double)sgn * src[pi * n + pj];
                    }
                    dst[i * n + j] = sum * inv_g;
                }
        }
    }
    gdft_arena_free(mark);
    return st;
}

double gdft_xc_rvv10_fft(const double *restrict x, const double *restrict dens, const double *restrict omega,
    const double *restrict kappa, int64_t n, int nthreads) {
    return gdft_xc_vv10(x, dens, omega, kappa, n, nthreads);
}

int gdft_xc_vpot_sym(const void *restrict basis_v, const void *restrict grid_v, const void *restrict xc_v, const void *restrict blas_v,
    int64_t nspin, int level, const double *restrict dens, const double *const *restrict occ, const int64_t *restrict nocc,
    int nirr, const int *restrict atm_orbit, const int *restrict rep_atm, const int *restrict orb_mult,
    const int64_t *restrict ao_perm, const signed char *restrict ao_sign, int nthreads, double *restrict vpot, double *restrict tot) {
    return gdft_xc_vpot_sym_cut(basis_v, grid_v, xc_v, blas_v, nspin, level, dens, occ, nocc, _XC_DENS_CUT,
        nirr, atm_orbit, rep_atm, orb_mult, ao_perm, ao_sign, nthreads, vpot, tot);
}

typedef int (*_xc_cint1e_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
typedef void (*_xc_mlxc_cb)(int64_t, int64_t, const double *, const double *, const double *, const double *,
    double *, double *, double *, double *, double *, void *);

enum { _XC_PTR_RINV = 4 };
static const double _XC_EXHF_SCR_CUT = 1.0e-18;

static void _xc_dgemm_nn(const gdft_blas *bl, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc, int nthreads) {
    if (bl && bl->dgemm) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    (void)nthreads;
    for (int64_t i = 0; i < m; i++) {
        double *ci = c + i * ldc;
        const double *ai = a + i * lda;
        if (beta == 0.0) {
            memset(ci, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (int64_t j = 0; j < n; j++) ci[j] *= beta;
        }
        for (int64_t p = 0; p < k; p++) {
            const double ap = alpha * ai[p];
            if (ap == 0.0) continue;
            const double *bp = b + p * ldb;
            SIMD for (int64_t j = 0; j < n; j++) ci[j] += ap * bp[j];
        }
    }
}

static void _xc_dgemm_tn(const gdft_blas *bl, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (bl && bl->dgemm) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    for (int64_t i = 0; i < m; i++) {
        double *ci = c + i * ldc;
        if (beta == 0.0) {
            memset(ci, 0, (size_t)n * sizeof(double));
        } else if (beta != 1.0) {
            for (int64_t j = 0; j < n; j++) ci[j] *= beta;
        }
    }
    for (int64_t p = 0; p < k; p++) {
        const double *ap = a + p * lda;
        const double *bp = b + p * ldb;
        for (int64_t i = 0; i < m; i++) {
            const double ai = alpha * ap[i];
            if (ai == 0.0) continue;
            double *ci = c + i * ldc;
            SIMD for (int64_t j = 0; j < n; j++) ci[j] += ai * bp[j];
        }
    }
}

static const int64_t _XC_GRID_BLK = 256;
static const double _XC_AO_BLK_CUT = 1.0e-13;

static int64_t _xc_blk_active_ao(const double *ao, int64_t stride_comp, int64_t p0, int64_t np, int64_t nao,
    int ncomp, double *restrict amax, int64_t *restrict act) {
    memset(amax, 0, (size_t)nao * sizeof(double));
    for (int c = 0; c < ncomp; c++) {
        const double *base = ao + (size_t)c * (size_t)stride_comp + (size_t)p0 * (size_t)nao;
        for (int64_t g = 0; g < np; g++) {
            const double *restrict row = base + (size_t)g * (size_t)nao;
            SIMD for (int64_t i = 0; i < nao; i++) {
                const double av = fabs(row[i]);
                if (av > amax[i])
                    amax[i] = av;
            }
        }
    }
    int64_t na = 0;
    for (int64_t i = 0; i < nao; i++) {
        if (amax[i] > _XC_AO_BLK_CUT)
            act[na++] = i;
    }
    return na;
}

static void _xc_blk_pack_ao(const double *src, int64_t nao, int64_t np, const int64_t *restrict act, int64_t na,
    double *restrict dst) {
    for (int64_t g = 0; g < np; g++) {
        const double *restrict srow = src + (size_t)g * (size_t)nao;
        double *restrict drow = dst + (size_t)g * (size_t)na;
        for (int64_t a = 0; a < na; a++)
            drow[a] = srow[act[a]];
    }
}

static void _xc_blk_pack_sym(const double *mat, int64_t nao, const int64_t *restrict act, int64_t na,
    double *restrict sub) {
    for (int64_t a = 0; a < na; a++) {
        const double *restrict srow = mat + (size_t)act[a] * (size_t)nao;
        double *restrict drow = sub + (size_t)a * (size_t)na;
        for (int64_t b = 0; b < na; b++)
            drow[b] = srow[act[b]];
    }
}

static void _xc_blk_scatter_add(const double *sub, int64_t na, const int64_t *restrict act, int64_t nao, int sym,
    double *restrict dst) {
    if (!sym) {
        for (int64_t a = 0; a < na; a++) {
            const double *restrict srow = sub + (size_t)a * (size_t)na;
            double *restrict drow = dst + (size_t)act[a] * (size_t)nao;
            for (int64_t b = 0; b < na; b++)
                drow[act[b]] += srow[b];
        }
        return;
    }
    for (int64_t a = 0; a < na; a++) {
        const double *restrict srow = sub + (size_t)a * (size_t)na;
        double *restrict drow = dst + (size_t)act[a] * (size_t)nao;
        for (int64_t b = 0; b < na; b++)
            drow[act[b]] += srow[b] + sub[(size_t)b * (size_t)na + (size_t)a];
    }
}

static void _xc_ex_hf_pair(const double *cbuf, int64_t i0, int64_t ni, int64_t j0, int64_t nj, int same, int need_av,
    const double *v0, const double *v1, double *av0, double *av1, double *acc0, double *acc1) {
    const double sym = same ? 1.0 : 2.0;
    double blk0 = 0.0;
    for (int64_t jj = 0; jj < nj; jj++) {
        const double *col = cbuf + jj * ni;
        const double vj0 = v0[j0 + jj];
        double s0 = 0.0;
        for (int64_t ii = 0; ii < ni; ii++) {
            const double aij = col[ii];
            s0 += v0[i0 + ii] * aij;
            if (need_av)
                av0[i0 + ii] += aij * vj0;
        }
        blk0 += s0 * vj0;
        if (need_av && !same)
            av0[j0 + jj] += s0;
    }
    *acc0 += sym * blk0;
    if (!v1)
        return;
    double blk1 = 0.0;
    for (int64_t jj = 0; jj < nj; jj++) {
        const double *col = cbuf + jj * ni;
        const double vj1 = v1[j0 + jj];
        double s1 = 0.0;
        for (int64_t ii = 0; ii < ni; ii++) {
            const double aij = col[ii];
            s1 += v1[i0 + ii] * aij;
            if (need_av)
                av1[i0 + ii] += aij * vj1;
        }
        blk1 += s1 * vj1;
        if (need_av && !same)
            av1[j0 + jj] += s1;
    }
    *acc1 += sym * blk1;
}

static int _xc_ex_hf_core(const gdft_blas *bl, _xc_cint1e_fn rinv, const int *atm, int natm,
    const int *bas, int nbas, const double *env, int64_t env_len, const int64_t *ao_offs,
    int64_t nspin, const double *dens, const double *ao, const double *pts, int64_t npt,
    int nthreads, double *ex_hf, double *av_out) {
    const int64_t nao = ao_offs[nbas], nn = nao * nao;
    int64_t max_sh = 0;
    for (int s = 0; s < nbas; s++) {
        const int64_t ns = ao_offs[s + 1] - ao_offs[s];
        if (ns > max_sh)
            max_sh = ns;
    }
    if (max_sh <= 0)
        return -1;
    const int64_t max_blk = max_sh * max_sh;
    int64_t cache_sz = 0;
    {
        double *qenv = gdft_take((size_t)env_len * sizeof(double));
        if (!qenv)
            return -1;
        memcpy(qenv, env, (size_t)env_len * sizeof(double));
        for (int s = 0; s < nbas; s++) {
            int shls[2] = { s, s };
            const int64_t sz = (int64_t)rinv(NULL, NULL, shls, (int *)atm, natm, (int *)bas, nbas, qenv, NULL, NULL);
            if (sz > cache_sz)
                cache_sz = sz;
        }
        if (cache_sz < 64)
            cache_sz = 64;
    }
    int nt = nthreads > 0 ? nthreads : 1;
    if ((int64_t)nt > npt)
        nt = (int)npt;
    if (nt < 1)
        nt = 1;
    const int64_t blk_sz = npt < _XC_GRID_BLK ? npt : _XC_GRID_BLK;

    double *vbuf = gdft_take((size_t)(nspin * blk_sz * nao) * sizeof(double));
    double *env_all = gdft_take((size_t)((int64_t)nt * env_len) * sizeof(double));
    double *cbuf_all = gdft_take((size_t)((int64_t)nt * max_blk) * sizeof(double));
    double *ccache_all = gdft_take((size_t)((int64_t)nt * cache_sz) * sizeof(double));
    double *smax_all = gdft_take((size_t)((int64_t)nt * (int64_t)nbas) * sizeof(double));
    int *act_sh_all = gdft_take((size_t)((int64_t)nt * (int64_t)nbas) * sizeof(int));
    uint8_t *is_act_all = gdft_take((size_t)((int64_t)nt * (int64_t)nbas) * sizeof(uint8_t));
    double *amax = gdft_take((size_t)nao * sizeof(double));
    int64_t *act = gdft_take((size_t)nao * sizeof(int64_t));
    if (!vbuf || !env_all || !cbuf_all || !ccache_all || !smax_all || !act_sh_all || !is_act_all || !amax || !act)
        return -1;

    for (int t = 0; t < nt; t++)
        memcpy(env_all + (int64_t)t * env_len, env, (size_t)env_len * sizeof(double));

    const double p_scale = (nspin == 1) ? 0.5 : 1.0;
    const double ex_fac = (nspin == 1) ? -1.0 : -0.5;
    const int need_av = (av_out != NULL);

    for (int64_t b0 = 0; b0 < npt; b0 += blk_sz) {
        const int64_t nb = (npt - b0 < blk_sz) ? (npt - b0) : blk_sz;
        const int64_t na = _xc_blk_active_ao(ao, npt * nao, b0, nb, nao, 1, amax, act);
        if (na == 0) {
            for (int64_t s = 0; s < nspin; s++) {
                memset(ex_hf + s * npt + b0, 0, (size_t)nb * sizeof(double));
                if (need_av)
                    memset(av_out + (s * npt + b0) * nao, 0, (size_t)(nb * nao) * sizeof(double));
            }
            continue;
        }
        const gdft_mark bm = gdft_arena_mark();
        double *ao_p = gdft_take((size_t)(nb * na) * sizeof(double));
        double *d_rows = gdft_take((size_t)(na * nao) * sizeof(double));
        if (!ao_p || !d_rows) {
            gdft_arena_free(bm);
            return -1;
        }
        _xc_blk_pack_ao(ao + b0 * nao, nao, nb, act, na, ao_p);
        for (int64_t s = 0; s < nspin; s++) {
            const double *ds = dens + s * nn;
            for (int64_t a = 0; a < na; a++)
                memcpy(d_rows + a * nao, ds + act[a] * nao, (size_t)nao * sizeof(double));
            _xc_dgemm_nn(bl, nb, nao, na, p_scale, ao_p, na, d_rows, nao, 0.0, vbuf + s * nb * nao, nao, nt);
        }
        gdft_arena_free(bm);

#pragma omp parallel num_threads(nt)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            double *cenv = env_all + (int64_t)tid * env_len;
            double *cbuf = cbuf_all + (int64_t)tid * max_blk;
            double *ccache = ccache_all + (int64_t)tid * cache_sz;
            double *smax = smax_all + (int64_t)tid * (int64_t)nbas;
            int *act_sh = act_sh_all + (int64_t)tid * (int64_t)nbas;
            uint8_t *is_act = is_act_all + (int64_t)tid * (int64_t)nbas;

#pragma omp for schedule(dynamic, 16)
            for (int64_t g = 0; g < nb; g++) {
                const int64_t gp = b0 + g;
                const double *v0 = vbuf + g * nao;
                const double *v1 = (nspin == 2) ? (vbuf + (nb + g) * nao) : NULL;
                double *av0 = need_av ? (av_out + gp * nao) : NULL;
                double *av1 = (need_av && nspin == 2) ? (av_out + (npt + gp) * nao) : NULL;
                if (need_av) {
                    memset(av0, 0, (size_t)nao * sizeof(double));
                    if (av1)
                        memset(av1, 0, (size_t)nao * sizeof(double));
                }
                int nact_sh = 0;
                double max_s = 0.0;
                for (int si = 0; si < nbas; si++) {
                    const int64_t i0 = ao_offs[si], i1 = ao_offs[si + 1];
                    double m = 0.0;
                    for (int64_t k = i0; k < i1; k++) {
                        const double a0 = fabs(v0[k]);
                        if (a0 > m)
                            m = a0;
                        if (v1) {
                            const double a1 = fabs(v1[k]);
                            if (a1 > m)
                                m = a1;
                        }
                    }
                    smax[si] = m;
                    if (m > max_s)
                        max_s = m;
                }
                const double sh_cut = need_av ? _XC_EXHF_SCR_CUT
                    : (max_s > 0.0 ? (_XC_EXHF_SCR_CUT / max_s) : 1.0);
                for (int si = 0; si < nbas; si++) {
                    const int ok = (smax[si] >= sh_cut);
                    is_act[si] = (uint8_t)ok;
                    if (ok)
                        act_sh[nact_sh++] = si;
                }
                cenv[_XC_PTR_RINV + 0] = pts[3 * gp + 0];
                cenv[_XC_PTR_RINV + 1] = pts[3 * gp + 1];
                cenv[_XC_PTR_RINV + 2] = pts[3 * gp + 2];

                double acc0 = 0.0, acc1 = 0.0;
                for (int ai = 0; ai < nact_sh; ai++) {
                    const int si = act_sh[ai];
                    const int64_t i0 = ao_offs[si], ni = ao_offs[si + 1] - i0;
                    const double mi = smax[si];
                    const int j_end = need_av ? nbas : nact_sh;
                    const int j_beg = need_av ? 0 : ai;
                    for (int aj = j_beg; aj < j_end; aj++) {
                        const int sj = need_av ? aj : act_sh[aj];
                        if (need_av && is_act[sj] && sj < si)
                            continue;
                        if (!need_av && mi * smax[sj] < _XC_EXHF_SCR_CUT)
                            continue;
                        const int64_t j0 = ao_offs[sj], nj = ao_offs[sj + 1] - j0;
                        int shls[2] = { si, sj };
                        if (!rinv(cbuf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, ccache))
                            continue;
                        _xc_ex_hf_pair(cbuf, i0, ni, j0, nj, si == sj, need_av, v0, v1, av0, av1, &acc0, &acc1);
                    }
                }
                ex_hf[gp] = ex_fac * acc0;
                if (nspin == 2)
                    ex_hf[npt + gp] = ex_fac * acc1;
            }
        }
    }
    return 0;
}

static int _xc_ex_hf_accum_vpot(const gdft_blas *bl, int64_t nspin, int64_t nao, int64_t npt,
    const double *ao, const double *wts, const double *vex_hf, const double *av_buf, double *vpot) {
    const int64_t nn = nao * nao;
    const int64_t blk_sz = npt < _XC_GRID_BLK ? npt : _XC_GRID_BLK;
    const gdft_mark mk = gdft_arena_mark();
    double *amax = gdft_take((size_t)nao * sizeof(double));
    int64_t *act = gdft_take((size_t)nao * sizeof(int64_t));
    double *av_w = gdft_take((size_t)(blk_sz * nao) * sizeof(double));
    if (!amax || !act || !av_w) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t b0 = 0; b0 < npt; b0 += blk_sz) {
        const int64_t nb = (npt - b0 < blk_sz) ? (npt - b0) : blk_sz;
        const int64_t na = _xc_blk_active_ao(ao, npt * nao, b0, nb, nao, 1, amax, act);
        if (na == 0)
            continue;
        const gdft_mark bm = gdft_arena_mark();
        double *ao_p = gdft_take((size_t)(nb * na) * sizeof(double));
        double *tmp_blk = gdft_take((size_t)(na * nao) * sizeof(double));
        if (!ao_p || !tmp_blk) {
            gdft_arena_free(bm);
            gdft_arena_free(mk);
            return -1;
        }
        _xc_blk_pack_ao(ao + b0 * nao, nao, nb, act, na, ao_p);
        for (int64_t s = 0; s < nspin; s++) {
            const double *avs = av_buf + (s * npt + b0) * nao;
            const double *vs = vex_hf + s * npt + b0;
            int any_nz = 0;
            for (int64_t g = 0; g < nb; g++) {
                const double wv = wts[b0 + g] * vs[g];
                if (wv != 0.0)
                    any_nz = 1;
                const double *src = avs + g * nao;
                double *dst = av_w + g * nao;
                SIMD for (int64_t mu = 0; mu < nao; mu++)
                    dst[mu] = wv * src[mu];
            }
            if (!any_nz)
                continue;
            _xc_dgemm_tn(bl, na, nao, nb, 1.0, ao_p, na, av_w, nao, 0.0, tmp_blk, nao);
            double *vp = vpot + s * nn;
            for (int64_t a = 0; a < na; a++) {
                const int64_t mu = act[a];
                const double *row = tmp_blk + a * nao;
                for (int64_t nu = 0; nu < nao; nu++) {
                    const double v = -0.5 * row[nu];
                    vp[mu * nao + nu] += v;
                    vp[nu * nao + mu] += v;
                }
            }
        }
        gdft_arena_free(bm);
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_xc_ex_hf(const void *blas, int64_t rinv_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int64_t env_len, const int64_t *ao_offs, int64_t nspin, const double *dens,
    const double *ao, const double *pts, const double *wts, const double *vex_hf, int64_t npt,
    int nthreads, double *ex_hf, double *vpot) {
    GDFT_SPAN_STAGE(sp, "xc", "ex_hf");
    if (!rinv_fn || !atm || !bas || !env || !ao_offs || !dens || !ao || !pts || !ex_hf)
        return -1;
    if (nspin != 1 && nspin != 2)
        return -1;
    if (nbas <= 0 || env_len <= _XC_PTR_RINV + 2 || npt < 0)
        return -1;
    if (npt == 0)
        return 0;

    const int64_t nao = ao_offs[nbas];
    const gdft_blas *bl = (const gdft_blas *)blas;
    const int do_vpot = (vpot != NULL && vex_hf != NULL && wts != NULL);
    const gdft_mark mark = gdft_arena_mark();
    double *av_buf = do_vpot ? gdft_take((size_t)(nspin * npt * nao) * sizeof(double)) : NULL;
    if (do_vpot && !av_buf) {
        gdft_arena_free(mark);
        return -1;
    }

    int rc = _xc_ex_hf_core(bl, (_xc_cint1e_fn)(intptr_t)rinv_fn, atm, natm, bas, nbas, env, env_len,
        ao_offs, nspin, dens, ao, pts, npt, nthreads, ex_hf, av_buf);
    if (!rc && do_vpot)
        rc = _xc_ex_hf_accum_vpot(bl, nspin, nao, npt, ao, wts, vex_hf, av_buf, vpot);
    gdft_arena_free(mark);
    return rc;
}

static int _xc_mlxc_rho_blk(const gdft_blas *bl, int64_t nspin, int level, int64_t nao, int64_t stride_comp,
    const double *dens, const double *ao, int64_t p0, int64_t np, int nthreads, double *amax, int64_t *act,
    double *rho_b, double *grad_b, double *tau_b) {
    const int64_t nn = nao * nao;
    const int ncomp = (level >= 1) ? 4 : 1;
    for (int64_t q0 = 0; q0 < np; q0 += _XC_GRID_BLK) {
        const int64_t nq = (np - q0 < _XC_GRID_BLK) ? (np - q0) : _XC_GRID_BLK;
        const int64_t na = _xc_blk_active_ao(ao, stride_comp, p0 + q0, nq, nao, ncomp, amax, act);
        if (na == 0) {
            for (int64_t s = 0; s < nspin; s++) {
                memset(rho_b + s * np + q0, 0, (size_t)nq * sizeof(double));
                if (level >= 1) {
                    for (int c = 0; c < 3; c++)
                        memset(grad_b + (s * 3 + c) * np + q0, 0, (size_t)nq * sizeof(double));
                }
            }
            continue;
        }
        const gdft_mark bm = gdft_arena_mark();
        double *ao_p = gdft_take((size_t)((int64_t)ncomp * nq * na) * sizeof(double));
        double *v_p = gdft_take((size_t)(nq * na) * sizeof(double));
        double *d_act = gdft_take((size_t)(na * na) * sizeof(double));
        if (!ao_p || !v_p || !d_act) {
            gdft_arena_free(bm);
            return -1;
        }
        for (int c = 0; c < ncomp; c++) {
            _xc_blk_pack_ao(ao + (size_t)c * (size_t)stride_comp + (size_t)(p0 + q0) * (size_t)nao,
                nao, nq, act, na, ao_p + (size_t)c * (size_t)(nq * na));
        }
        const double *a0 = ao_p;
        const double *a1 = (level >= 1) ? (ao_p + nq * na) : NULL;
        const double *a2 = (level >= 1) ? (ao_p + 2 * nq * na) : NULL;
        const double *a3 = (level >= 1) ? (ao_p + 3 * nq * na) : NULL;
        for (int64_t s = 0; s < nspin; s++) {
            _xc_blk_pack_sym(dens + s * nn, nao, act, na, d_act);
            _xc_dgemm_nn(bl, nq, na, na, 1.0, a0, na, d_act, na, 0.0, v_p, na, nthreads);
            double *rhos = rho_b + s * np + q0;
            for (int64_t g = 0; g < nq; g++) {
                const double *a0g = a0 + g * na, *v0g = v_p + g * na;
                double r = 0.0;
                SIMD for (int64_t a = 0; a < na; a++)
                    r += v0g[a] * a0g[a];
                rhos[g] = r;
            }
            if (level >= 1) {
                double *gx = grad_b + (s * 3 + 0) * np + q0;
                double *gy = grad_b + (s * 3 + 1) * np + q0;
                double *gz = grad_b + (s * 3 + 2) * np + q0;
                for (int64_t g = 0; g < nq; g++) {
                    const double *v0g = v_p + g * na;
                    const double *a1g = a1 + g * na, *a2g = a2 + g * na, *a3g = a3 + g * na;
                    double dx = 0.0, dy = 0.0, dz = 0.0;
                    SIMD for (int64_t a = 0; a < na; a++) {
                        const double vm = v0g[a];
                        dx += vm * a1g[a];
                        dy += vm * a2g[a];
                        dz += vm * a3g[a];
                    }
                    gx[g] = 2.0 * dx;
                    gy[g] = 2.0 * dy;
                    gz[g] = 2.0 * dz;
                }
            }
            if (level >= 2) {
                double *taus = tau_b + s * np + q0;
                const double *ad[3] = { a1, a2, a3 };
                for (int c = 0; c < 3; c++) {
                    _xc_dgemm_nn(bl, nq, na, na, 1.0, ad[c], na, d_act, na, 0.0, v_p, na, nthreads);
                    for (int64_t g = 0; g < nq; g++) {
                        const double *adg = ad[c] + g * na, *vdg = v_p + g * na;
                        double t = 0.0;
                        SIMD for (int64_t a = 0; a < na; a++)
                            t += vdg[a] * adg[a];
                        taus[g] += 0.5 * t;
                    }
                }
            }
        }
        gdft_arena_free(bm);
    }
    return 0;
}

static int _xc_mlxc_vxc_blk(const gdft_blas *bl, int64_t nspin, int level, int64_t nao, int64_t stride_comp,
    const double *ao, const double *w_p, int64_t p0, int64_t np, const double *grad_b, const double *vr_b,
    const double *vs_b, const double *vt_b, double *amax, int64_t *act, double *vxc) {
    const int64_t nn = nao * nao;
    const int ncomp = (level >= 1) ? 4 : 1;
    for (int64_t q0 = 0; q0 < np; q0 += _XC_GRID_BLK) {
        const int64_t nq = (np - q0 < _XC_GRID_BLK) ? (np - q0) : _XC_GRID_BLK;
        const int64_t na = _xc_blk_active_ao(ao, stride_comp, p0 + q0, nq, nao, ncomp, amax, act);
        if (na == 0)
            continue;
        const gdft_mark bm = gdft_arena_mark();
        double *ao_p = gdft_take((size_t)((int64_t)ncomp * nq * na) * sizeof(double));
        double *wao = gdft_take((size_t)(nq * na) * sizeof(double));
        double *v_blk = gdft_take((size_t)(na * na) * sizeof(double));
        if (!ao_p || !wao || !v_blk) {
            gdft_arena_free(bm);
            return -1;
        }
        for (int c = 0; c < ncomp; c++) {
            _xc_blk_pack_ao(ao + (size_t)c * (size_t)stride_comp + (size_t)(p0 + q0) * (size_t)nao,
                nao, nq, act, na, ao_p + (size_t)c * (size_t)(nq * na));
        }
        const double *a0 = ao_p;
        const double *a1 = (level >= 1) ? (ao_p + nq * na) : NULL;
        const double *a2 = (level >= 1) ? (ao_p + 2 * nq * na) : NULL;
        const double *a3 = (level >= 1) ? (ao_p + 3 * nq * na) : NULL;
        for (int64_t s = 0; s < nspin; s++) {
            double *vs_mat = vxc + s * nn;
            const double *vrs = vr_b + s * np + q0;
            if (level == 0) {
                for (int64_t g = 0; g < nq; g++) {
                    const double fac = w_p[q0 + g] * vrs[g];
                    const double *a0g = a0 + g * na;
                    double *wg = wao + g * na;
                    SIMD for (int64_t a = 0; a < na; a++)
                        wg[a] = fac * a0g[a];
                }
                _xc_dgemm_tn(bl, na, na, nq, 1.0, a0, na, wao, na, 0.0, v_blk, na);
                _xc_blk_scatter_add(v_blk, na, act, nao, 0, vs_mat);
            } else {
                const double *gsx = grad_b + (s * 3 + 0) * np + q0;
                const double *gsy = grad_b + (s * 3 + 1) * np + q0;
                const double *gsz = grad_b + (s * 3 + 2) * np + q0;
                const double *gox = (nspin == 2) ? (grad_b + ((1 - s) * 3 + 0) * np + q0) : NULL;
                const double *goy = (nspin == 2) ? (grad_b + ((1 - s) * 3 + 1) * np + q0) : NULL;
                const double *goz = (nspin == 2) ? (grad_b + ((1 - s) * 3 + 2) * np + q0) : NULL;
                const double *vss = (nspin == 1) ? (vs_b + q0) : (s == 0 ? (vs_b + q0) : (vs_b + 2 * np + q0));
                const double *vsab = (nspin == 2) ? (vs_b + np + q0) : NULL;
                for (int64_t g = 0; g < nq; g++) {
                    const double w = w_p[q0 + g];
                    const double w0 = 0.5 * w * vrs[g];
                    const double c_ss = 2.0 * w * vss[g];
                    const double c_ab = vsab ? (w * vsab[g]) : 0.0;
                    const double fx = c_ss * gsx[g] + (gox ? c_ab * gox[g] : 0.0);
                    const double fy = c_ss * gsy[g] + (goy ? c_ab * goy[g] : 0.0);
                    const double fz = c_ss * gsz[g] + (goz ? c_ab * goz[g] : 0.0);
                    const double *a0g = a0 + g * na, *a1g = a1 + g * na, *a2g = a2 + g * na, *a3g = a3 + g * na;
                    double *wg = wao + g * na;
                    SIMD for (int64_t a = 0; a < na; a++)
                        wg[a] = w0 * a0g[a] + fx * a1g[a] + fy * a2g[a] + fz * a3g[a];
                }
                _xc_dgemm_tn(bl, na, na, nq, 1.0, a0, na, wao, na, 0.0, v_blk, na);
                _xc_blk_scatter_add(v_blk, na, act, nao, 1, vs_mat);
                if (level >= 2) {
                    const double *vts = vt_b + s * np + q0;
                    const double *ad[3] = { a1, a2, a3 };
                    for (int c = 0; c < 3; c++) {
                        for (int64_t g = 0; g < nq; g++) {
                            const double fac = 0.5 * w_p[q0 + g] * vts[g];
                            const double *adg = ad[c] + g * na;
                            double *wg = wao + g * na;
                            SIMD for (int64_t a = 0; a < na; a++)
                                wg[a] = fac * adg[a];
                        }
                        _xc_dgemm_tn(bl, na, na, nq, 1.0, ad[c], na, wao, na, 0.0, v_blk, na);
                        _xc_blk_scatter_add(v_blk, na, act, nao, 0, vs_mat);
                    }
                }
            }
        }
        gdft_arena_free(bm);
    }
    return 0;
}

int gdft_xc_mlxc_eval(const void *blas, int64_t rinv_fn, const int *atm, int natm, const int *bas, int nbas,
    const double *env, int64_t env_len, const int64_t *ao_offs, int64_t nspin, int level,
    const double *dens, const double *ao, const double *pts, const double *wts, int64_t npt,
    int64_t batch_size, _xc_mlxc_cb cb, void *ctx, int nthreads,
    double *exc_tot, double *vxc, double *ex_hf_out) {
    GDFT_SPAN_STAGE(sp, "xc", "mlxc_eval");
    if (!ao_offs || !dens || !ao || !pts || !wts || !cb || !exc_tot)
        return -1;
    if (nspin != 1 && nspin != 2)
        return -1;
    if (level < 0 || level > 2 || npt < 0)
        return -1;
    if (rinv_fn && (!atm || !bas || !env || nbas <= 0 || env_len <= _XC_PTR_RINV + 2))
        return -1;

    const int64_t nao = ao_offs[nbas], nn = nao * nao;
    *exc_tot = 0.0;
    if (vxc)
        memset(vxc, 0, (size_t)(nspin * nn) * sizeof(double));
    if (npt == 0)
        return 0;

    const gdft_blas *bl = (const gdft_blas *)blas;
    const int64_t nsigma = (nspin == 1) ? 1 : 3;
    const int64_t bs = (batch_size > 0) ? (batch_size < npt ? batch_size : npt)
        : (npt < _XC_GRID_BLK ? npt : _XC_GRID_BLK);
    const int64_t stride_comp = npt * nao;

    const gdft_mark mark = gdft_arena_mark();
    double *rho_b = gdft_take((size_t)(nspin * bs) * sizeof(double));
    double *sig_b = gdft_take((size_t)(nsigma * bs) * sizeof(double));
    double *tau_b = gdft_take((size_t)(nspin * bs) * sizeof(double));
    double *exhf_b = gdft_take((size_t)(nspin * bs) * sizeof(double));
    double *exc_b = gdft_take((size_t)bs * sizeof(double));
    double *vr_b = gdft_take((size_t)(nspin * bs) * sizeof(double));
    double *vs_b = gdft_take((size_t)(nsigma * bs) * sizeof(double));
    double *vt_b = gdft_take((size_t)(nspin * bs) * sizeof(double));
    double *vex_b = gdft_take((size_t)(nspin * bs) * sizeof(double));
    double *grad_b = (level >= 1) ? gdft_take((size_t)(nspin * 3 * bs) * sizeof(double)) : NULL;
    double *av_b = (rinv_fn && vxc) ? gdft_take((size_t)(nspin * bs * nao) * sizeof(double)) : NULL;
    double *amax = gdft_take((size_t)nao * sizeof(double));
    int64_t *act = gdft_take((size_t)nao * sizeof(int64_t));
    if (!rho_b || !sig_b || !tau_b || !exhf_b || !exc_b || !vr_b || !vs_b || !vt_b || !vex_b
        || (level >= 1 && !grad_b) || (rinv_fn && vxc && !av_b) || !amax || !act) {
        gdft_arena_free(mark);
        return -1;
    }

    int rc = 0;
    double e_acc = 0.0;
    for (int64_t p0 = 0; p0 < npt && !rc; p0 += bs) {
        const int64_t np = (npt - p0 < bs) ? (npt - p0) : bs;
        const double *ao0 = ao + p0 * nao;
        const double *w_p = wts + p0;

        memset(sig_b, 0, (size_t)(nsigma * np) * sizeof(double));
        memset(tau_b, 0, (size_t)(nspin * np) * sizeof(double));
        memset(exhf_b, 0, (size_t)(nspin * np) * sizeof(double));

        rc = _xc_mlxc_rho_blk(bl, nspin, level, nao, stride_comp, dens, ao, p0, np, nthreads, amax, act,
            rho_b, grad_b, tau_b);
        if (rc)
            break;

        if (level >= 1) {
            if (nspin == 1) {
                const double *gx = grad_b, *gy = grad_b + np, *gz = grad_b + 2 * np;
                SIMD for (int64_t g = 0; g < np; g++)
                    sig_b[g] = gx[g] * gx[g] + gy[g] * gy[g] + gz[g] * gz[g];
            } else {
                const double *gax = grad_b, *gay = grad_b + np, *gaz = grad_b + 2 * np;
                const double *gbx = grad_b + 3 * np, *gby = grad_b + 4 * np, *gbz = grad_b + 5 * np;
                double *saa = sig_b, *sab = sig_b + np, *sbb = sig_b + 2 * np;
                SIMD for (int64_t g = 0; g < np; g++) {
                    saa[g] = gax[g] * gax[g] + gay[g] * gay[g] + gaz[g] * gaz[g];
                    sab[g] = gax[g] * gbx[g] + gay[g] * gby[g] + gaz[g] * gbz[g];
                    sbb[g] = gbx[g] * gbx[g] + gby[g] * gby[g] + gbz[g] * gbz[g];
                }
            }
        }

        if (rinv_fn) {
            const gdft_mark emark = gdft_arena_mark();
            rc = _xc_ex_hf_core(bl, (_xc_cint1e_fn)(intptr_t)rinv_fn, atm, natm, bas, nbas, env, env_len,
                ao_offs, nspin, dens, ao0, pts + 3 * p0, np, nthreads, exhf_b, av_b);
            gdft_arena_free(emark);
            if (rc)
                break;
            if (ex_hf_out) {
                for (int64_t s = 0; s < nspin; s++)
                    memcpy(ex_hf_out + s * npt + p0, exhf_b + s * np, (size_t)np * sizeof(double));
            }
        }

        memset(exc_b, 0, (size_t)np * sizeof(double));
        memset(vr_b, 0, (size_t)(nspin * np) * sizeof(double));
        memset(vs_b, 0, (size_t)(nsigma * np) * sizeof(double));
        memset(vt_b, 0, (size_t)(nspin * np) * sizeof(double));
        memset(vex_b, 0, (size_t)(nspin * np) * sizeof(double));

        cb(np, nspin, rho_b, sig_b, tau_b, exhf_b, exc_b, vr_b, vs_b, vt_b, vex_b, ctx);

        for (int64_t g = 0; g < np; g++) {
            const double rtot = (nspin == 1) ? rho_b[g] : (rho_b[g] + rho_b[np + g]);
            e_acc += w_p[g] * rtot * exc_b[g];
        }

        if (vxc) {
            rc = _xc_mlxc_vxc_blk(bl, nspin, level, nao, stride_comp, ao, w_p, p0, np, grad_b, vr_b, vs_b, vt_b,
                amax, act, vxc);
            if (!rc && rinv_fn)
                rc = _xc_ex_hf_accum_vpot(bl, nspin, nao, np, ao0, w_p, vex_b, av_b, vxc);
        }
    }

    *exc_tot = e_acc;
    gdft_arena_free(mark);
    return rc;
}
int gdft_xc_sigma_grid(int64_t npt, int nspin, const double *ga, const double *gb, int nthreads, double *sigma_out) {
    GDFT_SPAN_FN("xc");
    if (npt < 0 || (nspin != 1 && nspin != 2) || !ga || !sigma_out || (nspin == 2 && !gb))
        return -1;
    if (npt == 0)
        return 0;
    const int nth = nthreads > 0 ? nthreads : 1;
    (void)nth;
    const double *gax = ga, *gay = ga + npt, *gaz = ga + 2 * npt;
    if (nspin == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int64_t p = 0; p < npt; p++)
            sigma_out[p] = gax[p] * gax[p] + gay[p] * gay[p] + gaz[p] * gaz[p];
    } else {
        const double *gbx = gb, *gby = gb + npt, *gbz = gb + 2 * npt;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int64_t p = 0; p < npt; p++) {
            sigma_out[3 * p + 0] = gax[p] * gax[p] + gay[p] * gay[p] + gaz[p] * gaz[p];
            sigma_out[3 * p + 1] = gax[p] * gbx[p] + gay[p] * gby[p] + gaz[p] * gbz[p];
            sigma_out[3 * p + 2] = gbx[p] * gbx[p] + gby[p] * gby[p] + gbz[p] * gbz[p];
        }
    }
    return 0;
}

static void _xc_row_dots(int64_t npt, int64_t ncol, const double *a, const double *b, double scale, int nth,
    double *out) {
    (void)nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int64_t p = 0; p < npt; p++) {
        const double *ap = a + (size_t)p * (size_t)ncol;
        const double *bp = b + (size_t)p * (size_t)ncol;
        double acc = 0.0;
        SIMD for (int64_t i = 0; i < ncol; i++)
            acc += ap[i] * bp[i];
        out[p] = scale * acc;
    }
}

int gdft_xc_rho_grid(const void *blas, int64_t npt, int64_t nao, int64_t ncomp, int level, int with_lapl,
    const double *ao, const double *dm, const double *cpos, int64_t nocc, int nthreads, double *rho_out) {
    GDFT_SPAN_FN("xc");
    if (!blas || npt < 0 || nao <= 0 || ncomp < 1 || !ao || !rho_out)
        return -1;
    if (!dm && !cpos)
        return -1;
    if (level < 0 || level > 2)
        return -1;
    if (level >= 1 && ncomp < 4)
        return -1;
    if (npt == 0)
        return 0;
    const gdft_blas *bl = (const gdft_blas *)blas;
    if (!bl->dgemm)
        return -1;
    const int nth = nthreads > 0 ? nthreads : 1;
    const int64_t ncol = cpos ? nocc : nao;
    if (cpos && nocc <= 0) {
        const int64_t nrows = (level == 0) ? 1 : (level == 1 ? 4 : (with_lapl ? 6 : 5));
        memset(rho_out, 0, (size_t)nrows * (size_t)npt * sizeof(double));
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    const size_t pn = (size_t)npt * (size_t)nao;
    const size_t pc = (size_t)npt * (size_t)ncol;
    double *c0 = gdft_take(pc * sizeof(double));
    double *ck = (level >= 1 && (cpos || level >= 2)) ? gdft_take(pc * sizeof(double)) : NULL;
    double *lapl_ao = (level >= 2 && with_lapl && ncomp >= 10) ? gdft_take(pn * sizeof(double)) : NULL;
    if (!c0 || (level >= 1 && (cpos || level >= 2) && !ck)
        || (level >= 2 && with_lapl && ncomp >= 10 && !lapl_ao)) {
        gdft_arena_free(mk);
        return -1;
    }
    const double *mat = cpos ? cpos : dm;
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, npt, ncol, nao, 1.0, ao, nao, mat, ncol, 0.0, c0, ncol);
    _xc_row_dots(npt, ncol, c0, cpos ? c0 : ao, 1.0, nth, rho_out);
    if (level == 0) {
        gdft_arena_free(mk);
        return 0;
    }
    double *tau = (level >= 2) ? (rho_out + (with_lapl ? 5 : 4) * npt) : NULL;
    if (tau)
        memset(tau, 0, (size_t)npt * sizeof(double));
    for (int k = 1; k <= 3; k++) {
        const double *aok = ao + (size_t)k * pn;
        if (cpos) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, npt, ncol, nao, 1.0, aok, nao, cpos, ncol, 0.0, ck, ncol);
            _xc_row_dots(npt, ncol, c0, ck, 2.0, nth, rho_out + (size_t)k * (size_t)npt);
            if (tau) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
                for (int64_t p = 0; p < npt; p++) {
                    const double *row = ck + (size_t)p * (size_t)ncol;
                    double acc = 0.0;
                    SIMD for (int64_t i = 0; i < ncol; i++)
                        acc += row[i] * row[i];
                    tau[p] += 0.5 * acc;
                }
            }
        } else {
            _xc_row_dots(npt, nao, c0, aok, 2.0, nth, rho_out + (size_t)k * (size_t)npt);
            if (tau) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, npt, nao, nao, 1.0, aok, nao, dm, nao, 0.0, ck, nao);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
                for (int64_t p = 0; p < npt; p++) {
                    const double *ap = ck + (size_t)p * (size_t)nao;
                    const double *bp = aok + (size_t)p * (size_t)nao;
                    double acc = 0.0;
                    SIMD for (int64_t i = 0; i < nao; i++)
                        acc += ap[i] * bp[i];
                    tau[p] += 0.5 * acc;
                }
            }
        }
    }
    if (level >= 2 && with_lapl) {
        double *lapl = rho_out + 4 * npt;
        if (ncomp >= 10) {
            const double *a4 = ao + 4 * pn, *a7 = ao + 7 * pn, *a9 = ao + 9 * pn;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
            for (size_t e = 0; e < pn; e++)
                lapl_ao[e] = a4[e] + a7[e] + a9[e];
            if (cpos) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, npt, ncol, nao, 1.0, lapl_ao, nao, cpos, ncol, 0.0, ck, ncol);
                _xc_row_dots(npt, ncol, c0, ck, 2.0, nth, lapl);
            } else {
                _xc_row_dots(npt, nao, c0, lapl_ao, 2.0, nth, lapl);
            }
            for (int64_t p = 0; p < npt; p++)
                lapl[p] += 4.0 * tau[p];
        } else {
            memset(lapl, 0, (size_t)npt * sizeof(double));
        }
    }
    gdft_arena_free(mk);
    return 0;
}

static int _xc_vxc_grid_blk(const gdft_blas *bl, int64_t p0, int64_t np, int64_t npt, int64_t nao, int nspin,
    int level, const double *ao, const double *weights, const double *rho_a, const double *rho_b, const double *vrho,
    const double *vsigma, const double *vtau, double *amax, int64_t *act, double *v_loc) {
    const int64_t nn = nao * nao, pn = npt * nao;
    const int ncomp_use = (level >= 1) ? 4 : 1;
    const int64_t na = _xc_blk_active_ao(ao, pn, p0, np, nao, ncomp_use, amax, act);
    if (na == 0)
        return 0;
    const gdft_mark bm = gdft_arena_mark();
    double *ao_p = gdft_take((size_t)((int64_t)ncomp_use * np * na) * sizeof(double));
    double *w_p = gdft_take((size_t)(np * na) * sizeof(double));
    double *v_blk = gdft_take((size_t)(na * na) * sizeof(double));
    if (!ao_p || !w_p || !v_blk) {
        gdft_arena_free(bm);
        return -1;
    }
    for (int c = 0; c < ncomp_use; c++) {
        _xc_blk_pack_ao(ao + (size_t)c * (size_t)pn + (size_t)p0 * (size_t)nao,
            nao, np, act, na, ao_p + (size_t)c * (size_t)(np * na));
    }
    const double *a0 = ao_p;
    const double *a1 = (level >= 1) ? (ao_p + np * na) : NULL;
    const double *a2 = (level >= 1) ? (ao_p + 2 * np * na) : NULL;
    const double *a3 = (level >= 1) ? (ao_p + 3 * np * na) : NULL;
    const double *gax = (level >= 1) ? (rho_a + npt) : NULL;
    const double *gay = (level >= 1) ? (rho_a + 2 * npt) : NULL;
    const double *gaz = (level >= 1) ? (rho_a + 3 * npt) : NULL;
    const double *gbx = (level >= 1 && rho_b) ? (rho_b + npt) : NULL;
    const double *gby = (level >= 1 && rho_b) ? (rho_b + 2 * npt) : NULL;
    const double *gbz = (level >= 1 && rho_b) ? (rho_b + 3 * npt) : NULL;

    for (int s = 0; s < nspin; s++) {
        double *vs = v_loc + (size_t)s * (size_t)nn;
        if (level == 0) {
            for (int64_t g = 0; g < np; g++) {
                const int64_t p = p0 + g;
                const double wv = weights[p] * (nspin == 1 ? vrho[p] : vrho[2 * p + s]);
                const double *a0g = a0 + g * na;
                double *dst = w_p + g * na;
                SIMD for (int64_t a = 0; a < na; a++)
                    dst[a] = wv * a0g[a];
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, np, 1.0, w_p, na, a0, na, 0.0, v_blk, na);
            _xc_blk_scatter_add(v_blk, na, act, nao, 0, vs);
        } else {
            for (int64_t g = 0; g < np; g++) {
                const int64_t p = p0 + g;
                const double wp0 = weights[p];
                const double w0 = 0.5 * wp0 * (nspin == 1 ? vrho[p] : vrho[2 * p + s]);
                double wx, wy, wz;
                if (nspin == 1) {
                    const double wvg = 2.0 * wp0 * vsigma[p];
                    wx = wvg * gax[p];
                    wy = wvg * gay[p];
                    wz = wvg * gaz[p];
                } else if (s == 0) {
                    const double vs0 = vsigma[3 * p + 0], vs1 = vsigma[3 * p + 1];
                    wx = wp0 * (2.0 * vs0 * gax[p] + vs1 * gbx[p]);
                    wy = wp0 * (2.0 * vs0 * gay[p] + vs1 * gby[p]);
                    wz = wp0 * (2.0 * vs0 * gaz[p] + vs1 * gbz[p]);
                } else {
                    const double vs1 = vsigma[3 * p + 1], vs2 = vsigma[3 * p + 2];
                    wx = wp0 * (2.0 * vs2 * gbx[p] + vs1 * gax[p]);
                    wy = wp0 * (2.0 * vs2 * gby[p] + vs1 * gay[p]);
                    wz = wp0 * (2.0 * vs2 * gbz[p] + vs1 * gaz[p]);
                }
                const double *r0 = a0 + g * na, *r1 = a1 + g * na, *r2 = a2 + g * na, *r3 = a3 + g * na;
                double *dst = w_p + g * na;
                SIMD for (int64_t a = 0; a < na; a++)
                    dst[a] = w0 * r0[a] + wx * r1[a] + wy * r2[a] + wz * r3[a];
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, np, 1.0, a0, na, w_p, na, 0.0, v_blk, na);
            _xc_blk_scatter_add(v_blk, na, act, nao, 1, vs);
            if (level >= 2 && vtau) {
                const double *ad[3] = { a1, a2, a3 };
                for (int k = 0; k < 3; k++) {
                    for (int64_t g = 0; g < np; g++) {
                        const int64_t p = p0 + g;
                        const double wvt = 0.5 * weights[p] * (nspin == 1 ? vtau[p] : vtau[2 * p + s]);
                        const double *rk = ad[k] + g * na;
                        double *dst = w_p + g * na;
                        SIMD for (int64_t a = 0; a < na; a++)
                            dst[a] = wvt * rk[a];
                    }
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, na, np, 1.0, w_p, na, ad[k], na, 0.0, v_blk, na);
                    _xc_blk_scatter_add(v_blk, na, act, nao, 0, vs);
                }
            }
        }
    }
    gdft_arena_free(bm);
    return 0;
}

int gdft_xc_vxc_grid(const void *blas, int64_t npt, int64_t nao, int64_t ncomp, int nspin, int level,
    const double *ao, const double *weights, const double *rho_a, const double *rho_b, const double *exc,
    const double *vrho, const double *vsigma, const double *vtau, int nthreads, double *nelec_out,
    double *exc_out, double *vmat_out) {
    GDFT_SPAN_FN("xc");
    if (!blas || npt < 0 || nao <= 0 || ncomp < 1 || (nspin != 1 && nspin != 2) || level < 0 || level > 2)
        return -1;
    if (!ao || !weights || !rho_a || (nspin == 2 && !rho_b) || !exc || !vrho || !nelec_out || !exc_out || !vmat_out)
        return -1;
    if (level >= 1 && (ncomp < 4 || !vsigma))
        return -1;
    const size_t nn = (size_t)nao * (size_t)nao;
    for (int s = 0; s < nspin; s++)
        nelec_out[s] = 0.0;
    *exc_out = 0.0;
    memset(vmat_out, 0, (size_t)nspin * nn * sizeof(double));
    if (npt == 0)
        return 0;
    const gdft_blas *bl = (const gdft_blas *)blas;
    if (!bl->dgemm)
        return -1;
    const int64_t nblk = (npt + _XC_GRID_BLK - 1) / _XC_GRID_BLK;
    int nth = nthreads > 0 ? nthreads : 1;
    if ((int64_t)nth > nblk)
        nth = (int)nblk;
    if (nth < 1)
        nth = 1;

    const gdft_mark mk = gdft_arena_mark();
    double *v_parts = (nth > 1) ? gdft_take_zeros((size_t)(nth - 1) * (size_t)nspin * nn * sizeof(double)) : NULL;
    double *acc_pad = gdft_take_zeros((size_t)(nth * 16) * sizeof(double));
    int *fail_pad = gdft_take_zeros((size_t)(nth * 16) * sizeof(int));
    if ((nth > 1 && !v_parts) || !acc_pad || !fail_pad) {
        gdft_arena_free(mk);
        return -1;
    }

    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("xc");
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *amax = gdft_take((size_t)nao * sizeof(double));
        int64_t *act = gdft_take((size_t)nao * sizeof(int64_t));
        double *v_loc = (tid == 0) ? vmat_out : (v_parts + (size_t)(tid - 1) * (size_t)nspin * nn);
        int bad = !amax || !act;
        if (bad)
            fail_pad[tid * 16] = 1;
        double na_loc = 0.0, nb_loc = 0.0, e_loc = 0.0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < nblk; blk++) {
            if (bad)
                continue;
            const int64_t p0 = blk * _XC_GRID_BLK;
            const int64_t np = (npt - p0 < _XC_GRID_BLK) ? (npt - p0) : _XC_GRID_BLK;
            if (nspin == 1) {
                for (int64_t p = p0; p < p0 + np; p++) {
                    const double d = rho_a[p] * weights[p];
                    na_loc += d;
                    e_loc += d * exc[p];
                }
            } else {
                for (int64_t p = p0; p < p0 + np; p++) {
                    const double da = rho_a[p] * weights[p];
                    const double db = rho_b[p] * weights[p];
                    na_loc += da;
                    nb_loc += db;
                    e_loc += (da + db) * exc[p];
                }
            }
            if (_xc_vxc_grid_blk(bl, p0, np, npt, nao, nspin, level, ao, weights, rho_a, rho_b, vrho, vsigma, vtau,
                    amax, act, v_loc) != 0) {
                bad = 1;
                fail_pad[tid * 16] = 1;
            }
        }
        acc_pad[tid * 16 + 0] = na_loc;
        acc_pad[tid * 16 + 1] = nb_loc;
        acc_pad[tid * 16 + 2] = e_loc;
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);

    int failed = 0;
    double na_acc = 0.0, nb_acc = 0.0, e_acc = 0.0;
    for (int t = 0; t < nth; t++) {
        failed |= fail_pad[t * 16];
        na_acc += acc_pad[t * 16 + 0];
        nb_acc += acc_pad[t * 16 + 1];
        e_acc += acc_pad[t * 16 + 2];
    }
    if (!failed) {
        nelec_out[0] = na_acc;
        if (nspin == 2)
            nelec_out[1] = nb_acc;
        *exc_out = e_acc;
        const size_t ntot = (size_t)nspin * nn;
        for (int t = 1; t < nth; t++) {
            const double *src = v_parts + (size_t)(t - 1) * ntot;
            SIMD for (size_t e = 0; e < ntot; e++)
                vmat_out[e] += src[e];
        }
    }
    gdft_arena_free(mk);
    return failed ? -1 : 0;
}
