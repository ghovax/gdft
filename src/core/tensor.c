/* Cache-blocked transpose-free strided tensor contractions (TBLIS-style) and randomized SVD. */
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_parallel.h"
#ifdef _OPENMP
#include <omp.h>
static inline int _bcsr_tid(void) { return omp_get_thread_num(); }
#else
static inline int _bcsr_tid(void) { return 0; }
#endif
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { _T_MC = 64, _T_NC = 64, _T_KC = 64 };

static int64_t total_len(int ndim, const int64_t *dims) {
    int64_t t = 1;
    for (int i = 0; i < ndim; i++) {
        if (dims[i] <= 0)
            return 0;
        t *= dims[i];
    }
    return t;
}

/* Precompute linearized offset table for a multi-index group (length <= 1e7). */
static void build_offsets(int ndim, const int64_t *dims, const int64_t *str0, const int64_t *str1,
    int64_t total, int64_t *off0, int64_t *off1) {
    if (ndim <= 0) {
        off0[0] = 0;
        off1[0] = 0;
        return;
    }
    int64_t idx[16] = { 0 };
    int64_t o0 = 0, o1 = 0;
    for (int64_t t = 0; t < total; t++) {
        off0[t] = o0;
        off1[t] = o1;
        for (int d = ndim - 1; d >= 0; d--) {
            idx[d]++;
            o0 += str0[d];
            o1 += str1[d];
            if (idx[d] < dims[d])
                break;
            o0 -= dims[d] * str0[d];
            o1 -= dims[d] * str1[d];
            idx[d] = 0;
        }
    }
}

/* 4x4 register-blocked FMA microkernel on packed L1-resident panels. */
static void micro_4x4(int64_t klen, double alpha, const double *restrict pa, int64_t lda,
    const double *restrict pb, int64_t ldb, double *restrict pc, int64_t ldc, int64_t mr, int64_t nr) {
    if (mr == 4 && nr == 4) {
        double c00 = 0.0, c01 = 0.0, c02 = 0.0, c03 = 0.0;
        double c10 = 0.0, c11 = 0.0, c12 = 0.0, c13 = 0.0;
        double c20 = 0.0, c21 = 0.0, c22 = 0.0, c23 = 0.0;
        double c30 = 0.0, c31 = 0.0, c32 = 0.0, c33 = 0.0;
        for (int64_t k = 0; k < klen; k++) {
            const double a0 = pa[0 * lda + k], a1 = pa[1 * lda + k], a2 = pa[2 * lda + k], a3 = pa[3 * lda + k];
            const double b0 = pb[k * ldb + 0], b1 = pb[k * ldb + 1], b2 = pb[k * ldb + 2], b3 = pb[k * ldb + 3];
            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
        }
        pc[0 * ldc + 0] += alpha * c00; pc[0 * ldc + 1] += alpha * c01; pc[0 * ldc + 2] += alpha * c02; pc[0 * ldc + 3] += alpha * c03;
        pc[1 * ldc + 0] += alpha * c10; pc[1 * ldc + 1] += alpha * c11; pc[1 * ldc + 2] += alpha * c12; pc[1 * ldc + 3] += alpha * c13;
        pc[2 * ldc + 0] += alpha * c20; pc[2 * ldc + 1] += alpha * c21; pc[2 * ldc + 2] += alpha * c22; pc[2 * ldc + 3] += alpha * c23;
        pc[3 * ldc + 0] += alpha * c30; pc[3 * ldc + 1] += alpha * c31; pc[3 * ldc + 2] += alpha * c32; pc[3 * ldc + 3] += alpha * c33;
        return;
    }
    for (int64_t i = 0; i < mr; i++) {
        for (int64_t j = 0; j < nr; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < klen; k++)
                s += pa[i * lda + k] * pb[k * ldb + j];
            pc[i * ldc + j] += alpha * s;
        }
    }
}

int gdft_tensor_contract(int ndim_m, const int64_t *dims_m, const int64_t *str_am, const int64_t *str_cm,
    int ndim_n, const int64_t *dims_n, const int64_t *str_bn, const int64_t *str_cn,
    int ndim_k, const int64_t *dims_k, const int64_t *str_ak, const int64_t *str_bk,
    double alpha, const double *restrict A, const double *restrict B, double beta, double *restrict C, int nthreads) {
    GDFT_SPAN_FN("tensor");
    if (!A || !B || !C || ndim_m < 0 || ndim_n < 0 || ndim_k < 0 || ndim_m > 16 || ndim_n > 16 || ndim_k > 16)
        return -1;
    const int64_t M = total_len(ndim_m, dims_m);
    const int64_t N = total_len(ndim_n, dims_n);
    const int64_t K = total_len(ndim_k, dims_k);
    if (M <= 0 || N <= 0 || K <= 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    int64_t *am = gdft_take((size_t)M * sizeof(int64_t));
    int64_t *cm = gdft_take((size_t)M * sizeof(int64_t));
    int64_t *bn = gdft_take((size_t)N * sizeof(int64_t));
    int64_t *cn = gdft_take((size_t)N * sizeof(int64_t));
    int64_t *ak = gdft_take((size_t)K * sizeof(int64_t));
    int64_t *bk = gdft_take((size_t)K * sizeof(int64_t));
    build_offsets(ndim_m, dims_m, str_am, str_cm, M, am, cm);
    build_offsets(ndim_n, dims_n, str_bn, str_cn, N, bn, cn);
    build_offsets(ndim_k, dims_k, str_ak, str_bk, K, ak, bk);

    const int nt = nthreads > 1 ? nthreads : 1;
    const int64_t ntm = (M + _T_MC - 1) / _T_MC;
    const int64_t ntn = (N + _T_NC - 1) / _T_NC;
    const int64_t ntiles = ntm * ntn;
    const int use_nt = (ntiles >= 4 && nt > 1) ? (nt < (int)ntiles ? nt : (int)ntiles) : 1;

    /* Per-thread L1/L2 cache-resident packing buffers: zero full-tensor transpose allocation */
    const size_t t_stride = (size_t)(_T_MC * _T_KC + _T_KC * _T_NC + _T_MC * _T_NC);
    double *t_buf = gdft_take((size_t)use_nt * t_stride * sizeof(double));

    #pragma omp parallel for schedule(static) num_threads(use_nt) if(use_nt > 1)
    for (int64_t tile = 0; tile < ntiles; tile++) {
        const int tid = _bcsr_tid();
        double *packA = t_buf + (size_t)tid * t_stride;
        double *packB = packA + (size_t)(_T_MC * _T_KC);
        double *packC = packB + (size_t)(_T_KC * _T_NC);

        const int64_t tm = tile / ntn;
        const int64_t tn = tile % ntn;
        const int64_t i0 = tm * _T_MC, mc = (i0 + _T_MC <= M) ? _T_MC : (M - i0);
        const int64_t j0 = tn * _T_NC, nc = (j0 + _T_NC <= N) ? _T_NC : (N - j0);

        if (beta == 0.0) {
            memset(packC, 0, (size_t)(mc * nc) * sizeof(double));
        } else {
            for (int64_t i = 0; i < mc; i++) {
                const int64_t cmi = cm[i0 + i];
                for (int64_t j = 0; j < nc; j++)
                    packC[i * nc + j] = beta * C[cmi + cn[j0 + j]];
            }
        }

        for (int64_t k0 = 0; k0 < K; k0 += _T_KC) {
            const int64_t kc = (k0 + _T_KC <= K) ? _T_KC : (K - k0);
            /* Fuse A permutation into L2 packA[mc x kc] */
            for (int64_t i = 0; i < mc; i++) {
                const int64_t ami = am[i0 + i];
                double *pa = packA + i * kc;
                for (int64_t k = 0; k < kc; k++)
                    pa[k] = A[ami + ak[k0 + k]];
            }
            /* Fuse B permutation into L2 packB[kc x nc] */
            for (int64_t k = 0; k < kc; k++) {
                const int64_t bkk = bk[k0 + k];
                double *pb = packB + k * nc;
                for (int64_t j = 0; j < nc; j++)
                    pb[j] = B[bkk + bn[j0 + j]];
            }
            /* Register-blocked 4x4 microkernel over packed panels */
            for (int64_t i = 0; i < mc; i += 4) {
                const int64_t mr = (i + 4 <= mc) ? 4 : (mc - i);
                for (int64_t j = 0; j < nc; j += 4) {
                    const int64_t nr = (j + 4 <= nc) ? 4 : (nc - j);
                    micro_4x4(kc, alpha, packA + i * kc, kc, packB + j, nc, packC + i * nc + j, nc, mr, nr);
                }
            }
        }

        /* Scatter packed C panel directly back to strided output */
        for (int64_t i = 0; i < mc; i++) {
            const int64_t cmi = cm[i0 + i];
            for (int64_t j = 0; j < nc; j++)
                C[cmi + cn[j0 + j]] = packC[i * nc + j];
        }
    }

    gdft_arena_free(mark);
    return 0;
}

/* Deterministic SplitMix64 PRNG for reproducible randomized range finder. */
static double rsvd_randn(uint64_t *state) {
    uint64_t z1 = (*state += 0x9e3779b97f4a7c15ULL);
    z1 = (z1 ^ (z1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z1 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111ebULL;
    z1 = z1 ^ (z1 >> 31);
    uint64_t z2 = (*state += 0x9e3779b97f4a7c15ULL);
    z2 = (z2 ^ (z2 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z2 = (z2 ^ (z2 >> 27)) * 0x94d049bb133111ebULL;
    z2 = z2 ^ (z2 >> 31);
    const double u1 = ((double)(z1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double u2 = ((double)(z2 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* Modified Gram-Schmidt orthonormalization of columns of Q (m x l) in place. */
static void mgs_orth(int64_t m, int64_t l, double *Q) {
    for (int64_t j = 0; j < l; j++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t i = 0; i < j; i++) {
                double dot = 0.0;
                for (int64_t r = 0; r < m; r++)
                    dot += Q[r * l + i] * Q[r * l + j];
                for (int64_t r = 0; r < m; r++)
                    Q[r * l + j] -= dot * Q[r * l + i];
            }
        }
        double n2 = 0.0;
        for (int64_t r = 0; r < m; r++)
            n2 += Q[r * l + j] * Q[r * l + j];
        const double inv = n2 > 1e-30 ? 1.0 / sqrt(n2) : 0.0;
        for (int64_t r = 0; r < m; r++)
            Q[r * l + j] *= inv;
    }
}

int gdft_tensor_rsvd(const gdft_blas *blas, int64_t m, int64_t n, const double *restrict A, int64_t rank,
    int oversample, int power_iters, double *restrict U, double *restrict S, double *restrict Vt) {
    GDFT_SPAN_FN("tensor");
    if (!blas || !A || !U || !S || !Vt || m <= 0 || n <= 0 || rank <= 0)
        return -1;
    const int64_t min_mn = m < n ? m : n;
    const int64_t k = rank < min_mn ? rank : min_mn;
    const int64_t p = oversample >= 0 ? oversample : 8;
    const int64_t l = (k + p < min_mn) ? (k + p) : min_mn;
    const int q = power_iters >= 0 ? power_iters : 2;

    const gdft_mark mark = gdft_arena_mark();
    double *Omega = gdft_take((size_t)(n * l) * sizeof(double));
    double *Y = gdft_take((size_t)(m * l) * sizeof(double));
    double *Z = gdft_take((size_t)(n * l) * sizeof(double));
    uint64_t rng = 0x243f6a8885a308d3ULL;
    for (int64_t i = 0; i < n * l; i++)
        Omega[i] = rsvd_randn(&rng);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, l, n, 1.0, A, n, Omega, l, 0.0, Y, l);
    mgs_orth(m, l, Y);
    for (int it = 0; it < q; it++) {
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, l, m, 1.0, A, n, Y, l, 0.0, Z, l);
        mgs_orth(n, l, Z);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, l, n, 1.0, A, n, Z, l, 0.0, Y, l);
        mgs_orth(m, l, Y);
    }

    /* B = Q^T A (l x n); eigendecompose small symmetric G = B B^T (l x l) */
    double *B = gdft_take((size_t)(l * n) * sizeof(double));
    double *G = gdft_take((size_t)(l * l) * sizeof(double));
    double *evals = gdft_take((size_t)l * sizeof(double));
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, l, n, m, 1.0, Y, l, A, n, 0.0, B, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, l, l, n, 1.0, B, n, B, n, 0.0, G, l);

    /* LAPACK dsyevd on G (symmetric, row-major == col-major) */
    int64_t info = 0, lwork = -1, liwork = -1, lw_i = 0;
    double wk_q = 0.0;
    blas->dsyevd("V", "U", &l, G, &l, evals, &wk_q, &lwork, &lw_i, &liwork, &info, 1, 1);
    lwork = (int64_t)wk_q + 1;
    liwork = lw_i + 1;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    blas->dsyevd("V", "U", &l, G, &l, evals, work, &lwork, iwork, &liwork, &info, 1, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Eigenvectors of G in col-major => row j of G is eigenvector j (ascending order).
     * Pick top k singular triplets in descending order. */
    double *Ub = gdft_take((size_t)(l * k) * sizeof(double));
    for (int64_t j = 0; j < k; j++) {
        const int64_t src = l - 1 - j;
        S[j] = evals[src] > 0.0 ? sqrt(evals[src]) : 0.0;
        for (int64_t r = 0; r < l; r++)
            Ub[r * k + j] = G[src * l + r];
    }
    /* U = Y * Ub (m x k) */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, k, l, 1.0, Y, l, Ub, k, 0.0, U, k);
    /* Vt = diag(1/S) * Ub^T * B (k x n) */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, k, n, l, 1.0, Ub, k, B, n, 0.0, Vt, n);
    for (int64_t j = 0; j < k; j++) {
        const double inv_s = S[j] > 1e-14 ? 1.0 / S[j] : 0.0;
        for (int64_t c = 0; c < n; c++)
            Vt[j * n + c] *= inv_s;
    }

    gdft_arena_free(mark);
    return 0;
}

/* Multiresolution Separated Representations (Beylkin-Mohlenkamp Exponential Sums)
 * and RandNLA Engine (SRHT, CountSketch, Shifted Nystrom PSD, Block-Krylov SVD). */
#include "../../include/gdft/gdft_la.h"

int gdft_sep_kernel_build(int kind, double param, double r_min, double r_max, double eps, gdft_sep_kernel *out) {
    if (!out || r_min <= 0.0 || r_max <= r_min)
        return -1;
    memset(out, 0, sizeof(*out));
    if (eps <= 0.0) eps = 1e-11;
    if (eps < 1e-14) eps = 1e-14;
    out->kind = kind;
    out->param = param;
    out->r_min = r_min;
    out->r_max = r_max;
    out->eps = eps;

    const double inv_sqrt_pi = 0.56418958354775628695; /* 1 / sqrt(pi) */
    const double pi = 3.14159265358979323846;
    const double L_eps = log(1.0 / eps);
    /* Analytic strip half-width is pi/4; trapezoidal error ~ 2 * exp(-pi^2 / (2*h)). */
    const double extra_strip = (kind == GDFT_KERN_YUKAWA && param > 0.0) ? (0.6 * param * r_max) : 0.0;
    double h = (0.5 * pi * pi) / (L_eps + extra_strip + 4.5);
    if (h > 0.25) h = 0.25;

    double t_lo, t_hi;
    if (kind == GDFT_KERN_COULOMB) {
        t_lo = -log(r_max) - L_eps - 1.5;
        t_hi = -log(r_min) + 0.5 * log(L_eps + 4.0) + 1.0;
    } else if (kind == GDFT_KERN_ERFC) {
        const double w = param > 0.0 ? param : 0.0;
        const double s_hi = sqrt(L_eps + 4.0) / r_min;
        t_lo = -log(r_max) - L_eps - 1.5;
        t_hi = log(s_hi > w + 1.0 ? s_hi : w + 1.0) + 1.0;
    } else if (kind == GDFT_KERN_YUKAWA) {
        const double k = param > 0.0 ? param : 0.0;
        const double t_lo_c = -log(r_max) - L_eps - 1.5;
        const double t_lo_y = (k > 1e-12) ? (log(0.5 * k) - 0.5 * log(L_eps + k * r_max + 4.0) - 1.5) : t_lo_c;
        t_lo = (k > 1e-12 && t_lo_y > t_lo_c) ? t_lo_y : t_lo_c;
        t_hi = -log(r_min) + 0.5 * log(L_eps + 4.0) + 1.0;
    } else {
        return -1;
    }

    int m_lo = (int)floor(t_lo / h);
    int m_hi = (int)ceil(t_hi / h);
    while (m_hi - m_lo + 1 > GDFT_MRA_MAX_TERMS) {
        h *= 1.08;
        m_lo = (int)floor(t_lo / h);
        m_hi = (int)ceil(t_hi / h);
    }

    int nt = 0;
    for (int m = m_lo; m <= m_hi && nt < GDFT_MRA_MAX_TERMS; m++) {
        const double t = (double)m * h;
        const double e2t = exp(2.0 * t);
        double wm = 0.0, am = 0.0;
        if (kind == GDFT_KERN_COULOMB) {
            am = e2t;
            wm = 2.0 * inv_sqrt_pi * h * exp(t);
        } else if (kind == GDFT_KERN_ERFC) {
            const double w2 = param * param;
            am = w2 + e2t;
            wm = 2.0 * inv_sqrt_pi * h * (e2t / sqrt(am));
        } else {
            const double k2 = param * param;
            const double decay = 0.25 * k2 * exp(-2.0 * t);
            if (decay > 700.0)
                continue;
            am = e2t;
            wm = 2.0 * inv_sqrt_pi * h * exp(t - decay);
        }
        if (wm <= 0.0 || !isfinite(wm) || !isfinite(am))
            continue;
        /* Prune terms whose max contribution across [r_min, r_max] is below 1e-16 * 1/r_max */
        const double max_contrib = wm * exp(-am * r_min * r_min);
        if (max_contrib < 1e-17 / r_max)
            continue;
        out->w[nt] = wm;
        out->alpha[nt] = am;
        nt++;
    }
    out->nterms = nt;
    return nt > 0 ? 0 : -1;
}

double gdft_sep_kernel_eval(const gdft_sep_kernel *kern, double r) {
    if (!kern || kern->nterms <= 0)
        return 0.0;
    const double r2 = r * r;
    double s = 0.0;
    for (int m = 0; m < kern->nterms; m++)
        s += kern->w[m] * exp(-kern->alpha[m] * r2);
    return s;
}

/* Separable 3D convolution (O(M_exp * N_g * W_1d)) via 3 consecutive 1D Gaussian sweeps. */
int gdft_mra_apply_ns(const gdft_sep_kernel *kern, int64_t nx, int64_t ny, int64_t nz, double h,
    const double *restrict in_grid, double *restrict out_grid, int nthreads) {
    if (!kern || !in_grid || !out_grid || nx <= 0 || ny <= 0 || nz <= 0 || h <= 0.0)
        return -1;
    const int64_t ntot = nx * ny * nz;
    const double dv = h * h * h;
    memset(out_grid, 0, (size_t)ntot * sizeof(double));
    const int nth = nthreads > 0 ? nthreads : 1;
    const double h2 = h * h;

    /* For each exponential term m, perform 1D Gaussian convolution along z, y, then x. */
    const gdft_mark gmark = gdft_arena_mark();
    const int64_t nmax = (nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz));
    double *t1 = gdft_take((size_t)ntot * sizeof(double));
    double *t2 = gdft_take((size_t)ntot * sizeof(double));
    double *g1d = gdft_take((size_t)nmax * sizeof(double));

    for (int m = 0; m < kern->nterms; m++) {
        const double am = kern->alpha[m];
        const double wm = kern->w[m] * dv;
        const double a_h2 = am * h2;
        int64_t rad = (a_h2 > 1e-12) ? (int64_t)ceil(sqrt(30.0 / a_h2)) : nmax;
        if (rad > nmax - 1) rad = nmax - 1;
        for (int64_t d = 0; d <= rad; d++)
            g1d[d] = exp(-a_h2 * (double)(d * d));

        /* Pass 1: Z sweep */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx * ny >= 64)
#endif
        for (int64_t xy = 0; xy < nx * ny; xy++) {
            const double *src = in_grid + xy * nz;
            double *dst = t1 + xy * nz;
            for (int64_t z = 0; z < nz; z++) {
                const int64_t k0 = (z - rad > 0) ? (z - rad) : 0;
                const int64_t k1 = (z + rad < nz - 1) ? (z + rad) : (nz - 1);
                double s = 0.0;
                for (int64_t k = k0; k <= k1; k++)
                    s += g1d[llabs(z - k)] * src[k];
                dst[z] = s;
            }
        }
        /* Pass 2: Y sweep */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx >= 8)
#endif
        for (int64_t x = 0; x < nx; x++) {
            for (int64_t y = 0; y < ny; y++) {
                const int64_t j0 = (y - rad > 0) ? (y - rad) : 0;
                const int64_t j1 = (y + rad < ny - 1) ? (y + rad) : (ny - 1);
                double *dst = t2 + (x * ny + y) * nz;
                memset(dst, 0, (size_t)nz * sizeof(double));
                for (int64_t j = j0; j <= j1; j++) {
                    const double gj = g1d[llabs(y - j)];
                    const double *src = t1 + (x * ny + j) * nz;
                    for (int64_t z = 0; z < nz; z++)
                        dst[z] += gj * src[z];
                }
            }
        }
        /* Pass 3: X sweep + accumulate into out_grid */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx >= 8)
#endif
        for (int64_t x = 0; x < nx; x++) {
            const int64_t i0 = (x - rad > 0) ? (x - rad) : 0;
            const int64_t i1 = (x + rad < nx - 1) ? (x + rad) : (nx - 1);
            double *dst = out_grid + x * ny * nz;
            for (int64_t i = i0; i <= i1; i++) {
                const double gi = wm * g1d[llabs(x - i)];
                const double *src = t2 + i * ny * nz;
                for (int64_t yz = 0; yz < ny * nz; yz++)
                    dst[yz] += gi * src[yz];
            }
        }
    }
    gdft_arena_free(gmark);
    return 0;
}

/* RandNLA Engine (SRHT, CountSketch, Shifted Nystrom PSD, Block-Krylov SVD) */
static inline uint64_t randnla_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double randnla_randn(uint64_t *state) {
    const double u1 = ((double)(randnla_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const double u2 = ((double)(randnla_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* Fast Walsh-Hadamard Transform in-place on power-of-2 length m. */
static void fwht_inplace(double *a, int64_t m) {
    for (int64_t len = 1; len < m; len <<= 1) {
        const int64_t step = len << 1;
        for (int64_t i = 0; i < m; i += step) {
            for (int64_t j = 0; j < len; j++) {
                const double u = a[i + j];
                const double v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

/* Subsampled Randomized Hadamard Transform: Y(ell) = sqrt(m/ell) * P * H * D * X(n). */
int gdft_srht_apply(int64_t n, int64_t ell, uint64_t seed, const double *restrict X,
    double *restrict Y, int nthreads) {
    if (!X || !Y || n <= 0 || ell <= 0)
        return -1;
    (void)nthreads;
    int64_t m = 1;
    while (m < n) m <<= 1;
    const gdft_mark mark = gdft_arena_mark();
    double *buf = gdft_take_zeros((size_t)m * sizeof(double));
    uint64_t st = seed ? seed : 0x517cc1b727220a95ULL;
    for (int64_t i = 0; i < n; i++) {
        const double sgn = (randnla_splitmix64(&st) & 1ULL) ? 1.0 : -1.0;
        buf[i] = sgn * X[i];
    }
    fwht_inplace(buf, m);
    const double scale = 1.0 / sqrt((double)ell);
    for (int64_t j = 0; j < ell; j++) {
        const int64_t idx = (int64_t)(randnla_splitmix64(&st) & (uint64_t)(m - 1));
        Y[j] = scale * buf[idx];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Clarkson-Woodruff CountSketch: Y(ell) = S * X(n) in O(n). */
int gdft_countsketch_apply(int64_t n, int64_t ell, uint64_t seed, const double *restrict X,
    double *restrict Y, int nthreads) {
    if (!X || !Y || n <= 0 || ell <= 0)
        return -1;
    (void)nthreads;
    memset(Y, 0, (size_t)ell * sizeof(double));
    uint64_t st = seed ? seed : 0x2545f4914f6cdd1dULL;
    for (int64_t i = 0; i < n; i++) {
        const uint64_t h = randnla_splitmix64(&st);
        const int64_t bucket = (int64_t)(h % (uint64_t)ell);
        const double sgn = ((h >> 63) & 1ULL) ? 1.0 : -1.0;
        Y[bucket] += sgn * X[i];
    }
    return 0;
}

/* Thin Modified Gram-Schmidt QR (two-pass classical/MGS for < 1e-14 orthogonality) on m x k row-major Q. */
static int randnla_qr_orth(int64_t m, int64_t k, double *Q) {
    for (int64_t j = 0; j < k; j++) {
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t c = 0; c < j; c++) {
                double dot = 0.0;
                for (int64_t i = 0; i < m; i++)
                    dot += Q[i * k + c] * Q[i * k + j];
                for (int64_t i = 0; i < m; i++)
                    Q[i * k + j] -= dot * Q[i * k + c];
            }
        }
        double nrm = 0.0;
        for (int64_t i = 0; i < m; i++)
            nrm += Q[i * k + j] * Q[i * k + j];
        nrm = sqrt(nrm);
        if (nrm > 1e-15) {
            const double inv = 1.0 / nrm;
            for (int64_t i = 0; i < m; i++)
                Q[i * k + j] *= inv;
        } else {
            for (int64_t i = 0; i < m; i++)
                Q[i * k + j] = 0.0;
        }
    }
    return 0;
}

/* Shifted Randomized Nystrom PSD Approximation (Tropp et al. 2017):
 * A ~= U * diag(lam) * U^T, where U is n x rank (row-major) and lam is descending eigenvalues. */
int gdft_nystrom_psd(const gdft_blas *blas, gdft_matvec_fn av, const void *ctx, int64_t n,
    int64_t rank, int oversamp, uint64_t seed, double *restrict U, double *restrict lam, int nthreads) {
    if (!blas || !av || !U || !lam || n <= 0 || rank <= 0 || rank > n)
        return -1;
    if (oversamp < 4) oversamp = 8;
    int64_t ell = rank + oversamp;
    if (ell > n) ell = n;
    const gdft_mark mark = gdft_arena_mark();

    double *Om = gdft_take((size_t)n * (size_t)ell * sizeof(double));
    double *Y = gdft_take((size_t)n * (size_t)ell * sizeof(double));
    uint64_t st = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (int64_t i = 0; i < n * ell; i++)
        Om[i] = randnla_randn(&st);
    randnla_qr_orth(n, ell, Om);

    if (av(n, ell, Om, Y, ctx) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    double y_frob = 0.0;
    for (int64_t i = 0; i < n * ell; i++)
        y_frob += Y[i] * Y[i];
    const double nu = sqrt((double)n) * 2.220446049250313e-16 * sqrt(y_frob) + 1e-14;
    for (int64_t i = 0; i < n * ell; i++)
        Y[i] += nu * Om[i];

    /* C = Om^T * Y (ell x ell SPD) */
    double *C = gdft_take((size_t)ell * (size_t)ell * sizeof(double));
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ell, ell, n, 1.0, Om, ell, Y, ell, 0.0, C, ell);
    for (int64_t i = 0; i < ell; i++)
        for (int64_t j = i + 1; j < ell; j++)
            C[i * ell + j] = C[j * ell + i] = 0.5 * (C[i * ell + j] + C[j * ell + i]);

    /* Eigendecompose C = V * diag(dc) * V^T to compute B = Y * C^{-1/2} safely even if C is near-singular */
    double *dc = gdft_take((size_t)ell * sizeof(double));
    int64_t lwork = 1 + 6 * ell + 2 * ell * ell;
    int64_t liwork = 3 + 5 * ell;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    int64_t info = 0;
    blas->dsyevd("V", "U", &ell, C, &ell, dc, work, &lwork, iwork, &liwork, &info, 1, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Note: Fortran column-major eigenvectors in C -> row j of C is eigenvector j!
     * Form C_invsqrt = sum_k (1/sqrt(dc[k])) v_k v_k^T */
    double *Cinv = gdft_take_zeros((size_t)ell * (size_t)ell * sizeof(double));
    const double cut = dc[ell - 1] * 1e-14;
    for (int64_t k = 0; k < ell; k++) {
        if (dc[k] <= cut) continue;
        const double invs = 1.0 / sqrt(dc[k]);
        const double *vk = C + k * ell;
        for (int64_t i = 0; i < ell; i++)
            for (int64_t j = 0; j < ell; j++)
                Cinv[i * ell + j] += invs * vk[i] * vk[j];
    }

    /* B = Y * C^{-1/2} (n x ell) */
    double *B = gdft_take((size_t)n * (size_t)ell * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ell, ell, 1.0, Y, ell, Cinv, ell, 0.0, B, ell);

    /* SVD of B via Gram matrix G = B^T * B (ell x ell) -> B = U_b * S * W^T, A_nys = U_b * S^2 * U_b^T */
    double *G = gdft_take((size_t)ell * (size_t)ell * sizeof(double));
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ell, ell, n, 1.0, B, ell, B, ell, 0.0, G, ell);
    double *dg = gdft_take((size_t)ell * sizeof(double));
    blas->dsyevd("V", "U", &ell, G, &ell, dg, work, &lwork, iwork, &liwork, &info, 1, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Extract top `rank` eigenpairs (descending from ell-1 down) and remove shift nu */
    for (int64_t r = 0; r < rank; r++) {
        const int64_t idx = ell - 1 - r;
        const double s2 = dg[idx] > 0.0 ? dg[idx] : 0.0;
        lam[r] = (s2 > nu) ? (s2 - nu) : 0.0;
        const double inv_s = s2 > 1e-30 ? (1.0 / sqrt(s2)) : 0.0;
        const double *wk = G + idx * ell;
        for (int64_t i = 0; i < n; i++) {
            double dot = 0.0;
            const double *bi = B + i * ell;
            for (int64_t j = 0; j < ell; j++)
                dot += bi[j] * wk[j];
            U[i * rank + r] = dot * inv_s;
        }
    }
    (void)nthreads;
    gdft_arena_free(mark);
    return 0;
}

/* Nystrom-Preconditioned Conjugate Gradient (Frangella, Tropp & Udell 2023):
 * Preconditioner P^{-1} = U * diag(1/(lam + mu)) * U^T + (1/mu) * (I - U * U^T). */
int gdft_nystrom_pcg_solve(const gdft_blas *blas, gdft_matvec_fn av, const void *ctx, int64_t n,
    int64_t rank, const double *restrict U, const double *restrict lam, double mu_reg,
    const double *restrict b, double *restrict x, double tol, int max_iter, int *iters_out, int nthreads) {
    if (!blas || !av || !U || !lam || !b || !x || n <= 0 || rank <= 0)
        return -1;
    if (tol <= 0.0) tol = 1e-11;
    if (max_iter <= 0) max_iter = 100;
    if (mu_reg <= 0.0) mu_reg = (lam[rank - 1] > 1e-12) ? lam[rank - 1] : 1e-6;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)n * sizeof(double));
    double *z = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *Ap = gdft_take((size_t)n * sizeof(double));
    double *utr = gdft_take((size_t)rank * sizeof(double));
    memset(x, 0, (size_t)n * sizeof(double));
    memcpy(r, b, (size_t)n * sizeof(double));

    double bnorm = 0.0;
    for (int64_t i = 0; i < n; i++) bnorm += b[i] * b[i];
    bnorm = sqrt(bnorm);
    if (bnorm < 1e-30) {
        if (iters_out) *iters_out = 0;
        gdft_arena_free(mark);
        return 0;
    }

    /* Apply Nystrom preconditioner z = P^{-1} r */
    const double inv_mu = 1.0 / mu_reg;
    for (int64_t k = 0; k < rank; k++) {
        double s = 0.0;
        for (int64_t i = 0; i < n; i++) s += U[i * rank + k] * r[i];
        const double lk = lam[k] > mu_reg ? lam[k] : mu_reg;
        utr[k] = s * (1.0 / lk - inv_mu);
    }
    for (int64_t i = 0; i < n; i++) {
        double s = inv_mu * r[i];
        for (int64_t k = 0; k < rank; k++) s += U[i * rank + k] * utr[k];
        z[i] = s;
        p[i] = s;
    }

    double rz = 0.0;
    for (int64_t i = 0; i < n; i++) rz += r[i] * z[i];

    int it = 0;
    for (; it < max_iter; it++) {
        if (av(n, 1, p, Ap, ctx) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        double pAp = 0.0;
        for (int64_t i = 0; i < n; i++) pAp += p[i] * Ap[i];
        if (fabs(pAp) < 1e-30) break;
        const double alpha = rz / pAp;
        double rn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rn2 += r[i] * r[i];
        }
        if (sqrt(rn2) <= tol * bnorm) {
            it++;
            break;
        }
        for (int64_t k = 0; k < rank; k++) {
            double s = 0.0;
            for (int64_t i = 0; i < n; i++) s += U[i * rank + k] * r[i];
            const double lk = lam[k] > mu_reg ? lam[k] : mu_reg;
            utr[k] = s * (1.0 / lk - inv_mu);
        }
        double rz_new = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double s = inv_mu * r[i];
            for (int64_t k = 0; k < rank; k++) s += U[i * rank + k] * utr[k];
            z[i] = s;
            rz_new += r[i] * z[i];
        }
        const double beta = rz_new / rz;
        for (int64_t i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    if (iters_out) *iters_out = it;
    (void)nthreads;
    gdft_arena_free(mark);
    return 0;
}

/* Randomized Block-Krylov SVD (Musco & Musco 2015) with per-step QR reorthogonalization. */
int gdft_block_krylov_svd(const gdft_blas *blas, gdft_matvec_fn av, gdft_matvec_fn atv, const void *ctx,
    int64_t m, int64_t n, int64_t rank, int oversamp, int q_steps, uint64_t seed,
    double *restrict U, double *restrict S, double *restrict Vt, int nthreads) {
    if (!blas || !av || !atv || !U || !S || !Vt || m <= 0 || n <= 0 || rank <= 0 || rank > m || rank > n)
        return -1;
    if (oversamp < 4) oversamp = 8;
    if (q_steps < 1) q_steps = 3;
    int64_t ell = rank + oversamp;
    if (ell > n) ell = n;
    if (ell > m) ell = m;
    int64_t ktot = (int64_t)q_steps * ell;
    if (ktot > m) ktot = m;
    if (ktot > n) ktot = n;
    const gdft_mark mark = gdft_arena_mark();

    double *Om = gdft_take((size_t)n * (size_t)ell * sizeof(double));
    double *Y = gdft_take((size_t)m * (size_t)ell * sizeof(double));
    double *Z = gdft_take((size_t)n * (size_t)ell * sizeof(double));
    double *K = gdft_take((size_t)m * (size_t)ktot * sizeof(double));
    uint64_t st = seed ? seed : 0xd1b54a32d192ed03ULL;
    for (int64_t i = 0; i < n * ell; i++)
        Om[i] = randnla_randn(&st);

    int64_t col_used = 0;
    for (int q = 0; q < q_steps && col_used < ktot; q++) {
        if (av(m, ell, (q == 0) ? Om : Z, Y, ctx) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        randnla_qr_orth(m, ell, Y);
        const int64_t take = (col_used + ell <= ktot) ? ell : (ktot - col_used);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < take; j++)
                K[i * ktot + col_used + j] = Y[i * ell + j];
        col_used += take;
        if (q + 1 < q_steps && col_used < ktot) {
            if (atv(n, ell, Y, Z, ctx) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            randnla_qr_orth(n, ell, Z);
        }
    }
    randnla_qr_orth(m, col_used, K);

    /* B^T = A^T * K (n x col_used) -> B = K^T * A (col_used x n) */
    double *Bt = gdft_take((size_t)n * (size_t)col_used * sizeof(double));
    if (atv(n, col_used, K, Bt, ctx) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Gram matrix M = B * B^T = Bt^T * Bt (col_used x col_used) */
    double *M = gdft_take((size_t)col_used * (size_t)col_used * sizeof(double));
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, col_used, col_used, n, 1.0, Bt, col_used, Bt, col_used, 0.0, M, col_used);
    double *dm = gdft_take((size_t)col_used * sizeof(double));
    int64_t lwork = 1 + 6 * col_used + 2 * col_used * col_used;
    int64_t liwork = 3 + 5 * col_used;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    int64_t info = 0;
    blas->dsyevd("V", "U", &col_used, M, &col_used, dm, work, &lwork, iwork, &liwork, &info, 1, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    for (int64_t r = 0; r < rank; r++) {
        const int64_t idx = col_used - 1 - r;
        const double sv = dm[idx] > 0.0 ? sqrt(dm[idx]) : 0.0;
        S[r] = sv;
        const double *uk = M + idx * col_used;
        for (int64_t i = 0; i < m; i++) {
            double s = 0.0;
            const double *ki = K + i * ktot;
            for (int64_t j = 0; j < col_used; j++) s += ki[j] * uk[j];
            U[i * rank + r] = s;
        }
        const double inv_s = sv > 1e-30 ? (1.0 / sv) : 0.0;
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            const double *bj = Bt + j * col_used;
            for (int64_t c = 0; c < col_used; c++) s += bj[c] * uk[c];
            Vt[r * n + j] = s * inv_s;
        }
    }
    (void)nthreads;
    gdft_arena_free(mark);
    return 0;
}
