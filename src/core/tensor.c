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

/* Separable Gaussian exponential-sum kernel evaluation (used by pcm.c). */
#include "../../include/gdft/gdft_la.h"

double gdft_sep_kernel_eval(const gdft_sep_kernel *kern, double r) {
    if (!kern || kern->nterms <= 0)
        return 0.0;
    const double r2 = r * r;
    double s = 0.0;
    for (int m = 0; m < kern->nterms; m++)
        s += kern->w[m] * exp(-kern->alpha[m] * r2);
    return s;
}

