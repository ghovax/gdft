#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <math.h>
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_contract.h"
#include "gdft_scratch.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"

void gdft_ssyrk(int upper, int trans, int64_t n, int64_t k, float alpha,
                const float *a, int64_t lda, float beta, float *c, int64_t ldc);


/* Density-fitted exchange K = sum_P (B_P C)(B_P C)^T. Each thread writes B_P C straight into column blocks of an
 * (n x chunk*o) buffer and finishes every chunk with one symmetric rank-k update; no transposes. Threads accumulate
 * into private partials that a fixed-order reduction sums, so repeated runs agree bit for bit. */

#ifdef _OPENMP
#endif

static inline int thr_idx(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* factors (naux, n, n), c (n, o), exchange (n, n) overwritten. */
#define EX(T, SUFFIX, GEMM, SYRK)                                                                                \
    int gdft_df_ex_##SUFFIX(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const T *facs,          \
                                      const T *c, int64_t chunk, int nthreads, double *ex) { GDFT_SPAN_FN("scf");                     \
        const int saved = blas->get_threads ? blas->get_threads() : 0;                                                 \
        if (blas->set_threads) blas->set_threads(1);                                                                   \
        int failed = 0;                                                                                                \
        double *parts = gdft_scr(3, (size_t)nthreads * (size_t)(n * n) * sizeof(double));                            \
        if (!parts) return 1;                                                                                          \
        memset(parts, 0, (size_t)nthreads * (size_t)(n * n) * sizeof(double));                                          \
        int64_t eff_chunk = chunk;                                                                                     \
        while (eff_chunk > 8 && (2 * (size_t)n * (size_t)eff_chunk * (size_t)o * sizeof(T) > (256u << 10) ||          \
               (nthreads > 1 && (naux + eff_chunk - 1) / eff_chunk < 2 * nthreads)))                                   \
            eff_chunk >>= 1;                                                                                           \
        _Pragma("omp parallel num_threads(nthreads) reduction(| : failed)")                                            \
        { GDFT_SPAN_WORK("scf");                                                                                                              \
            T *half = gdft_scr(0, (size_t)(n * eff_chunk * o) * sizeof(T));                                        \
            T *part = gdft_scr(1, (size_t)(n * n) * sizeof(T));                                                    \
            T *flat = gdft_scr(2, (size_t)(n * eff_chunk * o) * sizeof(T));                                        \
            double *mine = parts + (size_t)thr_idx() * (size_t)(n * n);                                            \
            failed = !half || !part || !flat;                                                                                   \
            _Pragma("omp for schedule(dynamic, 1)")                                                                    \
            for (int64_t start = 0; start < naux; start += eff_chunk) {                                                \
                if (failed) continue;                                                                                  \
                const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;                                \
                /* one product over the contiguous block packs c once; then reorder (p, mu, i) to (mu, p, i) */      \
                GEMM(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o, n, 1, facs + start * n * n, n, c, o, 0, flat, o);      \
                const int64_t nbo = nb * o;                                                                            \
                for (int64_t p = 0; p < nb; p++) {                                                                     \
                    const T *restrict fbase = flat + p * n * o;                                                        \
                    T *restrict hbase = half + p * o;                                                                  \
                    for (int64_t mu = 0; mu < n; mu++) {                                                               \
                        const T *restrict src = fbase + mu * o;                                                        \
                        T *restrict dst = hbase + mu * nbo;                                                            \
                        _Pragma("omp simd")                                                                            \
                        for (int64_t i = 0; i < o; i++) dst[i] = src[i];                                               \
                    }                                                                                                  \
                }                                                                                                      \
                SYRK(ROW_MAJOR, LOWER, NO_TRANS, n, nb * o, 1, half, nb * o, 0, part, n);                              \
                for (int64_t i = 0; i < n; i++)                                                                        \
                    for (int64_t j = 0; j <= i; j++) mine[i * n + j] += (double)part[i * n + j];                       \
            }                                                                                                          \
        }                                                                                                              \
        if (!failed) reduce(ex, parts, (int64_t)(n * n), nthreads);                                              \
        for (int64_t i = 0; i < n; i++)                                                                                \
            for (int64_t j = 0; j < i; j++) ex[j * n + i] = ex[i * n + j];                                 \
        if (blas->set_threads) blas->set_threads(saved);                                                               \
        return failed;                                                                                                 \
    }

EX(float, f, blas->sgemm, blas->ssyrk)

/* In-place X <- R^T X for upper-triangular R: parallel over column blocks, row blocks processed bottom-up so every
 * GEMM reads only rows not yet overwritten. Half the flops of a general product. */


enum { ROWS = 128, COLS = 384 };

/* r (n, n) upper triangular, x (n, m) overwritten. */
int gdft_tri_tmul(const gdft_blas *blas, int64_t n, int64_t m, const double *r, int nthreads,
                                       double *x) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(1);
    int failed = 0;
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
    {
    GDFT_SPAN_WORK("scf");
        double *part = gdft_scr(0, (size_t)ROWS * COLS * sizeof(double));
        failed = !part;
#pragma omp for schedule(dynamic, 1)
        for (int64_t h0 = 0; h0 < m; h0 += COLS) {
            if (failed) continue;
            const int64_t wid = m - h0 < COLS ? m - h0 : COLS;
            for (int64_t blk = (n - 1) / ROWS; blk >= 0; blk--) {
                const int64_t start = blk * ROWS, rows = n - start < ROWS ? n - start : ROWS;
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, rows, wid, start + rows, 1.0, r + start, n, x + h0, m, 0.0,
                            part, wid);
                for (int64_t i = 0; i < rows; i++)
                    memcpy(x + (start + i) * m + h0, part + i * wid, (size_t)wid * sizeof(double));
            }
        }
    }
    if (blas->set_threads) blas->set_threads(saved);
    return failed;
}

/* Consolidated C kernels for SCF DIIS, solver linear algebra, and seminumerical COSX exchange. */



static int pulay_solve(const gdft_blas *blas, int64_t cnt, double *ovlp, double *coeff) {
    const int64_t n = cnt + 1;
    const gdft_mark mark = gdft_arena_mark();
    double *system = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *vals = gdft_take((size_t)n * sizeof(double));
    double scl = 0.0;
    for (int64_t i = 0; i < cnt; i++) {
        for (int64_t j = 0; j < cnt; j++) {
            const double val = fabs(ovlp[i * cnt + j]);
            if (val > scl) scl = val;
        }
    }
    if (!(scl > 0.0)) scl = 1.0;
    for (int64_t i = 0; i < cnt; i++) {
        for (int64_t j = 0; j < cnt; j++) system[i * n + j] = ovlp[i * cnt + j] / scl;
        system[i * n + cnt] = system[cnt * n + i] = -1.0;
    }
    const int info = gdft_eigh(blas, n, system, vals);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    double max = 0.0;
    for (int64_t k = 0; k < n; k++) {
        const double av = fabs(vals[k]);
        if (av > max) max = av;
    }
    memset(coeff, 0, (size_t)cnt * sizeof(double));
    for (int64_t k = 0; k < n; k++) {
        if (fabs(vals[k]) <= 1.0e-12 * max) continue;
        const double proj = -system[k * n + cnt] / vals[k];
        for (int64_t i = 0; i < cnt; i++) coeff[i] += proj * system[k * n + i];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_scf_diis_f(const gdft_blas *blas, int64_t cnt, int64_t vec_len, int64_t err_len,
                                const float *const *vecs, const float *const *errors, float *out) {
    GDFT_SPAN_FN("scf");
    const gdft_mark mark = gdft_arena_mark();
    double *ovlp = gdft_take((size_t)(cnt * cnt) * sizeof(double));
    double *coeff = gdft_take((size_t)cnt * sizeof(double));
    for (int64_t i = 0; i < cnt; i++) {
        const float *ei = errors[i];
        for (int64_t j = 0; j <= i; j++) {
            const float *ej = errors[j];
            double sum = 0.0;
            for (int64_t k = 0; k < err_len; k++) sum += (double)ei[k] * (double)ej[k];
            ovlp[i * cnt + j] = ovlp[j * cnt + i] = sum;
        }
    }
    const int info = pulay_solve(blas, cnt, ovlp, coeff);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    memset(out, 0, (size_t)vec_len * sizeof(float));
    for (int64_t i = 0; i < cnt; i++) {
        const float w = (float)coeff[i];
        const float *restrict vi = vecs[i];
        for (int64_t k = 0; k < vec_len; k++) out[k] += w * vi[k];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_scf_diis_d(const gdft_blas *blas, int64_t cnt, int64_t vec_len, int64_t err_len,
                                const double *const *vecs, const double *const *errors, double *out) {
    GDFT_SPAN_FN("scf");
    const gdft_mark mark = gdft_arena_mark();
    double *ovlp = gdft_take((size_t)(cnt * cnt) * sizeof(double));
    double *coeff = gdft_take((size_t)cnt * sizeof(double));
    for (int64_t i = 0; i < cnt; i++) {
        const double *ei = errors[i];
        for (int64_t j = 0; j <= i; j++) {
            const double val = dot(ei, errors[j], err_len);
            ovlp[i * cnt + j] = ovlp[j * cnt + i] = val;
        }
    }
    const int info = pulay_solve(blas, cnt, ovlp, coeff);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    memset(out, 0, (size_t)vec_len * sizeof(double));
    for (int64_t i = 0; i < cnt; i++) {
        const double w = coeff[i];
        const double *restrict vi = vecs[i];
        for (int64_t k = 0; k < vec_len; k++) out[k] += w * vi[k];
    }
    gdft_arena_free(mark);
    return 0;
}


int64_t gdft_scf_orth_f(const gdft_blas *blas, int64_t n, const float *ovlp, float tol, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *a = gdft_take((size_t)(n * n) * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n * n; i++) a[i] = (double)ovlp[i];
    if (gdft_eigh(blas, n, a, w) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    int64_t m = 0;
    const double tol_d = (double)tol;
    for (int64_t k = 0; k < n; k++) {
        if (w[k] > tol_d) m++;
    }
    int64_t col = 0;
    for (int64_t k = 0; k < n; k++) {
        if (!(w[k] > tol_d)) continue;
        const double inv_sqrt = 1.0 / sqrt(w[k]);
        const double *vec = a + k * n;
        for (int64_t j = 0; j < n; j++) out[j * m + col] = (float)(vec[j] * inv_sqrt);
        col++;
    }
    gdft_arena_free(mark);
    return m;
}

int64_t gdft_scf_orth_d(const gdft_blas *blas, int64_t n, const double *ovlp, double tol, double *out,
                        double *edge) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *a = gdft_take((size_t)(n * n) * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    memcpy(a, ovlp, (size_t)(n * n) * sizeof(double));
    if (gdft_eigh(blas, n, a, w) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    int64_t m = 0;
    for (int64_t k = 0; k < n; k++) {
        if (w[k] > tol) m++;
    }
    /* the eigenvalues ascend */
    if (edge) edge[0] = m ? w[n - m] : 0.0, edge[1] = m < n ? w[n - m - 1] : -1.0;
    int64_t col = 0;
    for (int64_t k = 0; k < n; k++) {
        if (!(w[k] > tol)) continue;
        const double inv_sqrt = 1.0 / sqrt(w[k]);
        const double *vec = a + k * n;
        for (int64_t j = 0; j < n; j++) out[j * m + col] = vec[j] * inv_sqrt;
        col++;
    }
    gdft_arena_free(mark);
    return m;
}

int gdft_scf_diag_f(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const float *fock,
                           const float *x, float *coeff, float *evals) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    float *tmp = gdft_take((size_t)(n * m) * sizeof(float));
    float *f_orth = gdft_take((size_t)(m * m) * sizeof(float));
    for (int64_t s = 0; s < nspin; s++) {
        const float *fs = fock + s * n * n;
        float *cs = coeff + s * n * m;
        float *es = evals + s * m;
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, fs, n, x, m, 0.0f, tmp, m);
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0f, x, m, tmp, m, 0.0f, f_orth, m);
        for (int64_t i = 0; i < m; i++) {
            for (int64_t j = 0; j < i; j++) {
                const float avg = 0.5f * (f_orth[i * m + j] + f_orth[j * m + i]);
                f_orth[i * m + j] = f_orth[j * m + i] = avg;
            }
        }
        const int info = gdft_eigh_f32(blas, m, f_orth, es);
        if (info != 0) {
            gdft_arena_free(mark);
            return info;
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0f, x, m, f_orth, m, 0.0f, cs, m);
    }
    gdft_arena_free(mark);
    return 0;
}

void gdft_scf_dens_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ_cnt, const float *c,
                        const int64_t *occ_idx, const float *occ_wts, float *fac, float *dens) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (occ_cnt <= 0) {
        memset(dens, 0, (size_t)(n * n) * sizeof(float));
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        const float *ci = c + i * m;
        float *fi = fac + i * occ_cnt;
        for (int64_t k = 0; k < occ_cnt; k++) fi[k] = ci[occ_idx[k]] * occ_wts[k];
    }
#ifndef __APPLE__
    (void)blas;
    gdft_ssyrk(0, 0, n, occ_cnt, 1.0f, fac, occ_cnt, 0.0f, dens, n);
#else
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, 1.0f, fac, occ_cnt, 0.0f, dens, n);
#endif
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++) dens[j * n + i] = dens[i * n + j];
    }
}

void gdft_scf_grad_f(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const float *fock,
                                 const float *dens, const float *ovlp, const float *x, float *error) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    float *sx = gdft_take((size_t)(n * m) * sizeof(float));
    float *dsx = gdft_take((size_t)(n * m) * sizeof(float));
    float *fdsx = gdft_take((size_t)(n * m) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, ovlp, n, x, m, 0.0f, sx, m);
    for (int64_t s = 0; s < nspin; s++) {
        const float *fs = fock + s * n * n;
        const float *ds = dens + s * n * n;
        float *es = error + s * m * m;
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, ds, n, sx, m, 0.0f, dsx, m);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, fs, n, dsx, m, 0.0f, fdsx, m);
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0f, x, m, fdsx, m, 0.0f, es, m);
        for (int64_t i = 0; i < m; i++) {
            es[i * m + i] = 0.0f;
            for (int64_t j = 0; j < i; j++) {
                const float diff = es[i * m + j] - es[j * m + i];
                es[i * m + j] = diff;
                es[j * m + i] = -diff;
            }
        }
    }
    gdft_arena_free(mark);
}

void gdft_scf_lsh_f(const gdft_blas *blas, int64_t nch, int64_t n, const float *fock, const float *dens,
                            const float *ovlp, float sh, float occ, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    float *tmp = gdft_take((size_t)(n * n) * sizeof(float));
    float *sds = gdft_take((size_t)(n * n) * sizeof(float));
    const float inv_occ = 1.0f / occ;
    for (int64_t s = 0; s < nch; s++) {
        const float *fs = fock + s * n * n;
        const float *ds = dens + s * n * n;
        float *os = out + s * n * n;
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, ovlp, n, ds, n, 0.0f, tmp, n);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, tmp, n, ovlp, n, 0.0f, sds, n);
        for (int64_t k = 0; k < n * n; k++) os[k] = fs[k] + sh * (ovlp[k] - sds[k] * inv_occ);
    }
    gdft_arena_free(mark);
}

int gdft_scf_oocc_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ, const float *c,
                                  const float *ovlp, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (occ <= 0) {
        memcpy(out, c, (size_t)(n * m) * sizeof(float));
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    float *co = gdft_take((size_t)(n * occ) * sizeof(float));
    float *tmp = gdft_take((size_t)(n * occ) * sizeof(float));
    float *metric = gdft_take((size_t)(occ * occ) * sizeof(float));
    float *inv_sqrt = gdft_take((size_t)(occ * occ) * sizeof(float));
    float *co_new = gdft_take((size_t)(n * occ) * sizeof(float));
    double *metric_d = gdft_take((size_t)(occ * occ) * sizeof(double));
    double *w_d = gdft_take((size_t)occ * sizeof(double));

    for (int64_t i = 0; i < n; i++) memcpy(co + i * occ, c + i * m, (size_t)occ * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, occ, n, 1.0f, ovlp, n, co, occ, 0.0f, tmp, occ);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, occ, occ, n, 1.0f, co, occ, tmp, occ, 0.0f, metric, occ);
    for (int64_t i = 0; i < occ * occ; i++) metric_d[i] = (double)metric[i];
    const int info = gdft_eigh(blas, occ, metric_d, w_d);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    for (int64_t i = 0; i < occ; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double sum = 0.0;
            for (int64_t k = 0; k < occ; k++) {
                sum += metric_d[k * occ + i] * metric_d[k * occ + j] / sqrt(w_d[k]);
            }
            inv_sqrt[i * occ + j] = inv_sqrt[j * occ + i] = (float)sum;
        }
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, occ, occ, 1.0f, co, occ, inv_sqrt, occ, 0.0f, co_new, occ);
    for (int64_t i = 0; i < n; i++) {
        memcpy(out + i * m, co_new + i * occ, (size_t)occ * sizeof(float));
        if (occ < m) memcpy(out + i * m + occ, c + i * m + occ, (size_t)(m - occ) * sizeof(float));
    }
    gdft_arena_free(mark);
    return 0;
}

void gdft_scf_roks_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t closed, int64_t open_stop,
                          const float *fock_a, const float *fock_b, const float *orbs, const float *ovlp,
                          const float *x, float *z_eff, float *error) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    float *tmp = gdft_take((size_t)(n * m) * sizeof(float));
    float *fa_mo = gdft_take((size_t)(m * m) * sizeof(float));
    float *fb_mo = gdft_take((size_t)(m * m) * sizeof(float));
    float *eff_mo = gdft_take((size_t)(m * m) * sizeof(float));
    float *grad_mo = gdft_take_zeros((size_t)(m * m) * sizeof(float));
    float *sc = gdft_take((size_t)(n * m) * sizeof(float));
    float *unitary = gdft_take((size_t)(m * m) * sizeof(float));
    float *tmp_nm = gdft_take((size_t)(n * m) * sizeof(float));
    float *tmp_mm = gdft_take((size_t)(m * m) * sizeof(float));

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, fock_a, n, orbs, m, 0.0f, tmp, m);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0f, orbs, m, tmp, m, 0.0f, fa_mo, m);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, fock_b, n, orbs, m, 0.0f, tmp, m);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0f, orbs, m, tmp, m, 0.0f, fb_mo, m);

    for (int64_t k = 0; k < m * m; k++) eff_mo[k] = 0.5f * (fa_mo[k] + fb_mo[k]);
    for (int64_t i = 0; i < closed; i++) {
        for (int64_t j = closed; j < open_stop; j++) {
            eff_mo[i * m + j] = fb_mo[i * m + j];
            eff_mo[j * m + i] = fb_mo[j * m + i];
        }
    }
    for (int64_t i = closed; i < open_stop; i++) {
        for (int64_t j = open_stop; j < m; j++) {
            eff_mo[i * m + j] = fa_mo[i * m + j];
            eff_mo[j * m + i] = fa_mo[j * m + i];
        }
    }

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, ovlp, n, orbs, m, 0.0f, sc, m);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, m, 1.0f, sc, m, eff_mo, m, 0.0f, tmp_nm, m);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, m, 1.0f, tmp_nm, m, sc, m, 0.0f, z_eff, n);
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++) {
            const float avg = 0.5f * (z_eff[i * n + j] + z_eff[j * n + i]);
            z_eff[i * n + j] = z_eff[j * n + i] = avg;
        }
    }

    for (int64_t i = 0; i < closed; i++) {
        for (int64_t j = open_stop; j < m; j++) {
            const float t = 0.5f * (fa_mo[i * m + j] + fb_mo[i * m + j]);
            grad_mo[i * m + j] = t;
            grad_mo[j * m + i] = -0.5f * (fa_mo[j * m + i] + fb_mo[j * m + i]);
        }
        for (int64_t j = closed; j < open_stop; j++) {
            grad_mo[i * m + j] = 0.5f * fb_mo[i * m + j];
            grad_mo[j * m + i] = -0.5f * fb_mo[j * m + i];
        }
    }
    for (int64_t i = closed; i < open_stop; i++) {
        for (int64_t j = open_stop; j < m; j++) {
            grad_mo[i * m + j] = 0.5f * fa_mo[i * m + j];
            grad_mo[j * m + i] = -0.5f * fa_mo[j * m + i];
        }
    }

    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0f, x, m, sc, m, 0.0f, unitary, m);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, m, 1.0f, unitary, m, grad_mo, m, 0.0f, tmp_mm, m);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, m, 1.0f, tmp_mm, m, unitary, m, 0.0f, error, m);
    gdft_arena_free(mark);
}

float gdft_scf_max_f(int64_t cnt, const float *a) {
    float best = 0.0f;
#pragma omp parallel if (cnt > 4096)
{
    GDFT_SPAN_WORK("scf");
#pragma omp for reduction(max : best) nowait
        for (int64_t i = 0; i < cnt; i++) {
            const float v = fabsf(a[i]);
            if (v > best) best = v;
        }
}
    return best;
}

double gdft_scf_tr_f(int64_t cnt, const float *a, const float *b) {
    double sum = 0.0;
#pragma omp parallel if (cnt > 4096)
{
    GDFT_SPAN_WORK("scf");
#pragma omp for reduction(+ : sum) nowait
        for (int64_t i = 0; i < cnt; i++) sum += (double)a[i] * (double)b[i];
}
    return sum;
}

void gdft_scf_sspin_f(int64_t nspin, int64_t nn, const float *a, float *out) {
    GDFT_SPAN_FN("scf");
    if (nspin <= 0) return;
    memcpy(out, a, (size_t)nn * sizeof(float));
    for (int64_t s = 1; s < nspin; s++) {
        const float *as = a + s * nn;
        for (int64_t k = 0; k < nn; k++) out[k] += as[k];
    }
}


void gdft_cosx_vecs(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t act, int64_t npts,
                         const float *dens, const int64_t *idx, const float *vals, const float *df,
                         float *vecs) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    float *d_sub = gdft_take((size_t)(n * act) * sizeof(float));
    for (int64_t s = 0; s < nspin; s++) {
        const float *ds = dens + s * n * n;
        float *plain_out = vecs + (2 * s) * n * npts;
        float *df_out = vecs + (2 * s + 1) * n * npts;
        for (int64_t i = 0; i < n; i++) {
            const float *di = ds + i * n;
            float *sub_i = d_sub + i * act;
            for (int64_t a = 0; a < act; a++) sub_i[a] = di[idx[a]];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npts, act, 1.0f, d_sub, act, vals, npts,
                    0.0f, plain_out, npts);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npts, n, 1.0f, ds, n, df, npts, 0.0f,
                    df_out, npts);
    }
    gdft_arena_free(mark);
}

void gdft_cosx_acc(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t act, int64_t npts,
                            const int64_t *idx, const float *vals, const float *df_bas,
                            const float *wts, const float *ctr, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    float *wtd = gdft_take((size_t)(n * npts) * sizeof(float));
    float *tmp_an = gdft_take((size_t)(act * n) * sizeof(float));
    for (int64_t s = 0; s < nspin; s++) {
        const float *plain = ctr + (2 * s) * n * npts;
        const float *df = ctr + (2 * s + 1) * n * npts;
        float *out_s = out + s * n * n;

        for (int64_t i = 0; i < n; i++) {
            const float *pi = plain + i * npts;
            float *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++) wi[p] = pi[p] * wts[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, npts, 1.0f, df_bas, npts, wtd,
                    npts, 1.0f, out_s, n);

        for (int64_t i = 0; i < n; i++) {
            const float *fi = df + i * npts;
            float *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++) wi[p] = fi[p] * wts[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, act, n, npts, 1.0f, vals, npts, wtd,
                    npts, 0.0f, tmp_an, n);
        for (int64_t a = 0; a < act; a++) {
            float *dst = out_s + idx[a] * n;
            const float *src = tmp_an + a * n;
            for (int64_t j = 0; j < n; j++) dst[j] += src[j];
        }
    }
    gdft_arena_free(mark);
}

void gdft_cosx_sym(int64_t nspin, int64_t n, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    for (int64_t s = 0; s < nspin; s++) gdft_symz(n, out + s * n * n, 0.25f, 1.0f, 0, out + s * n * n, 1);
}

int64_t gdft_cosx_pairs(int64_t nch, int64_t n, int64_t npts, const float *vecs, int64_t nshell,
                               const int64_t *fn_shs, int64_t npairs, const int64_t *sh0,
                               const int64_t *sh1, const float *pair_bounds, float tol,
                               int64_t *kp0, int64_t *kp1) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    float *max = gdft_take_zeros((size_t)nshell * sizeof(float));
    const int64_t stride = n * npts;
    for (int64_t f = 0; f < n; f++) {
        float fmax = 0.0f;
        for (int64_t c = 0; c < nch; c++) {
            const float *row = vecs + c * stride + f * npts;
            for (int64_t p = 0; p < npts; p++) {
                const float av = fabsf(row[p]);
                if (av > fmax) fmax = av;
            }
        }
        const int64_t sh = fn_shs[f];
        if (fmax > max[sh]) max[sh] = fmax;
    }
    int64_t kept = 0;
    for (int64_t k = 0; k < npairs; k++) {
        const int64_t i = sh0[k];
        const int64_t j = sh1[k];
        const float li = max[i];
        const float lj = max[j];
        const float b = pair_bounds[i * nshell + j] * (li > lj ? li : lj);
        if (b >= tol) {
            kp0[kept] = i;
            kp1[kept] = j;
            kept++;
        }
    }
    gdft_arena_free(mark);
    return kept;
}

int gdft_scf_diag_d(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
                           const double *x, double *coeff, double *evals) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * m) * sizeof(double));
    double *f_orth = gdft_take((size_t)(m * m) * sizeof(double));
    for (int64_t s = 0; s < nspin; s++) {
        const double *f_d = fock + s * n * n;
        double *cs = coeff + s * n * m;
        double *es = evals + s * m;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, f_d, n, x, m, 0.0, tmp, m);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, x, m, tmp, m, 0.0, f_orth, m);
        for (int64_t i = 0; i < m; i++) {
            for (int64_t j = 0; j < i; j++) {
                const double avg = 0.5 * (f_orth[i * m + j] + f_orth[j * m + i]);
                f_orth[i * m + j] = f_orth[j * m + i] = avg;
            }
        }
        const int info = gdft_eigh(blas, m, f_orth, es);
        if (info != 0) {
            gdft_arena_free(mark);
            return info;
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, x, m, f_orth, m, 0.0, cs, m);
    }
    gdft_arena_free(mark);
    return 0;
}

void gdft_scf_grad_d(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
                                 const double *dens, const double *ovlp, const double *x, double *error) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *sx = gdft_take((size_t)(n * m) * sizeof(double));
    double *dsx = gdft_take((size_t)(n * m) * sizeof(double));
    double *fdsx = gdft_take((size_t)(n * m) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, ovlp, n, x, m, 0.0, sx, m);
    for (int64_t s = 0; s < nspin; s++) {
        const double *f_d = fock + s * n * n;
        const double *d_d = dens + s * n * n;
        double *es = error + s * m * m;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, d_d, n, sx, m, 0.0, dsx, m);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, f_d, n, dsx, m, 0.0, fdsx, m);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, x, m, fdsx, m, 0.0, es, m);
        for (int64_t i = 0; i < m; i++) {
            es[i * m + i] = 0.0;
            for (int64_t j = 0; j < i; j++) {
                const double diff = es[i * m + j] - es[j * m + i];
                es[i * m + j] = diff;
                es[j * m + i] = -diff;
            }
        }
    }
    gdft_arena_free(mark);
}

void gdft_scf_dens_d(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ_cnt, const double *c,
                        const int64_t *occ_idx, const double *occ_wts, double *fac, double *dens) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (occ_cnt <= 0) {
        memset(dens, 0, (size_t)(n * n) * sizeof(double));
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        const double *ci = c + i * m;
        double *fi = fac + i * occ_cnt;
        for (int64_t k = 0; k < occ_cnt; k++) fi[k] = ci[occ_idx[k]] * occ_wts[k];
    }
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, 1.0, fac, occ_cnt, 0.0, dens, n);
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++) dens[j * n + i] = dens[i * n + j];
    }
}
