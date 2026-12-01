#include "../include/gdft/gdft_trc.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_contract.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>

void gdft_ssyrk(int upper, int trans, int64_t n, int64_t k, float alpha,
    const float *a, int64_t lda, float beta, float *c, int64_t ldc);

/* DF exchange K = sum_P (B_P C)(B_P C)^T; each thread writes a private slice reduced after. */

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
int gdft_df_ex_f(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const float *facs,
    const float *c, int64_t chunk, int nthreads, double *ex) {
    if (n <= 0 || o <= 0 || naux <= 0) {
        if (n > 0)
            memset(ex, 0, (size_t)(n * n) * sizeof(double));
        return 0;
    }
    GDFT_SPAN_FN("scf");
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    double *parts = gdft_scr(3, (size_t)nthreads * (size_t)(n * n) * sizeof(double));
    if (!parts)
        return 1;
    memset(parts, 0, (size_t)nthreads * (size_t)(n * n) * sizeof(double));
    int64_t eff_chunk = chunk;
    while (eff_chunk > 8 && (2 * (size_t)n * (size_t)eff_chunk * (size_t)o * sizeof(float) > (256u << 10) || (nthreads > 1 && (naux + eff_chunk - 1) / eff_chunk < 2 * nthreads)))
        eff_chunk >>= 1;
#ifdef __EMSCRIPTEN__
    /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
    int *const failp = &failed;
#pragma omp parallel num_threads(nthreads)
#else
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
#endif
    {
#ifdef __EMSCRIPTEN__
        int failed = 0;
#else
#endif
        GDFT_SPAN_WORK("scf");
        float *half = gdft_scr(0, (size_t)(n * eff_chunk * o) * sizeof(float));
        float *part = gdft_scr(1, (size_t)(n * n) * sizeof(float));
        float *flat = gdft_scr(2, (size_t)(n * eff_chunk * o) * sizeof(float));
        double *mine = parts + (size_t)thr_idx() * (size_t)(n * n);
        failed = !half || !part || !flat;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (failed)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o, n, 1.0f, facs + start * n * n, n, c, o, 0.0f, flat, o);
            const int64_t nbo = nb * o;
            for (int64_t p = 0; p < nb; p++) {
                const float *restrict fbase = flat + p * n * o;
                float *restrict hbase = half + p * o;
                for (int64_t mu = 0; mu < n; mu++) {
                    const float *restrict src = fbase + mu * o;
                    float *restrict dst = hbase + mu * nbo;
#pragma omp simd
                    for (int64_t i = 0; i < o; i++)
                        dst[i] = src[i];
                }
            }
            blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nbo, 1.0f, half, nbo, 0.0f, part, n);
            for (int64_t i = 0; i < n; i++) {
                double *restrict mi = mine + i * n;
                const float *restrict pi = part + i * n;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++)
                    mi[j] += (double)pi[j];
            }
        }
#ifdef __EMSCRIPTEN__
#pragma omp atomic
        *failp |= failed;
    }
#else
    }
#endif
    if (!failed)
        reduce(ex, parts, (int64_t)(n * n), nthreads);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++)
            ex[j * n + i] = ex[i * n + j];
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* In-place X <- R^T X for upper-triangular R (column-blocked OpenMP). */

enum { ROWS = 128,
    COLS = 384 };

/* r (n, n) upper triangular, x (n, m) overwritten. */
int gdft_tri_tmul(const gdft_blas *blas, int64_t n, int64_t m, const double *r, int nthreads,
    double *x) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
#ifdef __EMSCRIPTEN__
    /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
    int *const failp = &failed;
#pragma omp parallel num_threads(nthreads)
#else
#pragma omp parallel num_threads(nthreads) reduction(| : failed)
#endif
    {
#ifdef __EMSCRIPTEN__
        int failed = 0;
#else
#endif
        GDFT_SPAN_WORK("scf");
        double *part = gdft_scr(0, (size_t)ROWS * COLS * sizeof(double));
        failed = !part;
#pragma omp for schedule(dynamic, 1)
        for (int64_t h0 = 0; h0 < m; h0 += COLS) {
            if (failed)
                continue;
            const int64_t wid = m - h0 < COLS ? m - h0 : COLS;
            for (int64_t blk = (n - 1) / ROWS; blk >= 0; blk--) {
                const int64_t start = blk * ROWS, rows = n - start < ROWS ? n - start : ROWS;
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, rows, wid, start + rows, 1.0, r + start, n, x + h0, m, 0.0,
                    part, wid);
                for (int64_t i = 0; i < rows; i++)
                    memcpy(x + (start + i) * m + h0, part + i * wid, (size_t)wid * sizeof(double));
            }
        }
#ifdef __EMSCRIPTEN__
#pragma omp atomic
        *failp |= failed;
    }
#else
    }
#endif
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* Consolidated C kernels for SCF DIIS, solver linear algebra, and seminumerical COSX exchange. */

/* Pulay step cap & oscillation window; mirrored in src/drv/scf.c. */
static const double _SCF_DIIS_CMAX = 4.0;

/* SOSC-to-EDIIS acceptance gate: two non-improving diversions latch veto on. */
int gdft_sosc_accept(int sosc, int last_sosc, double e_tot, double base, int fails) {
    if (!sosc || fails >= 2)
        return 0;
    if (last_sosc && e_tot > base)
        return 0;
    return 1;
}

static int pulay_solve(const gdft_blas *blas, int64_t cnt, double *ovlp, double *coeff) {
    const int64_t n = cnt + 1;
    const gdft_mark mark = gdft_arena_mark();
    double *system = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *vals = gdft_take((size_t)n * sizeof(double));
    double scl = 0.0;
    for (int64_t i = 0; i < cnt; i++) {
        for (int64_t j = 0; j < cnt; j++) {
            const double val = fabs(ovlp[i * cnt + j]);
            if (val > scl)
                scl = val;
        }
    }
    if (!(scl > 0.0))
        scl = 1.0;
    for (int64_t i = 0; i < cnt; i++) {
        for (int64_t j = 0; j < cnt; j++)
            system[i * n + j] = ovlp[i * cnt + j] / scl;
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
        if (av > max)
            max = av;
    }
    memset(coeff, 0, (size_t)cnt * sizeof(double));
    for (int64_t k = 0; k < n; k++) {
        if (fabs(vals[k]) <= 1.0e-12 * max)
            continue;
        const double proj = -system[k * n + cnt] / vals[k];
        for (int64_t i = 0; i < cnt; i++)
            coeff[i] += proj * system[k * n + i];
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
            for (int64_t k = 0; k < err_len; k++)
                sum += (double)ei[k] * (double)ej[k];
            ovlp[i * cnt + j] = ovlp[j * cnt + i] = sum;
        }
    }
    const int info = pulay_solve(blas, cnt, ovlp, coeff);
    if (info != 0) {
        gdft_arena_free(mark);
        return info;
    }
    double cmax = 0.0;
    for (int64_t i = 0; i < cnt; i++) {
        const double av = fabs(coeff[i]);
        if (av > cmax)
            cmax = av;
    }
    const double cap_w = cmax > _SCF_DIIS_CMAX ? 1.0 - _SCF_DIIS_CMAX / cmax : 0.0;
    memset(out, 0, (size_t)vec_len * sizeof(float));
    for (int64_t i = 0; i < cnt; i++) {
        const float w = (float)coeff[i];
        const float *restrict vi = vecs[i];
        for (int64_t k = 0; k < vec_len; k++)
            out[k] += w * vi[k];
    }
    if (cap_w > 0.0) {
        const float *vl = vecs[cnt - 1];
        for (int64_t k = 0; k < vec_len; k++)
            out[k] += (float)(cap_w * ((double)vl[k] - (double)out[k]));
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
    double cmax = 0.0;
    for (int64_t i = 0; i < cnt; i++) {
        const double av = fabs(coeff[i]);
        if (av > cmax)
            cmax = av;
    }
    const double cap_w = cmax > _SCF_DIIS_CMAX ? 1.0 - _SCF_DIIS_CMAX / cmax : 0.0;
    memset(out, 0, (size_t)vec_len * sizeof(double));
    for (int64_t i = 0; i < cnt; i++) {
        const double w = coeff[i];
        const double *restrict vi = vecs[i];
        for (int64_t k = 0; k < vec_len; k++)
            out[k] += w * vi[k];
    }
    if (cap_w > 0.0) {
        const double *vl = vecs[cnt - 1];
        for (int64_t k = 0; k < vec_len; k++)
            out[k] += cap_w * (vl[k] - out[k]);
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
    for (int64_t i = 0; i < n * n; i++)
        a[i] = (double)ovlp[i];
    if (gdft_eigh(blas, n, a, w) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    int64_t m = 0;
    const double tol_d = (double)tol;
    for (int64_t k = 0; k < n; k++) {
        if (w[k] > tol_d)
            m++;
    }
    int64_t col = 0;
    for (int64_t k = 0; k < n; k++) {
        if (!(w[k] > tol_d))
            continue;
        const double inv_sqrt = 1.0 / sqrt(w[k]);
        const double *vec = a + k * n;
        for (int64_t j = 0; j < n; j++)
            out[j * m + col] = (float)(vec[j] * inv_sqrt);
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
        if (w[k] > tol)
            m++;
    }
    /* the eigenvalues ascend */
    if (edge)
        edge[0] = m ? w[n - m] : 0.0, edge[1] = m < n ? w[n - m - 1] : -1.0;
    int64_t col = 0;
    for (int64_t k = 0; k < n; k++) {
        if (!(w[k] > tol))
            continue;
        const double inv_sqrt = 1.0 / sqrt(w[k]);
        const double *vec = a + k * n;
        for (int64_t j = 0; j < n; j++)
            out[j * m + col] = vec[j] * inv_sqrt;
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
        for (int64_t k = 0; k < occ_cnt; k++)
            fi[k] = ci[occ_idx[k]] * occ_wts[k];
    }
#ifndef __APPLE__
    (void)blas;
    gdft_ssyrk(0, 0, n, occ_cnt, 1.0f, fac, occ_cnt, 0.0f, dens, n);
#else
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, 1.0f, fac, occ_cnt, 0.0f, dens, n);
#endif
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++)
            dens[j * n + i] = dens[i * n + j];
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
        for (int64_t k = 0; k < n * n; k++)
            os[k] = fs[k] + sh * (ovlp[k] - sds[k] * inv_occ);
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

    for (int64_t i = 0; i < n; i++)
        memcpy(co + i * occ, c + i * m, (size_t)occ * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, occ, n, 1.0f, ovlp, n, co, occ, 0.0f, tmp, occ);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, occ, occ, n, 1.0f, co, occ, tmp, occ, 0.0f, metric, occ);
    for (int64_t i = 0; i < occ * occ; i++)
        metric_d[i] = (double)metric[i];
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
        if (occ < m)
            memcpy(out + i * m + occ, c + i * m + occ, (size_t)(m - occ) * sizeof(float));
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

    for (int64_t k = 0; k < m * m; k++)
        eff_mo[k] = 0.5f * (fa_mo[k] + fb_mo[k]);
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

#ifdef __EMSCRIPTEN__
#define GDFT_MAX_TEAM 256
#else
#endif
float gdft_scf_max_f(int64_t cnt, const float *a) {
#ifdef __EMSCRIPTEN__
    float best = 0.0f, part[GDFT_MAX_TEAM] = { 0.0f };
#pragma omp parallel if (cnt > 4096) num_threads(omp_get_max_threads() < GDFT_MAX_TEAM ? omp_get_max_threads() : GDFT_MAX_TEAM)
#else
    float best = 0.0f;
#pragma omp parallel if (cnt > 4096)
#endif
    {
        GDFT_SPAN_WORK("scf");
#ifdef __EMSCRIPTEN__
        /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
        float mine = 0.0f;
#pragma omp for nowait
#else
#pragma omp for reduction(max : best) nowait
#endif
        for (int64_t i = 0; i < cnt; i++) {
            const float v = fabsf(a[i]);
#ifdef __EMSCRIPTEN__
            if (v > mine)
                mine = v;
#else
            if (v > best)
                best = v;
#endif
        }
#ifdef __EMSCRIPTEN__
        /* each worker's maximum in a slot of its own: LLVM also crashes generating a critical section */
        part[omp_get_thread_num() % GDFT_MAX_TEAM] = mine;
#else
#endif
    }
#ifdef __EMSCRIPTEN__
    for (int k = 0; k < GDFT_MAX_TEAM; k++)
        if (part[k] > best)
            best = part[k];
#else
#endif
    return best;
}

double gdft_scf_tr_f(int64_t cnt, const float *a, const float *b) {
    double sum = 0.0;
#pragma omp parallel if (cnt > 4096)
    {
        GDFT_SPAN_WORK("scf");
#ifdef __EMSCRIPTEN__
        /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
        double mine = 0.0;
#pragma omp for nowait
        for (int64_t i = 0; i < cnt; i++)
            mine += (double)a[i] * (double)b[i];
#pragma omp atomic
        sum += mine;
#else
#pragma omp for reduction(+ : sum) nowait
        for (int64_t i = 0; i < cnt; i++)
            sum += (double)a[i] * (double)b[i];
#endif
    }
    return sum;
}

void gdft_scf_sspin_f(int64_t nspin, int64_t nn, const float *a, float *out) {
    GDFT_SPAN_FN("scf");
    if (nspin <= 0)
        return;
    memcpy(out, a, (size_t)nn * sizeof(float));
    for (int64_t s = 1; s < nspin; s++) {
        const float *as = a + s * nn;
        for (int64_t k = 0; k < nn; k++)
            out[k] += as[k];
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
            for (int64_t a = 0; a < act; a++)
                sub_i[a] = di[idx[a]];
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
            for (int64_t p = 0; p < npts; p++)
                wi[p] = pi[p] * wts[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, npts, 1.0f, df_bas, npts, wtd,
            npts, 1.0f, out_s, n);

        for (int64_t i = 0; i < n; i++) {
            const float *fi = df + i * npts;
            float *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++)
                wi[p] = fi[p] * wts[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, act, n, npts, 1.0f, vals, npts, wtd,
            npts, 0.0f, tmp_an, n);
        for (int64_t a = 0; a < act; a++) {
            float *dst = out_s + idx[a] * n;
            const float *src = tmp_an + a * n;
            for (int64_t j = 0; j < n; j++)
                dst[j] += src[j];
        }
    }
    gdft_arena_free(mark);
}

void gdft_cosx_sym(int64_t nspin, int64_t n, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    for (int64_t s = 0; s < nspin; s++)
        gdft_symz(n, out + s * n * n, 0.25f, 1.0f, 0, out + s * n * n, 1);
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
                if (av > fmax)
                    fmax = av;
            }
        }
        const int64_t sh = fn_shs[f];
        if (fmax > max[sh])
            max[sh] = fmax;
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
        for (int64_t k = 0; k < occ_cnt; k++)
            fi[k] = ci[occ_idx[k]] * occ_wts[k];
    }
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, 1.0, fac, occ_cnt, 0.0, dens, n);
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++)
            dens[j * n + i] = dens[i * n + j];
    }
}

/* Embedded float32 MLP convergence controller (12->16->16->4, WSP-LP trained). */
static const float _SCF_W1[192] = { 1.841452f, -3.379534f, -0.022175f, 1.825021f, -0.528292f, -0.079054f, -0.296526f, -0.207924f, -1.537848f, -0.108093f, 2.009422f, -0.116276f, -1.747576f, 0.190072f, -0.416157f, -0.080950f, 1.057823f, -2.722867f, 0.150712f, 1.210864f, 0.538473f, -0.004987f, 0.208110f, -0.159210f, -1.374098f, 0.107601f, 1.313473f, -0.467020f, -1.257245f, -0.212293f, 0.895327f, 0.070752f, 0.653877f, -0.744695f, 0.031761f, 0.463806f, 0.145326f, -0.005395f, 0.039908f, -0.025332f, -0.269130f, 0.019832f, 0.352834f, -0.023933f, -0.282940f, -0.055266f, 0.186469f, 0.029260f, 0.930126f, 0.584979f, 0.010080f, -0.082437f, 0.069402f, 3.872971f, 0.033293f, -0.006027f, -0.516511f, 4.732906f, -0.012978f, 0.040982f, -0.072284f, -0.035361f, -0.120029f, 0.021979f, 0.020202f, 1.511993f, -0.198713f, -0.138500f, -0.110418f, 0.984059f, -0.175959f, -0.070504f, -5.214988f, -0.141528f, 0.006451f, -1.156957f, -4.537241f, 5.611190f, 0.166777f, -0.036265f, -0.034821f, -0.115634f, -0.008992f, 0.008534f, -1.826386f, 0.001749f, -0.050937f, -0.378825f, 0.414460f, -0.004893f, -0.015753f, -0.245090f, 0.114387f, 0.010643f, -1.026561f, -1.569746f, 0.632681f, 0.016054f, -0.029759f, 0.783703f, -0.089218f, -0.009959f, -0.092443f, -0.540315f, -0.146993f, 0.081115f, -1.049810f, 1.447029f, 0.038058f, -0.025241f, 0.563663f, -0.054682f, 0.053145f, -0.097102f, 0.036250f, 0.033110f, -0.005971f, 0.026694f, -0.044541f, 1.301111f, -0.047892f, 0.032932f, 0.913979f, 1.513296f, 0.972810f, 0.016313f, 0.497981f, 0.024971f, 0.075021f, -0.026935f, 0.108445f, 0.010468f, 0.050660f, 0.040231f, -0.062097f, -0.029342f, -0.032423f, -0.009768f, -0.031486f, 0.221621f, 0.154901f, -0.003611f, -0.227012f, 0.029871f, -0.013317f, 0.107574f, -0.022944f, -0.043556f, 0.016633f, -0.030298f, -0.016057f, -0.011306f, -0.127680f, 0.027705f, 0.010589f, -0.006679f, 0.031453f, 0.018568f, -0.190893f, 0.024959f, 0.124972f, -0.237150f, 5.521504f, 0.086606f, -0.128492f, -5.203436f, -0.001684f, 0.634023f, 0.309740f, -6.126670f, -0.465772f, 4.976794f, 1.658110f, -1.827170f, 0.627017f, -0.066574f, -0.025376f, -0.016022f, -2.997900f, 0.035945f, -0.001468f, -0.012948f, -2.901406f, -0.022576f, 0.072538f, 0.007309f, 0.089251f, 0.017117f, -0.010431f, 0.046926f, -1.100791f, -0.002147f };
static const float _SCF_B1[16] = { -0.179934f, -2.901186f, 0.521078f, -0.307675f, 0.498389f, -0.344754f, 0.517002f, 0.581248f, -1.354663f, -0.356968f, 0.327440f, -2.598401f, -1.318979f, -2.211368f, 0.277953f, 0.324393f };
static const float _SCF_W2[256] = { 0.003888f, 0.239362f, -0.000305f, -0.114399f, -0.190116f, -0.884371f, 0.001257f, -0.106739f, -0.157054f, -0.080435f, -0.073005f, -0.363224f, -1.401176f, 0.018892f, -1.417798f, 0.228818f, 0.013300f, -2.553627f, 1.953660f, -0.061319f, 0.016800f, -0.071707f, 1.402128f, -0.007487f, -0.045950f, -0.048769f, -0.083943f, -3.868382f, -0.093217f, 0.055150f, 0.102250f, 0.004809f, -5.052673f, 0.122523f, 1.949937f, 3.917098f, -0.069821f, -0.012714f, 1.576203f, -5.346566f, 0.022273f, 1.654118f, -5.019689f, -0.049317f, 0.004069f, -3.068477f, 0.004565f, -4.965587f, -0.017547f, 0.118451f, -0.094561f, -1.088684f, -0.063837f, -2.816155f, -0.100548f, 0.397963f, -0.205166f, -0.812135f, -0.074545f, -0.236860f, -3.916220f, -0.214032f, -1.354498f, -0.153185f, 0.233976f, 0.266918f, 1.733781f, -0.119587f, -0.695270f, -1.756060f, 1.450383f, 0.259264f, -2.787782f, -0.106971f, 0.044433f, 0.473959f, 0.076572f, -0.297228f, 0.154941f, 0.004676f, -0.010435f, -0.003772f, -0.002746f, 0.034791f, -2.220436f, -1.272080f, -0.001952f, 0.001809f, 0.011362f, -0.009917f, -2.288970f, -1.813717f, -3.252039f, 0.142215f, -2.052838f, 0.083552f, -5.230101f, -1.947821f, 3.009422f, 3.050545f, -0.367222f, 0.397569f, 2.501591f, -5.798008f, 4.905679f, 4.670819f, -6.015152f, -0.697201f, 0.374427f, -1.548634f, 1.425353f, -3.881609f, -0.105379f, 0.064843f, 3.856814f, -0.069311f, -0.000849f, 0.028178f, 3.114001f, 0.004933f, -0.137031f, 0.001376f, 0.034284f, 0.223450f, 0.043190f, 0.039549f, 0.004796f, 0.001093f, -1.618345f, -3.294285f, -0.072339f, 0.236553f, 0.293298f, 0.184741f, -0.092988f, 0.001376f, 0.088448f, -0.216500f, 0.203048f, -2.871167f, 0.129429f, 0.230867f, 0.262841f, 0.005790f, -0.010149f, 0.014976f, -0.000537f, -0.003238f, -3.737207f, -1.384697f, -0.000613f, 0.002381f, 0.016867f, 0.028124f, -4.175118f, -1.677861f, -2.901682f, 0.128803f, -3.804461f, 0.092148f, 0.245708f, -0.499468f, 2.037480f, -1.064885f, -0.083430f, 0.096659f, 1.479525f, 0.085174f, -1.293773f, -0.013221f, -0.445484f, -0.250725f, 0.097897f, -0.011574f, -0.097001f, 0.004300f, -0.036847f, 0.131320f, 0.992467f, 1.350121f, -0.006401f, 0.034394f, 1.101908f, -1.317531f, 0.171831f, 0.896217f, -0.239908f, 0.023375f, 0.024005f, -0.302289f, -0.021969f, -0.106638f, -0.950851f, -0.420410f, 2.308675f, -0.036921f, 0.011108f, 0.052573f, 2.003918f, 0.005615f, 0.154715f, 0.136973f, 0.084582f, 0.094159f, 0.086540f, 0.024231f, 0.156838f, 0.002291f, 0.862772f, -0.587777f, -0.044226f, -1.938249f, -3.162716f, -2.539836f, -0.046499f, 1.036613f, -1.772780f, -0.617617f, -3.418604f, -4.607156f, -3.389388f, 0.103822f, -3.670361f, 0.638062f, -0.332756f, -0.245971f, 0.219401f, 0.029967f, -0.615268f, -0.467380f, -0.023781f, -1.166959f, -1.303617f, 0.354185f, -0.308865f, -0.386774f, -0.101628f, 1.264869f, -0.146340f, -0.014484f, 0.221739f, 0.270539f, 3.744427f, -0.162077f, -1.540334f, -4.199223f, 3.039335f, 0.349433f, -5.262423f, -0.130468f, 0.069389f, 0.488983f, 0.043532f, -0.311363f, 0.183767f, -0.003908f };
static const float _SCF_B2[16] = { 0.200087f, 0.874663f, -0.003080f, 0.083875f, 0.590865f, 0.554703f, -0.000131f, -0.002005f, 0.417333f, 0.020786f, 0.662564f, 0.181880f, 0.470602f, 0.157092f, -0.161696f, -0.012839f };
static const float _SCF_W3[64] = { -1.569157f, 0.575999f, 3.787244f, -1.399754f, 1.210539f, 1.395169f, 1.262085f, 0.486240f, 0.349891f, -0.265690f, 0.945517f, -5.325881f, 0.421358f, 0.467214f, -7.225955f, -0.325398f, -0.193930f, -3.764152f, -2.338003f, -1.903307f, -3.003617f, -6.369301f, 0.950361f, -0.042161f, -0.433823f, 0.339549f, -1.149291f, -12.000000f, 1.376499f, 0.140572f, 7.516935f, 2.049544f, -0.298213f, -0.348834f, -5.971073f, 0.248827f, -0.994904f, -1.174687f, -3.190939f, -4.064852f, -5.036519f, -3.244614f, 2.248001f, 2.438117f, -1.021583f, 2.026814f, -0.683959f, -0.333920f, -3.904072f, 1.164485f, -0.924638f, -0.828894f, 1.607878f, 1.109348f, -0.651631f, 1.010185f, -7.754109f, -4.443908f, 0.536963f, 0.000000f, 12.000000f, 6.950754f, 0.880498f, -1.165148f };
static const float _SCF_B3[4] = { 0.205782f, 0.604583f, -1.091236f, 0.687412f };

void gdft_scf_ctrl_f(const float *feat, float *out) {
    float h1[16], h2[16];
    for (int j = 0; j < 16; j++) {
        float s = _SCF_B1[j];
        for (int i = 0; i < 12; i++)
            s += feat[i] * _SCF_W1[i * 16 + j];
        h1[j] = s > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < 16; j++) {
        float s = _SCF_B2[j];
        for (int i = 0; i < 16; i++)
            s += h1[i] * _SCF_W2[i * 16 + j];
        h2[j] = s > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < 4; j++) {
        float s = _SCF_B3[j];
        for (int i = 0; i < 16; i++)
            s += h2[i] * _SCF_W3[i * 4 + j];
        if (s > 20.0f)
            s = 20.0f;
        else if (s < -20.0f)
            s = -20.0f;
        out[j] = 1.0f / (1.0f + expf(-s));
    }
}
