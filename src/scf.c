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
static const float _SCF_W1[192] = { 1.251080f, -0.371622f, -0.149992f, 1.969962f, -4.823322f, -2.514700f, -0.791163f, -1.245929f, -1.171543f, -0.128051f, -0.423390f, 0.543578f, -0.319205f, 0.073718f, -0.690158f, -0.813788f, 0.829829f, -0.728732f, 0.381939f, 1.309626f, -2.144789f, -1.997282f, 1.184696f, -0.603906f, -1.054137f, -0.051960f, 0.549408f, 0.107019f, -0.051415f, -0.298020f, 0.657890f, -0.168921f, 0.213706f, -0.364791f, 0.062968f, 0.411329f, -0.501952f, -0.253350f, -3.347970f, -0.339188f, -0.292949f, -0.000612f, -5.159046f, 0.232841f, -0.054130f, -0.332238f, 0.194365f, 0.296028f, 0.925722f, 1.877853f, -0.011667f, -0.092632f, 0.062285f, 0.027475f, -0.034313f, 0.022221f, -1.395649f, 5.130903f, 0.009298f, -0.016283f, -4.133564f, -0.186802f, -0.019785f, 0.028689f, 5.594951f, 3.946318f, -0.114261f, 0.040915f, 0.103620f, -0.555020f, -3.196453f, -6.079118f, -1.036195f, -0.130486f, -0.065120f, -0.247294f, 0.053736f, 7.435785f, -0.112094f, -0.510963f, 0.018278f, 0.103829f, 0.016962f, -0.010505f, 0.023527f, 0.307066f, 0.010716f, 0.729597f, 0.306155f, 0.018279f, -0.003711f, -1.213307f, 0.003055f, 0.095153f, -1.357528f, 0.018614f, 0.658427f, 0.669918f, -0.237716f, -0.235802f, -0.276848f, 0.238708f, 0.031350f, 0.474163f, -0.176490f, 0.598530f, -0.317164f, 0.353361f, -0.157982f, -0.360087f, 0.046355f, 0.759221f, -0.015674f, 0.047488f, 0.002365f, -0.022083f, 0.003060f, 0.027193f, -0.000213f, 0.017136f, 0.024080f, -0.006500f, 0.027605f, 0.038677f, -0.025036f, 0.018162f, 0.018099f, 0.047488f, 0.021134f, -0.003466f, -0.050374f, 0.227500f, 0.090083f, 0.043322f, -0.025960f, -0.205396f, -0.027026f, 0.018434f, 0.024476f, 0.201335f, -0.084982f, -0.307098f, 0.085156f, 0.132040f, -0.005204f, -0.205332f, -2.515356f, -0.006739f, 0.080985f, 0.079631f, 0.150814f, 0.032458f, 0.049886f, 0.021214f, 0.069396f, 0.481730f, -0.015887f, 0.022363f, -0.021443f, -6.190413f, -3.782244f, -4.801372f, 7.406167f, -0.349382f, 0.001277f, -1.375793f, 6.828724f, 3.879743f, 0.213135f, -6.056893f, -1.480767f, -0.218504f, -0.040108f, -2.962901f, 0.030782f, -0.021471f, -0.026932f, 0.436458f, -0.032138f, 0.239017f, -0.021728f, -0.020862f, -0.019037f, -0.040943f, 0.000204f, -0.017426f, 0.020016f, 0.090915f, -0.100229f, 0.310070f, 0.044919f, -0.052152f };
static const float _SCF_B1[16] = { 0.247050f, -2.153871f, 1.121853f, 0.080697f, -3.374268f, -3.382322f, -0.472033f, -1.471792f, -0.902986f, -0.495779f, -0.480457f, 0.523899f, 0.456532f, -2.675903f, 0.370518f, 2.207369f };
static const float _SCF_W2[256] = { -0.057326f, 0.393590f, -0.033097f, -0.011328f, -0.076368f, -0.170629f, -0.016165f, -0.131649f, 0.215218f, -0.256983f, -2.110126f, -0.895594f, -1.370735f, -0.229336f, -1.474902f, -0.312501f, -0.076488f, 0.704700f, 0.016699f, -0.011011f, -0.917146f, -0.190977f, -0.025670f, -0.303777f, 0.138789f, -0.045764f, -3.647574f, -2.653868f, -1.094914f, -0.004196f, -0.486363f, 0.086260f, -0.116914f, 0.049856f, 3.134353f, 2.417998f, -1.353355f, -0.005886f, 1.640229f, -1.391131f, -0.168700f, 0.104895f, -0.044971f, 0.010791f, 0.206850f, 0.033086f, 0.000548f, -0.182779f, -0.639853f, -0.308580f, -0.157069f, -0.029804f, -2.241731f, -0.585010f, -0.210153f, 0.274790f, 1.705454f, -0.115380f, -1.363387f, -1.299338f, 0.278224f, 2.063101f, -2.195302f, -1.504786f, -0.055594f, -0.160590f, 0.068646f, 0.139896f, 0.039527f, -0.154619f, 0.452699f, -0.074775f, 0.006310f, 0.169754f, 0.121024f, -3.690136f, -0.042010f, -0.005927f, 0.076728f, 0.109865f, -1.143258f, 0.130991f, 2.675451f, 2.021117f, -0.546084f, -0.027900f, 3.169009f, -0.304522f, 0.179041f, -0.239872f, -0.150740f, -4.534062f, 0.948885f, -0.079934f, -0.036622f, 0.018821f, -1.045619f, 0.041513f, 3.210443f, 3.699906f, -2.383055f, 0.010187f, 0.666766f, -2.978372f, -0.009373f, 1.512565f, -0.009403f, 0.012730f, 0.484581f, -0.013624f, -0.016407f, -0.040248f, -4.256809f, 0.116026f, -0.225638f, 0.010529f, -0.514208f, 0.464266f, -0.060210f, -0.031090f, -0.002699f, 2.539462f, 0.045824f, 0.002632f, 0.704336f, -0.029012f, -0.031482f, -0.084325f, -0.162360f, -0.280308f, 0.296699f, -0.029542f, 0.212084f, 0.187530f, 0.048154f, -0.249161f, -0.134749f, 0.109133f, 0.481240f, -0.383336f, -0.061803f, 0.069782f, 0.355772f, 0.061481f, 0.022165f, -0.212257f, 0.003668f, -0.000613f, -2.341604f, 0.029310f, 0.006388f, 0.095680f, 0.073395f, 0.028242f, -5.045919f, -1.498154f, 0.025395f, 0.128641f, -4.086702f, 0.048351f, -0.698935f, 0.066219f, 2.157227f, 1.878396f, -0.631287f, 0.001304f, 1.423537f, -2.101159f, 0.098904f, -0.317158f, -0.003541f, 0.012169f, 0.527343f, 0.021391f, 0.025307f, -0.020695f, 0.541636f, 0.988439f, -0.010665f, -0.001173f, 0.150436f, -1.414490f, -0.408393f, 0.342793f, -0.315707f, 0.104549f, -0.055830f, 0.281260f, 0.195316f, 0.199307f, -0.090066f, -0.209977f, 0.034690f, -0.805830f, -0.102943f, -0.002506f, -0.083077f, 0.007540f, 0.003757f, -0.390886f, -1.326521f, -0.020543f, -0.110397f, 0.074864f, 0.064488f, 0.150600f, -0.092206f, -2.821425f, 0.167917f, 0.774012f, 0.057530f, 0.003870f, -0.531396f, -0.464797f, 0.000914f, -0.604583f, -0.743581f, -1.923371f, -1.760286f, -0.475661f, -2.766659f, 1.242058f, -0.682835f, -1.956083f, 0.628654f, -0.489277f, -0.054374f, -0.095490f, -0.065283f, -3.959810f, -0.804160f, -0.113497f, 0.168753f, 0.120539f, -0.054429f, 0.694250f, 0.167629f, 0.201650f, 0.019407f, 0.046742f, 0.013063f, 0.096363f, 1.149427f, 0.641227f, -1.422000f, 0.038979f, 3.424397f, -0.656064f, -0.116795f, -0.044302f, 0.052990f, 0.005706f, -0.021635f, 0.042630f, 0.030934f, 0.082144f };
static const float _SCF_B2[16] = { 0.354337f, -0.346354f, 0.035438f, 0.010287f, 0.798392f, 1.011925f, 0.016992f, 0.653825f, 0.741020f, -0.585737f, 0.649376f, 0.063776f, -0.976270f, -0.877860f, 0.484267f, 0.854683f };
static const float _SCF_W3[64] = { -0.012648f, -0.064926f, 1.817910f, 0.588543f, 0.596794f, 0.488182f, 0.431019f, -0.078331f, 0.170313f, 0.224962f, -0.420417f, -0.167212f, -0.199995f, -0.251113f, 0.298890f, -8.688560f, -1.730035f, -1.325323f, 1.038318f, 0.346150f, 0.064583f, -0.492040f, -3.782385f, 0.742146f, -0.036415f, -0.056424f, 0.123479f, -12.000000f, 0.670080f, 0.569899f, 2.780816f, -0.300292f, 0.678790f, 0.552363f, -0.660504f, 0.477029f, -0.145139f, -0.046604f, -7.085948f, 0.121590f, -2.475864f, -0.666821f, 2.320574f, -0.621890f, -0.663134f, 3.456951f, 1.570451f, -0.670461f, 0.394565f, 0.260843f, -6.068809f, 0.000000f, 1.454726f, 1.058219f, 1.035921f, 0.062578f, -1.651235f, -2.241832f, -2.440243f, 0.942813f, 1.635251f, 0.966079f, 0.104550f, -0.597201f };
static const float _SCF_B3[4] = { -0.503791f, 0.078977f, 0.242673f, 0.908477f };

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
