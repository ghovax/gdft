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
static const float _SCF_W1[192] = { 0.085964f, -0.328486f, 0.242449f, 2.018767f, -0.589236f, -0.013732f, -0.627627f, -0.396903f, -3.476079f, -0.061360f, 2.474886f, 0.724445f, -2.644106f, 1.895637f, -0.006886f, -0.164117f, -0.118757f, 0.783137f, 0.559239f, 1.610830f, 0.574281f, -0.073382f, 1.117919f, -0.208713f, -2.599776f, -0.005349f, 1.995837f, 0.315496f, -1.955225f, 1.184237f, 1.058643f, 0.166826f, -0.077925f, -3.460973f, 0.340812f, 0.368949f, 0.316803f, -0.031641f, -3.037392f, -0.000149f, -0.641010f, -0.018020f, 0.503199f, 0.127098f, -0.493494f, 0.893039f, 0.379533f, 0.038326f, 0.017140f, -0.059180f, 0.040105f, -0.000704f, -0.085396f, 2.846557f, -0.005214f, -0.038645f, 0.008384f, 3.938448f, -0.066426f, 0.258141f, -0.236525f, 0.107927f, 0.121232f, 0.092680f, 6.158669f, -6.381531f, -0.796708f, -0.015489f, 0.352642f, 0.867035f, -0.132825f, -0.082399f, 0.102259f, -0.088417f, 0.136949f, -0.273085f, -3.952129f, 0.654607f, -0.390250f, 0.327444f, 0.025364f, 0.206046f, 0.354278f, 0.004866f, -1.750545f, 0.006160f, -0.001451f, 0.032936f, -0.048901f, -0.013868f, 0.015321f, -1.539550f, 0.059880f, 0.249548f, -1.653622f, 0.001140f, -0.028017f, -0.391198f, -0.976086f, 0.195479f, 0.212017f, 0.603191f, -0.716212f, -0.700029f, -0.204900f, 0.013155f, 0.149154f, 0.104346f, 0.954756f, -0.734883f, -0.232630f, -0.187834f, 0.017725f, -0.098794f, 0.019559f, 0.016811f, -0.062020f, -0.020426f, 0.003522f, 0.023442f, 0.017485f, 0.019485f, -0.014633f, 0.054105f, -0.018776f, -0.030177f, 0.009025f, 0.004346f, -0.008866f, -0.068512f, -0.029076f, -0.013350f, 0.094986f, -0.005497f, -0.006804f, -0.123743f, 0.008524f, 0.025645f, -0.002678f, 0.160476f, 0.026501f, -0.084799f, 0.007048f, -0.001906f, -0.020363f, 0.279879f, -3.494953f, -0.031931f, 0.457253f, -0.066813f, 0.110147f, -3.506535f, 0.062709f, -0.025603f, -0.054887f, 0.229352f, 0.009799f, 0.637212f, 0.248081f, -0.014776f, -2.002467f, -0.122752f, 7.002439f, -0.535572f, -1.164002f, -5.368156f, 5.360383f, 3.090722f, -0.001849f, -6.176149f, -0.692637f, 0.086446f, 0.072461f, -0.352009f, -0.311523f, 3.223949f, 0.032875f, 0.129794f, -0.171639f, -0.014509f, -0.061444f, -0.020990f, 0.107026f, -0.072602f, -0.008058f, -0.011164f, 0.003883f, 0.017749f, -0.056122f, 0.040001f, -0.013415f, -2.679850f };
static const float _SCF_B1[16] = { -2.391878f, -0.675781f, 0.741967f, 0.364422f, 1.087666f, -0.159744f, -0.277973f, 1.454758f, -2.979884f, -0.310751f, 0.408379f, 0.794842f, -2.177548f, -0.101925f, 1.404873f, 0.167504f };
static const float _SCF_W2[256] = { 0.003089f, 1.251603f, -3.811993f, 0.036082f, -2.962375f, -2.563354f, 0.034683f, -2.256946f, 0.377041f, -5.221252f, -0.006515f, -2.977361f, -5.477640f, 0.714470f, -2.280429f, -2.363202f, -0.009878f, 0.045770f, 3.712460f, -0.389518f, 0.013799f, 0.034197f, -1.084843f, -0.452161f, 0.078372f, 1.712989f, -5.571477f, 0.000509f, 0.739017f, -0.011486f, 0.028454f, 0.004484f, 0.002613f, 0.017791f, 1.708510f, 2.547393f, 0.011515f, -0.005639f, 2.299453f, -0.148540f, -0.002548f, 0.014691f, -0.499191f, 0.049757f, 0.187700f, -0.058711f, -0.007781f, -0.057453f, -1.257233f, -0.092698f, -0.942446f, -0.271482f, -0.281003f, -3.419441f, -0.316917f, -0.682679f, 0.426599f, -0.063689f, -0.087111f, -5.116773f, -0.141292f, -0.620543f, -3.071004f, 0.373905f, 0.147893f, -0.081092f, -0.096808f, 0.891984f, -0.770780f, 0.010321f, 1.357251f, -4.547687f, 0.214554f, -0.327309f, 0.397474f, -0.086786f, 0.106952f, 0.013754f, 0.004356f, -0.012674f, -1.314126f, -0.003815f, 0.017314f, 0.015543f, -2.389579f, -1.351878f, 0.004768f, -0.014332f, 0.072668f, 0.020735f, -0.001830f, -4.219863f, -0.006091f, 0.128872f, -1.399298f, 0.194004f, 0.015891f, -0.028097f, -0.857597f, 2.555722f, -0.060218f, -0.023204f, 2.396839f, -0.345115f, -0.004110f, 0.470942f, -2.826271f, 0.030146f, 0.723054f, -0.008161f, -0.026634f, -0.006403f, 0.024196f, 0.015939f, -0.146386f, 3.356720f, 0.117086f, -0.003522f, 3.063821f, -0.121281f, -0.000727f, 0.181284f, 0.088904f, 0.006596f, -0.015335f, -0.007472f, -0.003301f, -0.002330f, -2.982614f, -0.011599f, 0.415221f, 1.431580f, -0.027177f, -0.006008f, 1.472539f, -0.172560f, -1.738666f, -0.384548f, -0.312439f, -1.828293f, -0.055569f, 0.012422f, 0.001984f, -0.002765f, -0.510078f, 0.004137f, 0.016683f, 0.003100f, -2.683659f, -3.101742f, 0.008185f, 0.015136f, -0.012072f, 0.010664f, -0.026133f, -3.888249f, 0.006978f, 0.105972f, -2.890778f, 0.095910f, -0.833842f, -0.169045f, -0.912141f, -0.293056f, -0.160257f, -3.306872f, -0.421998f, -0.593659f, -0.010279f, -0.104093f, -0.082486f, -5.868554f, -0.034515f, 0.893496f, -2.921120f, 0.045643f, 1.340922f, -0.207267f, -0.060249f, 0.122839f, -4.383354f, -0.064856f, 1.050140f, -3.777139f, 0.148216f, -0.457717f, 1.020140f, -0.271554f, 0.246772f, 0.121948f, -0.053445f, -0.001958f, -1.968581f, -0.016012f, -0.061638f, 0.564627f, 0.218077f, 0.078216f, 0.493908f, 0.177002f, -3.614653f, 0.199332f, 0.161354f, -1.115130f, 0.639917f, 0.001135f, 0.070458f, 0.009159f, -1.781872f, 0.345552f, -0.729816f, -0.136144f, -0.085795f, -0.089330f, -0.134271f, 0.286368f, 0.182327f, -0.153999f, -0.124457f, -1.368503f, -1.235462f, -0.111369f, -0.077805f, 0.119584f, -0.452787f, 0.434788f, -0.060566f, 0.683717f, -3.240794f, -0.041698f, 0.766646f, -3.653803f, 0.044058f, -0.148080f, 0.489546f, 0.754943f, 0.147317f, -0.117405f, -0.048657f, -0.000621f, -0.094847f, -6.812430f, -0.421922f, 0.195590f, -0.100991f, 0.015724f, -0.589170f, 0.143349f, -4.944418f, 1.125073f, -0.035867f, -0.010247f, 0.374681f, -6.066322f, 0.003708f, -5.264914f };
static const float _SCF_B2[16] = { 0.001575f, -0.196151f, -0.453944f, -0.038446f, 0.648301f, 0.674435f, 0.000612f, 0.783928f, 0.029893f, 0.520456f, 0.072472f, -0.300484f, -1.353954f, 0.099330f, 0.550239f, 0.076038f };
static const float _SCF_W3[64] = { 0.019747f, 1.289179f, 0.801541f, 0.000000f, 4.058257f, 1.985651f, 7.151813f, -0.510344f, 0.174518f, -0.005429f, -5.295743f, -1.600481f, -0.011328f, -0.112237f, 0.243610f, -8.028187f, -0.412503f, -0.063559f, -1.506656f, 0.592510f, -12.000000f, -11.602102f, -4.960350f, -0.241090f, 0.008636f, 0.131840f, -0.319690f, -9.563798f, -0.127252f, 0.141825f, -3.399403f, 1.004803f, 0.329532f, 4.857367f, -0.552595f, 0.000000f, 0.069093f, 0.088961f, -2.185718f, -1.033301f, -0.029860f, -0.175146f, 1.006624f, -3.946071f, -0.477935f, 6.516799f, 0.288233f, 0.000000f, -0.354274f, -0.129383f, -4.273788f, 0.000000f, 7.366117f, 11.564337f, 2.429330f, 1.324844f, 6.492820f, 7.577273f, 6.919616f, 0.000000f, 5.887749f, -0.051897f, -1.465539f, -0.503026f };
static const float _SCF_B3[4] = { -0.930074f, -1.179866f, 0.802785f, 1.304406f };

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
