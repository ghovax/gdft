#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef GDFT_TID_DEFINED
#define GDFT_TID_DEFINED
static inline int gdft_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
#endif

/* Per-fitting-function MO projections and back-expansions for the density-fitted exchange gradient: parallel over the
 * fitting index with single-threaded GEMMs and no intermediate transposes. */

/* out[P] = C^T B_P C, factors (naux, n, n), C (n, o), out (naux, o, o). */
int gdft_proj_occ(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const float *facs,
    const float *c, int nthreads, float *out) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? (int)nthreads : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("geom");
        float *half = gdft_scr(0, (size_t)(n * o) * sizeof(float));
        loc_fail = !half;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (loc_fail)
                continue;
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0f, facs + p * n * n, n, c, o, 0.0f, half, o);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0f, c, o, half, o, 0.0f, out + p * o * o, o);
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* weights[Q] += scale C d_Q C^T, d (naux, o, o), weights (naux, n, n). */
int gdft_expand_occ(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const float *d, const float *c,
    float scl, int nthreads, float *wts) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? (int)nthreads : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("geom");
        float *half = gdft_scr(1, (size_t)(n * o) * sizeof(float));
        loc_fail = !half;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < naux; q++) {
            if (loc_fail)
                continue;
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0f, c, o, d + q * o * o, o, 0.0f, half, o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, scl, half, o, c, o, 1.0f, wts + q * n * n, n);
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* MO projections of skeleton Fock and overlap derivatives in C, parallel over perturbations. */

/* Project overlap_first (npert, n, n) and fock_first (npert, n, n) into (o, o) and (o, v) MO blocks. */
int gdft_proj_d(const gdft_blas *blas, int64_t npert, int64_t n, int64_t o, int64_t v, int nthreads,
    const float *occ, const float *virt, const float *ovlp, const float *fock,
    float *ovlp_oo, float *ovlp_ov, float *fock_oo, float *fock_ov) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("geom");
        const gdft_mark mark = gdft_arena_mark();
        float *half = gdft_take((size_t)(o * n) * sizeof(float));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < npert; p++) {
            const float *sp = ovlp + p * n * n;
            const float *fp = fock + p * n * n;
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0F, occ, o, sp, n, 0.0F, half, n);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, n, 1.0F, half, n, occ, o, 0.0F, ovlp_oo + p * o * o, o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0F, half, n, virt, v, 0.0F, ovlp_ov + p * o * v, v);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0F, occ, o, fp, n, 0.0F, half, n);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, n, 1.0F, half, n, occ, o, 0.0F, fock_oo + p * o * o, o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0F, half, n, virt, v, 0.0F, fock_ov + p * o * v, v);
        }
        gdft_arena_free(mark);
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Block-Krylov orthonormalization and residual updates in single precision using BLAS, LAPACK, and gdft_arena. */

/* Project candidates (m, dim) orthogonal to basis (k, dim) twice, then orthonormalize via Gram eigendecomposition.
 * Writes up to m orthonormal rows into out (m, dim) and sets *out_count. candidates may be modified in place. */
int gdft_krylov_orth(const gdft_blas *blas, int64_t m, int64_t k, int64_t dim, float dir_flr, float rank_flr,
    float *cands, const float *basis, float *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("dim", dim);
    *out_cnt = 0;
    if (m <= 0 || dim <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *ovlp = k > 0 ? gdft_take((size_t)(m * k) * sizeof(float)) : NULL;
    float *gram = gdft_take((size_t)(m * m) * sizeof(float));
    float *evals = gdft_take((size_t)m * sizeof(float));
    float *scl = gdft_take((size_t)(m * m) * sizeof(float));

    if (k > 0) {
        for (int round = 0; round < 2; round++) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, m, k, dim, 1.0F, cands, dim, basis, dim, 0.0F, ovlp, k);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, dim, k, -1.0F, ovlp, k, basis, dim, 1.0F, cands,
                dim);
        }
    }
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, m, dim, 1.0F, cands, dim, 0.0F, gram, m);
    if (gdft_eigh_f32(blas, m, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    const float top = evals[m - 1] > 0.0F ? evals[m - 1] : 0.0F;
    const float d2 = dir_flr * dir_flr;
    const float r_cut = rank_flr * top;
    const float cut = d2 > r_cut ? d2 : r_cut;
    int64_t keep = 0;
    for (int64_t i = 0; i < m; i++) {
        if (evals[i] > cut) {
            const float inv = 1.0F / sqrtf(evals[i]);
            for (int64_t j = 0; j < m; j++)
                scl[keep * m + j] = gram[i * m + j] * inv;
            keep++;
        }
    }
    if (keep == 0) {
        gdft_arena_free(mark);
        return 0;
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, m, 1.0F, scl, m, cands, dim, 0.0F, out, dim);
    if (k > 0) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, keep, k, dim, 1.0F, out, dim, basis, dim, 0.0F, ovlp, k);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, k, -1.0F, ovlp, k, basis, dim, 1.0F, out, dim);
    }
    /* Second Gram orthonormalization replaces an O(dim * keep^2) QR factorization. */
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, keep, dim, 1.0F, out, dim, 0.0F, gram, keep);
    if (gdft_eigh_f32(blas, keep, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    int64_t final_keep = 0;
    const float f_top = evals[keep - 1] > 0.0F ? evals[keep - 1] : 0.0F;
    const float f_cut = 1.0e-12F * f_top;
    for (int64_t i = 0; i < keep; i++) {
        if (evals[i] > f_cut) {
            const float inv = 1.0F / sqrtf(evals[i]);
            for (int64_t j = 0; j < keep; j++)
                scl[final_keep * keep + j] = gram[i * keep + j] * inv;
            final_keep++;
        }
    }
    if (final_keep > 0) {
        float *tmp = gdft_take((size_t)(final_keep * dim) * sizeof(float));
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, final_keep, dim, keep, 1.0F, scl, keep, out, dim, 0.0F, tmp,
            dim);
        memcpy(out, tmp, (size_t)(final_keep * dim) * sizeof(float));
    }
    *out_cnt = final_keep;
    gdft_arena_free(mark);
    return 0;
}

/* Compute residual = projected - coefficients^T @ product and weighted Euclidean row norms.
 * projected: (count, dim); coefficients: (size, count); product: (size, dim); weight: (dim,) or NULL. */
int gdft_krylov_res(const gdft_blas *blas, int64_t cnt, int64_t size, int64_t dim, int nthreads,
    const float *proj, const float *coeff, const float *prod, const float *wt,
    float *res, float *norms) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("dim", dim);
    memcpy(res, proj, (size_t)(cnt * dim) * sizeof(float));
    if (size > 0) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, dim, size, -1.0F, coeff, cnt, prod, dim, 1.0F,
            res, dim);
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("geom");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const float *restrict row = res + c * dim;
            double sum = 0.0;
            if (wt) {
#pragma omp simd reduction(+ : sum)
                for (int64_t j = 0; j < dim; j++) {
                    const double v = (double)row[j] * (double)wt[j];
                    sum += v * v;
                }
            } else {
#pragma omp simd reduction(+ : sum)
                for (int64_t j = 0; j < dim; j++) {
                    const double v = (double)row[j];
                    sum += v * v;
                }
            }
            norms[c] = (float)sqrt(sum);
        }
    }
    return 0;
}
