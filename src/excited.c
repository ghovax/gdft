#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stddef.h>
#include <stdlib.h>
#include "../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"


/* Block-Davidson linear algebra for TD-DFT/TD-HF in single precision using BLAS, LAPACK, and gdft_arena. */


/* Orthonormalize directions (m, dim) against basis (k, dim) and each other in two rounds. */
int gdft_dav_orth(const gdft_blas *blas, int64_t m, int64_t k, int64_t dim, int nthreads, float tol,
                              const float *dirs, const float *basis, float *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
    *out_cnt = 0;
    if (m <= 0 || dim <= 0) return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *blk = gdft_take((size_t)(m * dim) * sizeof(float));
    float *ovlp = k > 0 ? gdft_take((size_t)(m * k) * sizeof(float)) : NULL;
    float *gram = gdft_take((size_t)(m * m) * sizeof(float));
    double *gram_d = gdft_take((size_t)(m * m) * sizeof(double));
    double *evals = gdft_take((size_t)m * sizeof(double));
    float *scl = gdft_take((size_t)(m * m) * sizeof(float));
    float *tmp = gdft_take((size_t)(m * dim) * sizeof(float));

    int64_t cur = m;
    for (int64_t i = 0; i < m; i++) {
        const float *restrict src = dirs + i * dim;
        double s = 0.0;
        for (int64_t j = 0; j < dim; j++) s += (double)src[j] * (double)src[j];
        const float inv = s > 1e-30 ? (float)(1.0 / sqrt(s)) : 1.0F;
        float *restrict dst = blk + i * dim;
        for (int64_t j = 0; j < dim; j++) dst[j] = src[j] * inv;
    }

    for (int round = 0; round < 2 && cur > 0; round++) {
        if (k > 0) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, cur, k, dim, 1.0F, blk, dim, basis, dim, 0.0F, ovlp, k);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cur, dim, k, -1.0F, ovlp, k, basis, dim, 1.0F, blk, dim);
        }
        int64_t kept_norm = 0;
        for (int64_t i = 0; i < cur; i++) {
            const float *restrict row = blk + i * dim;
            double s = 0.0;
            for (int64_t j = 0; j < dim; j++) s += (double)row[j] * (double)row[j];
            const float norm = (float)sqrt(s);
            if (norm > tol) {
                const float inv = 1.0F / norm;
                float *restrict dst = blk + kept_norm * dim;
                for (int64_t j = 0; j < dim; j++) dst[j] = row[j] * inv;
                kept_norm++;
            }
        }
        cur = kept_norm;
        if (cur == 0) break;
        blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, cur, dim, 1.0F, blk, dim, 0.0F, gram, cur);
        for (int64_t i = 0; i < cur; i++)
            for (int64_t j = 0; j <= i; j++) gram_d[i * cur + j] = (double)gram[i * cur + j];
        if (gdft_eigh(blas, cur, gram_d, evals)) {
            gdft_arena_free(mark);
            return 1;
        }
        const double top = evals[cur - 1] > 0.0 ? evals[cur - 1] : 0.0;
        const double cut = (double)cur * 1.1920929e-7 * top;
        int64_t kept_eig = 0;
        for (int64_t i = 0; i < cur; i++) {
            if (evals[i] > cut) {
                const double inv = 1.0 / sqrt(evals[i]);
                for (int64_t j = 0; j < cur; j++) scl[kept_eig * cur + j] = (float)(gram_d[i * cur + j] * inv);
                kept_eig++;
            }
        }
        if (kept_eig == 0) {
            cur = 0;
            break;
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, kept_eig, dim, cur, 1.0F, scl, cur, blk, dim, 0.0F, tmp, dim);
        memcpy(blk, tmp, (size_t)(kept_eig * dim) * sizeof(float));
        cur = kept_eig;
    }
    if (cur > 0) memcpy(out, blk, (size_t)(cur * dim) * sizeof(float));
    *out_cnt = cur;
    (void)nthreads;
    gdft_arena_free(mark);
    return 0;
}

/* Rayleigh-Ritz for Tamm-Dancoff: A X = w X. */
int gdft_dav_tda(const gdft_blas *blas, int64_t size, int64_t dim, int64_t blk, int nthreads,
                           const float *basis, const float *image, float *energies, float *coeff, float *vecs,
                           float *res) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
    const gdft_mark mark = gdft_arena_mark();
    float *red = gdft_take((size_t)(size * size) * sizeof(float));
    double *red_d = gdft_take((size_t)(size * size) * sizeof(double));
    double *evals = gdft_take((size_t)size * sizeof(double));
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, size, size, dim, 1.0F, basis, dim, image, dim, 0.0F, red, size);
    for (int64_t i = 0; i < size; i++)
        for (int64_t j = 0; j <= i; j++)
            red_d[i * size + j] = 0.5 * ((double)red[i * size + j] + (double)red[j * size + i]);
    if (gdft_eigh(blas, size, red_d, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t k = 0; k < blk; k++) {
        energies[k] = (float)evals[k];
        for (int64_t i = 0; i < size; i++) coeff[i * blk + k] = (float)red_d[k * size + i];
    }
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0F, coeff, blk, basis, dim, 0.0F, vecs, dim);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0F, coeff, blk, image, dim, 0.0F, res, dim);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < blk; k++) {
            const float e = energies[k];
            float *restrict v = vecs + k * dim;
            float *restrict r = res + k * dim;
            double s = 0.0;
            for (int64_t j = 0; j < dim; j++) s += (double)v[j] * (double)v[j];
            double inv = s > 1e-30 ? 1.0 / sqrt(s) : 1.0;
            double s2 = 0.0;
            for (int64_t j = 0; j < dim; j++) {
                const float vj = (float)((double)v[j] * inv);
                s2 += (double)vj * (double)vj;
            }
            if (s2 > 1e-30) inv /= sqrt(s2);
            const float inv_f = (float)inv;
            for (int64_t j = 0; j < dim; j++) {
                v[j] = (float)((double)v[j] * inv);
                r[j] = r[j] * inv_f - e * v[j];
            }
        }
}
    gdft_arena_free(mark);
    return 0;
}

/* Compute diagonally preconditioned correction vectors for unconverged roots. */
int gdft_dav_corr(int64_t blk, int64_t dim, int paired, int nthreads, float flr_val,
                              const float *energies, const int8_t *pending, const float *gaps,
                              const float *res0, const float *res1, float *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
    int64_t p_cnt = 0;
    for (int64_t k = 0; k < blk; k++)
        if (pending[k]) p_cnt++;
    if (p_cnt == 0) {
        *out_cnt = 0;
        return 0;
    }
    if (!paired) {
        int64_t row = 0;
        for (int64_t k = 0; k < blk; k++) {
            if (!pending[k]) continue;
            const float e = energies[k];
            const float *restrict r = res0 + k * dim;
            float *restrict dst = out + row * dim;
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
                for (int64_t j = 0; j < dim; j++) {
                    float d = gaps[j] - e;
                    if (fabsf(d) < flr_val) d = copysignf(flr_val, d);
                    dst[j] = r[j] / d;
                }
}
            row++;
        }
        *out_cnt = row;
        return 0;
    }
    int64_t row = 0;
    for (int64_t k = 0; k < blk; k++) {
        if (!pending[k]) continue;
        const float *restrict rp = res0 + k * dim;
        const float *restrict rm = res1 + k * dim;
        double np = 0.0, nm = 0.0;
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for reduction(+ : np, nm) schedule(static) nowait
            for (int64_t j = 0; j < dim; j++) {
                np += (double)rp[j] * (double)rp[j];
                nm += (double)rm[j] * (double)rm[j];
            }
}
        np = sqrt(np);
        nm = sqrt(nm);
        const int keep_p = np >= 0.5 * nm;
        const int keep_m = nm >= 0.5 * np;
        const float e = energies[k], e2 = e * e;
        float *restrict dst_p = keep_p ? out + (row++) * dim : NULL;
        float *restrict dst_m = keep_m ? out + (row++) * dim : NULL;
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
            for (int64_t j = 0; j < dim; j++) {
                const float g = gaps[j];
                float d = g * g - e2;
                if (fabsf(d) < flr_val) d = copysignf(flr_val, d);
                const float inv = 1.0F / d;
                if (dst_p) dst_p[j] = (g * rp[j] + e * rm[j]) * inv;
                if (dst_m) dst_m[j] = (e * rp[j] + g * rm[j]) * inv;
            }
}
    }
    *out_cnt = row;
    return 0;
}

/* Rayleigh-Ritz for paired RPA: (A+B)x+ = w x-, (A-B)x- = w x+.
 * basis: (size, dim); img_sum: V(A+B) (size, dim); img_diff: V(A-B) (size, dim).
 * Returns 1 if A-B is not positive definite, 2 if A+B is not positive definite, 3 on LAPACK failure. */
int gdft_dav_rpa(const gdft_blas *blas, int64_t size, int64_t dim, int64_t blk, int nthreads,
                           const float *basis, const float *img_sum, const float *img_diff,
                           float *e, float *plus_coeff, float *minus_coeff,
                           float *plus, float *minus, float *res_plus, float *res_minus) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
    const gdft_mark mark = gdft_arena_mark();
    float *rsum_f = gdft_take((size_t)(size * size) * sizeof(float));
    float *rdiff_f = gdft_take((size_t)(size * size) * sizeof(float));
    double *p_mat = gdft_take((size_t)(size * size) * sizeof(double));
    double *l_mat = gdft_take((size_t)(size * size) * sizeof(double));
    double *l_inv_t = gdft_take((size_t)(size * size) * sizeof(double));
    double *tmp = gdft_take((size_t)(size * size) * sizeof(double));
    double *m_mat = gdft_take((size_t)(size * size) * sizeof(double));
    double *evals = gdft_take((size_t)size * sizeof(double));

    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, size, size, dim, 1.0F, basis, dim, img_sum, dim, 0.0F, rsum_f, size);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, size, size, dim, 1.0F, basis, dim, img_diff, dim, 0.0F, rdiff_f, size);
    for (int64_t i = 0; i < size; i++)
        for (int64_t j = 0; j < size; j++) {
            p_mat[i * size + j] = 0.5 * ((double)rsum_f[i * size + j] + (double)rsum_f[j * size + i]);
            l_mat[i * size + j] = 0.5 * ((double)rdiff_f[i * size + j] + (double)rdiff_f[j * size + i]);
        }

    if (gdft_chol(blas, size, l_mat)) {
        gdft_arena_free(mark);
        return 1;
    }
    memcpy(l_inv_t, l_mat, (size_t)(size * size) * sizeof(double));
    if (gdft_inv_lower(blas, size, l_inv_t)) {
        gdft_arena_free(mark);
        return 3;
    }
    /* m_mat = L^T P L */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, size, size, size, 1.0, l_mat, size, p_mat, size, 0.0, tmp, size);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, size, size, size, 1.0, tmp, size, l_mat, size, 0.0, m_mat, size);
    if (gdft_eigh(blas, size, m_mat, evals)) {
        gdft_arena_free(mark);
        return 3;
    }
    if (evals[0] <= 0.0) {
        gdft_arena_free(mark);
        return 2;
    }
    /* plus_coeff = L @ rotations[:block] / sqrt(sqrt(evals)) ; minus_coeff = L^{-T} @ rotations[:block] * sqrt(sqrt(evals)) */
    /* Note: gdft_eigh stores eigenvectors as ROWS of m_mat, so rotations[i, k] = m_mat[k, i]. */
    for (int64_t k = 0; k < blk; k++) {
        const double sc = sqrt(sqrt(evals[k]));
        const double inv_sc = 1.0 / sc;
        for (int64_t i = 0; i < size; i++) {
            double sp = 0.0, sm = 0.0;
            for (int64_t j = 0; j <= i; j++) sp += l_mat[i * size + j] * m_mat[k * size + j];
            for (int64_t j = i; j < size; j++) sm += l_inv_t[j * size + i] * m_mat[k * size + j];
            plus_coeff[i * blk + k] = (float)(sp * inv_sc);
            minus_coeff[i * blk + k] = (float)(sm * sc);
        }
    }

    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0F, plus_coeff, blk, basis, dim, 0.0F, plus, dim);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0F, minus_coeff, blk, basis, dim, 0.0F, minus, dim);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0F, plus_coeff, blk, img_sum, dim, 0.0F, res_plus,
                dim);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0F, minus_coeff, blk, img_diff, dim, 0.0F, res_minus,
                dim);

#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < blk; k++) {
            float *restrict p = plus + k * dim;
            float *restrict m = minus + k * dim;
            float *restrict rp = res_plus + k * dim;
            float *restrict rm = res_minus + k * dim;
            double num = 0.0, den = 0.0;
            for (int64_t j = 0; j < dim; j++) {
                num += (double)p[j] * (double)rp[j] + (double)m[j] * (double)rm[j];
                den += (double)p[j] * (double)m[j];
            }
            double inv = den > 1e-30 ? 1.0 / sqrt(den) : 1.0;
            double den2 = 0.0;
            for (int64_t j = 0; j < dim; j++)
                den2 += (double)((float)((double)p[j] * inv)) * (double)((float)((double)m[j] * inv));
            if (den2 > 1e-30) inv /= sqrt(den2);
            const double e_d = num / (2.0 * den);
            e[k] = (float)e_d;
            for (int64_t j = 0; j < dim; j++) {
                const double pj = (double)p[j] * inv;
                const double mj = (double)m[j] * inv;
                p[j] = (float)pj;
                m[j] = (float)mj;
                rp[j] = (float)((double)rp[j] * inv - e_d * mj);
                rm[j] = (float)((double)rm[j] * inv - e_d * pj);
            }
        }
}
    gdft_arena_free(mark);
    return 0;
}

/* MO-space RI exchange of trial blocks, streamed over chunks of fitting functions:
 *   result_c[i][a] = sum_P sum_xy L_P[i][x] T_c[x][y] R_P[y][a]
 * Trial vectors are packed once and processed in batches of 16 so L_P T and half R_P run as level-3 BLAS GEMMs that
 * read each right factor once per batch instead of once per vector. Threads accumulate into private partials that a
 * fixed-order reduction sums, so repeated runs agree bit for bit. */

#ifdef _OPENMP
#endif

enum { TRIAL_BATCH = 16 };

static inline int thr_idx(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* left: (naux, o, x); trial: (count, x', y') used as x-by-y (transposed when trial_transposed);
 * right: (naux, y, v), or, when full != NULL, built on the fly as virtual^T full_P virtual with full (naux, n, n).
 * result: (count, o, v), overwritten. */
int gdft_mo_ex(const gdft_blas *blas, int64_t naux, int64_t o, int64_t x, int64_t y, int64_t v, int64_t cnt,
                       const float *left, const float *trial, int trial_trans, const float *right,
                       const float *full, const float *virt_, int64_t n, int64_t chunk, int nthreads,
                       float *res) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    if (cnt == 0 || naux == 0) {
        memset(res, 0, (size_t)(cnt * o * v) * sizeof(float));
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(1);
    const size_t size = (size_t)(cnt * o * v);
    const int64_t bat_cap = cnt < TRIAL_BATCH ? cnt : TRIAL_BATCH;
    int failed = 0;
    float *parts = gdft_scr(5, (size_t)nthreads * size * sizeof(float));
    float *trial_pack = gdft_scr(6, (size_t)(x * cnt * y) * sizeof(float));
    if (!parts || !trial_pack) {
        if (blas->set_threads) blas->set_threads(saved);
        return 1;
    }
    memset(parts, 0, (size_t)nthreads * size * sizeof(float));
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const float *tc = trial + c * x * y;
            if (!trial_trans) {
                for (int64_t i = 0; i < x; i++)
                    memcpy(trial_pack + (i * cnt + c) * y, tc + i * y, (size_t)y * sizeof(float));
            } else {
                for (int64_t i = 0; i < x; i++)
                    for (int64_t j = 0; j < y; j++) trial_pack[(i * cnt + c) * y + j] = tc[j * x + i];
            }
        }
}
    _Pragma("omp parallel num_threads(nthreads) reduction(| : failed)")
    {
        float *half = gdft_scr(0, (size_t)(bat_cap * o * chunk * y) * sizeof(float));
        float *tmp = gdft_scr(1, (size_t)(o * bat_cap * y) * sizeof(float));
        float *built = full ? gdft_scr(2, (size_t)(chunk * y * v) * sizeof(float)) : NULL;
        float *h0 = full ? gdft_scr(3, (size_t)(n * v) * sizeof(float)) : NULL;
        float *mine = parts + (size_t)thr_idx() * size;
        failed = !half || !tmp || (full && (!built || !h0));
        int chk0 = 1;
        _Pragma("omp for schedule(dynamic, 1)")
        for (int64_t start = 0; start < naux; start += chunk) {
            if (failed) continue;
            const int64_t nb = naux - start < chunk ? naux - start : chunk;
            const float *r = right ? right + start * y * v : built;
            const float beta = chk0 ? 0.0f : 1.0f;
            chk0 = 0;
            if (full)
                for (int64_t p = 0; p < nb; p++) {
                    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1, full + (start + p) * n * n, n, virt_, v,
                                0, h0, v);
                    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1, virt_, v, h0, v, 0, built + p * v * v, v);
                }
            for (int64_t c0 = 0; c0 < cnt; c0 += bat_cap) {
                const int64_t cb = cnt - c0 < bat_cap ? cnt - c0 : bat_cap;
                for (int64_t p = 0; p < nb; p++) {
                    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cb * y, x, 1, left + (start + p) * o * x, x,
                                trial_pack + c0 * y, cnt * y, 0, tmp, cb * y);
                    for (int64_t c = 0; c < cb; c++)
                        for (int64_t i = 0; i < o; i++)
                            memcpy(half + ((c * o + i) * nb + p) * y, tmp + (i * cb + c) * y, (size_t)y * sizeof(float));
                }
                blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cb * o, v, nb * y, 1, half, nb * y, r, v, beta,
                            mine + c0 * o * v, v);
            }
        }
    }
    if (!failed) freduce(res, parts, (int64_t)size, nthreads);
    if (blas->set_threads) blas->set_threads(saved);
    return failed;
}

/* Excited-state gradient contractions, Z-vector/Lagrangian assembly, and extension kernels in C. */


/* Build per-spin unrelaxed MO blocks, unrelaxed AO difference density, and symmetric/antisymmetric transition densities. */
int gdft_exg_chblk(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
                                 const float *occ, const float *virt, const float *exc, const float *deexc,
                                 float *p_oo, float *p_vv, float *unrel, float *sym_tr, float *asym_tr) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int64_t n2 = n * n;
    if (o == 0 || v == 0) {
        if (o > 0) memset(p_oo, 0, (size_t)(o * o) * sizeof(float));
        if (v > 0) memset(p_vv, 0, (size_t)(v * v) * sizeof(float));
        memset(unrel, 0, (size_t)n2 * sizeof(float));
        memset(sym_tr, 0, (size_t)n2 * sizeof(float));
        memset(asym_tr, 0, (size_t)n2 * sizeof(float));
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t ov = o * v;
    float *xp = gdft_take((size_t)ov * sizeof(float));
    float *xm = gdft_take((size_t)ov * sizeof(float));
    float *tmp_no = gdft_take((size_t)(n * o) * sizeof(float));
    float *tmp_nv = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp_nn = gdft_take((size_t)n2 * sizeof(float));

#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < ov; k++) {
            xp[k] = exc[k] + deexc[k];
            xm[k] = exc[k] - deexc[k];
        }
}

    /* p_oo (o, o) = -(exc @ exc^T + deexc @ deexc^T) */
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, -1.0F, exc, v, exc, v, 0.0F, p_oo, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, -1.0F, deexc, v, deexc, v, 1.0F, p_oo, o);

    /* p_vv (v, v) = exc^T @ exc + deexc^T @ deexc */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0F, exc, v, exc, v, 0.0F, p_vv, v);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0F, deexc, v, deexc, v, 1.0F, p_vv, v);

    /* unrel (n, n) = occ @ p_oo @ occ^T + virt @ p_vv @ virt^T */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0F, occ, o, p_oo, o, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0F, tmp_no, o, occ, o, 0.0F, unrel, n);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0F, virt, v, p_vv, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 1.0F, unrel, n);

    /* sym_tr = occ @ xp @ virt^T + h.c. */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, xp, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 0.0F, tmp_nn, n);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                sym_tr[i * n + j] = tmp_nn[i * n + j] + tmp_nn[j * n + i];
            }
        }
}

    /* asym_tr = occ @ xm @ virt^T - h.c. */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, xm, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 0.0F, tmp_nn, n);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                asym_tr[i * n + j] = tmp_nn[i * n + j] - tmp_nn[j * n + i];
            }
        }
}

    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Assemble half_occ (n, o), half_virt (n, v), and Z-vector RHS (o, v) for one spin channel. */
int gdft_exg_zrhs(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
                           const float *fock, const float *occ, const float *virt,
                           const float *p_oo, const float *p_vv, const float *exc, const float *deexc,
                           const float *vpot_unrel, const float *d3exc,
                           const float *vpot_sym, const float *vpot_asym,
                           float *half_occ, float *half_virt, float *rhs) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (o == 0 || v == 0) return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, ov = o * v;
    float *xp = gdft_take((size_t)ov * sizeof(float));
    float *xm = gdft_take((size_t)ov * sizeof(float));
    float *vpot_sum = gdft_take((size_t)n2 * sizeof(float));
    float *tmp_no = gdft_take((size_t)(n * o) * sizeof(float));
    float *tmp_nv = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp_ov = gdft_take((size_t)ov * sizeof(float));

#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < ov; k++) {
            xp[k] = exc[k] + deexc[k];
            xm[k] = exc[k] - deexc[k];
        }
}
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < n2; k++) {
            vpot_sum[k] = vpot_unrel[k] + d3exc[k];
        }
}

    /* half_occ = fock @ occ @ p_oo + vpot_sum @ occ + 0.5 * vpot_sym @ virt @ xp^T + 0.5 * vpot_asym @ virt @ xm^T */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, fock, n, occ, o, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0F, tmp_no, o, p_oo, o, 0.0F, half_occ, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, vpot_sum, n, occ, o, 1.0F, half_occ, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0F, virt, v, xp, v, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 0.5F, vpot_sym, n, tmp_no, o, 1.0F, half_occ, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0F, virt, v, xm, v, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 0.5F, vpot_asym, n, tmp_no, o, 1.0F, half_occ, o);

    /* half_virt = fock @ virt @ p_vv + 0.5 * vpot_sym @ occ @ xp - 0.5 * vpot_asym @ occ @ xm */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0F, fock, n, virt, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0F, tmp_nv, v, p_vv, v, 0.0F, half_virt, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, xp, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 0.5F, vpot_sym, n, tmp_nv, v, 1.0F, half_virt, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, xm, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, -0.5F, vpot_asym, n, tmp_nv, v, 1.0F, half_virt, v);

    /* rhs (o, v) = -(half_occ^T @ virt - occ^T @ half_virt) = occ^T @ half_virt - half_occ^T @ virt */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0F, occ, o, half_virt, v, 0.0F, rhs, v);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, -1.0F, half_occ, o, virt, v, 1.0F, rhs, v);
    (void)tmp_ov;

    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Build response_ao (n, n) = occ @ rot @ virt^T + h.c. and diff (n, n) = unrel + response_ao. */
int gdft_exg_zdm(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
                                  const float *occ, const float *virt, const float *rot, const float *unrel,
                                  float *resp_ao, float *diff) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int64_t n2 = n * n;
    if (o == 0 || v == 0) {
        memset(resp_ao, 0, (size_t)n2 * sizeof(float));
        memcpy(diff, unrel, (size_t)n2 * sizeof(float));
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    float *tmp_nv = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp_nn = gdft_take((size_t)n2 * sizeof(float));

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, rot, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 0.0F, tmp_nn, n);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                const float val = tmp_nn[i * n + j] + tmp_nn[j * n + i];
                resp_ao[i * n + j] = val;
                diff[i * n + j] = unrel[i * n + j] + val;
            }
        }
}

    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Accumulate (+=) one spin channel's contribution into energy_weighted (n, n). */
int gdft_exg_w(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
                                  const float *fock, const float *occ, const float *virt, const float *rot,
                                  const float *half_occ, const float *half_virt, const float *vpot_resp,
                                  float *ew) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (o == 0 || v == 0) return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n;
    float *tot_occ = gdft_take((size_t)(n * o) * sizeof(float));
    float *tot_virt = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp_no = gdft_take((size_t)(n * o) * sizeof(float));
    float *tmp_nv = gdft_take((size_t)(n * v) * sizeof(float));
    float *w_oo = gdft_take((size_t)(o * o) * sizeof(float));
    float *w_vv = gdft_take((size_t)(v * v) * sizeof(float));
    float *w_ov = gdft_take((size_t)(o * v) * sizeof(float));
    float *tmp_nn = gdft_take((size_t)n2 * sizeof(float));

    memcpy(tot_occ, half_occ, (size_t)(n * o) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0F, virt, v, rot, v, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, fock, n, tmp_no, o, 1.0F, tot_occ, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, vpot_resp, n, occ, o, 1.0F, tot_occ, o);

    memcpy(tot_virt, half_virt, (size_t)(n * v) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, rot, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0F, fock, n, tmp_nv, v, 1.0F, tot_virt, v);

    /* w_oo = 0.5 * (occ^T @ tot_occ + tot_occ^T @ occ) */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0F, occ, o, tot_occ, o, 0.0F, w_oo, o);
    for (int64_t i = 0; i < o; i++) {
        for (int64_t j = i; j < o; j++) {
            const float avg = 0.5F * (w_oo[i * o + j] + w_oo[j * o + i]);
            w_oo[i * o + j] = avg;
            w_oo[j * o + i] = avg;
        }
    }

    /* w_vv = 0.5 * (virt^T @ tot_virt + tot_virt^T @ virt) */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0F, virt, v, tot_virt, v, 0.0F, w_vv, v);
    for (int64_t i = 0; i < v; i++) {
        for (int64_t j = i; j < v; j++) {
            const float avg = 0.5F * (w_vv[i * v + j] + w_vv[j * v + i]);
            w_vv[i * v + j] = avg;
            w_vv[j * v + i] = avg;
        }
    }

    /* w_ov = occ^T @ tot_virt */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0F, occ, o, tot_virt, v, 0.0F, w_ov, v);

    /* energy_weighted += occ @ w_oo @ occ^T + virt @ w_vv @ virt^T + (occ @ w_ov @ virt^T + h.c.) */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0F, occ, o, w_oo, o, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0F, tmp_no, o, occ, o, 1.0F, ew, n);

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0F, virt, v, w_vv, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 1.0F, ew, n);

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0F, occ, o, w_ov, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 0.0F, tmp_nn, n);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                ew[i * n + j] += tmp_nn[i * n + j] + tmp_nn[j * n + i];
            }
        }
}

    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Contract one-electron derivative matrices with total_diff and energy_weighted and group by atom. */
int gdft_exg_1e(int64_t n, int64_t natoms, int nthreads,
                               const float *core_deriv, const float *ovlp_deriv,
                               const float *tot_diff, const float *ew,
                               const int64_t *ao_atm, float *grad) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natoms", natoms);
    const int64_t n2 = n * n;
    const int64_t gsize = natoms * 3;
    const gdft_mark mark = gdft_arena_mark();
    float *parts = gdft_take_zeros((size_t)(nthreads * gsize) * sizeof(float));

#pragma omp parallel num_threads(nthreads)
    {
    GDFT_SPAN_WORK("excited");
        const int tid = THREAD_ID();
        float *loc = parts + tid * gsize;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            const int64_t atom = ao_atm[i];
            const float *d_row = tot_diff + i * n;
            const float *w_row = ew + i * n;
            for (int x = 0; x < 3; x++) {
                const float *c_row = core_deriv + x * n2 + i * n;
                const float *s_row = ovlp_deriv + x * n2 + i * n;
                float acc = 0.0F;
#pragma omp simd reduction(+ : acc)
                for (int64_t j = 0; j < n; j++) {
                    acc += -2.0F * c_row[j] * d_row[j] + 2.0F * s_row[j] * w_row[j];
                }
                loc[atom * 3 + x] += acc;
            }
        }
    }
    freduce(grad, parts, gsize, nthreads);
    gdft_arena_free(mark);
    return 0;
}

/* Accumulate (+=) density-fitted Coulomb three-center (naux, n, n) and metric (naux, naux) weights. */
/* Coulomb weights of an excited gradient from the fit coefficients of the ground density (c_g), the difference
 * density (c_d) and the symmetric transition density (c_t, null for triplets); both outputs accumulate */
void gdft_exg_jwts(int64_t naux, int64_t n, int nthreads, const float *c_g, const float *c_d, const float *c_t,
                   const float *dens, const float *diff, const float *sym_trans, float *three_ctr, float *metric) {
    GDFT_SPAN_FN("excited");
    const int64_t n2 = n * n;
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < naux; p++) {
            const float gp = c_g[p], dp = c_d[p];
            const float tp = c_t ? c_t[p] : 0.0F;
            float *restrict m_row = metric + p * naux;
            for (int64_t q = 0; q < naux; q++) {
                float mv = gp * c_d[q] + dp * c_g[q];
                if (c_t) mv += tp * c_t[q];
                m_row[q] += mv;
            }
            float *restrict tc_p = three_ctr + p * n2;
#pragma omp simd
            for (int64_t k = 0; k < n2; k++) {
                float tv = gp * diff[k] + dp * dens[k];
                if (c_t) tv += tp * sym_trans[k];
                tc_p[k] += tv;
            }
        }
}
}

int gdft_exg_dfjw(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads,
                                         const float *facs, const float *inv_root,
                                         const float *dens, const float *diff, const float *sym_trans,
                                         float *three_ctr, float *metric) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n;
    float *tmp = gdft_take((size_t)nfit * sizeof(float));
    float *c_g = gdft_take((size_t)naux * sizeof(float));
    float *c_d = gdft_take((size_t)naux * sizeof(float));
    float *c_t = sym_trans ? gdft_take((size_t)naux * sizeof(float)) : NULL;

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, n2, 1.0F, facs, n2, dens, 1, 0.0F, tmp, 1);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0F, inv_root, nfit, tmp, 1, 0.0F, c_g, 1);

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, n2, 1.0F, facs, n2, diff, 1, 0.0F, tmp, 1);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0F, inv_root, nfit, tmp, 1, 0.0F, c_d, 1);

    if (sym_trans) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, n2, 1.0F, facs, n2, sym_trans, 1, 0.0F, tmp, 1);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0F, inv_root, nfit, tmp, 1, 0.0F, c_t, 1);
    }

    gdft_exg_jwts(naux, n, nthreads, c_g, c_d, c_t, dens, diff, sym_trans, three_ctr, metric);
    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

static void exg_dfk_pair(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads,
                                        const float *facs, const float *inv_root,
                                        const float *b0, int64_t wb0, const float *k0, int64_t wk0,
                                        const float *b1, int64_t wb1, const float *k1, int64_t wk1,
                                        float coeff, float *three_ctr, float *metric) {
    if (wb0 == 0 || wk0 == 0 || wb1 == 0 || wk1 == 0) return;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n;
    const int64_t m0 = wb0 * wk0, m1 = wb1 * wk1;
    const float *bs[2] = {b0, b1};
    const float *ks[2] = {k0, k1};
    const int64_t wbs[2] = {wb0, wb1};
    const int64_t wks[2] = {wk0, wk1};
    const int64_t ms[2] = {m0, m1};
    float *df[2];
    df[0] = gdft_take((size_t)(naux * m0) * sizeof(float));
    df[1] = gdft_take((size_t)(naux * m1) * sizeof(float));

    for (int side = 0; side < 2; side++) {
        const int64_t wb = wbs[side], wk = wks[side], m = ms[side];
        float *half = gdft_take((size_t)(nfit * n * wk) * sizeof(float));
        float *proj = gdft_take((size_t)(nfit * m) * sizeof(float));
        if (blas->set_threads) blas->set_threads(nthreads);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, wk, n, 1.0F, facs, n, ks[side], wk, 0.0F, half, wk);
        if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < nfit; p++) {
                blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, wb, wk, n, 1.0F, bs[side], wb, half + p * n * wk, wk, 0.0F,
                            proj + p * m, wk);
            }
}
        if (blas->set_threads) blas->set_threads(nthreads);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, m, nfit, 1.0F, inv_root, nfit, proj, m, 0.0F, df[side], m);
    }

    /* metric += coeff * (fitted[0] @ fitted[1]^T + fitted[1] @ fitted[0]^T) */
    if (m0 == m1) {
        /* Note: m0 == m1 here (in practice always o*o). */
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, m0, coeff, df[0], m0, df[1], m1, 1.0F, metric, naux);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, m0, coeff, df[1], m1, df[0], m0, 1.0F, metric, naux);
    }

    for (int side = 0; side < 2; side++) {
        const int other = 1 - side;
        const int64_t wb = wbs[side], wk = wks[side];
        const int64_t owb = wbs[other], owk = wks[other];
        /* Note: owk == wk and owb == wb in all callers, or right has shape (naux * owb, n) via fitted[other] (naux*owb, owk) @ ks[side]^T (wk, n) */
        float *right = gdft_take((size_t)(naux * owb * n) * sizeof(float));
        if (blas->set_threads) blas->set_threads(nthreads);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux * owb, n, wk, 1.0F, df[other], owk, ks[side], wk, 0.0F, right, n);
        if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
    GDFT_SPAN_WORK("excited");
            const gdft_mark tmark = gdft_arena_mark();
            float *blk = gdft_take((size_t)n2 * sizeof(float));
#pragma omp for schedule(static)
            for (int64_t p = 0; p < naux; p++) {
                blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, wb, 1.0F, bs[side], wb, right + p * owb * n, n, 0.0F,
                            blk, n);
                float *restrict tc_p = three_ctr + p * n2;
                const float half_c = 0.5F * coeff;
                for (int64_t i = 0; i < n; i++) {
                    for (int64_t j = 0; j < n; j++) {
                        tc_p[i * n + j] += half_c * (blk[i * n + j] + blk[j * n + i]);
                    }
                }
            }
            gdft_arena_free(tmark);
        }
    }

    gdft_arena_free(mark);
}

/* Accumulate (+=) density-fitted exact-exchange weights for one spin channel. The like-amplitude terms contract the
 * occupied-occupied block against the block of the back-transformed amplitudes, (ij|ab) X_ia X_jb. */
int gdft_exg_dfk(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v,
                                          int nthreads, float xfrac,
                                          const float *facs, const float *inv_root,
                                          const float *occ, const float *virt, const float *diff,
                                          const float *exc, const float *deexc, int has_deexc,
                                          float *three_ctr, float *metric) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    if (o == 0) return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, no = n * o;

    float *half_occ = gdft_take((size_t)(nfit * no) * sizeof(float));
    float *df_occ = gdft_take((size_t)(naux * no) * sizeof(float));
    float *diff_occ = gdft_take((size_t)(nfit * no) * sizeof(float));
    float *df_diff = gdft_take((size_t)(naux * no) * sizeof(float));

    if (blas->set_threads) blas->set_threads(nthreads);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, o, n, 1.0F, facs, n, occ, o, 0.0F, half_occ, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, no, nfit, 1.0F, inv_root, nfit, half_occ, no, 0.0F, df_occ, no);

    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < nfit; p++) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, diff, n, half_occ + p * no, o, 0.0F,
                        diff_occ + p * no, o);
        }
}
    if (blas->set_threads) blas->set_threads(nthreads);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, no, nfit, 1.0F, inv_root, nfit, diff_occ, no, 0.0F, df_diff, no);

    const float gc = -xfrac;
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, no, gc, df_occ, no, df_diff, no, 1.0F, metric, naux);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, no, gc, df_diff, no, df_occ, no, 1.0F, metric, naux);

    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
    GDFT_SPAN_WORK("excited");
        const gdft_mark tmark = gdft_arena_mark();
        float *pw = gdft_take((size_t)n2 * sizeof(float));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0F, df_diff + p * no, o, occ, o, 0.0F, pw, n);
            float *restrict tc_p = three_ctr + p * n2;
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j < n; j++) {
                    tc_p[i * n + j] += gc * (pw[i * n + j] + pw[j * n + i]);
                }
            }
        }
        gdft_arena_free(tmark);
    }

    if (v > 0) {
        float *exc_virt = gdft_take((size_t)no * sizeof(float));
        if (blas->set_threads) blas->set_threads(nthreads);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0F, virt, v, exc, v, 0.0F, exc_virt, o);
        exg_dfk_pair(blas, nfit, naux, n, nthreads, facs, inv_root,
                                    occ, o, occ, o, exc_virt, o, exc_virt, o,
                                    -xfrac, three_ctr, metric);
        if (has_deexc) {
            float *deexc_virt = gdft_take((size_t)no * sizeof(float));
            if (blas->set_threads) blas->set_threads(nthreads);
            blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0F, virt, v, deexc, v, 0.0F, deexc_virt, o);
            exg_dfk_pair(blas, nfit, naux, n, nthreads, facs, inv_root,
                                        occ, o, occ, o, deexc_virt, o, deexc_virt, o,
                                        -xfrac, three_ctr, metric);
            exg_dfk_pair(blas, nfit, naux, n, nthreads, facs, inv_root,
                                        exc_virt, o, occ, o, occ, o, deexc_virt, o,
                                        -2.0F * xfrac, three_ctr, metric);
        }
    }

    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

static int exg_sf_solve(const gdft_blas *blas, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads,
                                  float xfrac, const float *t4, const float *alpha_e, const float *beta_e,
                                  float *out_e, float *out_amps) {
    const int64_t dim = o_a * v_b;
    const int64_t vv = v_b * v_b;
    const gdft_mark mark = gdft_arena_mark();
    float *mat = gdft_take((size_t)(dim * dim) * sizeof(float));
    float *evals = gdft_take((size_t)dim * sizeof(float));

#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < o_a; i++) {
            for (int64_t a = 0; a < v_b; a++) {
                const int64_t row = i * v_b + a;
                for (int64_t j = 0; j < o_a; j++) {
                    for (int64_t b = 0; b < v_b; b++) {
                        const int64_t col = j * v_b + b;
                        float val = -xfrac * t4[(i * o_a + j) * vv + b * v_b + a];
                        if (row == col) val += beta_e[a] - alpha_e[i];
                        mat[row * dim + col] = val;
                    }
                }
            }
        }
}
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t r = 0; r < dim; r++) {
            for (int64_t c = r + 1; c < dim; c++) {
                const float avg = 0.5F * (mat[r * dim + c] + mat[c * dim + r]);
                mat[r * dim + c] = avg;
                mat[c * dim + r] = avg;
            }
        }
}
    const int info = gdft_eigh_f32(blas, dim, mat, evals);
    if (info == 0) {
        memcpy(out_e, evals, (size_t)cnt * sizeof(float));
        memcpy(out_amps, mat, (size_t)(cnt * dim) * sizeof(float));
    }
    gdft_arena_free(mark);
    return info;
}

/* Spin-flip Tamm-Dancoff excitations from conventional 4-index ERIs. */
int gdft_exg_sfconv(const gdft_blas *blas, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads,
                                 float xfrac, const float *eri, const float *alpha_occ,
                                 const float *beta_virt, const float *alpha_e, const float *beta_e,
                                 float *out_e, float *out_amps) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, n3 = n2 * n, vv = v_b * v_b;
    float *t1 = gdft_take((size_t)(n3 * v_b) * sizeof(float));
    float *t2 = gdft_take((size_t)(n2 * vv) * sizeof(float));
    float *t3 = gdft_take((size_t)(o_a * n * vv) * sizeof(float));
    float *t4 = gdft_take((size_t)(o_a * o_a * vv) * sizeof(float));

    if (blas->set_threads) blas->set_threads(nthreads);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n3, v_b, n, 1.0F, eri, n, beta_virt, v_b, 0.0F, t1, v_b);
    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t mn = 0; mn < n2; mn++) {
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v_b, v_b, n, 1.0F, beta_virt, v_b, t1 + mn * n * v_b, v_b, 0.0F,
                        t2 + mn * vv, v_b);
        }
}
    if (blas->set_threads) blas->set_threads(nthreads);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o_a, n * vv, n, 1.0F, alpha_occ, o_a, t2, n * vv, 0.0F, t3, n * vv);
    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < o_a; i++) {
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o_a, vv, n, 1.0F, alpha_occ, o_a, t3 + i * n * vv, vv, 0.0F,
                        t4 + i * o_a * vv, vv);
        }
}
    if (blas->set_threads) blas->set_threads(nthreads);
    const int info = exg_sf_solve(blas, o_a, v_b, cnt, nthreads, xfrac, t4, alpha_e, beta_e,
                                            out_e, out_amps);
    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return info;
}

/* Spin-flip Tamm-Dancoff excitations from density-fitted 3-center factors. */
int gdft_exg_sfdf(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt,
                                   int nthreads, float xfrac, const float *facs,
                                   const float *alpha_occ, const float *beta_virt,
                                   const float *alpha_e, const float *beta_e,
                                   float *out_e, float *out_amps) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, oo = o_a * o_a, vv = v_b * v_b;
    float *alpha_blk = gdft_take((size_t)(naux * oo) * sizeof(float));
    float *beta_blk = gdft_take((size_t)(naux * vv) * sizeof(float));
    float *t4 = gdft_take((size_t)(oo * vv) * sizeof(float));

    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
    GDFT_SPAN_WORK("excited");
        const gdft_mark tmark = gdft_arena_mark();
        float *tmp_on = gdft_take((size_t)(o_a * n) * sizeof(float));
        float *tmp_vn = gdft_take((size_t)(v_b * n) * sizeof(float));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            const float *fp = facs + p * n2;
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o_a, n, n, 1.0F, alpha_occ, o_a, fp, n, 0.0F, tmp_on, n);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o_a, o_a, n, 1.0F, tmp_on, n, alpha_occ, o_a, 0.0F,
                        alpha_blk + p * oo, o_a);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v_b, n, n, 1.0F, beta_virt, v_b, fp, n, 0.0F, tmp_vn, n);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v_b, v_b, n, 1.0F, tmp_vn, n, beta_virt, v_b, 0.0F,
                        beta_blk + p * vv, v_b);
        }
        gdft_arena_free(tmark);
    }
    if (blas->set_threads) blas->set_threads(nthreads);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, oo, vv, naux, 1.0F, alpha_blk, oo, beta_blk, vv, 0.0F, t4, vv);
    const int info = exg_sf_solve(blas, o_a, v_b, cnt, nthreads, xfrac, t4, alpha_e, beta_e,
                                            out_e, out_amps);
    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return info;
}

/* Accumulate (+=) symmetrized state-to-state transition density for one spin channel. */
int gdft_exg_nacdm(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
                                         const float *occ, const float *virt,
                                         const float *amp1, const float *amp2, float *sym_trans) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (o == 0 || v == 0) return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    float *vv = gdft_take((size_t)(v * v) * sizeof(float));
    float *oo = gdft_take((size_t)(o * o) * sizeof(float));
    float *tmp_nv = gdft_take((size_t)(n * v) * sizeof(float));
    float *tmp_no = gdft_take((size_t)(n * o) * sizeof(float));

    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 0.5F, amp1, v, amp2, v, 0.0F, vv, v);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 0.5F, amp2, v, amp1, v, 1.0F, vv, v);

    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 0.5F, amp1, v, amp2, v, 0.0F, oo, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 0.5F, amp2, v, amp1, v, 1.0F, oo, o);

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0F, virt, v, vv, v, 0.0F, tmp_nv, v);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0F, tmp_nv, v, virt, v, 1.0F, sym_trans, n);

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0F, occ, o, oo, o, 0.0F, tmp_no, o);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, -1.0F, tmp_no, o, occ, o, 1.0F, sym_trans, n);

    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Contract symmetric transition density with bra core derivative and nuclear attraction derivative for one atom. */
int gdft_exg_nacatm(int64_t n, int64_t atom, float e_gap, const int64_t *ao_atm,
                                      const float *sym_trans, const float *core_dbra, const float *nuc_deriv,
                                      float *out_atom_3) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int64_t n2 = n * n;
    for (int axis = 0; axis < 3; axis++) {
        const float *cb = core_dbra + axis * n2;
        const float *nd = nuc_deriv + axis * n2;
        float acc = 0.0F;
        for (int64_t i = 0; i < n; i++) {
            const float *s_row = sym_trans + i * n;
            const float *nd_row = nd + i * n;
            const float *cb_row = cb + i * n;
            if (ao_atm[i] == atom) {
                for (int64_t j = 0; j < n; j++) {
                    acc += s_row[j] * (cb_row[j] + nd_row[j]);
                }
            } else {
                for (int64_t j = 0; j < n; j++) {
                    acc += s_row[j] * nd_row[j];
                }
            }
        }
        out_atom_3[axis] = (2.0F * acc) / e_gap;
    }
    return 0;
}

/* MO-space Coulomb contractions, response-product linear combinations, and factor projections in C. */


/* Project AO density-fitting factors (naux, n, n) into (B_oo, B_ov, B_vv) in parallel over p.
 * b_vv may be NULL if bvv is not cached. */
int gdft_mo_facs(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads,
                            const float *stor, const float *occ, const float *virt,
                            float *b_oo, float *b_ov, float *b_vv) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    if (naux <= 0 || n <= 0) return 0;
    const int need_o = (b_oo != NULL || b_ov != NULL);
    const int need_v = (b_vv != NULL);
    if (!need_o && !need_v) return 0;
    const int64_t m = (need_o ? o : 0) + (need_v ? v : 0);
    const gdft_mark outer = gdft_arena_mark();
    float *c_all = NULL;
    if (need_o && need_v) {
        c_all = gdft_take((size_t)(n * m) * sizeof(float));
        for (int64_t i = 0; i < n; i++) {
            memcpy(c_all + i * m, occ + i * o, (size_t)o * sizeof(float));
            memcpy(c_all + i * m + o, virt + i * v, (size_t)v * sizeof(float));
        }
    }
    const float *c_ptr = (need_o && need_v) ? c_all : (need_o ? occ : virt);
    enum { P_BLK = 8 };
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
    GDFT_SPAN_WORK("excited");
        const gdft_mark mark = gdft_arena_mark();
        float *half = gdft_take((size_t)(P_BLK * n * m) * sizeof(float));
#pragma omp for schedule(dynamic, 1)
        for (int64_t p0 = 0; p0 < naux; p0 += P_BLK) {
            const int64_t nb = naux - p0 < P_BLK ? naux - p0 : P_BLK;
            /* Batch nb symmetric B_p (nb*n, n) @ c_ptr (n, m) in one GEMM to read storage once. */
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, m, n, 1.0F, stor + p0 * n * n, n, c_ptr, m,
                        0.0F, half, m);
            for (int64_t k = 0; k < nb; k++) {
                const int64_t p = p0 + k;
                const float *hp = half + k * n * m;
                if (need_o && need_v) {
                    if (b_oo)
                        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0F, occ, o, hp, m, 0.0F,
                                    b_oo + p * o * o, o);
                    if (b_ov)
                        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0F, occ, o, hp + o, m, 0.0F,
                                    b_ov + p * o * v, v);
                    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0F, virt, v, hp + o, m, 0.0F,
                                b_vv + p * v * v, v);
                } else if (need_o) {
                    if (b_oo)
                        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0F, occ, o, hp, o, 0.0F,
                                    b_oo + p * o * o, o);
                    if (b_ov)
                        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0F, hp, o, virt, v, 0.0F,
                                    b_ov + p * o * v, v);
                } else {
                    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0F, virt, v, hp, v, 0.0F,
                                b_vv + p * v * v, v);
                }
            }
        }
        gdft_arena_free(mark);
    }
    gdft_arena_free(outer);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Compute MO-space Coulomb response for 1 or 2 spin channels:
 * fit = sum_s B_in[s] (naux, m_in[s]) @ T[s]^T (m_in[s], count)
 * out_a[s] = weight * fit^T @ B_out_a[s], and optionally out_b[s] = weight * fit^T @ B_out_b[s]. */
int gdft_mo_coul(const gdft_blas *blas, int64_t naux, int64_t cnt, int nchan, float wt, int nthreads,
                      const int64_t *m_in, const float *const *b_in, const float *const *trials,
                      const int64_t *m_a, const float *const *b_a, float *const *out_a,
                      const int64_t *m_b, const float *const *b_b, float *const *out_b) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    float *fit = gdft_take_zeros((size_t)(naux * cnt) * sizeof(float));
    for (int s = 0; s < nchan; s++) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, cnt, m_in[s], 1.0F, b_in[s], m_in[s], trials[s], m_in[s],
                    1.0F, fit, cnt);
    }
    for (int s = 0; s < nchan; s++) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, m_a[s], naux, wt, fit, cnt, b_a[s], m_a[s], 0.0F,
                    out_a[s], m_a[s]);
        if (out_b && b_b && m_b) {
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, m_b[s], naux, wt, fit, cnt, b_b[s], m_b[s], 0.0F,
                        out_b[s], m_b[s]);
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Fused response-product combination:
 * out[c, k] = gaps[k] * block[c, k] + cw * coul[c, k] + dw * dir[c, k] + tw * tr[c, k] + xw * xc[c, k]. */
int gdft_mo_comb(int64_t cnt, int64_t dim, int nthreads, const float *gaps, const float *blk,
                      float cw, const float *coul, float dw, const float *dir, float tw, const float *tr,
                      float xw, const float *xc, float *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const float *restrict b = blk + c * dim;
            const float *restrict cl = coul ? coul + c * dim : NULL;
            const float *restrict dr = dir ? dir + c * dim : NULL;
            const float *restrict tp = tr ? tr + c * dim : NULL;
            const float *restrict xp = xc ? xc + c * dim : NULL;
            float *restrict dst = out + c * dim;
#pragma omp simd
            for (int64_t k = 0; k < dim; k++) {
                float val = gaps[k] * b[k];
                if (cl) val += cw * cl[k];
                if (dr) val += dw * dr[k];
                if (tp) val += tw * tp[k];
                if (xp) val += xw * xp[k];
                dst[k] = val;
            }
        }
}
    return 0;
}

/* The (3, o v) MO block is built once; every state is then a single matrix product against it. */
int gdft_exg_tmom(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int64_t cnt, int nthreads,
                  const float *occ, const float *virt, const float *ints, int trans, const float *amps, float scl,
                  float *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (n <= 0 || o <= 0 || v <= 0 || cnt <= 0) return 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    float *half = gdft_take((size_t)(n * v) * sizeof(float));
    float *mo = gdft_take((size_t)(3 * o * v) * sizeof(float));
    for (int k = 0; k < 3; k++) {
        blas->sgemm(ROW_MAJOR, trans ? TRANS : NO_TRANS, NO_TRANS, n, v, n, 1.0F, ints + k * n * n, n, virt, v, 0.0F,
                    half, v);
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0F, occ, o, half, v, 0.0F, mo + k * o * v, v);
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, 3, o * v, scl, amps, o * v, mo, o * v, 0.0F, out, 3);
    gdft_arena_free(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}
