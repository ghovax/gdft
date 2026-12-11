#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stddef.h>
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
#include "gdft_la.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include "../integrals/df_pk.h"

/* Block-Davidson linear algebra for TD-DFT/TD-HF in single precision using BLAS, LAPACK, and gdft_arena. */

/* Orthonormalize directions (m, dim) against basis (k, dim) and each other in two rounds. */
int gdft_dav_orth(const gdft_blas *blas, int64_t m, int64_t k, int64_t dim, int nthreads, double tol,
    const double *dirs, const double *basis, double *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
    *out_cnt = 0;
    if (m <= 0 || dim <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *blk = gdft_take((size_t)(m * dim) * sizeof(double));
    double *ovlp = k > 0 ? gdft_take((size_t)(m * k) * sizeof(double)) : NULL;
    double *gram = gdft_take((size_t)(m * m) * sizeof(double));
    double *gram_d = gdft_take((size_t)(m * m) * sizeof(double));
    double *evals = gdft_take((size_t)m * sizeof(double));
    double *scl = gdft_take((size_t)(m * m) * sizeof(double));
    double *tmp = gdft_take((size_t)(m * dim) * sizeof(double));

    int64_t cur = m;
    for (int64_t i = 0; i < m; i++) {
        const double *restrict src = dirs + i * dim;
        double s = 0.0;
        for (int64_t j = 0; j < dim; j++)
            s += (double)src[j] * (double)src[j];
        const double inv = s > 1e-30 ? (double)(1.0 / sqrt(s)) : 1.0;
        double *restrict dst = blk + i * dim;
        for (int64_t j = 0; j < dim; j++)
            dst[j] = src[j] * inv;
    }

    for (int round = 0; round < 2 && cur > 0; round++) {
        if (k > 0) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cur, k, dim, 1.0, blk, dim, basis, dim, 0.0, ovlp, k);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cur, dim, k, -1.0, ovlp, k, basis, dim, 1.0, blk, dim);
        }
        int64_t kept_norm = 0;
        for (int64_t i = 0; i < cur; i++) {
            const double *restrict row = blk + i * dim;
            double s = 0.0;
            for (int64_t j = 0; j < dim; j++)
                s += (double)row[j] * (double)row[j];
            const double norm = (double)sqrt(s);
            if (norm > tol) {
                const double inv = 1.0 / norm;
                double *restrict dst = blk + kept_norm * dim;
                for (int64_t j = 0; j < dim; j++)
                    dst[j] = row[j] * inv;
                kept_norm++;
            }
        }
        cur = kept_norm;
        if (cur == 0)
            break;
        blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, cur, dim, 1.0, blk, dim, 0.0, gram, cur);
        for (int64_t i = 0; i < cur; i++)
            for (int64_t j = 0; j <= i; j++)
                gram_d[i * cur + j] = (double)gram[i * cur + j];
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
                for (int64_t j = 0; j < cur; j++)
                    scl[kept_eig * cur + j] = (double)(gram_d[i * cur + j] * inv);
                kept_eig++;
            }
        }
        if (kept_eig == 0) {
            cur = 0;
            break;
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, kept_eig, dim, cur, 1.0, scl, cur, blk, dim, 0.0, tmp, dim);
        memcpy(blk, tmp, (size_t)(kept_eig * dim) * sizeof(double));
        cur = kept_eig;
    }
    if (cur > 0)
        memcpy(out, blk, (size_t)(cur * dim) * sizeof(double));
    *out_cnt = cur;
    (void)nthreads;
    gdft_arena_free(mark);
    return 0;
}

/* Rayleigh-Ritz for Tamm-Dancoff: A X = w X. */
int gdft_dav_tda(const gdft_blas *blas, int64_t size, int64_t dim, int64_t blk, int nthreads,
    const double *basis, const double *image, double *energies, double *coeff, double *vecs,
    double *res) {
    GDFT_SPAN_FN("excited");
    (void)nthreads;
    GDFT_SPAN_N("dim", dim);
    const gdft_mark mark = gdft_arena_mark();
    double *red = gdft_take((size_t)(size * size) * sizeof(double));
    double *red_d = gdft_take((size_t)(size * size) * sizeof(double));
    double *evals = gdft_take((size_t)size * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, size, size, dim, 1.0, basis, dim, image, dim, 0.0, red, size);
    for (int64_t i = 0; i < size; i++)
        for (int64_t j = 0; j <= i; j++)
            red_d[i * size + j] = 0.5 * ((double)red[i * size + j] + (double)red[j * size + i]);
    if (gdft_eigh(blas, size, red_d, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t k = 0; k < blk; k++) {
        energies[k] = (double)evals[k];
        for (int64_t i = 0; i < size; i++)
            coeff[i * blk + k] = (double)red_d[k * size + i];
    }
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0, coeff, blk, basis, dim, 0.0, vecs, dim);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0, coeff, blk, image, dim, 0.0, res, dim);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < blk; k++) {
            const double e = energies[k];
            double *restrict v = vecs + k * dim;
            double *restrict r = res + k * dim;
            double s = 0.0;
            for (int64_t j = 0; j < dim; j++)
                s += (double)v[j] * (double)v[j];
            double inv = s > 1e-30 ? 1.0 / sqrt(s) : 1.0;
            double s2 = 0.0;
            for (int64_t j = 0; j < dim; j++) {
                const double vj = (double)((double)v[j] * inv);
                s2 += (double)vj * (double)vj;
            }
            if (s2 > 1e-30)
                inv /= sqrt(s2);
            const double inv_f = (double)inv;
            for (int64_t j = 0; j < dim; j++) {
                v[j] = (double)((double)v[j] * inv);
                r[j] = r[j] * inv_f - e * v[j];
            }
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Compute diagonally preconditioned correction vectors for unconverged roots. */
int gdft_dav_corr(int64_t blk, int64_t dim, int paired, int nthreads, double flr_val,
    const double *energies, const int8_t *pending, const double *gaps,
    const double *res0, const double *res1, double *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("dim", dim);
    int64_t p_cnt = 0;
    for (int64_t k = 0; k < blk; k++)
        if (pending[k])
            p_cnt++;
    if (p_cnt == 0) {
        *out_cnt = 0;
        return 0;
    }
    if (!paired) {
        int64_t row = 0;
        for (int64_t k = 0; k < blk; k++) {
            if (!pending[k])
                continue;
            const double e = energies[k];
            const double *restrict r = res0 + k * dim;
            double *restrict dst = out + row * dim;
#pragma omp parallel num_threads(nthreads)
            {
                GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
                for (int64_t j = 0; j < dim; j++) {
                    double d = gaps[j] - e;
                    if (fabs(d) < flr_val)
                        d = copysign(flr_val, d);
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
        if (!pending[k])
            continue;
        const double *restrict rp = res0 + k * dim;
        const double *restrict rm = res1 + k * dim;
        double np = 0.0, nm = 0.0;
        const int nth_n = nthreads > 1 ? (int)nthreads : 1;
        const gdft_mark nmark = gdft_arena_mark();
        double *norm_pad = gdft_take_zeros((size_t)(nth_n * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_n)
        {
            GDFT_SPAN_WORK("excited");
            double np_mine = 0.0, nm_mine = 0.0;
#pragma omp for schedule(static) nowait
            for (int64_t j = 0; j < dim; j++) {
                np_mine += (double)rp[j] * (double)rp[j];
                nm_mine += (double)rm[j] * (double)rm[j];
            }
            const int tid = (int)THREAD_ID();
            norm_pad[tid * 8] = np_mine;
            norm_pad[tid * 8 + 1] = nm_mine;
        }
        for (int t = 0; t < nth_n; t++) {
            np += norm_pad[t * 8];
            nm += norm_pad[t * 8 + 1];
        }
        gdft_arena_free(nmark);
        np = sqrt(np);
        nm = sqrt(nm);
        const int keep_p = np >= 0.5 * nm;
        const int keep_m = nm >= 0.5 * np;
        const double e = energies[k];
        double *restrict dst_p = keep_p ? out + (row++) * dim : NULL;
        double *restrict dst_m = keep_m ? out + (row++) * dim : NULL;
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
            for (int64_t j = 0; j < dim; j++) {
                const double g = gaps[j];
                double dg = g - e;
                if (fabs(dg) < flr_val)
                    dg = copysign(flr_val, dg);
                const double sp = g + e > flr_val ? g + e : flr_val;
                const double inv = 1.0 / (dg * sp);
                if (dst_p)
                    dst_p[j] = (g * rp[j] + e * rm[j]) * inv;
                if (dst_m)
                    dst_m[j] = (e * rp[j] + g * rm[j]) * inv;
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
    const double *basis, const double *img_sum, const double *img_diff,
    double *e, double *plus_coeff, double *minus_coeff,
    double *plus, double *minus, double *res_plus, double *res_minus) {
    GDFT_SPAN_FN("excited");
    (void)nthreads;
    GDFT_SPAN_N("dim", dim);
    const gdft_mark mark = gdft_arena_mark();
    double *rsum_f = gdft_take((size_t)(size * size) * sizeof(double));
    double *rdiff_f = gdft_take((size_t)(size * size) * sizeof(double));
    double *p_mat = gdft_take((size_t)(size * size) * sizeof(double));
    double *l_mat = gdft_take((size_t)(size * size) * sizeof(double));
    double *l_inv_t = gdft_take((size_t)(size * size) * sizeof(double));
    double *tmp = gdft_take((size_t)(size * size) * sizeof(double));
    double *m_mat = gdft_take((size_t)(size * size) * sizeof(double));
    double *evals = gdft_take((size_t)size * sizeof(double));

    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, size, size, dim, 1.0, basis, dim, img_sum, dim, 0.0, rsum_f, size);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, size, size, dim, 1.0, basis, dim, img_diff, dim, 0.0, rdiff_f, size);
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
    /* Skip genuine RPA instabilities (evals <= -1e-5), retaining numerical Goldstone zero-modes. */
    int64_t pos = 0;
    while (pos < size && evals[pos] <= -1e-5)
        pos++;
    if (size - pos < blk) {
        gdft_arena_free(mark);
        return 2;
    }
    /* plus_coeff = L @ rotations[:block] / sqrt(sqrt(evals)) ; minus_coeff = L^{-T} @ rotations[:block] * sqrt(sqrt(evals)) */
    /* Note: gdft_eigh stores eigenvectors as ROWS of m_mat, so rotations[i, k] = m_mat[k, i]. */
    for (int64_t k = 0; k < blk; k++) {
        const int64_t r = pos + k;
        const double ev = evals[r] > 1e-12 ? evals[r] : 1e-12;
        const double sc = sqrt(sqrt(ev));
        const double inv_sc = 1.0 / sc;
        for (int64_t i = 0; i < size; i++) {
            double sp = 0.0, sm = 0.0;
            for (int64_t j = 0; j <= i; j++)
                sp += l_mat[i * size + j] * m_mat[r * size + j];
            for (int64_t j = i; j < size; j++)
                sm += l_inv_t[j * size + i] * m_mat[r * size + j];
            plus_coeff[i * blk + k] = (double)(sp * inv_sc);
            minus_coeff[i * blk + k] = (double)(sm * sc);
        }
    }

    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0, plus_coeff, blk, basis, dim, 0.0, plus, dim);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0, minus_coeff, blk, basis, dim, 0.0, minus, dim);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0, plus_coeff, blk, img_sum, dim, 0.0, res_plus,
        dim);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, blk, dim, size, 1.0, minus_coeff, blk, img_diff, dim, 0.0, res_minus,
        dim);

#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < blk; k++) {
            double *restrict p = plus + k * dim;
            double *restrict m = minus + k * dim;
            double *restrict rp = res_plus + k * dim;
            double *restrict rm = res_minus + k * dim;
            double num = 0.0, den = 0.0;
            for (int64_t j = 0; j < dim; j++) {
                num += (double)p[j] * (double)rp[j] + (double)m[j] * (double)rm[j];
                den += (double)p[j] * (double)m[j];
            }
            double inv = den > 1e-30 ? 1.0 / sqrt(den) : 1.0;
            double den2 = 0.0;
            for (int64_t j = 0; j < dim; j++)
                den2 += (double)((double)((double)p[j] * inv)) * (double)((double)((double)m[j] * inv));
            if (den2 > 1e-30)
                inv /= sqrt(den2);
            if (evals[pos + k] <= 1e-12) {
                e[k] = 0.0;
                memset(rp, 0, (size_t)dim * sizeof(double));
                memset(rm, 0, (size_t)dim * sizeof(double));
                continue;
            }
            const double e_d = num / (2.0 * den);
            e[k] = (double)e_d;
            for (int64_t j = 0; j < dim; j++) {
                const double pj = (double)p[j] * inv;
                const double mj = (double)m[j] * inv;
                p[j] = (double)pj;
                m[j] = (double)mj;
                rp[j] = (double)((double)rp[j] * inv - e_d * mj);
                rm[j] = (double)((double)rm[j] * inv - e_d * pj);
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
    const double *left, const double *trial, int trial_trans, const double *right,
    const double *full, const double *virt_, int64_t n, int64_t chunk, int nthreads,
    double *res) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    if (cnt == 0 || naux == 0) {
        memset(res, 0, (size_t)(cnt * o * v) * sizeof(double));
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const size_t size = (size_t)(cnt * o * v);
    const int64_t bat_cap = cnt < TRIAL_BATCH ? cnt : TRIAL_BATCH;
    int failed = 0;
    double *parts = gdft_scr(5, (size_t)nthreads * size * sizeof(double));
    double *trial_pack = gdft_scr(6, (size_t)(x * cnt * y) * sizeof(double));
    if (!parts || !trial_pack) {
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
        memset(parts + (size_t)THREAD_ID() * size, 0, (size_t)size * sizeof(double));
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const double *tc = trial + c * x * y;
            if (!trial_trans) {
                for (int64_t i = 0; i < x; i++)
                    memcpy(trial_pack + (i * cnt + c) * y, tc + i * y, (size_t)y * sizeof(double));
            } else {
                for (int64_t i = 0; i < x; i++)
                    for (int64_t j = 0; j < y; j++)
                        trial_pack[(i * cnt + c) * y + j] = tc[j * x + i];
            }
        }
    }
#ifdef __EMSCRIPTEN__
    /* not a reduction clause: LLVM crashes generating one for 64-bit WebAssembly */
    int *const failp = &failed;
    _Pragma("omp parallel num_threads(nthreads)")
#else
    _Pragma("omp parallel num_threads(nthreads) reduction(| : failed)")
#endif
    {
#ifdef __EMSCRIPTEN__
        int failed = 0;
#else
#endif
        double *half = gdft_scr(0, (size_t)(bat_cap * o * chunk * y) * sizeof(double));
        double *tmp = gdft_scr(1, (size_t)(o * bat_cap * y) * sizeof(double));
        double *built = full ? gdft_scr(2, (size_t)(chunk * y * v) * sizeof(double)) : NULL;
        double *h0 = full ? gdft_scr(3, (size_t)(n * v) * sizeof(double)) : NULL;
        double *mine = parts + (size_t)thr_idx() * size;
        failed = !half || !tmp || (full && (!built || !h0));
        int chk0 = 1;
        _Pragma("omp for schedule(dynamic, 1)") for (int64_t start = 0; start < naux; start += chunk) {
            if (failed)
                continue;
            const int64_t nb = naux - start < chunk ? naux - start : chunk;
            const double *r = right ? right + start * y * v : built;
            const double beta = chk0 ? 0.0 : 1.0;
            chk0 = 0;
            if (full)
                for (int64_t p = 0; p < nb; p++) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1, full + (start + p) * n * n, n, virt_, v,
                        0, h0, v);
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1, virt_, v, h0, v, 0, built + p * v * v, v);
                }
            for (int64_t c0 = 0; c0 < cnt; c0 += bat_cap) {
                const int64_t cb = cnt - c0 < bat_cap ? cnt - c0 : bat_cap;
                for (int64_t p = 0; p < nb; p++) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cb * y, x, 1, left + (start + p) * o * x, x,
                        trial_pack + c0 * y, cnt * y, 0, tmp, cb * y);
                    for (int64_t c = 0; c < cb; c++)
                        for (int64_t i = 0; i < o; i++)
                            memcpy(half + ((c * o + i) * nb + p) * y, tmp + (i * cb + c) * y, (size_t)y * sizeof(double));
                }
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cb * o, v, nb * y, 1, half, nb * y, r, v, beta,
                    mine + c0 * o * v, v);
            }
        }
#ifdef __EMSCRIPTEN__
#pragma omp atomic
        *failp |= failed;
#else
#endif
    }
    if (!failed)
        freduce(res, parts, (int64_t)size, nthreads);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* Excited-state gradient contractions, Z-vector/Lagrangian assembly, and extension kernels in C. */

/* Build per-spin unrelaxed MO blocks, unrelaxed AO difference density, and symmetric/antisymmetric transition densities. */
int gdft_exg_chblk(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
    const double *occ, const double *virt, const double *exc, const double *deexc,
    double *p_oo, double *p_vv, double *unrel, double *sym_tr, double *asym_tr) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int64_t n2 = n * n;
    if (o == 0 || v == 0) {
        if (o > 0)
            memset(p_oo, 0, (size_t)(o * o) * sizeof(double));
        if (v > 0)
            memset(p_vv, 0, (size_t)(v * v) * sizeof(double));
        memset(unrel, 0, (size_t)n2 * sizeof(double));
        memset(sym_tr, 0, (size_t)n2 * sizeof(double));
        memset(asym_tr, 0, (size_t)n2 * sizeof(double));
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t ov = o * v;
    double *xp = gdft_take((size_t)ov * sizeof(double));
    double *xm = gdft_take((size_t)ov * sizeof(double));
    double *tmp_no = gdft_take((size_t)(n * o) * sizeof(double));
    double *tmp_nv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_nn = gdft_take((size_t)n2 * sizeof(double));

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
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, -1.0, exc, v, exc, v, 0.0, p_oo, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, -1.0, deexc, v, deexc, v, 1.0, p_oo, o);

    /* p_vv (v, v) = exc^T @ exc + deexc^T @ deexc */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0, exc, v, exc, v, 0.0, p_vv, v);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 1.0, deexc, v, deexc, v, 1.0, p_vv, v);

    /* unrel (n, n) = occ @ p_oo @ occ^T + virt @ p_vv @ virt^T */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, p_oo, o, 0.0, tmp_no, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, tmp_no, o, occ, o, 0.0, unrel, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0, virt, v, p_vv, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 1.0, unrel, n);

    /* sym_tr = occ @ xp @ virt^T + h.c. */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, occ, o, xp, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 0.0, tmp_nn, n);
    gdft_symz(n, tmp_nn, 1.0, 1.0, 0, sym_tr, nthreads);

    /* asym_tr = occ @ xm @ virt^T - h.c. */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, occ, o, xm, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 0.0, tmp_nn, n);
    gdft_symz(n, tmp_nn, 1.0, -1.0, 0, asym_tr, nthreads);

    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Assemble half_occ (n, o), half_virt (n, v), and Z-vector RHS (o, v) for one spin channel. The canonical Fock
 * matrix is diagonal in the molecular orbitals, so its terms vanish from the right-hand side and enter gdft_exg_w. */
int gdft_exg_zrhs(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
    const double *occ, const double *virt,
    const double *p_oo, const double *p_vv, const double *exc, const double *deexc,
    const double *vpot_unrel, const double *d3exc,
    const double *vpot_sym, const double *vpot_asym,
    double *half_occ, double *half_virt, double *rhs) {
    GDFT_SPAN_FN("excited");
    (void)p_oo;
    (void)p_vv;
    GDFT_SPAN_N("n", n);
    if (o == 0 || v == 0)
        return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, ov = o * v;
    double *xp = gdft_take((size_t)ov * sizeof(double));
    double *xm = gdft_take((size_t)ov * sizeof(double));
    double *vpot_sum = gdft_take((size_t)n2 * sizeof(double));
    double *tmp_no = gdft_take((size_t)(n * o) * sizeof(double));
    double *tmp_nv = gdft_take((size_t)(n * v) * sizeof(double));

#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < ov; k++) {
            xp[k] = exc[k] + deexc[k];
            xm[k] = exc[k] - deexc[k];
        }
#pragma omp for schedule(static) nowait
        for (int64_t k = 0; k < n2; k++) {
            vpot_sum[k] = vpot_unrel[k] + d3exc[k];
        }
    }

    /* half_occ = vpot_sum @ occ + 0.5 * vpot_sym @ virt @ xp^T + 0.5 * vpot_asym @ virt @ xm^T */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, vpot_sum, n, occ, o, 0.0, half_occ, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0, virt, v, xp, v, 0.0, tmp_no, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 0.5, vpot_sym, n, tmp_no, o, 1.0, half_occ, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0, virt, v, xm, v, 0.0, tmp_no, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 0.5, vpot_asym, n, tmp_no, o, 1.0, half_occ, o);

    /* half_virt = 0.5 * vpot_sym @ occ @ xp - 0.5 * vpot_asym @ occ @ xm */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, occ, o, xp, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 0.5, vpot_sym, n, tmp_nv, v, 0.0, half_virt, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, occ, o, xm, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, -0.5, vpot_asym, n, tmp_nv, v, 1.0, half_virt, v);

    /* rhs (o, v) = -(half_occ^T @ virt - occ^T @ half_virt) = occ^T @ half_virt - half_occ^T @ virt */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, half_virt, v, 0.0, rhs, v);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, -1.0, half_occ, o, virt, v, 1.0, rhs, v);

    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Build response_ao (n, n) = occ @ rot @ virt^T + h.c. and diff (n, n) = unrel + response_ao. */
int gdft_exg_zdm(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
    const double *occ, const double *virt, const double *rot, const double *unrel,
    double *resp_ao, double *diff) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int64_t n2 = n * n;
    if (o == 0 || v == 0) {
        memset(resp_ao, 0, (size_t)n2 * sizeof(double));
        memcpy(diff, unrel, (size_t)n2 * sizeof(double));
        return 0;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp_nv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_nn = gdft_take((size_t)n2 * sizeof(double));

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, occ, o, rot, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 0.0, tmp_nn, n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                const double val = tmp_nn[i * n + j] + tmp_nn[j * n + i];
                resp_ao[i * n + j] = val;
                diff[i * n + j] = unrel[i * n + j] + val;
            }
        }
    }

    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Accumulate (+=) one spin channel's contribution into energy_weighted (n, n). eps holds the o occupied and v virtual
 * orbital energies, which are the whole canonical Fock matrix in the molecular orbitals. */
int gdft_exg_w(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
    const double *eps, const double *occ, const double *virt, const double *p_oo,
    const double *p_vv, const double *rot, const double *half_occ,
    const double *half_virt, const double *vpot_resp,
    double *ew) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (o == 0 || v == 0)
        return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n;
    double *tot_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *tot_virt = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_no = gdft_take((size_t)(n * o) * sizeof(double));
    double *tmp_nv = gdft_take((size_t)(n * v) * sizeof(double));
    double *w_oo = gdft_take((size_t)(o * o) * sizeof(double));
    double *w_vv = gdft_take((size_t)(v * v) * sizeof(double));
    double *w_ov = gdft_take((size_t)(o * v) * sizeof(double));
    double *tmp_nn = gdft_take((size_t)n2 * sizeof(double));

    memcpy(tot_occ, half_occ, (size_t)(n * o) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, vpot_resp, n, occ, o, 1.0, tot_occ, o);

    memcpy(tot_virt, half_virt, (size_t)(n * v) * sizeof(double));

    /* w_oo = 0.5 * (occ^T @ tot_occ + tot_occ^T @ occ) */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tot_occ, o, 0.0, w_oo, o);
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            w_oo[i * o + j] += eps[i] * p_oo[i * o + j];
    gdft_symz(o, w_oo, 0.5, 1.0, 0, w_oo, nthreads);

    /* w_vv = 0.5 * (virt^T @ tot_virt + tot_virt^T @ virt) */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt, v, tot_virt, v, 0.0, w_vv, v);
    for (int64_t i = 0; i < v; i++)
        for (int64_t j = 0; j < v; j++)
            w_vv[i * v + j] += eps[o + i] * p_vv[i * v + j];
    gdft_symz(v, w_vv, 0.5, 1.0, 0, w_vv, nthreads);

    /* w_ov = occ^T @ tot_virt */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, tot_virt, v, 0.0, w_ov, v);
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            w_ov[i * v + a] += eps[i] * rot[i * v + a];

    /* energy_weighted += occ @ w_oo @ occ^T + virt @ w_vv @ virt^T + (occ @ w_ov @ virt^T + h.c.) */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, w_oo, o, 0.0, tmp_no, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, tmp_no, o, occ, o, 1.0, ew, n);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0, virt, v, w_vv, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 1.0, ew, n);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, occ, o, w_ov, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 0.0, tmp_nn, n);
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
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Contract one-electron derivative matrices with total_diff and energy_weighted and group by atom. */
int gdft_exg_1e(int64_t n, int64_t natoms, int nthreads,
    const double *core_deriv, const double *ovlp_deriv,
    const double *tot_diff, const double *ew,
    const int64_t *ao_atm, double *grad) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natoms", natoms);
    const int64_t n2 = n * n;
    const int64_t gsize = natoms * 3;
    const gdft_mark mark = gdft_arena_mark();
    double *parts = gdft_take_zeros((size_t)(nthreads * gsize) * sizeof(double));

#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
        const int tid = THREAD_ID();
        double *loc = parts + tid * gsize;
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n; i++) {
            const int64_t atom = ao_atm[i];
            const double *d_row = tot_diff + i * n;
            const double *w_row = ew + i * n;
            for (int x = 0; x < 3; x++) {
                const double *c_row = core_deriv + x * n2 + i * n;
                const double *s_row = ovlp_deriv + x * n2 + i * n;
                double acc = 0.0;
#pragma omp simd reduction(+ : acc)
                for (int64_t j = 0; j < n; j++) {
                    acc += -2.0 * c_row[j] * d_row[j] + 2.0 * s_row[j] * w_row[j];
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
void gdft_exg_jwts(int64_t naux, int64_t n, int nthreads, const double *c_g, const double *c_d, const double *c_t,
    const double *dens, const double *diff, const double *sym_trans, double *three_ctr, double *metric) {
    GDFT_SPAN_FN("excited");
    (void)nthreads;
    const int64_t n2 = n * n;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < naux; p++) {
            const double gp = c_g[p], dp = c_d[p];
            const double tp = c_t ? c_t[p] : 0.0;
            double *restrict m_row = metric + p * naux;
            for (int64_t q = 0; q < naux; q++) {
                double mv = gp * c_d[q] + dp * c_g[q];
                if (c_t)
                    mv += tp * c_t[q];
                m_row[q] += mv;
            }
            double *restrict tc_p = three_ctr + p * n2;
#pragma omp simd
            for (int64_t k = 0; k < n2; k++) {
                double tv = gp * diff[k] + dp * dens[k];
                if (c_t)
                    tv += tp * sym_trans[k];
                tc_p[k] += tv;
            }
        }
    }
}

#include "../integrals/df_pk.h"

static void exg_df_dot(const gdft_blas *blas, int64_t nfit, int64_t n, int nthreads,
    const gdft_df_store *store, const double *mat, double *out) {
    (void)nthreads;
    const int64_t n2 = n * n;
    if (!gdft_df_store_is_pk(store)) {
        const double *facs = gdft_df_store_dense(store);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, 1, n2, 1.0, facs, n2, mat, 1, 0.0, out, 1);
        return;
    }
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0)
        return;
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
        const gdft_mark tmark = gdft_arena_mark();
        double *bfull = gdft_take((size_t)n2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            gdft_df_pk_unpack_one(store, p, bfull);
            double acc = 0.0;
            for (int64_t e = 0; e < n2; e++)
                acc += bfull[e] * mat[e];
            out[p] = acc;
        }
        gdft_arena_free(tmark);
    }
}

static void exg_df_half(const gdft_blas *blas, int64_t nfit, int64_t n, int64_t ncol, int nthreads,
    const gdft_df_store *store, const double *mat, double *half) {
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (!gdft_df_store_is_pk(store)) {
        const double *facs = gdft_df_store_dense(store);
        if (blas->set_threads)
            blas->set_threads(nthreads);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit * n, ncol, n, 1.0, facs, n, mat, ncol, 0.0, half, ncol);
        if (blas->set_threads && saved > 0)
            blas->set_threads(saved);
        return;
    }
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0)
        return;
    const int64_t n2 = n * n;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
        const gdft_mark tmark = gdft_arena_mark();
        double *bfull = gdft_take((size_t)n2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < nfit; p++) {
            gdft_df_pk_unpack_one(store, p, bfull);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, ncol, n, 1.0, bfull, n, mat, ncol, 0.0,
                half + p * n * ncol, ncol);
        }
        gdft_arena_free(tmark);
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
}

int gdft_exg_dfjw_store(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads,
    const gdft_df_store *facs, const double *inv_root,
    const double *dens, const double *diff, const double *sym_trans,
    double *three_ctr, double *metric) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)nfit * sizeof(double));
    double *c_g = gdft_take((size_t)naux * sizeof(double));
    double *c_d = gdft_take((size_t)naux * sizeof(double));
    double *c_t = sym_trans ? gdft_take((size_t)naux * sizeof(double)) : NULL;

    exg_df_dot(blas, nfit, n, nthreads, facs, dens, tmp);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0, inv_root, nfit, tmp, 1, 0.0, c_g, 1);

    exg_df_dot(blas, nfit, n, nthreads, facs, diff, tmp);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0, inv_root, nfit, tmp, 1, 0.0, c_d, 1);

    if (sym_trans) {
        exg_df_dot(blas, nfit, n, nthreads, facs, sym_trans, tmp);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0, inv_root, nfit, tmp, 1, 0.0, c_t, 1);
    }

    gdft_exg_jwts(naux, n, nthreads, c_g, c_d, c_t, dens, diff, sym_trans, three_ctr, metric);
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

static void exg_dfk_pair(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads,
    const gdft_df_store *facs, const double *inv_root,
    const double *b0, int64_t wb0, const double *k0, int64_t wk0,
    const double *b1, int64_t wb1, const double *k1, int64_t wk1,
    double coeff, double *three_ctr, double *metric) {
    if (wb0 == 0 || wk0 == 0 || wb1 == 0 || wk1 == 0)
        return;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n;
    const int64_t m0 = wb0 * wk0, m1 = wb1 * wk1;
    const double *bs[2] = { b0, b1 };
    const double *ks[2] = { k0, k1 };
    const int64_t wbs[2] = { wb0, wb1 };
    const int64_t wks[2] = { wk0, wk1 };
    const int64_t ms[2] = { m0, m1 };
    double *df[2];
    const int saved_blas = blas->get_threads ? blas->get_threads() : 0;
    df[0] = gdft_take((size_t)(naux * m0) * sizeof(double));
    df[1] = gdft_take((size_t)(naux * m1) * sizeof(double));

    for (int side = 0; side < 2; side++) {
        const int64_t wb = wbs[side], wk = wks[side], m = ms[side];
        double *half = gdft_take((size_t)(nfit * n * wk) * sizeof(double));
        double *proj = gdft_take((size_t)(nfit * m) * sizeof(double));
        exg_df_half(blas, nfit, n, wk, nthreads, facs, ks[side], half);
        if (blas->set_threads)
            blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
            for (int64_t p = 0; p < nfit; p++) {
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, wb, wk, n, 1.0, bs[side], wb, half + p * n * wk, wk, 0.0,
                    proj + p * m, wk);
            }
        }
        if (blas->set_threads)
            blas->set_threads(nthreads);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, m, nfit, 1.0, inv_root, nfit, proj, m, 0.0, df[side], m);
    }

    /* metric += coeff * (fitted[0] @ fitted[1]^T + fitted[1] @ fitted[0]^T) */
    if (m0 == m1) {
        /* Note: m0 == m1 here (in practice always o*o). */
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, m0, coeff, df[0], m0, df[1], m1, 1.0, metric, naux);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, m0, coeff, df[1], m1, df[0], m0, 1.0, metric, naux);
    }

    for (int side = 0; side < 2; side++) {
        const int other = 1 - side;
        const int64_t wb = wbs[side], wk = wks[side];
        const int64_t owb = wbs[other], owk = wks[other];
        /* Note: owk == wk and owb == wb in all callers, or right has shape (naux * owb, n) via fitted[other] (naux*owb, owk) @ ks[side]^T (wk, n) */
        double *right = gdft_take((size_t)(naux * owb * n) * sizeof(double));
        if (blas->set_threads)
            blas->set_threads(nthreads);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux * owb, n, wk, 1.0, df[other], owk, ks[side], wk, 0.0, right, n);
        if (blas->set_threads)
            blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("excited");
            const gdft_mark tmark = gdft_arena_mark();
            double *blk = gdft_take((size_t)n2 * sizeof(double));
#pragma omp for schedule(static)
            for (int64_t p = 0; p < naux; p++) {
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, wb, 1.0, bs[side], wb, right + p * owb * n, n, 0.0,
                    blk, n);
                double *restrict tc_p = three_ctr + p * n2;
                const double half_c = 0.5 * coeff;
                for (int64_t i = 0; i < n; i++) {
                    for (int64_t j = 0; j < n; j++) {
                        tc_p[i * n + j] += half_c * (blk[i * n + j] + blk[j * n + i]);
                    }
                }
            }
            gdft_arena_free(tmark);
        }
    }

    if (blas->set_threads && saved_blas > 0)
        blas->set_threads(saved_blas);
    gdft_arena_free(mark);
}

/* Accumulate (+=) density-fitted exact-exchange weights for one spin channel. The like-amplitude terms contract the
 * occupied-occupied block against the block of the back-transformed amplitudes, (ij|ab) X_ia X_jb. */
int gdft_exg_dfjw(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int nthreads,
    const double *facs, const double *inv_root,
    const double *dens, const double *diff, const double *sym_trans,
    double *three_ctr, double *metric) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_exg_dfjw_store(blas, nfit, naux, n, nthreads, &s, inv_root, dens, diff, sym_trans, three_ctr, metric);
}

int gdft_exg_dfk_store(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v,
    int nthreads, double xfrac,
    const gdft_df_store *facs, const double *inv_root,
    const double *occ, const double *virt, const double *diff,
    const double *exc, const double *deexc, int has_deexc,
    double *three_ctr, double *metric) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    if (o == 0)
        return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, no = n * o;

    double *half_occ = gdft_take((size_t)(nfit * no) * sizeof(double));
    double *df_occ = gdft_take((size_t)(naux * no) * sizeof(double));
    double *diff_occ = gdft_take((size_t)(nfit * no) * sizeof(double));
    double *df_diff = gdft_take((size_t)(naux * no) * sizeof(double));

    exg_df_half(blas, nfit, n, o, nthreads, facs, occ, half_occ);
    if (blas->set_threads)
        blas->set_threads(nthreads);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, no, nfit, 1.0, inv_root, nfit, half_occ, no, 0.0, df_occ, no);

    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < nfit; p++) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, diff, n, half_occ + p * no, o, 0.0,
                diff_occ + p * no, o);
        }
    }
    if (blas->set_threads)
        blas->set_threads(nthreads);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, no, nfit, 1.0, inv_root, nfit, diff_occ, no, 0.0, df_diff, no);

    const double gc = -xfrac;
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, no, gc, df_occ, no, df_diff, no, 1.0, metric, naux);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, no, gc, df_diff, no, df_occ, no, 1.0, metric, naux);

    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
        const gdft_mark tmark = gdft_arena_mark();
        double *pw = gdft_take((size_t)n2 * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, df_diff + p * no, o, occ, o, 0.0, pw, n);
            double *restrict tc_p = three_ctr + p * n2;
            for (int64_t i = 0; i < n; i++) {
                for (int64_t j = 0; j < n; j++) {
                    tc_p[i * n + j] += gc * (pw[i * n + j] + pw[j * n + i]);
                }
            }
        }
        gdft_arena_free(tmark);
    }

    if (v > 0) {
        double *exc_virt = gdft_take((size_t)no * sizeof(double));
        if (blas->set_threads)
            blas->set_threads(nthreads);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0, virt, v, exc, v, 0.0, exc_virt, o);
        exg_dfk_pair(blas, nfit, naux, n, nthreads, facs, inv_root,
            occ, o, occ, o, exc_virt, o, exc_virt, o,
            -xfrac, three_ctr, metric);
        if (has_deexc) {
            double *deexc_virt = gdft_take((size_t)no * sizeof(double));
            if (blas->set_threads)
                blas->set_threads(nthreads);
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, o, v, 1.0, virt, v, deexc, v, 0.0, deexc_virt, o);
            exg_dfk_pair(blas, nfit, naux, n, nthreads, facs, inv_root,
                occ, o, occ, o, deexc_virt, o, deexc_virt, o,
                -xfrac, three_ctr, metric);
            exg_dfk_pair(blas, nfit, naux, n, nthreads, facs, inv_root,
                exc_virt, o, occ, o, occ, o, deexc_virt, o,
                -2.0 * xfrac, three_ctr, metric);
        }
    }

    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

typedef struct {
    const gdft_blas *blas;
    int64_t o_a, v_b;
    int nthreads;
    double xfrac;
    const double *t4;
    const double *alpha_e, *beta_e;
} exg_sfconv_ctx;

static int exg_sfconv_mv(void *vctx, int64_t nvec, const double *x, double *ax) {
    const exg_sfconv_ctx *ctx = (const exg_sfconv_ctx *)vctx;
    const int64_t o_a = ctx->o_a, v_b = ctx->v_b, dim = o_a * v_b, vv = v_b * v_b;
    const double xfrac = ctx->xfrac;
    const double *t4 = ctx->t4, *ae = ctx->alpha_e, *be = ctx->beta_e;
#pragma omp parallel num_threads(ctx->nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static)
        for (int64_t kv = 0; kv < nvec * dim; kv++) {
            const int64_t k = kv / dim;
            const int64_t row = kv - k * dim;
            const int64_t i = row / v_b, a = row - i * v_b;
            const double *xk = x + k * dim;
            double acc = (be[a] - ae[i]) * xk[row];
            for (int64_t j = 0; j < o_a; j++) {
                const double *t_ij = t4 + (i * o_a + j) * vv;
                const double *t_ji = t4 + (j * o_a + i) * vv;
                const double *xj = xk + j * v_b;
                double s = 0.0;
                for (int64_t b = 0; b < v_b; b++)
                    s += 0.5 * (t_ij[b * v_b + a] + t_ji[a * v_b + b]) * xj[b];
                acc -= xfrac * s;
            }
            ax[kv] = acc;
        }
    }
    return 0;
}

typedef struct {
    const gdft_blas *blas;
    int64_t naux, o_a, v_b;
    int nthreads;
    double xfrac;
    const double *alpha_blk, *beta_blk;
    const double *alpha_e, *beta_e;
} exg_sfdf_ctx;

static int exg_sfdf_mv(void *vctx, int64_t nvec, const double *x, double *ax) {
    const exg_sfdf_ctx *ctx = (const exg_sfdf_ctx *)vctx;
    const gdft_blas *blas = ctx->blas;
    const int64_t naux = ctx->naux, o_a = ctx->o_a, v_b = ctx->v_b;
    const int64_t dim = o_a * v_b, oo = o_a * o_a, vv = v_b * v_b;
    const double xfrac = ctx->xfrac;
    const double *ae = ctx->alpha_e, *be = ctx->beta_e;

    for (int64_t k = 0; k < nvec; k++) {
        const double *xk = x + k * dim;
        double *yk = ax + k * dim;
        for (int64_t i = 0; i < o_a; i++) {
            const double ei = ae[i];
            for (int64_t a = 0; a < v_b; a++)
                yk[i * v_b + a] = (be[a] - ei) * xk[i * v_b + a];
        }
    }
    if (xfrac == 0.0 || naux <= 0)
        return 0;

    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int bad = 0;
#pragma omp parallel num_threads(ctx->nthreads) reduction(| : bad)
    {
        GDFT_SPAN_WORK("excited");
        const gdft_mark tm = gdft_arena_mark();
        double *tmp_ov = gdft_take((size_t)dim * sizeof(double));
        double *y_loc = gdft_take_zeros((size_t)(nvec * dim) * sizeof(double));
        const int ok = (tmp_ov != NULL && y_loc != NULL);
        if (!ok)
            bad = 1;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (!ok)
                continue;
            const double *bp_oo = ctx->alpha_blk + p * oo;
            const double *bp_vv = ctx->beta_blk + p * vv;
            for (int64_t k = 0; k < nvec; k++) {
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o_a, v_b, o_a, 1.0,
                    bp_oo, o_a, x + k * dim, v_b, 0.0, tmp_ov, v_b);
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o_a, v_b, v_b, -xfrac,
                    tmp_ov, v_b, bp_vv, v_b, 1.0, y_loc + k * dim, v_b);
            }
        }
        if (ok) {
#pragma omp critical
            {
                for (int64_t idx = 0; idx < nvec * dim; idx++)
                    ax[idx] += y_loc[idx];
            }
        }
        gdft_arena_free(tm);
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    return bad ? -1 : 0;
}

static int exg_sf_dav_run(const gdft_blas *blas, int64_t dim, int64_t cnt, int nthreads,
    gdft_matvec_fn mv, void *ctx, const double *diag, double *out_e, double *out_amps) {
    const int64_t ns = cnt < dim ? cnt : dim;
    int64_t nt = ns + 4 < dim ? ns + 4 : dim;
    int64_t maxsub = ns * 16 > 64 ? ns * 16 : 64;
    if (maxsub > dim)
        maxsub = dim;
    if (maxsub < nt)
        maxsub = nt;
    const gdft_dav_cfg cfg = {
        .nroots = ns,
        .ntrack = nt,
        .maxsub = maxsub,
        .maxit = 128,
        .tol = 1e-10,
        .precond_flr = 1e-4,
        .orth_tol = 1e-12,
        .probe_tol = 0.0,
        .use_max_norm = 0,
        .nthreads = nthreads > 0 ? nthreads : 1,
        .on_iter = NULL,
        .on_iter_ctx = NULL,
    };
    int nconv = 0;
    const int rc = gdft_krylov_davidson(blas, dim, mv, ctx, diag, NULL, 0, &cfg, out_e, out_amps, NULL, &nconv);
    return (rc == 0 && nconv >= ns) ? 0 : -1;
}

static int exg_sf_solve(const gdft_blas *blas, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads,
    double xfrac, const double *t4, const double *alpha_e, const double *beta_e,
    double *out_e, double *out_amps) {
    const int64_t dim = o_a * v_b;
    const int64_t vv = v_b * v_b;
    const gdft_mark mark = gdft_arena_mark();
    double *diag = gdft_take((size_t)dim * sizeof(double));
    if (!diag) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < o_a; i++)
        for (int64_t a = 0; a < v_b; a++)
            diag[i * v_b + a] = beta_e[a] - alpha_e[i] - xfrac * t4[(i * o_a + i) * vv + a * v_b + a];
    exg_sfconv_ctx ctx = { blas, o_a, v_b, nthreads > 0 ? nthreads : 1, xfrac, t4, alpha_e, beta_e };
    const int info = exg_sf_dav_run(blas, dim, cnt, nthreads, exg_sfconv_mv, &ctx, diag, out_e, out_amps);
    gdft_arena_free(mark);
    return info;
}

/* Spin-flip Tamm-Dancoff excitations from conventional 4-index ERIs. */
int gdft_exg_sfconv(const gdft_blas *blas, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt, int nthreads,
    double xfrac, const double *eri, const double *alpha_occ,
    const double *beta_virt, const double *alpha_e, const double *beta_e,
    double *out_e, double *out_amps) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, n3 = n2 * n, vv = v_b * v_b;
    double *t1 = gdft_take((size_t)(n3 * v_b) * sizeof(double));
    double *t2 = gdft_take((size_t)(n2 * vv) * sizeof(double));
    double *t3 = gdft_take((size_t)(o_a * n * vv) * sizeof(double));
    double *t4 = gdft_take((size_t)(o_a * o_a * vv) * sizeof(double));

    if (blas->set_threads)
        blas->set_threads(nthreads);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n3, v_b, n, 1.0, eri, n, beta_virt, v_b, 0.0, t1, v_b);
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t mn = 0; mn < n2; mn++) {
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v_b, v_b, n, 1.0, beta_virt, v_b, t1 + mn * n * v_b, v_b, 0.0,
                t2 + mn * vv, v_b);
        }
    }
    if (blas->set_threads)
        blas->set_threads(nthreads);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o_a, n * vv, n, 1.0, alpha_occ, o_a, t2, n * vv, 0.0, t3, n * vv);
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < o_a; i++) {
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o_a, vv, n, 1.0, alpha_occ, o_a, t3 + i * n * vv, vv, 0.0,
                t4 + i * o_a * vv, vv);
        }
    }
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const int info = exg_sf_solve(blas, o_a, v_b, cnt, nthreads, xfrac, t4, alpha_e, beta_e,
        out_e, out_amps);
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return info;
}

int gdft_exg_dfk(const gdft_blas *blas, int64_t nfit, int64_t naux, int64_t n, int64_t o, int64_t v,
    int nthreads, double xfrac,
    const double *facs, const double *inv_root,
    const double *occ, const double *virt, const double *diff,
    const double *exc, const double *deexc, int has_deexc,
    double *three_ctr, double *metric) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_exg_dfk_store(blas, nfit, naux, n, o, v, nthreads, xfrac, &s, inv_root, occ, virt, diff,
        exc, deexc, has_deexc, three_ctr, metric);
}

/* Spin-flip Tamm-Dancoff excitations from density-fitted 3-center factors. */
int gdft_exg_sfdf_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt,
    int nthreads, double xfrac, const gdft_df_store *store,
    const double *alpha_occ, const double *beta_virt,
    const double *alpha_e, const double *beta_e,
    double *out_e, double *out_amps) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n2 = n * n, oo = o_a * o_a, vv = v_b * v_b, dim = o_a * v_b;
    double *alpha_blk = gdft_take((size_t)(naux * oo) * sizeof(double));
    double *beta_blk = gdft_take((size_t)(naux * vv) * sizeof(double));
    double *diag = gdft_take((size_t)dim * sizeof(double));
    if (!alpha_blk || !beta_blk || !diag) {
        gdft_arena_free(mark);
        return -1;
    }

    if (blas->set_threads)
        blas->set_threads(1);
    int bad = 0;
#pragma omp parallel num_threads(nthreads) reduction(| : bad)
    {
        GDFT_SPAN_WORK("excited");
        const gdft_mark tmark = gdft_arena_mark();
        const int is_pk = gdft_df_store_is_pk(store);
        const double *facs = gdft_df_store_dense(store);
        double *bfull = is_pk ? gdft_take((size_t)n2 * sizeof(double)) : NULL;
        double *tmp_on = gdft_take((size_t)(o_a * n) * sizeof(double));
        double *tmp_vn = gdft_take((size_t)(v_b * n) * sizeof(double));
        const int ok = ((!is_pk || bfull != NULL) && tmp_on != NULL && tmp_vn != NULL);
        if (!ok)
            bad = 1;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (!ok)
                continue;
            const double *fp = is_pk ? bfull : (facs + p * n2);
            if (is_pk)
                gdft_df_pk_unpack_one(store, p, bfull);
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o_a, n, n, 1.0, alpha_occ, o_a, fp, n, 0.0, tmp_on, n);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o_a, o_a, n, 1.0, tmp_on, n, alpha_occ, o_a, 0.0,
                alpha_blk + p * oo, o_a);
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v_b, n, n, 1.0, beta_virt, v_b, fp, n, 0.0, tmp_vn, n);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v_b, v_b, n, 1.0, tmp_vn, n, beta_virt, v_b, 0.0,
                beta_blk + p * vv, v_b);
        }
        gdft_arena_free(tmark);
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    if (bad) {
        gdft_arena_free(mark);
        return -1;
    }

    for (int64_t i = 0; i < o_a; i++)
        for (int64_t a = 0; a < v_b; a++) {
            double ex = 0.0;
            for (int64_t p = 0; p < naux; p++)
                ex += alpha_blk[p * oo + i * o_a + i] * beta_blk[p * vv + a * v_b + a];
            diag[i * v_b + a] = beta_e[a] - alpha_e[i] - xfrac * ex;
        }
    exg_sfdf_ctx ctx = { blas, naux, o_a, v_b, nthreads > 0 ? nthreads : 1, xfrac, alpha_blk, beta_blk, alpha_e, beta_e };
    const int info = exg_sf_dav_run(blas, dim, cnt, nthreads, exg_sfdf_mv, &ctx, diag, out_e, out_amps);
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return info;
}

int gdft_exg_sfdf(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o_a, int64_t v_b, int64_t cnt,
    int nthreads, double xfrac, const double *facs,
    const double *alpha_occ, const double *beta_virt,
    const double *alpha_e, const double *beta_e,
    double *out_e, double *out_amps) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_exg_sfdf_store(blas, naux, n, o_a, v_b, cnt, nthreads, xfrac, &s, alpha_occ, beta_virt,
        alpha_e, beta_e, out_e, out_amps);
}

/* Accumulate (+=) symmetrized state-to-state transition density for one spin channel. */
int gdft_exg_nacdm(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int nthreads,
    const double *occ, const double *virt,
    const double *amp1, const double *amp2, double *sym_trans) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (o == 0 || v == 0)
        return 0;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *vv = gdft_take((size_t)(v * v) * sizeof(double));
    double *oo = gdft_take((size_t)(o * o) * sizeof(double));
    double *tmp_nv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_no = gdft_take((size_t)(n * o) * sizeof(double));

    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 0.5, amp1, v, amp2, v, 0.0, vv, v);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, 0.5, amp2, v, amp1, v, 1.0, vv, v);

    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 0.5, amp1, v, amp2, v, 0.0, oo, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 0.5, amp2, v, amp1, v, 1.0, oo, o);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, v, 1.0, virt, v, vv, v, 0.0, tmp_nv, v);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_nv, v, virt, v, 1.0, sym_trans, n);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ, o, oo, o, 0.0, tmp_no, o);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, -1.0, tmp_no, o, occ, o, 1.0, sym_trans, n);

    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Contract symmetric transition density with bra core derivative and nuclear attraction derivative for one atom. */
int gdft_exg_nacatm(int64_t n, int64_t atom, double e_gap, const int64_t *ao_atm,
    const double *sym_trans, const double *core_dbra, const double *nuc_deriv,
    double *out_atom_3) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    const int64_t n2 = n * n;
    for (int axis = 0; axis < 3; axis++) {
        const double *cb = core_dbra + axis * n2;
        const double *nd = nuc_deriv + axis * n2;
        double acc = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double *s_row = sym_trans + i * n;
            const double *nd_row = nd + i * n;
            const double *cb_row = cb + i * n;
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
        out_atom_3[axis] = (2.0 * acc) / e_gap;
    }
    return 0;
}

/* MO-space Coulomb contractions, response-product linear combinations, and factor projections in C. */

/* Project AO density-fitting factors (naux, n, n) into (B_oo, B_ov, B_vv) in parallel over p.
 * b_vv may be NULL if bvv is not cached. */
int gdft_mo_facs(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, int64_t v, int nthreads,
    const double *stor, const double *occ, const double *virt,
    double *b_oo, double *b_ov, double *b_vv) {
    GDFT_SPAN_FN("excited");
    (void)nthreads;
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    if (naux <= 0 || n <= 0)
        return 0;
    const int need_o = (b_oo != NULL || b_ov != NULL);
    const int need_v = (b_vv != NULL);
    if (!need_o && !need_v)
        return 0;
    const int64_t m = (need_o ? o : 0) + (need_v ? v : 0);
    const gdft_mark outer = gdft_arena_mark();
    double *c_all = NULL;
    if (need_o && need_v) {
        c_all = gdft_take((size_t)(n * m) * sizeof(double));
        for (int64_t i = 0; i < n; i++) {
            memcpy(c_all + i * m, occ + i * o, (size_t)o * sizeof(double));
            memcpy(c_all + i * m + o, virt + i * v, (size_t)v * sizeof(double));
        }
    }
    const double *c_ptr = (need_o && need_v) ? c_all : (need_o ? occ : virt);
    enum { P_BLK = 8 };
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
        const gdft_mark mark = gdft_arena_mark();
        double *half = gdft_take((size_t)(P_BLK * n * m) * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t p0 = 0; p0 < naux; p0 += P_BLK) {
            const int64_t nb = naux - p0 < P_BLK ? naux - p0 : P_BLK;
            /* Batch nb symmetric B_p (nb*n, n) @ c_ptr (n, m) in one GEMM to read storage once. */
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, m, n, 1.0, stor + p0 * n * n, n, c_ptr, m,
                0.0, half, m);
            for (int64_t k = 0; k < nb; k++) {
                const int64_t p = p0 + k;
                const double *hp = half + k * n * m;
                if (need_o && need_v) {
                    if (b_oo)
                        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, hp, m, 0.0,
                            b_oo + p * o * o, o);
                    if (b_ov)
                        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, hp + o, m, 0.0,
                            b_ov + p * o * v, v);
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt, v, hp + o, m, 0.0,
                        b_vv + p * v * v, v);
                } else if (need_o) {
                    if (b_oo)
                        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, hp, o, 0.0,
                            b_oo + p * o * o, o);
                    if (b_ov)
                        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, hp, o, virt, v, 0.0,
                            b_ov + p * o * v, v);
                } else {
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt, v, hp, v, 0.0,
                        b_vv + p * v * v, v);
                }
            }
        }
        gdft_arena_free(mark);
    }
    gdft_arena_free(outer);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Compute MO-space Coulomb response for 1 or 2 spin channels:
 * fit = sum_s B_in[s] (naux, m_in[s]) @ T[s]^T (m_in[s], count)
 * out_a[s] = weight * fit^T @ B_out_a[s], and optionally out_b[s] = weight * fit^T @ B_out_b[s]. */
int gdft_mo_coul(const gdft_blas *blas, int64_t naux, int64_t cnt, int nchan, double wt, int nthreads,
    const int64_t *m_in, const double *const *b_in, const double *const *trials,
    const int64_t *m_a, const double *const *b_a, double *const *out_a,
    const int64_t *m_b, const double *const *b_b, double *const *out_b) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("naux", naux);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *fit = gdft_take_zeros((size_t)(naux * cnt) * sizeof(double));
    for (int s = 0; s < nchan; s++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, cnt, m_in[s], 1.0, b_in[s], m_in[s], trials[s], m_in[s],
            1.0, fit, cnt);
    }
    for (int s = 0; s < nchan; s++) {
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, m_a[s], naux, wt, fit, cnt, b_a[s], m_a[s], 0.0,
            out_a[s], m_a[s]);
        if (out_b && b_b && m_b) {
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, m_b[s], naux, wt, fit, cnt, b_b[s], m_b[s], 0.0,
                out_b[s], m_b[s]);
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Fused response-product combination:
 * out[c, k] = gaps[k] * block[c, k] + cw * coul[c, k] + dw * dir[c, k] + tw * tr[c, k] + xw * xc[c, k]. */
int gdft_mo_comb(int64_t cnt, int64_t dim, int nthreads, const double *gaps, const double *blk,
    double cw, const double *coul, double dw, const double *dir, double tw, const double *tr,
    double xw, const double *xc, double *out) {
    GDFT_SPAN_FN("excited");
    (void)nthreads;
    GDFT_SPAN_N("dim", dim);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("excited");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const double *restrict b = blk + c * dim;
            const double *restrict cl = coul ? coul + c * dim : NULL;
            const double *restrict dr = dir ? dir + c * dim : NULL;
            const double *restrict tp = tr ? tr + c * dim : NULL;
            const double *restrict xp = xc ? xc + c * dim : NULL;
            double *restrict dst = out + c * dim;
#pragma omp simd
            for (int64_t k = 0; k < dim; k++) {
                double val = gaps[k] * b[k];
                if (cl)
                    val += cw * cl[k];
                if (dr)
                    val += dw * dr[k];
                if (tp)
                    val += tw * tp[k];
                if (xp)
                    val += xw * xp[k];
                dst[k] = val;
            }
        }
    }
    return 0;
}

/* The (3, o v) MO block is built once; every state is then a single matrix product against it. */
int gdft_exg_tmom(const gdft_blas *blas, int64_t n, int64_t o, int64_t v, int64_t cnt, int nthreads,
    const double *occ, const double *virt, const double *ints, int trans, const double *amps, double scl,
    double *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("n", n);
    if (n <= 0 || o <= 0 || v <= 0 || cnt <= 0)
        return 1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    double *half = gdft_take((size_t)(n * v) * sizeof(double));
    double *mo = gdft_take((size_t)(3 * o * v) * sizeof(double));
    for (int k = 0; k < 3; k++) {
        blas->dgemm(ROW_MAJOR, trans ? TRANS : NO_TRANS, NO_TRANS, n, v, n, 1.0, ints + k * n * n, n, virt, v, 0.0,
            half, v);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, half, v, 0.0, mo + k * o * v, v);
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, 3, o * v, scl, amps, o * v, mo, o * v, 0.0, out, 3);
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

int gdft_ris_apply(const void *blas_p, int64_t naux, int64_t o, int64_t v, int64_t cnt, int triplet, int paired,
    int nthreads, double hyb, const double *gaps, const double *b_oo, const double *b_ov, const double *b_vv,
    const double *vecs, double *sum, double *diff) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("count", cnt);
    const gdft_blas *blas = (const gdft_blas *)blas_p;
    const int64_t dim = o * v;
    if (cnt <= 0 || dim <= 0 || (!sum && !diff))
        return 0;
    const int nth = nthreads > 1 ? nthreads : 1;
    const int with_j = sum != NULL && !triplet && b_ov != NULL && naux > 0;
    const int with_k = hyb != 0.0 && b_oo != NULL && b_vv != NULL && (!paired || b_ov != NULL) && naux > 0;
    const gdft_mark am = gdft_arena_mark();
    double *coul = with_j ? gdft_take((size_t)(cnt * dim) * sizeof(double)) : NULL;
    double *gamma = with_j ? gdft_take((size_t)(cnt * naux) * sizeof(double)) : NULL;
    double *dir = with_k ? gdft_take_zeros((size_t)(cnt * dim) * sizeof(double)) : NULL;
    double *tr = (with_k && paired) ? gdft_take_zeros((size_t)(cnt * dim) * sizeof(double)) : NULL;
    if ((with_j && (!coul || !gamma)) || (with_k && (!dir || (paired && !tr)))) {
        gdft_arena_free(am);
        return 1;
    }
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (with_j) {
        if (blas->set_threads)
            blas->set_threads(nth);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, naux, dim, 1.0, vecs, dim, b_ov, dim, 0.0, gamma, naux);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, naux, 1.0, gamma, naux, b_ov, dim, 0.0, coul, dim);
    }
    int failed = 0;
    if (with_k) {
        const int64_t lo = cnt * o, lod = cnt * dim;
        const int pthr = nth < (int)naux ? nth : (int)naux;
        double *dir_parts = gdft_take_zeros((size_t)pthr * (size_t)lod * sizeof(double));
        double *tr_parts = paired ? gdft_take_zeros((size_t)pthr * (size_t)lod * sizeof(double)) : NULL;
        int *fail_pad = gdft_take_zeros((size_t)pthr * 16 * sizeof(int));
        if (!dir_parts || (paired && !tr_parts) || !fail_pad) {
            if (blas->set_threads && saved > 0)
                blas->set_threads(saved);
            gdft_arena_free(am);
            return 1;
        }
        if (blas->set_threads)
            blas->set_threads(pthr > 1 ? 1 : nth);
#pragma omp parallel num_threads(pthr)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            const gdft_mark tm = gdft_arena_mark();
            double *w_blk = gdft_take((size_t)lod * sizeof(double));
            double *m_blk = paired ? gdft_take((size_t)(o * lo) * sizeof(double)) : NULL;
            const int ok = w_blk && (!paired || m_blk);
            if (!ok)
                fail_pad[tid * 16] = 1;
            double *d_loc = dir_parts + (size_t)tid * (size_t)lod;
            double *t_loc = paired ? tr_parts + (size_t)tid * (size_t)lod : NULL;
#pragma omp for schedule(static)
            for (int64_t p = 0; p < naux; p++) {
                if (!ok)
                    continue;
                const double *boo_p = b_oo + p * o * o;
                    const double *bvv_p = b_vv + p * v * v;
                    for (int64_t c = 0; c < cnt; c++) {
                        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, o, 1.0, boo_p, o, vecs + c * dim, v, 0.0,
                            w_blk + c * dim, v);
                        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, v, hyb, w_blk + c * dim, v, bvv_p, v, 1.0,
                            d_loc + c * dim, v);
                    }
                    if (paired) {
                        const double *bov_p = b_ov + p * o * v;
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, lo, v, 1.0, bov_p, v, vecs, v, 0.0, m_blk, lo);
                        for (int64_t c = 0; c < cnt; c++)
                            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, o, hyb, m_blk + c * o, lo, bov_p, v, 1.0,
                                t_loc + c * dim, v);
                    }
                }
            gdft_arena_free(tm);
        }
        for (int t = 0; t < pthr; t++)
            failed |= fail_pad[t * 16];
        if (!failed) {
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t e = 0; e < lod; e++) {
                double acc = dir_parts[e];
                for (int t = 1; t < pthr; t++)
                    acc += dir_parts[(size_t)t * (size_t)lod + e];
                dir[e] = acc;
            }
            if (paired) {
#pragma omp parallel for num_threads(nth) schedule(static)
                for (int64_t e = 0; e < lod; e++) {
                    double acc = tr_parts[e];
                    for (int t = 1; t < pthr; t++)
                        acc += tr_parts[(size_t)t * (size_t)lod + e];
                    tr[e] = acc;
                }
            }
        }
    }
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    if (failed) {
        gdft_arena_free(am);
        return 1;
    }
    const double cx = with_k ? 1.0 : 0.0;
    if (!paired) {
        if (sum)
            gdft_mo_comb(cnt, dim, nth, gaps, vecs, 2.0, coul, -cx, dir, 0.0, NULL, 0.0, NULL, sum);
    } else {
        if (sum)
            gdft_mo_comb(cnt, dim, nth, gaps, vecs, 4.0, coul, -cx, dir, -cx, tr, 0.0, NULL, sum);
        if (diff)
            gdft_mo_comb(cnt, dim, nth, gaps, vecs, 0.0, NULL, -cx, dir, cx, tr, 0.0, NULL, diff);
    }
    gdft_arena_free(am);
    return 0;
}

void gdft_dav_scatter(int64_t cnt, int64_t sub_dim, int64_t full_dim, const int64_t *idx, const double *src, double *dst) {
    memset(dst, 0, (size_t)(cnt * full_dim) * sizeof(double));
    for (int64_t c = 0; c < cnt; c++) {
        const double *restrict s = src + c * sub_dim;
        double *restrict d = dst + c * full_dim;
        for (int64_t k = 0; k < sub_dim; k++)
            d[idx[k]] = s[k];
    }
}

void gdft_dav_gather(int64_t cnt, int64_t sub_dim, int64_t full_dim, const int64_t *idx, const double *src, double *dst) {
    for (int64_t c = 0; c < cnt; c++) {
        const double *restrict s = src + c * full_dim;
        double *restrict d = dst + c * sub_dim;
        for (int64_t k = 0; k < sub_dim; k++)
            d[k] = s[idx[k]];
    }
}

int gdft_dav_sym_lowest(const gdft_blas *bl, int64_t dim, int nroots, const double *A,
    double *evals, double *evecs, int nthreads) {
    if (!bl || !A || !evals || dim <= 0 || nroots <= 0)
        return -1;
    const int k = nroots < (int)dim ? nroots : (int)dim;
    const gdft_mark mk = gdft_arena_mark();
    const int mcap = (k * 8 + 16 < (int)dim) ? (k * 8 + 16) : (int)dim;
    double *V = gdft_take_zeros((size_t)((int64_t)mcap * dim) * sizeof(double));
    double *AV = gdft_take_zeros((size_t)((int64_t)mcap * dim) * sizeof(double));
    double *Hsub = gdft_take((size_t)((int64_t)mcap * mcap) * sizeof(double));
    double *ev = gdft_take((size_t)mcap * sizeof(double));
    double *rvec = gdft_take((size_t)dim * sizeof(double));
    double *raw_r = gdft_take((size_t)dim * sizeof(double));
    double *diag = gdft_take((size_t)dim * sizeof(double));
    int64_t *ord = gdft_take((size_t)dim * sizeof(int64_t));
    if (!V || !AV || !Hsub || !ev || !rvec || !raw_r || !diag || !ord) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < dim; i++) {
        diag[i] = A[i * dim + i];
        ord[i] = i;
    }
    const int k0 = (k + 4 <= mcap) ? (k + 4) : mcap;
    for (int r = 0; r < k0; r++) {
        int64_t best = r;
        for (int64_t j = r + 1; j < dim; j++)
            if (diag[ord[j]] < diag[ord[best]]) best = j;
        int64_t tmp = ord[r]; ord[r] = ord[best]; ord[best] = tmp;
        V[(int64_t)r * dim + ord[r]] = 1.0;
    }
    int nsub = k0, ndone = 0;
    (void)nthreads;
    for (int it = 0; it < 60; it++) {
        if (nsub > ndone) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsub - ndone, dim, dim, 1.0,
                V + (int64_t)ndone * dim, dim, A, dim, 0.0, AV + (int64_t)ndone * dim, dim);
            ndone = nsub;
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nsub, nsub, dim, 1.0, V, dim, AV, dim, 0.0, Hsub, nsub);
        for (int i = 0; i < nsub; i++)
            for (int j = i + 1; j < nsub; j++)
                Hsub[i * nsub + j] = Hsub[j * nsub + i] = 0.5 * (Hsub[i * nsub + j] + Hsub[j * nsub + i]);
        if (gdft_eigh(bl, nsub, Hsub, ev) != 0) { gdft_arena_free(mk); return -1; }
        double max_res = 0.0;
        int nadd = 0;
        for (int r = 0; r < k; r++) {
            const double w = ev[r];
            const double *cr = Hsub + (int64_t)r * nsub;
            double rn2 = 0.0;
            for (int64_t p = 0; p < dim; p++) {
                double avp = 0.0, vp = 0.0;
                for (int j = 0; j < nsub; j++) {
                    avp += cr[j] * AV[(int64_t)j * dim + p];
                    vp += cr[j] * V[(int64_t)j * dim + p];
                }
                const double rp = avp - w * vp;
                raw_r[p] = rp;
                rn2 += rp * rp;
            }
            const double rn = sqrt(rn2);
            if (rn > max_res) max_res = rn;
            if (rn > 1e-8 && nsub + nadd < mcap) {
                for (int64_t p = 0; p < dim; p++) {
                    double den = diag[p] - w;
                    if (fabs(den) < 1e-3) den = (den >= 0.0) ? 1e-3 : -1e-3;
                    rvec[p] = raw_r[p] / den;
                }
                for (int pass = 0; pass < 2; pass++) {
                    for (int j = 0; j < nsub + nadd; j++) {
                        const double *vj = V + (int64_t)j * dim;
                        double dot = 0.0;
                        for (int64_t p = 0; p < dim; p++) dot += vj[p] * rvec[p];
                        for (int64_t p = 0; p < dim; p++) rvec[p] -= dot * vj[p];
                    }
                }
                double n2 = 0.0;
                for (int64_t p = 0; p < dim; p++) n2 += rvec[p] * rvec[p];
                if (n2 <= 1e-18 && nsub + nadd < (int)dim) {
                    memcpy(rvec, raw_r, (size_t)dim * sizeof(double));
                    for (int pass = 0; pass < 2; pass++) {
                        for (int j = 0; j < nsub + nadd; j++) {
                            const double *vj = V + (int64_t)j * dim;
                            double dot = 0.0;
                            for (int64_t p = 0; p < dim; p++) dot += vj[p] * rvec[p];
                            for (int64_t p = 0; p < dim; p++) rvec[p] -= dot * vj[p];
                        }
                    }
                    n2 = 0.0;
                    for (int64_t p = 0; p < dim; p++) n2 += rvec[p] * rvec[p];
                }
                if (n2 > 1e-18) {
                    const double inv = 1.0 / sqrt(n2);
                    double *dst = V + (int64_t)(nsub + nadd) * dim;
                    for (int64_t p = 0; p < dim; p++) dst[p] = rvec[p] * inv;
                    nadd++;
                }
            }
        }
        if (max_res <= 1e-8 || (nadd == 0 && nsub == (int)dim)) {
            memcpy(evals, ev, (size_t)k * sizeof(double));
            if (evecs) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, k, dim, nsub, 1.0, Hsub, nsub, V, dim, 0.0, evecs, dim);
            }
            gdft_arena_free(mk);
            return 0;
        }
        if (nsub + nadd >= mcap && mcap < (int)dim) {
            const int keep = (k + 2 < nsub) ? (k + 2) : nsub;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, nsub, 1.0, Hsub, nsub, V, dim, 0.0, AV, dim);
            memcpy(V, AV, (size_t)((int64_t)keep * dim) * sizeof(double));
            nsub = keep;
            ndone = 0;
        } else if (nadd == 0) {
            break;
        } else {
            nsub += nadd;
        }
    }
    memcpy(evals, ev, (size_t)k * sizeof(double));
    if (evecs)
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, k, dim, nsub, 1.0, Hsub, nsub, V, dim, 0.0, evecs, dim);
    gdft_arena_free(mk);
    return 0;
}
