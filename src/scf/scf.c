#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft/gdft_bcsr.h"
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
int gdft_df_ex_f(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const double *facs,
    const double *c, int64_t chunk, int nthreads, double *ex) {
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
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const size_t tri = ((size_t)(n * (n + 1) / 2) + 7u) & ~(size_t)7u;
    double *parts = gdft_scr(3, (size_t)nth_f * tri * sizeof(double));
    if (!parts) {
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    int64_t eff_chunk = chunk;
    while (eff_chunk > 8 && (2 * (size_t)n * (size_t)eff_chunk * (size_t)o * sizeof(double) > (256u << 10) || (nthreads > 1 && (naux + eff_chunk - 1) / eff_chunk < 2 * nthreads)))
        eff_chunk >>= 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (thr_idx() == 0)
            nact = omp_get_num_threads();
#endif
        double *half = gdft_scr(0, (size_t)(n * eff_chunk * o) * sizeof(double));
        double *part = gdft_scr(1, (size_t)(n * n) * sizeof(double));
        double *flat = gdft_scr(2, (size_t)(n * eff_chunk * o) * sizeof(double));
        double *mine = parts + (size_t)thr_idx() * tri;
        /* Parallel NUMA first-touch zeroing of each thread packed lower-triangle slice */
        memset(mine, 0, tri * sizeof(double));
        loc_fail = !half || !part || !flat;
        int has_work = 0;
#pragma omp for schedule(static)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o, n, 1.0, facs + start * n * n, n, c, o, 0.0, flat, o);
            const int64_t nbo = nb * o;
            for (int64_t p = 0; p < nb; p++) {
                const double *restrict fbase = flat + p * n * o;
                double *restrict hbase = half + p * o;
                for (int64_t mu = 0; mu < n; mu++) {
                    const double *restrict src = fbase + mu * o;
                    double *restrict dst = hbase + mu * nbo;
#pragma omp simd
                    for (int64_t i = 0; i < o; i++)
                        dst[i] = src[i];
                }
            }
            blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nbo, 1.0, half, nbo, has_work ? 1.0 : 0.0, part, n);
            has_work = 1;
        }
        if (has_work && !loc_fail) {
            for (int64_t i = 0; i < n; i++) {
                double *restrict mi = mine + (size_t)(i * (i + 1) / 2);
                const double *restrict pi = part + i * n;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++)
                    mi[j] = (double)pi[j];
            }
        }
        fail_pad[thr_idx() * 16] = loc_fail;
#pragma omp barrier
        int any_fail = 0;
        for (int t = 0; t < nact; t++)
            any_fail |= fail_pad[t * 16];
        if (!any_fail) {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; i++) {
                const size_t base = (size_t)(i * (i + 1) / 2);
                double *restrict row = ex + i * n;
                const double *restrict p0 = parts + base;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++)
                    row[j] = p0[j];
                for (int t = 1; t < nact; t++) {
                    const double *restrict pt = parts + (size_t)t * tri + base;
#pragma omp simd
                    for (int64_t j = 0; j <= i; j++)
                        row[j] += pt[j];
                }
            }
#pragma omp for schedule(static) nowait
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < i; j++)
                    ex[j * n + i] = ex[i * n + j];
        }
    }
    for (int t = 0; t < nact; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* Occupied-orbital RI-K (Manzer et al., JCP 143, 024113, 2015):
 * Computes exact occupied-occupied and occupied-virtual exchange blocks in O(naux * n * o^2)
 * instead of O(naux * n^2 * o) dsyrk, then reconstructs the symmetric effective AO exchange:
 *   K_eff = Q (S L)^T + (S L) Q^T,  Q = (1/alpha) K_L - (1/(2 alpha^2)) (S L) (L^T K_L)
 * where L = sqrt(alpha) C_occ satisfies L^T S L = alpha I_o and K_L = K L. */
int gdft_df_occ_rik_d(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const double *facs,
    const double *c, const double *ovlp, double occ_scale, int64_t chunk, int nthreads, double *ex) {
    if (n <= 0 || o <= 0 || naux <= 0 || occ_scale <= 0.0) {
        if (n > 0)
            memset(ex, 0, (size_t)(n * n) * sizeof(double));
        return 0;
    }
    if (2 * o >= n)
        return gdft_df_ex_f(blas, naux, n, o, facs, c, chunk, nthreads, ex);
    GDFT_SPAN_FN("scf");
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const size_t no_sz = ((size_t)(n * o) + 7u) & ~(size_t)7u;
    double *parts = gdft_scr(3, (size_t)nth_f * no_sz * sizeof(double));
    if (!parts) {
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    int64_t eff_chunk = chunk;
    while (eff_chunk > 8 && ((size_t)n * (size_t)eff_chunk * (size_t)o * sizeof(double) > (256u << 10) || (nthreads > 1 && (naux + eff_chunk - 1) / eff_chunk < 2 * nthreads)))
        eff_chunk >>= 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    double *kl = gdft_take((size_t)(n * o) * sizeof(double));
    double *sl = gdft_take((size_t)(n * o) * sizeof(double));
    double *moo = gdft_take((size_t)(o * o) * sizeof(double));
    double *qmat = gdft_take((size_t)(n * o) * sizeof(double));
    int failed = !fail_pad || !kl || !sl || !moo || !qmat;
    int nact = 1;
    if (!failed) {
#pragma omp parallel num_threads(nth_f)
        {
            int loc_fail = 0;
            GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
            if (thr_idx() == 0)
                nact = omp_get_num_threads();
#endif
            double *flat = gdft_scr(0, (size_t)(n * eff_chunk * o) * sizeof(double));
            double *boo = gdft_scr(1, (size_t)(o * o) * sizeof(double));
            double *mine = parts + (size_t)thr_idx() * no_sz;
            memset(mine, 0, no_sz * sizeof(double));
            loc_fail = !flat || !boo;
            int has_work = 0;
#pragma omp for schedule(static)
            for (int64_t start = 0; start < naux; start += eff_chunk) {
                if (loc_fail)
                    continue;
                const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o, n, 1.0, facs + start * n * n, n, c, o, 0.0, flat, o);
                for (int64_t p = 0; p < nb; p++) {
                    const double *bp = flat + p * n * o;
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c, o, bp, o, 0.0, boo, o);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, bp, o, boo, o, has_work ? 1.0 : 0.0, mine, o);
                    has_work = 1;
                }
            }
            fail_pad[thr_idx() * 16] = loc_fail;
        }
        for (int t = 0; t < nact; t++)
            failed |= fail_pad[t * 16];
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    if (!failed) {
        const int64_t no_tot = n * o;
        memset(kl, 0, (size_t)no_tot * sizeof(double));
        for (int t = 0; t < nact; t++) {
            const double *restrict mt = parts + (size_t)t * no_sz;
#pragma omp simd
            for (int64_t idx = 0; idx < no_tot; idx++)
                kl[idx] += mt[idx];
        }
        const double inv_a = 1.0 / occ_scale;
        /* sl = S L (n, o), moo = L^T K_L (o, o) */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, ovlp, n, c, o, 0.0, sl, o);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c, o, kl, o, 0.0, moo, o);
        /* qmat = (1/alpha) K_L - (1/(2 alpha^2)) (S L) (L^T K_L) */
        for (int64_t idx = 0; idx < no_tot; idx++)
            qmat[idx] = inv_a * kl[idx];
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, -0.5 * inv_a * inv_a, sl, o, moo, o, 1.0, qmat, o);
        /* ex = qmat * (S L)^T + (S L) * qmat^T */
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, qmat, o, sl, o, 0.0, ex, n);
        gdft_symz(n, ex, 1.0, 1.0, 0, ex, nthreads);
    }
    gdft_arena_free(fmark);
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
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
        double *part = gdft_scr(0, (size_t)ROWS * COLS * sizeof(double));
        loc_fail = !part;
#pragma omp for schedule(static)
        for (int64_t h0 = 0; h0 < m; h0 += COLS) {
            if (loc_fail)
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
        fail_pad[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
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
    const double *const *vecs, const double *const *errors, double *out) {
    GDFT_SPAN_FN("scf");
    const gdft_mark mark = gdft_arena_mark();
    double *ovlp = gdft_take((size_t)(cnt * cnt) * sizeof(double));
    double *coeff = gdft_take((size_t)cnt * sizeof(double));
    for (int64_t i = 0; i < cnt; i++) {
        const double *ei = errors[i];
        for (int64_t j = 0; j <= i; j++) {
            const double *ej = errors[j];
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
    memset(out, 0, (size_t)vec_len * sizeof(double));
    for (int64_t i = 0; i < cnt; i++) {
        const double w = (double)coeff[i];
        const double *restrict vi = vecs[i];
        for (int64_t k = 0; k < vec_len; k++)
            out[k] += w * vi[k];
    }
    if (cap_w > 0.0) {
        const double *vl = vecs[cnt - 1];
        for (int64_t k = 0; k < vec_len; k++)
            out[k] += (double)(cap_w * ((double)vl[k] - (double)out[k]));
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

static int scf_blas_bump(const gdft_blas *blas, int64_t dim) {
#ifdef _OPENMP
    const int in_par = omp_in_parallel();
    const int bthr = omp_get_max_threads();
#else
    const int in_par = 0;
    const int bthr = 1;
#endif
    const int saved = (!in_par && blas->set_threads && blas->get_threads && bthr > 1 && dim >= 256)
        ? blas->get_threads()
        : 0;
    if (saved > 0)
        blas->set_threads(bthr);
    return saved;
}

int64_t gdft_scf_orth_f(const gdft_blas *blas, int64_t n, const double *ovlp, double tol, double *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *a = gdft_take((size_t)(n * n) * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n * n; i++)
        a[i] = (double)ovlp[i];
    const int saved = scf_blas_bump(blas, n);
    const int info = gdft_eigh(blas, n, a, w);
    if (saved > 0)
        blas->set_threads(saved);
    if (info != 0) {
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
            out[j * m + col] = (double)(vec[j] * inv_sqrt);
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
    const int saved = scf_blas_bump(blas, n);
    const int info = gdft_eigh(blas, n, a, w);
    if (saved > 0)
        blas->set_threads(saved);
    if (info != 0) {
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

int gdft_scf_diag_f(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
    const double *x, double *coeff, double *evals) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * m) * sizeof(double));
    double *f_orth = gdft_take((size_t)(m * m) * sizeof(double));
    const int saved = scf_blas_bump(blas, m);
    for (int64_t s = 0; s < nspin; s++) {
        const double *fs = fock + s * n * n;
        double *cs = coeff + s * n * m;
        double *es = evals + s * m;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, fs, n, x, m, 0.0, tmp, m);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, x, m, tmp, m, 0.0, f_orth, m);
        for (int64_t i = 0; i < m; i++) {
            for (int64_t j = 0; j < i; j++) {
                const double avg = 0.5 * (f_orth[i * m + j] + f_orth[j * m + i]);
                f_orth[i * m + j] = f_orth[j * m + i] = avg;
            }
        }
        const int info = gdft_eigh(blas, m, f_orth, es);
        if (info != 0) {
            if (saved > 0)
                blas->set_threads(saved);
            gdft_arena_free(mark);
            return info;
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, x, m, f_orth, m, 0.0, cs, m);
    }
    if (saved > 0)
        blas->set_threads(saved);
    gdft_arena_free(mark);
    return 0;
}

void gdft_scf_dens_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ_cnt, const double *c,
    const int64_t *occ_idx, const double *occ_wts, double *fac, double *dens) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (occ_cnt <= 0) {
        memset(dens, 0, (size_t)(n * n) * sizeof(double));
        return;
    }
    const double w0 = occ_wts[0];
    int contig_const = 1;
    for (int64_t k = 0; k < occ_cnt; k++) {
        if (occ_idx[k] != k || occ_wts[k] != w0) {
            contig_const = 0;
            break;
        }
    }
    if (contig_const) {
        blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, w0 * w0, c, m, 0.0, dens, n);
    } else {
        for (int64_t i = 0; i < n; i++) {
            const double *ci = c + i * m;
            double *fi = fac + i * occ_cnt;
            for (int64_t k = 0; k < occ_cnt; k++)
                fi[k] = ci[occ_idx[k]] * occ_wts[k];
        }
        blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, 1.0, fac, occ_cnt, 0.0, dens, n);
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++)
            dens[j * n + i] = dens[i * n + j];
    }
}

void gdft_scf_grad_f(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
    const double *dens, const double *ovlp, const double *x, double *error) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *sx = gdft_take((size_t)(n * m) * sizeof(double));
    double *dsx = gdft_take((size_t)(n * m) * sizeof(double));
    double *fdsx = gdft_take((size_t)(n * m) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, ovlp, n, x, m, 0.0, sx, m);
    for (int64_t s = 0; s < nspin; s++) {
        const double *fs = fock + s * n * n;
        const double *ds = dens + s * n * n;
        double *es = error + s * m * m;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, ds, n, sx, m, 0.0, dsx, m);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, fs, n, dsx, m, 0.0, fdsx, m);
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

void gdft_scf_lsh_f(const gdft_blas *blas, int64_t nch, int64_t n, const double *fock, const double *dens,
    const double *ovlp, double sh, double occ, double *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * n) * sizeof(double));
    double *sds = gdft_take((size_t)(n * n) * sizeof(double));
    const double inv_occ = 1.0 / occ;
    for (int64_t s = 0; s < nch; s++) {
        const double *fs = fock + s * n * n;
        const double *ds = dens + s * n * n;
        double *os = out + s * n * n;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, ovlp, n, ds, n, 0.0, tmp, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, tmp, n, ovlp, n, 0.0, sds, n);
        for (int64_t k = 0; k < n * n; k++)
            os[k] = fs[k] + sh * (ovlp[k] - sds[k] * inv_occ);
    }
    gdft_arena_free(mark);
}

int gdft_scf_oocc_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ, const double *c,
    const double *ovlp, double *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (occ <= 0) {
        memcpy(out, c, (size_t)(n * m) * sizeof(double));
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *co = gdft_take((size_t)(n * occ) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * occ) * sizeof(double));
    double *metric = gdft_take((size_t)(occ * occ) * sizeof(double));
    double *inv_sqrt = gdft_take((size_t)(occ * occ) * sizeof(double));
    double *co_new = gdft_take((size_t)(n * occ) * sizeof(double));
    double *metric_d = gdft_take((size_t)(occ * occ) * sizeof(double));
    double *w_d = gdft_take((size_t)occ * sizeof(double));

    for (int64_t i = 0; i < n; i++)
        memcpy(co + i * occ, c + i * m, (size_t)occ * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, occ, n, 1.0, ovlp, n, co, occ, 0.0, tmp, occ);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, occ, occ, n, 1.0, co, occ, tmp, occ, 0.0, metric, occ);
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
            inv_sqrt[i * occ + j] = inv_sqrt[j * occ + i] = (double)sum;
        }
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, occ, occ, 1.0, co, occ, inv_sqrt, occ, 0.0, co_new, occ);
    for (int64_t i = 0; i < n; i++) {
        memcpy(out + i * m, co_new + i * occ, (size_t)occ * sizeof(double));
        if (occ < m)
            memcpy(out + i * m + occ, c + i * m + occ, (size_t)(m - occ) * sizeof(double));
    }
    gdft_arena_free(mark);
    return 0;
}

void gdft_scf_roks_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t closed, int64_t open_stop,
    const double *fock_a, const double *fock_b, const double *orbs, const double *ovlp,
    const double *x, double *z_eff, double *error) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * m) * sizeof(double));
    double *fa_mo = gdft_take((size_t)(m * m) * sizeof(double));
    double *fb_mo = gdft_take((size_t)(m * m) * sizeof(double));
    double *eff_mo = gdft_take((size_t)(m * m) * sizeof(double));
    double *grad_mo = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    double *sc = gdft_take((size_t)(n * m) * sizeof(double));
    double *unitary = gdft_take((size_t)(m * m) * sizeof(double));
    double *tmp_nm = gdft_take((size_t)(n * m) * sizeof(double));
    double *tmp_mm = gdft_take((size_t)(m * m) * sizeof(double));

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, fock_a, n, orbs, m, 0.0, tmp, m);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, orbs, m, tmp, m, 0.0, fa_mo, m);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, fock_b, n, orbs, m, 0.0, tmp, m);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, orbs, m, tmp, m, 0.0, fb_mo, m);

    for (int64_t k = 0; k < m * m; k++)
        eff_mo[k] = 0.5 * (fa_mo[k] + fb_mo[k]);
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

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, ovlp, n, orbs, m, 0.0, sc, m);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, m, 1.0, sc, m, eff_mo, m, 0.0, tmp_nm, m);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, m, 1.0, tmp_nm, m, sc, m, 0.0, z_eff, n);
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++) {
            const double avg = 0.5 * (z_eff[i * n + j] + z_eff[j * n + i]);
            z_eff[i * n + j] = z_eff[j * n + i] = avg;
        }
    }

    for (int64_t i = 0; i < closed; i++) {
        for (int64_t j = open_stop; j < m; j++) {
            const double t = 0.5 * (fa_mo[i * m + j] + fb_mo[i * m + j]);
            grad_mo[i * m + j] = t;
            grad_mo[j * m + i] = -0.5 * (fa_mo[j * m + i] + fb_mo[j * m + i]);
        }
        for (int64_t j = closed; j < open_stop; j++) {
            grad_mo[i * m + j] = 0.5 * fb_mo[i * m + j];
            grad_mo[j * m + i] = -0.5 * fb_mo[j * m + i];
        }
    }
    for (int64_t i = closed; i < open_stop; i++) {
        for (int64_t j = open_stop; j < m; j++) {
            grad_mo[i * m + j] = 0.5 * fa_mo[i * m + j];
            grad_mo[j * m + i] = -0.5 * fa_mo[j * m + i];
        }
    }

    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, x, m, sc, m, 0.0, unitary, m);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, m, m, 1.0, unitary, m, grad_mo, m, 0.0, tmp_mm, m);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, m, 1.0, tmp_mm, m, unitary, m, 0.0, error, m);
    gdft_arena_free(mark);
}

#ifdef __EMSCRIPTEN__
#define GDFT_MAX_TEAM 256
#else
#endif
#ifndef GDFT_MAX_TEAM
#define GDFT_MAX_TEAM 256
#endif
double gdft_scf_max_f(int64_t cnt, const double *a) {
    double best = 0.0;
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
    if (nth > GDFT_MAX_TEAM)
        nth = GDFT_MAX_TEAM;
    if (nth < 1)
        nth = 1;
#endif
    double part_pad[GDFT_MAX_TEAM * 16] = { 0.0 };
#pragma omp parallel if (cnt > 4096) num_threads(nth)
    {
        GDFT_SPAN_WORK("scf");
        double mine = 0.0;
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < cnt; i++) {
            const double v = fabs(a[i]);
            if (v > mine)
                mine = v;
        }
        part_pad[thr_idx() * 16] = mine;
    }
    for (int k = 0; k < nth; k++)
        if (part_pad[k * 16] > best)
            best = part_pad[k * 16];
    return best;
}

double gdft_scf_tr_f(int64_t cnt, const double *a, const double *b) {
    double sum = 0.0;
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
    if (nth > GDFT_MAX_TEAM)
        nth = GDFT_MAX_TEAM;
    if (nth < 1)
        nth = 1;
#endif
    double sum_pad[GDFT_MAX_TEAM * 8] = { 0.0 };
#pragma omp parallel if (cnt > 4096) num_threads(nth)
    {
        GDFT_SPAN_WORK("scf");
        double mine = 0.0;
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < cnt; i++)
            mine += (double)a[i] * (double)b[i];
        sum_pad[thr_idx() * 8] = mine;
    }
    for (int k = 0; k < nth; k++)
        sum += sum_pad[k * 8];
    return sum;
}

void gdft_scf_sspin_f(int64_t nspin, int64_t nn, const double *a, double *out) {
    GDFT_SPAN_FN("scf");
    if (nspin <= 0)
        return;
    memcpy(out, a, (size_t)nn * sizeof(double));
    for (int64_t s = 1; s < nspin; s++) {
        const double *as = a + s * nn;
        for (int64_t k = 0; k < nn; k++)
            out[k] += as[k];
    }
}

int gdft_scf_diag_d(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
    const double *x, double *coeff, double *evals) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * m) * sizeof(double));
    double *f_orth = gdft_take((size_t)(m * m) * sizeof(double));
    int bthr = (int)(m / 96);
    if (bthr < 1)
        bthr = 1;
#ifdef _OPENMP
    const int in_par = omp_in_parallel();
    const int max_t = omp_get_max_threads();
    if (bthr > max_t)
        bthr = max_t;
#else
    const int in_par = 0;
#endif
    const int saved = (!in_par && blas->set_threads && blas->get_threads && bthr > 1 && m >= 256) ? blas->get_threads() : 0;
    if (saved > 0)
        blas->set_threads(bthr);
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
            if (saved > 0)
                blas->set_threads(saved);
            gdft_arena_free(mark);
            return info;
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, m, m, 1.0, x, m, f_orth, m, 0.0, cs, m);
    }
    if (saved > 0)
        blas->set_threads(saved);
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
    int bthr = (int)(n / 96);
    if (bthr < 1)
        bthr = 1;
#ifdef _OPENMP
    const int in_par = omp_in_parallel();
    const int max_t = omp_get_max_threads();
    if (bthr > max_t)
        bthr = max_t;
#else
    const int in_par = 0;
#endif
    const int saved = (!in_par && blas->set_threads && blas->get_threads && bthr > 1 && n >= 256) ? blas->get_threads() : 0;
    if (saved > 0)
        blas->set_threads(bthr);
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
    if (saved > 0)
        blas->set_threads(saved);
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
    const double w0 = occ_wts[0];
    int contig_const = 1;
    for (int64_t k = 0; k < occ_cnt; k++) {
        if (occ_idx[k] != k || occ_wts[k] != w0) {
            contig_const = 0;
            break;
        }
    }
    if (contig_const) {
        blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, w0 * w0, c, m, 0.0, dens, n);
    } else {
        for (int64_t i = 0; i < n; i++) {
            const double *ci = c + i * m;
            double *fi = fac + i * occ_cnt;
            for (int64_t k = 0; k < occ_cnt; k++)
                fi[k] = ci[occ_idx[k]] * occ_wts[k];
        }
        blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, occ_cnt, 1.0, fac, occ_cnt, 0.0, dens, n);
    }
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < i; j++)
            dens[j * n + i] = dens[i * n + j];
    }
}

int gdft_scf_purify_sp2_d(const gdft_blas *blas, int64_t n, int64_t nocc, const double *F_orth,
    double *P_orth, int max_iter, double tol, int *out_iters) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (!blas || !F_orth || !P_orth || n <= 0 || nocc < 0 || nocc > n)
        return 1;
    const int64_t nn = n * n;
    if (nocc == 0) {
        memset(P_orth, 0, (size_t)nn * sizeof(double));
        if (out_iters)
            *out_iters = 0;
        return 0;
    }
    if (nocc == n) {
        memset(P_orth, 0, (size_t)nn * sizeof(double));
        for (int64_t i = 0; i < n; i++)
            P_orth[i * n + i] = 1.0;
        if (out_iters)
            *out_iters = 0;
        return 0;
    }
    double e_min = F_orth[0], e_max = F_orth[0];
    for (int64_t i = 0; i < n; i++) {
        const double diag = F_orth[i * n + i];
        double rad = 0.0;
        const double *row = F_orth + i * n;
        for (int64_t j = 0; j < n; j++) {
            if (j != i)
                rad += fabs(row[j]);
        }
        if (diag - rad < e_min)
            e_min = diag - rad;
        if (diag + rad > e_max)
            e_max = diag + rad;
    }
    const double span = e_max - e_min;
    if (span <= 1e-14)
        return 1;
    const double inv_span = 1.0 / span;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++)
            P_orth[i * n + j] = -F_orth[i * n + j] * inv_span;
        P_orth[i * n + i] += e_max * inv_span;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *X2 = gdft_take((size_t)nn * sizeof(double));
    if (!X2) {
        gdft_arena_free(mark);
        return 1;
    }
    const int lim = max_iter > 0 ? max_iter : 80;
    const double eps = tol > 0.0 ? tol : 1e-12;
    const double target = (double)nocc;
    int it = 0;
    for (; it < lim; it++) {
        blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, n, 1.0, P_orth, n, 0.0, X2, n);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < i; j++)
                X2[j * n + i] = X2[i * n + j];
        double tr = 0.0, err2 = 0.0;
        for (int64_t i = 0; i < n; i++)
            tr += P_orth[i * n + i];
        for (int64_t e = 0; e < nn; e++) {
            const double d = P_orth[e] - X2[e];
            err2 += d * d;
        }
        const double err = sqrt(err2);
        if (err < eps && fabs(tr - target) < 1e-9) {
            it++;
            break;
        }
        if (tr > target) {
            memcpy(P_orth, X2, (size_t)nn * sizeof(double));
        } else {
            for (int64_t e = 0; e < nn; e++)
                P_orth[e] = 2.0 * P_orth[e] - X2[e];
        }
    }
    gdft_arena_free(mark);
    if (out_iters)
        *out_iters = it;
    return 0;
}

int64_t gdft_scf_orth_soao_d(const gdft_blas *blas, int64_t n, const double *S, double tol,
    int nirr, const int64_t *blk_off, const int64_t *blk_n, const double *U_so,
    double *X_out, int64_t *mo_off, int64_t *mo_n, double *edge) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (!blas || !S || !U_so || !X_out || nirr <= 1)
        return gdft_scf_orth_d(blas, n, S, tol, X_out, edge);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * n) * sizeof(double));
    double *S_blk = gdft_take((size_t)(n * n) * sizeof(double));
    double *X_blk = gdft_take((size_t)(n * n) * sizeof(double));
    double *X_ao = gdft_take((size_t)(n * n) * sizeof(double));
    if (!tmp || !S_blk || !X_blk || !X_ao) {
        gdft_arena_free(mark);
        return gdft_scf_orth_d(blas, n, S, tol, X_out, edge);
    }
    double min_e = 1e300, max_e = 0.0;
    int64_t m_tot = 0;
    for (int r = 0; r < nirr; r++) {
        mo_off[r] = m_tot;
        const int64_t nb = blk_n[r];
        if (nb <= 0) {
            mo_n[r] = 0;
            continue;
        }
        const double *Ur = U_so + blk_off[r];
        /* S_blk = Ur^T * S * Ur, with Ur strided by n */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nb, n, 1.0, S, n, Ur, n, 0.0, tmp, nb);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, nb, n, 1.0, Ur, n, tmp, nb, 0.0, S_blk, nb);
        double eb[2] = { 0.0, 0.0 };
        const int64_t mb = gdft_scf_orth_d(blas, nb, S_blk, tol, X_blk, eb);
        if (mb < 0) {
            gdft_arena_free(mark);
            return -1;
        }
        if (mb > 0) {
            if (eb[0] < min_e) min_e = eb[0];
            if (eb[1] > max_e) max_e = eb[1];
            /* X_ao_r = Ur * X_blk (n x mb) */
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mb, nb, 1.0, Ur, n, X_blk, mb, 0.0, tmp, mb);
            for (int64_t row = 0; row < n; row++)
                memcpy(X_ao + row * n + m_tot, tmp + row * mb, (size_t)mb * sizeof(double));
        }
        mo_n[r] = mb;
        m_tot += mb;
    }
    mo_off[nirr] = m_tot;
    /* Compact X_ao from stride n to stride m_tot into X_out */
    for (int64_t row = 0; row < n; row++)
        memcpy(X_out + row * m_tot, X_ao + row * n, (size_t)m_tot * sizeof(double));
    if (edge) {
        edge[0] = min_e < 1e200 ? min_e : 0.0;
        edge[1] = max_e;
    }
    gdft_arena_free(mark);
    return m_tot;
}

int gdft_scf_diag_soao_d(const gdft_blas *blas, int64_t n, int64_t nmo, const double *F,
    const double *X_so, int nirr, const int64_t *mo_off, const int64_t *mo_n,
    double *C_out, double *eps_out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    if (!blas || !F || !X_so || !C_out || !eps_out || nirr <= 1)
        return gdft_scf_diag_d(blas, 1, n, nmo, F, X_so, C_out, eps_out);
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *F_blk = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *C_unsort = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *eps_unsort = gdft_take((size_t)nmo * sizeof(double));
    double *I_blk = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *V_blk = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    int64_t *ord = gdft_take((size_t)nmo * sizeof(int64_t));
    if (!tmp || !F_blk || !C_unsort || !eps_unsort || !I_blk || !V_blk || !ord) {
        gdft_arena_free(mark);
        return gdft_scf_diag_d(blas, 1, n, nmo, F, X_so, C_out, eps_out);
    }
    for (int r = 0; r < nirr; r++) {
        const int64_t mb = mo_n[r];
        if (mb <= 0)
            continue;
        const int64_t off = mo_off[r];
        const double *Xr = X_so + off; /* (n, mb) with stride nmo */
        /* F_blk = Xr^T * F * Xr */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mb, n, 1.0, F, n, Xr, nmo, 0.0, tmp, mb);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mb, mb, n, 1.0, Xr, nmo, tmp, mb, 0.0, F_blk, mb);
        memset(I_blk, 0, (size_t)(mb * mb) * sizeof(double));
        for (int64_t i = 0; i < mb; i++)
            I_blk[i * mb + i] = 1.0;
        if (gdft_scf_diag_d(blas, 1, mb, mb, F_blk, I_blk, V_blk, eps_unsort + off) != 0) {
            gdft_arena_free(mark);
            return gdft_scf_diag_d(blas, 1, n, nmo, F, X_so, C_out, eps_out);
        }
        /* C_r = Xr * V_blk (n x mb) */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, mb, mb, 1.0, Xr, nmo, V_blk, mb, 0.0, tmp, mb);
        for (int64_t row = 0; row < n; row++)
            memcpy(C_unsort + row * nmo + off, tmp + row * mb, (size_t)mb * sizeof(double));
    }
    /* Sort all nmo eigenvalues ascending (preserving exact irrep eigenvectors with zero mixing) */
    for (int64_t i = 0; i < nmo; i++)
        ord[i] = i;
    for (int64_t i = 1; i < nmo; i++) {
        const int64_t key = ord[i];
        const double ev = eps_unsort[key];
        int64_t j = i - 1;
        while (j >= 0 && eps_unsort[ord[j]] > ev) {
            ord[j + 1] = ord[j];
            j--;
        }
        ord[j + 1] = key;
    }
    for (int64_t j = 0; j < nmo; j++)
        eps_out[j] = eps_unsort[ord[j]];
    for (int64_t row = 0; row < n; row++) {
        const double *src = C_unsort + row * nmo;
        double *dst = C_out + row * nmo;
        for (int64_t j = 0; j < nmo; j++)
            dst[j] = src[ord[j]];
    }
    gdft_arena_free(mark);
    return 0;
}

static int ainv_cmp_i64(const void *a, const void *b) {
    const int64_t va = *(const int64_t *)a, vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

/* Benzi-Meyer-Tuma sparse approximate inverse Cholesky (AINV): S^{-1} ~ Z D^{-1} Z^T. */
int gdft_bcsr_ainv(const gdft_blas *blas, const gdft_bcsr *S, double tau_blk, gdft_bcsr *Z_out, double *D_inv_out,
    int nthreads) {
    (void)blas;
    (void)nthreads;
    if (!S || !Z_out || !D_inv_out || S->n <= 0)
        return -1;
    const int64_t n = S->n;
    const int64_t nblk = S->nblk;
    const int64_t blk_sz = S->blk_sz > 0 ? S->blk_sz : 1;

    /* Scratch slot 0: O(n + nblk) index vectors (zero heap malloc, zero caller-arena scratch leak) */
    int64_t *iwork = (int64_t *)gdft_scr(0, (size_t)(7 * n + 2 * nblk + 4) * sizeof(int64_t));
    int64_t *s_off = iwork;
    int64_t *s_cur = s_off + (n + 1);
    int64_t *r_head = s_cur + n;
    int64_t *c_head = r_head + n;
    int64_t *p_list = c_head + n;
    int64_t *col_map = p_list + n;
    int64_t *row_to_blk = col_map + n;
    int64_t *bj_list = row_to_blk + n;
    int64_t *tmp_row_ptr = bj_list + nblk;
    memset(s_off, 0, (size_t)(n + 1) * sizeof(int64_t));

    /* Unpack BCSR S into scalar CSR */
    for (int64_t bi = 0; bi < nblk; bi++) {
        const int64_t r0 = S->blk_off[bi], rd = S->blk_dim[bi];
        for (int64_t p = S->row_ptr[bi]; p < S->row_ptr[bi + 1]; p++) {
            const int64_t bj = S->col_idx[p], cd = S->blk_dim[bj];
            const double *blk = S->data + S->val_off[p];
            for (int64_t r = 0; r < rd; r++) {
                int64_t cnt = 0;
                const double *row = blk + r * cd;
                for (int64_t c = 0; c < cd; c++)
                    if (fabs(row[c]) >= 1e-15 || (r0 + r == S->blk_off[bj] + c))
                        cnt++;
                s_off[r0 + r + 1] += cnt;
            }
        }
    }
    for (int64_t i = 0; i < n; i++)
        s_off[i + 1] += s_off[i];
    const int64_t s_nnz = s_off[n];
    int64_t *s_col = (int64_t *)gdft_scr(1, (size_t)(s_nnz > 0 ? s_nnz : 1) * sizeof(int64_t));
    double *s_val = (double *)gdft_scr(2, (size_t)(s_nnz > 0 ? s_nnz : 1) * sizeof(double));
    memcpy(s_cur, s_off, (size_t)n * sizeof(int64_t));
    for (int64_t bi = 0; bi < nblk; bi++) {
        const int64_t r0 = S->blk_off[bi], rd = S->blk_dim[bi];
        for (int64_t p = S->row_ptr[bi]; p < S->row_ptr[bi + 1]; p++) {
            const int64_t bj = S->col_idx[p], c0 = S->blk_off[bj], cd = S->blk_dim[bj];
            const double *blk = S->data + S->val_off[p];
            for (int64_t r = 0; r < rd; r++) {
                const double *row = blk + r * cd;
                int64_t dst = s_cur[r0 + r];
                for (int64_t c = 0; c < cd; c++) {
                    if (fabs(row[c]) >= 1e-15 || (r0 + r == c0 + c)) {
                        s_col[dst] = c0 + c;
                        s_val[dst] = row[c];
                        dst++;
                    }
                }
                s_cur[r0 + r] = dst;
            }
        }
    }

    /* Dual-linked sparse storage for upper-triangular Z in persistent thread-local scratch */
    int64_t cap_nodes = (n <= 256) ? (n * n + 64) : (s_nnz * 8 + n * 64);
    if (cap_nodes < n * 4) cap_nodes = n * 4;
    int64_t *z_iwork = (int64_t *)gdft_scr(3, (size_t)(4 * cap_nodes) * sizeof(int64_t));
    int64_t *z_row = z_iwork;
    int64_t *z_col = z_row + cap_nodes;
    int64_t *z_rnext = z_col + cap_nodes;
    int64_t *z_cnext = z_rnext + cap_nodes;
    double *z_val = (double *)gdft_scr(4, (size_t)cap_nodes * sizeof(double));
    double *dwork = (double *)gdft_scr(5, (size_t)(n + blk_sz * blk_sz) * sizeof(double));
    double *p_val = dwork;
    double *blk_buf = dwork + n;
    uint8_t *bwork = (uint8_t *)gdft_scr(6, (size_t)(n + nblk));
    uint8_t *p_seen = bwork;
    uint8_t *bj_seen = bwork + n;
    memset(p_val, 0, (size_t)n * sizeof(double));
    memset(bwork, 0, (size_t)(n + nblk));

    for (int64_t i = 0; i < n; i++) {
        r_head[i] = i;
        c_head[i] = i;
        z_row[i] = i;
        z_col[i] = i;
        z_val[i] = 1.0;
        z_rnext[i] = -1;
        z_cnext[i] = -1;
        col_map[i] = -1;
    }
    int64_t n_nodes = n;

    /* Sparse left-looking A-orthogonalization with drop tolerance tau_blk */
    for (int64_t i = 0; i < n; i++) {
        int64_t np = 0;
        for (int64_t sk = s_off[i]; sk < s_off[i + 1]; sk++) {
            const int64_t k = s_col[sk];
            const double sik = s_val[sk];
            for (int64_t nd = r_head[k]; nd >= 0; nd = z_rnext[nd]) {
                const int64_t j = z_col[nd];
                if (j < i)
                    continue;
                const double zkj = z_val[nd];
                if (zkj == 0.0)
                    continue;
                if (!p_seen[j]) {
                    p_seen[j] = 1;
                    p_list[np++] = j;
                }
                p_val[j] += sik * zkj;
            }
        }
        const double di = p_seen[i] ? p_val[i] : 0.0;
        if (fabs(di) < 1e-14)
            return -1;
        const double dinv = 1.0 / di;
        D_inv_out[i] = dinv;

        for (int64_t t = 0; t < np; t++) {
            const int64_t j = p_list[t];
            const double pj = p_val[j];
            p_val[j] = 0.0;
            p_seen[j] = 0;
            if (j <= i)
                continue;
            const double mult = pj * dinv;
            if (fabs(mult) < tau_blk)
                continue;
            for (int64_t nd = c_head[j]; nd >= 0; nd = z_cnext[nd])
                col_map[z_row[nd]] = nd;
            for (int64_t ndi = c_head[i]; ndi >= 0; ndi = z_cnext[ndi]) {
                const double zki = z_val[ndi];
                if (zki == 0.0)
                    continue;
                const int64_t k = z_row[ndi];
                const int64_t ndj = col_map[k];
                if (ndj >= 0) {
                    const double v = z_val[ndj] - mult * zki;
                    z_val[ndj] = fabs(v) >= tau_blk ? v : 0.0;
                } else {
                    const double v = -mult * zki;
                    if (fabs(v) >= tau_blk && n_nodes < cap_nodes) {
                        const int64_t id = n_nodes++;
                        z_row[id] = k;
                        z_col[id] = j;
                        z_val[id] = v;
                        z_rnext[id] = r_head[k];
                        r_head[k] = id;
                        z_cnext[id] = c_head[j];
                        c_head[j] = id;
                        col_map[k] = id;
                    }
                }
            }
            for (int64_t nd = c_head[j]; nd >= 0; nd = z_cnext[nd])
                col_map[z_row[nd]] = -1;
        }
    }

    for (int64_t b = 0; b < nblk; b++)
        for (int64_t r = S->blk_off[b]; r < S->blk_off[b + 1]; r++)
            row_to_blk[r] = b;

    /* Pass 1: count kept BCSR blocks and payload size */
    int64_t nnz_blk = 0, data_len = 0;
    for (int64_t bi = 0; bi < nblk; bi++) {
        tmp_row_ptr[bi] = nnz_blk;
        const int64_t r0 = S->blk_off[bi], rd = S->blk_dim[bi];
        int64_t nbj = 0;
        for (int64_t r = r0; r < r0 + rd; r++) {
            for (int64_t nd = r_head[r]; nd >= 0; nd = z_rnext[nd]) {
                if (z_val[nd] == 0.0) continue;
                const int64_t bj = row_to_blk[z_col[nd]];
                if (!bj_seen[bj]) {
                    bj_seen[bj] = 1;
                    bj_list[nbj++] = bj;
                }
            }
        }
        for (int64_t u = 0; u < nbj; u++) {
            const int64_t bj = bj_list[u];
            const int64_t c0 = S->blk_off[bj], cd = S->blk_dim[bj];
            double fn2 = 0.0;
            for (int64_t r = r0; r < r0 + rd; r++) {
                for (int64_t nd = r_head[r]; nd >= 0; nd = z_rnext[nd]) {
                    const int64_t c = z_col[nd];
                    if (c >= c0 && c < c0 + cd && z_val[nd] != 0.0)
                        fn2 += z_val[nd] * z_val[nd];
                }
            }
            if (sqrt(fn2) >= tau_blk || bi == bj) {
                data_len += rd * cd;
                nnz_blk++;
            }
            bj_seen[bj] = 0;
        }
    }
    tmp_row_ptr[nblk] = nnz_blk;

    /* Allocate exact Z_out on caller arena (zero arena scratch leak) */
    Z_out->n = n;
    Z_out->nblk = nblk;
    Z_out->blk_sz = blk_sz;
    Z_out->nnz_blk = nnz_blk;
    Z_out->blk_off = gdft_take((size_t)(nblk + 1) * sizeof(int64_t));
    Z_out->blk_dim = gdft_take((size_t)nblk * sizeof(int64_t));
    Z_out->row_ptr = gdft_take((size_t)(nblk + 1) * sizeof(int64_t));
    Z_out->col_idx = gdft_take((size_t)(nnz_blk > 0 ? nnz_blk : 1) * sizeof(int64_t));
    Z_out->val_off = gdft_take((size_t)(nnz_blk + 1) * sizeof(int64_t));
    Z_out->frob = gdft_take((size_t)(nnz_blk > 0 ? nnz_blk : 1) * sizeof(double));
    Z_out->data = gdft_take((size_t)(data_len > 0 ? data_len : 1) * sizeof(double));
    memcpy(Z_out->blk_off, S->blk_off, (size_t)(nblk + 1) * sizeof(int64_t));
    memcpy(Z_out->blk_dim, S->blk_dim, (size_t)nblk * sizeof(int64_t));
    memcpy(Z_out->row_ptr, tmp_row_ptr, (size_t)(nblk + 1) * sizeof(int64_t));

    /* Pass 2: fill sorted BCSR blocks directly into Z_out */
    int64_t bpos = 0, dpos = 0;
    for (int64_t bi = 0; bi < nblk; bi++) {
        const int64_t r0 = S->blk_off[bi], rd = S->blk_dim[bi];
        int64_t nbj = 0;
        for (int64_t r = r0; r < r0 + rd; r++) {
            for (int64_t nd = r_head[r]; nd >= 0; nd = z_rnext[nd]) {
                if (z_val[nd] == 0.0) continue;
                const int64_t bj = row_to_blk[z_col[nd]];
                if (!bj_seen[bj]) {
                    bj_seen[bj] = 1;
                    bj_list[nbj++] = bj;
                }
            }
        }
        qsort(bj_list, (size_t)nbj, sizeof(int64_t), ainv_cmp_i64);
        for (int64_t u = 0; u < nbj; u++) {
            const int64_t bj = bj_list[u];
            const int64_t c0 = S->blk_off[bj], cd = S->blk_dim[bj];
            memset(blk_buf, 0, (size_t)(rd * cd) * sizeof(double));
            for (int64_t r = r0; r < r0 + rd; r++) {
                for (int64_t nd = r_head[r]; nd >= 0; nd = z_rnext[nd]) {
                    const int64_t c = z_col[nd];
                    if (c >= c0 && c < c0 + cd && z_val[nd] != 0.0)
                        blk_buf[(r - r0) * cd + (c - c0)] = z_val[nd];
                }
            }
            double fn2 = 0.0;
            for (int64_t e = 0; e < rd * cd; e++)
                fn2 += blk_buf[e] * blk_buf[e];
            const double fn = sqrt(fn2);
            if (fn >= tau_blk || bi == bj) {
                Z_out->col_idx[bpos] = bj;
                Z_out->val_off[bpos] = dpos;
                Z_out->frob[bpos] = fn;
                memcpy(Z_out->data + dpos, blk_buf, (size_t)(rd * cd) * sizeof(double));
                dpos += rd * cd;
                bpos++;
            }
            bj_seen[bj] = 0;
        }
    }
    Z_out->val_off[bpos] = dpos;
    return 0;
}

/* Coupled Newton-Schulz iteration in BCSR for S^{-1/2}:
 * Y_0 = alpha * S, Z_0 = sqrt(alpha) * I;
 * T_k = 0.5 * (3*I - Y_k), Z_{k+1} = Z_k * T_k, Y_{k+1} = T_k * Y_k * T_k. */
int gdft_bcsr_sinvhalf(const gdft_blas *blas, const gdft_bcsr *S, double tau_blk, double tol, int max_iter,
    gdft_bcsr *Z_out, int *iters_out, int nthreads) {
    GDFT_SPAN_FN("scf");
    if (!blas || !S || !Z_out || S->n <= 0)
        return -1;
    const int lim = max_iter > 0 ? max_iter : 40;
    const double eps = tol > 0.0 ? tol : 1e-10;
    double emin = 0.0, emax = 1.0;
    gdft_bcsr_gershgorin(S, &emin, &emax);
    const double alpha = emax > 1e-12 ? (1.0 / emax) : 1.0;

    gdft_bcsr I_mat, Y, Z;
    gdft_bcsr_eye(S->n, S->blk_sz, 1.0, &I_mat);
    gdft_bcsr_eye(S->n, S->blk_sz, sqrt(alpha), &Z);
    gdft_bcsr_axpy(alpha, S, 0.0, &I_mat, tau_blk, &Y);

    int it = 0;
    for (it = 0; it < lim; it++) {
        gdft_bcsr diff, T, Znext, TY, Ynext;
        gdft_bcsr_axpy(1.0, &Y, -1.0, &I_mat, 0.0, &diff);
        if (gdft_bcsr_frob(&diff) < eps)
            break;
        gdft_bcsr_axpy(1.5, &I_mat, -0.5, &Y, tau_blk, &T);
        gdft_bcsr_gemm(blas, &Z, &T, 1.0, tau_blk, &Znext, nthreads);
        gdft_bcsr_gemm(blas, &T, &Y, 1.0, tau_blk, &TY, nthreads);
        gdft_bcsr_gemm(blas, &TY, &T, 1.0, tau_blk, &Ynext, nthreads);
        Z = Znext;
        Y = Ynext;
    }
    *Z_out = Z;
    if (iters_out)
        *iters_out = it;
    return 0;
}

/* Error-controlled block-sparse SP2 density matrix purification (Niklasson 2002; Rubensson 2008). */
int gdft_bcsr_sp2(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double tau_blk, double tol,
    int max_iter, gdft_bcsr *P_out, int *iters_out, int nthreads) {
    GDFT_SPAN_FN("scf");
    if (!blas || !F_orth || !P_out || F_orth->n <= 0 || nocc < 0 || nocc > F_orth->n)
        return -1;
    const int lim = max_iter > 0 ? max_iter : 80;
    const double eps = tol > 0.0 ? tol : 1e-10;
    double emin = 0.0, emax = 1.0;
    gdft_bcsr_gershgorin(F_orth, &emin, &emax);
    const double span = (emax - emin) > 1e-12 ? (emax - emin) : 1.0;

    gdft_bcsr I_mat, X;
    gdft_bcsr_eye(F_orth->n, F_orth->blk_sz, 1.0, &I_mat);
    gdft_bcsr_axpy(emax / span, &I_mat, -1.0 / span, F_orth, tau_blk, &X);

    int it = 0;
    for (it = 0; it < lim; it++) {
        gdft_bcsr X2, diff;
        gdft_bcsr_gemm(blas, &X, &X, 1.0, tau_blk, &X2, nthreads);
        gdft_bcsr_axpy(1.0, &X, -1.0, &X2, 0.0, &diff);
        const double idem = gdft_bcsr_frob(&diff);
        const double tr = gdft_bcsr_trace(&X);
        if (idem < eps && fabs(tr - (double)nocc) < eps * 10.0)
            break;
        if (tr > (double)nocc) {
            X = X2;
        } else {
            gdft_bcsr Xnext;
            gdft_bcsr_axpy(2.0, &X, -1.0, &X2, tau_blk, &Xnext);
            X = Xnext;
        }
    }
    *P_out = X;
    if (iters_out)
        *iters_out = it;
    return 0;
}

/* 4th-order Trace-Resetting Purification (TRS4, Niklasson-Tymczak-Challacombe 2003) in BCSR. */
int gdft_bcsr_trs4(const gdft_blas *blas, int64_t nocc, const gdft_bcsr *F_orth, double tau_blk, double tol,
    int max_iter, gdft_bcsr *P_out, int *iters_out, int nthreads) {
    GDFT_SPAN_FN("scf");
    if (!blas || !F_orth || !P_out || F_orth->n <= 0 || nocc < 0 || nocc > F_orth->n)
        return -1;
    const int lim = max_iter > 0 ? max_iter : 60;
    const double eps = tol > 0.0 ? tol : 1e-10;
    double emin = 0.0, emax = 1.0;
    gdft_bcsr_gershgorin(F_orth, &emin, &emax);
    const double span = (emax - emin) > 1e-12 ? (emax - emin) : 1.0;

    gdft_bcsr I_mat, X;
    gdft_bcsr_eye(F_orth->n, F_orth->blk_sz, 1.0, &I_mat);
    gdft_bcsr_axpy(emax / span, &I_mat, -1.0 / span, F_orth, tau_blk, &X);

    int it = 0;
    for (it = 0; it < lim; it++) {
        gdft_bcsr X2, diff;
        gdft_bcsr_gemm(blas, &X, &X, 1.0, tau_blk, &X2, nthreads);
        gdft_bcsr_axpy(1.0, &X, -1.0, &X2, 0.0, &diff);
        const double idem = gdft_bcsr_frob(&diff);
        const double tr = gdft_bcsr_trace(&X);
        if (idem < eps && fabs(tr - (double)nocc) < eps * 10.0)
            break;

        /* F(X) = X^2 * (4*X - 3*X^2), G(X) = (X - X^2)^2 */
        gdft_bcsr T43, FX, GX;
        gdft_bcsr_axpy(4.0, &X, -3.0, &X2, tau_blk, &T43);
        gdft_bcsr_gemm(blas, &X2, &T43, 1.0, tau_blk, &FX, nthreads);
        gdft_bcsr_gemm(blas, &diff, &diff, 1.0, tau_blk, &GX, nthreads);

        const double trF = gdft_bcsr_trace(&FX);
        const double trG = gdft_bcsr_trace(&GX);
        const double gamma = (trG > 1e-15) ? ((double)nocc - trF) / trG : -1.0;
        if (gamma >= 0.0 && gamma <= 6.0) {
            gdft_bcsr Xnext;
            gdft_bcsr_axpy(1.0, &FX, gamma, &GX, tau_blk, &Xnext);
            X = Xnext;
        } else if (tr > (double)nocc) {
            X = X2;
        } else {
            gdft_bcsr Xnext;
            gdft_bcsr_axpy(2.0, &X, -1.0, &X2, tau_blk, &Xnext);
            X = Xnext;
        }
    }
    *P_out = X;
    if (iters_out)
        *iters_out = it;
    return 0;
}
