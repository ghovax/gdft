#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_gpu.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "gdft_arena.h"
#include "gdft_parallel.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_contract.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>


/* DF exchange K = sum_P (B_P C)(B_P C)^T; each thread writes a private slice reduced after. */

#ifdef _OPENMP
#endif



typedef struct {
    int use_sparse;
    int64_t nblks;
    int64_t kblk;
    int64_t *blk_m;
    int64_t *act_rows;
    double *lsub_all;
} df_ex_lplan;

/* Precompute per-block active AO rows of localized orbitals c (n x o) once per DF-K call. */
static int df_ex_lplan_init(int64_t n, int64_t o, const double *c, df_ex_lplan *pl) {
    memset(pl, 0, sizeof(*pl));
    const int64_t kblk = 8;
    pl->kblk = kblk;
    if (o <= kblk)
        return 0;
    double lmax = 0.0;
    for (int64_t i = 0; i < n * o; i++) {
        const double av = fabs(c[i]);
        if (av > lmax)
            lmax = av;
    }
    if (lmax == 0.0)
        return 0;
    const double cut = 1e-10 * lmax;
    const int64_t nblks = (o + kblk - 1) / kblk;
    int64_t *blk_m = gdft_take((size_t)nblks * sizeof(int64_t));
    int64_t *act_rows = gdft_take((size_t)(nblks * n) * sizeof(int64_t));
    double *lsub_all = gdft_take((size_t)(n * o) * sizeof(double));
    if (!blk_m || !act_rows || !lsub_all)
        return 1;
    int64_t total_act = 0;
    for (int64_t b = 0; b < nblks; b++) {
        const int64_t k0 = b * kblk;
        const int64_t kn = (o - k0 < kblk) ? (o - k0) : kblk;
        int64_t *ar = act_rows + b * n;
        int64_t m = 0;
        for (int64_t mu = 0; mu < n; mu++) {
            const double *crow = c + mu * o + k0;
            double rmx = 0.0;
            for (int64_t j = 0; j < kn; j++) {
                const double av = fabs(crow[j]);
                if (av > rmx)
                    rmx = av;
            }
            if (rmx > cut)
                ar[m++] = mu;
        }
        blk_m[b] = m;
        total_act += m;
    }
    if (total_act * 2 >= nblks * n)
        return 0;
    for (int64_t b = 0; b < nblks; b++) {
        const int64_t k0 = b * kblk;
        const int64_t kn = (o - k0 < kblk) ? (o - k0) : kblk;
        const int64_t m = blk_m[b];
        const int64_t *ar = act_rows + b * n;
        double *ldst = lsub_all + k0 * n;
        for (int64_t r = 0; r < m; r++)
            memcpy(ldst + r * kn, c + ar[r] * o + k0, (size_t)kn * sizeof(double));
    }
    pl->use_sparse = 1;
    pl->nblks = nblks;
    pl->blk_m = blk_m;
    pl->act_rows = act_rows;
    pl->lsub_all = lsub_all;
    return 0;
}

/* Contract auxiliary chunk facs_blk (nb, n, n) with localized orbitals c (n, o) using precomputed plan. */
static void df_ex_b_times_l(const gdft_blas *blas, int64_t nb, int64_t n, int64_t o,
    const double *facs_blk, const double *c, const df_ex_lplan *pl, double *flat, double *bsub) {
    if (!pl->use_sparse) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o, n, 1.0, facs_blk, n, c, o, 0.0, flat, o);
        return;
    }
    for (int64_t p = 0; p < nb; p++) {
        const double *bp = facs_blk + p * n * n;
        double *fp = flat + p * n * o;
        for (int64_t b = 0; b < pl->nblks; b++) {
            const int64_t k0 = b * pl->kblk;
            const int64_t kn = (o - k0 < pl->kblk) ? (o - k0) : pl->kblk;
            const int64_t m = pl->blk_m[b];
            if (m == 0) {
                for (int64_t r = 0; r < n; r++)
                    memset(fp + r * o + k0, 0, (size_t)kn * sizeof(double));
                continue;
            }
            const int64_t *ar = pl->act_rows + b * n;
            const double *lsub = pl->lsub_all + k0 * n;
            for (int64_t r = 0; r < m; r++)
                memcpy(bsub + r * n, bp + ar[r] * n, (size_t)n * sizeof(double));
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, kn, m, 1.0, bsub, n, lsub, kn, 0.0, fp + k0, o);
        }
    }
}

/* Repack flat (nb, n, ldf) cols [col_off, col_off+o) into g (n, nb * o) with sequential writes. */
static void df_ex_repack_syrk(const double *restrict flat, int64_t nb, int64_t n, int64_t o,
    int64_t ldf, int64_t col_off, double *restrict g) {
    const int64_t nbo = nb * o;
    const int64_t stride_p = n * ldf;
    for (int64_t i = 0; i < n; i++) {
        double *restrict gi = g + i * nbo;
        const double *restrict fi = flat + i * ldf + col_off;
        for (int64_t p = 0; p < nb; p++)
            memcpy(gi + p * o, fi + p * stride_p, (size_t)o * sizeof(double));
    }
}

/* Fused two-spin repack: streams flat (nb, n, o0 + o1) once into g0 (n, nb * o0) and g1 (n, nb * o1). */
static void df_ex_repack_pair(const double *restrict flat, int64_t nb, int64_t n, int64_t o0, int64_t o1,
    double *restrict g0, double *restrict g1) {
    const int64_t oab = o0 + o1;
    const int64_t nbo0 = nb * o0;
    const int64_t nbo1 = nb * o1;
    const int64_t stride_p = n * oab;
    for (int64_t i = 0; i < n; i++) {
        double *restrict gi0 = g0 + i * nbo0;
        double *restrict gi1 = g1 + i * nbo1;
        const double *restrict fi = flat + i * oab;
        for (int64_t p = 0; p < nb; p++) {
            const double *restrict src = fi + p * stride_p;
            memcpy(gi0 + p * o0, src, (size_t)o0 * sizeof(double));
            memcpy(gi1 + p * o1, src + o0, (size_t)o1 * sizeof(double));
        }
    }
}

/* Choose auxiliary slab size balancing L2/L3 cache residency and OpenMP load balance. */
static int64_t df_ex_chunk(int64_t naux, int64_t n, int64_t o, int64_t chunk, int nth) {
    int64_t eff = chunk > 0 ? chunk : 32;
    while (eff > 1 && ((size_t)n * (size_t)eff * (size_t)o * sizeof(double) > (256u << 10)
            || (nth > 1 && (naux + eff - 1) / eff < 4 * nth))) {
        if (eff == 2 && o < 48)
            break;
        eff >>= 1;
    }
    return eff;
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
    const int64_t eff_chunk = df_ex_chunk(naux, n, o, chunk, nth_f);
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    df_ex_lplan lplan;
    if (!fail_pad || df_ex_lplan_init(n, o, c, &lplan)) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (gdft_tid() == 0)
            nact = omp_get_num_threads();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        double *part = gdft_scr(1, (size_t)(n * n) * sizeof(double));
        double *flat = gdft_scr(2, (size_t)(n * eff_chunk * o) * sizeof(double));
        double *gbuf = eff_chunk > 1 ? gdft_take((size_t)(n * eff_chunk * o) * sizeof(double)) : NULL;
        double *bsub = lplan.use_sparse ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
        double *mine = parts + (size_t)gdft_tid() * tri;
        loc_fail = !part || !flat || (eff_chunk > 1 && !gbuf) || (lplan.use_sparse && !bsub);
        int has_work = 0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            df_ex_b_times_l(blas, nb, n, o, facs + start * n * n, c, &lplan, flat, bsub);
            const double *syrk_a = flat;
            if (nb > 1) {
                df_ex_repack_syrk(flat, nb, n, o, o, 0, gbuf);
                syrk_a = gbuf;
            }
            blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * o, 1.0, syrk_a, nb * o, has_work ? 1.0 : 0.0, part, n);
            has_work = 1;
        }
        gdft_arena_free(tmark);
        if (has_work && !loc_fail) {
            for (int64_t i = 0; i < n; i++) {
                double *restrict mi = mine + (size_t)(i * (i + 1) / 2);
                const double *restrict pi = part + i * n;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++)
                    mi[j] = pi[j];
            }
        } else {
            memset(mine, 0, tri * sizeof(double));
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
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
            for (int64_t i0 = 0; i0 < n; i0 += 32) {
                const int64_t i1 = i0 + 32 < n ? i0 + 32 : n;
                for (int64_t j0 = 0; j0 <= i0; j0 += 32) {
                    const int64_t j1 = j0 + 32 < n ? j0 + 32 : n;
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t jlim = j1 < i ? j1 : i;
                        for (int64_t j = j0; j < jlim; j++)
                            ex[j * n + i] = ex[i * n + j];
                    }
                }
            }
        }
    }
    for (int t = 0; t < nact; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* Fused two-spin DF exchange: streams facs once for both spins and uses fat contiguous dsyrk per spin. */
int gdft_df_ex_pair(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o0, int64_t o1, const double *facs,
    const double *c0, const double *c1, int64_t chunk, int nthreads, double *ex0, double *ex1) {
    if (n <= 0 || naux <= 0 || (o0 <= 0 && o1 <= 0)) {
        if (n > 0) {
            memset(ex0, 0, (size_t)(n * n) * sizeof(double));
            memset(ex1, 0, (size_t)(n * n) * sizeof(double));
        }
        return 0;
    }
    if (o1 <= 0) {
        memset(ex1, 0, (size_t)(n * n) * sizeof(double));
        return gdft_df_ex_f(blas, naux, n, o0, facs, c0, chunk, nthreads, ex0);
    }
    if (o0 <= 0) {
        memset(ex0, 0, (size_t)(n * n) * sizeof(double));
        return gdft_df_ex_f(blas, naux, n, o1, facs, c1, chunk, nthreads, ex1);
    }
    GDFT_SPAN_FN("scf");
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const int64_t oab = o0 + o1;
    const size_t tri = ((size_t)(n * (n + 1) / 2) + 7u) & ~(size_t)7u;
    double *parts = gdft_scr(3, (size_t)(2 * nth_f) * tri * sizeof(double));
    const gdft_mark fmark = gdft_arena_mark();
    double *cab = gdft_take((size_t)(n * oab) * sizeof(double));
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    if (!parts || !cab || !fail_pad) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(cab + mu * oab, c0 + mu * o0, (size_t)o0 * sizeof(double));
        memcpy(cab + mu * oab + o0, c1 + mu * o1, (size_t)o1 * sizeof(double));
    }
    df_ex_lplan lplan;
    if (df_ex_lplan_init(n, oab, cab, &lplan)) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    const int64_t eff_chunk = df_ex_chunk(naux, n, oab, chunk, nth_f);
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (gdft_tid() == 0)
            nact = omp_get_num_threads();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        double *part0 = gdft_scr(0, (size_t)(n * n) * sizeof(double));
        double *part1 = gdft_scr(1, (size_t)(n * n) * sizeof(double));
        double *flat = gdft_scr(2, (size_t)(n * eff_chunk * oab) * sizeof(double));
        double *gbuf = eff_chunk > 1 ? gdft_take((size_t)(n * eff_chunk * oab) * sizeof(double)) : NULL;
        double *bsub = lplan.use_sparse ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
        double *mine0 = parts + (size_t)(2 * gdft_tid()) * tri;
        double *mine1 = mine0 + tri;
        loc_fail = !part0 || !part1 || !flat || (eff_chunk > 1 && !gbuf) || (lplan.use_sparse && !bsub);
        int has_work = 0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            const double beta = has_work ? 1.0 : 0.0;
            df_ex_b_times_l(blas, nb, n, oab, facs + start * n * n, cab, &lplan, flat, bsub);
            if (nb == 1) {
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, o0, 1.0, flat, oab, beta, part0, n);
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, o1, 1.0, flat + o0, oab, beta, part1, n);
            } else {
                double *g0 = gbuf;
                double *g1 = gbuf + n * nb * o0;
                df_ex_repack_pair(flat, nb, n, o0, o1, g0, g1);
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * o0, 1.0, g0, nb * o0, beta, part0, n);
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * o1, 1.0, g1, nb * o1, beta, part1, n);
            }
            has_work = 1;
        }
        gdft_arena_free(tmark);
        if (has_work && !loc_fail) {
            for (int64_t i = 0; i < n; i++) {
                const size_t off = (size_t)(i * (i + 1) / 2);
                double *restrict m0 = mine0 + off, *restrict m1 = mine1 + off;
                const double *restrict p0 = part0 + i * n, *restrict p1 = part1 + i * n;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++) {
                    m0[j] = p0[j];
                    m1[j] = p1[j];
                }
            }
        } else {
            memset(mine0, 0, 2 * tri * sizeof(double));
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
#pragma omp barrier
        int any_fail = 0;
        for (int t = 0; t < nact; t++)
            any_fail |= fail_pad[t * 16];
        if (!any_fail) {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; i++) {
                const size_t base = (size_t)(i * (i + 1) / 2);
                double *restrict r0 = ex0 + i * n, *restrict r1 = ex1 + i * n;
                const double *restrict a0 = parts + base, *restrict b0 = parts + tri + base;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++) {
                    r0[j] = a0[j];
                    r1[j] = b0[j];
                }
                for (int t = 1; t < nact; t++) {
                    const double *restrict at = parts + (size_t)(2 * t) * tri + base;
                    const double *restrict bt = at + tri;
#pragma omp simd
                    for (int64_t j = 0; j <= i; j++) {
                        r0[j] += at[j];
                        r1[j] += bt[j];
                    }
                }
            }
#pragma omp for schedule(static) nowait
            for (int64_t i0 = 0; i0 < n; i0 += 32) {
                const int64_t i1 = i0 + 32 < n ? i0 + 32 : n;
                for (int64_t j0 = 0; j0 <= i0; j0 += 32) {
                    const int64_t j1 = j0 + 32 < n ? j0 + 32 : n;
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t jlim = j1 < i ? j1 : i;
                        for (int64_t j = j0; j < jlim; j++) {
                            ex0[j * n + i] = ex0[i * n + j];
                            ex1[j * n + i] = ex1[i * n + j];
                        }
                    }
                }
            }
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
            if (gdft_tid() == 0)
                nact = omp_get_num_threads();
#endif
            double *flat = gdft_scr(0, (size_t)(n * eff_chunk * o) * sizeof(double));
            double *boo = gdft_scr(1, (size_t)(o * o) * sizeof(double));
            double *mine = parts + (size_t)gdft_tid() * no_sz;
            memset(mine, 0, no_sz * sizeof(double));
            loc_fail = !flat || !boo;
            int has_work = 0;
#pragma omp for schedule(dynamic, 1)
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
            fail_pad[gdft_tid() * 16] = loc_fail;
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

/* Signed DF exchange K = sum_P [(B_P Cp)(B_P Cp)^T - (B_P Cn)(B_P Cn)^T] in a single pass over facs. */
int gdft_df_ex_signed(const gdft_blas *blas, int64_t naux, int64_t n, int64_t op, int64_t on,
    const double *facs, const double *cp, const double *cn, int64_t chunk, int nthreads, double *ex) {
    if (n <= 0 || naux <= 0 || (op <= 0 && on <= 0)) {
        if (n > 0)
            memset(ex, 0, (size_t)(n * n) * sizeof(double));
        return 0;
    }
    if (on <= 0)
        return gdft_df_ex_f(blas, naux, n, op, facs, cp, chunk, nthreads, ex);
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
    const int64_t ot = op + on;
    const int64_t eff_chunk = df_ex_chunk(naux, n, ot, chunk, nth_f);
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    double *cpn = gdft_take((size_t)(n * ot) * sizeof(double));
    df_ex_lplan lplan;
    if (!fail_pad || !cpn) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    for (int64_t i = 0; i < n; i++) {
        if (op > 0)
            memcpy(cpn + i * ot, cp + i * op, (size_t)op * sizeof(double));
        memcpy(cpn + i * ot + op, cn + i * on, (size_t)on * sizeof(double));
    }
    if (df_ex_lplan_init(n, ot, cpn, &lplan)) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (gdft_tid() == 0)
            nact = omp_get_num_threads();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        double *part = gdft_scr(1, (size_t)(n * n) * sizeof(double));
        double *flat = gdft_scr(2, (size_t)(n * eff_chunk * ot) * sizeof(double));
        double *gbuf = eff_chunk > 1 ? gdft_take((size_t)(n * eff_chunk * ot) * sizeof(double)) : NULL;
        double *bsub = lplan.use_sparse ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
        double *mine = parts + (size_t)gdft_tid() * tri;
        memset(mine, 0, tri * sizeof(double));
        loc_fail = !part || !flat || (eff_chunk > 1 && !gbuf) || (lplan.use_sparse && !bsub);
        int has_work = 0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            df_ex_b_times_l(blas, nb, n, ot, facs + start * n * n, cpn, &lplan, flat, bsub);
            if (nb == 1) {
                double beta = has_work ? 1.0 : 0.0;
                if (op > 0) {
                    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, op, 1.0, flat, ot, beta, part, n);
                    beta = 1.0;
                }
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, on, -1.0, flat + op, ot, beta, part, n);
            } else if (op > 0) {
                double *gp = gbuf;
                double *gn = gbuf + n * nb * op;
                df_ex_repack_pair(flat, nb, n, op, on, gp, gn);
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * op, 1.0, gp, nb * op, has_work ? 1.0 : 0.0, part, n);
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * on, -1.0, gn, nb * on, 1.0, part, n);
            } else {
                df_ex_repack_syrk(flat, nb, n, on, ot, 0, gbuf);
                blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * on, -1.0, gbuf, nb * on, has_work ? 1.0 : 0.0, part, n);
            }
            has_work = 1;
        }
        gdft_arena_free(tmark);
        if (has_work && !loc_fail) {
            for (int64_t i = 0; i < n; i++) {
                double *restrict mi = mine + (size_t)(i * (i + 1) / 2);
                const double *restrict pi = part + i * n;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++)
                    mi[j] = pi[j];
            }
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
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
            for (int64_t i0 = 0; i0 < n; i0 += 32) {
                const int64_t i1 = i0 + 32 < n ? i0 + 32 : n;
                for (int64_t j0 = 0; j0 <= i0; j0 += 32) {
                    const int64_t j1 = j0 + 32 < n ? j0 + 32 : n;
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t jlim = j1 < i ? j1 : i;
                        for (int64_t j = j0; j < jlim; j++)
                            ex[j * n + i] = ex[i * n + j];
                    }
                }
            }
        }
    }
    for (int t = 0; t < nact; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return failed;
}

/* Two-spin signed DF exchange in a single pass over facs. */
int gdft_df_ex_signed_pair(const gdft_blas *blas, int64_t naux, int64_t n,
    int64_t op0, int64_t on0, int64_t op1, int64_t on1, const double *facs,
    const double *cp0, const double *cn0, const double *cp1, const double *cn1,
    int64_t chunk, int nthreads, double *ex0, double *ex1) {
    const int64_t o0 = op0 + on0, o1 = op1 + on1, ot = o0 + o1;
    if (n <= 0 || naux <= 0 || ot <= 0) {
        if (n > 0) {
            memset(ex0, 0, (size_t)(n * n) * sizeof(double));
            memset(ex1, 0, (size_t)(n * n) * sizeof(double));
        }
        return 0;
    }
    if (o0 <= 0) {
        memset(ex0, 0, (size_t)(n * n) * sizeof(double));
        return gdft_df_ex_signed(blas, naux, n, op1, on1, facs, cp1, cn1, chunk, nthreads, ex1);
    }
    if (o1 <= 0) {
        memset(ex1, 0, (size_t)(n * n) * sizeof(double));
        return gdft_df_ex_signed(blas, naux, n, op0, on0, facs, cp0, cn0, chunk, nthreads, ex0);
    }
    GDFT_SPAN_FN("scf");
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const size_t tri = ((size_t)(n * (n + 1) / 2) + 7u) & ~(size_t)7u;
    double *parts = gdft_scr(3, (size_t)(2 * nth_f) * tri * sizeof(double));
    if (!parts) {
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    const int64_t eff_chunk = df_ex_chunk(naux, n, ot, chunk, nth_f);
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    double *call = gdft_take((size_t)(n * ot) * sizeof(double));
    df_ex_lplan lplan;
    if (!fail_pad || !call) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    for (int64_t i = 0; i < n; i++) {
        double *dst = call + i * ot;
        int64_t off = 0;
        if (op0 > 0) { memcpy(dst + off, cp0 + i * op0, (size_t)op0 * sizeof(double)); off += op0; }
        if (on0 > 0) { memcpy(dst + off, cn0 + i * on0, (size_t)on0 * sizeof(double)); off += on0; }
        if (op1 > 0) { memcpy(dst + off, cp1 + i * op1, (size_t)op1 * sizeof(double)); off += op1; }
        if (on1 > 0) { memcpy(dst + off, cn1 + i * on1, (size_t)on1 * sizeof(double)); }
    }
    if (df_ex_lplan_init(n, ot, call, &lplan)) {
        gdft_arena_free(fmark);
        if (blas->set_threads)
            blas->set_threads(saved);
        return 1;
    }
    const int64_t max_g = (op0 > on0 ? op0 : on0) > (op1 > on1 ? op1 : on1)
        ? (op0 > on0 ? op0 : on0) : (op1 > on1 ? op1 : on1);
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (gdft_tid() == 0)
            nact = omp_get_num_threads();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        double *part0 = gdft_scr(0, (size_t)(n * n) * sizeof(double));
        double *part1 = gdft_scr(1, (size_t)(n * n) * sizeof(double));
        double *flat = gdft_scr(2, (size_t)(n * eff_chunk * ot) * sizeof(double));
        double *gbuf = eff_chunk > 1 ? gdft_take((size_t)(n * eff_chunk * max_g) * sizeof(double)) : NULL;
        double *bsub = lplan.use_sparse ? gdft_take((size_t)(n * n) * sizeof(double)) : NULL;
        double *mine0 = parts + (size_t)(2 * gdft_tid()) * tri;
        double *mine1 = mine0 + tri;
        memset(mine0, 0, 2 * tri * sizeof(double));
        loc_fail = !part0 || !part1 || !flat || (eff_chunk > 1 && !gbuf) || (lplan.use_sparse && !bsub);
        int has_work = 0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            df_ex_b_times_l(blas, nb, n, ot, facs + start * n * n, call, &lplan, flat, bsub);
            double b0 = has_work ? 1.0 : 0.0;
            double b1 = has_work ? 1.0 : 0.0;
            if (nb == 1) {
                if (op0 > 0) { blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, op0, 1.0, flat, ot, b0, part0, n); b0 = 1.0; }
                if (on0 > 0) { blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, on0, -1.0, flat + op0, ot, b0, part0, n); }
                if (op1 > 0) { blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, op1, 1.0, flat + o0, ot, b1, part1, n); b1 = 1.0; }
                if (on1 > 0) { blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, on1, -1.0, flat + o0 + op1, ot, b1, part1, n); }
            } else {
                if (op0 > 0) { df_ex_repack_syrk(flat, nb, n, op0, ot, 0, gbuf); blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * op0, 1.0, gbuf, nb * op0, b0, part0, n); b0 = 1.0; }
                if (on0 > 0) { df_ex_repack_syrk(flat, nb, n, on0, ot, op0, gbuf); blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * on0, -1.0, gbuf, nb * on0, b0, part0, n); }
                if (op1 > 0) { df_ex_repack_syrk(flat, nb, n, op1, ot, o0, gbuf); blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * op1, 1.0, gbuf, nb * op1, b1, part1, n); b1 = 1.0; }
                if (on1 > 0) { df_ex_repack_syrk(flat, nb, n, on1, ot, o0 + op1, gbuf); blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, n, nb * on1, -1.0, gbuf, nb * on1, b1, part1, n); }
            }
            has_work = 1;
        }
        gdft_arena_free(tmark);
        if (has_work && !loc_fail) {
            for (int64_t i = 0; i < n; i++) {
                const size_t off = (size_t)(i * (i + 1) / 2);
                double *restrict m0 = mine0 + off, *restrict m1 = mine1 + off;
                const double *restrict p0 = part0 + i * n, *restrict p1 = part1 + i * n;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++) {
                    m0[j] = p0[j];
                    m1[j] = p1[j];
                }
            }
        }
        fail_pad[gdft_tid() * 16] = loc_fail;
#pragma omp barrier
        int any_fail = 0;
        for (int t = 0; t < nact; t++)
            any_fail |= fail_pad[t * 16];
        if (!any_fail) {
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n; i++) {
                const size_t base = (size_t)(i * (i + 1) / 2);
                double *restrict r0 = ex0 + i * n, *restrict r1 = ex1 + i * n;
                const double *restrict a0 = parts + base, *restrict b0 = parts + tri + base;
#pragma omp simd
                for (int64_t j = 0; j <= i; j++) {
                    r0[j] = a0[j];
                    r1[j] = b0[j];
                }
                for (int t = 1; t < nact; t++) {
                    const double *restrict at = parts + (size_t)(2 * t) * tri + base;
                    const double *restrict bt = at + tri;
#pragma omp simd
                    for (int64_t j = 0; j <= i; j++) {
                        r0[j] += at[j];
                        r1[j] += bt[j];
                    }
                }
            }
#pragma omp for schedule(static) nowait
            for (int64_t i0 = 0; i0 < n; i0 += 32) {
                const int64_t i1 = i0 + 32 < n ? i0 + 32 : n;
                for (int64_t j0 = 0; j0 <= i0; j0 += 32) {
                    const int64_t j1 = j0 + 32 < n ? j0 + 32 : n;
                    for (int64_t i = i0; i < i1; i++) {
                        const int64_t jlim = j1 < i ? j1 : i;
                        for (int64_t j = j0; j < jlim; j++) {
                            ex0[j * n + i] = ex0[i * n + j];
                            ex1[j * n + i] = ex1[i * n + j];
                        }
                    }
                }
            }
        }
    }
    for (int t = 0; t < nact; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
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
        fail_pad[gdft_tid() * 16] = loc_fail;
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
static const double _SCF_DIIS_CMAX = 10.0;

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

int gdft_scf_diis_d(const gdft_blas *blas, int64_t cnt, int64_t vec_len, int64_t err_len,
    const double *const *vecs, const double *const *errs, double *out);
int64_t gdft_scf_orth_d(const gdft_blas *blas, int64_t n, const double *ovlp, double tol, double *out, double *edge);
#define SCF_GPU_NATIVE_MIN_FLOPS 16777216LL
#define SCF_GPU_METAL_MIN_FLOPS 25000000000LL

static void scf_dgemm(const gdft_blas *blas, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    gdft_gpu_dev *gpu = gdft_gpu_default_dev();
    if (gpu && m > 0 && n > 0 && k > 0) {
        gdft_gpu_info gi;
        if (gdft_gpu_get_info(gpu, &gi) == GDFT_GPU_OK) {
            const int64_t work = m * n * k;
            const int use_gpu =
                ((gi.backend == GDFT_GPU_BACKEND_CUDA || gi.backend == GDFT_GPU_BACKEND_HIP) &&
                    m >= 128 && n >= 128 && k >= 128 && work >= SCF_GPU_NATIVE_MIN_FLOPS) ||
                (gi.backend == GDFT_GPU_BACKEND_METAL &&
                    m >= 1024 && n >= 1024 && k >= 1024 && work >= SCF_GPU_METAL_MIN_FLOPS);
            if (use_gpu && gdft_gpu_ozaki_dgemm(gpu, ta == TRANS, tb == TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c,
                               ldc, NULL) == GDFT_GPU_OK)
                return;
        }
    }
    blas->dgemm(ROW_MAJOR, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

int gdft_scf_diag_d(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
    const double *x, double *coeff, double *evals);
void gdft_scf_grad_d(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
    const double *dens, const double *ovlp, const double *x, double *error);
void gdft_scf_dens_d(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ_cnt, const double *c,
    const int64_t *occ_idx, const double *occ_wts, double *fac, double *dens);

int gdft_scf_diis_cmax_d(const gdft_blas *blas, int64_t cnt, int64_t vec_len, int64_t err_len,
    const double *const *vecs, const double *const *errors, double cmax_lim, double *out) {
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
    const double lim = cmax_lim > 0.0 ? cmax_lim : _SCF_DIIS_CMAX;
    const double cap_w = cmax > lim ? 1.0 - lim / cmax : 0.0;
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

int gdft_scf_diis_d(const gdft_blas *blas, int64_t cnt, int64_t vec_len, int64_t err_len,
    const double *const *vecs, const double *const *errors, double *out) {
    return gdft_scf_diis_cmax_d(blas, cnt, vec_len, err_len, vecs, errors, _SCF_DIIS_CMAX, out);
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
    return gdft_scf_diag_d(blas, nspin, n, m, fock, x, coeff, evals);
}

void gdft_scf_dens_f(const gdft_blas *blas, int64_t n, int64_t m, int64_t occ_cnt, const double *c,
    const int64_t *occ_idx, const double *occ_wts, double *fac, double *dens) {
    gdft_scf_dens_d(blas, n, m, occ_cnt, c, occ_idx, occ_wts, fac, dens);
}

void gdft_scf_grad_f(const gdft_blas *blas, int64_t nspin, int64_t n, int64_t m, const double *fock,
    const double *dens, const double *ovlp, const double *x, double *error) {
    gdft_scf_grad_d(blas, nspin, n, m, fock, dens, ovlp, x, error);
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
        part_pad[gdft_tid() * 16] = mine;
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
        sum_pad[gdft_tid() * 8] = mine;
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
    const int saved = (!in_par && blas->set_threads && blas->get_threads && bthr > 1) ? blas->get_threads() : 0;
    if (saved > 0)
        blas->set_threads(bthr);
    for (int64_t s = 0; s < nspin; s++) {
        const double *f_d = fock + s * n * n;
        double *cs = coeff + s * n * m;
        double *es = evals + s * m;
        scf_dgemm(blas, NO_TRANS, NO_TRANS, n, m, n, 1.0, f_d, n, x, m, 0.0, tmp, m);
        scf_dgemm(blas, TRANS, NO_TRANS, m, m, n, 1.0, x, m, tmp, m, 0.0, f_orth, m);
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
        scf_dgemm(blas, NO_TRANS, TRANS, n, m, m, 1.0, x, m, f_orth, m, 0.0, cs, m);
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
    const int saved = (!in_par && blas->set_threads && blas->get_threads && bthr > 1) ? blas->get_threads() : 0;
    if (saved > 0)
        blas->set_threads(bthr);
    scf_dgemm(blas, NO_TRANS, NO_TRANS, n, m, n, 1.0, ovlp, n, x, m, 0.0, sx, m);
    for (int64_t s = 0; s < nspin; s++) {
        const double *f_d = fock + s * n * n;
        const double *d_d = dens + s * n * n;
        double *es = error + s * m * m;
        scf_dgemm(blas, NO_TRANS, NO_TRANS, n, m, n, 1.0, d_d, n, sx, m, 0.0, dsx, m);
        scf_dgemm(blas, NO_TRANS, NO_TRANS, n, m, n, 1.0, f_d, n, dsx, m, 0.0, fdsx, m);
        scf_dgemm(blas, TRANS, NO_TRANS, m, m, n, 1.0, x, m, fdsx, m, 0.0, es, m);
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
