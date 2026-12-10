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
#include "gdft_drv.h"
#include "gdft_linalg.h"
#include "gdft_scratch.h"
#include <math.h>


/* DF exchange K = sum_P (B_P C)(B_P C)^T via zero-copy Y_P = C^T B_P and dsyrk(TRANS). */

static const int64_t _DF_EX_KBLK = 8;
static const int64_t _DF_EX_TILE = 32;
static const double _DF_EX_SCR_TOL = 1.0e-12;

typedef struct {
    int use_sparse;
    int64_t nblks;
    int64_t kblk;
    int64_t *blk_m;
    int64_t *act_rows;
    double *lsub_t;
    double *blk_max;
} df_ex_lplan;

/* Pivoted Cholesky localization of occupied orbitals: L * L^T = C * C^T (rank r <= o). */
static int64_t df_ex_localize_chol(int64_t n, int64_t o, const double *restrict c, double *restrict l_out) {
    if (n <= 0 || o <= 0)
        return 0;
    const gdft_mark mk = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    double *l_col = gdft_take((size_t)(o * n) * sizeof(double));
    double *g = gdft_take((size_t)n * sizeof(double));
    if (!diag || !l_col || !g) {
        gdft_arena_free(mk);
        return -1;
    }
    double tr = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double *restrict ci = c + i * o;
        double sum = 0.0;
#pragma omp simd reduction(+ : sum)
        for (int64_t k = 0; k < o; k++)
            sum += ci[k] * ci[k];
        diag[i] = sum;
        tr += sum;
    }
    const double tol = 1.0e-14 * (tr > 1.0 ? tr : 1.0);
    int64_t r = 0;
    for (int64_t step = 0; step < o; step++) {
        int64_t piv = 0;
        double dmax = diag[0];
        for (int64_t i = 1; i < n; i++) {
            if (diag[i] > dmax) {
                dmax = diag[i];
                piv = i;
            }
        }
        if (dmax <= tol)
            break;
        const double *restrict cp = c + piv * o;
        for (int64_t i = 0; i < n; i++) {
            const double *restrict ci = c + i * o;
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (int64_t k = 0; k < o; k++)
                s += ci[k] * cp[k];
            g[i] = s;
        }
        for (int64_t j = 0; j < r; j++) {
            const double scale = l_col[j * n + piv];
            if (scale == 0.0)
                continue;
            const double *restrict lj = l_col + j * n;
#pragma omp simd
            for (int64_t i = 0; i < n; i++)
                g[i] -= scale * lj[i];
        }
        const double dp = g[piv];
        if (dp <= tol)
            break;
        const double inv_s = 1.0 / sqrt(dp);
        double *restrict lk = l_col + r * n;
#pragma omp simd
        for (int64_t i = 0; i < n; i++) {
            const double v = g[i] * inv_s;
            lk[i] = v;
            const double dn = diag[i] - v * v;
            diag[i] = dn > 0.0 ? dn : 0.0;
        }
        diag[piv] = 0.0;
        r++;
    }
    for (int64_t i = 0; i < n; i++) {
        double *restrict dst = l_out + i * r;
        for (int64_t k = 0; k < r; k++)
            dst[k] = l_col[k * n + i];
    }
    gdft_arena_free(mk);
    return r;
}

static size_t df_ex_align64(size_t n) { return (n + 7u) & ~(size_t)7u; }

/* Cache-blocked transpose: ct (o, n) = c^T of c (n, o). */
static void df_ex_trans(int64_t n, int64_t o, int64_t tile, const double *restrict c, double *restrict ct) {
    for (int64_t i0 = 0; i0 < n; i0 += tile) {
        const int64_t i1 = i0 + tile < n ? i0 + tile : n;
        for (int64_t k0 = 0; k0 < o; k0 += tile) {
            const int64_t k1 = k0 + tile < o ? k0 + tile : o;
            for (int64_t i = i0; i < i1; i++) {
                const double *restrict ci = c + i * o;
                for (int64_t k = k0; k < k1; k++)
                    ct[k * n + i] = ci[k];
            }
        }
    }
}

/* Precompute per-block active AO rows of localized orbitals c (n x o) in transposed (kn, m) layout. */
static int df_ex_lplan_init(int64_t n, int64_t o, int64_t kblk, const double *c, df_ex_lplan *pl) {
    memset(pl, 0, sizeof(*pl));
    pl->kblk = kblk;
    if (o <= kblk)
        return 0;
    double lmax = 0.0;
    int64_t *perm = gdft_take((size_t)o * sizeof(int64_t));
    int64_t *peak_ao = gdft_take((size_t)o * sizeof(int64_t));
    double *peak_val = gdft_take_zeros((size_t)o * sizeof(double));
    if (!perm || !peak_ao || !peak_val)
        return 1;
    for (int64_t k = 0; k < o; k++) {
        perm[k] = k;
        peak_ao[k] = 0;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        const double *crow = c + mu * o;
        for (int64_t k = 0; k < o; k++) {
            const double av = fabs(crow[k]);
            if (av > lmax)
                lmax = av;
            if (av > peak_val[k]) {
                peak_val[k] = av;
                peak_ao[k] = mu;
            }
        }
    }
    if (lmax == 0.0)
        return 0;
    /* Cluster localized orbital columns by dominant AO index (K = sum_P (B_P C)(B_P C)^T is column-permutation invariant). */
    for (int64_t i = 1; i < o; i++) {
        const int64_t ki = perm[i];
        const int64_t pi = peak_ao[ki];
        int64_t j = i - 1;
        while (j >= 0 && peak_ao[perm[j]] > pi) {
            perm[j + 1] = perm[j];
            j--;
        }
        perm[j + 1] = ki;
    }
    const double cut = 1e-10 * lmax;
    const int64_t nblks = (o + kblk - 1) / kblk;
    int64_t *blk_m = gdft_take((size_t)nblks * sizeof(int64_t));
    int64_t *act_rows = gdft_take((size_t)(nblks * n) * sizeof(int64_t));
    double *lsub_t = gdft_take((size_t)(n * o) * sizeof(double));
    double *blk_max = gdft_take((size_t)nblks * sizeof(double));
    if (!blk_m || !act_rows || !lsub_t || !blk_max)
        return 1;
    int64_t total_act = 0;
    for (int64_t b = 0; b < nblks; b++) {
        const int64_t k0 = b * kblk;
        const int64_t kn = (o - k0 < kblk) ? (o - k0) : kblk;
        int64_t *ar = act_rows + b * n;
        int64_t m = 0;
        double bmx = 0.0;
        for (int64_t mu = 0; mu < n; mu++) {
            const double *crow = c + mu * o;
            double rmx = 0.0;
            for (int64_t j = 0; j < kn; j++) {
                const double av = fabs(crow[perm[k0 + j]]);
                if (av > rmx)
                    rmx = av;
            }
            if (rmx > bmx)
                bmx = rmx;
            if (rmx > cut)
                ar[m++] = mu;
        }
        blk_m[b] = m;
        blk_max[b] = bmx;
        total_act += m;
    }
    if (total_act * 4 >= nblks * n * 3)
        return 0;
    for (int64_t b = 0; b < nblks; b++) {
        const int64_t k0 = b * kblk;
        const int64_t kn = (o - k0 < kblk) ? (o - k0) : kblk;
        const int64_t m = blk_m[b];
        const int64_t *ar = act_rows + b * n;
        double *ldst = lsub_t + k0 * n;
        for (int64_t j = 0; j < kn; j++) {
            const int64_t col = perm[k0 + j];
            double *dst = ldst + j * m;
            for (int64_t r = 0; r < m; r++)
                dst[r] = c[ar[r] * o + col];
        }
    }
    pl->use_sparse = 1;
    pl->nblks = nblks;
    pl->blk_m = blk_m;
    pl->act_rows = act_rows;
    pl->lsub_t = lsub_t;
    pl->blk_max = blk_max;
    return 0;
}

/* Contract ct (o, n) with symmetric auxiliary slice bp (n, n) into compact active rows of fp. */
#include "../integrals/df_pk.h"

static void df_ex_pk_unpack_rowmax(const gdft_df_pk *restrict pk, int64_t p, double *restrict full,
    double *restrict rmax) {
    const int64_t n = pk->n, nsig = pk->nsig;
    const int32_t *restrict pi = pk->pair_i;
    const int32_t *restrict pj = pk->pair_j;
    const double *restrict src = pk->data + p * nsig;
    memset(rmax, 0, (size_t)n * sizeof(double));
    for (int64_t k = 0; k < nsig; k++) {
        const int64_t i = pi[k], j = pj[k];
        const double v = src[k];
        full[i * n + j] = v;
        full[j * n + i] = v;
        const double av = fabs(v);
        if (av > rmax[i]) rmax[i] = av;
        if (av > rmax[j]) rmax[j] = av;
    }
}

static int64_t df_ex_ct_times_one(const gdft_blas *blas, int64_t n, int64_t o,
    const double *bp, const double *rmax, const double *ct, const df_ex_lplan *pl,
    double *fp, double *bsub) {
    if (!pl->use_sparse) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, n, n, 1.0, ct, n, bp, n, 0.0, fp, n);
        return o;
    }
    int64_t nrows = 0;
    for (int64_t b = 0; b < pl->nblks; b++) {
        const int64_t k0 = b * pl->kblk;
        const int64_t kn = (o - k0 < pl->kblk) ? (o - k0) : pl->kblk;
        const int64_t m = pl->blk_m[b];
        if (m == 0)
            continue;
        const int64_t *ar = pl->act_rows + b * n;
        if (rmax) {
            double brm = 0.0;
            for (int64_t r = 0; r < m; r++) {
                const double rv = rmax[ar[r]];
                if (rv > brm) brm = rv;
            }
            if (brm * pl->blk_max[b] <= _DF_EX_SCR_TOL)
                continue;
        }
        const double *lsub = pl->lsub_t + k0 * n;
        for (int64_t r = 0; r < m; r++)
            memcpy(bsub + r * n, bp + ar[r] * n, (size_t)n * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, kn, n, m, 1.0, lsub, m, bsub, n, 0.0, fp + nrows * n, n);
        nrows += kn;
    }
    return nrows;
}

static const size_t _DF_EX_PANEL_ELEMS = 131072ULL;

/* Choose auxiliary slab size keeping the single zero-copy flat panel L2-resident and threads balanced. */
static int64_t df_ex_chunk(int64_t naux, int64_t n, int64_t o, int64_t chunk, int64_t tile, int nth) {
    int64_t eff = chunk > 0 ? chunk : tile;
    while (eff > 1 && ((size_t)n * (size_t)eff * (size_t)o > _DF_EX_PANEL_ELEMS
            || (nth > 1 && (naux + eff - 1) / eff < 4 * nth))) {
        eff >>= 1;
    }
    return eff;
}

/* Mirror lower triangle of symmetric matrix ex (n, n) to upper triangle in cache-blocked tiles. */
static void df_ex_mirror_upper(double *restrict ex, int64_t n, int64_t i0, int64_t tile) {
    const int64_t i1 = i0 + tile < n ? i0 + tile : n;
    for (int64_t j0 = 0; j0 <= i0; j0 += tile) {
        const int64_t j1 = j0 + tile < n ? j0 + tile : n;
        for (int64_t i = i0; i < i1; i++) {
            const int64_t jlim = j1 < i ? j1 : i;
            for (int64_t j = j0; j < jlim; j++)
                ex[j * n + i] = ex[i * n + j];
        }
    }
}

/* factors (naux, n, n), c (n, o), exchange (n, n) overwritten. */
int gdft_df_ex_f_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const gdft_df_store *store,
    const double *c, int64_t chunk, int nthreads, double *ex) {
    if (n <= 0 || o <= 0 || naux <= 0) {
        if (n > 0)
            memset(ex, 0, (size_t)(n * n) * sizeof(double));
        return 0;
    }
    GDFT_SPAN_FN("scf");
    const int is_pk = gdft_df_store_is_pk(store);
    if (is_pk && gdft_df_store_ensure(store) != 0)
        return 1;
    const double *facs = gdft_df_store_dense(store);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const gdft_mark fmark = gdft_arena_mark();
    double *l_loc = gdft_take((size_t)(o * n) * sizeof(double));
    const double *c_use = c;
    int64_t o_use = o;
    if (l_loc) {
        const int64_t r = df_ex_localize_chol(n, o, c, l_loc);
        if (r == 0) {
            memset(ex, 0, (size_t)(n * n) * sizeof(double));
            gdft_arena_free(fmark);
            if (blas->set_threads && saved > 0)
                blas->set_threads(saved);
            return 0;
        }
        if (r > 0) {
            c_use = l_loc;
            o_use = r;
        }
    }
    double *ct = gdft_take((size_t)(o_use * n) * sizeof(double));
    df_ex_lplan lplan;
    if (!ct || df_ex_lplan_init(n, o_use, _DF_EX_KBLK, c_use, &lplan)) {
        gdft_arena_free(fmark);
        if (blas->set_threads && saved > 0)
            blas->set_threads(saved);
        return 1;
    }
    if (!lplan.use_sparse)
        df_ex_trans(n, o_use, _DF_EX_TILE, c_use, ct);
    int failed = 0;
    const int64_t nn = n * n;
    const int64_t eff_chunk = df_ex_chunk(naux, n, o_use, chunk, _DF_EX_TILE, nth_f);
    double **part_ptrs = gdft_take_zeros((size_t)nth_f * sizeof(double *));
    int *has_arr = gdft_take_zeros((size_t)nth_f * sizeof(int));
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    if (!part_ptrs || !has_arr || !fail_pad) {
        gdft_arena_free(fmark);
        if (blas->set_threads && saved > 0)
            blas->set_threads(saved);
        return 1;
    }
    const gdft_df_pk *pk = is_pk ? gdft_df_store_pk_ptr(store) : NULL;
    const size_t part_n = df_ex_align64((size_t)nn);
    const size_t flat_n = df_ex_align64((size_t)(n * eff_chunk * o_use));
    const size_t bsub_n = lplan.use_sparse ? part_n : 0u;
    const size_t bfull_n = is_pk ? part_n : 0u;
    const size_t rmax_n = (is_pk && lplan.use_sparse) ? df_ex_align64((size_t)n) : 0u;
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        const int tid = gdft_tid();
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (tid == 0)
            nact = omp_get_num_threads();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        const size_t need = (tid == 0 ? 0u : part_n) + flat_n + bsub_n + bfull_n + rmax_n;
        double *wrk = gdft_take(need * sizeof(double));
        double *part = (tid == 0) ? ex : wrk;
        double *flat = wrk ? (wrk + (tid == 0 ? 0u : part_n)) : NULL;
        double *bsub = (wrk && lplan.use_sparse) ? (flat + flat_n) : NULL;
        double *bfull = (wrk && is_pk) ? (flat + flat_n + bsub_n) : NULL;
        double *rmax = (wrk && rmax_n) ? (flat + flat_n + bsub_n + bfull_n) : NULL;
        if (bfull)
            memset(bfull, 0, (size_t)nn * sizeof(double));
        part_ptrs[tid] = part;
        const int loc_fail = !wrk;
        int has_work = 0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            int64_t flat_rows = 0;
            for (int64_t p = 0; p < nb; p++) {
                const double *bp = is_pk ? bfull : (facs + (start + p) * nn);
                if (is_pk) {
                    if (pk && rmax)
                        df_ex_pk_unpack_rowmax(pk, start + p, bfull, rmax);
                    else
                        gdft_df_pk_unpack_nz(store, start + p, bfull);
                }
                flat_rows += df_ex_ct_times_one(blas, n, o_use, bp, rmax, ct, &lplan, flat + flat_rows * n, bsub);
            }
            if (flat_rows > 0) {
                blas->dsyrk(ROW_MAJOR, LOWER, TRANS, n, flat_rows, 1.0, flat, n, has_work ? 1.0 : 0.0, part, n);
                has_work = 1;
            }
        }
        if (tid == 0 && !has_work && !loc_fail)
            memset(ex, 0, (size_t)nn * sizeof(double));
        has_arr[tid] = has_work;
        fail_pad[tid * 16] = loc_fail;
#pragma omp barrier
        int any_fail = 0;
        for (int t = 0; t < nact; t++)
            any_fail |= fail_pad[t * 16];
        if (!any_fail) {
            if (nact > 1) {
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; i++) {
                    double *restrict row = ex + i * n;
                    for (int t = 1; t < nact; t++) {
                        if (!has_arr[t])
                            continue;
                        const double *restrict pt = part_ptrs[t] + i * n;
#pragma omp simd
                        for (int64_t j = 0; j <= i; j++)
                            row[j] += pt[j];
                    }
                }
            }
#pragma omp for schedule(static) nowait
            for (int64_t i0 = 0; i0 < n; i0 += _DF_EX_TILE)
                df_ex_mirror_upper(ex, n, i0, _DF_EX_TILE);
        }
        gdft_arena_free(tmark);
    }
    for (int t = 0; t < nact; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    return failed;
}

int gdft_df_ex_f(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const double *facs,
    const double *c, int64_t chunk, int nthreads, double *ex) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_df_ex_f_store(blas, naux, n, o, &s, c, chunk, nthreads, ex);
}

/* Fused two-spin DF exchange: unpacks each auxiliary slice once and fuses both spins into a single GEMM. */
int gdft_df_ex_pair_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o0, int64_t o1,
    const gdft_df_store *store, const double *c0, const double *c1, int64_t chunk, int nthreads,
    double *ex0, double *ex1) {
    if (n <= 0 || naux <= 0 || (o0 <= 0 && o1 <= 0)) {
        if (n > 0) {
            memset(ex0, 0, (size_t)(n * n) * sizeof(double));
            memset(ex1, 0, (size_t)(n * n) * sizeof(double));
        }
        return 0;
    }
    if (o1 <= 0) {
        memset(ex1, 0, (size_t)(n * n) * sizeof(double));
        return gdft_df_ex_f_store(blas, naux, n, o0, store, c0, chunk, nthreads, ex0);
    }
    if (o0 <= 0) {
        memset(ex0, 0, (size_t)(n * n) * sizeof(double));
        return gdft_df_ex_f_store(blas, naux, n, o1, store, c1, chunk, nthreads, ex1);
    }
    GDFT_SPAN_FN("scf");
    const int is_pk = gdft_df_store_is_pk(store);
    if (is_pk && gdft_df_store_ensure(store) != 0)
        return 1;
    const double *facs = gdft_df_store_dense(store);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    int failed = 0;
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const int64_t nn = n * n;
    const int64_t o01 = o0 + o1;
    const int64_t eff_chunk = df_ex_chunk(naux, n, o01, chunk, _DF_EX_TILE, nth_f);
    const gdft_mark fmark = gdft_arena_mark();
    double *l0_loc = gdft_take((size_t)(o0 * n) * sizeof(double));
    double *l1_loc = gdft_take((size_t)(o1 * n) * sizeof(double));
    const double *c0_use = c0, *c1_use = c1;
    int64_t o0_use = o0, o1_use = o1;
    if (l0_loc) {
        const int64_t r0 = df_ex_localize_chol(n, o0, c0, l0_loc);
        if (r0 > 0) { c0_use = l0_loc; o0_use = r0; }
    }
    if (l1_loc) {
        const int64_t r1 = df_ex_localize_chol(n, o1, c1, l1_loc);
        if (r1 > 0) { c1_use = l1_loc; o1_use = r1; }
    }
    const int64_t o01_use = o0_use + o1_use;
    double *c01_t = gdft_take((size_t)(o01_use * n) * sizeof(double));
    double **part0_ptrs = gdft_take_zeros((size_t)nth_f * sizeof(double *));
    double **part1_ptrs = gdft_take_zeros((size_t)nth_f * sizeof(double *));
    int *has_arr = gdft_take_zeros((size_t)nth_f * sizeof(int));
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    df_ex_lplan lplan0, lplan1;
    if (!c01_t || !part0_ptrs || !part1_ptrs || !has_arr || !fail_pad
        || df_ex_lplan_init(n, o0_use, _DF_EX_KBLK, c0_use, &lplan0)
        || df_ex_lplan_init(n, o1_use, _DF_EX_KBLK, c1_use, &lplan1)) {
        gdft_arena_free(fmark);
        if (blas->set_threads && saved > 0)
            blas->set_threads(saved);
        return 1;
    }
    double *c0_t = c01_t;
    double *c1_t = c01_t + o0_use * n;
    if (!lplan0.use_sparse)
        df_ex_trans(n, o0_use, _DF_EX_TILE, c0_use, c0_t);
    if (!lplan1.use_sparse)
        df_ex_trans(n, o1_use, _DF_EX_TILE, c1_use, c1_t);
    const int fuse_spins = (!lplan0.use_sparse && !lplan1.use_sparse);
    const gdft_df_pk *pk = is_pk ? gdft_df_store_pk_ptr(store) : NULL;
    const size_t part_n = df_ex_align64((size_t)nn);
    const size_t flat0_n = df_ex_align64((size_t)(n * eff_chunk * o0_use));
    const size_t flat1_n = df_ex_align64((size_t)(n * eff_chunk * o1_use));
    const size_t bsub_n = (!fuse_spins) ? part_n : 0u;
    const size_t bfull_n = is_pk ? part_n : 0u;
    const size_t rmax_n = (is_pk && !fuse_spins) ? df_ex_align64((size_t)n) : 0u;
    const size_t y01_n = fuse_spins ? df_ex_align64((size_t)(o01_use * n)) : 0u;
    int nact = 1;
#pragma omp parallel num_threads(nth_f)
    {
        const int tid = gdft_tid();
        GDFT_SPAN_WORK("scf");
#ifdef _OPENMP
        if (tid == 0)
            nact = omp_get_num_threads();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        const size_t need = (tid == 0 ? 0u : 2u * part_n) + flat0_n + flat1_n + bsub_n + bfull_n + rmax_n + y01_n;
        double *wrk = gdft_take(need * sizeof(double));
        double *part0 = (tid == 0) ? ex0 : wrk;
        double *part1 = (tid == 0) ? ex1 : (wrk ? wrk + part_n : NULL);
        double *flat0 = wrk ? (wrk + (tid == 0 ? 0u : 2u * part_n)) : NULL;
        double *flat1 = wrk ? (flat0 + flat0_n) : NULL;
        double *bsub = (wrk && bsub_n) ? (flat1 + flat1_n) : NULL;
        double *bfull = (wrk && is_pk) ? (flat1 + flat1_n + bsub_n) : NULL;
        double *rmax = (wrk && rmax_n) ? (flat1 + flat1_n + bsub_n + bfull_n) : NULL;
        double *y01 = (wrk && fuse_spins) ? (flat1 + flat1_n + bsub_n + bfull_n + rmax_n) : NULL;
        if (bfull)
            memset(bfull, 0, (size_t)nn * sizeof(double));
        part0_ptrs[tid] = part0;
        part1_ptrs[tid] = part1;
        const int loc_fail = !wrk;
        int has_work = 0;
        int has_work0 = 0, has_work1 = 0;
#pragma omp for schedule(dynamic, 1)
        for (int64_t start = 0; start < naux; start += eff_chunk) {
            if (loc_fail)
                continue;
            const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
            int64_t f0_rows = 0, f1_rows = 0;
            for (int64_t p = 0; p < nb; p++) {
                const double *bp = is_pk ? bfull : (facs + (start + p) * nn);
                if (is_pk) {
                    if (pk && rmax)
                        df_ex_pk_unpack_rowmax(pk, start + p, bfull, rmax);
                    else
                        gdft_df_pk_unpack_nz(store, start + p, bfull);
                }
                if (fuse_spins) {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o01_use, n, n, 1.0, c01_t, n, bp, n, 0.0, y01, n);
                    memcpy(flat0 + f0_rows * n, y01, (size_t)(o0_use * n) * sizeof(double));
                    memcpy(flat1 + f1_rows * n, y01 + o0_use * n, (size_t)(o1_use * n) * sizeof(double));
                    f0_rows += o0_use;
                    f1_rows += o1_use;
                } else {
                    f0_rows += df_ex_ct_times_one(blas, n, o0_use, bp, rmax, c0_t, &lplan0, flat0 + f0_rows * n, bsub);
                    f1_rows += df_ex_ct_times_one(blas, n, o1_use, bp, rmax, c1_t, &lplan1, flat1 + f1_rows * n, bsub);
                }
            }
            if (f0_rows > 0) {
                blas->dsyrk(ROW_MAJOR, LOWER, TRANS, n, f0_rows, 1.0, flat0, n, has_work0 ? 1.0 : 0.0, part0, n);
                has_work0 = 1;
            }
            if (f1_rows > 0) {
                blas->dsyrk(ROW_MAJOR, LOWER, TRANS, n, f1_rows, 1.0, flat1, n, has_work1 ? 1.0 : 0.0, part1, n);
                has_work1 = 1;
            }
            has_work = has_work0 | has_work1;
        }
        if (tid != 0 && !loc_fail) {
            if (!has_work0 && has_work) memset(part0, 0, (size_t)nn * sizeof(double));
            if (!has_work1 && has_work) memset(part1, 0, (size_t)nn * sizeof(double));
        }
        if (tid == 0 && !loc_fail) {
            if (!has_work0) memset(ex0, 0, (size_t)nn * sizeof(double));
            if (!has_work1) memset(ex1, 0, (size_t)nn * sizeof(double));
        }
        if (tid == 0 && !has_work && !loc_fail) {
            memset(ex0, 0, (size_t)nn * sizeof(double));
            memset(ex1, 0, (size_t)nn * sizeof(double));
        }
        has_arr[tid] = has_work;
        fail_pad[tid * 16] = loc_fail;
#pragma omp barrier
        int any_fail = 0;
        for (int t = 0; t < nact; t++)
            any_fail |= fail_pad[t * 16];
        if (!any_fail) {
            if (nact > 1) {
#pragma omp for schedule(static)
                for (int64_t i = 0; i < n; i++) {
                    double *restrict r0 = ex0 + i * n;
                    double *restrict r1 = ex1 + i * n;
                    for (int t = 1; t < nact; t++) {
                        if (!has_arr[t])
                            continue;
                        const double *restrict a0 = part0_ptrs[t] + i * n;
                        const double *restrict a1 = part1_ptrs[t] + i * n;
#pragma omp simd
                        for (int64_t j = 0; j <= i; j++) {
                            r0[j] += a0[j];
                            r1[j] += a1[j];
                        }
                    }
                }
            }
#pragma omp for schedule(static) nowait
            for (int64_t i0 = 0; i0 < n; i0 += _DF_EX_TILE) {
                df_ex_mirror_upper(ex0, n, i0, _DF_EX_TILE);
                df_ex_mirror_upper(ex1, n, i0, _DF_EX_TILE);
            }
        }
        gdft_arena_free(tmark);
    }
    for (int t = 0; t < nact; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (blas->set_threads && saved > 0)
        blas->set_threads(saved);
    return failed;
}

/* Occupied-orbital RI-K (Manzer et al., JCP 143, 024113, 2015):
 * Computes exact occupied-occupied and occupied-virtual exchange blocks in O(naux * n * o^2)
 * instead of O(naux * n^2 * o) dsyrk, then reconstructs the symmetric effective AO exchange:
 *   K_eff = Q (S L)^T + (S L) Q^T,  Q = (1/alpha) K_L - (1/(2 alpha^2)) (S L) (L^T K_L)
 * where L = sqrt(alpha) C_occ satisfies L^T S L = alpha I_o and K_L = K L. */
int gdft_df_ex_pair(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o0, int64_t o1, const double *facs,
    const double *c0, const double *c1, int64_t chunk, int nthreads, double *ex0, double *ex1) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_df_ex_pair_store(blas, naux, n, o0, o1, &s, c0, c1, chunk, nthreads, ex0, ex1);
}

int gdft_df_occ_rik_d_store(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const gdft_df_store *store,
    const double *c, const double *ovlp, double occ_scale, int64_t chunk, int nthreads, double *ex) {
    if (n <= 0 || o <= 0 || naux <= 0 || occ_scale <= 0.0) {
        if (n > 0)
            memset(ex, 0, (size_t)(n * n) * sizeof(double));
        return 0;
    }
    if (2 * o >= n)
        return gdft_df_ex_f_store(blas, naux, n, o, store, c, chunk, nthreads, ex);
    GDFT_SPAN_FN("scf");
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const int nth_f = nthreads > 1 ? nthreads : 1;
    const size_t no_sz = ((size_t)(n * o) + 7u) & ~(size_t)7u;
    double *parts = gdft_scr(3, (size_t)nth_f * no_sz * sizeof(double));
    if (!parts) {
        if (blas->set_threads && saved > 0)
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
    const int is_pk = gdft_df_store_is_pk(store);
    if (is_pk && gdft_df_store_ensure(store) != 0) {
        gdft_arena_free(fmark);
        if (blas->set_threads && saved > 0)
            blas->set_threads(saved);
        return 1;
    }
    const double *facs = gdft_df_store_dense(store);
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
            const gdft_mark tmk = gdft_arena_mark();
            double *flat = gdft_scr(0, (size_t)(n * eff_chunk * o) * sizeof(double));
            double *boo = gdft_scr(1, (size_t)(o * o) * sizeof(double));
            double *bfull = is_pk ? gdft_take_zeros((size_t)(n * n) * sizeof(double)) : NULL;
            double *mine = parts + (size_t)gdft_tid() * no_sz;
            memset(mine, 0, no_sz * sizeof(double));
            loc_fail = !flat || !boo || (is_pk && !bfull);
            int has_work = 0;
#pragma omp for schedule(dynamic, 1)
            for (int64_t start = 0; start < naux; start += eff_chunk) {
                if (loc_fail)
                    continue;
                const int64_t nb = naux - start < eff_chunk ? naux - start : eff_chunk;
                if (is_pk) {
                    for (int64_t p = 0; p < nb; p++) {
                        gdft_df_pk_unpack_nz(store, start + p, bfull);
                        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, bfull, n, c, o, 0.0, flat + p * n * o, o);
                    }
                } else {
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nb * n, o, n, 1.0, facs + start * n * n, n, c, o, 0.0, flat, o);
                }
                for (int64_t p = 0; p < nb; p++) {
                    const double *bp = flat + p * n * o;
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c, o, bp, o, 0.0, boo, o);
                    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, bp, o, boo, o, has_work ? 1.0 : 0.0, mine, o);
                    has_work = 1;
                }
            }
            gdft_arena_free(tmk);
            fail_pad[gdft_tid() * 16] = loc_fail;
        }
        for (int t = 0; t < nact; t++)
            failed |= fail_pad[t * 16];
    }
    if (blas->set_threads && saved > 0)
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

int gdft_df_occ_rik_d(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const double *facs,
    const double *c, const double *ovlp, double occ_scale, int64_t chunk, int nthreads, double *ex) {
    gdft_df_store s = { .kind = facs ? GDFT_DF_STORE_DENSE : GDFT_DF_STORE_NONE, .u.dense = (double *)facs };
    return gdft_df_occ_rik_d_store(blas, naux, n, o, &s, c, ovlp, occ_scale, chunk, nthreads, ex);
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
    if (blas->set_threads && saved > 0)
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
#define _SCF_GPU_NATIVE_MIN_FLOPS 16777216LL
#define _SCF_GPU_METAL_MIN_FLOPS 25000000000LL
enum {
    _SCF_GPU_NATIVE_MIN_DIM = 128,
    _SCF_GPU_METAL_MIN_DIM = 1024
};

static void scf_dgemm(const gdft_blas *blas, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    gdft_gpu_dev *gpu = gdft_gpu_default_dev();
    if (gpu && m > 0 && n > 0 && k > 0) {
        gdft_gpu_info gi;
        if (gdft_gpu_get_info(gpu, &gi) == GDFT_GPU_OK) {
            const int64_t work = m * n * k;
            const int use_gpu =
                ((gi.backend == GDFT_GPU_BACKEND_CUDA || gi.backend == GDFT_GPU_BACKEND_HIP) &&
                    m >= _SCF_GPU_NATIVE_MIN_DIM && n >= _SCF_GPU_NATIVE_MIN_DIM && k >= _SCF_GPU_NATIVE_MIN_DIM && work >= _SCF_GPU_NATIVE_MIN_FLOPS) ||
                (gi.backend == GDFT_GPU_BACKEND_METAL &&
                    m >= _SCF_GPU_METAL_MIN_DIM && n >= _SCF_GPU_METAL_MIN_DIM && k >= _SCF_GPU_METAL_MIN_DIM && work >= _SCF_GPU_METAL_MIN_FLOPS);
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
#pragma omp parallel num_threads(nth)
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
#pragma omp parallel num_threads(nth)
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

int gdft_scf_rdm2_rhf(int nao, const double *dm1, double *dm2, int nthreads) {
    GDFT_SPAN_FN("scf");
    if (nao < 0)
        return -1;
    if (nao == 0)
        return 0;
    if (!dm1 || !dm2)
        return -1;
    const size_t n = (size_t)nao;
    const size_t nn = n * n;
    const int nt = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2) num_threads(nt)
#else
    (void)nt;
#endif
    for (int i = 0; i < nao; i++) {
        for (int j = 0; j < nao; j++) {
            const double *di = dm1 + (size_t)i * n;
            const double *dj = dm1 + (size_t)j * n;
            const double dij = di[j];
            double *out_ij = dm2 + ((size_t)i * n + (size_t)j) * nn;
            for (int k = 0; k < nao; k++) {
                const double djk = dj[k];
                const double *dk = dm1 + (size_t)k * n;
                double *out_ijk = out_ij + (size_t)k * n;
                for (int l = 0; l < nao; l++) {
                    out_ijk[l] = dij * dk[l] - 0.5 * di[l] * djk;
                }
            }
        }
    }
    return 0;
}

int gdft_scf_rdm2_uhf(int nao, const double *dm1a, const double *dm1b,
    double *dm2aa, double *dm2ab, double *dm2bb, int nthreads) {
    GDFT_SPAN_FN("scf");
    if (nao < 0)
        return -1;
    if (nao == 0)
        return 0;
    if (!dm1a || !dm1b || !dm2aa || !dm2ab || !dm2bb)
        return -1;
    const size_t n = (size_t)nao;
    const size_t nn = n * n;
    const int nt = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) collapse(2) num_threads(nt)
#else
    (void)nt;
#endif
    for (int i = 0; i < nao; i++) {
        for (int j = 0; j < nao; j++) {
            const double *dai = dm1a + (size_t)i * n;
            const double *daj = dm1a + (size_t)j * n;
            const double *dbi = dm1b + (size_t)i * n;
            const double *dbj = dm1b + (size_t)j * n;
            const double daij = dai[j];
            const double dbij = dbi[j];
            const size_t off_ij = ((size_t)i * n + (size_t)j) * nn;
            double *oaa_ij = dm2aa + off_ij;
            double *oab_ij = dm2ab + off_ij;
            double *obb_ij = dm2bb + off_ij;
            for (int k = 0; k < nao; k++) {
                const double dajk = daj[k];
                const double dbjk = dbj[k];
                const double *dak = dm1a + (size_t)k * n;
                const double *dbk = dm1b + (size_t)k * n;
                const size_t off_k = (size_t)k * n;
                double *oaa = oaa_ij + off_k;
                double *oab = oab_ij + off_k;
                double *obb = obb_ij + off_k;
                for (int l = 0; l < nao; l++) {
                    oaa[l] = daij * dak[l] - dai[l] * dajk;
                    oab[l] = daij * dbk[l];
                    obb[l] = dbij * dbk[l] - dbi[l] * dbjk;
                }
            }
        }
    }
    return 0;
}

int gdft_scf_energy_elec(int nao, int unres, const double *dm_a, const double *dm_b,
    const double *h1e, const double *vhf_a, const double *vhf_b, double *e1_out, double *e2_out) {
    GDFT_SPAN_FN("scf");
    if (nao < 0 || !e1_out || !e2_out)
        return -1;
    if (nao == 0) {
        *e1_out = 0.0;
        *e2_out = 0.0;
        return 0;
    }
    if (!dm_a || !h1e)
        return -1;
    if (unres && !dm_b)
        return -1;
    if (unres && ((vhf_a != NULL) != (vhf_b != NULL)))
        return -1;
    const size_t n = (size_t)nao;
    double e1 = 0.0;
    double e2 = 0.0;
    if (!unres) {
        for (int i = 0; i < nao; i++) {
            const double *hi = h1e + (size_t)i * n;
            const double *vi = vhf_a ? (vhf_a + (size_t)i * n) : NULL;
            for (int j = 0; j < nao; j++) {
                const double dji = dm_a[(size_t)j * n + (size_t)i];
                e1 += hi[j] * dji;
                if (vi)
                    e2 += vi[j] * dji;
            }
        }
        e2 *= 0.5;
    } else {
        for (int i = 0; i < nao; i++) {
            const double *hi = h1e + (size_t)i * n;
            const double *vai = vhf_a ? (vhf_a + (size_t)i * n) : NULL;
            const double *vbi = vhf_b ? (vhf_b + (size_t)i * n) : NULL;
            for (int j = 0; j < nao; j++) {
                const size_t ji = (size_t)j * n + (size_t)i;
                const double daji = dm_a[ji];
                const double dbji = dm_b[ji];
                e1 += hi[j] * (daji + dbji);
                if (vai && vbi)
                    e2 += vai[j] * daji + vbi[j] * dbji;
            }
        }
        e2 *= 0.5;
    }
    *e1_out = e1;
    *e2_out = e2;
    return 0;
}

int gdft_scf_orb_grad(int nao, int nocc, int nvirt, const double *c_occ, const double *c_virt,
    const double *fock, const gdft_blas *bl, double *grad_out) {
    GDFT_SPAN_FN("scf");
    if (nao < 0 || nocc < 0 || nvirt < 0)
        return -1;
    if (nocc == 0 || nvirt == 0)
        return 0;
    if (nao == 0 || !c_occ || !c_virt || !fock || !bl || !bl->dgemm || !grad_out)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)nao * (size_t)nocc * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mark);
        return -1;
    }
    bl->dgemm(101, 111, 111, nao, nocc, nao, 1.0, fock, nao, c_occ, nocc, 0.0, tmp, nocc);
    bl->dgemm(101, 112, 111, nvirt, nocc, nao, 2.0, c_virt, nvirt, tmp, nocc, 0.0, grad_out, nocc);
    gdft_arena_free(mark);
    return 0;
}
