#include "../../include/gdft/gdft_la.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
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
#include "gdft_scratch.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Per-fitting-function MO projections and back-expansions for the density-fitted exchange gradient: parallel over the
 * fitting index with single-threaded GEMMs and no intermediate transposes. */

/* out[P] = C^T B_P C, factors (naux, n, n), C (n, o), out (naux, o, o). */
int gdft_proj_occ(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const double *facs,
    const double *c, int nthreads, double *out) {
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
        double *half = gdft_scr(0, (size_t)(n * o) * sizeof(double));
        loc_fail = !half;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            if (loc_fail)
                continue;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, facs + p * n * n, n, c, o, 0.0, half, o);
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c, o, half, o, 0.0, out + p * o * o, o);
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
int gdft_expand_occ(const gdft_blas *blas, int64_t naux, int64_t n, int64_t o, const double *d, const double *c,
    double scl, int nthreads, double *wts) {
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
        double *half = gdft_scr(1, (size_t)(n * o) * sizeof(double));
        loc_fail = !half;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < naux; q++) {
            if (loc_fail)
                continue;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, c, o, d + q * o * o, o, 0.0, half, o);
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, scl, half, o, c, o, 1.0, wts + q * n * n, n);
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
    const double *occ, const double *virt, const double *ovlp, const double *fock,
    double *ovlp_oo, double *ovlp_ov, double *fock_oo, double *fock_ov) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("n", n);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("geom");
        const gdft_mark mark = gdft_arena_mark();
        double *half = gdft_take((size_t)(o * n) * sizeof(double));
#pragma omp for schedule(static)
        for (int64_t p = 0; p < npert; p++) {
            const double *sp = ovlp + p * n * n;
            const double *fp = fock + p * n * n;
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, occ, o, sp, n, 0.0, half, n);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, n, 1.0, half, n, occ, o, 0.0, ovlp_oo + p * o * o, o);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0, half, n, virt, v, 0.0, ovlp_ov + p * o * v, v);
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, occ, o, fp, n, 0.0, half, n);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, o, n, 1.0, half, n, occ, o, 0.0, fock_oo + p * o * o, o);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0, half, n, virt, v, 0.0, fock_ov + p * o * v, v);
        }
        gdft_arena_free(mark);
    }
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Block-Krylov orthonormalization and residual updates in double precision using BLAS, LAPACK, and gdft_arena. */

/* Project candidates (m, dim) orthogonal to basis (k, dim) twice, then orthonormalize via Gram eigendecomposition.
 * Writes up to m orthonormal rows into out (m, dim) and sets *out_count. candidates may be modified in place. */
int gdft_krylov_orth(const gdft_blas *blas, int64_t m, int64_t k, int64_t dim, double dir_flr, double rank_flr,
    double *cands, const double *basis, double *out, int64_t *out_cnt) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("dim", dim);
    *out_cnt = 0;
    if (m <= 0 || dim <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *ovlp = k > 0 ? gdft_take((size_t)(m * k) * sizeof(double)) : NULL;
    double *gram = gdft_take((size_t)(m * m) * sizeof(double));
    double *evals = gdft_take((size_t)m * sizeof(double));
    double *scl = gdft_take((size_t)(m * m) * sizeof(double));

    if (k > 0) {
        for (int round = 0; round < 2; round++) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, k, dim, 1.0, cands, dim, basis, dim, 0.0, ovlp, k);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, dim, k, -1.0, ovlp, k, basis, dim, 1.0, cands,
                dim);
        }
    }
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, m, dim, 1.0, cands, dim, 0.0, gram, m);
    if (gdft_eigh(blas, m, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    const double top = evals[m - 1] > 0.0 ? evals[m - 1] : 0.0;
    const double d2 = dir_flr * dir_flr;
    const double r_cut = rank_flr * top;
    const double cut = d2 > r_cut ? d2 : r_cut;
    int64_t keep = 0;
    for (int64_t i = 0; i < m; i++) {
        if (evals[i] > cut) {
            const double inv = 1.0 / sqrt(evals[i]);
            for (int64_t j = 0; j < m; j++)
                scl[keep * m + j] = gram[i * m + j] * inv;
            keep++;
        }
    }
    if (keep == 0) {
        gdft_arena_free(mark);
        return 0;
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, m, 1.0, scl, m, cands, dim, 0.0, out, dim);
    if (k > 0) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, keep, k, dim, 1.0, out, dim, basis, dim, 0.0, ovlp, k);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, keep, dim, k, -1.0, ovlp, k, basis, dim, 1.0, out, dim);
    }
    /* Second Gram orthonormalization replaces an O(dim * keep^2) QR factorization. */
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, keep, dim, 1.0, out, dim, 0.0, gram, keep);
    if (gdft_eigh(blas, keep, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    int64_t final_keep = 0;
    const double f_top = evals[keep - 1] > 0.0 ? evals[keep - 1] : 0.0;
    const double f_cut = 1.0e-12 * f_top;
    for (int64_t i = 0; i < keep; i++) {
        if (evals[i] > f_cut) {
            const double inv = 1.0 / sqrt(evals[i]);
            for (int64_t j = 0; j < keep; j++)
                scl[final_keep * keep + j] = gram[i * keep + j] * inv;
            final_keep++;
        }
    }
    if (final_keep > 0) {
        double *tmp = gdft_take((size_t)(final_keep * dim) * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, final_keep, dim, keep, 1.0, scl, keep, out, dim, 0.0, tmp,
            dim);
        memcpy(out, tmp, (size_t)(final_keep * dim) * sizeof(double));
    }
    *out_cnt = final_keep;
    gdft_arena_free(mark);
    return 0;
}

/* Compute residual = projected - coefficients^T @ product and weighted Euclidean row norms.
 * projected: (count, dim); coefficients: (size, count); product: (size, dim); weight: (dim,) or NULL. */
int gdft_krylov_res(const gdft_blas *blas, int64_t cnt, int64_t size, int64_t dim, int nthreads,
    const double *proj, const double *coeff, const double *prod, const double *wt,
    double *res, double *norms) {
    GDFT_SPAN_FN("geom");
    GDFT_SPAN_N("dim", dim);
    memcpy(res, proj, (size_t)(cnt * dim) * sizeof(double));
    if (size > 0) {
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, cnt, dim, size, -1.0, coeff, cnt, prod, dim, 1.0,
            res, dim);
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("geom");
#pragma omp for schedule(static) nowait
        for (int64_t c = 0; c < cnt; c++) {
            const double *restrict row = res + c * dim;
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
            norms[c] = (double)sqrt(sum);
        }
    }
    return 0;
}

/* Unified matrix-free Krylov solvers: block-Davidson, block-PCG, and block-Krylov/GMRES. */

static double vec_norm2(const double *restrict x, int64_t n) {
    double s = 0.0;
#pragma omp simd reduction(+ : s)
    for (int64_t i = 0; i < n; i++)
        s += x[i] * x[i];
    return s;
}

static double vec_max_abs(const double *restrict x, int64_t n) {
    double m = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double a = fabs(x[i]);
        if (a > m)
            m = a;
    }
    return m;
}

static int64_t dav_seed_diag(int64_t dim, const double *diag, int64_t ntrack, double *basis) {
    const gdft_mark am = gdft_arena_mark();
    int8_t *used = gdft_take_zeros((size_t)dim);
    int64_t cnt = 0;
    while (cnt < ntrack) {
        int64_t best = -1;
        for (int64_t k = 0; k < dim; k++) {
            if (!used[k] && (best < 0 || diag[k] < diag[best]))
                best = k;
        }
        if (best < 0)
            break;
        used[best] = 1;
        memset(basis + cnt * dim, 0, (size_t)dim * sizeof(double));
        basis[cnt * dim + best] = 1.0;
        cnt++;
    }
    gdft_arena_free(am);
    return cnt;
}

static int dav_project_and_diag(const gdft_blas *blas, int64_t size, int64_t fresh, int64_t cap,
    int64_t dim, const double *basis, const double *prods, double *hmat, double *hblk,
    double *hwork, double *ritz_vals) {
    const int64_t nnew = size - fresh;
    if (nnew > 0) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, size, nnew, dim, 1.0, basis, dim,
            prods + fresh * dim, dim, 0.0, hblk, nnew);
        for (int64_t i = 0; i < size; i++) {
            for (int64_t j = 0; j < nnew; j++) {
                const int64_t col = fresh + j;
                const double val = hblk[i * nnew + j];
                hmat[i * cap + col] = val;
                if (i < fresh)
                    hmat[col * cap + i] = val;
            }
        }
        for (int64_t i = fresh; i < size; i++) {
            for (int64_t j = fresh; j < i; j++) {
                const double s = 0.5 * (hmat[i * cap + j] + hmat[j * cap + i]);
                hmat[i * cap + j] = s;
                hmat[j * cap + i] = s;
            }
        }
    }
    for (int64_t i = 0; i < size; i++)
        memcpy(hwork + i * size, hmat + i * cap, (size_t)size * sizeof(double));
    return gdft_eigh(blas, size, hwork, ritz_vals);
}

static void dav_build_residuals(int64_t ntrack, int64_t dim, int use_max_norm, int nthreads,
    const double *ritz_vals, const double *ritz_x, const double *ritz_ax,
    double *resid, double *deltas, double *l2_norms) {
    const int nth = nthreads > 1 ? nthreads : 1;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && ntrack > 1 && dim > 1024)
    for (int64_t s = 0; s < ntrack; s++) {
        const double ev = ritz_vals[s];
        const double *restrict xs = ritz_x + s * dim;
        const double *restrict axs = ritz_ax + s * dim;
        double *restrict rs = resid + s * dim;
        double sq = 0.0;
        double mx = 0.0;
        for (int64_t j = 0; j < dim; j++) {
            const double r = axs[j] - ev * xs[j];
            rs[j] = r;
            sq += r * r;
            const double a = fabs(r);
            if (a > mx)
                mx = a;
        }
        const double l2 = sqrt(sq);
        l2_norms[s] = l2;
        deltas[s] = use_max_norm ? mx : l2;
    }
}

static int64_t dav_precond_corr(int64_t ntrack, int64_t dim, double precond_flr, int nthreads,
    const double *diag, const double *ritz_vals, const int8_t *pending, const double *resid,
    double *corr) {
    int64_t ncorr = 0;
    const int nth = nthreads > 1 ? nthreads : 1;
    for (int64_t s = 0; s < ntrack; s++) {
        if (!pending[s])
            continue;
        const double ev = ritz_vals[s];
        const double *restrict rs = resid + s * dim;
        double *restrict cs = corr + ncorr * dim;
        double sq = 0.0;
#pragma omp parallel for num_threads(nth) schedule(static) reduction(+ : sq) if (nth > 1 && dim > 4096)
        for (int64_t j = 0; j < dim; j++) {
            const double sh = diag[j] - ev;
            const double denom = fabs(sh) > precond_flr ? sh : copysign(precond_flr, sh);
            const double v = -rs[j] / denom;
            cs[j] = v;
            sq += v * v;
        }
        if (sq > 0.0) {
            const double inv = 1.0 / sqrt(sq);
#pragma omp simd
            for (int64_t j = 0; j < dim; j++)
                cs[j] *= inv;
            ncorr++;
        }
    }
    return ncorr;
}

int gdft_krylov_davidson(const gdft_blas *blas, int64_t dim, gdft_matvec_fn matvec, void *ctx,
    const double *diag, const double *init_vecs, int64_t ninit, const gdft_dav_cfg *cfg,
    double *evals_out, double *evecs_out, int *iters_out, int *nconv_out) {
    if (!blas || !matvec || !diag || !cfg || !evals_out)
        return -1;
    if (dim <= 0)
        return 0;
    if (cfg->nroots <= 0 || cfg->ntrack < cfg->nroots || cfg->maxsub <= 0 || cfg->maxit <= 0
        || cfg->tol <= 0.0 || cfg->precond_flr <= 0.0 || cfg->orth_tol <= 0.0)
        return -1;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("dim", dim);

    const int64_t ns = cfg->nroots < dim ? cfg->nroots : dim;
    int64_t nt = cfg->ntrack < dim ? cfg->ntrack : dim;
    int64_t cap = cfg->maxsub < dim ? cfg->maxsub : dim;
    if (cap < nt)
        cap = nt;
    if (cap > dim)
        cap = dim;

    const gdft_mark am = gdft_arena_mark();
    double *basis = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *prods = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *hmat = gdft_take_zeros((size_t)(cap * cap) * sizeof(double));
    double *hblk = gdft_take((size_t)(cap * cap) * sizeof(double));
    double *hwork = gdft_take((size_t)(cap * cap) * sizeof(double));
    double *ritz_vals = gdft_take((size_t)cap * sizeof(double));
    double *ritz_x = gdft_take((size_t)(nt * dim) * sizeof(double));
    double *ritz_ax = gdft_take((size_t)(nt * dim) * sizeof(double));
    double *resid = gdft_take((size_t)(nt * dim) * sizeof(double));
    double *corr = gdft_take((size_t)(nt * dim) * sizeof(double));
    double *work = gdft_take((size_t)(nt * dim) * sizeof(double));
    double *deltas = gdft_take((size_t)nt * sizeof(double));
    double *l2_norms = gdft_take((size_t)nt * sizeof(double));
    int8_t *pending = gdft_take((size_t)nt);

    int64_t size = 0;
    if (init_vecs && ninit > 0) {
        const int64_t m0 = ninit < cap ? ninit : cap;
        double *seed_tmp = gdft_take((size_t)(m0 * dim) * sizeof(double));
        memcpy(seed_tmp, init_vecs, (size_t)(m0 * dim) * sizeof(double));
        if (gdft_krylov_orth(blas, m0, 0, dim, cfg->orth_tol, 1e-14, seed_tmp, NULL, basis, &size)) {
            gdft_arena_free(am);
            return -1;
        }
    } else {
        size = dav_seed_diag(dim, diag, nt, basis);
    }
    if (size <= 0) {
        gdft_arena_free(am);
        return -1;
    }
    if (nt > size && size < cap)
        nt = size;

    int status = 0;
    int iters = 0;
    int open = (int)ns;
    int64_t fresh = 0;
    const double rank_flr = cfg->orth_tol * cfg->orth_tol > 1e-14 ? cfg->orth_tol * cfg->orth_tol : 1e-14;

    for (int it = 0; it < cfg->maxit; it++) {
        iters = it + 1;
        const int64_t nnew = size - fresh;
        if (nnew > 0) {
            status = matvec(ctx, nnew, basis + fresh * dim, prods + fresh * dim);
            if (status)
                break;
        }
        status = dav_project_and_diag(blas, size, fresh, cap, dim, basis, prods, hmat, hblk, hwork, ritz_vals);
        fresh = size;
        if (status)
            break;

        const int64_t ncur = nt < size ? nt : size;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncur, dim, size, 1.0, hwork, size, basis, dim, 0.0, ritz_x, dim);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ncur, dim, size, 1.0, hwork, size, prods, dim, 0.0, ritz_ax, dim);
        dav_build_residuals(ncur, dim, cfg->use_max_norm, cfg->nthreads, ritz_vals, ritz_x, ritz_ax,
            resid, deltas, l2_norms);

        open = 0;
        const int64_t nreq = ns < ncur ? ns : ncur;
        for (int64_t s = 0; s < nreq; s++) {
            pending[s] = deltas[s] > cfg->tol;
            open += pending[s];
        }
        int probe = 0;
        for (int64_t s = nreq; s < ncur; s++) {
            pending[s] = cfg->probe_tol > 0.0 && deltas[s] > cfg->probe_tol
                && (ritz_vals[s] - l2_norms[s] < ritz_vals[nreq - 1]);
            probe += pending[s];
        }
        const int done = (!open && !probe) || size >= dim;
        if (cfg->on_iter)
            cfg->on_iter(cfg->on_iter_ctx, it + 1, size, nnew, cap, ritz_vals, deltas, done);
        if (done)
            break;

        const int64_t ncorr = dav_precond_corr(ncur, dim, cfg->precond_flr, cfg->nthreads,
            diag, ritz_vals, pending, resid, corr);
        if (!ncorr)
            break;

        if (size + ncorr > cap && cap < dim) {
            /* Thick restart on orthonormal Ritz vectors; their products and diagonal H follow with zero matvecs. */
            memcpy(basis, ritz_x, (size_t)(ncur * dim) * sizeof(double));
            memcpy(prods, ritz_ax, (size_t)(ncur * dim) * sizeof(double));
            memset(hmat, 0, (size_t)(cap * cap) * sizeof(double));
            for (int64_t s = 0; s < ncur; s++)
                hmat[s * cap + s] = ritz_vals[s];
            size = fresh = ncur;
        }

        int64_t nadd = 0;
        status = gdft_krylov_orth(blas, ncorr, size, dim, cfg->orth_tol, rank_flr, corr, basis, work, &nadd);
        if (status)
            break;
        if (nadd > cap - size)
            nadd = cap - size;
        if (!nadd)
            break;
        memcpy(basis + size * dim, work, (size_t)(nadd * dim) * sizeof(double));
        size += nadd;
    }

    if (!status) {
        const int64_t nout = ns < size ? ns : size;
        memcpy(evals_out, ritz_vals, (size_t)nout * sizeof(double));
        if (evecs_out)
            memcpy(evecs_out, ritz_x, (size_t)(nout * dim) * sizeof(double));
    }
    if (iters_out)
        *iters_out = iters;
    if (nconv_out)
        *nconv_out = (int)ns - open;
    gdft_arena_free(am);
    return status;
}

int gdft_krylov_bpcg(const gdft_blas *blas, int64_t dim, int64_t nrhs,
    gdft_matvec_fn matvec, void *ctx, const double *precond, const double *rhs,
    const gdft_bpcg_cfg *cfg, double *sol_out, int *iters_out) {
    (void)blas;
    if (!matvec || !rhs || !cfg || !sol_out)
        return -1;
    if (dim <= 0 || nrhs <= 0)
        return 0;
    if (cfg->maxit <= 0 || cfg->tol <= 0.0 || cfg->denom_flr <= 0.0)
        return -1;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("dim", dim);

    const gdft_mark am = gdft_arena_mark();
    double *resid = gdft_take((size_t)(nrhs * dim) * sizeof(double));
    double *dirn = gdft_take((size_t)(nrhs * dim) * sizeof(double));
    double *mdir = gdft_take((size_t)(nrhs * dim) * sizeof(double));
    double *gamma = gdft_take((size_t)nrhs * sizeof(double));

    memset(sol_out, 0, (size_t)(nrhs * dim) * sizeof(double));
    double rhs_norm = 0.0;
    for (int64_t b = 0; b < nrhs; b++) {
        const double *restrict rb = rhs + b * dim;
        double *restrict resb = resid + b * dim;
        double *restrict db = dirn + b * dim;
        double g0 = 0.0;
        double bnorm = cfg->use_max_norm ? vec_max_abs(rb, dim) : sqrt(vec_norm2(rb, dim));
        if (bnorm > rhs_norm)
            rhs_norm = bnorm;
        if (precond) {
#pragma omp simd reduction(+ : g0)
            for (int64_t k = 0; k < dim; k++) {
                const double r0 = rb[k];
                const double d0 = r0 * precond[k];
                resb[k] = r0;
                db[k] = d0;
                g0 += r0 * d0;
            }
        } else {
#pragma omp simd reduction(+ : g0)
            for (int64_t k = 0; k < dim; k++) {
                const double r0 = rb[k];
                resb[k] = r0;
                db[k] = r0;
                g0 += r0 * r0;
            }
        }
        gamma[b] = g0;
    }

    const double thr = cfg->rel_tol ? cfg->tol * (1.0 + rhs_norm) : cfg->tol;
    int status = 0;
    int iters = 0;
    for (int it = 0; it < cfg->maxit; it++) {
        double rerr = 0.0;
        for (int64_t b = 0; b < nrhs; b++) {
            const double e = cfg->use_max_norm ? vec_max_abs(resid + b * dim, dim)
                                               : sqrt(vec_norm2(resid + b * dim, dim));
            if (e > rerr)
                rerr = e;
        }
        if (rerr <= thr)
            break;
        iters = it + 1;
        status = matvec(ctx, nrhs, dirn, mdir);
        if (status)
            break;
        for (int64_t b = 0; b < nrhs; b++) {
            double *restrict sol = sol_out + b * dim;
            double *restrict res = resid + b * dim;
            double *restrict dir = dirn + b * dim;
            const double *restrict md = mdir + b * dim;
            double denom = 0.0;
#pragma omp simd reduction(+ : denom)
            for (int64_t k = 0; k < dim; k++)
                denom += dir[k] * md[k];
            const double safe_denom = fabs(denom) > cfg->denom_flr ? denom : cfg->denom_flr;
            const double alpha = gamma[b] / safe_denom;
            double gnext = 0.0;
            if (precond) {
#pragma omp simd reduction(+ : gnext)
                for (int64_t k = 0; k < dim; k++) {
                    sol[k] += alpha * dir[k];
                    const double r = res[k] - alpha * md[k];
                    res[k] = r;
                    gnext += r * (r * precond[k]);
                }
            } else {
#pragma omp simd reduction(+ : gnext)
                for (int64_t k = 0; k < dim; k++) {
                    sol[k] += alpha * dir[k];
                    const double r = res[k] - alpha * md[k];
                    res[k] = r;
                    gnext += r * r;
                }
            }
            const double safe_g = fabs(gamma[b]) > cfg->denom_flr ? gamma[b] : cfg->denom_flr;
            const double beta = gnext / safe_g;
            if (precond) {
#pragma omp simd
                for (int64_t k = 0; k < dim; k++)
                    dir[k] = res[k] * precond[k] + beta * dir[k];
            } else {
#pragma omp simd
                for (int64_t k = 0; k < dim; k++)
                    dir[k] = res[k] + beta * dir[k];
            }
            gamma[b] = gnext;
        }
    }
    if (iters_out)
        *iters_out = iters;
    gdft_arena_free(am);
    return status;
}

static int lin_solve_sub(const gdft_blas *blas, int64_t size, int64_t cap, int64_t nrhs, int64_t dim,
    int symmetric, const double *red, const double *proj, const double *basis, const double *prod,
    double *lu, double *coeff, double *left) {
    for (int64_t i = 0; i < size; i++)
        memcpy(lu + i * size, red + i * cap, (size_t)size * sizeof(double));
    const double *test_basis = symmetric ? basis : prod;
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nrhs, size, dim, 1.0, proj, dim, test_basis, dim, 0.0, coeff, size);
    const int rc = gdft_solve(blas, size, nrhs, lu, coeff);
    if (rc)
        return rc;
    memcpy(left, proj, (size_t)(nrhs * dim) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nrhs, dim, size, -1.0, coeff, size, prod, dim, 1.0, left, dim);
    return 0;
}

int gdft_krylov_lin(const gdft_blas *blas, int64_t dim, int64_t nrhs,
    gdft_matvec_fn matvec, void *ctx, const double *diag, const double *rhs,
    const gdft_krylov_lin_cfg *cfg, gdft_krylov_recycle *rec,
    double *sol_out, double *res_out, int *iters_out) {
    if (!blas || !matvec || !rhs || !cfg || !sol_out)
        return -1;
    if (dim <= 0 || nrhs <= 0)
        return 0;
    if (cfg->maxit <= 0 || cfg->maxsub <= 0 || cfg->tol <= 0.0 || cfg->res_slop < 1.0
        || cfg->diag_flr <= 0.0 || cfg->dir_flr <= 0.0 || cfg->rank_flr <= 0.0)
        return -1;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("dim", dim);

    int64_t cap = cfg->maxsub;
    if (cap > dim)
        cap = dim;
    if (cap < 1)
        cap = 1;

    const gdft_mark am = gdft_arena_mark();
    double *scl = gdft_take((size_t)(dim + 1) * sizeof(double));
    double *rhs_scl = gdft_take((size_t)(nrhs + 1) * sizeof(double));
    double *proj = gdft_take((size_t)(nrhs * dim + 1) * sizeof(double));
    double *left = gdft_take((size_t)(nrhs * dim + 1) * sizeof(double));
    double *cand = gdft_take((size_t)(nrhs * dim + 1) * sizeof(double));
    double *dirs = gdft_take((size_t)(nrhs * dim + 1) * sizeof(double));
    double *basis = gdft_take((size_t)(cap * dim + 1) * sizeof(double));
    double *prod = gdft_take((size_t)(cap * dim + 1) * sizeof(double));
    double *red = gdft_take((size_t)(cap * cap + 1) * sizeof(double));
    double *lu = gdft_take((size_t)(cap * cap + 1) * sizeof(double));
    double *red_blk = gdft_take((size_t)(cap * nrhs + 1) * sizeof(double));
    double *coeff = gdft_take((size_t)(nrhs * cap + 1) * sizeof(double));

    for (int64_t e = 0; e < dim; e++) {
        if (diag) {
            const double g = fabs(diag[e]);
            scl[e] = sqrt(g > cfg->diag_flr ? g : cfg->diag_flr);
        } else {
            scl[e] = 1.0;
        }
    }
    for (int64_t k = 0; k < nrhs; k++) {
        const double *restrict rk = rhs + k * dim;
        double *restrict pk = proj + k * dim;
#pragma omp simd
        for (int64_t e = 0; e < dim; e++)
            pk[e] = rk[e] / scl[e];
        rhs_scl[k] = 1.0 + sqrt(vec_norm2(pk, dim));
    }
    memcpy(left, proj, (size_t)(nrhs * dim) * sizeof(double));
    memset(sol_out, 0, (size_t)(nrhs * dim) * sizeof(double));

    int64_t size = 0;
    if (rec && rec->size > 0 && rec->size < cap && rec->basis && rec->prod && rec->red) {
        size = rec->size;
        memcpy(basis, rec->basis, (size_t)(size * dim) * sizeof(double));
        memcpy(prod, rec->prod, (size_t)(size * dim) * sizeof(double));
        for (int64_t i = 0; i < size; i++)
            memcpy(red + i * cap, rec->red + i * size, (size_t)size * sizeof(double));
        if (lin_solve_sub(blas, size, cap, nrhs, dim, cfg->symmetric, red, proj, basis, prod, lu, coeff, left))
            size = 0;
    }

    int status = 0;
    int iters = 0;
    int stag = 0, nref = 0;
    double best_res = 1e30;

    for (int it = 0; it < cfg->maxit && !status; it++) {
        iters = it + 1;
        int64_t nact = 0;
        double max_rel = 0.0;
        for (int64_t k = 0; k < nrhs; k++) {
            const double rk = sqrt(vec_norm2(left + k * dim, dim));
            const double rel = rk / rhs_scl[k];
            if (rel > max_rel)
                max_rel = rel;
            const double tol_k = cfg->tol * rhs_scl[k];
            if (rk <= tol_k)
                continue;
            const double inv_tol = 1.0 / tol_k;
            const double *restrict lk = left + k * dim;
            double *restrict ck = cand + nact * dim;
#pragma omp simd
            for (int64_t e = 0; e < dim; e++)
                ck[e] = lk[e] * inv_tol;
            nact++;
        }
        if (cfg->on_iter)
            cfg->on_iter(cfg->on_iter_ctx, it + 1, max_rel, cfg->tol, (int)(nrhs - nact), (int)nrhs);
        if (!nact)
            break;
        if (max_rel < best_res * 0.99) {
            best_res = max_rel;
            stag = 0;
        } else if (max_rel <= cfg->res_slop * cfg->tol && ++stag >= 3) {
            break;
        }

        int64_t got = 0;
        status = gdft_krylov_orth(blas, nact, size, dim, cfg->dir_flr, cfg->rank_flr, cand, basis, dirs, &got);
        if (status)
            break;
        if (!got) {
            if (size > 0 && nref < 2) {
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nrhs, dim, size, 1.0, coeff, size, basis, dim, 1.0,
                    sol_out, dim);
                for (int64_t k = 0; k < nrhs; k++)
                    for (int64_t e = 0; e < dim; e++)
                        cand[k * dim + e] = sol_out[k * dim + e] / scl[e];
                status = matvec(ctx, nrhs, cand, left);
                if (!status) {
                    for (int64_t k = 0; k < nrhs; k++)
                        for (int64_t e = 0; e < dim; e++)
                            left[k * dim + e] = (rhs[k * dim + e] - left[k * dim + e]) / scl[e];
                    memcpy(proj, left, (size_t)(nrhs * dim) * sizeof(double));
                }
                size = 0;
                nref++;
                continue;
            }
            break;
        }
        if (size + got > cap) {
            if (!size) {
                got = cap;
            } else {
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nrhs, dim, size, 1.0, coeff, size, basis, dim, 1.0,
                    sol_out, dim);
                memcpy(proj, left, (size_t)(nrhs * dim) * sizeof(double));
                const int64_t keep = (cap >= 4 * nrhs) ? (cap / 4) : 0;
                if (keep > 0 && keep < size && keep + got <= cap) {
                    const int64_t drop = size - keep;
                    memmove(basis, basis + drop * dim, (size_t)(keep * dim) * sizeof(double));
                    memmove(prod, prod + drop * dim, (size_t)(keep * dim) * sizeof(double));
                    for (int64_t i = 0; i < keep; i++)
                        memmove(red + i * cap, red + (drop + i) * cap + drop, (size_t)keep * sizeof(double));
                    size = keep;
                } else {
                    size = 0;
                }
                continue;
            }
        }
        for (int64_t k = 0; k < got; k++) {
            const double *restrict dk = dirs + k * dim;
            double *restrict bk = basis + (size + k) * dim;
            double *restrict ck = cand + k * dim;
#pragma omp simd
            for (int64_t e = 0; e < dim; e++) {
                bk[e] = dk[e];
                ck[e] = dk[e] / scl[e];
            }
        }
        status = matvec(ctx, got, cand, prod + size * dim);
        if (status)
            break;
        for (int64_t k = 0; k < got; k++) {
            double *restrict pk = prod + (size + k) * dim;
#pragma omp simd
            for (int64_t e = 0; e < dim; e++)
                pk[e] /= scl[e];
        }
        const int64_t total = size + got;
        const double *test_basis = cfg->symmetric ? basis : prod;
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, total, got, dim, 1.0, test_basis, dim,
            prod + size * dim, dim, 0.0, red_blk, got);
        for (int64_t i = 0; i < total; i++) {
            for (int64_t j = 0; j < got; j++) {
                const double s = red_blk[i * got + j];
                red[i * cap + (size + j)] = s;
                if (i < size)
                    red[(size + j) * cap + i] = s;
            }
        }
        size = total;
        status = lin_solve_sub(blas, size, cap, nrhs, dim, cfg->symmetric, red, proj, basis, prod, lu, coeff, left);
    }

    if (!status) {
        if (size)
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nrhs, dim, size, 1.0, coeff, size, basis, dim, 1.0,
                sol_out, dim);
        for (int64_t k = 0; k < nrhs; k++) {
            if (sqrt(vec_norm2(left + k * dim, dim)) > cfg->res_slop * cfg->tol * rhs_scl[k])
                status = 1;
            for (int64_t e = 0; e < dim; e++) {
                sol_out[k * dim + e] /= scl[e];
                if (res_out)
                    res_out[k * dim + e] = left[k * dim + e] * scl[e];
            }
        }
    }
    if (!status && rec && size > 0 && size > rec->size && rec->basis && rec->prod && rec->red && rec->cap > 0) {
        int64_t keep = size <= cap / 2 ? size : cap / 2;
        if (keep > rec->cap)
            keep = rec->cap;
        if (keep > 0) {
            memcpy(rec->basis, basis, (size_t)(keep * dim) * sizeof(double));
            memcpy(rec->prod, prod, (size_t)(keep * dim) * sizeof(double));
            for (int64_t i = 0; i < keep; i++)
                memcpy(rec->red + i * keep, red + i * cap, (size_t)keep * sizeof(double));
            rec->size = keep;
        }
    }
    if (iters_out)
        *iters_out = iters;
    gdft_arena_free(am);
    return status;
}
