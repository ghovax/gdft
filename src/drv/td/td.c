#include <stdio.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif
/* Block Davidson for singlet and triplet TDA and TD roots of a closed-shell wave function, their transition moments,
 * oscillator strengths and leading orbital pairs. */
#include "gdft_arena.h"
#include "../../../include/gdft/gdft_la.h"
#include "../../../include/gdft/gdft_linalg.h"
#include "../../../include/gdft/gdft_pg.h"
#include "td.h"
#include "../../../include/gdft/gdft_resp.h"
#include "../../../include/gdft/gdft_spec_nqd.h"

extern int td_op_init_window(td_op *op, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_grid *grid, int64_t cap, int64_t occ_lo, int64_t occ_hi);

/* Davidson limits: subspace vectors per tracked root before a restart, iterations, and largest residual element at
 * convergence (strengths need tighter roots than energies, which are second order in the residual). Extra tracked
 * roots beyond the requested ones keep states of a symmetry missed by the guess from being skipped. */
enum { _TD_SPAN = 8,
    _TD_MAXIT = 80,
    _TD_PAD = 4,
    _TD_OPCAP = 16 };
static const double _TD_RESID = 1e-7;
/* residual below which an extra tracked root is trusted to lie where it is */
static const double _TD_PROBE = 2e-3;
static const double _TD_GUESS_TIE = 1e-4;
static const double _TD_ORTH = 1e-7;
static const double _TD_SYM_TOL = 1e-5;
static const double _TD_SYM_DEGEN = 1e-4;
static const double _TD_POS_EIG = 1e-3;
enum { _TD_SYM_PTS = 24 };

/* orbital pairs above the cut, X first and Y second, in orbital order */
static void list_pairs(int64_t core, int64_t o, int64_t v, const double *sum, const double *diff, double cut, gdft_state *state) {
    state->ncont = 0;
    for (int deexc = 0; deexc < (diff ? 2 : 1); deexc++)
        for (int64_t k = 0; k < o * v && state->ncont < GDFT_NCONT; k++) {
            /* X = (plus + minus) / 2 and Y = (plus - minus) / 2; TDA has X only */
            const double amp = !diff ? sum[k] : 0.5 * (deexc ? sum[k] - diff[k] : sum[k] + diff[k]);
            const double c = amp * (double)M_SQRT1_2;
            if (fabs(c) > cut)
                state->cont[state->ncont++] = (gdft_excont) { (int32_t)(core + k / v), (int32_t)(core + o + k % v), c };
        }
}

/* roots of one spin multiplicity: values and X+Y (plus) and X-Y (minus) rows; TDA keeps X in plus */
typedef struct {
    int64_t cnt;
    double *energy, *plus, *minus;
    int unconv;
} td_roots;

/* unit guesses on the lowest orbital gaps, degenerate partners included */
static int64_t guess_vecs(const td_op *op, int64_t want, int64_t cap, double *basis) {
    const int64_t dim = op->o * op->v;
    const gdft_mark am = gdft_arena_mark();
    int8_t *used = gdft_take_zeros((size_t)dim);
    if (!used)
        return gdft_arena_free(am), 0;
    int64_t cnt = 0;
    double last = 0.0;
    while (cnt < cap) {
        int64_t best = -1;
        for (int64_t k = 0; k < dim; k++)
            if (!used[k] && (best < 0 || op->gaps[k] < op->gaps[best]))
                best = k;
        if (best < 0 || (cnt >= want && op->gaps[best] - last > _TD_GUESS_TIE))
            break;
        used[best] = 1, last = op->gaps[best];
        memset(basis + cnt * dim, 0, (size_t)dim * sizeof(double));
        basis[cnt++ * dim + best] = 1.0;
    }
    gdft_arena_free(am);
    return cnt;
}

/* basis and images replaced by their combinations q (k, size) */
static void rotate_rows(const gdft_blas *bl, const double *q, int64_t k, int64_t size, int64_t dim, double *rows,
    double *work) {
    bl->dgemm(101, 111, 111, k, dim, size, 1.0, q, size, rows, dim, 0.0, work, dim);
    memcpy(rows, work, (size_t)(k * dim) * sizeof(double));
}

static void td_mo_ao_proj(const td_op *op, const double *mat, int trans, double *out) {
    const gdft_blas *bl = op->job->bl;
    const int64_t n = op->n, o = op->o, v = op->v;
    double *half = op->tmp + n * n;
    bl->dgemm(101, trans ? 112 : 111, 111, n, v, n, 1.0, mat, n, op->virt, v, 0.0, half, v);
    bl->dgemm(101, 112, 111, o, v, n, 1.0, op->occ, o, half, v, 0.0, out, v);
}

/* SVD-compressed MO-basis DF exchange response: exact to < 1e-12 Ha, cutting rank from o to r_c. */
static int td_mo_ex_svd(const td_op *op, int64_t len, const double *x, int paired, double *dir, double *tr) {
    const gdft_blas *bl = op->job->bl;
    const gdft_wfn *w = op->w;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v;
    const int64_t nfit = w->df.mf.nfit, lo = len * o, lon = lo * n;
    const int nth = op->nthreads > 1 ? op->nthreads : 1;
    const gdft_mark am = gdft_arena_mark();
    int64_t *rc_arr = gdft_take((size_t)len * sizeof(int64_t));
    int64_t *ro_arr = gdft_take((size_t)len * sizeof(int64_t));
    double *u_all = gdft_take((size_t)(len * o * o) * sizeof(double));
    double *w_ao = gdft_take((size_t)(len * o * n) * sizeof(double));
    double *w_mo = paired ? gdft_take((size_t)(len * o * v) * sizeof(double)) : NULL;
    double *gram = gdft_take((size_t)(o * o) * sizeof(double));
    double *evals = gdft_take((size_t)o * sizeof(double));
    if (!rc_arr || !ro_arr || !u_all || !w_ao || (paired && !w_mo) || !gram || !evals) {
        gdft_arena_free(am);
        return -1;
    }
    int64_t r_tot = 0;
    for (int64_t c = 0; c < len; c++) {
        const double *xc = x + c * dim;
        const double *lc = op->left + c * o * n;
        bl->dgemm(101, 111, 112, o, o, v, 1.0, xc, v, xc, v, 0.0, gram, o);
        if (gdft_eigh(bl, o, gram, evals) != 0) {
            gdft_arena_free(am);
            return -1;
        }
        const double lmax = evals[o - 1] > 0.0 ? evals[o - 1] : 0.0;
        const double cut = 1e-12 * (lmax > 1e-30 ? lmax : 1e-30);
        int64_t rc = 0;
        for (int64_t k = 0; k < o; k++)
            if (evals[k] > cut)
                rc++;
        rc_arr[c] = rc;
        ro_arr[c] = r_tot;
        if (rc > 0) {
            double *uc = u_all + r_tot * o;
            const int64_t k0 = o - rc;
            for (int64_t r = 0; r < o; r++)
                for (int64_t j = 0; j < rc; j++)
                    uc[r * rc + j] = gram[(k0 + j) * o + r];
            bl->dgemm(101, 112, 111, rc, n, o, 1.0, uc, rc, lc, n, 0.0, w_ao + r_tot * n, n);
            if (paired)
                bl->dgemm(101, 112, 111, rc, v, o, 1.0, uc, rc, xc, v, 0.0, w_mo + r_tot * v, v);
            r_tot += rc;
        }
    }
    if (r_tot == 0) {
        gdft_arena_free(am);
        return 0;
    }
    double *v_out = gdft_take_zeros((size_t)lon * sizeof(double));
    int *fail_pad = gdft_take_zeros((size_t)nth * 16 * sizeof(int));
    if (!v_out || !fail_pad) {
        gdft_arena_free(am);
        return -1;
    }
    const int sv = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
    if (nth > 1 && bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *y_blk = gdft_take((size_t)(r_tot * n) * sizeof(double));
        double *m_blk = gdft_take((size_t)(o * o) * sizeof(double));
        double *z_blk = paired ? gdft_take((size_t)(o * r_tot) * sizeof(double)) : NULL;
        double *ub_blk = paired ? gdft_take((size_t)(o * v) * sizeof(double)) : NULL;
        double *v_loc = gdft_take_zeros((size_t)lon * sizeof(double));
        double *t2_loc = paired ? gdft_take_zeros((size_t)(len * dim) * sizeof(double)) : NULL;
        double *bfull = gdft_df_store_is_pk(w->dfb) ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        const int ok = y_blk && m_blk && (!paired || (z_blk && ub_blk && t2_loc)) && v_loc
            && (!gdft_df_store_is_pk(w->dfb) || bfull);
        if (!ok)
            fail_pad[tid * 16] = 1;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            if (!ok)
                continue;
            const double *bq = gdft_df_slice_ptr(w->dfb, q, n, bfull);
            const double *boo_q = op->b_oo + q * o * o;
            bl->dgemm(101, 111, 111, r_tot, n, n, 1.0, w_ao, n, bq, n, 0.0, y_blk, n);
            for (int64_t c = 0; c < len; c++) {
                const int64_t rc = rc_arr[c];
                if (rc <= 0)
                    continue;
                const double *uc = u_all + ro_arr[c] * o;
                const double *yc = y_blk + ro_arr[c] * n;
                bl->dgemm(101, 111, 111, o, rc, o, 1.0, boo_q, o, uc, rc, 0.0, m_blk, rc);
                bl->dgemm(101, 111, 111, o, n, rc, 1.0, m_blk, rc, yc, n, 1.0, v_loc + c * o * n, n);
            }
            if (paired) {
                const double *bov_q = op->b_ov + q * o * v;
                bl->dgemm(101, 111, 112, o, r_tot, v, 1.0, bov_q, v, w_mo, v, 0.0, z_blk, r_tot);
                for (int64_t c = 0; c < len; c++) {
                    const int64_t rc = rc_arr[c], ro = ro_arr[c];
                    if (rc <= 0)
                        continue;
                    const double *uc = u_all + ro * o;
                    bl->dgemm(101, 112, 111, rc, v, o, 1.0, uc, rc, bov_q, v, 0.0, ub_blk, v);
                    bl->dgemm(101, 111, 111, o, v, rc, 1.0, z_blk + ro, r_tot, ub_blk, v, 1.0,
                        t2_loc + c * dim, v);
                }
            }
        }
        if (ok) {
#pragma omp critical
            {
                for (int64_t e = 0; e < lon; e++)
                    v_out[e] += v_loc[e];
                if (paired)
                    for (int64_t e = 0; e < len * dim; e++)
                        tr[e] += op->hyb * t2_loc[e];
            }
        }
        gdft_arena_free(tm);
    }
    if (nth > 1 && bl->set_threads && sv > 0)
        bl->set_threads(sv);
    int failed = 0;
    for (int t_i = 0; t_i < nth; t_i++)
        failed |= fail_pad[t_i * 16];
    if (failed) {
        gdft_arena_free(am);
        return -1;
    }
    bl->dgemm(101, 111, 111, lo, v, n, op->hyb, v_out, n, op->virt, v, 1.0, dir, v);
    gdft_arena_free(am);
    return 0;
}
typedef struct {
    gdft_xcgrid grid;
    int64_t *blks, *act, *starts, *offs;
    double *wts, *map;
    int active;
} td_xc_pruned;

static void td_xc_pruned_free(td_xc_pruned *p) {
    if (!p)
        return;
    free(p->blks), free(p->act), free(p->starts), free(p->offs), free(p->wts), free(p->map);
    memset(p, 0, sizeof(*p));
}

/* Build a compact active-block view of the XC grid, skipping blocks whose weighted fxc kernel is < 1e-13. */
static int td_xc_pruned_init(const td_op *op, int triplet, td_xc_pruned *p) {
    memset(p, 0, sizeof(*p));
    if (!op || !op->grid || !op->job->func->is_dft || !op->map[triplet])
        return 0;
    const gdft_xcgrid *g = &op->grid->xc_grid;
    const int64_t nb = g->nblk, np = op->np, m2 = op->nc * op->nc;
    if (nb <= 0 || np <= 0)
        return 0;
    const gdft_mark am = gdft_arena_mark();
    int8_t *keep = gdft_take_zeros((size_t)nb);
    if (!keep) {
        gdft_arena_free(am);
        return -1;
    }
    const double *kmap = op->map[triplet];
    const double cut = 1e-13;
    int64_t nkeep = 0, np_new = 0;
    for (int64_t b = 0; b < nb; b++) {
        const int64_t p0 = g->blks[b], p1 = g->blks[b + 1];
        if (g->act[b] <= 0 || p1 <= p0)
            continue;
        double bmax = 0.0;
        for (int64_t k = 0; k < m2; k++) {
            const double *mk = kmap + k * np;
            for (int64_t q = p0; q < p1; q++) {
                const double v = fabs(g->wts[q] * mk[q]);
                if (v > bmax)
                    bmax = v;
            }
        }
        if (bmax >= cut) {
            keep[b] = 1;
            nkeep++;
            np_new += (p1 - p0);
        }
    }
    if (nkeep == 0 || nkeep * 20 >= nb * 19) {
        gdft_arena_free(am);
        return 0;
    }
    p->blks = malloc((size_t)(nkeep + 1) * sizeof(int64_t));
    p->act = malloc((size_t)nkeep * sizeof(int64_t));
    p->starts = malloc((size_t)nkeep * sizeof(int64_t));
    p->offs = malloc((size_t)nkeep * sizeof(int64_t));
    p->wts = malloc((size_t)np_new * sizeof(double));
    p->map = malloc((size_t)(m2 * np_new) * sizeof(double));
    if (!p->blks || !p->act || !p->starts || !p->offs || !p->wts || !p->map) {
        gdft_arena_free(am);
        td_xc_pruned_free(p);
        return -1;
    }
    int64_t dst_b = 0, dst_p = 0;
    p->blks[0] = 0;
    for (int64_t b = 0; b < nb; b++) {
        if (!keep[b])
            continue;
        const int64_t p0 = g->blks[b], p1 = g->blks[b + 1], len = p1 - p0;
        p->act[dst_b] = g->act[b];
        p->starts[dst_b] = g->starts[b];
        p->offs[dst_b] = g->offs[b];
        memcpy(p->wts + dst_p, g->wts + p0, (size_t)len * sizeof(double));
        for (int64_t k = 0; k < m2; k++)
            memcpy(p->map + k * np_new + dst_p, kmap + k * np + p0, (size_t)len * sizeof(double));
        dst_p += len;
        p->blks[++dst_b] = dst_p;
    }
    gdft_arena_free(am);
    p->grid = *g;
    p->grid.nblk = nkeep;
    p->grid.blks = p->blks;
    p->grid.wts = p->wts;
    p->grid.act = p->act;
    p->grid.starts = p->starts;
    p->grid.offs = p->offs;
    p->active = 1;
    return 0;
}

/* MO-projected TDA/TDDFT response operator: MO-basis DF-J, AO-screened XC, SVD-MO DF-K. */
static int td_mo_apply_xc(td_op *op, const td_xc_pruned *xp, int64_t cnt, const double *vecs, int triplet, int paired, double *sum, double *diff) {
    if (op->is_ris || !op->w->dfb)
        return td_apply(op, cnt, vecs, triplet, paired, sum, diff);
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("count", cnt);
    const gdft_blas *bl = op->job->bl;
    const gdft_wfn *w = op->w;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v;
    const int with_j = !triplet;
    const int with_k = op->hyb != 0.0 || (op->hyb_lr != 0.0 && w->df_lr.store != NULL);
    const int with_xc = op->job->func->is_dft;
    const int use_mo_j = with_j && op->b_ov != NULL;
    const int use_mo_k = with_k && op->hyb != 0.0 && op->b_oo != NULL && op->b_ov != NULL;
    const int has_lr_k = with_k && op->hyb_lr != 0.0 && w->df_lr.store != NULL;
    const int need_ao_k = with_k && (!use_mo_k || has_lr_k);
    const int need_sym = (with_j && !use_mo_j) || (with_j && w->solv != NULL) || with_xc;
    double *coul = op->mo, *dir = coul + op->cap * dim, *tr = dir + op->cap * dim, *xc = tr + op->cap * dim;
    for (int64_t first = 0; first < cnt; first += op->cap) {
        const int64_t len = cnt - first < op->cap ? cnt - first : op->cap;
        const double *x = vecs + first * dim;
        bl->dgemm(101, 111, 112, len * o, n, v, 1.0, x, v, op->virt, v, 0.0, op->left, n);
        if (need_ao_k) {
#pragma omp parallel for num_threads(op->nthreads) schedule(static)
            for (int64_t c = 0; c < len; c++) {
                const double *restrict lc = op->left + c * o * n;
                double *restrict rc = op->right + c * n * o;
                for (int64_t r = 0; r < n; r++)
                    for (int64_t i = 0; i < o; i++)
                        rc[r * o + i] = lc[i * n + r];
            }
        }
        if (need_sym) {
            const int nth = op->nthreads > 1 ? op->nthreads : 1;
            const int sv_c = (nth > 1 && bl->get_threads) ? bl->get_threads() : 0;
            if (nth > 1 && bl->set_threads)
                bl->set_threads(1);
            _Atomic int sym_oom = 0;
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t c = 0; c < len; c++) {
                const gdft_mark cm = gdft_arena_mark();
                double *tmp_c = gdft_take((size_t)nn * sizeof(double));
                if (!tmp_c) {
                    atomic_store_explicit(&sym_oom, 1, memory_order_relaxed);
                } else {
                    bl->dgemm(101, 111, 111, n, n, o, 1.0, op->occ, o, op->left + c * o * n, n, 0.0, tmp_c, n);
                    double *restrict sc = op->sym + c * nn;
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            sc[a * n + b] = 0.5 * (tmp_c[a * n + b] + tmp_c[b * n + a]);
                }
                gdft_arena_free(cm);
            }
            if (nth > 1 && bl->set_threads && sv_c > 0)
                bl->set_threads(sv_c);
            if (sym_oom)
                return -1;
        }
        if (use_mo_j) {
            const int64_t nfit = w->df.mf.nfit;
            const gdft_mark jm = gdft_arena_mark();
            double *w_fit = gdft_take((size_t)(len * nfit) * sizeof(double));
            if (!w_fit) {
                gdft_arena_free(jm);
                return -1;
            }
            bl->dgemm(101, 111, 112, len, nfit, dim, 1.0, x, dim, op->b_ov, dim, 0.0, w_fit, nfit);
            bl->dgemm(101, 111, 111, len, dim, nfit, 1.0, w_fit, nfit, op->b_ov, dim, 0.0, coul, dim);
            gdft_arena_free(jm);
            if (w->solv) {
                memset(op->coul, 0, (size_t)(len * nn) * sizeof(double));
                if (gdft_solv_resp(w->solv, op->m, len, op->sym, op->coul, op->noneq && !op->static_resp))
                    return -1;
                const gdft_mark sm = gdft_arena_mark();
                double *sc_mo = gdft_take((size_t)dim * sizeof(double));
                if (!sc_mo) {
                    gdft_arena_free(sm);
                    return -1;
                }
                for (int64_t c = 0; c < len; c++) {
                    td_mo_ao_proj(op, op->coul + c * nn, 0, sc_mo);
                    double *restrict jc = coul + c * dim;
                    for (int64_t e = 0; e < dim; e++)
                        jc[e] += sc_mo[e];
                }
                gdft_arena_free(sm);
            }
        } else if (with_j) {
            gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, op->sym, len, NULL, op->coul, op->nthreads);
            if (w->solv && gdft_solv_resp(w->solv, op->m, len, op->sym, op->coul, op->noneq && !op->static_resp))
                return -1;
            for (int64_t c = 0; c < len; c++)
                td_mo_ao_proj(op, op->coul + c * nn, 0, coul + c * dim);
        }
        if (with_xc) {
            const gdft_xcgrid *xg = (xp && xp->active) ? &xp->grid : &op->grid->xc_grid;
            const double *xm = (xp && xp->active) ? xp->map : op->map[triplet];
            const gdft_mark xmk = gdft_arena_mark();
            double *fx_ao = gdft_take((size_t)(len * nn) * sizeof(double));
            if (!fx_ao || gdft_xc_resp_ao(&op->m->xc_basis, xg, bl, op->job->func->level, 1, len,
                    op->sym, xm, op->nthreads, len, fx_ao)) {
                gdft_arena_free(xmk);
                return -1;
            }
            for (int64_t c = 0; c < len; c++)
                td_mo_ao_proj(op, fx_ao + c * nn, 0, xc + c * dim);
            gdft_arena_free(xmk);
        }
        if (with_k) {
            if (need_ao_k) {
                if (op->hyb != 0.0 && !use_mo_k) {
                    if (gdft_df_tk_store(bl, w->dfb, w->df.nfit, n, op->occ, o, op->right, len, 32, op->ex, op->nthreads))
                        return -1;
                    for (int64_t e = 0; e < len * nn; e++)
                        op->ex[e] *= op->hyb;
                } else {
                    memset(op->ex, 0, (size_t)(len * nn) * sizeof(double));
                }
                if (has_lr_k) {
                    const gdft_mark lrm = gdft_arena_mark();
                    double *ex_lr = gdft_take((size_t)(len * nn) * sizeof(double));
                    if (!ex_lr || gdft_df_tk_store(bl, w->df_lr.store, w->df_lr.nfit, n, op->occ, o, op->right, len,
                            32, ex_lr, op->nthreads)) {
                        gdft_arena_free(lrm);
                        return -1;
                    }
                    for (int64_t e = 0; e < len * nn; e++)
                        op->ex[e] += op->hyb_lr * ex_lr[e];
                    gdft_arena_free(lrm);
                }
                for (int64_t c = 0; c < len; c++) {
                    td_mo_ao_proj(op, op->ex + c * nn, 0, dir + c * dim);
                    if (paired)
                        td_mo_ao_proj(op, op->ex + c * nn, 1, tr + c * dim);
                }
            } else {
                memset(dir, 0, (size_t)(len * dim) * sizeof(double));
                if (paired)
                    memset(tr, 0, (size_t)(len * dim) * sizeof(double));
            }
            if (use_mo_k && td_mo_ex_svd(op, len, x, paired, dir, tr))
                return -1;
        }
        const double cx = with_k ? 1.0 : 0.0;
        const double *j = with_j ? coul : NULL, *k = with_k ? dir : NULL, *kt = with_k ? tr : NULL;
        const double *f = with_xc ? xc : NULL;
        if (!paired) {
            gdft_mo_comb(len, dim, op->nthreads, op->gaps, x, 2.0, j, -cx, k, 0.0, NULL, 1.0, f, sum + first * dim);
        } else {
            gdft_mo_comb(len, dim, op->nthreads, op->gaps, x, 4.0, j, -cx, k, -cx, kt, 2.0, f, sum + first * dim);
            if (diff)
                gdft_mo_comb(len, dim, op->nthreads, op->gaps, x, 0.0, NULL, -cx, k, cx, kt, 0.0, NULL,
                    diff + first * dim);
        }
    }
    return 0;
}

static int td_mo_apply(td_op *op, int64_t cnt, const double *vecs, int triplet, int paired, double *sum, double *diff) {
    return td_mo_apply_xc(op, NULL, cnt, vecs, triplet, paired, sum, diff);
}

/* Shifted RIS minimum-residual preconditioner for TDA and coupled paired Casida RPA Davidson steps. */
static void td_ris_precond_rpa(td_op *rop, int triplet, int64_t track, int64_t dim,
    const double *energy, const int8_t *pending, const double *gaps, const double *res_p, const double *res_m,
    double *corr, int64_t *ncorr_out) {
    int64_t m = 0;
    for (int64_t s = 0; s < track; s++)
        if (pending[s])
            m++;
    if (m <= 0) {
        *ncorr_out = 0;
        return;
    }
    const gdft_mark pm = gdft_arena_mark();
    int64_t *sidx = gdft_take((size_t)m * sizeof(int64_t));
    double *dp = gdft_take((size_t)(m * dim) * sizeof(double));
    double *dm = gdft_take((size_t)(m * dim) * sizeof(double));
    double *rcp = gdft_take((size_t)(m * dim) * sizeof(double));
    double *rcm = gdft_take((size_t)(m * dim) * sizeof(double));
    double *ap = gdft_take((size_t)(m * dim) * sizeof(double));
    double *am = gdft_take((size_t)(m * dim) * sizeof(double));
    double *zp = gdft_take((size_t)(m * dim) * sizeof(double));
    double *zm = gdft_take((size_t)(m * dim) * sizeof(double));
    if (!sidx || !dp || !dm || !rcp || !rcm || !ap || !am || !zp || !zm) {
        gdft_arena_free(pm);
        gdft_dav_corr(track, dim, 1, rop->nthreads, 0.1, energy, pending, gaps, res_p, res_m, corr, ncorr_out);
        return;
    }
    int64_t ci = 0;
    for (int64_t s = 0; s < track; s++)
        if (pending[s])
            sidx[ci++] = s;
    for (int64_t c = 0; c < m; c++) {
        const int64_t s = sidx[c];
        const double w = energy[s];
        const double *rp = res_p + s * dim, *rm = res_m + s * dim;
        double *dpc = dp + c * dim, *dmc = dm + c * dim;
        for (int64_t k = 0; k < dim; k++) {
            const double g = gaps[k];
            double dg = g - w;
            if (fabs(dg) < 0.1)
                dg = copysign(0.1, dg);
            const double sp = g + w > 0.1 ? g + w : 0.1;
            const double inv = -1.0 / (dg * sp);
            dpc[k] = (g * rp[k] + w * rm[k]) * inv;
            dmc[k] = (w * rp[k] + g * rm[k]) * inv;
        }
    }
    for (int step = 0; step < 3; step++) {
        if (td_apply(rop, m, dp, triplet, 1, ap, NULL) != 0 || td_apply(rop, m, dm, triplet, 1, NULL, am) != 0)
            break;
        for (int64_t c = 0; c < m; c++) {
            const int64_t s = sidx[c];
            const double w = energy[s];
            const double *rp = res_p + s * dim, *rm = res_m + s * dim;
            const double *dpc = dp + c * dim, *dmc = dm + c * dim;
            const double *apc = ap + c * dim, *amc = am + c * dim;
            double *rcpc = rcp + c * dim, *rcmc = rcm + c * dim;
            double *zpc = zp + c * dim, *zmc = zm + c * dim;
            for (int64_t k = 0; k < dim; k++) {
                const double rpk = rp[k] + apc[k] - w * dmc[k];
                const double rmk = rm[k] + amc[k] - w * dpc[k];
                rcpc[k] = rpk;
                rcmc[k] = rmk;
                const double g = gaps[k];
                double dg = g - w;
                if (fabs(dg) < 0.02)
                    dg = copysign(0.02, dg);
                const double sp = g + w > 0.02 ? g + w : 0.02;
                const double inv = -1.0 / (dg * sp);
                zpc[k] = (g * rpk + w * rmk) * inv;
                zmc[k] = (w * rpk + g * rmk) * inv;
            }
        }
        if (td_apply(rop, m, zp, triplet, 1, ap, NULL) != 0 || td_apply(rop, m, zm, triplet, 1, NULL, am) != 0)
            break;
        for (int64_t c = 0; c < m; c++) {
            const int64_t s = sidx[c];
            const double w = energy[s];
            const double *rcpc = rcp + c * dim, *rcmc = rcm + c * dim;
            const double *zpc = zp + c * dim, *zmc = zm + c * dim;
            const double *apc = ap + c * dim, *amc = am + c * dim;
            double *dpc = dp + c * dim, *dmc = dm + c * dim;
            double num = 0.0, den = 0.0;
            for (int64_t k = 0; k < dim; k++) {
                const double pp = apc[k] - w * zmc[k];
                const double pmm = amc[k] - w * zpc[k];
                num += rcpc[k] * pp + rcmc[k] * pmm;
                den += pp * pp + pmm * pmm;
            }
            if (den > 1e-30) {
                const double alpha = -num / den;
                for (int64_t k = 0; k < dim; k++) {
                    dpc[k] += alpha * zpc[k];
                    dmc[k] += alpha * zmc[k];
                }
            }
        }
    }
    int64_t row = 0;
    for (int64_t c = 0; c < m; c++) {
        const int64_t s = sidx[c];
        const double *rp = res_p + s * dim, *rm = res_m + s * dim;
        double np = 0.0, nm = 0.0;
        for (int64_t k = 0; k < dim; k++) {
            np += rp[k] * rp[k];
            nm += rm[k] * rm[k];
        }
        np = sqrt(np);
        nm = sqrt(nm);
        const double *dpc = dp + c * dim, *dmc = dm + c * dim;
        if (np >= nm) {
            memcpy(corr + row * dim, dpc, (size_t)dim * sizeof(double));
            row++;
            if (nm >= 0.5 * np) {
                double pp = 0.0, mm = 0.0, pm_dot = 0.0;
                for (int64_t k = 0; k < dim; k++) {
                    pp += dpc[k] * dpc[k];
                    mm += dmc[k] * dmc[k];
                    pm_dot += dpc[k] * dmc[k];
                }
                if (pp > 1e-30 && mm > 1e-30 && (pm_dot * pm_dot) < 0.85 * pp * mm) {
                    memcpy(corr + row * dim, dmc, (size_t)dim * sizeof(double));
                    row++;
                }
            }
        } else {
            memcpy(corr + row * dim, dmc, (size_t)dim * sizeof(double));
            row++;
            if (np >= 0.5 * nm) {
                double pp = 0.0, mm = 0.0, pm_dot = 0.0;
                for (int64_t k = 0; k < dim; k++) {
                    pp += dpc[k] * dpc[k];
                    mm += dmc[k] * dmc[k];
                    pm_dot += dpc[k] * dmc[k];
                }
                if (pp > 1e-30 && mm > 1e-30 && (pm_dot * pm_dot) < 0.85 * pp * mm) {
                    memcpy(corr + row * dim, dpc, (size_t)dim * sizeof(double));
                    row++;
                }
            }
        }
    }
    *ncorr_out = row;
    gdft_arena_free(pm);
}

static void td_ris_precond(td_op *rop, int triplet, int paired, int64_t track, int64_t dim,
    const double *energy, const int8_t *pending, const double *gaps, const double *res_p, const double *res_m,
    double *corr, int64_t *ncorr_out) {
    if (paired && rop && rop->is_ris) {
        td_ris_precond_rpa(rop, triplet, track, dim, energy, pending, gaps, res_p, res_m, corr, ncorr_out);
        return;
    }
    int64_t ncorr = 0;
    gdft_dav_corr(track, dim, paired, rop->nthreads, 0.1, energy, pending, gaps, res_p, res_m, corr, &ncorr);
    *ncorr_out = ncorr;
    if (!rop || !rop->is_ris || ncorr <= 0)
        return;
    const gdft_mark am = gdft_arena_mark();
    int64_t *sidx = gdft_take((size_t)ncorr * sizeof(int64_t));
    double *r_cur = gdft_take((size_t)(ncorr * dim) * sizeof(double));
    double *ad = gdft_take((size_t)(ncorr * dim) * sizeof(double));
    double *z = gdft_take((size_t)(ncorr * dim) * sizeof(double));
    double *az = gdft_take((size_t)(ncorr * dim) * sizeof(double));
    if (!sidx || !r_cur || !ad || !z || !az) {
        gdft_arena_free(am);
        return;
    }
    int64_t m = 0;
    for (int64_t s = 0; s < track && m < ncorr; s++)
        if (pending[s])
            sidx[m++] = s;
    for (int step = 0; step < 3; step++) {
        if (td_apply(rop, m, corr, triplet, 0, ad, NULL) != 0)
            break;
        for (int64_t c = 0; c < m; c++) {
            const int64_t s = sidx[c];
            const double w = energy[s];
            const double *rp = res_p + s * dim;
            const double *dc = corr + c * dim;
            const double *adc = ad + c * dim;
            double *rc = r_cur + c * dim;
            double *zc = z + c * dim;
            for (int64_t k = 0; k < dim; k++) {
                const double rk = rp[k] + adc[k] - w * dc[k];
                rc[k] = rk;
                double den = gaps[k] - w;
                if (fabs(den) < 0.1)
                    den = den >= 0.0 ? 0.1 : -0.1;
                zc[k] = -rk / den;
            }
        }
        if (td_apply(rop, m, z, triplet, 0, az, NULL) != 0)
            break;
        for (int64_t c = 0; c < m; c++) {
            const int64_t s = sidx[c];
            const double w = energy[s];
            const double *rc = r_cur + c * dim;
            const double *zc = z + c * dim;
            const double *azc = az + c * dim;
            double *dc = corr + c * dim;
            double num = 0.0, den = 0.0;
            for (int64_t k = 0; k < dim; k++) {
                const double pk = azc[k] - w * zc[k];
                num += rc[k] * pk;
                den += pk * pk;
            }
            if (den > 1e-24) {
                double alpha = -num / den;
                if (alpha > 2.0)
                    alpha = 2.0;
                else if (alpha < -2.0)
                    alpha = -2.0;
                for (int64_t k = 0; k < dim; k++)
                    dc[k] += alpha * zc[k];
            }
        }
    }
    gdft_arena_free(am);
}

typedef struct {
    td_op *op;
    int triplet;
    int64_t ns;
    int64_t dim;
    double tol;
} td_tda_ctx;

static int td_tda_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    td_tda_ctx *ctx = vctx;
    return td_mo_apply(ctx->op, nvec, x, ctx->triplet, 0, ax, NULL);
}

static void td_tda_iter_cb(void *vctx, int iter, int64_t sub_dim, int64_t nnew, int64_t cap,
    const double *evals, const double *deltas, int done) {
    td_tda_ctx *ctx = vctx;
    double max_res = 0.0;
    for (int64_t s = 0; s < ctx->ns; s++)
        if (deltas[s] > max_res)
            max_res = deltas[s];
    if (ctx->ns > 0)
        GDFT_COUNTER("td_e1", evals[0] * 27.211386245988);
    GDFT_COUNTER("td_sub", (double)sub_dim);
    GDFT_COUNTER("td_res", max_res);
    gdft_trc_flush();
    if (ctx->op->job->on_td) {
        const gdft_td_iter info = {
            .mult = ctx->triplet ? 3 : 1,
            .iter = iter,
            .dim = sub_dim,
            .nnew = nnew,
            .cap = cap,
            .npair = ctx->dim,
            .nroot = (int)ctx->ns,
            .ha = evals,
            .delta = deltas,
            .tol = ctx->tol,
            .done = done,
        };
        ctx->op->job->on_td(ctx->op->job->td_ctx, &info);
    }
}

static int davidson(td_op *op, int64_t want, int triplet, int paired, td_roots *out);

/* Initialize TDDFT-ris operator and initial eigenvectors for TDA/TDDFT Davidson. */
static int64_t td_ris_seed_op(const td_op *op, int64_t want, int64_t cap, int triplet, int paired,
    gdft_job *rjob_out, td_op *rop_out, double *basis) {
    memset(rop_out, 0, sizeof(*rop_out));
    const int64_t dim = op->o * op->v;
    if (op->is_ris || op->job->ref || !op->w->schwarz || dim <= 4 || (triplet && op->hyb == 0.0)
        || op->core + op->o != op->m->nocc)
        return 0;
    *rjob_out = *op->job;
    rjob_out->td_tol = 1e-3;
    rjob_out->td_conv = 1e-3;
    rjob_out->td_maxit = 24;
    rjob_out->on_td = NULL;
    rjob_out->td_ctx = NULL;
    if (td_op_init_ris(rop_out, op->w, rjob_out, op->m, _TD_OPCAP, op->core) != 0) {
        td_op_free(rop_out);
        memset(rop_out, 0, sizeof(*rop_out));
        return 0;
    }
    td_roots rroots = { 0 };
    const int rc = davidson(rop_out, want, triplet, paired, &rroots);
    int64_t nadd = 0;
    if (rc == 0 && rroots.cnt > 0 && rroots.plus) {
        const gdft_mark am = gdft_arena_mark();
        const int64_t nraw = (paired && rroots.minus) ? 2 * rroots.cnt : rroots.cnt;
        double *raw = (paired && rroots.minus) ? gdft_take((size_t)(nraw * dim) * sizeof(double)) : NULL;
        double *work = gdft_take((size_t)(nraw * dim) * sizeof(double));
        const double *src = rroots.plus;
        if (paired && rroots.minus && raw) {
            memcpy(raw, rroots.plus, (size_t)(rroots.cnt * dim) * sizeof(double));
            memcpy(raw + rroots.cnt * dim, rroots.minus, (size_t)(rroots.cnt * dim) * sizeof(double));
            src = raw;
        }
        if (work && (!paired || !rroots.minus || raw)
            && gdft_dav_orth(op->job->bl, nraw, 0, dim, op->nthreads, _TD_ORTH, src, NULL, work, &nadd) == 0) {
            if (nadd > cap)
                nadd = cap;
            if (nadd > 0)
                memcpy(basis, work, (size_t)(nadd * dim) * sizeof(double));
        }
        gdft_arena_free(am);
    }
    free(rroots.energy), free(rroots.plus), free(rroots.minus);
    if (nadd <= 0) {
        td_op_free(rop_out);
        memset(rop_out, 0, sizeof(*rop_out));
    }
    return nadd;
}

static int davidson(td_op *op, int64_t want, int triplet, int paired, td_roots *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("nstates", want);
    const gdft_blas *bl = op->job->bl;
    const int nthreads = op->nthreads;
    const int64_t dim = op->o * op->v;
    const int64_t ns = want < dim ? want : dim;
    int64_t track = ns + (ns / 2 > _TD_PAD ? ns / 2 : _TD_PAD);
    if (track > dim)
        track = dim;
    int64_t cap = track * _TD_SPAN;
    if (cap > dim)
        cap = dim;
    int64_t gcap = 2 * track < cap ? 2 * track : cap;
    const gdft_mark am = gdft_arena_mark();
    double *basis = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *img = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *imgm = paired ? gdft_take((size_t)(cap * dim) * sizeof(double)) : NULL;
    double *energy = gdft_take((size_t)gcap * sizeof(double));
    double *coeff = gdft_take((size_t)(2 * cap * gcap) * sizeof(double));
    double *vecs = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *resid = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *corr = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *q = gdft_take((size_t)(4 * gcap * cap) * sizeof(double));
    double *work = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    int8_t *pending = gdft_take((size_t)gcap);
    double *delta = gdft_take((size_t)gcap * sizeof(double));
    out->energy = malloc((size_t)ns * sizeof(double));
    out->plus = malloc((size_t)(ns * dim) * sizeof(double));
    out->minus = paired ? malloc((size_t)(ns * dim) * sizeof(double)) : NULL;
    gdft_job rjob = { 0 };
    td_op rop = { 0 };
    td_xc_pruned xp = { 0 };
    int status = -1;
    if (!basis || !img || (paired && !imgm) || !energy || !coeff || !vecs || !resid || !corr || !q || !work || !pending || !delta || !out->energy || !out->plus || (paired && !out->minus))
        goto done;
    const int64_t ris_track = (ns + 2 < track) ? (ns + 2) : track;
    int64_t size = td_ris_seed_op(op, ris_track, gcap, triplet, paired, &rjob, &rop, basis), fresh = 0;
    if (size > 0) {
        track = ris_track < size ? ris_track : size;
    } else {
        size = guess_vecs(op, track, gcap, basis);
        if (!size)
            goto done;
        track = size;
    }
    if (!op->is_ris && td_xc_pruned_init(op, triplet, &xp) != 0) {
        td_op_free(&rop);
        goto done;
    }
    double *plus = vecs, *minus = vecs + gcap * dim, *res_p = resid, *res_m = resid + gcap * dim;
    double *c_plus = coeff, *c_minus = coeff + cap * gcap;
    const int maxit = op->job->td_maxit > 0 ? op->job->td_maxit : _TD_MAXIT;
    const double resid_tol = op->job->td_conv > 0.0 ? op->job->td_conv : (op->job->td_tol > 0.0 ? op->job->td_tol : _TD_RESID);
    if (!paired && !rop.is_ris) {
        td_tda_ctx tctx = { .op = op, .triplet = triplet, .ns = ns, .dim = dim, .tol = resid_tol };
        const gdft_dav_cfg cfg = {
            .nroots = ns,
            .ntrack = track,
            .maxsub = cap,
            .maxit = maxit,
            .tol = resid_tol,
            .precond_flr = 0.1,
            .orth_tol = _TD_ORTH,
            .probe_tol = _TD_PROBE,
            .use_max_norm = 1,
            .nthreads = nthreads,
            .on_iter = td_tda_iter_cb,
            .on_iter_ctx = &tctx,
        };
        int nconv = 0;
        status = gdft_krylov_davidson(bl, dim, td_tda_matvec, &tctx, op->gaps, basis, size, &cfg,
            out->energy, out->plus, NULL, &nconv);
        if (!status) {
            out->cnt = ns;
            out->unconv = (int)ns - nconv;
        }
        td_xc_pruned_free(&xp);
        goto done;
    }
    for (int it = 0; it < maxit; it++) {
        const int64_t nnew = size - fresh;
        if (nnew > 0 && td_mo_apply_xc(op, &xp, nnew, basis + fresh * dim, triplet, paired, img + fresh * dim, paired ? imgm + fresh * dim : NULL))
            goto done;
        fresh = size;
        int dav_rc = paired ? gdft_dav_rpa(bl, size, dim, track, nthreads, basis, img, imgm, energy, c_plus, c_minus, plus,
                                  minus, res_p, res_m)
                            : gdft_dav_tda(bl, size, dim, track, nthreads, basis, img, energy, c_plus, plus, res_p);
        if (dav_rc != 0 && paired && (dav_rc == 1 || dav_rc == 2)) {
            paired = 0;
            memset(minus, 0, (size_t)(track * dim) * sizeof(double));
            memset(res_m, 0, (size_t)(track * dim) * sizeof(double));
            if (td_mo_apply_xc(op, &xp, size, basis, triplet, 0, img, NULL) != 0)
                goto done;
            dav_rc = gdft_dav_tda(bl, size, dim, track, nthreads, basis, img, energy, c_plus, plus, res_p);
        }
        if (dav_rc)
            goto done;
        /* converged roots are locked: they receive no further correction */
        int open = 0;
        for (int64_t s = 0; s < ns; s++) {
            double worst = gdft_scf_max_f(dim, res_p + s * dim);
            if (paired)
                worst = fmax(worst, gdft_scf_max_f(dim, res_m + s * dim));
            delta[s] = worst;
            pending[s] = worst > resid_tol;
            open += pending[s];
        }
        out->unconv = open;
        /* a tracked root above the requested ones can still belong below them: refine it while its residual norm
         * reaches down to the highest requested value */
        int probe = 0;
        for (int64_t s = ns; s < track; s++) {
            double worst = gdft_scf_max_f(dim, res_p + s * dim);
            double norm = 0.0;
            const double *restrict rp = res_p + s * dim;
#pragma omp simd reduction(+ : norm)
            for (int64_t k = 0; k < dim; k++)
                norm += (double)rp[k] * (double)rp[k];
            if (paired) {
                worst = fmax(worst, gdft_scf_max_f(dim, res_m + s * dim));
                const double *restrict rm = res_m + s * dim;
#pragma omp simd reduction(+ : norm)
                for (int64_t k = 0; k < dim; k++)
                    norm += (double)rm[k] * (double)rm[k];
            }
            pending[s] = worst > _TD_PROBE && energy[s] - (double)sqrt(norm) < energy[ns - 1];
            probe += pending[s];
        }
        {
            double max_res = 0.0;
            for (int64_t s = 0; s < ns; s++)
                max_res = fmax(max_res, (double)gdft_scf_max_f(dim, res_p + s * dim));
            if (ns > 0)
                GDFT_COUNTER("td_e1", (double)energy[0] * 27.211386245988);
            GDFT_COUNTER("td_sub", (double)size);
            GDFT_COUNTER("td_res", max_res);
            gdft_trc_flush();
        }
        if (op->job->on_td) {
            const gdft_td_iter info = { .mult = triplet ? 3 : 1, .iter = it + 1, .dim = size, .nnew = nnew, .cap = cap, .npair = dim, .nroot = (int)ns, .ha = energy, .delta = delta, .tol = _TD_RESID, .done = !open && !probe };
            op->job->on_td(op->job->td_ctx, &info);
        }
        if ((!open && !probe) || size >= dim)
            break;
        int64_t ncorr = 0, nadd = 0;
        if (rop.is_ris)
            td_ris_precond(&rop, triplet, paired, track, dim, energy, pending, op->gaps, res_p, paired ? res_m : NULL, corr, &ncorr);
        else
            gdft_dav_corr(track, dim, paired, nthreads, 0.1, energy, pending, op->gaps, res_p, paired ? res_m : NULL, corr,
                &ncorr);
        if (!ncorr)
            break;
        if (size + ncorr > cap && cap < dim) {
            /* thick restart on the Ritz vectors; their images follow linearly, without new response builds */
            int64_t m = 0, kept = 0;
            for (int side = 0; side < (paired ? 2 : 1); side++)
                for (int64_t s = 0; s < track; s++, m++)
                    for (int64_t r = 0; r < size; r++)
                        q[m * size + r] = (side ? c_minus : c_plus)[r * track + s];
            double *kq = q + 2 * gcap * cap;
            if (gdft_dav_orth(bl, m, 0, size, nthreads, _TD_ORTH, q, NULL, kq, &kept))
                goto done;
            rotate_rows(bl, kq, kept, size, dim, basis, work);
            rotate_rows(bl, kq, kept, size, dim, img, work);
            if (paired)
                rotate_rows(bl, kq, kept, size, dim, imgm, work);
            size = fresh = kept;
        }
        if (gdft_dav_orth(bl, ncorr, size, dim, nthreads, _TD_ORTH, corr, basis, work, &nadd))
            goto done;
        if (nadd > cap - size)
            nadd = cap - size;
        if (!nadd)
            break;
        memcpy(basis + size * dim, work, (size_t)(nadd * dim) * sizeof(double));
        size += nadd;
    }
    out->cnt = ns;
    memcpy(out->energy, energy, (size_t)ns * sizeof(double));
    memcpy(out->plus, plus, (size_t)(ns * dim) * sizeof(double));
    if (paired)
        memcpy(out->minus, minus, (size_t)(ns * dim) * sizeof(double));
    status = 0;
done:
    td_xc_pruned_free(&xp);
    td_op_free(&rop);
    gdft_arena_free(am);
    return status;
}

void td_sym_free(td_sym_blk *sb) {
    for (int r = 0; r < GDFT_PG_ABEL; r++)
        free(sb->idx[r]);
    memset(sb, 0, sizeof(*sb));
}

static int td_irrep_id(int nirr, const int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], int64_t base, const double *val) {
    double norm = 0.0;
    for (int64_t p = 0; p < base; p++)
        norm += val[p] * val[p];
    if (!(norm > 1e-24))
        return -1;
    int c[GDFT_PG_ABEL] = { 1 };
    for (int op = 1; op < nirr; op++) {
        double dot = 0.0;
        for (int64_t p = 0; p < base; p++)
            dot += val[p] * val[op * base + p];
        const double ratio = dot / norm;
        if (!(fabs(fabs(ratio) - 1.0) < _TD_SYM_TOL))
            return -1;
        c[op] = ratio > 0.0 ? 1 : -1;
    }
    for (int r = 0; r < nirr; r++)
        if (!memcmp(c, chi[r], (size_t)nirr * sizeof(int)))
            return r;
    return -1;
}

/* Rotate degenerate MO clusters into pure Abelian irreps when allow_rot is set. */
static void td_sym_classify_mos(const gdft_blas *bl, int nirr, const int chi[GDFT_PG_ABEL][GDFT_PG_ABEL],
    int64_t base, int64_t np, int64_t n, int64_t nmo, const double *eps, int allow_rot,
    double *C_mo, double *val_mo, int *irr) {
    for (int64_t p = 0; p < nmo; p++)
        irr[p] = td_irrep_id(nirr, chi, base, val_mo + p * np);
    if (!allow_rot)
        return;
    for (int64_t p0 = 0; p0 < nmo;) {
        int64_t p1 = p0 + 1;
        while (p1 < nmo && fabs(eps[p1] - eps[p0]) < _TD_SYM_DEGEN)
            p1++;
        const int64_t k = p1 - p0;
        int need = 0;
        for (int64_t q = p0; q < p1; q++)
            if (irr[q] < 0)
                need = 1;
        if (need && k >= 2 && k <= 6) {
            double H[36] = { 0 }, evals[6] = { 0 };
            for (int r = 0; r < nirr; r++) {
                const double wt = (double)(r + 1) * (double)(r + 1);
                for (int64_t a = 0; a < k; a++) {
                    for (int64_t b = a; b < k; b++) {
                        double acc = 0.0;
                        const double *va = val_mo + (p0 + a) * np;
                        const double *vb = val_mo + (p0 + b) * np;
                        for (int64_t pt = 0; pt < base; pt++) {
                            double pa = 0.0, pb = 0.0;
                            for (int g = 0; g < nirr; g++) {
                                pa += (double)chi[r][g] * va[g * base + pt];
                                pb += (double)chi[r][g] * vb[g * base + pt];
                            }
                            acc += pa * pb;
                        }
                        H[a * k + b] += wt * acc / (double)(nirr * nirr);
                    }
                }
            }
            for (int64_t a = 0; a < k; a++)
                for (int64_t b = 0; b < a; b++)
                    H[a * k + b] = H[b * k + a];
            if (gdft_eigh(bl, k, H, evals) == 0) {
                /* gdft_eigh stores eigenvectors as rows of H (H[j * k + a]) */
                const gdft_mark cm_mk = gdft_arena_mark();
                double *c_new = gdft_take((size_t)(n * k) * sizeof(double));
                double *v_new = gdft_take((size_t)(k * np) * sizeof(double));
                if (c_new && v_new) {
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t j = 0; j < k; j++) {
                            double s = 0.0;
                            for (int64_t a = 0; a < k; a++)
                                s += C_mo[r * nmo + p0 + a] * H[j * k + a];
                            c_new[r * k + j] = s;
                        }
                    for (int64_t j = 0; j < k; j++)
                        for (int64_t pt = 0; pt < np; pt++) {
                            double s = 0.0;
                            for (int64_t a = 0; a < k; a++)
                                s += H[j * k + a] * val_mo[(p0 + a) * np + pt];
                            v_new[j * np + pt] = s;
                        }
                    int all_ok = 1;
                    int new_irr[6];
                    for (int64_t j = 0; j < k; j++) {
                        new_irr[j] = td_irrep_id(nirr, chi, base, v_new + j * np);
                        if (new_irr[j] < 0)
                            all_ok = 0;
                    }
                    if (all_ok) {
                        for (int64_t r = 0; r < n; r++)
                            for (int64_t j = 0; j < k; j++)
                                C_mo[r * nmo + p0 + j] = c_new[r * k + j];
                        memcpy(val_mo + p0 * np, v_new, (size_t)(k * np) * sizeof(double));
                        for (int64_t j = 0; j < k; j++)
                            irr[p0 + j] = new_irr[j];
                    }
                }
                gdft_arena_free(cm_mk);
            }
        }
        p0 = p1;
    }
}

/* Partition particle-hole pairs (i, a) into Abelian irrep blocks when !nosymm and |A| > 1. */
int td_sym_setup(td_op *op, int64_t core, int allow_rot, td_sym_blk *sb) {
    memset(sb, 0, sizeof(*sb));
    if (op->job->nosymm || op->o <= 0 || op->v <= 0)
        return 0;
    const gdft_mol *m = op->m;
    const gdft_blas *bl = op->job->bl;
    gdft_pg pg;
    if (!gdft_job_sym_ok(op->job, m->natm) || gdft_pg_find(m->natm, m->sym_z, m->xyz_f, bl, GDFT_PG_TOL, &pg) != 0 || pg.nabel <= 1)
        return 0;
    char names[GDFT_PG_ABEL][4];
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL];
    const int nirr = gdft_pg_irreps(&pg, names, chi);
    if (nirr <= 1)
        return 0;
    const int64_t n = m->nao, base = (int64_t)m->natm * _TD_SYM_PTS, np = base * nirr, nsh = m->xc_basis.nshell;
    const gdft_mark ts_mk = gdft_arena_mark();
    double *pts = gdft_take((size_t)(3 * np) * sizeof(double));
    int64_t *shells = gdft_take((size_t)nsh * sizeof(int64_t));
    double *phi = gdft_take((size_t)(n * np) * sizeof(double));
    double *val_o = gdft_take((size_t)(op->o * np) * sizeof(double));
    double *val_v = gdft_take((size_t)(op->v * np) * sizeof(double));
    int *irr_o = gdft_take((size_t)op->o * sizeof(int));
    int *irr_v = gdft_take((size_t)op->v * sizeof(int));
    if (!pts || !shells || !phi || !val_o || !val_v || !irr_o || !irr_v) {
        gdft_arena_free(ts_mk);
        return 0;
    }
    for (int a = 0; a < m->natm; a++)
        for (int k = 0; k < _TD_SYM_PTS; k++) {
            const double z = 1.0 - 2.0 * ((double)k + 0.5) / _TD_SYM_PTS, ring = sqrt(1.0 - z * z);
            const double angle = 2.39996323 * (double)k, radius = 0.4 + 0.5 * (double)(k % 3);
            const double dir[3] = { ring * cos(angle), ring * sin(angle), z };
            for (int x = 0; x < 3; x++)
                pts[x * np + a * _TD_SYM_PTS + k] = m->xyz_f[3 * a + x] + radius * dir[x];
        }
    for (int g = 1; g < nirr; g++)
        for (int x = 0; x < 3; x++) {
            double mat[3] = { 0.0, 0.0, 0.0 };
            for (int y = 0; y < 3; y++)
                for (int k = 0; k < 3; k++)
                    mat[y] += (double)pg.aop[g][k] * pg.rot[3 * k + x] * pg.rot[3 * k + y];
            double *restrict out = pts + x * np + g * base;
            for (int64_t p = 0; p < base; p++)
                out[p] = pg.ctr[x] + mat[0] * (pts[p] - pg.ctr[0]) + mat[1] * (pts[np + p] - pg.ctr[1])
                    + mat[2] * (pts[2 * np + p] - pg.ctr[2]);
        }
    for (int64_t k = 0; k < nsh; k++)
        shells[k] = k;
    int ok = gdft_xc_bas_eval(&m->xc_basis, pts, np, np, 0, shells, nsh, n, op->nthreads, phi) == 0;
    if (ok) {
        bl->dgemm(101, 112, 111, op->o, np, n, 1.0, op->occ, op->o, phi, np, 0.0, val_o, np);
        bl->dgemm(101, 112, 111, op->v, np, n, 1.0, op->virt, op->v, phi, np, 0.0, val_v, np);
        td_sym_classify_mos(bl, nirr, chi, base, np, n, op->o, op->w->eps + core, allow_rot, op->occ, val_o, irr_o);
        td_sym_classify_mos(bl, nirr, chi, base, np, n, op->v, op->w->eps + m->nocc, allow_rot, op->virt, val_v, irr_v);
        for (int64_t i = 0; i < op->o && ok; i++)
            if (irr_o[i] < 0)
                ok = 0;
        for (int64_t a = 0; a < op->v && ok; a++)
            if (irr_v[a] < 0)
                ok = 0;
    }
    if (ok) {
        int prod[GDFT_PG_ABEL][GDFT_PG_ABEL] = { { 0 } };
        for (int a = 0; a < nirr; a++)
            for (int b = 0; b < nirr; b++)
                for (int r = 0; r < nirr; r++) {
                    int same = 1;
                    for (int g = 0; g < nirr; g++)
                        same &= chi[r][g] == chi[a][g] * chi[b][g];
                    if (same)
                        prod[a][b] = r;
                }
        for (int64_t i = 0; i < op->o; i++)
            for (int64_t a = 0; a < op->v; a++)
                sb->dim[prod[irr_o[i]][irr_v[a]]]++;
        int64_t cur[GDFT_PG_ABEL] = { 0 };
        for (int r = 0; r < nirr; r++) {
            if (sb->dim[r] > 0) {
                sb->idx[r] = malloc((size_t)sb->dim[r] * sizeof(int64_t));
                if (!sb->idx[r])
                    ok = 0;
            }
        }
        if (ok) {
            for (int64_t i = 0; i < op->o; i++)
                for (int64_t a = 0; a < op->v; a++) {
                    const int r = prod[irr_o[i]][irr_v[a]];
                    sb->idx[r][cur[r]++] = i * op->v + a;
                }
            sb->nirr = nirr;
        } else {
            td_sym_free(sb);
        }
    }
    gdft_arena_free(ts_mk);
    return sb->nirr;
}

typedef struct {
    int64_t dim, track, cap, gcap, size, fresh;
    double *gaps, *basis, *img, *imgm;
    double *energy, *coeff, *vecs, *resid, *corr, *q, *work;
    int8_t *pending;
} td_irr_dav;

typedef struct {
    double e;
    double worst;
    double norm;
    int r;
    int64_t s;
} td_root_ref;

static int cmp_root_ref(const void *a, const void *b) {
    const double ea = ((const td_root_ref *)a)->e;
    const double eb = ((const td_root_ref *)b)->e;
    return (ea > eb) - (ea < eb);
}

/* Abelian irrep-blocked Davidson: maintains independent compact subspaces per irrep while batching td_apply calls. */
static int davidson_sym_init_irrep(const td_op *op, const td_sym_blk *sb, int r, int64_t ns, int64_t init_want_r,
    int paired, td_irr_dav *b, int64_t *max_tot_roots) {
        const int64_t d = sb->dim[r];
        if (d <= 0)
        return 0;
                b->dim = d;
        int64_t tr = init_want_r > 0 ? init_want_r : 1;
        if (tr > ns + 2)
            tr = ns + 2;
        if (tr > d)
            tr = d;
        b->track = tr;
        int64_t cap = tr * _TD_SPAN;
        if (cap > d)
            cap = d;
        int64_t gcap = 2 * tr < cap ? 2 * tr : cap;
        b->cap = cap, b->gcap = gcap;
        b->gaps = gdft_take((size_t)d  * sizeof(double));
        b->basis = gdft_take((size_t)(cap * d) * sizeof(double));
        b->img = gdft_take((size_t)(cap * d) * sizeof(double));
        b->imgm = paired ? gdft_take((size_t)(cap * d) * sizeof(double)) : NULL;
        b->energy = gdft_take((size_t)gcap  * sizeof(double));
        b->coeff = gdft_take((size_t)(2 * cap * gcap) * sizeof(double));
        b->vecs = gdft_take((size_t)(2 * gcap * d) * sizeof(double));
        b->resid = gdft_take((size_t)(2 * gcap * d) * sizeof(double));
        b->corr = gdft_take((size_t)(2 * gcap * d) * sizeof(double));
        b->q = gdft_take((size_t)(4 * gcap * cap) * sizeof(double));
        b->work = gdft_take((size_t)(2 * gcap * d) * sizeof(double));
        b->pending = gdft_take((size_t)gcap);
        if (!b->gaps || !b->basis || !b->img || (paired && !b->imgm) || !b->energy || !b->coeff
            || !b->vecs || !b->resid || !b->corr || !b->q || !b->work || !b->pending)
            return -1;
        for (int64_t k = 0; k < d; k++)
            b->gaps[k] = op->gaps[sb->idx[r][k]];
        /* Unit guesses on lowest gaps within this irrep */
        int8_t *u = gdft_take_zeros((size_t)d);
        if (!u)
            return -1;
        int64_t cnt = 0;
        double last_g = 0.0;
        while (cnt < gcap) {
            int64_t best = -1;
            for (int64_t k = 0; k < d; k++)
                if (!u[k] && (best < 0 || b->gaps[k] < b->gaps[best]))
                    best = k;
            if (best < 0 || (cnt >= tr && b->gaps[best] - last_g > _TD_GUESS_TIE))
                break;
            u[best] = 1, last_g = b->gaps[best];
            memset(b->basis + cnt * d, 0, (size_t)d * sizeof(double));
            b->basis[cnt++ * d + best] = 1.0;
        }
        b->size = cnt;
        b->track = cnt;
        b->fresh = 0;
        *max_tot_roots += cnt;
    return 0;
}

static int davidson_sym(td_op *op, const td_sym_blk *sb, int64_t want, int triplet, int paired, td_roots *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("nstates", want);
    const gdft_blas *bl = op->job->bl;
    const int nthreads = op->nthreads;
    const int nirr = sb->nirr;
    const int64_t full_dim = op->o * op->v;
    const int64_t ns = want < full_dim ? want : full_dim;
    const int maxit = op->job->td_maxit > 0 ? op->job->td_maxit : _TD_MAXIT;
    const double resid_tol = op->job->td_conv > 0.0 ? op->job->td_conv : (op->job->td_tol > 0.0 ? op->job->td_tol : _TD_RESID);

    out->energy = malloc((size_t)ns * sizeof(double));
    out->plus = malloc((size_t)(ns * full_dim) * sizeof(double));
    out->minus = paired ? malloc((size_t)(ns * full_dim) * sizeof(double)) : NULL;
    td_irr_dav blk[GDFT_PG_ABEL];
    memset(blk, 0, sizeof(blk));
    const gdft_mark dmark = gdft_arena_mark();
    int status = -1;
    if (!out->energy || !out->plus || (paired && !out->minus))
        goto cleanup;

    /* Count how many of the global lowest (ns + pad) orbital gaps fall in each irrep. */
    int64_t init_want[GDFT_PG_ABEL] = { 0 };
    int64_t global_track = ns + (ns / 2 > _TD_PAD ? ns / 2 : _TD_PAD);
    if (global_track > full_dim)
        global_track = full_dim;
    {
        int8_t *used = gdft_take_zeros((size_t)full_dim);
        int *pair_irr = gdft_take((size_t)full_dim  * sizeof(int));
        if (!used || !pair_irr) {
            goto cleanup;
        }
        for (int r = 0; r < nirr; r++)
            for (int64_t k = 0; k < sb->dim[r]; k++)
                pair_irr[sb->idx[r][k]] = r;
        double last = 0.0;
        int64_t picked = 0;
        while (picked < full_dim) {
            int64_t best = -1;
            for (int64_t k = 0; k < full_dim; k++)
                if (!used[k] && (best < 0 || op->gaps[k] < op->gaps[best]))
                    best = k;
            if (best < 0 || (picked >= global_track && op->gaps[best] - last > _TD_GUESS_TIE))
                break;
            used[best] = 1, last = op->gaps[best];
            init_want[pair_irr[best]]++;
            picked++;
        }
        }

    int64_t max_tot_roots = 0;
    for (int r = 0; r < nirr; r++) {
        if (davidson_sym_init_irrep(op, sb, r, ns, init_want[r], paired, &blk[r], &max_tot_roots) != 0)
            goto cleanup;
    }

    td_root_ref *refs = gdft_take((size_t)(max_tot_roots ? max_tot_roots : 1) * sizeof(*refs));
    double *glob_e = gdft_take((size_t)ns  * sizeof(double));
    double *glob_d = gdft_take((size_t)ns  * sizeof(double));
    if (!refs || !glob_e || !glob_d) {
        goto cleanup;
    }

    for (int it = 0; it < maxit; it++) {
        int64_t nnew_tot = 0;
        for (int r = 0; r < nirr; r++)
            if (blk[r].dim > 0)
                nnew_tot += blk[r].size - blk[r].fresh;
        if (nnew_tot > 0) {
            const gdft_mark am = gdft_arena_mark();
            double *full_in = gdft_take((size_t)(nnew_tot * full_dim) * sizeof(double));
            double *full_sum = gdft_take((size_t)(nnew_tot * full_dim) * sizeof(double));
            double *full_diff = paired ? gdft_take((size_t)(nnew_tot * full_dim) * sizeof(double)) : NULL;
            if (!full_in || !full_sum || (paired && !full_diff)) {
                gdft_arena_free(am);
                goto cleanup;
            }
            int64_t off = 0;
            for (int r = 0; r < nirr; r++) {
                td_irr_dav *b = &blk[r];
                const int64_t nn = b->size - b->fresh;
                if (b->dim > 0 && nn > 0) {
                    gdft_dav_scatter(nn, b->dim, full_dim, sb->idx[r], b->basis + b->fresh * b->dim, full_in + off * full_dim);
                    off += nn;
                }
            }
            if (td_mo_apply(op, nnew_tot, full_in, triplet, paired, full_sum, full_diff)) {
                gdft_arena_free(am);
                goto cleanup;
            }
            off = 0;
            for (int r = 0; r < nirr; r++) {
                td_irr_dav *b = &blk[r];
                const int64_t nn = b->size - b->fresh;
                if (b->dim > 0 && nn > 0) {
                    gdft_dav_gather(nn, b->dim, full_dim, sb->idx[r], full_sum + off * full_dim, b->img + b->fresh * b->dim);
                    if (paired)
                        gdft_dav_gather(nn, b->dim, full_dim, sb->idx[r], full_diff + off * full_dim, b->imgm + b->fresh * b->dim);
                    b->fresh = b->size;
                    off += nn;
                }
            }
            gdft_arena_free(am);
        }

        int64_t nref = 0;
        int64_t sum_size = 0, sum_cap = 0;
        for (int r = 0; r < nirr; r++) {
            td_irr_dav *b = &blk[r];
            if (b->dim <= 0 || b->size <= 0)
                continue;
            sum_size += b->size, sum_cap += b->cap;
            double *plus = b->vecs, *minus = b->vecs + b->gcap * b->dim;
            double *res_p = b->resid, *res_m = b->resid + b->gcap * b->dim;
            double *c_plus = b->coeff, *c_minus = b->coeff + b->cap * b->gcap;
            int dav_rc = paired ? gdft_dav_rpa(bl, b->size, b->dim, b->track, nthreads, b->basis, b->img, b->imgm,
                                      b->energy, c_plus, c_minus, plus, minus, res_p, res_m)
                                : gdft_dav_tda(bl, b->size, b->dim, b->track, nthreads, b->basis, b->img,
                                      b->energy, c_plus, plus, res_p);
            if (dav_rc != 0 && paired && (dav_rc == 1 || dav_rc == 2)) {
                paired = 0;
                for (int r2 = 0; r2 < nirr; r2++) {
                    td_irr_dav *b2 = &blk[r2];
                    if (b2->dim <= 0 || b2->size <= 0)
                        continue;
                    double *m2 = b2->vecs + b2->gcap * b2->dim;
                    double *rm2 = b2->resid + b2->gcap * b2->dim;
                    memset(m2, 0, (size_t)(b2->track * b2->dim) * sizeof(double));
                    memset(rm2, 0, (size_t)(b2->track * b2->dim) * sizeof(double));
                    for (int64_t k = 0; k < b2->size * b2->dim; k++)
                        b2->img[k] = 0.5 * (b2->img[k] + b2->imgm[k]);
                }
                dav_rc = gdft_dav_tda(bl, b->size, b->dim, b->track, nthreads, b->basis, b->img,
                    b->energy, c_plus, plus, res_p);
            }
            if (dav_rc) {
                goto cleanup;
            }
            memset(b->pending, 0, (size_t)b->gcap);
            for (int64_t s = 0; s < b->track; s++) {
                double worst = gdft_scf_max_f(b->dim, res_p + s * b->dim);
                double norm = 0.0;
                const double *restrict rp = res_p + s * b->dim;
                for (int64_t k = 0; k < b->dim; k++)
                    norm += rp[k] * rp[k];
                if (paired) {
                    worst = fmax(worst, gdft_scf_max_f(b->dim, res_m + s * b->dim));
                    const double *restrict rm = res_m + s * b->dim;
                    for (int64_t k = 0; k < b->dim; k++)
                        norm += rm[k] * rm[k];
                }
                refs[nref++] = (td_root_ref) { b->energy[s], worst, sqrt(norm), r, s };
            }
        }
        qsort(refs, (size_t)nref, sizeof(*refs), cmp_root_ref);
        const double e_cut = refs[ns - 1].e;
        int open = 0, probe = 0;
        for (int64_t i = 0; i < nref; i++) {
            td_irr_dav *b = &blk[refs[i].r];
            if (i < ns) {
                glob_e[i] = refs[i].e;
                glob_d[i] = refs[i].worst;
                const int8_t pend = (refs[i].worst > resid_tol && b->size < b->dim) ? 1 : 0;
                b->pending[refs[i].s] = pend;
                open += refs[i].worst > resid_tol;
            } else {
                const int8_t pend = (refs[i].worst > _TD_PROBE && refs[i].e - refs[i].norm < e_cut && b->size < b->dim) ? 1 : 0;
                b->pending[refs[i].s] = pend;
                probe += pend;
            }
        }
        out->unconv = open;
        if (op->job->on_td) {
            const gdft_td_iter info = { .mult = triplet ? 3 : 1, .iter = it + 1, .dim = sum_size, .nnew = nnew_tot,
                .cap = sum_cap, .npair = full_dim, .nroot = (int)ns, .ha = glob_e, .delta = glob_d,
                .tol = resid_tol, .done = !open && !probe };
            op->job->on_td(op->job->td_ctx, &info);
        }
        if (!open && !probe)
            break;
        int64_t added_any = 0;
        for (int r = 0; r < nirr; r++) {
            td_irr_dav *b = &blk[r];
            if (b->dim <= 0 || b->size >= b->dim)
                continue;
            int has_p = 0;
            for (int64_t s = 0; s < b->track; s++)
                has_p |= b->pending[s];
            if (!has_p)
                continue;
            double *res_p = b->resid, *res_m = b->resid + b->gcap * b->dim;
            double *c_plus = b->coeff, *c_minus = b->coeff + b->cap * b->gcap;
            int64_t ncorr = 0, nadd = 0;
            gdft_dav_corr(b->track, b->dim, paired, nthreads, 0.1, b->energy, b->pending, b->gaps,
                res_p, paired ? res_m : NULL, b->corr, &ncorr);
            if (!ncorr)
                continue;
            if (b->size + ncorr > b->cap && b->cap < b->dim) {
                int64_t m = 0, kept = 0;
                for (int side = 0; side < (paired ? 2 : 1); side++)
                    for (int64_t s = 0; s < b->track; s++, m++)
                        for (int64_t j = 0; j < b->size; j++)
                            b->q[m * b->size + j] = (side ? c_minus : c_plus)[j * b->track + s];
                double *kq = b->q + 2 * b->gcap * b->cap;
                if (gdft_dav_orth(bl, m, 0, b->size, nthreads, _TD_ORTH, b->q, NULL, kq, &kept)) {
                    goto cleanup;
                }
                rotate_rows(bl, kq, kept, b->size, b->dim, b->basis, b->work);
                rotate_rows(bl, kq, kept, b->size, b->dim, b->img, b->work);
                if (paired)
                    rotate_rows(bl, kq, kept, b->size, b->dim, b->imgm, b->work);
                b->size = b->fresh = kept;
            }
            if (gdft_dav_orth(bl, ncorr, b->size, b->dim, nthreads, _TD_ORTH, b->corr, b->basis, b->work, &nadd)) {
                goto cleanup;
            }
            if (nadd > b->cap - b->size)
                nadd = b->cap - b->size;
            if (nadd > 0) {
                memcpy(b->basis + b->size * b->dim, b->work, (size_t)(nadd * b->dim) * sizeof(double));
                b->size += nadd;
                added_any += nadd;
            }
        }
        if (!added_any)
            break;
    }

    out->cnt = ns;
    for (int64_t i = 0; i < ns; i++) {
        const int r = refs[i].r;
        const int64_t s = refs[i].s;
        td_irr_dav *b = &blk[r];
        out->energy[i] = refs[i].e;
        gdft_dav_scatter(1, b->dim, full_dim, sb->idx[r], b->vecs + s * b->dim, out->plus + i * full_dim);
        if (paired)
            gdft_dav_scatter(1, b->dim, full_dim, sb->idx[r], b->vecs + (b->gcap + s) * b->dim,
                out->minus + i * full_dim);
    }
    status = 0;
cleanup:
    gdft_arena_free(dmark);
    return status;
}

/* rotatory strength of one a.u. of <0|r|n> . <0|r x nabla|n> / 2 in 1e-40 erg esu cm / gauss */
static const double _TD_PI = 3.14159265358979323846;
static const double _ROT_CGS = 235.7218;

/* <0|O|n> for the three components of an AO operator: X+Y amplitudes for hermitian ones, X-Y for the others */
static int contract3(const td_op *op, const double *ints, int trans, int64_t cnt, const double *amps, double *out) {
    return gdft_exg_tmom(op->job->bl, op->n, op->o, op->v, cnt, op->nthreads, op->occ, op->virt, ints, trans, amps,
        (double)M_SQRT2, out);
}

static void state_stren(gdft_state *st) {
    double len2 = 0.0, vel2 = 0.0, mag2 = 0.0, dot = 0.0;
    const double w = (double)st->ha;
    for (int k = 0; k < 3; k++) {
        len2 += st->dip[k] * st->dip[k];
        vel2 += st->vel[k] * st->vel[k];
        mag2 += st->mag[k] * st->mag[k];
        dot += st->vel[k] * st->mag[k];
        st->rot_len[k] = 3.0 * _ROT_CGS * st->dip[k] * st->mag[k];
        st->rot_vel[k] = w > 0.0 ? 3.0 * _ROT_CGS * st->vel[k] * st->mag[k] / w : 0.0;
    }
    st->osc = (2.0 / 3.0) * w * len2;
    st->oscv = w > 0.0 ? (2.0 / 3.0) * vel2 / w : 0.0;
    const double norm = sqrt(vel2 * mag2);
    const double cosine = norm > 1e-8 ? fmax(-1.0, fmin(1.0, dot / norm)) : 0.0;
    st->em_angle = acos(cosine) * (double)(180.0 / _TD_PI);
}

/* transition moments of the singlet states, with the origin at the center of nuclear charge */
static void state_moms(const td_op *op, const td_roots *r, gdft_state *const *states) {
    const gdft_job *job = op->job;
    const gdft_mol *m = op->m;
    if (!job->ci->r || !r->cnt)
        return;
    const int64_t n = op->n, nn = n * n, cnt = r->cnt;
    const int chiral = job->ci->irp && job->ci->rxp;
    const gdft_mark sm_mk = gdft_arena_mark();
    double *env = gdft_take((size_t)m->env_len * sizeof(double));
    if (!env)
        return;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    double total = 0.0, ctr[3] = { 0.0, 0.0, 0.0 };
    for (int a = 0; a < m->natm; a++) {
        total += m->zval[a];
        for (int k = 0; k < 3; k++)
            ctr[k] += m->zval[a] * m->xyz_d[3 * a + k];
    }
    /* libcint reads the common origin at env[1..3] */
    for (int k = 0; k < 3; k++)
        env[1 + k] = ctr[k] / total;
    double *dip = gdft_vec_ints(job->ci->r, m, env, 3, op->nthreads);
    double *nabla = gdft_vec_ints(job->ci->ipovlp, m, env, 3, op->nthreads);
    double *rxp = chiral ? gdft_vec_ints(job->ci->rxp, m, env, 3, op->nthreads) : NULL;
    double *irp = chiral ? gdft_vec_ints(job->ci->irp, m, env, 9, op->nthreads) : NULL;
    double *sym = gdft_take((size_t)(6 * nn) * sizeof(double));
    double *mom = gdft_take_zeros((size_t)(15 * cnt) * sizeof(double));
    const double *minus = r->minus ? r->minus : r->plus;
    int ok = dip && nabla && sym && mom && (!chiral || (rxp && irp));
    /* <i|nabla a> is the transpose of the bra derivative <nabla i|a> */
    ok = ok && !contract3(op, dip, 0, cnt, r->plus, mom) && !contract3(op, nabla, 1, cnt, minus, mom + 3 * cnt);
    if (ok && chiral) {
        static const int PAIR[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int c = 0; c < 6; c++) {
            const double *ab = irp + (3 * PAIR[c][0] + PAIR[c][1]) * nn, *ba = irp + (3 * PAIR[c][1] + PAIR[c][0]) * nn;
            for (int64_t e = 0; e < nn; e++)
                sym[c * nn + e] = ab[e] + ba[e];
        }
        ok = !contract3(op, rxp, 0, cnt, minus, mom + 6 * cnt) && !contract3(op, sym, 0, cnt, minus, mom + 9 * cnt) && !contract3(op, sym + 3 * nn, 0, cnt, minus, mom + 12 * cnt);
    }
    for (int64_t s = 0; s < cnt && ok; s++) {
        gdft_state *st = states[s];
        if (!st)
            continue;
        for (int k = 0; k < 3; k++) {
            st->dip[k] = mom[3 * s + k], st->vel[k] = mom[3 * (cnt + s) + k];
            st->mag[k] = mom[3 * (2 * cnt + s) + k];
            st->quad[k] = mom[3 * (3 * cnt + s) + k], st->quad[3 + k] = mom[3 * (4 * cnt + s) + k];
        }
        state_stren(st);
    }
    free(dip), free(nabla), free(rxp), free(irp);
    gdft_arena_free(sm_mk);
}

static void state_lbls(const td_op *op, const td_roots *r, gdft_state *const *states) {
    const gdft_mark nm_mk = gdft_arena_mark();
    char (*names)[8] = gdft_take_zeros((size_t)(r->cnt ? r->cnt : 1) * sizeof(*names));
    if (!names)
        return;
    if (r->cnt && !gdft_sym_lbls(op->m, op->job->bl, op->occ, op->virt, op->o, op->v, r->cnt, r->plus, op->nthreads, names))
        for (int64_t s = 0; s < r->cnt; s++)
            if (states[s])
                memcpy(states[s]->sym, names[s], sizeof(*names));
    gdft_arena_free(nm_mk);
}

/* the Z-vector and the densities of a frozen-core gradient span every occupied orbital, so the amplitudes are
 * padded with empty core rows */
static int core_grad(const td_op *op, const double *x, const double *y, int triplet, int paired, double *grad) {
    const int64_t core = op->job->nfrozen, dim = (core + op->o) * op->v, at = core * op->v;
    td_op full;
    const gdft_mark cg_mk = gdft_arena_mark();
    double *wide = gdft_take_zeros((size_t)(2 * dim) * sizeof(double));
    int status = !wide || td_op_init(&full, op->w, op->job, op->m, op->grid, op->cap, 0);
    if (!status) {
        full.core = core;
        memcpy(wide + at, x, (size_t)(op->o * op->v) * sizeof(double));
        memcpy(wide + dim + at, y, (size_t)(op->o * op->v) * sizeof(double));
        status = td_grad(&full, wide, wide + dim, triplet, paired, grad);
    }
    if (wide)
        td_op_free(&full);
    gdft_arena_free(cg_mk);
    return status;
}

/* gradient of the root's excitation energy, added to the ground-state gradient already in res->grad */
static int root_grad(td_op *op, int paired, const td_roots *r, int64_t at, int triplet, gdft_res *res) {
    const int64_t dim = op->o * op->v;
    const gdft_mark rg_mk = gdft_arena_mark();
    double *x = gdft_take((size_t)(2 * dim) * sizeof(double));
    if (!x)
        return -1;
    double *y = x + dim;
    const double *plus = r->plus + at * dim, *minus = paired ? r->minus + at * dim : plus;
    for (int64_t k = 0; k < dim; k++)
        x[k] = 0.5 * (plus[k] + minus[k]), y[k] = 0.5 * (plus[k] - minus[k]);
    const int status = op->job->nfrozen ? core_grad(op, x, y, triplet, paired, res->grad)
                                        : td_grad(op, x, y, triplet, paired, res->grad);
    gdft_arena_free(rg_mk);
    return status;
}

static int td_solve_op(td_op *op, const gdft_job *job, int64_t core, int paired, gdft_res *res, double *x_out,
    double *y_out) {
    const int64_t o = op->o, v = op->v, dim = o * v;
    int64_t want = job->nstates > 0 ? job->nstates : GDFT_NSTATES;
    if (job->root > want)
        want = job->root;
    const int use_sym = op->sym_blk.nirr > 1;
    td_roots roots[2] = { { 0 }, { 0 } };
    int status = 0;
    for (int mult = 0; mult < 2 && !status; mult++) {
        if (job->mult != GDFT_BOTH && (int)job->mult != mult)
            continue;
        status = use_sym ? davidson_sym(op, &op->sym_blk, want, mult, paired, &roots[mult])
                         : davidson(op, want, mult, paired, &roots[mult]);
    }
    if (!status) {
        /* both multiplicities are listed together by energy */
        int64_t at[2] = { 0, 0 }, total = roots[0].cnt + roots[1].cnt, kept = 0;
        const gdft_mark sl_mk = gdft_arena_mark();
    gdft_state **slot = gdft_take_zeros((size_t)(2 * (total ? total : 1)) * sizeof(*slot));
        if (!slot)
            status = -1;
        for (int64_t s = 0; s < total && !status; s++) {
            const int mult = at[0] >= roots[0].cnt || (at[1] < roots[1].cnt && roots[1].energy[at[1]] < roots[0].energy[at[0]]);
            const int64_t r = at[mult]++;
            if (!res->states || kept >= res->state_cap)
                continue;
            gdft_state *st = &res->states[kept++];
            memset(st, 0, sizeof(*st));
            st->em_angle = 90.0;
            snprintf(st->sym, sizeof(st->sym), "?Sym");
            st->ha = (double)roots[mult].energy[r];
            st->mult = mult ? 3 : 1;
            slot[mult * total + r] = st;
            const double cut = job->td_print_cut > 0.0 ? job->td_print_cut : GDFT_EXC_CUT;
            const double *vp = roots[mult].plus + r * dim;
            const double *vm = paired && roots[mult].minus ? roots[mult].minus + r * dim : vp;
            list_pairs(core, o, v, vp, paired ? roots[mult].minus + r * dim : NULL, cut, st);
            if (x_out || y_out) {
                const double inv_s2 = 0.70710678118654752440;
                const int64_t slot_idx = kept - 1;
                double *xk = x_out ? x_out + slot_idx * dim : NULL;
                double *yk = y_out ? y_out + slot_idx * dim : NULL;
                for (int64_t e = 0; e < dim; e++) {
                    if (xk)
                        xk[e] = inv_s2 * 0.5 * (vp[e] + vm[e]);
                    if (yk)
                        yk[e] = paired ? inv_s2 * 0.5 * (vp[e] - vm[e]) : 0.0;
                }
            }
        }
        if (!status) {
            res->n_ex = (int)kept;
            res->td_unconv = roots[0].unconv + roots[1].unconv;
            res->has_osc = job->ci->r != 0;
            state_moms(op, &roots[0], slot);
            for (int mult = 0; mult < 2 && !job->nosymm; mult++)
                state_lbls(op, &roots[mult], slot + mult * total);
        }
        gdft_arena_free(sl_mk);
    }
    if (!status && job->root > 0) {
        /* the root counts through both multiplicities in energy order */
        int64_t at[2] = { 0, 0 }, total = roots[0].cnt + roots[1].cnt;
        int mult = 0;
        status = job->root > total;
        for (int s = 0; s < job->root && !status; s++) {
            mult = at[0] >= roots[0].cnt || (at[1] < roots[1].cnt && roots[1].energy[at[1]] < roots[0].energy[at[0]]);
            at[mult]++;
        }
        if (!status) {
            res->energy_root = res->energy + (double)roots[mult].energy[at[mult] - 1];
            if (res->grad && !res->td_unconv && !op->is_ris)
                status = root_grad(op, paired, &roots[mult], at[mult] - 1, mult, res);
        }
    }
    for (int mult = 0; mult < 2; mult++)
        free(roots[mult].energy), free(roots[mult].plus), free(roots[mult].minus);
    return status;
}

int td_solve_roots(td_op *op, int64_t want, int triplet, int paired, double *energy, double *x_out, double *y_out) {
    if (!op || want <= 0 || !energy || !x_out)
        return -1;
    const int64_t dim = op->o * op->v;
    td_roots r = { 0 };
    const int use_sym = op->sym_blk.nirr > 1;
    int status = use_sym ? davidson_sym(op, &op->sym_blk, want, triplet, paired, &r)
                         : davidson(op, want, triplet, paired, &r);
    if (!status && r.cnt < want)
        status = -1;
    if (!status) {
        for (int64_t k = 0; k < want; k++) {
            energy[k] = r.energy[k];
            const double *p = r.plus + k * dim;
            const double *m = paired && r.minus ? r.minus + k * dim : p;
            double *xk = x_out + k * dim;
            double *yk = y_out ? y_out + k * dim : NULL;
            for (int64_t e = 0; e < dim; e++) {
                xk[e] = 0.5 * (p[e] + m[e]);
                if (yk)
                    yk[e] = 0.5 * (p[e] - m[e]);
            }
        }
    }
    free(r.energy), free(r.plus), free(r.minus);
    return status ? -1 : 0;
}


/* Unrestricted TDA / TDDFT (Casida 1995; Hirata & Head-Gordon 1999) via matrix-free Davidson. */
typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    int64_t n, nmo, np, nc, cap;
    int64_t o[2], v[2], dim_s[2], dim;
    int nthreads;
    double hyb, hyb_lr;
    double *occ[2], *virt[2], *gaps;
    td_kern kern;
    double *umap; /* (2*nc, 2*nc, np) */
} utd_op;

static void utd_op_free(utd_op *u) {
    td_kern_free(&u->kern);
    free(u->umap);
    free(u->occ[0]), free(u->occ[1]), free(u->virt[0]), free(u->virt[1]), free(u->gaps);
    memset(u, 0, sizeof(*u));
}

static int utd_op_init(utd_op *u, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_grid *grid, int64_t cap, int64_t core) {
    memset(u, 0, sizeof(*u));
    u->w = w, u->job = job, u->m = m, u->grid = grid, u->cap = cap;
    u->n = w->n, u->nmo = w->nmo, u->nthreads = job->nthreads;
    u->hyb = (double)job->func->hyb_x, u->hyb_lr = (double)job->func->hyb_lr;
    for (int s = 0; s < 2; s++) {
        u->o[s] = m->nel[s] - core;
        u->v[s] = w->nmo - m->nel[s];
        if (u->o[s] < 0)
            u->o[s] = 0;
        if (u->v[s] < 0)
            u->v[s] = 0;
        u->dim_s[s] = u->o[s] * u->v[s];
    }
    u->dim = u->dim_s[0] + u->dim_s[1];
    if (u->dim <= 0 || !w->dfb || !w->Ds_f)
        return -1;
    u->gaps = malloc((size_t)u->dim * sizeof(double));
    if (!u->gaps)
        return -1;
    for (int s = 0; s < 2; s++) {
        const int64_t os = u->o[s], vs = u->v[s], nocc = m->nel[s];
        const double *Cs = w->C_f + s * w->n * w->nmo;
        const double *es = w->eps + s * w->nmo;
        if (os > 0) {
            u->occ[s] = malloc((size_t)(u->n * os) * sizeof(double));
            if (!u->occ[s])
                return -1;
            for (int64_t r = 0; r < u->n; r++)
                for (int64_t i = 0; i < os; i++)
                    u->occ[s][r * os + i] = Cs[r * w->nmo + core + i];
        }
        if (vs > 0) {
            u->virt[s] = malloc((size_t)(u->n * vs) * sizeof(double));
            if (!u->virt[s])
                return -1;
            for (int64_t r = 0; r < u->n; r++)
                for (int64_t a = 0; a < vs; a++)
                    u->virt[s][r * vs + a] = Cs[r * w->nmo + nocc + a];
        }
        double *gs = u->gaps + (s ? u->dim_s[0] : 0);
        for (int64_t i = 0; i < os; i++)
            for (int64_t a = 0; a < vs; a++)
                gs[i * vs + a] = es[nocc + a] - es[core + i];
    }
    if (job->func->is_dft) {
        const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
        const int64_t nc = job->func->level == 2 ? 5 : (job->func->level ? 4 : 1);
        u->np = np, u->nc = nc;
        const gdft_mark km = gdft_arena_mark();
        double *fields = gdft_take((size_t)(10 * np) * sizeof(double));
        double *rho = gdft_take_zeros((size_t)(2 * np) * sizeof(double));
        double *ground = gdft_take_zeros((size_t)(6 * np) * sizeof(double));
        double *tau = job->func->level == 2 ? gdft_take_zeros((size_t)(2 * np) * sizeof(double)) : NULL;
        u->umap = malloc((size_t)(4 * nc * nc * np) * sizeof(double));
        int st = !fields || !rho || !ground || (job->func->level == 2 && !tau) || !u->umap;
        if (!st)
            st = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, 2, job->func->level, w->Ds_f, u->nthreads, fields);
        if (!st) {
            for (int s = 0; s < 2; s++) {
                const double *fs = fields + s * 5 * np;
                for (int64_t p = 0; p < np; p++) {
                    rho[s * np + p] = fs[p];
                    if (tau)
                        tau[s * np + p] = fs[4 * np + p];
                    for (int x = 0; x < 3 && nc > 1; x++)
                        ground[(s * 3 + x) * np + p] = fs[(1 + x) * np + p];
                }
            }
            st = td_kern_make_mgga(&job->func->fxc, np, rho, ground, tau, u->nthreads, &u->kern);
        }
        if (!st)
            st = td_kern_map(&u->kern, ground, np, nc, 2, 1.0, u->nthreads, u->umap);
        gdft_arena_free(km);
        if (st)
            return -1;
    }
    return 0;
}

static int utd_apply(const utd_op *u, int64_t cnt, const double *vecs, double *sum, double *diff) {
    GDFT_SPAN_FN("excited");
    const int paired = (diff != NULL);
    const gdft_blas *bl = u->job->bl;
    const gdft_wfn *w = u->w;
    const int64_t n = u->n, nn = n * n, dim = u->dim, da = u->dim_s[0], db = u->dim_s[1];
    const int64_t oa = u->o[0], va = u->v[0], ob = u->o[1], vb = u->v[1];
    const int with_k = u->hyb != 0.0 || (u->hyb_lr != 0.0 && w->df_lr.store != NULL);
    const int with_xc = u->job->func->is_dft;
    const gdft_mark am = gdft_arena_mark();
    double *sym = gdft_take((size_t)(u->cap * nn) * sizeof(double));
    double *coul = gdft_take((size_t)(u->cap * nn) * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *left_a = da > 0 ? gdft_take((size_t)(u->cap * oa * n) * sizeof(double)) : NULL;
    double *left_b = db > 0 ? gdft_take((size_t)(u->cap * ob * n) * sizeof(double)) : NULL;
    double *right_a = (with_k && da > 0) ? gdft_take((size_t)(u->cap * n * oa) * sizeof(double)) : NULL;
    double *right_b = (with_k && db > 0) ? gdft_take((size_t)(u->cap * n * ob) * sizeof(double)) : NULL;
    double *ex_a = (with_k && da > 0) ? gdft_take((size_t)(u->cap * nn) * sizeof(double)) : NULL;
    double *ex_b = (with_k && db > 0) ? gdft_take((size_t)(u->cap * nn) * sizeof(double)) : NULL;
    double *ex_lr = (with_k && u->hyb_lr != 0.0 && w->df_lr.store) ? gdft_take((size_t)(u->cap * nn) * sizeof(double)) : NULL;
    double *sym_s = with_xc ? gdft_take((size_t)(2 * u->cap * nn) * sizeof(double)) : NULL;
    double *fx_ao = with_xc ? gdft_take((size_t)(2 * u->cap * nn) * sizeof(double)) : NULL;
    double *mo_j = gdft_take((size_t)(u->cap * dim) * sizeof(double));
    double *mo_k = with_k ? gdft_take_zeros((size_t)(u->cap * dim) * sizeof(double)) : NULL;
    double *mo_kt = (with_k && paired) ? gdft_take_zeros((size_t)(u->cap * dim) * sizeof(double)) : NULL;
    double *mo_xc = with_xc ? gdft_take_zeros((size_t)(u->cap * dim) * sizeof(double)) : NULL;
    int st = !sym || !coul || !tmp || !mo_j || (da > 0 && !left_a) || (db > 0 && !left_b)
        || (with_k && ((da > 0 && (!right_a || !ex_a)) || (db > 0 && (!right_b || !ex_b)) || !mo_k || (paired && !mo_kt)))
        || (with_k && u->hyb_lr != 0.0 && w->df_lr.store && !ex_lr)
        || (with_xc && (!sym_s || !fx_ao || !mo_xc));
    for (int64_t first = 0; first < cnt && !st; first += u->cap) {
        const int64_t len = cnt - first < u->cap ? cnt - first : u->cap;
        const double *x = vecs + first * dim;
        memset(sym, 0, (size_t)(len * nn) * sizeof(double));
        if (with_xc)
            memset(sym_s, 0, (size_t)(2 * len * nn) * sizeof(double));
        for (int64_t c = 0; c < len; c++) {
            const double *xc = x + c * dim;
            double *sc = sym + c * nn;
            if (da > 0) {
                bl->dgemm(101, 111, 112, oa, n, va, 1.0, xc, va, u->virt[0], va, 0.0, left_a + c * oa * n, n);
                if (right_a) {
                    const double *la = left_a + c * oa * n;
                    double *ra = right_a + c * n * oa;
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t i = 0; i < oa; i++)
                            ra[r * oa + i] = la[i * n + r];
                }
                bl->dgemm(101, 111, 111, n, n, oa, 1.0, u->occ[0], oa, left_a + c * oa * n, n, 0.0, tmp, n);
                double *sa = with_xc ? sym_s + c * nn : NULL;
                for (int64_t p_i = 0; p_i < n; p_i++)
                    for (int64_t q_i = 0; q_i < n; q_i++) {
                        const double val = 0.5 * (tmp[p_i * n + q_i] + tmp[q_i * n + p_i]);
                        sc[p_i * n + q_i] += val;
                        if (sa)
                            sa[p_i * n + q_i] = val;
                    }
            }
            if (db > 0) {
                bl->dgemm(101, 111, 112, ob, n, vb, 1.0, xc + da, vb, u->virt[1], vb, 0.0, left_b + c * ob * n, n);
                if (right_b) {
                    const double *lb = left_b + c * ob * n;
                    double *rb = right_b + c * n * ob;
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t i = 0; i < ob; i++)
                            rb[r * ob + i] = lb[i * n + r];
                }
                bl->dgemm(101, 111, 111, n, n, ob, 1.0, u->occ[1], ob, left_b + c * ob * n, n, 0.0, tmp, n);
                double *sb = with_xc ? sym_s + (len + c) * nn : NULL;
                for (int64_t p_i = 0; p_i < n; p_i++)
                    for (int64_t q_i = 0; q_i < n; q_i++) {
                        const double val = 0.5 * (tmp[p_i * n + q_i] + tmp[q_i * n + p_i]);
                        sc[p_i * n + q_i] += val;
                        if (sb)
                            sb[p_i * n + q_i] = val;
                    }
            }
        }
        gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, sym, len, NULL, coul, u->nthreads);
        if (with_k) {
            for (int s = 0; s < 2 && !st; s++) {
                const int64_t os = u->o[s], ds = u->dim_s[s];
                double *exs = s ? ex_b : ex_a;
                const double *rs = s ? right_b : right_a;
                if (ds <= 0)
                    continue;
                memset(exs, 0, (size_t)(len * nn) * sizeof(double));
                if (u->hyb != 0.0) {
                    st = gdft_df_tk_store(bl, w->dfb, w->df.nfit, n, u->occ[s], os, rs, len, 32, exs, u->nthreads);
                    if (!st)
                        for (int64_t e = 0; e < len * nn; e++)
                            exs[e] *= u->hyb;
                }
                if (!st && u->hyb_lr != 0.0 && w->df_lr.store) {
                    st = gdft_df_tk_store(bl, w->df_lr.store, w->df_lr.nfit, n, u->occ[s], os, rs, len, 32, ex_lr, u->nthreads);
                    if (!st)
                        for (int64_t e = 0; e < len * nn; e++)
                            exs[e] += u->hyb_lr * ex_lr[e];
                }
            }
        }
        if (!st && with_xc) {
            st = gdft_xc_resp_ao(&u->m->xc_basis, &u->grid->xc_grid, bl, u->job->func->level, 2, len,
                sym_s, u->umap, u->nthreads, len, fx_ao);
            for (int64_t c = 0; c < len; c++) {
                if (da > 0) {
                    bl->dgemm(101, 112, 111, oa, n, n, 1.0, u->occ[0], oa, fx_ao + c * nn, n, 0.0, tmp, n);
                    bl->dgemm(101, 111, 111, oa, va, n, 1.0, tmp, n, u->virt[0], va, 0.0, mo_xc + c * dim, va);
                }
                if (db > 0) {
                    bl->dgemm(101, 112, 111, ob, n, n, 1.0, u->occ[1], ob, fx_ao + (len + c) * nn, n, 0.0, tmp, n);
                    bl->dgemm(101, 111, 111, ob, vb, n, 1.0, tmp, n, u->virt[1], vb, 0.0, mo_xc + c * dim + da, vb);
                }
            }
        }
        if (st)
            break;
        for (int64_t c = 0; c < len; c++) {
            for (int s = 0; s < 2; s++) {
                const int64_t os = u->o[s], vs = u->v[s], off = s ? da : 0;
                if (os <= 0 || vs <= 0)
                    continue;
                bl->dgemm(101, 112, 111, os, n, n, 1.0, u->occ[s], os, coul + c * nn, n, 0.0, tmp, n);
                bl->dgemm(101, 111, 111, os, vs, n, 1.0, tmp, n, u->virt[s], vs, 0.0, mo_j + c * dim + off, vs);
                if (with_k) {
                    const double *exs = (s ? ex_b : ex_a) + c * nn;
                    bl->dgemm(101, 112, 111, os, n, n, 1.0, u->occ[s], os, exs, n, 0.0, tmp, n);
                    bl->dgemm(101, 111, 111, os, vs, n, 1.0, tmp, n, u->virt[s], vs, 0.0, mo_k + c * dim + off, vs);
                    if (paired) {
                        bl->dgemm(101, 112, 112, os, n, n, 1.0, u->occ[s], os, exs, n, 0.0, tmp, n);
                        bl->dgemm(101, 111, 111, os, vs, n, 1.0, tmp, n, u->virt[s], vs, 0.0, mo_kt + c * dim + off, vs);
                    }
                }
            }
        }
        const double cx = with_k ? 1.0 : 0.0;
        if (!paired) {
            gdft_mo_comb(len, dim, u->nthreads, u->gaps, x, 1.0, mo_j, -cx, mo_k, 0.0, NULL, 1.0, mo_xc,
                sum + first * dim);
        } else {
            gdft_mo_comb(len, dim, u->nthreads, u->gaps, x, 2.0, mo_j, -cx, mo_k, -cx, mo_kt, 2.0, mo_xc,
                sum + first * dim);
            if (diff)
                gdft_mo_comb(len, dim, u->nthreads, u->gaps, x, 0.0, NULL, -cx, mo_k, cx, mo_kt, 0.0, NULL,
                    diff + first * dim);
        }
    }
    gdft_arena_free(am);
    return st ? -1 : 0;
}

static int utd_tda_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    return utd_apply((const utd_op *)vctx, nvec, x, ax, NULL);
}

static int gdft_utd_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int paired,
    gdft_res *res, double *x_out, double *y_out) {
    GDFT_SPAN_FN("excited");
    const int64_t core = job->nfrozen;
    utd_op u;
    if (utd_op_init(&u, w, job, m, grid, _TD_OPCAP, core)) {
        utd_op_free(&u);
        return -1;
    }
    const gdft_blas *bl = job->bl;
    const int nthreads = u.nthreads;
    const int64_t dim = u.dim, want = job->nstates > 0 ? job->nstates : 3;
    const int64_t ns = want < dim ? want : dim;
    int64_t track = ns + (ns / 2 > _TD_PAD ? ns / 2 : _TD_PAD);
    if (track > dim)
        track = dim;
    int64_t cap = track * _TD_SPAN;
    if (cap > dim)
        cap = dim;
    int64_t gcap = 2 * track < cap ? 2 * track : cap;
    const gdft_mark am = gdft_arena_mark();
    double *basis = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *img = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *imgm = paired ? gdft_take((size_t)(cap * dim) * sizeof(double)) : NULL;
    double *energy = gdft_take((size_t)gcap * sizeof(double));
    double *coeff = gdft_take((size_t)(2 * cap * gcap) * sizeof(double));
    double *vecs = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *resid = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *corr = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *q = gdft_take((size_t)(4 * gcap * cap) * sizeof(double));
    double *work = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    int8_t *pending = gdft_take((size_t)gcap);
    int8_t *used = gdft_take_zeros((size_t)dim);
    int status = -1;
    if (!basis || !img || (paired && !imgm) || !energy || !coeff || !vecs || !resid || !corr || !q || !work || !pending || !used)
        goto done;
    memset(basis, 0, (size_t)(cap * dim) * sizeof(double));
    int64_t size = 0;
    double last = 0.0;
    while (size < gcap) {
        int64_t best = -1;
        for (int64_t k = 0; k < dim; k++)
            if (!used[k] && (best < 0 || u.gaps[k] < u.gaps[best]))
                best = k;
        if (best < 0 || (size >= track && u.gaps[best] - last > _TD_GUESS_TIE))
            break;
        used[best] = 1, last = u.gaps[best];
        basis[size++ * dim + best] = 1.0;
    }
    if (!size)
        goto done;
    track = size;
    int64_t fresh = 0;
    double *plus = vecs, *minus = vecs + gcap * dim, *res_p = resid, *res_m = resid + gcap * dim;
    double *c_plus = coeff, *c_minus = coeff + cap * gcap;
    const int maxit = job->td_maxit > 0 ? job->td_maxit : _TD_MAXIT;
    const double resid_tol = job->td_conv > 0.0 ? job->td_conv : (job->td_tol > 0.0 ? job->td_tol : _TD_RESID);
    int open = 0;
    if (!paired) {
        const gdft_dav_cfg cfg = {
            .nroots = ns,
            .ntrack = track,
            .maxsub = cap,
            .maxit = maxit,
            .tol = resid_tol,
            .precond_flr = 0.1,
            .orth_tol = _TD_ORTH,
            .probe_tol = _TD_PROBE,
            .use_max_norm = 1,
            .nthreads = nthreads,
        };
        int nconv = 0;
        if (gdft_krylov_davidson(bl, dim, utd_tda_matvec, &u, u.gaps, basis, size, &cfg,
                energy, plus, NULL, &nconv))
            goto done;
        open = (int)ns - nconv;
        track = ns;
    } else
    for (int it = 0; it < maxit; it++) {
        const int64_t nnew = size - fresh;
        if (nnew > 0 && utd_apply(&u, nnew, basis + fresh * dim, img + fresh * dim, imgm + fresh * dim))
            goto done;
        fresh = size;
        if (paired ? gdft_dav_rpa(bl, size, dim, track, nthreads, basis, img, imgm, energy, c_plus, c_minus, plus,
                         minus, res_p, res_m)
                   : gdft_dav_tda(bl, size, dim, track, nthreads, basis, img, energy, c_plus, plus, res_p))
            goto done;
        int64_t skip = 0;
        if (paired) {
            while (skip < track && energy[skip] < _TD_POS_EIG)
                skip++;
            if (skip > track - 1)
                skip = track - 1;
        }
        const int64_t end_s = (skip + ns < track) ? (skip + ns) : track;
        open = 0;
        for (int64_t s = 0; s < skip; s++)
            pending[s] = 0;
        for (int64_t s = skip; s < end_s; s++) {
            double worst = gdft_scf_max_f(dim, res_p + s * dim);
            if (paired)
                worst = fmax(worst, gdft_scf_max_f(dim, res_m + s * dim));
            pending[s] = worst > resid_tol;
            open += pending[s];
        }
        int probe = 0;
        for (int64_t s = end_s; s < track; s++) {
            double worst = gdft_scf_max_f(dim, res_p + s * dim);
            double norm = 0.0;
            const double *restrict rp = res_p + s * dim;
            for (int64_t k = 0; k < dim; k++)
                norm += rp[k] * rp[k];
            if (paired) {
                worst = fmax(worst, gdft_scf_max_f(dim, res_m + s * dim));
                const double *restrict rm = res_m + s * dim;
                for (int64_t k = 0; k < dim; k++)
                    norm += rm[k] * rm[k];
            }
            pending[s] = worst > _TD_PROBE && energy[s] - sqrt(norm) < energy[end_s - 1];
            probe += pending[s];
        }
        if ((!open && !probe) || size >= dim)
            break;
        int64_t ncorr = 0, nadd = 0;
        gdft_dav_corr(track, dim, paired, nthreads, 0.1, energy, pending, u.gaps, res_p, paired ? res_m : NULL, corr,
            &ncorr);
        if (!ncorr)
            break;
        if (size + ncorr > cap && cap < dim) {
            int64_t mm = 0, kept = 0;
            for (int side = 0; side < (paired ? 2 : 1); side++)
                for (int64_t s = 0; s < track; s++, mm++)
                    for (int64_t r = 0; r < size; r++)
                        q[mm * size + r] = (side ? c_minus : c_plus)[r * track + s];
            double *kq = q + 2 * gcap * cap;
            if (gdft_dav_orth(bl, mm, 0, size, nthreads, _TD_ORTH, q, NULL, kq, &kept))
                goto done;
            rotate_rows(bl, kq, kept, size, dim, basis, work);
            rotate_rows(bl, kq, kept, size, dim, img, work);
            if (paired)
                rotate_rows(bl, kq, kept, size, dim, imgm, work);
            size = fresh = kept;
        }
        if (gdft_dav_orth(bl, ncorr, size, dim, nthreads, _TD_ORTH, corr, basis, work, &nadd))
            goto done;
        if (nadd > cap - size)
            nadd = cap - size;
        if (!nadd)
            break;
        memcpy(basis + size * dim, work, (size_t)(nadd * dim) * sizeof(double));
        size += nadd;
    }
    /* Dipole transition moments & oscillator strengths */
    double *dip_ao = job->ci->r ? gdft_vec_ints(job->ci->r, m, m->env, 3, nthreads) : NULL;
    double *dip_mo = dip_ao ? gdft_take((size_t)(3 * dim) * sizeof(double)) : NULL;
    double *dtmp = dip_ao ? gdft_take((size_t)(u.n * u.n) * sizeof(double)) : NULL;
    if (dip_ao && dip_mo && dtmp) {
        for (int k = 0; k < 3; k++) {
            const double *rk = dip_ao + k * u.n * u.n;
            for (int s = 0; s < 2; s++) {
                const int64_t os = u.o[s], vs = u.v[s], off = s ? u.dim_s[0] : 0;
                if (os <= 0 || vs <= 0)
                    continue;
                bl->dgemm(101, 112, 111, os, u.n, u.n, 1.0, u.occ[s], os, rk, u.n, 0.0, dtmp, u.n);
                bl->dgemm(101, 111, 111, os, vs, u.n, 1.0, dtmp, u.n, u.virt[s], vs, 0.0, dip_mo + k * dim + off, vs);
            }
        }
    }
    int64_t skip_out = 0;
    if (paired) {
        while (skip_out < track && energy[skip_out] < _TD_POS_EIG)
            skip_out++;
        if (skip_out > track - 1)
            skip_out = 0;
    }
    int64_t n_avail = track - skip_out;
    if (n_avail > ns)
        n_avail = ns;
    res->td_unconv = open;
    res->has_osc = job->ci->r != 0;
    res->n_ex = (int)(n_avail < res->state_cap ? n_avail : res->state_cap);
    for (int64_t s = 0; s < n_avail && s < res->state_cap; s++) {
        const int64_t idx = skip_out + s;
        gdft_state *st = &res->states[s];
        memset(st, 0, sizeof(*st));
        st->em_angle = 90.0;
        snprintf(st->sym, sizeof(st->sym), "?Sym");
        st->mult = (m->nel[0] - m->nel[1]) + 1;
        st->ha = energy[idx];
        const double *vp = plus + idx * dim;
        const double *vm = paired && minus ? minus + idx * dim : vp;
        if (x_out || y_out) {
            double *xk = x_out ? x_out + s * dim : NULL;
            double *yk = y_out ? y_out + s * dim : NULL;
            for (int64_t e = 0; e < dim; e++) {
                if (xk)
                    xk[e] = 0.5 * (vp[e] + vm[e]);
                if (yk)
                    yk[e] = paired ? 0.5 * (vp[e] - vm[e]) : 0.0;
            }
        }
        if (dip_ao && dip_mo) {
            double d2 = 0.0;
            for (int k = 0; k < 3; k++) {
                double dk = 0.0;
                const double *dm = dip_mo + k * dim;
                for (int64_t e = 0; e < dim; e++)
                    dk += vp[e] * dm[e];
                st->dip[k] = dk;
                d2 += dk * dk;
            }
            st->osc = (2.0 / 3.0) * st->ha * d2;
        }
    }
    if (res->n_ex > 0)
        res->energy_root = res->energy + res->states[0].ha;
    free(dip_ao);
    status = 0;
done:
    gdft_arena_free(am);
    utd_op_free(&u);
    return status;
}

int gdft_td_solve_xy(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int paired,
    gdft_res *res, double *x_out, double *y_out) {
    GDFT_SPAN_FN("drv");
    if (!w || !job || !m || !res)
        return -1;
    if (m->nspin == 2)
        return gdft_utd_run(w, job, m, grid, paired, res, x_out, y_out);
    const int64_t core = job->nfrozen, o = m->nocc - core, v = w->nmo - m->nocc;
    if (core < 0 || o <= 0 || v <= 0)
        return -1;
    td_op op;
    int status = job->td_ris != 0 ? td_op_init_ris(&op, w, job, m, _TD_OPCAP, core)
                                  : td_op_init(&op, w, job, m, grid, _TD_OPCAP, core);
    if (!status)
        status = td_solve_op(&op, job, core, paired, res, x_out, y_out);
    td_op_free(&op);
    return status;
}

int gdft_td_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int paired,
    gdft_res *res) {
    return gdft_td_solve_xy(w, job, m, grid, paired, res, NULL, NULL);
}

int gdft_td_ris_wfn(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int paired, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    const int64_t core = job->nfrozen, o = m->nocc - core, v = w->nmo - m->nocc;
    td_op op;
    int status = core >= 0 && o > 0 && v > 0 ? td_op_init_ris(&op, w, job, m, _TD_OPCAP, core) : -1;
    if (!status)
        status = td_solve_op(&op, job, core, paired, res, NULL, NULL);
    if (core >= 0 && o > 0 && v > 0)
        td_op_free(&op);
    return status;
}

int gdft_td_ris_run(const gdft_job *job, int paired, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    if (!job || !res || !job->func || !job->bl || !job->ci || job->unres)
        return -1;
    gdft_mol m = { 0 };
    gdft_grid grid = { 0 };
    gdft_wfn w = { 0 };
    double mark = now_sec();
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 1, res, &mark);
    if (!status && !res->scf_unconv)
        status = gdft_td_ris_wfn(&w, job, &m, paired, res);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}

void gdft_cvs_res_free(gdft_cvs_res *res) {
    if (!res)
        return;
    free(res->exc_e), free(res->osc), free(res->dip), free(res->xps_ip);
    free(res->rixs_w_out), free(res->rixs_sigma);
    memset(res, 0, sizeof(*res));
}

/* Core-Valence Separation (CVS-TDDFT / CVS-TDA) for K/L-edge XAS, XPS, and Kramers-Heisenberg RIXS. */
static void cvs_compute_rixs(const gdft_job *job, const gdft_cvs_cfg *cfg, const gdft_wfn *w, const td_op *op,
    const double *rints, const double *plus_vec, int64_t n, int64_t nmo, int64_t nocc, int64_t o, int64_t nvirt,
    int64_t core_lo, int64_t core_hi, int64_t want, int64_t dim, gdft_cvs_res *out) {
    const int64_t nn = n * n;
                const int n_out = cfg->n_rixs_out;
                const double gamma = cfg->rixs_gamma > 0.0 ? cfg->rixs_gamma : 0.005;
                double w_in = cfg->rixs_w_in;
                if (w_in <= 0.0) {
                    int best = 0;
                    for (int k = 1; k < (int)want; k++)
                        if (out->osc[k] > out->osc[best])
                            best = k;
                    w_in = out->exc_e[best];
                }
                /* Compute core-valence dipole matrix elements <v_j | r_alpha | core_i> for RIXS decay channels. */
                const int64_t nval = nocc - o;
                const gdft_mark rxm = gdft_arena_mark();
                double *mu_vc = nval > 0 ? gdft_take_zeros((size_t)(3 * nval * o) * sizeof(double)) : NULL;
                double *c_val = nval > 0 ? gdft_take((size_t)(n * nval) * sizeof(double)) : NULL;
                double *e_val = nval > 0 ? gdft_take((size_t)nval * sizeof(double)) : NULL;
                double *tmp_r = nval > 0 ? gdft_take((size_t)(n * o) * sizeof(double)) : NULL;
                if (nval > 0 && mu_vc && c_val && e_val && tmp_r) {
                    int64_t idx = 0;
                    for (int64_t j = 0; j < nocc; j++) {
                        if (j >= core_lo && j < core_hi)
                            continue;
                        e_val[idx] = w->eps[j];
                        for (int64_t mu = 0; mu < n; mu++)
                            c_val[mu * nval + idx] = w->C_f[mu * nmo + j];
                        idx++;
                    }
                    for (int c = 0; c < 3; c++) {
                        job->bl->dgemm(101, 111, 111, n, o, n, 1.0, rints + c * nn, n, op->occ, o, 0.0, tmp_r, o);
                        job->bl->dgemm(101, 112, 111, nval, o, n, 1.0, c_val, nval, tmp_r, o, 0.0,
                            mu_vc + c * nval * o, o);
                    }
                }
                /* Elastic Kramers-Heisenberg tensor F_{ab}(w_in) = sum_n mu_{0n,a} mu_{n0,b} / (w_in - w_n + i*Gamma). */
                for (int a = 0; a < 3; a++) {
                    for (int b = 0; b < 3; b++) {
                        double re = 0.0, im = 0.0;
                        for (int64_t k = 0; k < want; k++) {
                            const double dw = w_in - out->exc_e[k];
                            const double denom = dw * dw + gamma * gamma;
                            const double num = out->dip[3 * k + a] * out->dip[3 * k + b];
                            re += num * dw / denom;
                            im += -num * gamma / denom;
                        }
                        out->rixs_tensor[3 * a + b] = sqrt(re * re + im * im);
                    }
                }
                out->n_rixs_out = n_out;
                out->rixs_w_out = calloc((size_t)n_out, sizeof(double));
                out->rixs_sigma = calloc((size_t)n_out, sizeof(double));
                if (out->rixs_w_out && out->rixs_sigma) {
                    const double wmin = cfg->rixs_w_min > 0.0 ? cfg->rixs_w_min : 0.0;
                    const double wmax = cfg->rixs_w_max > wmin ? cfg->rixs_w_max : 1.0;
                    const double dw_grid = n_out > 1 ? (wmax - wmin) / (double)(n_out - 1) : 0.0;
                    const int nth = job->nthreads > 0 ? job->nthreads : 1;
                    (void)nth;
#pragma omp parallel for schedule(static) num_threads(nth)
                    for (int g = 0; g < n_out; g++) {
                        const double w_loss = wmin + (double)g * dw_grid;
                        out->rixs_w_out[g] = w_in - w_loss;
                        /* Elastic channel (w_loss = 0) + inelastic valence-hole final states f = (j -> a). */
                        double sig = 0.0;
                        const double lor0 = (gamma / _TD_PI) / (w_loss * w_loss + gamma * gamma);
                        double f2_el = 0.0;
                        for (int ab = 0; ab < 9; ab++)
                            f2_el += out->rixs_tensor[ab] * out->rixs_tensor[ab];
                        sig += f2_el * lor0;
                        if (nval > 0 && mu_vc && e_val) {
                            for (int64_t j = 0; j < nval; j++) {
                                for (int64_t a = 0; a < nvirt; a++) {
                                    const double e_f = w->eps[nocc + a] - e_val[j];
                                    const double dl = w_loss - e_f;
                                    const double lorf = (gamma / _TD_PI) / (dl * dl + gamma * gamma);
                                    if (lorf < 1e-12)
                                        continue;
                                    double f2 = 0.0;
                                    for (int ca = 0; ca < 3; ca++) {
                                        for (int cb = 0; cb < 3; cb++) {
                                            double re = 0.0, im = 0.0;
                                            for (int64_t k = 0; k < want; k++) {
                                                double decay = 0.0;
                                                for (int64_t ci = 0; ci < o; ci++)
                                                    decay += plus_vec[k * dim + ci * nvirt + a] * mu_vc[(ca * nval + j) * o + ci];
                                                const double dwn = w_in - out->exc_e[k];
                                                const double dn = dwn * dwn + gamma * gamma;
                                                const double num = decay * out->dip[3 * k + cb];
                                                re += num * dwn / dn;
                                                im += -num * gamma / dn;
                                            }
                                            f2 += re * re + im * im;
                                        }
                                    }
                                    sig += f2 * lorf;
                                }
                            }
                        }
                        out->rixs_sigma[g] = sig;
                    }
                }
                gdft_arena_free(rxm);
}

int gdft_cvs_tddft_run(const gdft_job *job, const gdft_cvs_cfg *cfg, gdft_cvs_res *out) {
    GDFT_SPAN_FN("excited");
    if (!job || !cfg || !out || !job->func || !job->bl || !job->ci || job->unres)
        return -1;
    memset(out, 0, sizeof(*out));
    gdft_mol m = { 0 };
    gdft_grid grid = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark = now_sec();
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 1, &scf_res, &mark);
    if (status || scf_res.scf_unconv) {
        gdft_wfn_free(&w, job);
        if (job->func->is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&m);
        return -1;
    }

    const int64_t n = w.n, nmo = w.nmo, nocc = m.nocc, nvirt = nmo - nocc, nn = n * n;
    int64_t core_lo = cfg->core_lo;
    int64_t core_hi = cfg->core_hi;
    if (core_hi <= core_lo) {
        if (cfg->atom_idx >= 0 && cfg->atom_idx < m.natm && job->ci->ovlp) {
            /* Select core MOs by Mulliken AO weight on target atom and angular momentum shell_l. */
            double *ovlp = gdft_vec_ints(job->ci->ovlp, &m, m.env, 1, job->nthreads);
            const gdft_mark am = gdft_arena_mark();
            double *sc = gdft_take((size_t)(n * nocc) * sizeof(double));
            if (ovlp && sc) {
                job->bl->dgemm(101, 111, 111, n, nocc, n, 1.0, ovlp, n, w.C_f, nmo, 0.0, sc, nocc);
                double best_w = -1.0;
                int64_t best_mo = 0;
                for (int64_t i = 0; i < nocc; i++) {
                    double wt = 0.0;
                    for (int sh = 0; sh < m.nbas; sh++) {
                        if (m.sh_atm[sh] != cfg->atom_idx || m.bas[sh * 8 + 1] != cfg->shell_l)
                            continue;
                        const int off = m.ao_offs[sh];
                        const int nf = m.bas[sh * 8 + 3] * gdft_nfn(m.bas[sh * 8 + 1], job->cartd);
                        for (int k = 0; k < nf && off + k < n; k++)
                            wt += w.C_f[(off + k) * nmo + i] * sc[(off + k) * nocc + i];
                    }
                    if (wt > best_w) {
                        best_w = wt;
                        best_mo = i;
                    }
                }
                core_lo = best_mo;
                core_hi = best_mo + (cfg->shell_l == 1 ? 3 : 1);
                if (core_hi > nocc)
                    core_hi = nocc;
            } else {
                core_lo = 0;
                core_hi = 1;
            }
            gdft_arena_free(am);
            free(ovlp);
        } else {
            core_lo = 0;
            core_hi = 1;
        }
    }
    if (core_lo < 0 || core_hi > nocc || core_hi <= core_lo || nvirt <= 0) {
        status = -1;
        goto cleanup;
    }

    const int64_t o = core_hi - core_lo;
    const int64_t dim = o * nvirt;
    int64_t want = cfg->nstates > 0 ? cfg->nstates : 4;
    if (want > dim)
        want = dim;

    /* Optional scalar relativistic core edge shift from X2C-SF minus NR 1e Hamiltonian. */
    double rel_shift = 0.0;
    if (cfg->use_rel_shift && job->ci->kin && job->ci->nuc) {
        const gdft_mark rm = gdft_arena_mark();
        double *h_sf = gdft_take((size_t)nn * sizeof(double));
        double *h_so = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *t_nr = gdft_vec_ints(job->ci->kin, &m, m.env, 1, job->nthreads);
        double *v_nr = gdft_vec_ints(job->ci->nuc, &m, m.env, 1, job->nthreads);
        double *tmp = gdft_take((size_t)n * sizeof(double));
        if (h_sf && h_so && t_nr && v_nr && tmp && gdft_x2c_so_amfi(job, h_sf, h_so) == 0) {
            double shift_sum = 0.0;
            for (int64_t i = core_lo; i < core_hi; i++) {
                for (int64_t mu = 0; mu < n; mu++) {
                    double acc = 0.0;
                    for (int64_t nu = 0; nu < n; nu++)
                        acc += (h_sf[mu * n + nu] - (t_nr[mu * n + nu] + v_nr[mu * n + nu])) * w.C_f[nu * nmo + i];
                    tmp[mu] = acc;
                }
                double d_i = 0.0;
                for (int64_t mu = 0; mu < n; mu++)
                    d_i += w.C_f[mu * nmo + i] * tmp[mu];
                /* Core orbital energy lowers by d_i (< 0), so excitation energy shifts up by -d_i (> 0). */
                shift_sum += -d_i;
            }
            rel_shift = shift_sum / (double)o;
        }
        free(t_nr), free(v_nr);
        gdft_arena_free(rm);
    }

    td_op op;
    status = td_op_init_window(&op, &w, job, &m, job->func->is_dft ? &grid : NULL, _TD_OPCAP, core_lo, core_hi);
    if (status)
        goto cleanup;

    const gdft_mark cvs_mk = gdft_arena_mark();
    double *x_vec = gdft_take_zeros((size_t)(want * dim) * sizeof(double));
    double *y_vec = cfg->paired ? gdft_take_zeros((size_t)(want * dim) * sizeof(double)) : NULL;
    double *plus_vec = gdft_take_zeros((size_t)(want * dim) * sizeof(double));
    out->exc_e = calloc((size_t)want, sizeof(double));
    out->osc = calloc((size_t)want, sizeof(double));
    out->dip = calloc((size_t)(3 * want), sizeof(double));
    out->xps_ip = calloc((size_t)o, sizeof(double));
    if (!x_vec || (cfg->paired && !y_vec) || !plus_vec || !out->exc_e || !out->osc || !out->dip || !out->xps_ip) {
        gdft_arena_free(cvs_mk);
        td_op_free(&op);
        status = -1;
        goto cleanup;
    }

    status = td_solve_roots(&op, want, cfg->triplet, cfg->paired, out->exc_e, x_vec, y_vec);
    if (!status) {
        out->nstates = (int)want;
        out->n_core = (int)o;
        out->rel_shift = rel_shift;
        for (int64_t i = 0; i < o; i++)
            out->xps_ip[i] = -w.eps[core_lo + i] + rel_shift;
        for (int64_t k = 0; k < want; k++) {
            out->exc_e[k] += rel_shift;
            for (int64_t e = 0; e < dim; e++)
                plus_vec[k * dim + e] = x_vec[k * dim + e] + (y_vec ? y_vec[k * dim + e] : 0.0);
        }
        /* Transition electric dipoles <0|r|n> and XAS oscillator strengths. */
        double *rints = job->ci->r ? gdft_vec_ints(job->ci->r, &m, m.env, 3, job->nthreads) : NULL;
        if (rints) {
            if (!cfg->triplet) {
                contract3(&op, rints, 0, want, plus_vec, out->dip);
                for (int64_t k = 0; k < want; k++) {
                    const double *dk = out->dip + 3 * k;
                    out->osc[k] = (2.0 / 3.0) * out->exc_e[k] * (dk[0] * dk[0] + dk[1] * dk[1] + dk[2] * dk[2]);
                }
            }
            /* Kramers-Heisenberg RIXS cross-section tensor and emission spectrum. */
            if (cfg->n_rixs_out > 0 && !cfg->triplet) {
                cvs_compute_rixs(job, cfg, &w, &op, rints, plus_vec, n, nmo, nocc, o, nvirt, core_lo, core_hi, want, dim, out);
            }
            free(rints);
        }
    }
    gdft_arena_free(cvs_mk);
    td_op_free(&op);
cleanup:
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    if (status)
        gdft_cvs_res_free(out);
    return status;
}

#include "gdft_linalg.h"
#include "gdft/gdft_corr.h"

int gdft_td_xy_run(const gdft_job *job, int nstates, int triplet, int paired, int frozen,
    double *exc_out, double *x_out, double *y_out, double *c_mo_out, int *n_out) {
    GDFT_SPAN_STAGE(sp, "td", "td_xy_run");
    if (!job || !job->func || !job->bl || !job->ci || nstates <= 0 || !exc_out || !x_out)
        return -1;
    gdft_mol m = { 0 };
    gdft_grid grid = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark = 0.0;
    int status = gdft_mol_init(&m, job);
    if (status)
        return status;
    if (m.nspin != 1) {
        gdft_mol_free(&m);
        return -1;
    }
    gdft_job sjob = *job;
    if (!sjob.func->is_dft) {
        if (sjob.scf_err <= 0.0 || sjob.scf_err > 1e-12)
            sjob.scf_err = 1e-12;
        if (sjob.scf_e_tol <= 0.0 || sjob.scf_e_tol > 1e-12)
            sjob.scf_e_tol = 1e-12;
    }
    if (sjob.td_tol <= 0.0 || sjob.td_tol > 1e-10)
        sjob.td_tol = 1e-10;
    if (sjob.func->is_dft)
        gdft_grid_init_job(&grid, &m, &sjob, 1, sjob.nthreads);
    status = gdft_scf_run(&w, &sjob, &m, sjob.func->is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark);
    if (status)
        goto cleanup;

    const int64_t nocc = m.nocc;
    const int64_t nvirt = w.nmo - nocc;
    const int64_t core_lo = frozen > 0 ? frozen : 0;
    if (core_lo >= nocc || nvirt <= 0) {
        status = -1;
        goto cleanup;
    }
    const int64_t o = nocc - core_lo;
    const int64_t dim = o * nvirt;
    const int64_t want = nstates <= dim ? nstates : dim;

    td_op op;
    status = td_op_init_window(&op, &w, &sjob, &m, sjob.func->is_dft ? &grid : NULL, _TD_OPCAP, core_lo, nocc);
    if (status)
        goto cleanup;

    status = td_solve_roots(&op, want, triplet ? 1 : 0, paired ? 1 : 0, exc_out, x_out, paired ? y_out : NULL);
    if (!status && c_mo_out)
        memcpy(c_mo_out, w.C_f, (size_t)(w.n * w.nmo) * sizeof(double));
    if (!status && n_out)
        *n_out = (int)want;
    td_op_free(&op);

cleanup:
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}

int gdft_td_contract_multipole(int nao, int nocc, int nvirt, int ncomp, int nstates,
    int hermi, double scale, const double *ints_ao, const double *c_occ, const double *c_virt,
    const double *x_amp, const double *y_amp, const gdft_blas *bl, double *out) {
    GDFT_SPAN_FN("td");
    if (nao < 0 || nocc < 0 || nvirt < 0 || ncomp < 0 || nstates < 0)
        return -1;
    if (nstates == 0 || ncomp == 0)
        return 0;
    if (!out)
        return -1;
    if (nocc == 0 || nvirt == 0) {
        memset(out, 0, (size_t)nstates * (size_t)ncomp * sizeof(double));
        return 0;
    }
    if (nao == 0 || !ints_ao || !c_occ || !c_virt || !x_amp || !bl || !bl->dgemm)
        return -1;
    const int64_t n = nao;
    const int64_t o = nocc;
    const int64_t v = nvirt;
    const int64_t ov = o * v;
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)o * (size_t)n * sizeof(double));
    double *ints_mo = gdft_take((size_t)ncomp * (size_t)ov * sizeof(double));
    if (!tmp || !ints_mo) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int c = 0; c < ncomp; c++) {
        const double *mc = ints_ao + (size_t)c * nn;
        double *mo_c = ints_mo + (size_t)c * (size_t)ov;
        bl->dgemm(101, 112, 111, o, n, n, 1.0, c_occ, o, mc, n, 0.0, tmp, n);
        bl->dgemm(101, 111, 111, o, v, n, 1.0, tmp, n, c_virt, v, 0.0, mo_c, v);
    }
    bl->dgemm(101, 111, 112, nstates, ncomp, ov, scale, x_amp, ov, ints_mo, ov, 0.0, out, ncomp);
    if (y_amp) {
        const double y_scale = hermi ? scale : -scale;
        bl->dgemm(101, 111, 112, nstates, ncomp, ov, y_scale, y_amp, ov, ints_mo, ov, 1.0, out, ncomp);
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_td_osc_strength(int nstates, int velocity_gauge, int order, const double *e_ha,
    const double *tdip, const double *mdip, double *f_out) {
    GDFT_SPAN_FN("td");
    static const double _SPEED_LIGHT_AU = 137.035999084;
    if (nstates < 0)
        return -1;
    if (nstates == 0)
        return 0;
    if (!e_ha || !tdip || !f_out)
        return -1;
    if (velocity_gauge && order > 0 && !mdip)
        return -1;
    const double alpha = 1.0 / _SPEED_LIGHT_AU;
    const double mag_pref = (alpha * alpha) / 6.0;
    for (int s = 0; s < nstates; s++) {
        const double *d = tdip + (size_t)s * 3;
        const double d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (!velocity_gauge) {
            f_out[s] = (2.0 / 3.0) * e_ha[s] * d2;
        } else {
            double f = (2.0 / 3.0) * (d2 / e_ha[s]);
            if (order > 0) {
                const double *m = mdip + (size_t)s * 3;
                const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
                f += mag_pref * e_ha[s] * m2;
            }
            f_out[s] = f;
        }
    }
    return 0;
}
