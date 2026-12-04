#include "../../include/gdft/gdft_trc.h"
#include "gdft_common.h"
#include "gdft_hint.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Flattened basis, compiled evaluation plan, and the point-block evaluators of the basis library. */

#define BAS_CHUNK 256 /* upper bound on points per batch */
#define BAS_MAXORD 8
#define BAS_MAXPOW 24
#define BAS_MINBAT 4 /* batch count below which the kernels stay serial */
#define SIMD _Pragma("omp simd")

/* The record laid out by BasisLayout.record; every array is owned by the caller and outlives the plan. */
typedef struct {
    const double *ctrs; /* (nshell, 3) */
    const int64_t *atoms, *lmom;
    const int64_t *prim0, *nprim, *c0, *nctr;
    const double *expn, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const double *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nao, nmono_tot;
    double exp_cut;
} gdft_bas;

/* Screening buffers, derivative order, and the per-atom row bound, all resolved once per layout and order. */
typedef struct gdft_bas_plan {
    gdft_bas basis;
    int ord;
    int cmp0; /* lowest derivative component the caller consumes; rows below it are skipped */
    int64_t ncomp;
    int64_t terminal; /* batch width floor: BAS_CHUNK */
    int64_t *shs; /* (nshell,) active shell indices of the last screening */
    int64_t *fns; /* (nfunction,) global index of every compact row of the last screening */
    int64_t nact_sh, nact;
    int64_t widest_atom; /* most functions of one atom among the shells of the last screening */
} gdft_bas_plan;

/* The plan interface Python marshals (see gdft.basis.evaluation). */
gdft_bas_plan *gdft_bas_new(const gdft_bas *record, int order, int comp0);
void gdft_bas_free(gdft_bas_plan *plan);
int64_t gdft_bas_scr(gdft_bas_plan *plan, const double *pts, int64_t npt);
const int64_t *gdft_bas_sh(const gdft_bas_plan *plan);
const int64_t *gdft_bas_fn(const gdft_bas_plan *plan);
int64_t gdft_bas_maxatm(const gdft_bas_plan *plan);
int gdft_bas_eval(gdft_bas_plan *plan, const double *pts, int64_t npt, int64_t width, int nthreads,
    double *out);
int gdft_bas_proj(gdft_bas_plan *plan, const double *pts, int64_t npt, int64_t width,
    const int64_t *splits, int nspin, const double *grad, const double *hess,
    const double *wts, const double *axis_tgts, int h1, int nthreads, double *out);

static inline double bas_dot(const double *restrict a, const double *restrict b, int64_t n) {
    double tot = 0.0;
#pragma omp simd reduction(+ : tot)
    for (int64_t k = 0; k < n; k++)
        tot += a[k] * b[k];
    return tot;
}

static inline int64_t bas_ncomp(int order) { return (int64_t)(order + 1) * (order + 2) * (order + 3) / 6; }

static void bas_eval_blk(const gdft_bas *b, const double *xyz, int64_t np, int order, int comp0,
    double *restrict phi, int64_t cs, int64_t fs, const int64_t *shs,
    int64_t nact_sh, double *restrict mono) {
    double rel[3][BAS_CHUNK] __attribute__((aligned(64)));
    double r2[BAS_CHUNK] __attribute__((aligned(64)));
    double powers[3][BAS_MAXPOW][BAS_CHUNK] __attribute__((aligned(64)));
    int64_t col = 0;
    for (int64_t grp = 0; grp < nact_sh;) {
        const int64_t atom = b->atoms[shs[grp]];
        int64_t end = grp + 1, highest = b->lmom[shs[grp]];
        while (end < nact_sh && b->atoms[shs[end]] == atom) {
            if (b->lmom[shs[end]] > highest)
                highest = b->lmom[shs[end]];
            end++;
        }
        for (int a = 0; a < 3; a++) {
            const double c = b->ctrs[3 * shs[grp] + a];
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = xyz[a * BAS_CHUNK + p] - c;
        }
        SIMD for (int64_t p = 0; p < np; p++)
            r2[p]
            = rel[0][p] * rel[0][p] + rel[1][p] * rel[1][p] + rel[2][p] * rel[2][p];
        double near = r2[0];
        for (int64_t p = 1; p < np; p++)
            if (r2[p] < near)
                near = r2[p];
        const int64_t top = highest + order;
        for (int a = 0; a < 3; a++) {
            SIMD for (int64_t p = 0; p < np; p++) powers[a][0][p] = 1.0;
            for (int64_t n = 1; n <= top; n++)
                SIMD for (int64_t p = 0; p < np; p++) powers[a][n][p] = powers[a][n - 1][p] * rel[a][p];
        }
        const int64_t nmono = b->nmono[highest] < bas_ncomp((int)top) ? b->nmono[highest] : bas_ncomp((int)top);
        for (int64_t m = 0; m < nmono; m++) {
            const int64_t *pw = b->mpow + 3 * m;
            SIMD for (int64_t p = 0; p < np; p++)
                mono[m * BAS_CHUNK + p]
                = powers[0][pw[0]][p] * powers[1][pw[1]][p] * powers[2][pw[2]][p];
        }
        for (int64_t k = grp; k < end; k++) {
            const int64_t s = shs[k], l = b->lmom[s], nsph = 2 * l + 1;
            const int64_t nprim = b->nprim[s], row0 = b->row_offs[l];
            const int64_t nrows = bas_ncomp(order) * nsph, ncon = b->nctr[s];
            double radial[ncon][BAS_MAXORD][BAS_CHUNK] __attribute__((aligned(64)));
            for (int64_t c = 0; c < ncon; c++)
                for (int q = 0; q <= order; q++)
                    memset(radial[c][q], 0, (size_t)np * sizeof(double));
            for (int64_t i = 0; i < nprim; i++) {
                const double alpha = b->expn[b->prim0[s] + i];
                if (alpha * near > b->exp_cut)
                    continue;
                double e[BAS_CHUNK] __attribute__((aligned(64)));
                SIMD for (int64_t p = 0; p < np; p++) {
                    const double arg = -alpha * r2[p];
                    e[p] = arg < -87.0 ? 0.0 : gdft_exp_d(arg);
                }
                for (int64_t c = 0; c < ncon; c++) {
                    double fac = b->coeffs[b->c0[s] + c * nprim + i];
                    for (int q = 0; q <= order; q++) {
                        SIMD for (int64_t p = 0; p < np; p++) radial[c][q][p] += fac * e[p];
                        fac *= -2.0 * alpha;
                        /* (-2 alpha)^q overflows float for tight primitives whose exponential is already zero, and
                         * an infinite factor times a zero exponential is a NaN: clamp to a value that still
                         * annihilates against any representable exponential. */
                        if (fac > 1.0e30)
                            fac = 1.0e30;
                        if (fac < -1.0e30)
                            fac = -1.0e30;
                    }
                }
            }
            for (int64_t c = 0; c < ncon; c++) {
                for (int64_t row = 0; row < nrows; row++) {
                    const int64_t comp = row / nsph, f = col + c * nsph + row % nsph;
                    if (comp < comp0)
                        continue;
                    int64_t t = b->term0[row0 + row];
                    const int64_t last = b->term0[row0 + row + 1];
                    if (t == last) {
                        memset(phi + comp * cs + f * fs, 0, (size_t)np * sizeof(double));
                        continue;
                    }
                    /* the row is accumulated in a stack buffer: its terms then cost one load and one FMA per point
                     * instead of a read-modify-write of the output, which the term count would repeat */
                    double acc[BAS_CHUNK] __attribute__((aligned(64)));
                    {
                        const double w = b->term_c[t];
                        const double *restrict m = mono + b->term_mono[t] * BAS_CHUNK;
                        const double *restrict rr = radial[c][b->term_nr[t]];
                        SIMD for (int64_t p = 0; p < np; p++) acc[p] = w * m[p] * rr[p];
                    }
                    for (t++; t < last; t++) {
                        const double w = b->term_c[t];
                        const double *restrict m = mono + b->term_mono[t] * BAS_CHUNK;
                        const double *restrict rr = radial[c][b->term_nr[t]];
                        SIMD for (int64_t p = 0; p < np; p++) acc[p] += w * m[p] * rr[p];
                    }
                    double *restrict out = phi + comp * cs + f * fs;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] = acc[p];
                }
            }
            col += ncon * nsph;
        }
        grp = end;
    }
}

/* Screening of shells on a point block, evaluation of their values and derivatives, and fused derivative
 * projections. One plan per layout, derivative order, and cutoff; screening and the batch loop stay in C. */

typedef struct {
    gdft_bas_plan *plan;
    const double *pts; /* (npoint, 3) */
    int64_t npt, wid, nact_sh, nact, ncomp;
    double *out;
    /* projections */
    int h1, nspin;
    const double *grad, *hess, *wts, *axis_tgts;
    const int64_t *splits;
    double *parts;
    int64_t next;
    int failed;
} job_t;

/* Built once per (layout, derivative order, cutoff, lowest component) and kept for the life of the process by
 * BasisLayout's plan cache, so the allocations here are setup cost, not a hot path: one benzene frequency job builds
 * two plans and hits the cache forty times. The screening buffers and the term regrouping it owns are reused by every
 * block. */
gdft_bas_plan *gdft_bas_new(const gdft_bas *record, int order, int comp0) {
    GDFT_SPAN_FN("basis");
    if (order < 0 || order > BAS_MAXORD - 1)
        return NULL;
    gdft_bas_plan *plan = calloc(1, sizeof(gdft_bas_plan));
    if (!plan)
        return NULL;
    plan->basis = *record;
    plan->ord = order;
    plan->cmp0 = comp0 < 0 ? 0 : comp0;
    plan->ncomp = bas_ncomp(order);
    plan->terminal = BAS_CHUNK;
    plan->shs = malloc((size_t)(record->nshell > 0 ? record->nshell : 1) * sizeof(int64_t));
    plan->fns = malloc((size_t)(record->nao > 0 ? record->nao : 1) * sizeof(int64_t));
    if (!plan->shs || !plan->fns) {
        free(plan->shs);
        free(plan->fns);
        free(plan);
        return NULL;
    }
    return plan;
}

void gdft_bas_free(gdft_bas_plan *plan) {
    if (!plan)
        return;
    free(plan->shs);
    free(plan->fns);
    free(plan);
}

/* Active shells and compact function rows of one block: a shell survives when alpha_min d^2 <= cutoff, with d the
 * distance from its center to the block's bounding sphere. Returns the active function count. */
int64_t gdft_bas_scr(gdft_bas_plan *plan, const double *pts, int64_t npt) {
    GDFT_SPAN_FN("basis");
    GDFT_SPAN_N("npt", npt);
    const gdft_bas *b = &plan->basis;
    if (npt < 1) {
        plan->nact = plan->nact_sh = plan->widest_atom = 0;
        return 0;
    }
    double ctr[3] = { 0.0, 0.0, 0.0 };
    for (int64_t q = 0; q < npt; q++)
        for (int a = 0; a < 3; a++)
            ctr[a] += pts[3 * q + a];
    for (int a = 0; a < 3; a++)
        ctr[a] /= (double)npt;
    double rad2 = 0.0;
    for (int64_t q = 0; q < npt; q++) {
        double d2 = 0.0;
        for (int a = 0; a < 3; a++) {
            const double d = pts[3 * q + a] - ctr[a];
            d2 += d * d;
        }
        if (d2 > rad2)
            rad2 = d2;
    }
    const double rad = sqrt(rad2);
    int64_t nact_sh = 0, nact = 0, widest = 0;
    for (int64_t s = 0; s < b->nshell; s++) {
        double r2 = 0.0;
        for (int a = 0; a < 3; a++) {
            const double d = b->ctrs[3 * s + a] - ctr[a];
            r2 += d * d;
        }
        double gap = sqrt(r2) - rad;
        if (gap < 0.0)
            gap = 0.0;
        if (b->min_exp[s] * gap * gap > b->exp_cut)
            continue;
        plan->shs[nact_sh++] = s;
        if (b->nfn[s] > widest)
            widest = b->nfn[s];
        for (int64_t f = 0; f < b->nfn[s]; f++)
            plan->fns[nact++] = b->fn0[s] + f;
    }
    /* the projection buffers one atom's shells, so the widest atom sets their size */
    int64_t most = 0;
    for (int64_t k = 0; k < nact_sh;) {
        int64_t end = k, count = 0;
        const int64_t atom = b->atoms[plan->shs[k]];
        while (end < nact_sh && b->atoms[plan->shs[end]] == atom) {
            count += b->nfn[plan->shs[end]];
            end++;
        }
        if (count > most)
            most = count;
        k = end;
    }
    plan->nact = nact;
    plan->nact_sh = nact_sh;
    plan->widest_atom = most;
    return nact;
}

const int64_t *gdft_bas_sh(const gdft_bas_plan *plan) { return plan->shs; }

const int64_t *gdft_bas_fn(const gdft_bas_plan *plan) { return plan->fns; }

int64_t gdft_bas_maxatm(const gdft_bas_plan *plan) { return plan->widest_atom; }

/* The batch loop is the parallel axis, so a call with a handful of batches gains nothing from the workers and pays
 * for waking the pool; the caller passes the resolved machine count unconditionally and this loop decides. */
static int nthr_use(int64_t nbatch, int nthreads) {
    return nbatch > BAS_MINBAT && nthreads > 1 ? nthreads : 1;
}

static void bat_pts(const job_t *job, int64_t bat, double *xyz, int64_t *h0, int64_t *np) {
    const int64_t start = bat * job->wid;
    *h0 = start;
    *np = job->npt - start < job->wid ? job->npt - start : job->wid;
    const double *restrict src = job->pts + 3 * start;
    for (int a = 0; a < 3; a++)
        for (int64_t p = 0; p < *np; p++)
            xyz[a * BAS_CHUNK + p] = src[3 * p + a];
}

static void eval_wrk(void *ctx, int thr) {
    (void)thr;
    job_t *job = ctx;
    const gdft_bas_plan *plan = job->plan;
    double *mono = scr(0, plan->basis.nmono_tot * BAS_CHUNK);
    const int64_t nbatch = (job->npt + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        double xyz[3 * BAS_CHUNK] __attribute__((aligned(64)));
        int64_t h0, np;
        bat_pts(job, batch, xyz, &h0, &np);
        bas_eval_blk(&plan->basis, xyz, np, plan->ord, 0, job->out + h0, job->nact * job->npt,
            job->npt, plan->shs, job->nact_sh, mono);
    }
}

/* out: (ncomponent, nactive, npoint) over the compact rows of the last screening. */
int gdft_bas_eval(gdft_bas_plan *plan, const double *pts, int64_t npt, int64_t width, int nthreads,
    double *out) {
    GDFT_SPAN_FN("basis");
    GDFT_SPAN_N("npt", npt);
    int64_t bat = width < 1 ? 1 : (width > BAS_CHUNK ? BAS_CHUNK : width);
    job_t job = { .plan = plan, .pts = pts, .npt = npt, .wid = bat, .nact_sh = plan->nact_sh, .nact = plan->nact, .out = out, .next = 0, .failed = 0 };
    parallel_run(nthreads, eval_wrk, &job);
    return job.failed;
}

/* Rows of one atom's shells are evaluated into a private buffer and contracted at once. */
static void proj_wrk(void *ctx, int thr) {
    job_t *job = ctx;
    const gdft_bas_plan *plan = job->plan;
    const gdft_bas *b = &plan->basis;
    const int order = plan->ord;
    const int64_t ncomp = plan->ncomp, nrow = job->h1 ? 6 : 3;
    const int64_t na = job->nact, npt = job->npt, most = plan->widest_atom;
    double *rows = job->parts + (size_t)thr * nrow * na;
    double *phi = scr(1, ncomp * most * BAS_CHUNK);
    double *mono = scr(0, b->nmono_tot * BAS_CHUNK);
    const int has_axis = job->axis_tgts != NULL;
    const int64_t nbatch = (npt + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        double xyz[3 * BAS_CHUNK] __attribute__((aligned(64)));
        int64_t h0, np;
        bat_pts(job, batch, xyz, &h0, &np);
        int64_t base = 0;
        for (int64_t k = 0; k < job->nact_sh;) {
            int64_t end = k, count = 0;
            const int64_t atom = b->atoms[plan->shs[k]];
            while (end < job->nact_sh && b->atoms[plan->shs[end]] == atom) {
                count += b->nfn[plan->shs[end]];
                end++;
            }
            bas_eval_blk(b, xyz, np, order, plan->cmp0, phi, count * BAS_CHUNK, BAS_CHUNK,
                plan->shs + k, end - k, mono);
            for (int64_t loc = 0; loc < count; loc++) {
                const int64_t f = base + loc;
                for (int64_t spin = 0; spin < job->nspin; spin++) {
                    const double *a = job->grad + (spin * na + f) * npt + h0;
                    const double *h = job->hess ? job->hess + (spin * na + f) * npt + h0 : NULL;
                    for (int64_t comp = plan->cmp0; comp < ncomp; comp++) {
                        const double *restrict v = phi + (comp * count + loc) * BAS_CHUNK;
                        if (job->h1) {
                            for (int row = 0; row < 3; row++) {
                                const int64_t pair = job->splits[(comp * 3 + row) * 2];
                                if (pair < 0)
                                    break;
                                const int64_t axis = job->splits[(comp * 3 + row) * 2 + 1];
                                if (axis < 0) {
                                    rows[pair * na + f] += bas_dot(v, a, np);
                                } else {
                                    GDFT_ASSUME(h);
                                    const double *restrict w = job->wts + (spin * 3 + axis) * npt + h0;
                                    double tot = 0.0;
#pragma omp simd reduction(+ : tot)
                                    for (int64_t p = 0; p < np; p++)
                                        tot += v[p] * h[p] * w[p];
                                    rows[pair * na + f] += tot;
                                }
                            }
                            continue;
                        }
                        const int64_t axis = job->splits[2 * comp], other = job->splits[2 * comp + 1];
                        if (other < 0) {
                            rows[axis * na + f] += bas_dot(v, a, np);
                            continue;
                        }
                        GDFT_ASSUME(h);
                        const double *restrict wo = job->wts + (spin * 3 + other) * npt + h0;
                        const double *restrict wa = job->wts + (spin * 3 + axis) * npt + h0;
                        double along = 0.0, across = 0.0;
#pragma omp simd reduction(+ : along, across)
                        for (int64_t p = 0; p < np; p++) {
                            const double tgt = v[p] * h[p];
                            along += tgt * wo[p];
                            across += tgt * wa[p];
                        }
                        if (has_axis) {
                            along += bas_dot(v, job->axis_tgts + ((spin * 3 + other) * na + f) * npt + h0, np);
                            across += bas_dot(v, job->axis_tgts + ((spin * 3 + axis) * na + f) * npt + h0, np);
                        }
                        rows[axis * na + f] += along;
                        if (other != axis)
                            rows[other * na + f] += across;
                    }
                }
            }
            base += count;
            k = end;
        }
    }
}

/* second = 0: rows (3, nactive) of first (and, order 2, second) derivative sums;
 * second = 1: rows (6, nactive) of second (and, order 3, third) derivative sums. */
static void bas_reduce(double *restrict out, const double *parts, int64_t cnt, int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("basis");
#pragma omp for schedule(static) nowait
        for (int64_t t = 0; t < cnt; t++) {
            double tot = 0.0;
            for (int64_t thr = 0; thr < nthreads; thr++)
                tot += parts[thr * cnt + t];
            out[t] = tot;
        }
    }
}

int gdft_bas_proj(gdft_bas_plan *plan, const double *pts, int64_t npt, int64_t width,
    const int64_t *splits, int nspin, const double *grad, const double *hess,
    const double *wts, const double *axis_tgts, int h1, int nthreads, double *out) {
    GDFT_SPAN_FN("basis");
    GDFT_SPAN_N("npt", npt);
    const int64_t cnt = (h1 ? 6 : 3) * plan->nact;
    const int64_t bat = width < 1 ? 1 : (width > BAS_CHUNK ? BAS_CHUNK : width);
    const int thrs = nthr_use((npt + bat - 1) / bat, nthreads);
    double *parts = scr(2, (int64_t)thrs * cnt);
    memset(parts, 0, (size_t)((int64_t)thrs * cnt) * sizeof(double));
    job_t job = { .plan = plan, .pts = pts, .npt = npt, .wid = bat, .nact_sh = plan->nact_sh, .nact = plan->nact, .ncomp = plan->ncomp, .h1 = h1, .nspin = nspin, .grad = grad, .hess = hess, .wts = wts, .axis_tgts = axis_tgts, .splits = splits, .parts = parts, .next = 0, .failed = 0 };
    parallel_run(thrs, proj_wrk, &job);
    bas_reduce(out, parts, cnt, thrs);
    return job.failed;
}
