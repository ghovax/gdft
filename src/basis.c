#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "gdft_common.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"

/* Flattened basis, compiled evaluation plan, and the point-block evaluators of the basis library. */


#define BASIS_CHUNK 256 /* upper bound on points per batch */
#define BASIS_MAX_ORDER 8
#define BASIS_MAX_POWER 24
#define BASIS_MIN_BATS 4 /* batch count below which the kernels stay serial */
#define SIMD _Pragma("omp simd")

/* The record laid out by BasisLayout.record; every array is owned by the caller and outlives the plan. */
typedef struct {
    const float *ctrs; /* (nshell, 3) */
    const int64_t *atoms, *momenta;
    const int64_t *prim0, *nprim, *c0, *nctr;
    const float *exps, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const float *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nfunction, nmonomial;
    float exp_cut;
} gdft_basis;

/* Screening buffers, derivative order, and the per-atom row bound, all resolved once per layout and order. */
typedef struct gdft_basis_plan {
    gdft_basis basis;
    int ord;
    int first_comp; /* lowest derivative component the caller consumes; rows below it are skipped */
    int64_t ncomponent;
    int64_t terminal; /* batch width floor: BASIS_CHUNK */
    int64_t *shells; /* (nshell,) active shell indices of the last screening */
    int64_t *fns; /* (nfunction,) global index of every compact row of the last screening */
    int64_t nact_sh, nactive;
    int64_t widest_atom; /* most functions of one atom among the shells of the last screening */
} gdft_basis_plan;

/* The plan interface Python marshals (see gdft.basis.evaluation). */
gdft_basis_plan *gdft_bas_new(const gdft_basis *record, int order, int comp0);
void gdft_bas_free(gdft_basis_plan *plan);
int64_t gdft_bas_scr(gdft_basis_plan *plan, const float *points, int64_t npoint);
const int64_t *gdft_bas_sh(const gdft_basis_plan *plan);
const int64_t *gdft_bas_fn(const gdft_basis_plan *plan);
int64_t gdft_bas_maxatm(const gdft_basis_plan *plan);
int gdft_bas_eval(gdft_basis_plan *plan, const float *points, int64_t npoint, int64_t width, int nthreads,
                             float *out);
int gdft_bas_proj(gdft_basis_plan *plan, const float *points, int64_t npoint, int64_t width,
                            const int64_t *splits, int nspin, const float *gradient, const float *hessian,
                            const float *weights, const float *axis_targets, int second, int nthreads, float *out);

static inline float basis_dot(const float *restrict a, const float *restrict b, int64_t n) {
    float tot = 0.0f;
#pragma omp simd reduction(+ : tot)
    for (int64_t k = 0; k < n; k++) tot += a[k] * b[k];
    return tot;
}

static inline int64_t basis_comp_cnt(int order) { return (int64_t)(order + 1) * (order + 2) * (order + 3) / 6; }

static void basis_eval_blk(const gdft_basis *b, const float *xyz, int64_t np, int order, int comp0,
                                 float *restrict phi, int64_t cs, int64_t fs, const int64_t *shells,
                                 int64_t nact_sh, float *restrict mono) {
    float rel[3][BASIS_CHUNK] __attribute__((aligned(64)));
    float r2[BASIS_CHUNK] __attribute__((aligned(64)));
    float powers[3][BASIS_MAX_POWER][BASIS_CHUNK] __attribute__((aligned(64)));
    int64_t col = 0;
    for (int64_t group = 0; group < nact_sh;) {
        const int64_t atom = b->atoms[shells[group]];
        int64_t end = group + 1, highest = b->momenta[shells[group]];
        while (end < nact_sh && b->atoms[shells[end]] == atom) {
            if (b->momenta[shells[end]] > highest) highest = b->momenta[shells[end]];
            end++;
        }
        for (int a = 0; a < 3; a++) {
            const float c = b->ctrs[3 * shells[group] + a];
            SIMD for (int64_t p = 0; p < np; p++) rel[a][p] = xyz[a * BASIS_CHUNK + p] - c;
        }
        SIMD for (int64_t p = 0; p < np; p++)
            r2[p] = rel[0][p] * rel[0][p] + rel[1][p] * rel[1][p] + rel[2][p] * rel[2][p];
        float nearest = r2[0];
        for (int64_t p = 1; p < np; p++)
            if (r2[p] < nearest) nearest = r2[p];
        const int64_t top = highest + order;
        for (int a = 0; a < 3; a++) {
            SIMD for (int64_t p = 0; p < np; p++) powers[a][0][p] = 1.0f;
            for (int64_t n = 1; n <= top; n++)
                SIMD for (int64_t p = 0; p < np; p++) powers[a][n][p] = powers[a][n - 1][p] * rel[a][p];
        }
        const int64_t nmono = b->nmono[highest];
        for (int64_t m = 0; m < nmono; m++) {
            const int64_t *pw = b->mpow + 3 * m;
            SIMD for (int64_t p = 0; p < np; p++)
                mono[m * BASIS_CHUNK + p] = powers[0][pw[0]][p] * powers[1][pw[1]][p] * powers[2][pw[2]][p];
        }
        for (int64_t k = group; k < end; k++) {
            const int64_t s = shells[k], l = b->momenta[s], nsph = 2 * l + 1;
            const int64_t nprim = b->nprim[s], row0 = b->row_offs[l];
            const int64_t nrows = basis_comp_cnt(order) * nsph, ncontraction = b->nctr[s];
            float radial[ncontraction][BASIS_MAX_ORDER][BASIS_CHUNK] __attribute__((aligned(64)));
            for (int64_t c = 0; c < ncontraction; c++)
                for (int q = 0; q <= order; q++) memset(radial[c][q], 0, (size_t)np * sizeof(float));
            for (int64_t i = 0; i < nprim; i++) {
                const float alpha = b->exps[b->prim0[s] + i];
                if (alpha * nearest > b->exp_cut) continue;
                float e[BASIS_CHUNK] __attribute__((aligned(64)));
                SIMD for (int64_t p = 0; p < np; p++) {
                    const float arg = -alpha * r2[p];
                    e[p] = arg < -87.0f ? 0.0f : gdft_exp_f(arg);
                }
                for (int64_t c = 0; c < ncontraction; c++) {
                    float fac = b->coeffs[b->c0[s] + c * nprim + i];
                    for (int q = 0; q <= order; q++) {
                        SIMD for (int64_t p = 0; p < np; p++) radial[c][q][p] += fac * e[p];
                        fac *= -2.0f * alpha;
                        /* (-2 alpha)^q overflows float for tight primitives whose exponential is already zero, and
                         * an infinite factor times a zero exponential is a NaN: clamp to a value that still
                         * annihilates against any representable exponential. */
                        if (fac > 1.0e30f) fac = 1.0e30f;
                        if (fac < -1.0e30f) fac = -1.0e30f;
                    }
                }
            }
            for (int64_t c = 0; c < ncontraction; c++) {
                for (int64_t row = 0; row < nrows; row++) {
                    const int64_t comp = row / nsph, f = col + c * nsph + row % nsph;
                    if (comp < comp0) continue;
                    int64_t t = b->term0[row0 + row];
                    const int64_t last = b->term0[row0 + row + 1];
                    if (t == last) {
                        memset(phi + comp * cs + f * fs, 0, (size_t)np * sizeof(float));
                        continue;
                    }
                    /* the row is accumulated in a stack buffer: its terms then cost one load and one FMA per point
                     * instead of a read-modify-write of the output, which the term count would repeat */
                    float acc[BASIS_CHUNK] __attribute__((aligned(64)));
                    {
                        const float w = b->term_c[t];
                        const float *restrict m = mono + b->term_mono[t] * BASIS_CHUNK;
                        const float *restrict rr = radial[c][b->term_nr[t]];
                        SIMD for (int64_t p = 0; p < np; p++) acc[p] = w * m[p] * rr[p];
                    }
                    for (t++; t < last; t++) {
                        const float w = b->term_c[t];
                        const float *restrict m = mono + b->term_mono[t] * BASIS_CHUNK;
                        const float *restrict rr = radial[c][b->term_nr[t]];
                        SIMD for (int64_t p = 0; p < np; p++) acc[p] += w * m[p] * rr[p];
                    }
                    float *restrict out = phi + comp * cs + f * fs;
                    SIMD for (int64_t p = 0; p < np; p++) out[p] = acc[p];

                }
            }
            col += ncontraction * nsph;
        }
        group = end;
    }
}

/* Screening of shells on a point block, evaluation of their values and derivatives, and fused derivative
 * projections. One plan per layout, derivative order, and cutoff; screening and the batch loop stay in C. */

typedef struct {
    gdft_basis_plan *plan;
    const float *points; /* (npoint, 3) */
    int64_t npoint, wid, nact_sh, nactive, ncomp;
    float *out;
    /* projections */
    int second, nspin;
    const float *grad, *hess, *wts, *axis_tgts;
    const int64_t *splits;
    float *parts;
    int64_t next;
    int failed;
} job_t;

/* Built once per (layout, derivative order, cutoff, lowest component) and kept for the life of the process by
 * BasisLayout's plan cache, so the allocations here are setup cost, not a hot path: one benzene frequency job builds
 * two plans and hits the cache forty times. The screening buffers and the term regrouping it owns are reused by every
 * block. */
gdft_basis_plan *gdft_bas_new(const gdft_basis *record, int order, int comp0) {
    if (order < 0 || order > BASIS_MAX_ORDER - 1) return NULL;
    gdft_basis_plan *plan = calloc(1, sizeof(gdft_basis_plan));
    if (!plan) return NULL;
    plan->basis = *record;
    plan->ord = order;
    plan->first_comp = comp0 < 0 ? 0 : comp0;
    plan->ncomponent = basis_comp_cnt(order);
    plan->terminal = BASIS_CHUNK;
    plan->shells = malloc((size_t)(record->nshell > 0 ? record->nshell : 1) * sizeof(int64_t));
    plan->fns = malloc((size_t)(record->nfunction > 0 ? record->nfunction : 1) * sizeof(int64_t));
    if (!plan->shells || !plan->fns) {
        free(plan->shells);
        free(plan->fns);
        free(plan);
        return NULL;
    }
    return plan;
}

void gdft_bas_free(gdft_basis_plan *plan) {
    if (!plan) return;
    free(plan->shells);
    free(plan->fns);
    free(plan);
}

/* Active shells and compact function rows of one block: a shell survives when alpha_min d^2 <= cutoff, with d the
 * distance from its center to the block's bounding sphere. Returns the active function count. */
int64_t gdft_bas_scr(gdft_basis_plan *plan, const float *points, int64_t npoint) {
    const gdft_basis *b = &plan->basis;
    if (npoint < 1) {
        plan->nactive = plan->nact_sh = plan->widest_atom = 0;
        return 0;
    }
    float ctr[3] = {0.0f, 0.0f, 0.0f};
    for (int64_t q = 0; q < npoint; q++)
        for (int a = 0; a < 3; a++) ctr[a] += points[3 * q + a];
    for (int a = 0; a < 3; a++) ctr[a] /= (float)npoint;
    float radius2 = 0.0f;
    for (int64_t q = 0; q < npoint; q++) {
        float d2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            const float d = points[3 * q + a] - ctr[a];
            d2 += d * d;
        }
        if (d2 > radius2) radius2 = d2;
    }
    const float rad = sqrtf(radius2);
    int64_t nact_sh = 0, nactive = 0, widest = 0;
    for (int64_t s = 0; s < b->nshell; s++) {
        float r2 = 0.0f;
        for (int a = 0; a < 3; a++) {
            const float d = b->ctrs[3 * s + a] - ctr[a];
            r2 += d * d;
        }
        float gap = sqrtf(r2) - rad;
        if (gap < 0.0f) gap = 0.0f;
        if (b->min_exp[s] * gap * gap > b->exp_cut) continue;
        plan->shells[nact_sh++] = s;
        if (b->nfn[s] > widest) widest = b->nfn[s];
        for (int64_t f = 0; f < b->nfn[s]; f++) plan->fns[nactive++] = b->fn0[s] + f;
    }
    /* the projection buffers one atom's shells, so the widest atom sets their size */
    int64_t most = 0;
    for (int64_t k = 0; k < nact_sh;) {
        int64_t end = k, count = 0;
        const int64_t atom = b->atoms[plan->shells[k]];
        while (end < nact_sh && b->atoms[plan->shells[end]] == atom) {
            count += b->nfn[plan->shells[end]];
            end++;
        }
        if (count > most) most = count;
        k = end;
    }
    plan->nactive = nactive;
    plan->nact_sh = nact_sh;
    plan->widest_atom = most;
    return nactive;
}

const int64_t *gdft_bas_sh(const gdft_basis_plan *plan) { return plan->shells; }

const int64_t *gdft_bas_fn(const gdft_basis_plan *plan) { return plan->fns; }

int64_t gdft_bas_maxatm(const gdft_basis_plan *plan) { return plan->widest_atom; }

/* The batch loop is the parallel axis, so a call with a handful of batches gains nothing from the workers and pays
 * for waking the pool; the caller passes the resolved machine count unconditionally and this loop decides. */
static int usable_thr_cnt(int64_t nbatch, int nthreads) {
    return nbatch > BASIS_MIN_BATS && nthreads > 1 ? nthreads : 1;
}

static void bat_points(const job_t *job, int64_t bat, float *xyz, int64_t *first, int64_t *np) {
    const int64_t start = bat * job->wid;
    *first = start;
    *np = job->npoint - start < job->wid ? job->npoint - start : job->wid;
    const float *restrict src = job->points + 3 * start;
    for (int a = 0; a < 3; a++)
        for (int64_t p = 0; p < *np; p++) xyz[a * BASIS_CHUNK + p] = src[3 * p + a];
}

static void eval_worker(void *context, int thr) {
    (void)thr;
    job_t *job = context;
    const gdft_basis_plan *plan = job->plan;
    float *mono = scr(0, plan->basis.nmonomial * BASIS_CHUNK);
    const int64_t nbatch = (job->npoint + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        float xyz[3 * BASIS_CHUNK] __attribute__((aligned(64)));
        int64_t first, np;
        bat_points(job, batch, xyz, &first, &np);
        basis_eval_blk(&plan->basis, xyz, np, plan->ord, 0, job->out + first, job->nactive * job->npoint,
                            job->npoint, plan->shells, job->nact_sh, mono);
    }
}

/* out: (ncomponent, nactive, npoint) over the compact rows of the last screening. */
int gdft_bas_eval(gdft_basis_plan *plan, const float *points, int64_t npoint, int64_t width, int nthreads,
                             float *out) {
    int64_t bat = width < 1 ? 1 : (width > BASIS_CHUNK ? BASIS_CHUNK : width);
    job_t job = {.plan = plan, .points = points, .npoint = npoint, .wid = bat, .nact_sh = plan->nact_sh,
               .nactive = plan->nactive, .out = out, .next = 0, .failed = 0};
    parallel_run(nthreads, eval_worker, &job);
    return job.failed;
}

/* Rows of one atom's shells are evaluated into a private buffer and contracted at once. */
static void proj_worker(void *context, int thr) {
    job_t *job = context;
    const gdft_basis_plan *plan = job->plan;
    const gdft_basis *b = &plan->basis;
    const int order = plan->ord;
    const int64_t ncomp = plan->ncomponent, nrow = job->second ? 6 : 3;
    const int64_t na = job->nactive, npoint = job->npoint, most = plan->widest_atom;
    float *rows = job->parts + (size_t)thr * nrow * na;
    float *phi = scr(1, ncomp * most * BASIS_CHUNK);
    float *mono = scr(0, b->nmonomial * BASIS_CHUNK);
    const int has_axis = job->axis_tgts != NULL;
    const int64_t nbatch = (npoint + job->wid - 1) / job->wid;
    FOR_EACH(batch, job->next, nbatch) {
        float xyz[3 * BASIS_CHUNK] __attribute__((aligned(64)));
        int64_t first, np;
        bat_points(job, batch, xyz, &first, &np);
        int64_t base = 0;
        for (int64_t k = 0; k < job->nact_sh;) {
            int64_t end = k, count = 0;
            const int64_t atom = b->atoms[plan->shells[k]];
            while (end < job->nact_sh && b->atoms[plan->shells[end]] == atom) {
                count += b->nfn[plan->shells[end]];
                end++;
            }
            basis_eval_blk(b, xyz, np, order, plan->first_comp, phi, count * BASIS_CHUNK, BASIS_CHUNK,
                                 plan->shells + k, end - k, mono);
            for (int64_t loc = 0; loc < count; loc++) {
                const int64_t f = base + loc;
                for (int64_t spin = 0; spin < job->nspin; spin++) {
                    const float *a = job->grad + (spin * na + f) * npoint + first;
                    const float *h = job->hess ? job->hess + (spin * na + f) * npoint + first : NULL;
                    for (int64_t comp = plan->first_comp; comp < ncomp; comp++) {
                        const float *restrict v = phi + (comp * count + loc) * BASIS_CHUNK;
                        if (job->second) {
                            for (int row = 0; row < 3; row++) {
                                const int64_t pair = job->splits[(comp * 3 + row) * 2];
                                if (pair < 0) break;
                                const int64_t axis = job->splits[(comp * 3 + row) * 2 + 1];
                                if (axis < 0) {
                                    rows[pair * na + f] += basis_dot(v, a, np);
                                } else {
                                    const float *restrict w = job->wts + (spin * 3 + axis) * npoint + first;
                                    float tot = 0.0f;
#pragma omp simd reduction(+ : tot)
                                    for (int64_t p = 0; p < np; p++) tot += v[p] * h[p] * w[p];
                                    rows[pair * na + f] += tot;
                                }
                            }
                            continue;
                        }
                        const int64_t axis = job->splits[2 * comp], other = job->splits[2 * comp + 1];
                        if (other < 0) {
                            rows[axis * na + f] += basis_dot(v, a, np);
                            continue;
                        }
                        const float *restrict wo = job->wts + (spin * 3 + other) * npoint + first;
                        const float *restrict wa = job->wts + (spin * 3 + axis) * npoint + first;
                        float along = 0.0f, across = 0.0f;
#pragma omp simd reduction(+ : along, across)
                        for (int64_t p = 0; p < np; p++) {
                            const float tgt = v[p] * h[p];
                            along += tgt * wo[p];
                            across += tgt * wa[p];
                        }
                        if (has_axis) {
                            along += basis_dot(v, job->axis_tgts + ((spin * 3 + other) * na + f) * npoint + first, np);
                            across += basis_dot(v, job->axis_tgts + ((spin * 3 + axis) * na + f) * npoint + first, np);
                        }
                        rows[axis * na + f] += along;
                        if (other != axis) rows[other * na + f] += across;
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
static void basis_reduce(float *restrict out, const float *parts, int64_t cnt, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t t = 0; t < cnt; t++) {
        float tot = 0.0f;
        for (int64_t thr = 0; thr < nthreads; thr++) tot += parts[thr * cnt + t];
        out[t] = tot;
    }
}

int gdft_bas_proj(gdft_basis_plan *plan, const float *points, int64_t npoint, int64_t width,
                            const int64_t *splits, int nspin, const float *gradient, const float *hessian,
                            const float *weights, const float *axis_targets, int second, int nthreads, float *out) {
    const int64_t cnt = (second ? 6 : 3) * plan->nactive;
    const int64_t bat = width < 1 ? 1 : (width > BASIS_CHUNK ? BASIS_CHUNK : width);
    const int thrs = usable_thr_cnt((npoint + bat - 1) / bat, nthreads);
    float *parts = scr(2, (int64_t)thrs * cnt);
    memset(parts, 0, (size_t)((int64_t)thrs * cnt) * sizeof(float));
    job_t job = {.plan = plan, .points = points, .npoint = npoint, .wid = bat,
               .nact_sh = plan->nact_sh, .nactive = plan->nactive, .ncomp = plan->ncomponent,
               .second = second, .nspin = nspin, .grad = gradient, .hess = hessian, .wts = weights,
               .axis_tgts = axis_targets, .splits = splits, .parts = parts, .next = 0, .failed = 0};
    parallel_run(thrs, proj_worker, &job);
    basis_reduce(out, parts, cnt, thrs);
    return job.failed;
}
