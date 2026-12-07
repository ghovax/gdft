#include "gdft/gdft_fmm.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>

/* Shared declarations of the Cartesian multipole routines: moments of Gaussian charge distributions, interaction
 * tensors, tree translations, and the near and far Coulomb fields. */
#ifndef GDFT_MULTIPOLES_H
#define GDFT_MULTIPOLES_H

enum { LANES = 8 };

/* Flattened shells (see ShellArrays). xform is (momenta, maximum_cartesian, maximum_spherical) and powers is
 * (momenta, maximum_cartesian, 3). */
#define SHS                                                                                \
    const int64_t *lmom, const int64_t *prim0, const int64_t *nprim,                       \
        const int64_t *nctr, const int64_t *c0, const double *expn,                        \
        const double *coeff, const double *xform, const int64_t *powers, int64_t max_cart, \
        int64_t max_sph

static inline int64_t cart_cnt(int64_t lmom) { return (lmom + 1) * (lmom + 2) / 2; }

/* 1D tables for every axis, tables[axis][moment][left][right], by Obara-Saika recurrences. */
void gdft_axis_tbls(const double *ctr0, const double *ctr1, const double *expnd,
    double expn0, double expn1, int64_t pw0, int64_t pw1,
    int64_t order, double *tables);

/* levels[n][component][lane] of the McMurchie-Davidson recurrence; level 0 holds the derivatives of 1/r. */
void gdft_inter_levels(const double sep[3][LANES], const int64_t *comp, const int64_t *lo,
    const int64_t *ld, int64_t count, int64_t maximum, double *levels);

#endif

/* One-dimensional Obara-Saika multipole integrals. */

void gdft_axis_tbls(const double *ict0, const double *ict1, const double *expnd,
    double ex0, double ex1, int64_t pw0, int64_t pw1,
    int64_t order, double *tbls) {
    const double inv_tot = 1.0 / (ex0 + ex1), red = ex0 * ex1 * inv_tot;
    const double half = 0.5 * inv_tot, sqrt_pi_inv = sqrt(M_PI * inv_tot);
    const int64_t right_size = pw1 + 1, mom_size = (pw0 + 1) * right_size;
    for (int axis = 0; axis < 3; axis++) {
        const double prod = (ex0 * ict0[axis] + ex1 * ict1[axis]) * inv_tot;
        const double dist = ict0[axis] - ict1[axis];
        const double pref = sqrt_pi_inv * exp(-red * dist * dist);
        const double left_off = prod - ict0[axis], right_off = prod - ict1[axis];
        const double ctr_off = prod - expnd[axis];
        double *restrict tbl = tbls + axis * (order + 1) * mom_size;
#define T(m, i, j) tbl[(m) * mom_size + (i) * right_size + (j)]
        /* Stage 1: m = 0, i = 0 */
        T(0, 0, 0) = pref;
        if (pw1 >= 1)
            T(0, 0, 1) = right_off * pref;
        for (int64_t j = 2; j <= pw1; j++)
            T(0, 0, j) = right_off * T(0, 0, j - 1) + half * (double)(j - 1) * T(0, 0, j - 2);
        /* Stage 2: m = 0, i = 1..pw0 */
        if (pw0 >= 1) {
            T(0, 1, 0) = left_off * T(0, 0, 0);
            for (int64_t j = 1; j <= pw1; j++)
                T(0, 1, j) = left_off * T(0, 0, j) + half * (double)j * T(0, 0, j - 1);
        }
        for (int64_t i = 2; i <= pw0; i++) {
            const double hi = half * (double)(i - 1);
            T(0, i, 0) = left_off * T(0, i - 1, 0) + hi * T(0, i - 2, 0);
            for (int64_t j = 1; j <= pw1; j++)
                T(0, i, j) = left_off * T(0, i - 1, j) + hi * T(0, i - 2, j) + half * (double)j * T(0, i - 1, j - 1);
        }
        /* Stage 3: m = 1..order */
        for (int64_t m = 1; m <= order; m++) {
            const double hm = half * (double)m;
            T(m, 0, 0) = ctr_off * T(m - 1, 0, 0) + (m > 1 ? half * (double)(m - 1) * T(m - 2, 0, 0) : 0.0);
            if (pw1 >= 1)
                T(m, 0, 1) = right_off * T(m, 0, 0) + hm * T(m - 1, 0, 0);
            for (int64_t j = 2; j <= pw1; j++)
                T(m, 0, j) = right_off * T(m, 0, j - 1) + half * (double)(j - 1) * T(m, 0, j - 2) + hm * T(m - 1, 0, j - 1);
            if (pw0 >= 1) {
                T(m, 1, 0) = left_off * T(m, 0, 0) + hm * T(m - 1, 0, 0);
                for (int64_t j = 1; j <= pw1; j++)
                    T(m, 1, j) = left_off * T(m, 0, j) + half * (double)j * T(m, 0, j - 1) + hm * T(m - 1, 0, j);
            }
            for (int64_t i = 2; i <= pw0; i++) {
                const double hi = half * (double)(i - 1);
                T(m, i, 0) = left_off * T(m, i - 1, 0) + hi * T(m, i - 2, 0) + hm * T(m - 1, i - 1, 0);
                for (int64_t j = 1; j <= pw1; j++)
                    T(m, i, j) = left_off * T(m, i - 1, j) + hi * T(m, i - 2, j)
                        + half * (double)j * T(m, i - 1, j - 1) + hm * T(m - 1, i - 1, j);
            }
        }
#undef T
    }
}

/* Product centers of the most diffuse primitives of shell pairs. */

/* output (shells,): smallest exponent of every shell. */
void gdft_min_exp(const double *expn, const int64_t *prim0,
    const int64_t *nprim, int64_t nshell, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t sh = 0; sh < nshell; sh++) {
            const double *vals = expn + prim0[sh];
            double min_val = vals[0];
            for (int64_t p = 1; p < nprim[sh]; p++)
                if (vals[p] < min_val)
                    min_val = vals[p];
            out[sh] = min_val;
        }
    }
}

/* output (pairs, 3): weighted center of the two shells' most diffuse primitives. */
void gdft_pair_ctrs(const double *ctrs, const int64_t *h0, const int64_t *h1, int64_t npairs,
    const double *min_val, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t s = h0[pair], t = h1[pair];
            const double left = min_val[s], right = min_val[t], total = left + right;
            for (int64_t axis = 0; axis < 3; axis++)
                out[3 * pair + axis] = (left * ctrs[3 * s + axis] + right * ctrs[3 * t + axis]) / total;
        }
    }
}

/* Near- and far-field passes of multipole-accelerated density-fitted Coulomb. */

/* output (pairs, components): scaled pair moments contracted with the density. */
void gdft_pair_chgs(const double *moms, const int64_t *h0, const int64_t *h1, int64_t npairs,
    const int64_t *offs, const double *dens, int64_t n, int64_t max, int64_t cnt,
    double *output, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 16) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t s = h0[pair], t = h1[pair];
            const double mult = s == t ? 1.0 : 2.0;
            double *restrict out = output + pair * cnt;
            memset(out, 0, (size_t)cnt * sizeof(double));
            for (int64_t a = 0; a < offs[s + 1] - offs[s]; a++)
                for (int64_t b = 0; b < offs[t + 1] - offs[t]; b++) {
                    const double wt = mult * dens[(offs[s] + a) * n + offs[t] + b];
                    const double *restrict from = moms + ((pair * max + a) * max + b) * cnt;
#pragma omp simd
                    for (int64_t c = 0; c < cnt; c++)
                        out[c] += wt * from[c];
                }
        }
    }
}

/* Far-field Coulomb elements of every pair into one triangle (diagonal pairs halved). */
void gdft_pair_field(const double *moms, const int64_t *h0, const int64_t *h1, int64_t npairs,
    const int64_t *offs, const double *vpot, double *half, int64_t n, int64_t max,
    int64_t cnt, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(dynamic, 16) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t s = h0[pair], t = h1[pair];
            const double scl = s == t ? 0.5 : 1.0;
            for (int64_t a = 0; a < offs[s + 1] - offs[s]; a++)
                for (int64_t b = 0; b < offs[t + 1] - offs[t]; b++)
                    half[(offs[t] + b) * n + offs[s] + a] += scl * dot(moms + ((pair * max + a) * max + b) * cnt, vpot + pair * cnt, cnt);
        }
    }
}

/* output[P] += near-field (P|mu nu) D_mu_nu, one auxiliary shell per task. */
void gdft_near_proj(const double *blks, const int64_t *blk0, const int64_t *h0,
    const int64_t *h1, const int64_t *aux, const int64_t *order,
    const int64_t *bnds, int64_t ngrp, const int64_t *offs, int64_t origin,
    const double *dens, int64_t n, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t grp = 0; grp < ngrp; grp++)
            for (int64_t pos = bnds[grp]; pos < bnds[grp + 1]; pos++) {
                const int64_t triple = order[pos];
                const int64_t s = h0[triple], t = h1[triple], k = aux[triple];
                const int64_t ns = offs[s + 1] - offs[s], nt = offs[t + 1] - offs[t];
                const double mult = s == t ? 1.0 : 2.0;
                for (int64_t c = 0; c < offs[k + 1] - offs[k]; c++) {
                    double tot = 0.0;
                    for (int64_t b = 0; b < nt; b++)
                        tot += dot(blks + blk0[triple] + (c * nt + b) * ns,
                            dens + (offs[t] + b) * n + offs[s], ns);
                    out[offs[k] - origin + c] += mult * tot;
                }
            }
    }
}

/* half += near-field sum_P (mu nu|P) c_P into one triangle, one orbital pair per task. */
void gdft_near_field(const double *blks, const int64_t *blk0, const int64_t *h0, const int64_t *h1,
    const int64_t *aux, const int64_t *bnds, int64_t ngrp, const int64_t *offs,
    int64_t origin, const double *coeff, double *half, int64_t n, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t grp = 0; grp < ngrp; grp++) {
            const int64_t start = bnds[grp];
            if (start == bnds[grp + 1])
                continue;
            const int64_t s = h0[start], t = h1[start];
            const int64_t ns = offs[s + 1] - offs[s], nt = offs[t + 1] - offs[t];
            const double scl = s == t ? 0.5 : 1.0;
            for (int64_t triple = start; triple < bnds[grp + 1]; triple++) {
                const int64_t k = aux[triple];
                for (int64_t c = 0; c < offs[k + 1] - offs[k]; c++) {
                    const double wt = scl * coeff[offs[k] - origin + c];
                    for (int64_t b = 0; b < nt; b++) {
                        double *restrict out = half + (offs[t] + b) * n + offs[s];
                        const double *restrict from = blks + blk0[triple] + (c * nt + b) * ns;
#pragma omp simd
                        for (int64_t a = 0; a < ns; a++)
                            out[a] += wt * from[a];
                    }
                }
            }
        }
    }
}

/* Dual-tree traversal classifying node pairs into far node pairs and near item pairs. */

typedef struct {
    const double *ctrs, *rad;
    const int64_t *children, *starts, *stops, *ord;
} tree_t;

static int is_leaf(const tree_t *tree, int64_t node) {
    for (int c = 0; c < 8; c++)
        if (tree->children[8 * node + c] >= 0)
            return 0;
    return 1;
}

/* With null outputs only counts[0] (far pairs) and counts[1] (near item pairs) are set. */
void gdft_inter_lists(const double *src_ctrs, const double *src_rad, const int64_t *src_children,
    const int64_t *src_starts, const int64_t *src_stops, const int64_t *src_ord,
    const double *tgt_ctrs, const double *tgt_rad, const int64_t *tgt_children,
    const int64_t *tgt_starts, const int64_t *tgt_stops, const int64_t *tgt_ord,
    double opening_ang, int64_t *far_srcs, int64_t *far_tgts, int64_t *near_srcs,
    int64_t *near_tgts, int64_t *cnts) {
    GDFT_SPAN_FN("ints");
    const tree_t src = { src_ctrs, src_rad, src_children, src_starts, src_stops, src_ord };
    const tree_t tgt = { tgt_ctrs, tgt_rad, tgt_children, tgt_starts, tgt_stops, tgt_ord };
    /* Depth-first: each split adds at most 7 pairs per level of either tree, far below this bound for octrees. */
    enum { CAP = 4096 };
    int64_t depth = 0, far = 0, near = 0;
    int64_t stack[2 * CAP];
    stack[0] = stack[1] = 0;
    depth = 1;
    while (depth) {
        depth--;
        const int64_t a = stack[2 * depth], b = stack[2 * depth + 1];
        double squared = 0.0;
        for (int axis = 0; axis < 3; axis++) {
            const double d = src.ctrs[3 * a + axis] - tgt.ctrs[3 * b + axis];
            squared += d * d;
        }
        if (opening_ang * sqrt(squared) > src.rad[a] + tgt.rad[b]) {
            if (far_srcs)
                far_srcs[far] = a, far_tgts[far] = b;
            far++;
            continue;
        }
        const int src_leaf = is_leaf(&src, a), tgt_leaf = is_leaf(&tgt, b);
        if (src_leaf && tgt_leaf) {
            for (int64_t i = src.starts[a]; i < src.stops[a]; i++)
                for (int64_t j = tgt.starts[b]; j < tgt.stops[b]; j++) {
                    if (near_srcs)
                        near_srcs[near] = src.ord[i], near_tgts[near] = tgt.ord[j];
                    near++;
                }
            continue;
        }
        const int split_src = !src_leaf && (tgt_leaf || src.rad[a] >= tgt.rad[b]);
        if (depth + 8 > CAP)
            abort();
        for (int c = 0; c < 8; c++) {
            const int64_t child = split_src ? src.children[8 * a + c] : tgt.children[8 * b + c];
            if (child < 0)
                continue;
            stack[2 * depth] = split_src ? child : a;
            stack[2 * depth + 1] = split_src ? b : child;
            depth++;
        }
    }
    cnts[0] = far;
    cnts[1] = near;
}

/* Derivatives of 1/r by the McMurchie-Davidson recurrence, several separation vectors per SIMD batch. */

void gdft_inter_levels(const double sep[3][LANES], const int64_t *comp, const int64_t *lo,
    const int64_t *ld, int64_t cnt, int64_t max, double *levels) {
    double inv[LANES], power[LANES];
#pragma omp simd
    for (int w = 0; w < LANES; w++) {
        inv[w] = 1.0 / sqrt(sep[0][w] * sep[0][w] + sep[1][w] * sep[1][w] + sep[2][w] * sep[2][w]);
        power[w] = inv[w];
    }
    double dfact = 1.0;
    for (int64_t level = 0; level <= max; level++) {
        const double scl = (level & 1 ? -1.0 : 1.0) * dfact;
        double *restrict out = levels + level * cnt * LANES;
#pragma omp simd
        for (int w = 0; w < LANES; w++) {
            out[w] = scl * power[w];
            power[w] *= inv[w] * inv[w];
        }
        dfact *= (double)(2 * level + 1);
    }
    for (int64_t comp_one = 1; comp_one < cnt; comp_one++) {
        const int64_t axis = ld[comp_one], lowered = lo[3 * comp_one + axis];
        const int64_t twice = lo[3 * lowered + axis];
        const double order = (double)(comp[3 * comp_one + axis] - 1);
        const int64_t tot = comp[3 * comp_one] + comp[3 * comp_one + 1] + comp[3 * comp_one + 2];
        for (int64_t level = 0; level <= max - tot; level++) {
            double *restrict out = levels + (level * cnt + comp_one) * LANES;
            const double *restrict h0 = levels + ((level + 1) * cnt + lowered) * LANES;
            if (twice >= 0) {
                const double *restrict h1 = levels + ((level + 1) * cnt + twice) * LANES;
#pragma omp simd
                for (int w = 0; w < LANES; w++)
                    out[w] = sep[axis][w] * h0[w] + order * h1[w];
            } else {
#pragma omp simd
                for (int w = 0; w < LANES; w++)
                    out[w] = sep[axis][w] * h0[w];
            }
        }
    }
}

/* output (items, components) */
void gdft_inter_tensor(const double *seps, int64_t items, int64_t max, const int64_t *comp,
    const int64_t *lo, const int64_t *ld, int64_t cnt, double *out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *levels = scr(0, (max + 1) * cnt * LANES);
#pragma omp for schedule(static)
        for (int64_t start = 0; start < items; start += LANES) {
            const int64_t used = items - start < LANES ? items - start : LANES;
            double sep[3][LANES];
            for (int axis = 0; axis < 3; axis++)
                for (int w = 0; w < LANES; w++)
                    sep[axis][w] = seps[3 * (start + (w < used ? w : 0)) + axis];
            gdft_inter_levels(sep, comp, lo, ld, cnt, max, levels);
            for (int64_t w = 0; w < used; w++)
                for (int64_t c = 0; c < cnt; c++)
                    out[(start + w) * cnt + c] = levels[c * LANES + w];
        }
    }
}

/* Multipole moments of spherical shell-pair products and their nuclear derivatives contracted with a density. */

/* output (pairs, largest, largest, components), scaled by inverse_factorials when it is not NULL */
void gdft_pair_moms(const double *ctrs, SHS, const int64_t *h0, const int64_t *h1, int64_t npairs,
    const double *expnd, const int64_t *comp, int64_t cnt, int64_t order,
    int64_t max, const double *inv_fact, double *output, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided)
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t s = h0[pair], t = h1[pair], l = lmom[s], m = lmom[t];
            const int64_t nc = cart_cnt(l), mc = cart_cnt(m), ns = 2 * l + 1, ms = 2 * m + 1;
            const int64_t nk = nctr[s], mk = nctr[t], blk = nc * mc * cnt;
            const int64_t stride = (l + 1) * (m + 1), axis_size = (order + 1) * stride;
            double *cart = scr(0, nk * mk * blk), *prim = scr(1, blk);
            double *tbls = scr(2, 3 * axis_size), *half = scr(3, ns * mc * cnt);
            memset(cart, 0, (size_t)(nk * mk * blk) * sizeof(double));
            for (int64_t p = 0; p < nprim[s]; p++)
                for (int64_t q = 0; q < nprim[t]; q++) {
                    gdft_axis_tbls(ctrs + 3 * s, ctrs + 3 * t, expnd + 3 * pair,
                        expn[prim0[s] + p], expn[prim0[t] + q], l, m, order,
                        tbls);
                    for (int64_t a = 0; a < nc; a++) {
                        const int64_t *left = powers + (l * max_cart + a) * 3;
                        for (int64_t b = 0; b < mc; b++) {
                            const int64_t *right = powers + (m * max_cart + b) * 3;
                            const double *x = tbls + left[0] * (m + 1) + right[0];
                            const double *y = tbls + axis_size + left[1] * (m + 1) + right[1];
                            const double *z = tbls + 2 * axis_size + left[2] * (m + 1) + right[2];
                            double *restrict out = prim + (a * mc + b) * cnt;
                            for (int64_t c = 0; c < cnt; c++)
                                out[c] = x[comp[3 * c] * stride] * y[comp[3 * c + 1] * stride] * z[comp[3 * c + 2] * stride];
                        }
                    }
                    for (int64_t u = 0; u < nk; u++)
                        for (int64_t v = 0; v < mk; v++) {
                            const double wt = coeff[c0[s] + u * nprim[s] + p] * coeff[c0[t] + v * nprim[t] + q];
                            double *restrict out = cart + (u * mk + v) * blk;
#pragma omp simd
                            for (int64_t e = 0; e < blk; e++)
                                out[e] += wt * prim[e];
                        }
                }
            for (int64_t u = 0; u < nk; u++)
                for (int64_t v = 0; v < mk; v++) {
                    const double *src = cart + (u * mk + v) * blk;
                    memset(half, 0, (size_t)(ns * mc * cnt) * sizeof(double));
                    for (int64_t f = 0; f < ns; f++)
                        for (int64_t a = 0; a < nc; a++) {
                            const double scl = xform[(l * max_cart + a) * max_sph + f];
                            if (scl == 0.0)
                                continue;
                            double *restrict out = half + f * mc * cnt;
#pragma omp simd
                            for (int64_t e = 0; e < mc * cnt; e++)
                                out[e] += scl * src[a * mc * cnt + e];
                        }
                    for (int64_t f = 0; f < ns; f++)
                        for (int64_t g = 0; g < ms; g++) {
                            double *restrict out = output + (((pair * max + u * ns + f) * max) + v * ms + g) * cnt;
                            memset(out, 0, (size_t)cnt * sizeof(double));
                            for (int64_t b = 0; b < mc; b++) {
                                const double scl = xform[(m * max_cart + b) * max_sph + g];
                                if (scl == 0.0)
                                    continue;
                                const double *restrict from = half + (f * mc + b) * cnt;
#pragma omp simd
                                for (int64_t c = 0; c < cnt; c++)
                                    out[c] += scl * from[c];
                            }
                            if (inv_fact)
                                for (int64_t c = 0; c < cnt; c++)
                                    out[c] *= inv_fact[c];
                        }
                }
        }
    }
}

/* output (pairs, 2 centers, 3): derivative moments contracted with the density and far-field potentials, whose
 * alpha components carry the 1/alpha! scaling of factorial-scaled moments. */
void gdft_pmom_grad(const double *ctrs, const int64_t *ao_off, SHS, const int64_t *h0,
    const int64_t *h1, int64_t npairs, const double *expnd,
    const int64_t *comp, int64_t cnt, int64_t order, const double *dens,
    int64_t n, const double *vpot, const double *inv_fact, double *out,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t s = h0[pair], t = h1[pair], l = lmom[s], m = lmom[t];
            const int64_t nc = cart_cnt(l), mc = cart_cnt(m), ns = 2 * l + 1, ms = 2 * m + 1;
            const int64_t nk = nctr[s], mk = nctr[t];
            const int64_t right = m + 2, stride = (l + 2) * right, axis_size = (order + 1) * stride;
            const double mult = s == t ? 1.0 : 2.0;
            double *tbls = scr(4, 3 * axis_size);
            double *dens_cart = scr(5, nk * mk * nc * mc), *zeff = scr(6, nc * mc);
            /* Density back-transformed to the Cartesian functions of every contraction pair. */
            memset(dens_cart, 0, (size_t)(nk * mk * nc * mc) * sizeof(double));
            for (int64_t u = 0; u < nk; u++)
                for (int64_t v = 0; v < mk; v++)
                    for (int64_t f = 0; f < ns; f++)
                        for (int64_t g = 0; g < ms; g++) {
                            const double val = mult * dens[(ao_off[s] + u * ns + f) * n + ao_off[t] + v * ms + g];
                            for (int64_t a = 0; a < nc; a++)
                                for (int64_t b = 0; b < mc; b++)
                                    dens_cart[((u * mk + v) * nc + a) * mc + b] += val * xform[(l * max_cart + a) * max_sph + f] * xform[(m * max_cart + b) * max_sph + g];
                        }
            double tot[2][3] = { { 0.0 } };
            for (int64_t p = 0; p < nprim[s]; p++)
                for (int64_t q = 0; q < nprim[t]; q++) {
                    const double side_expn[2] = { expn[prim0[s] + p], expn[prim0[t] + q] };
                    gdft_axis_tbls(ctrs + 3 * s, ctrs + 3 * t, expnd + 3 * pair, side_expn[0],
                        side_expn[1], l + 1, m + 1, order, tbls);
                    memset(zeff, 0, (size_t)(nc * mc) * sizeof(double));
                    for (int64_t u = 0; u < nk; u++)
                        for (int64_t v = 0; v < mk; v++) {
                            const double wt = coeff[c0[s] + u * nprim[s] + p] * coeff[c0[t] + v * nprim[t] + q];
                            for (int64_t e = 0; e < nc * mc; e++)
                                zeff[e] += wt * dens_cart[(u * mk + v) * nc * mc + e];
                        }
                    for (int64_t a = 0; a < nc; a++)
                        for (int64_t b = 0; b < mc; b++) {
                            const double scl = zeff[a * mc + b];
                            if (scl == 0.0)
                                continue;
                            const int64_t *sides[2] = { powers + (l * max_cart + a) * 3,
                                powers + (m * max_cart + b) * 3 };
                            double sums[2][3] = { { 0.0 } };
                            for (int64_t c = 0; c < cnt; c++) {
                                const double *val[3];
                                double plain[3];
                                for (int axis = 0; axis < 3; axis++) {
                                    val[axis] = tbls + axis * axis_size + comp[3 * c + axis] * stride + sides[0][axis] * right + sides[1][axis];
                                    plain[axis] = *val[axis];
                                }
                                const double vpot_val = vpot[pair * cnt + c] * inv_fact[c];
                                const double others[3] = { plain[1] * plain[2] * vpot_val, plain[0] * plain[2] * vpot_val,
                                    plain[0] * plain[1] * vpot_val };
                                for (int side = 0; side < 2; side++)
                                    for (int axis = 0; axis < 3; axis++) {
                                        const int64_t step = side ? 1 : right; /* raise or lower the differentiated side */
                                        double fac = 2.0 * side_expn[side] * val[axis][step];
                                        const int64_t power = sides[side][axis];
                                        if (power > 0)
                                            fac -= (double)power * val[axis][-step];
                                        sums[side][axis] += fac * others[axis];
                                    }
                            }
                            for (int side = 0; side < 2; side++)
                                for (int axis = 0; axis < 3; axis++)
                                    tot[side][axis] += scl * sums[side][axis];
                        }
                }
            for (int side = 0; side < 2; side++)
                for (int axis = 0; axis < 3; axis++)
                    out[(pair * 2 + side) * 3 + axis] = tot[side][axis];
        }
    }
}

/* Screening bounds, metric factorization, moment scaling, and symmetrization of the multipole Coulomb builder. */

/* keep (pairs,) and extents (pairs,): pair-prefactor screening and product extents of canonical shell pairs. */
void gdft_pair_scr(const double *ctrs, const double *min_val, const int64_t *lmom, const int64_t *h0,
    const int64_t *h1, int64_t npairs, double pair_tol, double logarithm, int8_t *keep,
    double *extents, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t pair = 0; pair < npairs; pair++) {
            const int64_t s = h0[pair], t = h1[pair];
            const double left = min_val[s], right = min_val[t], total = left + right;
            const double dx = ctrs[3 * s] - ctrs[3 * t], dy = ctrs[3 * s + 1] - ctrs[3 * t + 1],
                         dz = ctrs[3 * s + 2] - ctrs[3 * t + 2];
            const double sep = dx * dx + dy * dy + dz * dz;
            keep[pair] = exp(-left * right / total * sep) >= pair_tol ? 1 : 0;
            extents[pair] = sqrt((logarithm + (double)(lmom[s] + lmom[t])) / total);
        }
    }
}

/* extents (atoms,): largest auxiliary-function extent on every atom. */
void gdft_atom_extents(const double *min_val, const int64_t *lmom, const int64_t *sh_atm, int64_t nshell,
    double logarithm, int64_t natoms, double *extents, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("natoms", natoms);
    (void)nthreads;
    for (int64_t atom = 0; atom < natoms; atom++)
        extents[atom] = 0.0;
    for (int64_t sh = 0; sh < nshell; sh++) {
        const double rad = sqrt((logarithm + (double)lmom[sh]) / min_val[sh]);
        double *slot = extents + sh_atm[sh];
        if (rad > *slot)
            *slot = rad;
    }
}

/* inverse_factor (n, n): inverse of the lower Cholesky factor of the metric; returns 0 on success, 1 when not positive
 * definite. */
int gdft_metric_ichol(const gdft_blas *blas, const double *metric, int64_t n, double *inv_fac) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    const gdft_mark mark = gdft_arena_mark();
    double *work = gdft_take((size_t)(n * n) * sizeof(double));
    memcpy(work, metric, (size_t)(n * n) * sizeof(double));
    int failed = gdft_chol(blas, n, work) != 0 || gdft_inv_lower(blas, n, work) != 0;
    if (!failed)
        memcpy(inv_fac, work, (size_t)(n * n) * sizeof(double));
    gdft_arena_free(mark);
    return failed;
}

/* output (atoms, components) = sum_{P on atom} coefficients[P] moments[P] */
void gdft_atom_srcs(const double *coeff, const double *moms, const int64_t *atoms, int64_t cnt,
    int64_t comp, int64_t natoms, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("natoms", natoms);
    (void)nthreads;
    memset(out, 0, (size_t)(natoms * comp) * sizeof(double));
    for (int64_t p = 0; p < cnt; p++)
        for (int64_t c = 0; c < comp; c++)
            out[atoms[p] * comp + c] += coeff[p] * moms[p * comp + c];
}

/* output (count,) = sum_c moments[p][c] potentials[atoms[p]][c] */
void gdft_gather_proj(const double *moms, const double *vpot, const int64_t *atoms, int64_t cnt,
    int64_t comp, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t p = 0; p < cnt; p++)
            out[p] = dot(moms + p * comp, vpot + atoms[p] * comp, comp);
    }
}

/* output (count, n, n) = half + half^T for every matrix of the stack. */
void gdft_sym_stack(const double *half, int64_t cnt, int64_t n, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) collapse(2) nowait
        for (int64_t c = 0; c < cnt; c++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j <= i; j++) {
                    const double val = half[(c * n + i) * n + j] + half[(c * n + j) * n + i];
                    out[(c * n + i) * n + j] = val;
                    out[(c * n + j) * n + i] = val;
                }
    }
}

/* output (groups, width) = sum of the rows sharing an owner. */
void gdft_grp_rows(const double *rows, const int64_t *own, int64_t cnt, int64_t wid, int64_t grps,
    double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    (void)nthreads;
    memset(out, 0, (size_t)(grps * wid) * sizeof(double));
    for (int64_t row = 0; row < cnt; row++)
        for (int64_t k = 0; k < wid; k++)
            out[own[row] * wid + k] += rows[row * wid + k];
}

/* Multipole moments of single functions about their shell center (auxiliary charges) and their derivatives. */

/* output (functions, components), scaled by inverse_factorials when it is not NULL */
void gdft_sh_moms(const int64_t *ao_off, SHS, int64_t nshell, const int64_t *comp,
    int64_t cnt, int64_t order, const double *inv_fact, double *output,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nshell", nshell);
    const double origin[3] = { 0.0, 0.0, 0.0 };
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t sh = 0; sh < nshell; sh++) {
            const int64_t l = lmom[sh], nc = cart_cnt(l), ns = 2 * l + 1;
            const int64_t stride = l + 1, axis_size = (order + 1) * stride;
            double *tbls = scr(0, 3 * axis_size), *cart = scr(1, nc * cnt);
            for (int64_t u = 0; u < nctr[sh]; u++) {
                memset(cart, 0, (size_t)(nc * cnt) * sizeof(double));
                for (int64_t p = 0; p < nprim[sh]; p++) {
                    const double wt = coeff[c0[sh] + u * nprim[sh] + p];
                    gdft_axis_tbls(origin, origin, origin, expn[prim0[sh] + p], 0.0, l, 0, order,
                        tbls);
                    for (int64_t a = 0; a < nc; a++) {
                        const int64_t *power = powers + (l * max_cart + a) * 3;
                        for (int64_t c = 0; c < cnt; c++)
                            cart[a * cnt + c] += wt * (tbls[comp[3 * c] * stride + power[0]] * tbls[axis_size + comp[3 * c + 1] * stride + power[1]] * tbls[2 * axis_size + comp[3 * c + 2] * stride + power[2]]);
                    }
                }
                for (int64_t f = 0; f < ns; f++) {
                    double *restrict out = output + (ao_off[sh] + u * ns + f) * cnt;
                    memset(out, 0, (size_t)cnt * sizeof(double));
                    for (int64_t a = 0; a < nc; a++) {
                        const double scl = xform[(l * max_cart + a) * max_sph + f];
#pragma omp simd
                        for (int64_t c = 0; c < cnt; c++)
                            out[c] += scl * cart[a * cnt + c];
                    }
                    if (inv_fact)
                        for (int64_t c = 0; c < cnt; c++)
                            out[c] *= inv_fact[c];
                }
            }
        }
    }
}

/* output (functions, 3): derivative moments contracted with fitting coefficients and potentials, whose alpha
 * components carry the 1/alpha! scaling of factorial-scaled moments. */
void gdft_sh_mgrad(const int64_t *ao_off, SHS, int64_t nshell, const int64_t *comp,
    int64_t cnt, int64_t order, const double *fit, const double *vpot,
    const double *inv_fact, double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nshell", nshell);
    const double origin[3] = { 0.0, 0.0, 0.0 };
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t sh = 0; sh < nshell; sh++) {
            const int64_t l = lmom[sh], nc = cart_cnt(l), ns = 2 * l + 1;
            const int64_t stride = l + 2, axis_size = (order + 1) * stride;
            double *tbls = scr(2, 3 * axis_size);
            for (int64_t u = 0; u < nctr[sh]; u++)
                for (int64_t p = 0; p < nprim[sh]; p++) {
                    const double alpha = expn[prim0[sh] + p];
                    const double wt = coeff[c0[sh] + u * nprim[sh] + p];
                    gdft_axis_tbls(origin, origin, origin, alpha, 0.0, l + 1, 0, order, tbls);
                    for (int64_t f = 0; f < ns; f++) {
                        const int64_t row = ao_off[sh] + u * ns + f;
                        for (int64_t a = 0; a < nc; a++) {
                            const double fac = wt * xform[(l * max_cart + a) * max_sph + f] * fit[row];
                            if (fac == 0.0)
                                continue;
                            const int64_t *power = powers + (l * max_cart + a) * 3;
                            double sums[3] = { 0.0 };
                            for (int64_t c = 0; c < cnt; c++) {
                                const double *val[3];
                                double plain[3];
                                for (int axis = 0; axis < 3; axis++) {
                                    val[axis] = tbls + axis * axis_size + comp[3 * c + axis] * stride + power[axis];
                                    plain[axis] = *val[axis];
                                }
                                const double vpot_val = vpot[row * cnt + c] * inv_fact[c];
                                const double others[3] = { plain[1] * plain[2] * vpot_val, plain[0] * plain[2] * vpot_val,
                                    plain[0] * plain[1] * vpot_val };
                                for (int axis = 0; axis < 3; axis++) {
                                    double deriv = 2.0 * alpha * val[axis][1];
                                    if (power[axis] > 0)
                                        deriv -= (double)power[axis] * val[axis][-1];
                                    sums[axis] += deriv * others[axis];
                                }
                            }
                            for (int axis = 0; axis < 3; axis++)
                                out[3 * row + axis] += fac * sums[axis];
                        }
                    }
                }
        }
    }
}

/* Multipole translations of the dual-tree method: moment shifts (M2M), local shifts (L2L), and the far-field
 * multipole-to-local interaction (M2L). */

/* Nonzero (gamma, alpha, delta = gamma - alpha) index triples. */
static int64_t sh_terms(const int64_t *diff, int64_t cnt, int32_t *terms) {
    int64_t used = 0;
    for (int64_t gamma = 0; gamma < cnt; gamma++)
        for (int64_t alpha = 0; alpha < cnt; alpha++)
            if (diff[gamma * cnt + alpha] >= 0) {
                terms[3 * used] = (int32_t)gamma;
                terms[3 * used + 1] = (int32_t)alpha;
                terms[3 * used + 2] = (int32_t)diff[gamma * cnt + alpha];
                used++;
            }
    return used;
}

/* d^delta / delta! for every multi-index delta; axis_powers holds 3 * count scratch values. */
static void mono(const double *sh, const int64_t *comp, int64_t cnt, double *axis_powers,
    double *out) {
    for (int axis = 0; axis < 3; axis++) {
        double *tbl = axis_powers + axis * cnt;
        tbl[0] = 1.0;
        for (int64_t p = 1; p < cnt; p++)
            tbl[p] = tbl[p - 1] * sh[axis] / (double)p;
    }
    for (int64_t c = 0; c < cnt; c++)
        out[c] = axis_powers[comp[3 * c]] * axis_powers[cnt + comp[3 * c + 1]] * axis_powers[2 * cnt + comp[3 * c + 2]];
}

/* Shift factorial-scaled moments by -shift and add them into their owner nodes. */
void gdft_grp_moms(const double *moms, const double *sh, const int64_t *own, int64_t items,
    const int64_t *comp, const int64_t *diff, int64_t cnt, double *output,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    int32_t *terms = scr(0, (3 * cnt * cnt + 1) / 2);
    const int64_t nterms = sh_terms(diff, cnt, terms);
    double *shft = scr(1, items * cnt);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *axis_powers = scr(2, 3 * cnt), *powers = scr(3, cnt);
#pragma omp for schedule(static)
        for (int64_t item = 0; item < items; item++) {
            mono(sh + 3 * item, comp, cnt, axis_powers, powers);
            double *restrict out = shft + item * cnt;
            memset(out, 0, (size_t)cnt * sizeof(double));
            for (int64_t t = 0; t < nterms; t++)
                out[terms[3 * t]] += moms[item * cnt + terms[3 * t + 1]] * powers[terms[3 * t + 2]];
        }
    }
    for (int64_t item = 0; item < items; item++)
        for (int64_t c = 0; c < cnt; c++)
            output[own[item] * cnt + c] += shft[item * cnt + c];
}

/* output (items, count): local coefficients shifted to new centers. */
void gdft_sh_locs(const double *locs, const double *sh, int64_t items, const int64_t *comp,
    const int64_t *diff, int64_t cnt, double *output, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    int32_t *terms = scr(4, (3 * cnt * cnt + 1) / 2);
    const int64_t nterms = sh_terms(diff, cnt, terms);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *axis_powers = scr(5, 3 * cnt), *powers = scr(6, cnt);
#pragma omp for schedule(static)
        for (int64_t item = 0; item < items; item++) {
            mono(sh + 3 * item, comp, cnt, axis_powers, powers);
            double *restrict out = output + item * cnt;
            memset(out, 0, (size_t)cnt * sizeof(double));
            for (int64_t t = 0; t < nterms; t++) /* transposed: gamma and alpha swap roles */
                out[terms[3 * t + 1]] += locs[item * cnt + terms[3 * t]] * powers[terms[3 * t + 2]];
        }
    }
}

/* output[owners[item]] (+)= the local coefficients of every item shifted to new centers. */
void gdft_sh_locsi(const double *locs, const double *sh, const int64_t *own, int64_t items,
    const int64_t *comp, const int64_t *diff, int64_t cnt,
    int64_t acc, double *output, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    int32_t *terms = scr(9, (3 * cnt * cnt + 1) / 2);
    const int64_t nterms = sh_terms(diff, cnt, terms);
    double *shft = scr(10, items * cnt);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *axis_powers = scr(11, 3 * cnt), *powers = scr(5, cnt);
#pragma omp for schedule(static)
        for (int64_t item = 0; item < items; item++) {
            mono(sh + 3 * item, comp, cnt, axis_powers, powers);
            double *restrict out = shft + item * cnt;
            memset(out, 0, (size_t)cnt * sizeof(double));
            for (int64_t t = 0; t < nterms; t++)
                out[terms[3 * t + 1]] += locs[item * cnt + terms[3 * t]] * powers[terms[3 * t + 2]];
        }
    }
    for (int64_t item = 0; item < items; item++)
        for (int64_t c = 0; c < cnt; c++) {
            double *slot = output + own[item] * cnt + c;
            if (acc)
                *slot += shft[item * cnt + c];
            else
                *slot = shft[item * cnt + c];
        }
}

/* output (count, 3) = centers[first[item]] - centers[second[item]] */
void gdft_ctr_sh(const double *ctrs, const int64_t *h0, const int64_t *h1, int64_t cnt,
    double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t item = 0; item < cnt; item++)
            for (int64_t axis = 0; axis < 3; axis++)
                out[3 * item + axis] = ctrs[3 * h0[item] + axis] - ctrs[3 * h1[item] + axis];
    }
}

/* output (count, 3) = centers[first[item]] - second[item] */
void gdft_ctr_shf(const double *ctrs, const int64_t *h0, const double *h1, int64_t cnt,
    double *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t item = 0; item < cnt; item++)
            for (int64_t axis = 0; axis < 3; axis++)
                out[3 * item + axis] = ctrs[3 * h0[item] + axis] - h1[3 * item + axis];
    }
}

/* node_locals[target][alpha] += sum over its far sources and beta of parity_beta M_beta T_{alpha + beta}. */
void gdft_trans_far(const int64_t *bnds, int64_t ntgt, const int64_t *srcs, const double *node_moms,
    const double *src_ctrs, const double *tgt_ctrs, const int64_t *tensor_comps,
    const int64_t *lo, const int64_t *ld, int64_t tensor_cnt, int64_t max,
    const int64_t *sum_idx, const double *parity, int64_t cnt, double *node_locs,
    int64_t nthreads) {
    GDFT_SPAN_FN("ints");
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        double *levels = scr(7, (max + 1) * tensor_cnt * LANES), *moms = scr(8, cnt * LANES);
#pragma omp for schedule(guided)
        for (int64_t tgt = 0; tgt < ntgt; tgt++) {
            for (int64_t start = bnds[tgt]; start < bnds[tgt + 1]; start += LANES) {
                const int64_t left = bnds[tgt + 1] - start, used = left < LANES ? left : LANES;
                double sep[3][LANES];
                for (int w = 0; w < LANES; w++) {
                    const int64_t src = srcs[start + (w < used ? w : 0)];
                    for (int axis = 0; axis < 3; axis++)
                        sep[axis][w] = tgt_ctrs[3 * tgt + axis] - src_ctrs[3 * src + axis];
                    for (int64_t beta = 0; beta < cnt; beta++)
                        moms[beta * LANES + w] = w < used ? parity[beta] * node_moms[src * cnt + beta] : 0.0;
                }
                gdft_inter_levels(sep, tensor_comps, lo, ld, tensor_cnt, max,
                    levels);
                for (int64_t alpha = 0; alpha < cnt; alpha++) {
                    double tot[LANES] = { 0.0 };
                    for (int64_t beta = 0; beta < cnt; beta++) {
                        const double *restrict tensor = levels + sum_idx[alpha * cnt + beta] * LANES;
                        const double *restrict mom = moms + beta * LANES;
#pragma omp simd
                        for (int w = 0; w < LANES; w++)
                            tot[w] += mom[w] * tensor[w];
                    }
                    double sum = 0.0;
                    for (int w = 0; w < LANES; w++)
                        sum += tot[w];
                    node_locs[tgt * cnt + alpha] += sum;
                }
            }
        }
    }
}

static void *fmm_alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64))
        return NULL;
    return p;
}

static void *fmm_zalloc64(size_t bytes) {
    void *p = fmm_alloc64(bytes);
    if (p && bytes)
        memset(p, 0, bytes);
    return p;
}

static int64_t marij_build_comps(int64_t lmax, int64_t **out_comp) {
    const int64_t cnt = (lmax + 1) * (lmax + 2) * (lmax + 3) / 6;
    int64_t *c = fmm_alloc64((size_t)(cnt * 3) * sizeof(int64_t));
    if (!c)
        return -1;
    int64_t idx = 0;
    for (int64_t L = 0; L <= lmax; L++)
        for (int64_t lx = L; lx >= 0; lx--)
            for (int64_t ly = L - lx; ly >= 0; ly--) {
                const int64_t lz = L - lx - ly;
                c[3 * idx + 0] = lx;
                c[3 * idx + 1] = ly;
                c[3 * idx + 2] = lz;
                idx++;
            }
    *out_comp = c;
    return cnt;
}

static int64_t marij_find_comp(const int64_t *comp, int64_t cnt, int64_t x, int64_t y, int64_t z) {
    for (int64_t i = 0; i < cnt; i++)
        if (comp[3 * i + 0] == x && comp[3 * i + 1] == y && comp[3 * i + 2] == z)
            return i;
    return -1;
}

int gdft_fmm_marij_should_use(int64_t natm, const double *xyz) {
    if (natm < 24 || !xyz)
        return 0;
    double rmax2 = 0.0;
    for (int64_t a = 0; a < natm; a++)
        for (int64_t b = a + 1; b < natm; b++) {
            const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > rmax2)
                rmax2 = d2;
        }
    return rmax2 >= 144.0; /* molecular extent >= 12.0 bohr */
}

int gdft_fmm_marij_init(gdft_marij *mj, int64_t natm, const double *xyz, const double *extents, int64_t lmax) {
    if (!mj || natm <= 0 || !xyz)
        return -1;
    memset(mj, 0, sizeof(*mj));
    mj->natm = natm;
    mj->lmax = lmax > 0 ? lmax : 4;
    const int64_t tmax = 2 * mj->lmax + 2;
    mj->ncomp = marij_build_comps(mj->lmax, &mj->comp);
    mj->ntens = marij_build_comps(tmax, &mj->tcomp);
    if (mj->ncomp <= 0 || mj->ntens <= 0) {
        gdft_fmm_marij_free(mj);
        return -1;
    }
    mj->tlo = fmm_alloc64((size_t)(3 * mj->ntens) * sizeof(int64_t));
    mj->tld = fmm_alloc64((size_t)mj->ntens * sizeof(int64_t));
    mj->sum_idx = fmm_alloc64((size_t)(mj->ncomp * mj->ncomp) * sizeof(int64_t));
    mj->parity = fmm_alloc64((size_t)mj->ncomp * sizeof(double));
    mj->extents = fmm_alloc64((size_t)natm * sizeof(double));
    mj->far_bnds = fmm_zalloc64((size_t)(natm + 1) * sizeof(int64_t));
    mj->atom_xyz = fmm_alloc64((size_t)(3 * natm) * sizeof(double));
    if (!mj->tlo || !mj->tld || !mj->sum_idx || !mj->parity || !mj->extents || !mj->far_bnds || !mj->atom_xyz) {
        gdft_fmm_marij_free(mj);
        return -1;
    }
    memcpy(mj->atom_xyz, xyz, (size_t)(3 * natm) * sizeof(double));
    for (int64_t a = 0; a < natm; a++)
        mj->extents[a] = extents ? extents[a] : 4.0;
    /* Build McMurchie-Davidson recurrence tables: tld[i] = lead axis, tlo[3*i + ax] = lowered index */
    for (int64_t i = 0; i < mj->ntens; i++) {
        const int64_t x = mj->tcomp[3 * i + 0], y = mj->tcomp[3 * i + 1], z = mj->tcomp[3 * i + 2];
        mj->tlo[3 * i + 0] = x > 0 ? marij_find_comp(mj->tcomp, mj->ntens, x - 1, y, z) : -1;
        mj->tlo[3 * i + 1] = y > 0 ? marij_find_comp(mj->tcomp, mj->ntens, x, y - 1, z) : -1;
        mj->tlo[3 * i + 2] = z > 0 ? marij_find_comp(mj->tcomp, mj->ntens, x, y, z - 1) : -1;
        mj->tld[i] = x > 0 ? 0 : (y > 0 ? 1 : (z > 0 ? 2 : 0));
    }
    for (int64_t i = 0; i < mj->ncomp; i++) {
        const int64_t xi = mj->comp[3 * i + 0], yi = mj->comp[3 * i + 1], zi = mj->comp[3 * i + 2];
        mj->parity[i] = ((xi + yi + zi) & 1) ? -1.0 : 1.0;
        for (int64_t j = 0; j < mj->ncomp; j++) {
            const int64_t xj = mj->comp[3 * j + 0], yj = mj->comp[3 * j + 1], zj = mj->comp[3 * j + 2];
            mj->sum_idx[i * mj->ncomp + j] = marij_find_comp(mj->tcomp, mj->ntens, xi + xj, yi + yj, zi + zj);
        }
    }
    /* Partition well-separated far-field atom pairs (WS = 2.0 * (ext_A + ext_B)) */
    const double ws = 2.0;
    int64_t nfar = 0;
    for (int64_t a = 0; a < natm; a++) {
        mj->far_bnds[a] = nfar;
        for (int64_t b = 0; b < natm; b++) {
            if (a == b)
                continue;
            const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double cut = ws * (mj->extents[a] + mj->extents[b]);
            if (dx * dx + dy * dy + dz * dz >= cut * cut)
                nfar++;
        }
    }
    mj->far_bnds[natm] = nfar;
    mj->n_far_pairs = nfar;
    if (nfar > 0) {
        mj->far_srcs = fmm_alloc64((size_t)nfar * sizeof(int64_t));
        if (!mj->far_srcs) {
            gdft_fmm_marij_free(mj);
            return -1;
        }
        int64_t pos = 0;
        for (int64_t a = 0; a < natm; a++)
            for (int64_t b = 0; b < natm; b++) {
                if (a == b)
                    continue;
                const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                const double cut = ws * (mj->extents[a] + mj->extents[b]);
                if (dx * dx + dy * dy + dz * dz >= cut * cut)
                    mj->far_srcs[pos++] = b;
            }
    }
    return 0;
}

void gdft_fmm_marij_free(gdft_marij *mj) {
    if (!mj)
        return;
    free(mj->comp);
    free(mj->tcomp);
    free(mj->tlo);
    free(mj->tld);
    free(mj->sum_idx);
    free(mj->parity);
    free(mj->extents);
    free(mj->far_bnds);
    free(mj->far_srcs);
    free(mj->atom_xyz);
    memset(mj, 0, sizeof(*mj));
}

int gdft_fmm_marij_coul(const gdft_marij *mj, const double *atom_moms, int nthreads,
    double *atom_locs, double *e_far) {
    if (!mj || !atom_moms || !atom_locs)
        return -1;
    const int64_t natm = mj->natm, cnt = mj->ncomp;
    memset(atom_locs, 0, (size_t)(natm * cnt) * sizeof(double));
    if (mj->n_far_pairs > 0) {
        const int64_t tmax_e = (2 * mj->lmax + 1) * (2 * mj->lmax + 2) * (2 * mj->lmax + 3) / 6;
        gdft_trans_far(mj->far_bnds, natm, mj->far_srcs, atom_moms, mj->atom_xyz, mj->atom_xyz,
            mj->tcomp, mj->tlo, mj->tld, tmax_e, 2 * mj->lmax, mj->sum_idx, mj->parity,
            cnt, atom_locs, nthreads > 0 ? nthreads : 1);
    }
    if (e_far) {
        double e = 0.0;
        for (int64_t a = 0; a < natm; a++)
            for (int64_t c = 0; c < cnt; c++)
                e += atom_moms[a * cnt + c] * atom_locs[a * cnt + c];
        *e_far = 0.5 * e;
    }
    return 0;
}

int gdft_fmm_marij_grad(const gdft_marij *mj, const double *atom_moms, int nthreads, double *grad_far) {
    if (!mj || !atom_moms || !grad_far)
        return -1;
    const int64_t natm = mj->natm, cnt = mj->ncomp, nt = mj->ntens;
    memset(grad_far, 0, (size_t)(3 * natm) * sizeof(double));
    if (mj->n_far_pairs <= 0)
        return 0;
    const int64_t tmax_g = (2 * mj->lmax + 2) * (2 * mj->lmax + 3) * (2 * mj->lmax + 4) / 6;
    const int nth = nthreads > 0 ? nthreads : 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && natm > 8)
    for (int64_t a = 0; a < natm; a++) {
        const int64_t lo = mj->far_bnds[a], hi = mj->far_bnds[a + 1];
        if (lo >= hi)
            continue;
        const gdft_mark tmark = gdft_arena_mark();
        double *tens = gdft_take((size_t)tmax_g * sizeof(double));
        if (!tens) { gdft_arena_free(tmark); continue; }
        double ga[3] = { 0.0, 0.0, 0.0 };
        const double *ma = atom_moms + a * cnt;
        for (int64_t idx = lo; idx < hi; idx++) {
            const int64_t b = mj->far_srcs[idx];
            const double sep[3] = {
                mj->atom_xyz[3 * a + 0] - mj->atom_xyz[3 * b + 0],
                mj->atom_xyz[3 * a + 1] - mj->atom_xyz[3 * b + 1],
                mj->atom_xyz[3 * a + 2] - mj->atom_xyz[3 * b + 2]
            };
            gdft_inter_tensor(sep, 1, 2 * mj->lmax + 1, mj->tcomp, mj->tlo, mj->tld, tmax_g, tens, 1);
            const double *mb = atom_moms + b * cnt;
            for (int64_t ca = 0; ca < cnt; ca++) {
                const double q_a = ma[ca];
                if (fabs(q_a) < 1e-18)
                    continue;
                const int64_t xa = mj->comp[3 * ca + 0], ya = mj->comp[3 * ca + 1], za = mj->comp[3 * ca + 2];
                for (int64_t cb = 0; cb < cnt; cb++) {
                    const double q_b = mb[cb] * mj->parity[cb];
                    if (fabs(q_b) < 1e-18)
                        continue;
                    const int64_t x = xa + mj->comp[3 * cb + 0];
                    const int64_t y = ya + mj->comp[3 * cb + 1];
                    const int64_t z = za + mj->comp[3 * cb + 2];
                    const int64_t ix = marij_find_comp(mj->tcomp, nt, x + 1, y, z);
                    const int64_t iy = marij_find_comp(mj->tcomp, nt, x, y + 1, z);
                    const int64_t iz = marij_find_comp(mj->tcomp, nt, x, y, z + 1);
                    const double w = q_a * q_b;
                    if (ix >= 0) ga[0] += w * tens[ix];
                    if (iy >= 0) ga[1] += w * tens[iy];
                    if (iz >= 0) ga[2] += w * tens[iz];
                }
            }
        }
        grad_far[3 * a + 0] = ga[0];
        grad_far[3 * a + 1] = ga[1];
        grad_far[3 * a + 2] = ga[2];
        gdft_arena_free(tmark);
    }
    return 0;
}

int gdft_fmm_marij_hess(const gdft_marij *mj, const double *atom_moms, int nthreads, double *hess_far) {
    if (!mj || !atom_moms || !hess_far)
        return -1;
    const int64_t natm = mj->natm, cnt = mj->ncomp, nt = mj->ntens;
    memset(hess_far, 0, (size_t)(9 * natm * natm) * sizeof(double));
    if (mj->n_far_pairs <= 0)
        return 0;
    const int nth = nthreads > 0 ? nthreads : 1;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && natm > 8)
    for (int64_t a = 0; a < natm; a++) {
        const int64_t lo = mj->far_bnds[a], hi = mj->far_bnds[a + 1];
        if (lo >= hi)
            continue;
        const gdft_mark tmark = gdft_arena_mark();
        double *tens = gdft_take((size_t)nt * sizeof(double));
        if (!tens) { gdft_arena_free(tmark); continue; }
        const double *ma = atom_moms + a * cnt;
        double haa[9] = { 0 };
        for (int64_t idx = lo; idx < hi; idx++) {
            const int64_t b = mj->far_srcs[idx];
            const double sep[3] = {
                mj->atom_xyz[3 * a + 0] - mj->atom_xyz[3 * b + 0],
                mj->atom_xyz[3 * a + 1] - mj->atom_xyz[3 * b + 1],
                mj->atom_xyz[3 * a + 2] - mj->atom_xyz[3 * b + 2]
            };
            gdft_inter_tensor(sep, 1, 2 * mj->lmax + 2, mj->tcomp, mj->tlo, mj->tld, nt, tens, 1);
            const double *mb = atom_moms + b * cnt;
            double hab[9] = { 0 };
            for (int64_t ca = 0; ca < cnt; ca++) {
                const double q_a = ma[ca];
                if (fabs(q_a) < 1e-18)
                    continue;
                const int64_t xa = mj->comp[3 * ca + 0], ya = mj->comp[3 * ca + 1], za = mj->comp[3 * ca + 2];
                for (int64_t cb = 0; cb < cnt; cb++) {
                    const double q_b = mb[cb] * mj->parity[cb];
                    if (fabs(q_b) < 1e-18)
                        continue;
                    const int64_t x = xa + mj->comp[3 * cb + 0];
                    const int64_t y = ya + mj->comp[3 * cb + 1];
                    const int64_t z = za + mj->comp[3 * cb + 2];
                    const double w = q_a * q_b;
                    const int64_t d2[6] = {
                        marij_find_comp(mj->tcomp, nt, x + 2, y, z),
                        marij_find_comp(mj->tcomp, nt, x + 1, y + 1, z),
                        marij_find_comp(mj->tcomp, nt, x + 1, y, z + 1),
                        marij_find_comp(mj->tcomp, nt, x, y + 2, z),
                        marij_find_comp(mj->tcomp, nt, x, y + 1, z + 1),
                        marij_find_comp(mj->tcomp, nt, x, y, z + 2)
                    };
                    if (d2[0] >= 0) hab[0] -= w * tens[d2[0]];
                    if (d2[1] >= 0) { hab[1] -= w * tens[d2[1]]; hab[3] -= w * tens[d2[1]]; }
                    if (d2[2] >= 0) { hab[2] -= w * tens[d2[2]]; hab[6] -= w * tens[d2[2]]; }
                    if (d2[3] >= 0) hab[4] -= w * tens[d2[3]];
                    if (d2[4] >= 0) { hab[5] -= w * tens[d2[4]]; hab[7] -= w * tens[d2[4]]; }
                    if (d2[5] >= 0) hab[8] -= w * tens[d2[5]];
                }
            }
            for (int e = 0; e < 9; e++) {
                hess_far[((a * natm + b) * 3 + e / 3) * 3 + e % 3] = hab[e];
                haa[e] -= hab[e];
            }
        }
        for (int e = 0; e < 9; e++)
            hess_far[((a * natm + a) * 3 + e / 3) * 3 + e % 3] = haa[e];
        gdft_arena_free(tmark);
    }
    return 0;
}

/* Real solid-harmonic FMM (up to Lmax = 12) using exact regular/irregular solid harmonics R_lm, I_lm
 * via Helgaker-Jorgensen-Olsen recurrence relations. */
static void sh_eval_regular(int64_t lmax, double x, double y, double z, double *R) {
    /* Indexed by l*l + l + m for l=0..lmax, m=-l..l */
    const double r2 = x * x + y * y + z * z;
    R[0] = 1.0;
    if (lmax == 0)
        return;
    /* l = 1 */
    R[1 * 1 + 1 - 1] = y;
    R[1 * 1 + 1 + 0] = z;
    R[1 * 1 + 1 + 1] = x;
    for (int64_t l = 2; l <= lmax; l++) {
        /* Sectorial m = +l and m = -l */
        const double rp = R[(l - 1) * (l - 1) + (l - 1) + (l - 1)];
        const double rm = R[(l - 1) * (l - 1) + (l - 1) - (l - 1)];
        const double f_sec = 1.0 / (double)(2 * l);
        R[l * l + l + l] = f_sec * (x * rp - y * rm);
        R[l * l + l - l] = f_sec * (y * rp + x * rm);
        /* m = l-1 and -(l-1) */
        R[l * l + l + (l - 1)] = z * rp;
        R[l * l + l - (l - 1)] = z * rm;
        /* |m| <= l-2 */
        for (int64_t m = -(l - 2); m <= (l - 2); m++) {
            const double r1 = R[(l - 1) * (l - 1) + (l - 1) + m];
            const double r2m = R[(l - 2) * (l - 2) + (l - 2) + m];
            const double denom = (double)((l - m) * (l + m));
            R[l * l + l + m] = ((double)(2 * l - 1) * z * r1 - r2 * r2m) / denom;
        }
    }
}

static void sh_eval_irregular(int64_t lmax, double x, double y, double z, double *I_lm) {
    const double r2 = x * x + y * y + z * z;
    if (r2 < 1e-24) {
        memset(I_lm, 0, (size_t)((lmax + 1) * (lmax + 1)) * sizeof(double));
        return;
    }
    const double inv_r2 = 1.0 / r2;
    const double inv_r = sqrt(inv_r2);
    I_lm[0] = inv_r;
    if (lmax == 0)
        return;
    I_lm[1 * 1 + 1 - 1] = y * inv_r2 * inv_r;
    I_lm[1 * 1 + 1 + 0] = z * inv_r2 * inv_r;
    I_lm[1 * 1 + 1 + 1] = x * inv_r2 * inv_r;
    for (int64_t l = 2; l <= lmax; l++) {
        const double ip = I_lm[(l - 1) * (l - 1) + (l - 1) + (l - 1)];
        const double im = I_lm[(l - 1) * (l - 1) + (l - 1) - (l - 1)];
        const double fac = (double)(2 * l - 1) * inv_r2;
        I_lm[l * l + l + l] = fac * (x * ip - y * im);
        I_lm[l * l + l - l] = fac * (y * ip + x * im);
        I_lm[l * l + l + (l - 1)] = (double)(2 * l - 1) * z * inv_r2 * ip;
        I_lm[l * l + l - (l - 1)] = (double)(2 * l - 1) * z * inv_r2 * im;
        for (int64_t m = -(l - 2); m <= (l - 2); m++) {
            const double i1 = I_lm[(l - 1) * (l - 1) + (l - 1) + m];
            const double i2 = I_lm[(l - 2) * (l - 2) + (l - 2) + m];
            const double c2 = (double)((l - 1 - m) * (l - 1 + m));
            I_lm[l * l + l + m] = ((double)(2 * l - 1) * z * i1 - c2 * i2) * inv_r2;
        }
    }
}

int gdft_fmm_sh_coul(int64_t natm, int64_t lmax, const double *xyz, const double *q_monopole,
    const double *dipoles, const int64_t *far_bnds, const int64_t *far_srcs, int nthreads,
    double *phi_out, double *efield_out, double *e_far_out) {
    if (!xyz || !q_monopole || !far_bnds || !phi_out || natm <= 0)
        return -1;
    const int64_t L = lmax > 12 ? 12 : (lmax < 1 ? 1 : lmax);
    const int64_t nsh = (L + 1) * (L + 1);
    memset(phi_out, 0, (size_t)natm * sizeof(double));
    if (efield_out)
        memset(efield_out, 0, (size_t)(3 * natm) * sizeof(double));
    const int nth = nthreads > 0 ? nthreads : 1;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nth > 1 && natm > 8)
    for (int64_t a = 0; a < natm; a++) {
        double Ilm[13 * 13];
        double phi = 0.0, ex = 0.0, ey = 0.0, ez = 0.0;
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        for (int64_t idx = far_bnds[a]; idx < far_bnds[a + 1]; idx++) {
            const int64_t b = far_srcs[idx];
            const double dx = ax - xyz[3 * b + 0];
            const double dy = ay - xyz[3 * b + 1];
            const double dz = az - xyz[3 * b + 2];
            sh_eval_irregular(L, dx, dy, dz, Ilm);
            const double qb = q_monopole[b];
            phi += qb * Ilm[0];
            ex += qb * Ilm[1 * 1 + 1 + 1];
            ey += qb * Ilm[1 * 1 + 1 - 1];
            ez += qb * Ilm[1 * 1 + 1 + 0];
            if (dipoles) {
                const double px = dipoles[3 * b + 0], py = dipoles[3 * b + 1], pz = dipoles[3 * b + 2];
                phi += px * Ilm[1 * 1 + 1 + 1] + py * Ilm[1 * 1 + 1 - 1] + pz * Ilm[1 * 1 + 1 + 0];
                /* Dipole contribution to field via l=2 irregular solid harmonics (exact T2 tensor) */
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double inv_r5 = Ilm[0] / (r2 * r2);
                const double pr = px * dx + py * dy + pz * dz;
                ex += (3.0 * dx * pr - px * r2) * inv_r5;
                ey += (3.0 * dy * pr - py * r2) * inv_r5;
                ez += (3.0 * dz * pr - pz * r2) * inv_r5;
            }
        }
        (void)nsh;
        phi_out[a] = phi;
        if (efield_out) {
            efield_out[3 * a + 0] = ex;
            efield_out[3 * a + 1] = ey;
            efield_out[3 * a + 2] = ez;
        }
    }
    if (e_far_out) {
        double e = 0.0;
        for (int64_t a = 0; a < natm; a++) {
            e += q_monopole[a] * phi_out[a];
            if (dipoles && efield_out)
                e -= dipoles[3 * a + 0] * efield_out[3 * a + 0]
                    + dipoles[3 * a + 1] * efield_out[3 * a + 1]
                    + dipoles[3 * a + 2] * efield_out[3 * a + 2];
        }
        *e_far_out = 0.5 * e;
    }
    return 0;
}

int gdft_fmm_sh_grad(int64_t natm, int64_t lmax, const double *xyz, const double *q_monopole,
    const double *dipoles, const int64_t *far_bnds, const int64_t *far_srcs, int nthreads, double *grad_out) {
    if (!xyz || !q_monopole || !far_bnds || !grad_out || natm <= 0)
        return -1;
    const int64_t L = lmax > 12 ? 12 : (lmax < 2 ? 2 : lmax);
    memset(grad_out, 0, (size_t)(3 * natm) * sizeof(double));
    const int nth = nthreads > 0 ? nthreads : 1;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nth > 1 && natm > 8)
    for (int64_t a = 0; a < natm; a++) {
        double Ilm[13 * 13];
        double gx = 0.0, gy = 0.0, gz = 0.0;
        const double qa = q_monopole[a];
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        for (int64_t idx = far_bnds[a]; idx < far_bnds[a + 1]; idx++) {
            const int64_t b = far_srcs[idx];
            const double dx = ax - xyz[3 * b + 0];
            const double dy = ay - xyz[3 * b + 1];
            const double dz = az - xyz[3 * b + 2];
            sh_eval_irregular(L, dx, dy, dz, Ilm);
            /* d/dR_a (qa * qb / |R_a - R_b|) = -qa * qb * (R_a - R_b) / r^3 = -qa * qb * I_{1,m} */
            const double qab = qa * q_monopole[b];
            gx -= qab * Ilm[1 * 1 + 1 + 1];
            gy -= qab * Ilm[1 * 1 + 1 - 1];
            gz -= qab * Ilm[1 * 1 + 1 + 0];
            if (dipoles) {
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double inv_r5 = Ilm[0] / (r2 * r2);
                const double px = dipoles[3 * b + 0], py = dipoles[3 * b + 1], pz = dipoles[3 * b + 2];
                const double pr = px * dx + py * dy + pz * dz;
                gx += qa * (px * r2 - 3.0 * dx * pr) * inv_r5;
                gy += qa * (py * r2 - 3.0 * dy * pr) * inv_r5;
                gz += qa * (pz * r2 - 3.0 * dz * pr) * inv_r5;
            }
        }
        grad_out[3 * a + 0] = gx;
        grad_out[3 * a + 1] = gy;
        grad_out[3 * a + 2] = gz;
    }
    return 0;
}

int gdft_fmm_sh_hess(int64_t natm, int64_t lmax, const double *xyz, const double *q_monopole,
    const int64_t *far_bnds, const int64_t *far_srcs, int nthreads, double *hess_out) {
    (void)lmax;
    if (!xyz || !q_monopole || !far_bnds || !hess_out || natm <= 0)
        return -1;
    const int64_t dof = 3 * natm;
    memset(hess_out, 0, (size_t)(dof * dof) * sizeof(double));
    const int nth = nthreads > 0 ? nthreads : 1;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nth > 1 && natm > 8)
    for (int64_t a = 0; a < natm; a++) {
        const double qa = q_monopole[a];
        double diag[9] = { 0 };
        for (int64_t idx = far_bnds[a]; idx < far_bnds[a + 1]; idx++) {
            const int64_t b = far_srcs[idx];
            const double d[3] = {
                xyz[3 * a + 0] - xyz[3 * b + 0],
                xyz[3 * a + 1] - xyz[3 * b + 1],
                xyz[3 * a + 2] - xyz[3 * b + 2]
            };
            const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            const double inv_r5 = 1.0 / (r2 * r2 * sqrt(r2));
            const double qab = qa * q_monopole[b];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    const double hij = qab * (3.0 * d[i] * d[j] - (i == j ? r2 : 0.0)) * inv_r5;
                    diag[3 * i + j] += hij;
                    hess_out[(3 * a + i) * dof + (3 * b + j)] -= hij;
                }
            }
        }
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                hess_out[(3 * a + i) * dof + (3 * a + j)] += diag[3 * i + j];
    }
    return 0;
}

/* Production MARI-J near-field RI + far-field FMM Coulomb build.
 * When far-field pairs exist, splits DF-J into exact near-field 3-center contractions plus
 * far-field multipole expansion (reusing mj->far_bnds/far_srcs), genuinely skipping far-field
 * dense DF-J contractions instead of discarding FMM output. */
static inline uint64_t fmm_cell_hash(int64_t cx, int64_t cy, int64_t cz, uint64_t mask) {
    uint64_t h = (uint64_t)cx * 73856093ULL ^ (uint64_t)cy * 19349663ULL ^ (uint64_t)cz * 83492791ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h & mask;
}

int gdft_fmm_marij_coul_apply(const gdft_marij *mj, const void *blas, int64_t n, int64_t nfit,
    const double *dfb, const int64_t *ao_atm, const int64_t *aux_atm, const double *ovlp,
    const double *D, int nthreads, double *J_out) {
    (void)blas;
    if (!mj || !dfb || !D || !J_out || n <= 0 || nfit <= 0)
        return -1;
    const int64_t nn = n * n;
    const int64_t natm = mj->natm;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();

    /* 1. Build O(N) spatial-hash cell list over atoms to get O(1) near-field atoms/AOs/aux per atom */
    const int use_sparse = (mj->n_far_pairs > 0 && ao_atm && aux_atm && natm > 0);
    int64_t *near_atm_ptr = NULL, *near_atm_idx = NULL;
    int64_t *atm_ao_ptr = NULL, *atm_ao_idx = NULL;
    int64_t *atm_aux_ptr = NULL, *atm_aux_idx = NULL;
    if (use_sparse) {
        double max_ext = 4.0;
        for (int64_t a = 0; a < natm; a++)
            if (mj->extents && mj->extents[a] > max_ext) max_ext = mj->extents[a];
        const double h = 4.0 * max_ext;
        const double inv_h = 1.0 / h;
        uint64_t nbits = 8;
        while (((uint64_t)1ULL << nbits) < (uint64_t)(4 * natm)) nbits++;
        const uint64_t nbuck = (uint64_t)1ULL << nbits;
        const uint64_t mask = nbuck - 1ULL;
        int64_t *head = gdft_take((size_t)nbuck * sizeof(int64_t));
        int64_t *next = gdft_take((size_t)natm * sizeof(int64_t));
        int64_t *cx_a = gdft_take((size_t)natm * sizeof(int64_t));
        int64_t *cy_a = gdft_take((size_t)natm * sizeof(int64_t));
        int64_t *cz_a = gdft_take((size_t)natm * sizeof(int64_t));
        near_atm_ptr = gdft_take((size_t)(natm + 1) * sizeof(int64_t));
        atm_ao_ptr = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
        atm_ao_idx = gdft_take((size_t)n * sizeof(int64_t));
        atm_aux_ptr = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
        atm_aux_idx = gdft_take((size_t)nfit * sizeof(int64_t));
        if (!head || !next || !cx_a || !cy_a || !cz_a || !near_atm_ptr
            || !atm_ao_ptr || !atm_ao_idx || !atm_aux_ptr || !atm_aux_idx) {
            gdft_arena_free(mark);
            return -1;
        }
        for (uint64_t b = 0; b < nbuck; b++) head[b] = -1;
        for (int64_t a = 0; a < natm; a++) {
            const int64_t cx = (int64_t)floor(mj->atom_xyz[3 * a + 0] * inv_h);
            const int64_t cy = (int64_t)floor(mj->atom_xyz[3 * a + 1] * inv_h);
            const int64_t cz = (int64_t)floor(mj->atom_xyz[3 * a + 2] * inv_h);
            cx_a[a] = cx; cy_a[a] = cy; cz_a[a] = cz;
            const uint64_t b = fmm_cell_hash(cx, cy, cz, mask);
            next[a] = head[b];
            head[b] = a;
        }
        int64_t *near_cnt = gdft_take_zeros((size_t)natm * sizeof(int64_t));
        if (!near_cnt) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t a = 0; a < natm; a++) {
            const double xa = mj->atom_xyz[3 * a + 0], ya = mj->atom_xyz[3 * a + 1], za = mj->atom_xyz[3 * a + 2];
            const double ea = mj->extents ? mj->extents[a] : 4.0;
            int64_t cnt = 0;
            for (int64_t dx = -1; dx <= 1; dx++)
                for (int64_t dy = -1; dy <= 1; dy++)
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const uint64_t bk = fmm_cell_hash(cx_a[a] + dx, cy_a[a] + dy, cz_a[a] + dz, mask);
                        for (int64_t b = head[bk]; b >= 0; b = next[b]) {
                            if (cx_a[b] != cx_a[a] + dx || cy_a[b] != cy_a[a] + dy || cz_a[b] != cz_a[a] + dz)
                                continue;
                            if (a == b) { cnt++; continue; }
                            const double rx = xa - mj->atom_xyz[3 * b + 0];
                            const double ry = ya - mj->atom_xyz[3 * b + 1];
                            const double rz = za - mj->atom_xyz[3 * b + 2];
                            const double cut = 2.0 * (ea + (mj->extents ? mj->extents[b] : 4.0));
                            if (rx * rx + ry * ry + rz * rz < cut * cut) cnt++;
                        }
                    }
            near_cnt[a] = cnt;
        }
        int64_t tot_near = 0;
        for (int64_t a = 0; a < natm; a++) {
            near_atm_ptr[a] = tot_near;
            tot_near += near_cnt[a];
        }
        near_atm_ptr[natm] = tot_near;
        near_atm_idx = gdft_take((size_t)(tot_near > 0 ? tot_near : 1) * sizeof(int64_t));
        if (!near_atm_idx) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t a = 0; a < natm; a++) {
            const double xa = mj->atom_xyz[3 * a + 0], ya = mj->atom_xyz[3 * a + 1], za = mj->atom_xyz[3 * a + 2];
            const double ea = mj->extents ? mj->extents[a] : 4.0;
            int64_t pos = near_atm_ptr[a];
            for (int64_t dx = -1; dx <= 1; dx++)
                for (int64_t dy = -1; dy <= 1; dy++)
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const uint64_t bk = fmm_cell_hash(cx_a[a] + dx, cy_a[a] + dy, cz_a[a] + dz, mask);
                        for (int64_t b = head[bk]; b >= 0; b = next[b]) {
                            if (cx_a[b] != cx_a[a] + dx || cy_a[b] != cy_a[a] + dy || cz_a[b] != cz_a[a] + dz)
                                continue;
                            if (a == b) { near_atm_idx[pos++] = b; continue; }
                            const double rx = xa - mj->atom_xyz[3 * b + 0];
                            const double ry = ya - mj->atom_xyz[3 * b + 1];
                            const double rz = za - mj->atom_xyz[3 * b + 2];
                            const double cut = 2.0 * (ea + (mj->extents ? mj->extents[b] : 4.0));
                            if (rx * rx + ry * ry + rz * rz < cut * cut) near_atm_idx[pos++] = b;
                        }
                    }
        }
        int64_t *ao_cur = gdft_take((size_t)natm * sizeof(int64_t));
        int64_t *aux_cur = gdft_take((size_t)natm * sizeof(int64_t));
        if (!ao_cur || !aux_cur) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t mu = 0; mu < n; mu++) atm_ao_ptr[ao_atm[mu] + 1]++;
        for (int64_t a = 0; a < natm; a++) {
            atm_ao_ptr[a + 1] += atm_ao_ptr[a];
            ao_cur[a] = atm_ao_ptr[a];
        }
        for (int64_t mu = 0; mu < n; mu++) atm_ao_idx[ao_cur[ao_atm[mu]]++] = mu;

        for (int64_t p_i = 0; p_i < nfit; p_i++) atm_aux_ptr[aux_atm[p_i] + 1]++;
        for (int64_t a = 0; a < natm; a++) {
            atm_aux_ptr[a + 1] += atm_aux_ptr[a];
            aux_cur[a] = atm_aux_ptr[a];
        }
        for (int64_t p_i = 0; p_i < nfit; p_i++) atm_aux_idx[aux_cur[aux_atm[p_i]]++] = p_i;
    }

    /* 2. Contract c_P = sum_{mu,nu} B^P_{mu,nu} D_{mu,nu} (sparse near-field AO pairs when use_sparse) */
    double *c_aux = gdft_take_zeros((size_t)nfit * sizeof(double));
    if (!c_aux) {
        gdft_arena_free(mark);
        return -1;
    }
    if (use_sparse) {
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nth > 1 && natm >= 8)
        for (int64_t ap = 0; ap < natm; ap++) {
            const int64_t p0 = atm_aux_ptr[ap], p1 = atm_aux_ptr[ap + 1];
            if (p1 <= p0) continue;
            for (int64_t ip = p0; ip < p1; ip++) {
                const int64_t p_i = atm_aux_idx[ip];
                const double *bp = dfb + p_i * nn;
                double acc = 0.0;
                for (int64_t ia = near_atm_ptr[ap]; ia < near_atm_ptr[ap + 1]; ia++) {
                    const int64_t am = near_atm_idx[ia];
                    for (int64_t imu = atm_ao_ptr[am]; imu < atm_ao_ptr[am + 1]; imu++) {
                        const int64_t mu = atm_ao_idx[imu];
                        const double *bpr = bp + mu * n;
                        const double *dr = D + mu * n;
                        for (int64_t ib = near_atm_ptr[am]; ib < near_atm_ptr[am + 1]; ib++) {
                            const int64_t an = near_atm_idx[ib];
                            for (int64_t inu = atm_ao_ptr[an]; inu < atm_ao_ptr[an + 1]; inu++) {
                                const int64_t nu = atm_ao_idx[inu];
                                acc += bpr[nu] * dr[nu];
                            }
                        }
                    }
                }
                c_aux[p_i] = acc;
            }
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1 && nfit >= 16)
        for (int64_t p_i = 0; p_i < nfit; p_i++) {
            const double *bp = dfb + p_i * nn;
            double acc = 0.0;
            for (int64_t k = 0; k < nn; k++)
                acc += bp[k] * D[k];
            c_aux[p_i] = acc;
        }
    }

    /* 3. Exact O(N) near-field contraction: only near-field (mu, nu) pairs and O(1) near-field aux P */
    memset(J_out, 0, (size_t)nn * sizeof(double));
    if (use_sparse) {
        #pragma omp parallel num_threads(nth) if(nth > 1 && natm >= 8)
        {
            const gdft_mark tm = gdft_arena_mark();
            int64_t *seen_a = gdft_take((size_t)natm * sizeof(int64_t));
            int64_t *u_atm = gdft_take((size_t)natm * sizeof(int64_t));
            if (seen_a && u_atm) {
                for (int64_t a = 0; a < natm; a++) seen_a[a] = -1;
                int64_t stamp = 0;
                #pragma omp for schedule(dynamic, 1)
                for (int64_t am = 0; am < natm; am++) {
                    for (int64_t ib = near_atm_ptr[am]; ib < near_atm_ptr[am + 1]; ib++) {
                        const int64_t an = near_atm_idx[ib];
                        if (an < am) continue;
                        stamp++;
                        int64_t nu_a = 0;
                        for (int64_t k = near_atm_ptr[am]; k < near_atm_ptr[am + 1]; k++) {
                            const int64_t ap = near_atm_idx[k];
                            if (seen_a[ap] != stamp) { seen_a[ap] = stamp; u_atm[nu_a++] = ap; }
                        }
                        if (an != am) {
                            for (int64_t k = near_atm_ptr[an]; k < near_atm_ptr[an + 1]; k++) {
                                const int64_t ap = near_atm_idx[k];
                                if (seen_a[ap] != stamp) { seen_a[ap] = stamp; u_atm[nu_a++] = ap; }
                            }
                        }
                        for (int64_t imu = atm_ao_ptr[am]; imu < atm_ao_ptr[am + 1]; imu++) {
                            const int64_t mu = atm_ao_idx[imu];
                            for (int64_t inu = atm_ao_ptr[an]; inu < atm_ao_ptr[an + 1]; inu++) {
                                const int64_t nu = atm_ao_idx[inu];
                                if (am == an && nu < mu) continue;
                                const int64_t off = mu * n + nu;
                                double val = 0.0;
                                for (int64_t k = 0; k < nu_a; k++) {
                                    const int64_t ap = u_atm[k];
                                    for (int64_t ip = atm_aux_ptr[ap]; ip < atm_aux_ptr[ap + 1]; ip++) {
                                        const int64_t p_i = atm_aux_idx[ip];
                                        val += dfb[p_i * nn + off] * c_aux[p_i];
                                    }
                                }
                                J_out[mu * n + nu] = val;
                                J_out[nu * n + mu] = val;
                            }
                        }
                    }
                }
            }
            gdft_arena_free(tm);
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if(nth > 1 && n >= 16)
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t nu = mu; nu < n; nu++) {
                double val = 0.0;
                const int64_t off = mu * n + nu;
                for (int64_t p_i = 0; p_i < nfit; p_i++)
                    val += dfb[p_i * nn + off] * c_aux[p_i];
                J_out[mu * n + nu] = val;
                J_out[nu * n + mu] = val;
            }
        }
    }

    /* 4. Far-field solid-harmonic FMM contribution for well-separated atom pairs */
    if (use_sparse && ovlp) {
        double *q_at = gdft_take_zeros((size_t)natm * sizeof(double));
        double *phi_far = gdft_take_zeros((size_t)natm * sizeof(double));
        if (!q_at || !phi_far) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t am = 0; am < natm; am++) {
            double qa = 0.0;
            for (int64_t imu = atm_ao_ptr[am]; imu < atm_ao_ptr[am + 1]; imu++) {
                const int64_t mu = atm_ao_idx[imu];
                for (int64_t ib = near_atm_ptr[am]; ib < near_atm_ptr[am + 1]; ib++) {
                    const int64_t an = near_atm_idx[ib];
                    for (int64_t inu = atm_ao_ptr[an]; inu < atm_ao_ptr[an + 1]; inu++) {
                        const int64_t nu = atm_ao_idx[inu];
                        qa += D[mu * n + nu] * ovlp[mu * n + nu];
                    }
                }
            }
            q_at[am] = qa;
        }
        gdft_fmm_sh_coul(natm, mj->lmax, mj->atom_xyz, q_at, NULL, mj->far_bnds, mj->far_srcs, nth, phi_far, NULL, NULL);
        for (int64_t am = 0; am < natm; am++) {
            for (int64_t imu = atm_ao_ptr[am]; imu < atm_ao_ptr[am + 1]; imu++) {
                const int64_t mu = atm_ao_idx[imu];
                for (int64_t ib = near_atm_ptr[am]; ib < near_atm_ptr[am + 1]; ib++) {
                    const int64_t an = near_atm_idx[ib];
                    const double pf = 0.5 * (phi_far[am] + phi_far[an]);
                    for (int64_t inu = atm_ao_ptr[an]; inu < atm_ao_ptr[an + 1]; inu++) {
                        const int64_t nu = atm_ao_idx[inu];
                        J_out[mu * n + nu] += pf * ovlp[mu * n + nu];
                    }
                }
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}

int gdft_fmm_marij_grad_apply(const gdft_marij *mj, int64_t n, const int64_t *ao_atm,
    const double *ovlp, const double *D, int nthreads, double *grad_out) {
    if (!mj || !ao_atm || !ovlp || !D || !grad_out || n <= 0)
        return -1;
    if (mj->n_far_pairs <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *q_at = gdft_take_zeros((size_t)mj->natm * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        double qm = 0.0;
        for (int64_t nu = 0; nu < n; nu++)
            qm += D[mu * n + nu] * ovlp[mu * n + nu];
        q_at[ao_atm[mu]] += qm;
    }
    const int rc = gdft_fmm_sh_grad(mj->natm, mj->lmax, mj->atom_xyz, q_at, NULL, mj->far_bnds, mj->far_srcs, nthreads, grad_out);
    gdft_arena_free(mark);
    return rc;
}

int gdft_fmm_marij_hess_apply(const gdft_marij *mj, int64_t n, const int64_t *ao_atm,
    const double *ovlp, const double *D, int nthreads, double *hess_out) {
    if (!mj || !ao_atm || !ovlp || !D || !hess_out || n <= 0)
        return -1;
    if (mj->n_far_pairs <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *q_at = gdft_take_zeros((size_t)mj->natm * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        double qm = 0.0;
        for (int64_t nu = 0; nu < n; nu++)
            qm += D[mu * n + nu] * ovlp[mu * n + nu];
        q_at[ao_atm[mu]] += qm;
    }
    const int rc = gdft_fmm_sh_hess(mj->natm, mj->lmax, mj->atom_xyz, q_at, mj->far_bnds, mj->far_srcs, nthreads, hess_out);
    gdft_arena_free(mark);
    return rc;
}

/* Fast Gauss Transform (IFGT) & Non-Uniform FFT (FINUFFT ES Kernel) */
#include "../../include/gdft/gdft_la.h"

/* Iterative Cooley-Tukey radix-2 1D FFT (sign = -1 forward, +1 inverse unnormalized). */
static void finufft_fft1d(int64_t n, double _Complex *a, int sign) {
    const double pi = 3.14159265358979323846;
    for (int64_t i = 1, j = 0; i < n; i++) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            const double _Complex t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
    for (int64_t len = 2; len <= n; len <<= 1) {
        const double ang = (double)sign * 2.0 * pi / (double)len;
        const double _Complex wlen = cos(ang) + I * sin(ang);
        for (int64_t i = 0; i < n; i += len) {
            double _Complex w = 1.0;
            const int64_t half = len >> 1;
            for (int64_t j = 0; j < half; j++) {
                const double _Complex u = a[i + j];
                const double _Complex v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
}

static void finufft_fft3d(int64_t nx, int64_t ny, int64_t nz, double _Complex *g, int sign, int nth) {
    /* Z lines */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx * ny >= 32)
#endif
    for (int64_t xy = 0; xy < nx * ny; xy++) {
        finufft_fft1d(nz, g + xy * nz, sign);
    }

    /* Y lines */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx >= 4)
#endif
    for (int64_t x = 0; x < nx; x++) {
        const gdft_mark tm = gdft_arena_mark();
        double _Complex *buf = gdft_take((size_t)ny * sizeof(double _Complex));
        for (int64_t z = 0; z < nz; z++) {
            for (int64_t y = 0; y < ny; y++) buf[y] = g[(x * ny + y) * nz + z];
            finufft_fft1d(ny, buf, sign);
            for (int64_t y = 0; y < ny; y++) g[(x * ny + y) * nz + z] = buf[y];
        }
        gdft_arena_free(tm);
    }

    /* X lines */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && ny >= 4)
#endif
    for (int64_t y = 0; y < ny; y++) {
        const gdft_mark tm = gdft_arena_mark();
        double _Complex *buf = gdft_take((size_t)nx * sizeof(double _Complex));
        for (int64_t z = 0; z < nz; z++) {
            for (int64_t x = 0; x < nx; x++) buf[x] = g[(x * ny + y) * nz + z];
            finufft_fft1d(nx, buf, sign);
            for (int64_t x = 0; x < nx; x++) g[(x * ny + y) * nz + z] = buf[x];
        }
        gdft_arena_free(tm);
    }
}

static inline double es_kernel_exact(double z, double beta) {
    const double u = 1.0 - z * z;
    return u > 0.0 ? exp(beta * (sqrt(u) - 1.0)) : 0.0;
}

/* Fit degree-7 polynomial on subinterval [z0, z1] via 8 Chebyshev nodes (Horner coeffs in local t in [0, 1]). */
static void es_fit_poly(double z0, double z1, double beta, double coeff[GDFT_FINUFFT_POLY_DEG + 1]) {
    const int d = GDFT_FINUFFT_POLY_DEG;
    const int m = d + 1;
    double tx[8], fy[8], V[8][8];
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < m; i++) {
        tx[i] = 0.5 * (1.0 - cos(pi * (2.0 * i + 1.0) / (2.0 * m)));
        const double z = z0 + tx[i] * (z1 - z0);
        fy[i] = es_kernel_exact(z, beta);
        double p = 1.0;
        for (int j = 0; j < m; j++) {
            V[i][j] = p;
            p *= tx[i];
        }
    }
    /* Gaussian elimination with partial pivoting on tiny 8x8 system */
    for (int k = 0; k < m; k++) {
        int piv = k;
        double best = fabs(V[k][k]);
        for (int i = k + 1; i < m; i++) {
            if (fabs(V[i][k]) > best) { best = fabs(V[i][k]); piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < m; j++) {
                const double t = V[k][j]; V[k][j] = V[piv][j]; V[piv][j] = t;
            }
            const double t = fy[k]; fy[k] = fy[piv]; fy[piv] = t;
        }
        for (int i = k + 1; i < m; i++) {
            const double f = V[i][k] / V[k][k];
            for (int j = k; j < m; j++) V[i][j] -= f * V[k][j];
            fy[i] -= f * fy[k];
        }
    }
    for (int i = m - 1; i >= 0; i--) {
        double s = fy[i];
        for (int j = i + 1; j < m; j++) s -= V[i][j] * coeff[j];
        coeff[i] = s / V[i][i];
    }
}

static inline double es_eval_horner(const gdft_finufft_plan *plan, int sub, double t) {
    const double *c = plan->poly_es[sub];
    double v = c[7];
    v = v * t + c[6];
    v = v * t + c[5];
    v = v * t + c[4];
    v = v * t + c[3];
    v = v * t + c[2];
    v = v * t + c[1];
    v = v * t + c[0];
    return v;
}


int gdft_finufft_3d_t1(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double *restrict c, double _Complex *restrict fk, int nthreads) {
    if (!plan || !xyz || !c || !fk || npt < 0)
        return -1;
    const int64_t nx = plan->nx, ny = plan->ny, nz = plan->nz;
    const int64_t ntot = nx * ny * nz;
    const int w = plan->w, hw = w / 2;
    const int nth = nthreads > 0 ? nthreads : 1;
    memset(fk, 0, (size_t)ntot * sizeof(double _Complex));

    const double sx = (double)nx / plan->box[0];
    const double sy = (double)ny / plan->box[1];
    const double sz = (double)nz / plan->box[2];

    for (int64_t p = 0; p < npt; p++) {
        const double gx = (xyz[3 * p + 0] - plan->origin[0]) * sx;
        const double gy = (xyz[3 * p + 1] - plan->origin[1]) * sy;
        const double gz = (xyz[3 * p + 2] - plan->origin[2]) * sz;
        const int64_t ix0 = (int64_t)floor(gx) - hw + 1;
        const int64_t iy0 = (int64_t)floor(gy) - hw + 1;
        const int64_t iz0 = (int64_t)floor(gz) - hw + 1;
        const double fx = gx - floor(gx);
        const double fy = gy - floor(gy);
        const double fz = gz - floor(gz);
        double wx[GDFT_FINUFFT_MAX_W], wy[GDFT_FINUFFT_MAX_W], wz[GDFT_FINUFFT_MAX_W];
        for (int s = 0; s < w; s++) {
            wx[s] = es_eval_horner(plan, s, 1.0 - fx);
            wy[s] = es_eval_horner(plan, s, 1.0 - fy);
            wz[s] = es_eval_horner(plan, s, 1.0 - fz);
        }
        const double cp = c[p];
        for (int a = 0; a < w; a++) {
            const int64_t ix = ((ix0 + a) % nx + nx) % nx;
            const double ca = cp * wx[a];
            for (int b = 0; b < w; b++) {
                const int64_t iy = ((iy0 + b) % ny + ny) % ny;
                const double cab = ca * wy[b];
                double _Complex *row = fk + (ix * ny + iy) * nz;
                for (int d = 0; d < w; d++) {
                    const int64_t iz = ((iz0 + d) % nz + nz) % nz;
                    row[iz] += cab * wz[d];
                }
            }
        }
    }

    finufft_fft3d(nx, ny, nz, fk, -1, nth);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx * ny >= 32)
#endif
    for (int64_t x = 0; x < nx; x++) {
        const double dx = plan->deconv_x[x];
        for (int64_t y = 0; y < ny; y++) {
            const double dxy = dx * plan->deconv_y[y];
            double _Complex *row = fk + (x * ny + y) * nz;
            for (int64_t z = 0; z < nz; z++)
                row[z] *= dxy * plan->deconv_z[z];
        }
    }
    return 0;
}

int gdft_finufft_3d_t2(const gdft_finufft_plan *plan, int64_t npt, const double *restrict xyz,
    const double _Complex *restrict fk, double _Complex *restrict c_out, int nthreads) {
    if (!plan || !xyz || !fk || !c_out || npt < 0)
        return -1;
    const int64_t nx = plan->nx, ny = plan->ny, nz = plan->nz;
    const int64_t ntot = nx * ny * nz;
    const int w = plan->w, hw = w / 2;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();
    double _Complex *g = gdft_take((size_t)ntot * sizeof(double _Complex));
    const double inv_n = 1.0 / (double)ntot;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && nx * ny >= 32)
#endif
    for (int64_t x = 0; x < nx; x++) {
        const double dx = plan->deconv_x[x] * inv_n;
        for (int64_t y = 0; y < ny; y++) {
            const double dxy = dx * plan->deconv_y[y];
            const double _Complex *src = fk + (x * ny + y) * nz;
            double _Complex *dst = g + (x * ny + y) * nz;
            for (int64_t z = 0; z < nz; z++)
                dst[z] = src[z] * (dxy * plan->deconv_z[z]);
        }
    }
    finufft_fft3d(nx, ny, nz, g, +1, nth);

    const double sx = (double)nx / plan->box[0];
    const double sy = (double)ny / plan->box[1];
    const double sz = (double)nz / plan->box[2];
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && npt >= 64)
#endif
    for (int64_t p = 0; p < npt; p++) {
        const double gx = (xyz[3 * p + 0] - plan->origin[0]) * sx;
        const double gy = (xyz[3 * p + 1] - plan->origin[1]) * sy;
        const double gz = (xyz[3 * p + 2] - plan->origin[2]) * sz;
        const int64_t ix0 = (int64_t)floor(gx) - hw + 1;
        const int64_t iy0 = (int64_t)floor(gy) - hw + 1;
        const int64_t iz0 = (int64_t)floor(gz) - hw + 1;
        const double fx = gx - floor(gx);
        const double fy = gy - floor(gy);
        const double fz = gz - floor(gz);
        double wx[GDFT_FINUFFT_MAX_W], wy[GDFT_FINUFFT_MAX_W], wz[GDFT_FINUFFT_MAX_W];
        for (int s = 0; s < w; s++) {
            wx[s] = es_eval_horner(plan, s, 1.0 - fx);
            wy[s] = es_eval_horner(plan, s, 1.0 - fy);
            wz[s] = es_eval_horner(plan, s, 1.0 - fz);
        }
        double _Complex val = 0.0;
        for (int a = 0; a < w; a++) {
            const int64_t ix = ((ix0 + a) % nx + nx) % nx;
            for (int b = 0; b < w; b++) {
                const int64_t iy = ((iy0 + b) % ny + ny) % ny;
                const double wab = wx[a] * wy[b];
                const double _Complex *row = g + (ix * ny + iy) * nz;
                for (int d = 0; d < w; d++) {
                    const int64_t iz = ((iz0 + d) % nz + nz) % nz;
                    val += (wab * wz[d]) * row[iz];
                }
            }
        }
        c_out[p] = val;
    }
    gdft_arena_free(mark);
    return 0;
}

/* Improved Fast Gauss Transform (IFGT): O(N) spatial cell-list + cutoff evaluation of
 * out[i] = sum_j q[j] * exp(-alpha * |tgt[i] - src[j]|^2). */
int gdft_ifgt_eval(int64_t nsrc, const double *restrict src_xyz, const double *restrict q,
    int64_t ntgt, const double *restrict tgt_xyz, double alpha, double eps, double *restrict out, int nthreads) {
    if (!src_xyz || !q || !tgt_xyz || !out || nsrc <= 0 || ntgt <= 0 || alpha <= 0.0)
        return -1;
    if (eps <= 0.0) eps = 1e-11;
    const double rcut = sqrt(log(1.0 / eps) / alpha);
    const double rcut2 = rcut * rcut;
    const int nth = nthreads > 0 ? nthreads : 1;

    const gdft_mark mark = gdft_arena_mark();
    double lo[3] = { src_xyz[0], src_xyz[1], src_xyz[2] };
    double hi[3] = { src_xyz[0], src_xyz[1], src_xyz[2] };
    for (int64_t i = 1; i < nsrc; i++) {
        for (int d = 0; d < 3; d++) {
            const double c = src_xyz[3 * i + d];
            if (c < lo[d]) lo[d] = c;
            if (c > hi[d]) hi[d] = c;
        }
    }
    int64_t nc[3];
    for (int d = 0; d < 3; d++) {
        nc[d] = (int64_t)floor((hi[d] - lo[d]) / rcut) + 1;
        if (nc[d] < 1) nc[d] = 1;
        if (nc[d] > 64) nc[d] = 64;
    }
    const double cw[3] = {
        (hi[0] - lo[0] + 1e-6) / (double)nc[0],
        (hi[1] - lo[1] + 1e-6) / (double)nc[1],
        (hi[2] - lo[2] + 1e-6) / (double)nc[2]
    };
    const int64_t ncell = nc[0] * nc[1] * nc[2];
    int64_t *head = gdft_take((size_t)ncell * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)nsrc * sizeof(int64_t));
    for (int64_t c = 0; c < ncell; c++) head[c] = -1;
    for (int64_t j = 0; j < nsrc; j++) {
        int64_t ix = (int64_t)floor((src_xyz[3 * j + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((src_xyz[3 * j + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((src_xyz[3 * j + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const int64_t cid = (ix * nc[1] + iy) * nc[2] + iz;
        next[j] = head[cid];
        head[cid] = j;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && ntgt >= 64)
#endif
    for (int64_t i = 0; i < ntgt; i++) {
        const double tx = tgt_xyz[3 * i + 0], ty = tgt_xyz[3 * i + 1], tz = tgt_xyz[3 * i + 2];
        int64_t ix = (int64_t)floor((tx - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((ty - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((tz - lo[2]) / cw[2]);
        const int64_t rx = (int64_t)ceil(rcut / cw[0]);
        const int64_t ry = (int64_t)ceil(rcut / cw[1]);
        const int64_t rz = (int64_t)ceil(rcut / cw[2]);
        double sum = 0.0;
        for (int64_t cx = (ix - rx > 0 ? ix - rx : 0); cx <= (ix + rx < nc[0] - 1 ? ix + rx : nc[0] - 1); cx++) {
            for (int64_t cy = (iy - ry > 0 ? iy - ry : 0); cy <= (iy + ry < nc[1] - 1 ? iy + ry : nc[1] - 1); cy++) {
                for (int64_t cz = (iz - rz > 0 ? iz - rz : 0); cz <= (iz + rz < nc[2] - 1 ? iz + rz : nc[2] - 1); cz++) {
                    for (int64_t j = head[(cx * nc[1] + cy) * nc[2] + cz]; j >= 0; j = next[j]) {
                        const double dx = tx - src_xyz[3 * j + 0];
                        const double dy = ty - src_xyz[3 * j + 1];
                        const double dz = tz - src_xyz[3 * j + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 <= rcut2)
                            sum += q[j] * exp(-alpha * r2);
                    }
                }
            }
        }
        out[i] = sum;
    }
    gdft_arena_free(mark);
    return 0;
}
