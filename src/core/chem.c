#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Chemistry operations: molecular symmetry (inertia tensor, candidate axes, operation matching, coordinate
 * transforms, displacement/pair orbit maps) and Lindh model Hessian assembly. */

static inline double vec_dot3(const double *a, const double *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void vec_cross3(const double *a, const double *b, double *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void acc_rank1(int64_t dim, double *hess, int m, const int64_t *atoms, const double *bvecs,
    double coeff) {
    for (int a = 0; a < m; a++) {
        const int64_t ia = 3 * atoms[a];
        const double *ba = bvecs + a * 3;
        for (int b = a; b < m; b++) {
            const int64_t ib = 3 * atoms[b];
            const double *bb = bvecs + b * 3;
            for (int p = 0; p < 3; p++) {
                const double cba = coeff * ba[p];
                for (int q = 0; q < 3; q++) {
                    const double val = cba * bb[q];
                    hess[(ia + p) * dim + (ib + q)] += val;
                    if (a != b)
                        hess[(ib + q) * dim + (ia + p)] += val;
                }
            }
        }
    }
}

static inline double ang_vecs(const double *pi, const double *pj, const double *pk, double *bvecs) {
    const double fx = pi[0] - pj[0], fy = pi[1] - pj[1], fz = pi[2] - pj[2];
    const double lx = pk[0] - pj[0], ly = pk[1] - pj[1], lz = pk[2] - pj[2];
    const double flen = sqrt(fx * fx + fy * fy + fz * fz);
    const double llen = sqrt(lx * lx + ly * ly + lz * lz);
    const double fux = fx / flen, fuy = fy / flen, fuz = fz / flen;
    const double lux = lx / llen, luy = ly / llen, luz = lz / llen;
    double cosine = fux * lux + fuy * luy + fuz * luz;
    if (cosine > 1.0)
        cosine = 1.0;
    if (cosine < -1.0)
        cosine = -1.0;
    const double sine = sqrt(1.0 - cosine * cosine);
    if (bvecs) {
        const double safe = sine > DBL_MIN ? sine : DBL_MIN;
        const double inv_f = 1.0 / (flen * safe);
        const double inv_l = 1.0 / (llen * safe);
        bvecs[0] = (cosine * fux - lux) * inv_f;
        bvecs[1] = (cosine * fuy - luy) * inv_f;
        bvecs[2] = (cosine * fuz - luz) * inv_f;
        bvecs[6] = (cosine * lux - fux) * inv_l;
        bvecs[7] = (cosine * luy - fuy) * inv_l;
        bvecs[8] = (cosine * luz - fuz) * inv_l;
        bvecs[3] = -(bvecs[0] + bvecs[6]);
        bvecs[4] = -(bvecs[1] + bvecs[7]);
        bvecs[5] = -(bvecs[2] + bvecs[8]);
    }
    return sine;
}

static inline void tor_vecs(const double *pi, const double *pj, const double *pk, const double *pl, double *bvecs) {
    const double outer[3] = { pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2] };
    const double central[3] = { pj[0] - pk[0], pj[1] - pk[1], pj[2] - pk[2] };
    const double last[3] = { pl[0] - pk[0], pl[1] - pk[1], pl[2] - pk[2] };
    double n1[3], n2[3];
    vec_cross3(outer, central, n1);
    vec_cross3(last, central, n2);
    const double len = sqrt(vec_dot3(central, central));
    const double n1_sq = vec_dot3(n1, n1);
    const double n2_sq = vec_dot3(n2, n2);
    const double p1 = vec_dot3(outer, central) / (n1_sq * len);
    const double p2 = vec_dot3(last, central) / (n2_sq * len);
    const double s1 = -len / n1_sq;
    const double s2 = len / n2_sq;
    for (int d = 0; d < 3; d++) {
        const double v0 = s1 * n1[d];
        const double v3 = s2 * n2[d];
        const double sh = p1 * n1[d] - p2 * n2[d];
        bvecs[0 + d] = v0;
        bvecs[3 + d] = -v0 + sh;
        bvecs[6 + d] = -v3 - sh;
        bvecs[9 + d] = v3;
    }
}

typedef struct {
    double lo[3], cw[3];
    int64_t nc[3];
    int64_t *head, *next;
} chem_cells;

static void chem_cells_build(int64_t natom, const double *xyz, double cell_w, chem_cells *c) {
    double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
    for (int64_t i = 0; i < natom; i++) {
        for (int k = 0; k < 3; k++) {
            const double v = xyz[i * 3 + k];
            if (v < lo[k]) lo[k] = v;
            if (v > hi[k]) hi[k] = v;
        }
    }
    const double base_w = cell_w > 1e-3 ? cell_w : 1e-3;
    for (int k = 0; k < 3; k++) {
        const double span = hi[k] - lo[k] + 1e-6;
        double w = base_w;
        int64_t n = (int64_t)ceil(span / w);
        if (n < 1) n = 1;
        enum { _CHEM_AXIS_CAP = 64 };
        if (n > _CHEM_AXIS_CAP) {
            n = _CHEM_AXIS_CAP;
            w = span / (double)_CHEM_AXIS_CAP;
        }
        c->lo[k] = lo[k];
        c->cw[k] = w;
        c->nc[k] = n;
    }
    const int64_t ncell = c->nc[0] * c->nc[1] * c->nc[2];
    c->head = gdft_take((size_t)ncell * sizeof(int64_t));
    c->next = gdft_take((size_t)natom * sizeof(int64_t));
    for (int64_t i = 0; i < ncell; i++) c->head[i] = -1;
    for (int64_t i = 0; i < natom; i++) {
        int64_t ix = (int64_t)floor((xyz[i * 3 + 0] - c->lo[0]) / c->cw[0]);
        int64_t iy = (int64_t)floor((xyz[i * 3 + 1] - c->lo[1]) / c->cw[1]);
        int64_t iz = (int64_t)floor((xyz[i * 3 + 2] - c->lo[2]) / c->cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= c->nc[0]) ix = c->nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= c->nc[1]) iy = c->nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= c->nc[2]) iz = c->nc[2] - 1;
        const int64_t cid = (ix * c->nc[1] + iy) * c->nc[2] + iz;
        c->next[i] = c->head[cid];
        c->head[cid] = i;
    }
}

static inline void chem_cell_of(const chem_cells *c, const double *r, int64_t *ix, int64_t *iy, int64_t *iz) {
    int64_t x = (int64_t)floor((r[0] - c->lo[0]) / c->cw[0]);
    int64_t y = (int64_t)floor((r[1] - c->lo[1]) / c->cw[1]);
    int64_t z = (int64_t)floor((r[2] - c->lo[2]) / c->cw[2]);
    if (x < 0) x = 0;
    if (x >= c->nc[0]) x = c->nc[0] - 1;
    if (y < 0) y = 0;
    if (y >= c->nc[1]) y = c->nc[1] - 1;
    if (z < 0) z = 0;
    if (z >= c->nc[2]) z = c->nc[2] - 1;
    *ix = x;
    *iy = y;
    *iz = z;
}

int gdft_chem_mhess(int64_t natom, const int64_t *nums, const double *xyz, double k_str,
    double bend_cst, double tor_cst, const double *expn,
    const double *ref_dists, double term_tol, double bend_min_sine,
    double tor_min_sine, double *hess_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !nums || !xyz || !expn || !ref_dists || !hess_out)
        return -1;
    const int64_t dim = 3 * natom;
    memset(hess_out, 0, (size_t)(dim * dim) * sizeof(double));
    if (natom < 2)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    int *rows = gdft_take((size_t)natom * sizeof(int));
    int row_present[3] = { 0, 0, 0 };
    for (int64_t i = 0; i < natom; i++) {
        const int64_t z = nums[i];
        const int r = z <= 2 ? 0 : (z <= 10 ? 1 : 2);
        rows[i] = r;
        row_present[r] = 1;
    }

    double max_r_ref = 0.0, min_alpha = 1e30;
    for (int ri = 0; ri < 3; ri++) {
        if (!row_present[ri]) continue;
        for (int rj = 0; rj < 3; rj++) {
            if (!row_present[rj]) continue;
            const int k = ri * 3 + rj;
            if (ref_dists[k] > max_r_ref) max_r_ref = ref_dists[k];
            if (expn[k] > 0.0 && expn[k] < min_alpha) min_alpha = expn[k];
        }
    }
    if (min_alpha >= 1e29) min_alpha = 0.1;

    /* Pass 1: find max_damp over pairs with r <= max_r_ref (val <= 1.0 outside max_r_ref) */
    double max_damp = 0.0;
    {
        const gdft_mark m1 = gdft_arena_mark();
        chem_cells c1;
        chem_cells_build(natom, xyz, max_r_ref > 1.0 ? max_r_ref : 1.0, &c1);
        const double mr2 = max_r_ref * max_r_ref;
        for (int64_t i = 0; i < natom; i++) {
            const int ri = rows[i];
            int64_t ix, iy, iz;
            chem_cell_of(&c1, xyz + i * 3, &ix, &iy, &iz);
            for (int64_t dx = -1; dx <= 1; dx++) {
                const int64_t jx = ix + dx;
                if (jx < 0 || jx >= c1.nc[0]) continue;
                for (int64_t dy = -1; dy <= 1; dy++) {
                    const int64_t jy = iy + dy;
                    if (jy < 0 || jy >= c1.nc[1]) continue;
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t jz = iz + dz;
                        if (jz < 0 || jz >= c1.nc[2]) continue;
                        for (int64_t j = c1.head[(jx * c1.nc[1] + jy) * c1.nc[2] + jz]; j >= 0; j = c1.next[j]) {
                            if (j <= i) continue;
                            const double rx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
                            const double ry = xyz[i * 3 + 1] - xyz[j * 3 + 1];
                            const double rz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
                            const double r2 = rx * rx + ry * ry + rz * rz;
                            if (r2 > mr2) continue;
                            const int rj = rows[j];
                            const double r_ref = ref_dists[ri * 3 + rj];
                            const double val = exp(expn[ri * 3 + rj] * (r_ref * r_ref - r2));
                            if (val > max_damp) max_damp = val;
                        }
                    }
                }
            }
        }
        gdft_arena_free(m1);
    }

    const double norm_max = max_damp > 1.0 ? max_damp : 1.0;
    const double nbr_tol = term_tol / norm_max;
    const double log_term = nbr_tol > 1e-300 ? -log(nbr_tol) : 700.0;
    const double r_cut2 = max_r_ref * max_r_ref + (log_term > 0.0 ? log_term / min_alpha : 0.0);
    const double r_cut = sqrt(r_cut2 > 1.0 ? r_cut2 : 1.0);

    /* Pass 2: build O(N) CSR neighbor list (nb_off, nb_idx, nb_damp) via 3D spatial cell list */
    chem_cells cells;
    chem_cells_build(natom, xyz, r_cut, &cells);
    int64_t *nb_off = gdft_take_zeros((size_t)(natom + 1) * sizeof(int64_t));
    for (int64_t i = 0; i < natom; i++) {
        const int ri = rows[i];
        int64_t ix, iy, iz, cnt = 0;
        chem_cell_of(&cells, xyz + i * 3, &ix, &iy, &iz);
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= cells.nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= cells.nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= cells.nc[2]) continue;
                    for (int64_t j = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; j >= 0; j = cells.next[j]) {
                        if (j == i) continue;
                        const double rx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
                        const double ry = xyz[i * 3 + 1] - xyz[j * 3 + 1];
                        const double rz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > r_cut2) continue;
                        const int rj = rows[j];
                        const double r_ref = ref_dists[ri * 3 + rj];
                        const double val = exp(expn[ri * 3 + rj] * (r_ref * r_ref - r2));
                        if (val > nbr_tol) cnt++;
                    }
                }
            }
        }
        nb_off[i + 1] = nb_off[i] + cnt;
    }
    const int64_t nnz = nb_off[natom];
    int64_t *nb_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    double *nb_damp = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    for (int64_t i = 0; i < natom; i++) {
        const int ri = rows[i];
        int64_t ix, iy, iz, pos = nb_off[i];
        chem_cell_of(&cells, xyz + i * 3, &ix, &iy, &iz);
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= cells.nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= cells.nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= cells.nc[2]) continue;
                    for (int64_t j = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; j >= 0; j = cells.next[j]) {
                        if (j == i) continue;
                        const double rx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
                        const double ry = xyz[i * 3 + 1] - xyz[j * 3 + 1];
                        const double rz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > r_cut2) continue;
                        const int rj = rows[j];
                        const double r_ref = ref_dists[ri * 3 + rj];
                        const double val = exp(expn[ri * 3 + rj] * (r_ref * r_ref - r2));
                        if (val > nbr_tol) {
                            nb_idx[pos] = j;
                            nb_damp[pos] = val;
                            pos++;
                        }
                    }
                }
            }
        }
    }

    /* Stretches */
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t k = nb_off[i]; k < nb_off[i + 1]; k++) {
            const int64_t j = nb_idx[k];
            if (j <= i) continue;
            const double w = nb_damp[k];
            if (w <= term_tol)
                continue;
            const double dx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
            const double dy = xyz[i * 3 + 1] - xyz[j * 3 + 1];
            const double dz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
            const double inv_r = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
            const double ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
            const int64_t atoms[2] = { i, j };
            const double bvecs[6] = { ux, uy, uz, -ux, -uy, -uz };
            acc_rank1(dim, hess_out, 2, atoms, bvecs, k_str * w);
        }
    }

    /* Bends */
    for (int64_t ctr = 0; ctr < natom; ctr++) {
        const int64_t c0 = nb_off[ctr], c1 = nb_off[ctr + 1];
        for (int64_t ai = c0; ai < c1; ai++) {
            const int64_t h0 = nb_idx[ai];
            const double w1 = nb_damp[ai];
            for (int64_t bi = ai + 1; bi < c1; bi++) {
                const int64_t last = nb_idx[bi];
                const double w = w1 * nb_damp[bi];
                if (w <= term_tol)
                    continue;
                double bvecs[9];
                const double sine = ang_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + last * 3, bvecs);
                if (sine <= bend_min_sine)
                    continue;
                const int64_t atoms[3] = { h0, ctr, last };
                acc_rank1(dim, hess_out, 3, atoms, bvecs, bend_cst * w);
            }
        }
    }

    /* Torsions */
    for (int64_t ctr = 0; ctr < natom; ctr++) {
        const int64_t c0 = nb_off[ctr], c1 = nb_off[ctr + 1];
        for (int64_t bi = c0; bi < c1; bi++) {
            const int64_t other = nb_idx[bi];
            if (other <= ctr)
                continue;
            const double w_mid = nb_damp[bi];
            const int64_t o0 = nb_off[other], o1 = nb_off[other + 1];
            for (int64_t ai = c0; ai < c1; ai++) {
                const int64_t h0 = nb_idx[ai];
                if (h0 == other)
                    continue;
                const double w12 = nb_damp[ai] * w_mid;
                for (int64_t ci = o0; ci < o1; ci++) {
                    const int64_t last = nb_idx[ci];
                    if (last == ctr || last == h0)
                        continue;
                    const double w = w12 * nb_damp[ci];
                    if (w <= term_tol)
                        continue;
                    const double s1 = ang_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + other * 3, NULL);
                    if (s1 <= tor_min_sine)
                        continue;
                    const double s2 = ang_vecs(xyz + ctr * 3, xyz + other * 3, xyz + last * 3, NULL);
                    if (s2 <= tor_min_sine)
                        continue;
                    double bvecs[12];
                    tor_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + other * 3, xyz + last * 3,
                        bvecs);
                    const int64_t atoms[4] = { h0, ctr, other, last };
                    acc_rank1(dim, hess_out, 4, atoms, bvecs, tor_cst * w);
                }
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}

/* Elementwise Gauss error function for the dispersion damping of gdft.chemistry.dispersion.
 *
 * np.vectorize(math.erf) is a Python-level loop over elements and costs about a microsecond each; this is one C loop
 * over contiguous floats, so the pair matrices of the EEQ charges and the damping factors are filled at memory speed.
 */

void gdft_erf(const double *vals, int64_t cnt, double *out) {
    for (int64_t i = 0; i < cnt; i++)
        out[i] = erf(vals[i]);
}

/* Geometric counterpoise (gCP) and short-range basis-set (SRB) pair-loop kernels.
 * The unequal-exponent 1s-1s Slater overlap cancels badly in float32, so scalar pair intermediates stay double while
 * inputs and the nuclear gradient array are single precision. */

static void slater_ovlp(double a, double b, double r, double tol, double *ovlp, double *deriv) {
    const double avg = 0.5 * (a + b);
    if (fabs(a - b) <= tol * avg) {
        const double sc = avg * r, dec = exp(-sc);
        *ovlp = dec * (1.0 + sc + (sc * sc) / 3.0);
        *deriv = -avg * dec * (sc + sc * sc) / 3.0;
        return;
    }
    const double delta = a * a - b * b, norm = 4.0 * pow(a * b, 1.5) / (delta * delta * delta);
    const double inv_r = 1.0 / r, ta = exp(-a * r), tb = exp(-b * r);
    const double cp = 4.0 * a * b * inv_r + b * delta, rp = 4.0 * a * b * inv_r - a * delta;
    const double d_inv = -4.0 * a * b * inv_r * inv_r;
    *ovlp = norm * (tb * cp - ta * rp);
    *deriv = norm * (tb * (d_inv - b * cp) - ta * (d_inv - a * rp));
}

int gdft_gcp_e_grad(int64_t natom, const int64_t *nums, const double *xyz, const double *slater,
    const double *incomp, const double *virt_cnts, double sigma, double alpha,
    double beta, double eta, double cut, double tol, double *e_out,
    double *grad) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    double e = 0.0;
    memset(grad, 0, (size_t)(natom * 3) * sizeof(double));
    if (natom < 2 || cut <= 0.0) {
        *e_out = 0.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    chem_cells cells;
    chem_cells_build(natom, xyz, cut, &cells);
    for (int64_t i = 0; i < natom; i++) {
        const int64_t zi = nums[i] - 1;
        const double em = (double)incomp[zi];
        if (em == 0.0)
            continue;
        const double ei = (double)eta * (double)slater[zi];
        int64_t ix, iy, iz;
        chem_cell_of(&cells, xyz + i * 3, &ix, &iy, &iz);
        for (int64_t dcx = -1; dcx <= 1; dcx++) {
            const int64_t jx = ix + dcx;
            if (jx < 0 || jx >= cells.nc[0]) continue;
            for (int64_t dcy = -1; dcy <= 1; dcy++) {
                const int64_t jy = iy + dcy;
                if (jy < 0 || jy >= cells.nc[1]) continue;
                for (int64_t dcz = -1; dcz <= 1; dcz++) {
                    const int64_t jz = iz + dcz;
                    if (jz < 0 || jz >= cells.nc[2]) continue;
                    for (int64_t j = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; j >= 0; j = cells.next[j]) {
                        if (j == i)
                            continue;
                        const double dx = (double)xyz[i * 3 + 0] - (double)xyz[j * 3 + 0];
                        const double dy = (double)xyz[i * 3 + 1] - (double)xyz[j * 3 + 1];
                        const double dz = (double)xyz[i * 3 + 2] - (double)xyz[j * 3 + 2];
                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                        if (r <= 0.0 || r > (double)cut)
                            continue;
                        const int64_t zj = nums[j] - 1;
                        const double ej = (double)eta * (double)slater[zj];
                        double ov = 0.0, dov = 0.0;
                        slater_ovlp(ei, ej, r, (double)tol, &ov, &dov);
                        if (ov <= 0.0)
                            continue;
                        const double nv = (double)virt_cnts[zj];
                        const double dec = exp(-(double)alpha * pow(r, (double)beta));
                        const double pair_e = (double)sigma * em * dec / sqrt(ov * nv);
                        e += pair_e;
                        const double d_dec = -(double)alpha * (double)beta * pow(r, (double)beta - 1.0);
                        const double rad_d = pair_e * (d_dec - 0.5 * dov / ov) / r;
                        const double fx = (double)(rad_d * dx), fy = (double)(rad_d * dy), fz = (double)(rad_d * dz);
                        grad[i * 3 + 0] += fx;
                        grad[i * 3 + 1] += fy;
                        grad[i * 3 + 2] += fz;
                        grad[j * 3 + 0] -= fx;
                        grad[j * 3 + 1] -= fy;
                        grad[j * 3 + 2] -= fz;
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
    *e_out = e;
    return 0;
}

int gdft_srb_e_grad(int64_t natom, const int64_t *nums, const double *xyz, const double *radii,
    double scl, double gamma, double cut, double *e_out, double *grad) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    double e = 0.0;
    memset(grad, 0, (size_t)(natom * 3) * sizeof(double));
    if (natom < 2 || cut <= 0.0) {
        *e_out = 0.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    chem_cells cells;
    chem_cells_build(natom, xyz, cut, &cells);
    for (int64_t i = 0; i < natom; i++) {
        int64_t ix, iy, iz;
        chem_cell_of(&cells, xyz + i * 3, &ix, &iy, &iz);
        for (int64_t dcx = -1; dcx <= 1; dcx++) {
            const int64_t jx = ix + dcx;
            if (jx < 0 || jx >= cells.nc[0]) continue;
            for (int64_t dcy = -1; dcy <= 1; dcy++) {
                const int64_t jy = iy + dcy;
                if (jy < 0 || jy >= cells.nc[1]) continue;
                for (int64_t dcz = -1; dcz <= 1; dcz++) {
                    const int64_t jz = iz + dcz;
                    if (jz < 0 || jz >= cells.nc[2]) continue;
                    for (int64_t j = cells.head[(jx * cells.nc[1] + jy) * cells.nc[2] + jz]; j >= 0; j = cells.next[j]) {
                        if (j <= i)
                            continue;
                        const double dx = (double)xyz[i * 3 + 0] - (double)xyz[j * 3 + 0];
                        const double dy = (double)xyz[i * 3 + 1] - (double)xyz[j * 3 + 1];
                        const double dz = (double)xyz[i * 3 + 2] - (double)xyz[j * 3 + 2];
                        const double r = sqrt(dx * dx + dy * dy + dz * dz);
                        if (r <= 0.0 || r > (double)cut)
                            continue;
                        const double sum_r = (double)radii[nums[i] - 1] + (double)radii[nums[j] - 1];
                        const double rate = (double)gamma * pow(sum_r, 0.75);
                        const double zprod = pow((double)nums[i] * (double)nums[j], 1.5);
                        const double pair_e = -(double)scl * zprod * exp(-rate * r);
                        e += pair_e;
                        const double rad_d = -rate * pair_e / r;
                        const double fx = (double)(rad_d * dx), fy = (double)(rad_d * dy), fz = (double)(rad_d * dz);
                        grad[i * 3 + 0] += fx;
                        grad[i * 3 + 1] += fy;
                        grad[i * 3 + 2] += fz;
                        grad[j * 3 + 0] -= fx;
                        grad[j * 3 + 1] -= fy;
                        grad[j * 3 + 2] -= fz;
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
    *e_out = e;
    return 0;
}

/* Three-body Axilrod-Teller-Muto dispersion energy, explicit gradient, and dE/dCN over all atom triples. The loop over
 * the third atom is vectorized: positions and gradients are stored by axis and the unsymmetric slopes also
 * transposed, so every access along it is contiguous. */

typedef struct {
    int64_t n;
    const double *x; /* (3, n) */
    const double *slp_t; /* (n, n) transpose of slope */
    const double *dists, *c6, *slp, *rad;
    double scl, rad_scl, alpha;
    double *parts; /* (nthreads, stride): energy sum, (3, n) gradient, (n,) dE/dCN */
    int64_t stride, next;
} job_t;

/* All triples (i, j, k > j). */
static void pair_row(const job_t *job, int64_t i, int64_t j, double *e, double *restrict grad,
    double *restrict dcn) {
    const int64_t n = job->n;
    const double *x = job->x, *ri = job->dists + i * n, *rj = job->dists + j * n;
    const double *ci = job->c6 + i * n, *cj = job->c6 + j * n;
    const double *si = job->slp + i * n, *sj = job->slp + j * n;
    const double *ti = job->slp_t + i * n, *tj = job->slp_t + j * n;
    const double *qi = job->rad + i * n, *qj = job->rad + j * n;
    const double r1 = ri[j], cij = ci[j], rad_ij = qi[j], q1 = r1 * r1, alpha = job->alpha;
    const double inv_cij = 1.0 / cij, inv_q1 = 1.0 / q1, log_scl = gdft_log_d(job->rad_scl);
    const double sij = si[j], sji = sj[i];
    const double xi[3] = { x[i], x[n + i], x[2 * n + i] }, xj[3] = { x[j], x[n + j], x[2 * n + j] };
    double tot = 0.0, to_i = 0.0, to_j = 0.0, gi[3] = { 0.0, 0.0, 0.0 }, gj[3] = { 0.0, 0.0, 0.0 };
#pragma omp simd reduction(+ : tot, to_i, to_j, gi[ : 3], gj[ : 3])
    for (int64_t k = j + 1; k < n; k++) {
        const double cjk = cj[k], cki = ci[k], product_c = cij * cjk * cki;
        const int on = product_c > 0.0;
        const double r2 = rj[k], r3 = ri[k], q2 = r2 * r2, q3 = r3 * r3;
        const double rad = gdft_cbrt_d(rad_ij * qj[k] * qi[k]);
        const double pref = on ? job->scl * sqrt(on ? product_c : 1.0) : 0.0;
        const double rat = gdft_exp_d(alpha * (log_scl + gdft_log_d(rad) - (1.0 / 3.0) * gdft_log_d(r1 * r2 * r3)));
        const double damp = 1.0 / (1.0 + 6.0 * rat), steep = damp * damp * alpha * rat;
        const double c1 = q1 + q2 - q3, c2 = q2 + q3 - q1, c3 = q3 + q1 - q2;
        const double squares = q1 * q2 * q3, inv3 = 1.0 / (r1 * r2 * r3 * squares), inv5 = inv3 / squares;
        const double prod = c1 * c2 * c3, ang = 0.375 * prod * inv5 + inv3;
        const double term = pref * damp * ang;
        const double d1 = c2 * c3 - c1 * c3 + c1 * c2, d2 = c2 * c3 + c1 * c3 - c1 * c2;
        const double d3 = -c2 * c3 + c1 * c3 + c1 * c2;
        const double inv_q2 = 1.0 / q2, inv_q3 = 1.0 / q3;
#define EDGE_FORCE(d, inv) \
    (2.0 * pref * (damp * (0.375 * ((d) * inv5 - 2.5 * prod * inv5 * (inv)) - 1.5 * inv3 * (inv)) + steep * (inv) * ang))
        const double f1 = EDGE_FORCE(d1, inv_q1), f2 = EDGE_FORCE(d2, inv_q2),
                    f3 = EDGE_FORCE(d3, inv_q3);
#undef EDGE_FORCE
        const double inv_cjk = on ? 1.0 / (on ? cjk : 1.0) : 0.0, inv_cki = on ? 1.0 / (on ? cki : 1.0) : 0.0;
        tot += term;
        to_i += 0.5 * term * (sij * inv_cij + si[k] * inv_cki);
        to_j += 0.5 * term * (sji * inv_cij + sj[k] * inv_cjk);
        dcn[k] += 0.5 * term * (tj[k] * inv_cjk + ti[k] * inv_cki);
        for (int a = 0; a < 3; a++) {
            const double xk = x[a * n + k];
            const double e1 = xi[a] - xj[a], e2 = xj[a] - xk, e3 = xk - xi[a];
            gi[a] += f1 * e1 - f3 * e3;
            gj[a] += -f1 * e1 + f2 * e2;
            grad[a * n + k] += -f2 * e2 + f3 * e3;
        }
    }
    *e += tot;
    dcn[i] += to_i;
    dcn[j] += to_j;
    for (int a = 0; a < 3; a++) {
        grad[a * n + i] += gi[a];
        grad[a * n + j] += gj[a];
    }
}

static void wrk(void *ctx, int thr) {
    job_t *job = ctx;
    const int64_t n = job->n;
    double *e = job->parts + (size_t)thr * job->stride;
    FOR_EACH(i, job->next, n - 2) {
        for (int64_t j = i + 1; j < n - 1; j++)
            pair_row(job, i, j, e, e + 1, e + 1 + 3 * n);
    }
}

/* x: (n, 3); distances, c6, slope, radii: (n, n), all but slope symmetric. gradient: (n, 3); dcn: (n,). */
int gdft_3body(int64_t n, const double *x, const double *dists, const double *c6, const double *slp,
    const double *radii, double scl, double rad_scl, double alpha, int nthreads, double *e,
    double *grad, double *dcn) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("n", n);
    const int64_t stride = (1 + 4 * n + 7) / 8 * 8;
    double *shr = scr(0, n * n + 3 * n);
    double *slp_t = shr + 3 * n;
    for (int64_t i = 0; i < n; i++) {
        for (int a = 0; a < 3; a++)
            shr[a * n + i] = x[3 * i + a];
        for (int64_t k = 0; k < n; k++)
            slp_t[i * n + k] = slp[k * n + i];
    }
    job_t job = { n, shr, slp_t, dists, c6, slp, radii, scl, rad_scl,
        alpha, dscr_zero(1, nthreads * stride), stride, 0 };
    parallel_run(nthreads, wrk, &job);
    *e = 0.0;
    memset(grad, 0, (size_t)(3 * n) * sizeof(double));
    memset(dcn, 0, (size_t)n * sizeof(double));
    for (int t = 0; t < nthreads; t++) {
        const double *part = job.parts + (size_t)t * stride;
        *e += part[0];
        for (int64_t i = 0; i < n; i++) {
            for (int a = 0; a < 3; a++)
                grad[3 * i + a] += part[1 + a * n + i];
            dcn[i] += part[1 + 3 * n + i];
        }
    }
    return 0;
}
