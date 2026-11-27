#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include "gdft_vmath.h"
#include "../include/gdft/gdft_trc.h"


/* Chemistry operations: molecular symmetry (inertia tensor, candidate axes, operation matching, coordinate
 * transforms, displacement/pair orbit maps) and Lindh model Hessian assembly. */


static inline float vec_dot3(const float *a, const float *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static inline void vec_cross3(const float *a, const float *b, float *out) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

int gdft_chem_iaxes(int64_t natom, const float *xyz, const float *masses, const gdft_blas *blas,
                           float *ctr_out, float *evals_out, float *axes_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !xyz || !blas || !ctr_out || !evals_out || !axes_out) return -1;
    double cx = 0.0, cy = 0.0, cz = 0.0, total_mass = 0.0;
    for (int64_t i = 0; i < natom; i++) {
        const double w = masses ? (double)masses[i] : 1.0;
        total_mass += w;
        cx += w * (double)xyz[i * 3 + 0];
        cy += w * (double)xyz[i * 3 + 1];
        cz += w * (double)xyz[i * 3 + 2];
    }
    if (total_mass <= 0.0) return -1;
    cx /= total_mass;
    cy /= total_mass;
    cz /= total_mass;
    ctr_out[0] = (float)cx;
    ctr_out[1] = (float)cy;
    ctr_out[2] = (float)cz;

    double tensor[9] = {0.0};
    for (int64_t i = 0; i < natom; i++) {
        const double w = masses ? (double)masses[i] : 1.0;
        const double dx = (double)xyz[i * 3 + 0] - cx;
        const double dy = (double)xyz[i * 3 + 1] - cy;
        const double dz = (double)xyz[i * 3 + 2] - cz;
        const double r2 = dx * dx + dy * dy + dz * dz;
        tensor[0] += w * (r2 - dx * dx);
        tensor[1] += w * (-dx * dy);
        tensor[2] += w * (-dx * dz);
        tensor[3] += w * (-dy * dx);
        tensor[4] += w * (r2 - dy * dy);
        tensor[5] += w * (-dy * dz);
        tensor[6] += w * (-dz * dx);
        tensor[7] += w * (-dz * dy);
        tensor[8] += w * (r2 - dz * dz);
    }
    double evals[3] = {0.0};
    const int info = gdft_eigh(blas, 3, tensor, evals);
    if (info != 0) return info;
    for (int k = 0; k < 3; k++) evals_out[k] = (float)evals[k];
    for (int k = 0; k < 9; k++) axes_out[k] = (float)tensor[k];
    return 0;
}

static void add_axis(const float *vec, float len, float deg_len, int64_t max_axes,
                               float *axes_out, int64_t *naxes) {
    if (len <= deg_len || *naxes >= max_axes) return;
    const float inv = 1.0f / len;
    const float ux = vec[0] * inv, uy = vec[1] * inv, uz = vec[2] * inv;
    const float limit = 1.0f - deg_len;
    for (int64_t k = 0; k < *naxes; k++) {
        const float *kept = axes_out + k * 3;
        const float d = fabsf(ux * kept[0] + uy * kept[1] + uz * kept[2]);
        if (d > limit) return;
    }
    float *dst = axes_out + (*naxes) * 3;
    dst[0] = ux;
    dst[1] = uy;
    dst[2] = uz;
    (*naxes)++;
}

int gdft_chem_caxes(int64_t natom, const float *xyz, const gdft_blas *blas, float deg_len,
                             int64_t max_axes, float *axes_out, int64_t *naxes_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !xyz || !axes_out || !naxes_out) return -1;
    const gdft_mark mark = gdft_arena_mark();
    float *radial = gdft_take((size_t)(natom * 3) * sizeof(float));
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    for (int64_t i = 0; i < natom; i++) {
        cx += xyz[i * 3 + 0];
        cy += xyz[i * 3 + 1];
        cz += xyz[i * 3 + 2];
    }
    const float inv_n = 1.0f / (float)natom;
    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;

    int64_t nrad = 0;
    int64_t naxes = 0;
    for (int64_t i = 0; i < natom; i++) {
        const float vx = xyz[i * 3 + 0] - cx;
        const float vy = xyz[i * 3 + 1] - cy;
        const float vz = xyz[i * 3 + 2] - cz;
        const float len = sqrtf(vx * vx + vy * vy + vz * vz);
        if (len > deg_len) {
            float *r = radial + nrad * 3;
            r[0] = vx;
            r[1] = vy;
            r[2] = vz;
            nrad++;
            add_axis(r, len, deg_len, max_axes, axes_out, &naxes);
        }
    }
    for (int64_t i = 0; i < nrad; i++) {
        for (int64_t j = i + 1; j < nrad; j++) {
            float c[3];
            vec_cross3(radial + i * 3, radial + j * 3, c);
            const float len = sqrtf(vec_dot3(c, c));
            add_axis(c, len, deg_len, max_axes, axes_out, &naxes);
        }
    }
    if (blas) {
        float ctr[3], evals[3], inert_axes[9];
        if (gdft_chem_iaxes(natom, xyz, NULL, blas, ctr, evals, inert_axes) == 0) {
            for (int k = 0; k < 3; k++) {
                const float *ax = inert_axes + k * 3;
                const float len = sqrtf(vec_dot3(ax, ax));
                add_axis(ax, len, deg_len, max_axes, axes_out, &naxes);
            }
        }
    }
    *naxes_out = naxes;
    gdft_arena_free(mark);
    return 0;
}

int gdft_chem_mop(int64_t natom, const float *xyz, const int64_t *nums, const float *rot,
                              float tol, int64_t *perm_out, float *rmsd_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !xyz || !nums || !rot || !perm_out) return -1;
    const gdft_mark mark = gdft_arena_mark();
    uint8_t *used = gdft_take_zeros((size_t)natom);
    const float tol2 = tol * tol;
    double sum_d2 = 0.0;
    for (int64_t i = 0; i < natom; i++) {
        const float x = xyz[i * 3 + 0], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
        const float mx = rot[0] * x + rot[1] * y + rot[2] * z;
        const float my = rot[3] * x + rot[4] * y + rot[5] * z;
        const float mz = rot[6] * x + rot[7] * y + rot[8] * z;
        const int64_t zi = nums[i];
        int64_t best = -1;
        float best_d2 = FLT_MAX;
        for (int64_t j = 0; j < natom; j++) {
            if (nums[j] != zi) continue;
            const float dx = xyz[j * 3 + 0] - mx;
            const float dy = xyz[j * 3 + 1] - my;
            const float dz = xyz[j * 3 + 2] - mz;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) {
                best_d2 = d2;
                best = j;
            }
        }
        if (best < 0 || best_d2 > tol2 || used[best]) {
            gdft_arena_free(mark);
            return 0;
        }
        used[best] = 1;
        perm_out[i] = best;
        sum_d2 += (double)best_d2;
    }
    if (rmsd_out) *rmsd_out = sqrtf((float)(sum_d2 / (double)natom));
    gdft_arena_free(mark);
    return 1;
}

int gdft_chem_xform(int64_t natom, const float *xyz, const float *rot, const float *sh,
                               float *out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom < 0 || !xyz || !rot || !out) return -1;
    const float sx = sh ? sh[0] : 0.0f;
    const float sy = sh ? sh[1] : 0.0f;
    const float sz = sh ? sh[2] : 0.0f;
    for (int64_t i = 0; i < natom; i++) {
        const float x = xyz[i * 3 + 0], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
        out[i * 3 + 0] = rot[0] * x + rot[1] * y + rot[2] * z + sx;
        out[i * 3 + 1] = rot[3] * x + rot[4] * y + rot[5] * z + sy;
        out[i * 3 + 2] = rot[6] * x + rot[7] * y + rot[8] * z + sz;
    }
    return 0;
}

int gdft_chem_dmap(int64_t natom, int64_t nops, const int64_t *perms, const float *rots,
                               int64_t *rep_out, int64_t *nrep_out, int64_t *slot_out, float *sign_out,
                               int64_t *op_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || nops <= 0 || !perms || !rots || !rep_out || !nrep_out || !slot_out ||
        !sign_out || !op_out)
        return -1;
    const int64_t cnt = 3 * natom;
    const int64_t nimg = nops * cnt;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *img_op = gdft_take((size_t)nimg * sizeof(int64_t));
    int64_t *img_src = gdft_take((size_t)nimg * sizeof(int64_t));
    int64_t *img_tgt = gdft_take((size_t)nimg * sizeof(int64_t));
    float *img_fac = gdft_take((size_t)nimg * sizeof(float));
    int64_t *labels = gdft_take((size_t)cnt * sizeof(int64_t));
    int64_t *label_to_slot = gdft_take((size_t)cnt * sizeof(int64_t));
    uint8_t *chosen = gdft_take_zeros((size_t)cnt);

    int64_t idx = 0;
    for (int64_t op = 0; op < nops; op++) {
        const int64_t *perm = perms + op * natom;
        const float *rot = rots + op * 9;
        for (int64_t atom = 0; atom < natom; atom++) {
            for (int comp = 0; comp < 3; comp++) {
                int best_r = 0;
                float best_abs = fabsf(rot[0 * 3 + comp]);
                for (int r = 1; r < 3; r++) {
                    const float av = fabsf(rot[r * 3 + comp]);
                    if (av > best_abs) {
                        best_abs = av;
                        best_r = r;
                    }
                }
                img_op[idx] = op;
                img_src[idx] = 3 * atom + comp;
                img_tgt[idx] = 3 * perm[atom] + best_r;
                img_fac[idx] = rot[best_r * 3 + comp];
                idx++;
            }
        }
    }

    for (int64_t i = 0; i < cnt; i++) labels[i] = i;
    int merged = 1;
    while (merged) {
        merged = 0;
        for (int64_t k = 0; k < nimg; k++) {
            const int64_t lt = labels[img_tgt[k]], ls = labels[img_src[k]];
            if (lt != ls) {
                const int64_t high = lt > ls ? lt : ls;
                const int64_t low = lt < ls ? lt : ls;
                for (int64_t i = 0; i < cnt; i++) {
                    if (labels[i] == high) labels[i] = low;
                }
                merged = 1;
            }
        }
    }

    int64_t nrep = 0;
    for (int64_t i = 0; i < cnt; i++) label_to_slot[i] = -1;
    for (int64_t i = 0; i < cnt; i++) {
        if (labels[i] == i) {
            label_to_slot[i] = nrep;
            rep_out[nrep] = i;
            nrep++;
        }
    }
    *nrep_out = nrep;
    for (int64_t i = 0; i < cnt; i++) {
        slot_out[i] = label_to_slot[labels[i]];
        sign_out[i] = 1.0f;
        op_out[i] = 0;
    }
    for (int64_t k = 0; k < nimg; k++) {
        const int64_t tgt = img_tgt[k];
        if (chosen[tgt] || img_src[k] != rep_out[slot_out[tgt]]) continue;
        sign_out[tgt] = img_fac[k];
        op_out[tgt] = img_op[k];
        chosen[tgt] = 1;
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_chem_pmap(int64_t natom, int64_t nops, const int64_t *perms, const float *rots,
                       int64_t *label_out, float *sign_out, int64_t *rep_out, int64_t *nrep_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || nops <= 0 || !perms || !rots || !label_out || !sign_out || !rep_out ||
        !nrep_out)
        return -1;
    const int64_t cnt = 3 * natom;
    const int64_t npair = (cnt * (cnt + 1)) / 2;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *images = gdft_take((size_t)(nops * cnt) * sizeof(int64_t));
    float *facs = gdft_take((size_t)(nops * cnt) * sizeof(float));
    int64_t *rows = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *cols = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *pos = gdft_take((size_t)(cnt * cnt) * sizeof(int64_t));
    int64_t *queue = gdft_take((size_t)npair * sizeof(int64_t));

    for (int64_t op = 0; op < nops; op++) {
        const int64_t *perm = perms + op * natom;
        const float *rot = rots + op * 9;
        int64_t *img = images + op * cnt;
        float *fac = facs + op * cnt;
        for (int64_t atom = 0; atom < natom; atom++) {
            for (int comp = 0; comp < 3; comp++) {
                int best_r = 0;
                float best_abs = fabsf(rot[0 * 3 + comp]);
                for (int r = 1; r < 3; r++) {
                    const float av = fabsf(rot[r * 3 + comp]);
                    if (av > best_abs) {
                        best_abs = av;
                        best_r = r;
                    }
                }
                img[3 * atom + comp] = 3 * perm[atom] + best_r;
                fac[3 * atom + comp] = rot[best_r * 3 + comp];
            }
        }
    }

    for (int64_t k = 0; k < cnt * cnt; k++) pos[k] = -1;
    int64_t p = 0;
    for (int64_t r = 0; r < cnt; r++) {
        for (int64_t c = r; c < cnt; c++) {
            rows[p] = r;
            cols[p] = c;
            pos[r * cnt + c] = p;
            label_out[p] = -1;
            sign_out[p] = 0.0f;
            p++;
        }
    }

    int64_t nrep = 0;
    for (int64_t start = 0; start < npair; start++) {
        if (label_out[start] >= 0) continue;
        const int64_t orbit = nrep;
        label_out[start] = orbit;
        sign_out[start] = 1.0f;
        rep_out[orbit] = start;
        nrep++;
        int64_t qlen = 0;
        queue[qlen++] = start;
        while (qlen > 0) {
            const int64_t cur = queue[--qlen];
            const int64_t r0 = rows[cur], c0 = cols[cur];
            const float cur_sign = sign_out[cur];
            for (int64_t op = 0; op < nops; op++) {
                const int64_t *img = images + op * cnt;
                const float *fac = facs + op * cnt;
                const int64_t ir = img[r0], ic = img[c0];
                const int64_t lo = ir < ic ? ir : ic;
                const int64_t hi = ir > ic ? ir : ic;
                const int64_t tgt = pos[lo * cnt + hi];
                if (label_out[tgt] < 0) {
                    label_out[tgt] = orbit;
                    sign_out[tgt] = fac[r0] * fac[c0] * cur_sign;
                    queue[qlen++] = tgt;
                }
            }
        }
    }
    *nrep_out = nrep;
    gdft_arena_free(mark);
    return 0;
}

int gdft_chem_pred(int64_t cnt, int64_t nrep, const int64_t *label, const float *sign, const float *mat,
                          float *unique_out) {
    GDFT_SPAN_FN("chem");
    if (cnt <= 0 || nrep <= 0 || !label || !sign || !mat || !unique_out) return -1;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *cnts = gdft_take_zeros((size_t)nrep * sizeof(int64_t));
    memset(unique_out, 0, (size_t)nrep * sizeof(float));
    int64_t p = 0;
    for (int64_t r = 0; r < cnt; r++) {
        for (int64_t c = r; c < cnt; c++) {
            const int64_t orb = label[p];
            unique_out[orb] += mat[r * cnt + c] * sign[p];
            cnts[orb]++;
            p++;
        }
    }
    for (int64_t k = 0; k < nrep; k++) {
        if (cnts[k] > 0) unique_out[k] /= (float)cnts[k];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_chem_pexp(int64_t cnt, const int64_t *label, const float *sign, const float *unique,
                          float *mat_out) {
    GDFT_SPAN_FN("chem");
    if (cnt <= 0 || !label || !sign || !unique || !mat_out) return -1;
    int64_t p = 0;
    for (int64_t r = 0; r < cnt; r++) {
        for (int64_t c = r; c < cnt; c++) {
            const float val = unique[label[p]] * sign[p];
            mat_out[r * cnt + c] = val;
            mat_out[c * cnt + r] = val;
            p++;
        }
    }
    return 0;
}

static inline void acc_rank1(int64_t dim, float *hess, int m, const int64_t *atoms, const float *bvecs,
                                    float coeff) {
    for (int a = 0; a < m; a++) {
        const int64_t ia = 3 * atoms[a];
        const float *ba = bvecs + a * 3;
        for (int b = a; b < m; b++) {
            const int64_t ib = 3 * atoms[b];
            const float *bb = bvecs + b * 3;
            for (int p = 0; p < 3; p++) {
                const float cba = coeff * ba[p];
                for (int q = 0; q < 3; q++) {
                    const float val = cba * bb[q];
                    hess[(ia + p) * dim + (ib + q)] += val;
                    if (a != b) hess[(ib + q) * dim + (ia + p)] += val;
                }
            }
        }
    }
}

static inline float ang_vecs(const float *pi, const float *pj, const float *pk, float *bvecs) {
    const float fx = pi[0] - pj[0], fy = pi[1] - pj[1], fz = pi[2] - pj[2];
    const float lx = pk[0] - pj[0], ly = pk[1] - pj[1], lz = pk[2] - pj[2];
    const float flen = sqrtf(fx * fx + fy * fy + fz * fz);
    const float llen = sqrtf(lx * lx + ly * ly + lz * lz);
    const float fux = fx / flen, fuy = fy / flen, fuz = fz / flen;
    const float lux = lx / llen, luy = ly / llen, luz = lz / llen;
    float cosine = fux * lux + fuy * luy + fuz * luz;
    if (cosine > 1.0f) cosine = 1.0f;
    if (cosine < -1.0f) cosine = -1.0f;
    const float sine = sqrtf(1.0f - cosine * cosine);
    if (bvecs) {
        const float safe = sine > FLT_MIN ? sine : FLT_MIN;
        const float inv_f = 1.0f / (flen * safe);
        const float inv_l = 1.0f / (llen * safe);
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

static inline void tor_vecs(const float *pi, const float *pj, const float *pk, const float *pl, float *bvecs) {
    const float outer[3] = {pi[0] - pj[0], pi[1] - pj[1], pi[2] - pj[2]};
    const float central[3] = {pj[0] - pk[0], pj[1] - pk[1], pj[2] - pk[2]};
    const float last[3] = {pl[0] - pk[0], pl[1] - pk[1], pl[2] - pk[2]};
    float n1[3], n2[3];
    vec_cross3(outer, central, n1);
    vec_cross3(last, central, n2);
    const float len = sqrtf(vec_dot3(central, central));
    const float n1_sq = vec_dot3(n1, n1);
    const float n2_sq = vec_dot3(n2, n2);
    const float p1 = vec_dot3(outer, central) / (n1_sq * len);
    const float p2 = vec_dot3(last, central) / (n2_sq * len);
    const float s1 = -len / n1_sq;
    const float s2 = len / n2_sq;
    for (int d = 0; d < 3; d++) {
        const float v0 = s1 * n1[d];
        const float v3 = s2 * n2[d];
        const float sh = p1 * n1[d] - p2 * n2[d];
        bvecs[0 + d] = v0;
        bvecs[3 + d] = -v0 + sh;
        bvecs[6 + d] = -v3 - sh;
        bvecs[9 + d] = v3;
    }
}

int gdft_chem_mhess(int64_t natom, const int64_t *nums, const float *xyz, float k_str,
                            float bend_cst, float tor_cst, const float *expn,
                            const float *ref_dists, float term_tol, float bend_min_sine,
                            float tor_min_sine, float *hess_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !nums || !xyz || !expn || !ref_dists || !hess_out) return -1;
    const int64_t dim = 3 * natom;
    memset(hess_out, 0, (size_t)(dim * dim) * sizeof(float));
    if (natom < 2) return 0;

    const gdft_mark mark = gdft_arena_mark();
    int *rows = gdft_take((size_t)natom * sizeof(int));
    float *damp = gdft_take((size_t)(natom * natom) * sizeof(float));
    int64_t *deg = gdft_take_zeros((size_t)natom * sizeof(int64_t));
    int64_t *nbrs = gdft_take((size_t)(natom * natom) * sizeof(int64_t));

    for (int64_t i = 0; i < natom; i++) {
        const int64_t z = nums[i];
        rows[i] = z <= 2 ? 0 : (z <= 10 ? 1 : 2);
    }

    float max_damp = 0.0f;
    for (int64_t i = 0; i < natom; i++) {
        damp[i * natom + i] = 0.0f;
        const int ri = rows[i];
        for (int64_t j = i + 1; j < natom; j++) {
            const float dx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
            const float dy = xyz[i * 3 + 1] - xyz[j * 3 + 1];
            const float dz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
            const float r2 = dx * dx + dy * dy + dz * dz;
            const int rj = rows[j];
            const float alpha = expn[ri * 3 + rj];
            const float r_ref = ref_dists[ri * 3 + rj];
            const float val = expf(alpha * (r_ref * r_ref - r2));
            damp[i * natom + j] = val;
            damp[j * natom + i] = val;
            if (val > max_damp) max_damp = val;
        }
    }

    const float norm_max = max_damp > 1.0f ? max_damp : 1.0f;
    const float nbr_tol = term_tol / norm_max;
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = 0; j < natom; j++) {
            if (damp[i * natom + j] > nbr_tol) {
                nbrs[i * natom + deg[i]++] = j;
            }
        }
    }

    /* Stretches */
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = i + 1; j < natom; j++) {
            const float w = damp[i * natom + j];
            if (w <= term_tol) continue;
            const float dx = xyz[i * 3 + 0] - xyz[j * 3 + 0];
            const float dy = xyz[i * 3 + 1] - xyz[j * 3 + 1];
            const float dz = xyz[i * 3 + 2] - xyz[j * 3 + 2];
            const float inv_r = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
            const float ux = dx * inv_r, uy = dy * inv_r, uz = dz * inv_r;
            const int64_t atoms[2] = {i, j};
            const float bvecs[6] = {ux, uy, uz, -ux, -uy, -uz};
            acc_rank1(dim, hess_out, 2, atoms, bvecs, k_str * w);
        }
    }

    /* Bends */
    for (int64_t ctr = 0; ctr < natom; ctr++) {
        const int64_t d = deg[ctr];
        const int64_t *cnbrs = nbrs + ctr * natom;
        for (int64_t ai = 0; ai < d; ai++) {
            const int64_t h0 = cnbrs[ai];
            const float w1 = damp[h0 * natom + ctr];
            for (int64_t bi = ai + 1; bi < d; bi++) {
                const int64_t last = cnbrs[bi];
                const float w = w1 * damp[ctr * natom + last];
                if (w <= term_tol) continue;
                float bvecs[9];
                const float sine = ang_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + last * 3, bvecs);
                if (sine <= bend_min_sine) continue;
                const int64_t atoms[3] = {h0, ctr, last};
                acc_rank1(dim, hess_out, 3, atoms, bvecs, bend_cst * w);
            }
        }
    }

    /* Torsions */
    for (int64_t ctr = 0; ctr < natom; ctr++) {
        const int64_t dc = deg[ctr];
        const int64_t *cnbrs = nbrs + ctr * natom;
        for (int64_t bi = 0; bi < dc; bi++) {
            const int64_t other = cnbrs[bi];
            if (other <= ctr) continue;
            const float w_mid = damp[ctr * natom + other];
            const int64_t do_ = deg[other];
            const int64_t *onbrs = nbrs + other * natom;
            for (int64_t ai = 0; ai < dc; ai++) {
                const int64_t h0 = cnbrs[ai];
                if (h0 == other) continue;
                const float w12 = damp[h0 * natom + ctr] * w_mid;
                for (int64_t ci = 0; ci < do_; ci++) {
                    const int64_t last = onbrs[ci];
                    if (last == ctr || last == h0) continue;
                    const float w = w12 * damp[other * natom + last];
                    if (w <= term_tol) continue;
                    const float s1 = ang_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + other * 3, NULL);
                    if (s1 <= tor_min_sine) continue;
                    const float s2 = ang_vecs(xyz + ctr * 3, xyz + other * 3, xyz + last * 3, NULL);
                    if (s2 <= tor_min_sine) continue;
                    float bvecs[12];
                    tor_vecs(xyz + h0 * 3, xyz + ctr * 3, xyz + other * 3, xyz + last * 3,
                                    bvecs);
                    const int64_t atoms[4] = {h0, ctr, other, last};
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

void gdft_erf(const float *vals, int64_t cnt, float *out) {
    for (int64_t i = 0; i < cnt; i++) out[i] = erff(vals[i]);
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

int gdft_gcp_e_grad(int64_t natom, const int64_t *nums, const float *xyz, const float *slater,
                             const float *incomp, const float *virt_cnts, float sigma, float alpha,
                             float beta, float eta, float cut, float tol, double *e_out,
                             float *grad) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    double e = 0.0;
    memset(grad, 0, (size_t)(natom * 3) * sizeof(float));
    for (int64_t i = 0; i < natom; i++) {
        const int64_t zi = nums[i] - 1;
        const double em = (double)incomp[zi];
        if (em == 0.0) continue;
        const double ei = (double)eta * (double)slater[zi];
        for (int64_t j = 0; j < natom; j++) {
            if (j == i) continue;
            const double dx = (double)xyz[i * 3 + 0] - (double)xyz[j * 3 + 0];
            const double dy = (double)xyz[i * 3 + 1] - (double)xyz[j * 3 + 1];
            const double dz = (double)xyz[i * 3 + 2] - (double)xyz[j * 3 + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r <= 0.0 || r > (double)cut) continue;
            const int64_t zj = nums[j] - 1;
            const double ej = (double)eta * (double)slater[zj];
            double ov = 0.0, dov = 0.0;
            slater_ovlp(ei, ej, r, (double)tol, &ov, &dov);
            if (ov <= 0.0) continue;
            const double nv = (double)virt_cnts[zj];
            const double dec = exp(-(double)alpha * pow(r, (double)beta));
            const double pair_e = (double)sigma * em * dec / sqrt(ov * nv);
            e += pair_e;
            const double d_dec = -(double)alpha * (double)beta * pow(r, (double)beta - 1.0);
            const double rad_d = pair_e * (d_dec - 0.5 * dov / ov) / r;
            const float fx = (float)(rad_d * dx), fy = (float)(rad_d * dy), fz = (float)(rad_d * dz);
            grad[i * 3 + 0] += fx;
            grad[i * 3 + 1] += fy;
            grad[i * 3 + 2] += fz;
            grad[j * 3 + 0] -= fx;
            grad[j * 3 + 1] -= fy;
            grad[j * 3 + 2] -= fz;
        }
    }
    *e_out = e;
    return 0;
}

int gdft_srb_e_grad(int64_t natom, const int64_t *nums, const float *xyz, const float *radii,
                             float scl, float gamma, float cut, double *e_out, float *grad) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    double e = 0.0;
    memset(grad, 0, (size_t)(natom * 3) * sizeof(float));
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = i + 1; j < natom; j++) {
            const double dx = (double)xyz[i * 3 + 0] - (double)xyz[j * 3 + 0];
            const double dy = (double)xyz[i * 3 + 1] - (double)xyz[j * 3 + 1];
            const double dz = (double)xyz[i * 3 + 2] - (double)xyz[j * 3 + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            if (r <= 0.0 || r > (double)cut) continue;
            const double sum_r = (double)radii[nums[i] - 1] + (double)radii[nums[j] - 1];
            const double rate = (double)gamma * pow(sum_r, 0.75);
            const double zprod = pow((double)nums[i] * (double)nums[j], 1.5);
            const double pair_e = -(double)scl * zprod * exp(-rate * r);
            e += pair_e;
            const double rad_d = -rate * pair_e / r;
            const float fx = (float)(rad_d * dx), fy = (float)(rad_d * dy), fz = (float)(rad_d * dz);
            grad[i * 3 + 0] += fx;
            grad[i * 3 + 1] += fy;
            grad[i * 3 + 2] += fz;
            grad[j * 3 + 0] -= fx;
            grad[j * 3 + 1] -= fy;
            grad[j * 3 + 2] -= fz;
        }
    }
    *e_out = e;
    return 0;
}

/* Three-body Axilrod-Teller-Muto dispersion energy, explicit gradient, and dE/dCN over all atom triples. The loop over
 * the third atom is vectorized: positions and gradients are stored by axis and the unsymmetric slopes also
 * transposed, so every access along it is contiguous. */


typedef struct {
    int64_t n;
    const float *x;       /* (3, n) */
    const float *slp_t; /* (n, n) transpose of slope */
    const float *dists, *c6, *slp, *rad;
    float scl, rad_scl, alpha;
    float *parts; /* (nthreads, stride): energy sum, (3, n) gradient, (n,) dE/dCN */
    int64_t stride, next;
} job_t;

/* All triples (i, j, k > j). */
static void pair_row(const job_t *job, int64_t i, int64_t j, float *e, float *restrict grad,
                     float *restrict dcn) {
    const int64_t n = job->n;
    const float *x = job->x, *ri = job->dists + i * n, *rj = job->dists + j * n;
    const float *ci = job->c6 + i * n, *cj = job->c6 + j * n;
    const float *si = job->slp + i * n, *sj = job->slp + j * n;
    const float *ti = job->slp_t + i * n, *tj = job->slp_t + j * n;
    const float *qi = job->rad + i * n, *qj = job->rad + j * n;
    const float r1 = ri[j], cij = ci[j], rad_ij = qi[j], q1 = r1 * r1, alpha = job->alpha;
    const float inv_cij = 1.0f / cij, inv_q1 = 1.0f / q1, log_scl = gdft_log_f(job->rad_scl);
    const float sij = si[j], sji = sj[i];
    const float xi[3] = {x[i], x[n + i], x[2 * n + i]}, xj[3] = {x[j], x[n + j], x[2 * n + j]};
    float tot = 0.0f, to_i = 0.0f, to_j = 0.0f, gi[3] = {0.0f, 0.0f, 0.0f}, gj[3] = {0.0f, 0.0f, 0.0f};
#pragma omp simd reduction(+ : tot, to_i, to_j, gi[:3], gj[:3])
    for (int64_t k = j + 1; k < n; k++) {
        const float cjk = cj[k], cki = ci[k], product_c = cij * cjk * cki;
        const int on = product_c > 0.0f;
        const float r2 = rj[k], r3 = ri[k], q2 = r2 * r2, q3 = r3 * r3;
        const float rad = gdft_cbrt_f(rad_ij * qj[k] * qi[k]);
        const float pref = on ? job->scl * sqrtf(on ? product_c : 1.0f) : 0.0f;
        const float rat = gdft_exp_f(alpha * (log_scl + gdft_log_f(rad) - (1.0f / 3.0f) * gdft_log_f(r1 * r2 * r3)));
        const float damp = 1.0f / (1.0f + 6.0f * rat), steep = damp * damp * alpha * rat;
        const float c1 = q1 + q2 - q3, c2 = q2 + q3 - q1, c3 = q3 + q1 - q2;
        const float squares = q1 * q2 * q3, inv3 = 1.0f / (r1 * r2 * r3 * squares), inv5 = inv3 / squares;
        const float prod = c1 * c2 * c3, ang = 0.375f * prod * inv5 + inv3;
        const float term = pref * damp * ang;
        const float d1 = c2 * c3 - c1 * c3 + c1 * c2, d2 = c2 * c3 + c1 * c3 - c1 * c2;
        const float d3 = -c2 * c3 + c1 * c3 + c1 * c2;
        const float inv_q2 = 1.0f / q2, inv_q3 = 1.0f / q3;
#define EDGE_FORCE(d, inv)                                                                                         \
    (2.0f * pref *                                                                                                 \
     (damp * (0.375f * ((d) * inv5 - 2.5f * prod * inv5 * (inv)) - 1.5f * inv3 * (inv)) +           \
      steep * (inv) * ang))
        const float f1 = EDGE_FORCE(d1, inv_q1), f2 = EDGE_FORCE(d2, inv_q2),
                     f3 = EDGE_FORCE(d3, inv_q3);
#undef EDGE_FORCE
        const float inv_cjk = on ? 1.0f / (on ? cjk : 1.0f) : 0.0f, inv_cki = on ? 1.0f / (on ? cki : 1.0f) : 0.0f;
        tot += term;
        to_i += 0.5f * term * (sij * inv_cij + si[k] * inv_cki);
        to_j += 0.5f * term * (sji * inv_cij + sj[k] * inv_cjk);
        dcn[k] += 0.5f * term * (tj[k] * inv_cjk + ti[k] * inv_cki);
        for (int a = 0; a < 3; a++) {
            const float xk = x[a * n + k];
            const float e1 = xi[a] - xj[a], e2 = xj[a] - xk, e3 = xk - xi[a];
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
    float *e = job->parts + (size_t)thr * job->stride;
    FOR_EACH(i, job->next, n - 2) {
        for (int64_t j = i + 1; j < n - 1; j++) pair_row(job, i, j, e, e + 1, e + 1 + 3 * n);
    }
}

/* x: (n, 3); distances, c6, slope, radii: (n, n), all but slope symmetric. gradient: (n, 3); dcn: (n,). */
int gdft_3body(int64_t n, const float *x, const float *dists, const float *c6, const float *slp,
                    const float *radii, float scl, float rad_scl, float alpha, int nthreads, float *e,
                    float *grad, float *dcn) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("n", n);
    const int64_t stride = (1 + 4 * n + 7) / 8 * 8;
    float *shr = scr(0, n * n + 3 * n);
    float *slp_t = shr + 3 * n;
    for (int64_t i = 0; i < n; i++) {
        for (int a = 0; a < 3; a++) shr[a * n + i] = x[3 * i + a];
        for (int64_t k = 0; k < n; k++) slp_t[i * n + k] = slp[k * n + i];
    }
    job_t job = {n,    shr, slp_t, dists,    c6,    slp, radii, scl, rad_scl,
               alpha, dscr_zero(1, nthreads * stride), stride, 0};
    parallel_run(nthreads, wrk, &job);
    *e = 0.0f;
    memset(grad, 0, (size_t)(3 * n) * sizeof(float));
    memset(dcn, 0, (size_t)n * sizeof(float));
    for (int t = 0; t < nthreads; t++) {
        const float *part = job.parts + (size_t)t * stride;
        *e += part[0];
        for (int64_t i = 0; i < n; i++) {
            for (int a = 0; a < 3; a++) grad[3 * i + a] += part[1 + a * n + i];
            dcn[i] += part[1 + 3 * n + i];
        }
    }
    return 0;
}
