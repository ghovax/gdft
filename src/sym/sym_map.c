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

int gdft_chem_iaxes(int64_t natom, const double *xyz, const double *masses, const gdft_blas *blas,
    double *ctr_out, double *evals_out, double *axes_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !xyz || !blas || !ctr_out || !evals_out || !axes_out)
        return -1;
    double cx = 0.0, cy = 0.0, cz = 0.0, total_mass = 0.0;
    for (int64_t i = 0; i < natom; i++) {
        const double w = masses ? (double)masses[i] : 1.0;
        total_mass += w;
        cx += w * (double)xyz[i * 3 + 0];
        cy += w * (double)xyz[i * 3 + 1];
        cz += w * (double)xyz[i * 3 + 2];
    }
    if (total_mass <= 0.0)
        return -1;
    cx /= total_mass;
    cy /= total_mass;
    cz /= total_mass;
    ctr_out[0] = (double)cx;
    ctr_out[1] = (double)cy;
    ctr_out[2] = (double)cz;

    double tensor[9] = { 0.0 };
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
    double evals[3] = { 0.0 };
    const int info = gdft_eigh(blas, 3, tensor, evals);
    if (info != 0)
        return info;
    for (int k = 0; k < 3; k++)
        evals_out[k] = (double)evals[k];
    for (int k = 0; k < 9; k++)
        axes_out[k] = (double)tensor[k];
    return 0;
}

static void add_axis(const double *vec, double len, double deg_len, int64_t max_axes,
    double *axes_out, int64_t *naxes) {
    if (len <= deg_len || *naxes >= max_axes)
        return;
    const double inv = 1.0 / len;
    const double ux = vec[0] * inv, uy = vec[1] * inv, uz = vec[2] * inv;
    const double limit = 1.0 - deg_len;
    for (int64_t k = 0; k < *naxes; k++) {
        const double *kept = axes_out + k * 3;
        const double d = fabs(ux * kept[0] + uy * kept[1] + uz * kept[2]);
        if (d > limit)
            return;
    }
    double *dst = axes_out + (*naxes) * 3;
    dst[0] = ux;
    dst[1] = uy;
    dst[2] = uz;
    (*naxes)++;
}

int gdft_chem_caxes(int64_t natom, const double *xyz, const gdft_blas *blas, double deg_len,
    int64_t max_axes, double *axes_out, int64_t *naxes_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !xyz || !axes_out || !naxes_out)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *radial = gdft_take((size_t)(natom * 3) * sizeof(double));
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int64_t i = 0; i < natom; i++) {
        cx += xyz[i * 3 + 0];
        cy += xyz[i * 3 + 1];
        cz += xyz[i * 3 + 2];
    }
    const double inv_n = 1.0 / (double)natom;
    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;

    int64_t nrad = 0;
    int64_t naxes = 0;
    for (int64_t i = 0; i < natom; i++) {
        const double vx = xyz[i * 3 + 0] - cx;
        const double vy = xyz[i * 3 + 1] - cy;
        const double vz = xyz[i * 3 + 2] - cz;
        const double len = sqrt(vx * vx + vy * vy + vz * vz);
        if (len > deg_len) {
            double *r = radial + nrad * 3;
            r[0] = vx;
            r[1] = vy;
            r[2] = vz;
            nrad++;
            add_axis(r, len, deg_len, max_axes, axes_out, &naxes);
        }
    }
    for (int64_t i = 0; i < nrad; i++) {
        for (int64_t j = i + 1; j < nrad; j++) {
            double c[3];
            vec_cross3(radial + i * 3, radial + j * 3, c);
            const double len = sqrt(vec_dot3(c, c));
            add_axis(c, len, deg_len, max_axes, axes_out, &naxes);
        }
    }
    if (blas) {
        double ctr[3], evals[3], inert_axes[9];
        if (gdft_chem_iaxes(natom, xyz, NULL, blas, ctr, evals, inert_axes) == 0) {
            for (int k = 0; k < 3; k++) {
                const double *ax = inert_axes + k * 3;
                const double len = sqrt(vec_dot3(ax, ax));
                add_axis(ax, len, deg_len, max_axes, axes_out, &naxes);
            }
        }
    }
    *naxes_out = naxes;
    gdft_arena_free(mark);
    return 0;
}

static inline uint64_t sym_cell_hash(int64_t ix, int64_t iy, int64_t iz, int64_t mask) {
    return ((uint64_t)ix * 73856093ULL ^ (uint64_t)iy * 19349663ULL ^ (uint64_t)iz * 83492791ULL) & (uint64_t)mask;
}

int gdft_chem_mop(int64_t natom, const double *xyz, const int64_t *nums, const double *rot,
    double tol, int64_t *perm_out, double *rmsd_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || !xyz || !nums || !rot || !perm_out)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    uint8_t *used = gdft_take_zeros((size_t)natom);
    const double tol2 = tol * tol;
    double sum_d2 = 0.0;
    if (natom >= 64) {
        const double cw = tol > 0.25 ? tol : 0.25;
        const double inv_cw = 1.0 / cw;
        int64_t nbuck = 128;
        while (nbuck < 2 * natom && nbuck < (1LL << 26))
            nbuck <<= 1;
        const int64_t mask = nbuck - 1;
        int64_t *head = gdft_take((size_t)nbuck * sizeof(int64_t));
        int64_t *next = gdft_take((size_t)natom * sizeof(int64_t));
        int64_t *cx = gdft_take((size_t)natom * sizeof(int64_t));
        int64_t *cy = gdft_take((size_t)natom * sizeof(int64_t));
        int64_t *cz = gdft_take((size_t)natom * sizeof(int64_t));
        if (!head || !next || !cx || !cy || !cz) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t b = 0; b < nbuck; b++)
            head[b] = -1;
        for (int64_t j = 0; j < natom; j++) {
            const int64_t gx = (int64_t)floor(xyz[j * 3 + 0] * inv_cw);
            const int64_t gy = (int64_t)floor(xyz[j * 3 + 1] * inv_cw);
            const int64_t gz = (int64_t)floor(xyz[j * 3 + 2] * inv_cw);
            cx[j] = gx;
            cy[j] = gy;
            cz[j] = gz;
            const uint64_t h = sym_cell_hash(gx, gy, gz, mask);
            next[j] = head[h];
            head[h] = j;
        }
        for (int64_t i = 0; i < natom; i++) {
            const double x = xyz[i * 3 + 0], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
            const double mx = rot[0] * x + rot[1] * y + rot[2] * z;
            const double my = rot[3] * x + rot[4] * y + rot[5] * z;
            const double mz = rot[6] * x + rot[7] * y + rot[8] * z;
            const int64_t zi = nums[i];
            const int64_t gx = (int64_t)floor(mx * inv_cw);
            const int64_t gy = (int64_t)floor(my * inv_cw);
            const int64_t gz = (int64_t)floor(mz * inv_cw);
            int64_t best = -1;
            double best_d2 = DBL_MAX;
            for (int64_t dx = -1; dx <= 1; dx++) {
                const int64_t nx = gx + dx;
                for (int64_t dy = -1; dy <= 1; dy++) {
                    const int64_t ny = gy + dy;
                    for (int64_t dz = -1; dz <= 1; dz++) {
                        const int64_t nz = gz + dz;
                        const uint64_t h = sym_cell_hash(nx, ny, nz, mask);
                        for (int64_t j = head[h]; j >= 0; j = next[j]) {
                            if (nums[j] != zi || cx[j] != nx || cy[j] != ny || cz[j] != nz)
                                continue;
                            const double rx = xyz[j * 3 + 0] - mx;
                            const double ry = xyz[j * 3 + 1] - my;
                            const double rz = xyz[j * 3 + 2] - mz;
                            const double d2 = rx * rx + ry * ry + rz * rz;
                            if (d2 < best_d2) {
                                best_d2 = d2;
                                best = j;
                            }
                        }
                    }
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
    } else {
        for (int64_t i = 0; i < natom; i++) {
            const double x = xyz[i * 3 + 0], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
            const double mx = rot[0] * x + rot[1] * y + rot[2] * z;
            const double my = rot[3] * x + rot[4] * y + rot[5] * z;
            const double mz = rot[6] * x + rot[7] * y + rot[8] * z;
            const int64_t zi = nums[i];
            int64_t best = -1;
            double best_d2 = DBL_MAX;
            for (int64_t j = 0; j < natom; j++) {
                if (nums[j] != zi)
                    continue;
                const double dx = xyz[j * 3 + 0] - mx;
                const double dy = xyz[j * 3 + 1] - my;
                const double dz = xyz[j * 3 + 2] - mz;
                const double d2 = dx * dx + dy * dy + dz * dz;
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
    }
    if (rmsd_out)
        *rmsd_out = sqrt((double)(sum_d2 / (double)natom));
    gdft_arena_free(mark);
    return 1;
}

int gdft_chem_xform(int64_t natom, const double *xyz, const double *rot, const double *sh,
    double *out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom < 0 || !xyz || !rot || !out)
        return -1;
    const double sx = sh ? sh[0] : 0.0;
    const double sy = sh ? sh[1] : 0.0;
    const double sz = sh ? sh[2] : 0.0;
    for (int64_t i = 0; i < natom; i++) {
        const double x = xyz[i * 3 + 0], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
        out[i * 3 + 0] = rot[0] * x + rot[1] * y + rot[2] * z + sx;
        out[i * 3 + 1] = rot[3] * x + rot[4] * y + rot[5] * z + sy;
        out[i * 3 + 2] = rot[6] * x + rot[7] * y + rot[8] * z + sz;
    }
    return 0;
}

int gdft_chem_dmap(int64_t natom, int64_t nops, const int64_t *perms, const double *rots,
    int64_t *rep_out, int64_t *nrep_out, int64_t *slot_out, double *sign_out,
    int64_t *op_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || nops <= 0 || !perms || !rots || !rep_out || !nrep_out || !slot_out || !sign_out || !op_out)
        return -1;
    const int64_t cnt = 3 * natom;
    const int64_t nimg = nops * cnt;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *img_op = gdft_take((size_t)nimg * sizeof(int64_t));
    int64_t *img_src = gdft_take((size_t)nimg * sizeof(int64_t));
    int64_t *img_tgt = gdft_take((size_t)nimg * sizeof(int64_t));
    double *img_fac = gdft_take((size_t)nimg * sizeof(double));
    int64_t *labels = gdft_take((size_t)cnt * sizeof(int64_t));
    int64_t *label_to_slot = gdft_take((size_t)cnt * sizeof(int64_t));
    uint8_t *chosen = gdft_take_zeros((size_t)cnt);

    int64_t idx = 0;
    for (int64_t op = 0; op < nops; op++) {
        const int64_t *perm = perms + op * natom;
        const double *rot = rots + op * 9;
        for (int64_t atom = 0; atom < natom; atom++) {
            for (int comp = 0; comp < 3; comp++) {
                int best_r = 0;
                double best_abs = fabs(rot[0 * 3 + comp]);
                for (int r = 1; r < 3; r++) {
                    const double av = fabs(rot[r * 3 + comp]);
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

    for (int64_t i = 0; i < cnt; i++)
        labels[i] = i;
    int merged = 1;
    while (merged) {
        merged = 0;
        for (int64_t k = 0; k < nimg; k++) {
            const int64_t lt = labels[img_tgt[k]], ls = labels[img_src[k]];
            if (lt != ls) {
                const int64_t high = lt > ls ? lt : ls;
                const int64_t low = lt < ls ? lt : ls;
                for (int64_t i = 0; i < cnt; i++) {
                    if (labels[i] == high)
                        labels[i] = low;
                }
                merged = 1;
            }
        }
    }

    int64_t nrep = 0;
    for (int64_t i = 0; i < cnt; i++)
        label_to_slot[i] = -1;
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
        sign_out[i] = 1.0;
        op_out[i] = 0;
    }
    for (int64_t k = 0; k < nimg; k++) {
        const int64_t tgt = img_tgt[k];
        if (chosen[tgt] || img_src[k] != rep_out[slot_out[tgt]])
            continue;
        sign_out[tgt] = img_fac[k];
        op_out[tgt] = img_op[k];
        chosen[tgt] = 1;
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_chem_pmap(int64_t natom, int64_t nops, const int64_t *perms, const double *rots,
    int64_t *label_out, double *sign_out, int64_t *rep_out, int64_t *nrep_out) {
    GDFT_SPAN_FN("chem");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 0 || nops <= 0 || !perms || !rots || !label_out || !sign_out || !rep_out || !nrep_out)
        return -1;
    const int64_t cnt = 3 * natom;
    const int64_t npair = (cnt * (cnt + 1)) / 2;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *images = gdft_take((size_t)(nops * cnt) * sizeof(int64_t));
    double *facs = gdft_take((size_t)(nops * cnt) * sizeof(double));
    int64_t *rows = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *cols = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *pos = gdft_take((size_t)(cnt * cnt) * sizeof(int64_t));
    int64_t *queue = gdft_take((size_t)npair * sizeof(int64_t));

    for (int64_t op = 0; op < nops; op++) {
        const int64_t *perm = perms + op * natom;
        const double *rot = rots + op * 9;
        int64_t *img = images + op * cnt;
        double *fac = facs + op * cnt;
        for (int64_t atom = 0; atom < natom; atom++) {
            for (int comp = 0; comp < 3; comp++) {
                int best_r = 0;
                double best_abs = fabs(rot[0 * 3 + comp]);
                for (int r = 1; r < 3; r++) {
                    const double av = fabs(rot[r * 3 + comp]);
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

    for (int64_t k = 0; k < cnt * cnt; k++)
        pos[k] = -1;
    int64_t p = 0;
    for (int64_t r = 0; r < cnt; r++) {
        for (int64_t c = r; c < cnt; c++) {
            rows[p] = r;
            cols[p] = c;
            pos[r * cnt + c] = p;
            label_out[p] = -1;
            sign_out[p] = 0.0;
            p++;
        }
    }

    int64_t nrep = 0;
    for (int64_t start = 0; start < npair; start++) {
        if (label_out[start] >= 0)
            continue;
        const int64_t orbit = nrep;
        label_out[start] = orbit;
        sign_out[start] = 1.0;
        rep_out[orbit] = start;
        nrep++;
        int64_t qlen = 0;
        queue[qlen++] = start;
        while (qlen > 0) {
            const int64_t cur = queue[--qlen];
            const int64_t r0 = rows[cur], c0 = cols[cur];
            const double cur_sign = sign_out[cur];
            for (int64_t op = 0; op < nops; op++) {
                const int64_t *img = images + op * cnt;
                const double *fac = facs + op * cnt;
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

int gdft_chem_pred(int64_t cnt, int64_t nrep, const int64_t *label, const double *sign, const double *mat,
    double *unique_out) {
    GDFT_SPAN_FN("chem");
    if (cnt <= 0 || nrep <= 0 || !label || !sign || !mat || !unique_out)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    int64_t *cnts = gdft_take_zeros((size_t)nrep * sizeof(int64_t));
    memset(unique_out, 0, (size_t)nrep * sizeof(double));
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
        if (cnts[k] > 0)
            unique_out[k] /= (double)cnts[k];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_chem_pexp(int64_t cnt, const int64_t *label, const double *sign, const double *unique,
    double *mat_out) {
    GDFT_SPAN_FN("chem");
    if (cnt <= 0 || !label || !sign || !unique || !mat_out)
        return -1;
    int64_t p = 0;
    for (int64_t r = 0; r < cnt; r++) {
        for (int64_t c = r; c < cnt; c++) {
            const double val = unique[label[p]] * sign[p];
            mat_out[r * cnt + c] = val;
            mat_out[c * cnt + r] = val;
            p++;
        }
    }
    return 0;
}
