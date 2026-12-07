/* The point group of a geometry: candidate directions, the operations that map it onto itself, their closure and
 * idealization, the conventional frame and the character table. */
#include "sym.h"
#include <stdlib.h>

enum { MAX_ORDER = 12, LINEAR_ORDER = 8 };

static void rotation(const double *axis, double angle, double *R) {
    const double n = snorm(axis), x = axis[0] / n, y = axis[1] / n, z = axis[2] / n;
    const double k[9] = {0, -z, y, z, 0, -x, -y, x, 0};
    double kk[9];
    mul33(k, k, kk);
    const double s = sin(angle), c = 1 - cos(angle);
    for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0) + s * k[i] + c * kk[i];
}
static void reflection(const double *normal, double *R) {
    const double n = snorm(normal), v[3] = {normal[0] / n, normal[1] / n, normal[2] / n};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[3 * i + j] = (i == j) - 2 * v[i] * v[j];
}
typedef struct {
    double lo[3], cw[3];
    int nc[3];
    int *head, *next;
} pg_cells;

static void pg_cells_build(const double *x, int n, double cell_w, pg_cells *c) {
    double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 };
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < 3; k++) {
            const double v = x[3 * i + k];
            if (v < lo[k]) lo[k] = v;
            if (v > hi[k]) hi[k] = v;
        }
    }
    const double base_w = cell_w > 1e-3 ? cell_w : 1e-3;
    for (int k = 0; k < 3; k++) {
        const double span = hi[k] - lo[k] + 1e-6;
        double w = base_w;
        int m = (int)ceil(span / w);
        if (m < 1) m = 1;
        if (m > 64) {
            m = 64;
            w = span / 64.0;
        }
        c->lo[k] = lo[k];
        c->cw[k] = w;
        c->nc[k] = m;
    }
    const int ncell = c->nc[0] * c->nc[1] * c->nc[2];
    c->head = pg_tmalloc((size_t)ncell * sizeof(int));
    c->next = pg_tmalloc((size_t)n * sizeof(int));
    for (int i = 0; i < ncell; i++) c->head[i] = -1;
    for (int i = 0; i < n; i++) {
        int ix = (int)floor((x[3 * i + 0] - c->lo[0]) / c->cw[0]);
        int iy = (int)floor((x[3 * i + 1] - c->lo[1]) / c->cw[1]);
        int iz = (int)floor((x[3 * i + 2] - c->lo[2]) / c->cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= c->nc[0]) ix = c->nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= c->nc[1]) iy = c->nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= c->nc[2]) iz = c->nc[2] - 1;
        const int cid = (ix * c->nc[1] + iy) * c->nc[2] + iz;
        c->next[i] = c->head[cid];
        c->head[cid] = i;
    }
}

/* atom each atom moves to, or 0 when the operation does not map the molecule onto itself */
static int permutation(const double *M, const int64_t *z, const double *x, int n, double tol,
    const pg_cells *cells, int *target, char *used) {
    const double tol2 = tol * tol;
    memset(used, 0, (size_t)n);
    for (int i = 0; i < n; i++) {
        const double *r = x + 3 * i;
        const double m[3] = {sdot(M, r), sdot(M + 3, r), sdot(M + 6, r)};
        double best = INFINITY;
        int at = -1;
        int ix = (int)floor((m[0] - cells->lo[0]) / cells->cw[0]);
        int iy = (int)floor((m[1] - cells->lo[1]) / cells->cw[1]);
        int iz = (int)floor((m[2] - cells->lo[2]) / cells->cw[2]);
        if (ix < -1 || ix > cells->nc[0] || iy < -1 || iy > cells->nc[1] || iz < -1 || iz > cells->nc[2])
            return 0;
        for (int dx = -1; dx <= 1; dx++) {
            const int jx = ix + dx;
            if (jx < 0 || jx >= cells->nc[0]) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int jy = iy + dy;
                if (jy < 0 || jy >= cells->nc[1]) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int jz = iz + dz;
                    if (jz < 0 || jz >= cells->nc[2]) continue;
                    for (int j = cells->head[(jx * cells->nc[1] + jy) * cells->nc[2] + jz]; j >= 0; j = cells->next[j]) {
                        if (z[j] != z[i]) continue;
                        const double rx = m[0] - x[3 * j], ry = m[1] - x[3 * j + 1], rz = m[2] - x[3 * j + 2];
                        const double d = rx * rx + ry * ry + rz * rz;
                        if (d < best) { best = d; at = j; }
                    }
                }
            }
        }
        if (at < 0 || best > tol2 || used[at]) return 0;
        used[at] = 1;
        target[i] = at;
    }
    return 1;
}
static int differs(const double *a, const double *b, double tol) {
    for (int i = 0; i < 9; i++) if (fabs(a[i] - b[i]) > tol) return 1;
    return 0;
}
/* keeps the first of every group of matrices equal within the tolerance; returns how many */
static int distinct(double *m, int n, double tol) {
    int kept = 0;
    for (int i = 0; i < n; i++) {
        int k = 0;
        while (k < kept && differs(m + 9 * k, m + 9 * i, tol)) k++;
        if (k == kept) { if (kept != i) memmove(m + 9 * kept, m + 9 * i, 9 * sizeof(double)); kept++; }
    }
    return kept;
}
typedef struct { double *v; int n, cap; } vecs;
static void add3(vecs *s, const double *v) {
    if (s->n == s->cap) { s->cap = s->cap * 2 + 64; s->v = pg_trealloc(s->v, (size_t)s->cap * 3 * sizeof(double)); }
    memcpy(s->v + 3 * s->n++, v, 3 * sizeof(double));
}
typedef struct {
    int64_t z;
    double r;
    int idx;
} pg_shell_key;

static int pg_cmp_shell_key(const void *a, const void *b) {
    const pg_shell_key *ka = (const pg_shell_key *)a;
    const pg_shell_key *kb = (const pg_shell_key *)b;
    if (ka->z != kb->z)
        return (ka->z > kb->z) - (ka->z < kb->z);
    if (ka->r != kb->r)
        return (ka->r > kb->r) - (ka->r < kb->r);
    return (ka->idx > kb->idx) - (ka->idx < kb->idx);
}

/* directions that may carry a rotation axis or mirror normal, from the shape of the inertia tensor */
static vecs directions(const int64_t *z, const double *x, int n, const double *moments, const double *axes, int linear) {
    vecs out = {0};
    double col[3][3];
    for (int k = 0; k < 3; k++) for (int i = 0; i < 3; i++) col[k][i] = axes[3 * i + k];
    double scale = moments[2] > 1e-9 ? moments[2] : 1e-9;
    if (linear) {
        add3(&out, col[0]);
        for (int m = 0; m < LINEAR_ORDER; m++) {
            double R[9], v[3];
            rotation(col[0], M_PI * m / LINEAR_ORDER, R);
            for (int i = 0; i < 3; i++) v[i] = sdot(R + 3 * i, col[1]);
            add3(&out, v);
        }
        return out;
    }
    const int s01 = fabs(moments[0] - moments[1]) < 1e-3 * scale, s12 = fabs(moments[1] - moments[2]) < 1e-3 * scale;
    if (!s01 && !s12) {
        for (int k = 0; k < 3; k++) add3(&out, col[k]);
        return out;
    }
    /* Generate candidate midpoints/diffs from the smallest non-zero radial shell with >= 2 same-element atoms */
    pg_shell_key *keys = pg_tmalloc((size_t)n * sizeof(pg_shell_key));
    int nkey = 0;
    for (int i = 0; i < n; i++) {
        const double r = snorm(x + 3 * i);
        if (r > 1e-4) {
            keys[nkey].z = z[i];
            keys[nkey].r = r;
            keys[nkey].idx = i;
            nkey++;
        }
    }
    if (nkey > 1)
        qsort(keys, (size_t)nkey, sizeof(pg_shell_key), pg_cmp_shell_key);
    int best_start = 0, nshell = 0, best_cnt = n + 1;
    int pos = 0;
    while (pos < nkey) {
        int end = pos + 1;
        while (end < nkey && keys[end].z == keys[pos].z && keys[end].r - keys[pos].r <= 1e-2)
            end++;
        const int cnt = end - pos;
        if (cnt >= 2 && cnt < best_cnt) {
            best_cnt = cnt;
            best_start = pos;
            nshell = cnt;
        }
        pos = end;
    }
    vecs mid = {0}, diff = {0};
    if (nshell >= 2) {
        for (int ii = 0; ii < nshell; ii++) {
            const int i = keys[best_start + ii].idx;
            for (int jj = ii + 1; jj < nshell; jj++) {
                const int j = keys[best_start + jj].idx;
                double m[3], d[3];
                for (int k = 0; k < 3; k++) { m[k] = (x[3 * i + k] + x[3 * j + k]) / 2; d[k] = x[3 * i + k] - x[3 * j + k]; }
                add3(&mid, m);
                add3(&diff, d);
            }
        }
    }
    if (s01 != s12) {
        const double *unique = s01 ? col[2] : col[0];
        vecs flat = {0};
#define PROJECT(src, count)                                                                   \
    for (int i = 0; i < (count); i++) {                                                       \
        const double *v = (src) + 3 * i, d = sdot(v, unique);                                 \
        const double p[3] = {v[0] - d * unique[0], v[1] - d * unique[1], v[2] - d * unique[2]}; \
        add3(&flat, p);                                                                       \
    }
        PROJECT(x, n)
        PROJECT(mid.v, mid.n)
        PROJECT(diff.v, diff.n)
        flat.n = pg_sym_units(flat.v, flat.n, flat.v);
        const int nf = flat.n;
        for (int i = 0; i < nf; i++) {
            double c[3], d[3] = {flat.v[3 * i], flat.v[3 * i + 1], flat.v[3 * i + 2]};
            scross(unique, d, c);
            add3(&flat, c);
        }
        flat.n = pg_sym_units(flat.v, flat.n, flat.v);
        add3(&out, unique);
        for (int i = 0; i < flat.n; i++) add3(&out, flat.v + 3 * i);
        return out;
    }
    vecs found = {0}, half = {0};
    for (int k = 0; k < 3; k++) add3(&found, col[k]);
    for (int i = 0; i < n; i++) { add3(&found, x + 3 * i); add3(&half, x + 3 * i); }
    for (int i = 0; i < mid.n; i++) { add3(&found, mid.v + 3 * i); add3(&half, mid.v + 3 * i); }
    for (int i = 0; i < diff.n; i++) add3(&found, diff.v + 3 * i);
    found.n = pg_sym_units(found.v, found.n, found.v);
    half.n = pg_sym_units(half.v, half.n, half.v);
    for (int i = 0; i < half.n; i++)
        for (int j = i + 1; j < half.n; j++) {
            double c[3];
            scross(half.v + 3 * i, half.v + 3 * j, c);
            add3(&found, c);
        }
    found.n = pg_sym_units(found.v, found.n, found.v);
    return found;
}
/* operations closed under multiplication; returns their number or -1 */
static int closure(double *ops, int n, const int64_t *z, const double *x, int natom, double tol, const pg_cells *cells, int *perm, char *used) {
    enum { CAP = 120 * 121 + 200 };
    double *all = pg_tmalloc(CAP * 9 * sizeof(double)), *fresh = pg_tmalloc(CAP * 9 * sizeof(double));
    if (n > 120) return -1;
    memcpy(all, ops, (size_t)n * 9 * sizeof(double));
    while (n <= 120) {
        int nf = 0;
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++) {
                double p[9];
                mul33(all + 9 * a, all + 9 * b, p);
                int k = 0;
                while (k < n && differs(p, all + 9 * k, 1e-2)) k++;
                if (k < n) continue;
                k = 0;
                while (k < nf && differs(fresh + 9 * k, p, 1e-2)) k++;
                if (k == nf && nf < CAP) memcpy(fresh + 9 * nf++, p, sizeof(p));
            }
        if (!nf) break;
        if (n + nf > 120) return -1;
        memcpy(all + 9 * n, fresh, (size_t)nf * 9 * sizeof(double));
        n += nf;
    }
    int m = 0;
    for (int i = 0; i < n; i++)
        if (permutation(all + 9 * i, z, x, natom, 4 * tol, cells, perm + (size_t)m * natom, used)) memcpy(ops + 9 * m++, all + 9 * i, 9 * sizeof(double));
    return m;
}
/* operations made exact for the symmetrized geometry */
static void idealize(double *ops, int n, const int *perm, const double *x, int natom) {
    double *average = pg_tmalloc((size_t)natom * 3 * sizeof(double));
    for (int round = 0; round < 6; round++) {
        memset(average, 0, (size_t)natom * 3 * sizeof(double));
        for (int g = 0; g < n; g++) {
            const double *M = ops + 9 * g;
            const int *t = perm + (size_t)g * natom;
            for (int i = 0; i < natom; i++) {
                const double *r = x + 3 * t[i];
                for (int k = 0; k < 3; k++) average[3 * i + k] += (r[0] * M[k] + r[1] * M[3 + k] + r[2] * M[6 + k]) / n;
            }
        }
        for (int g = 0; g < n; g++) {
            double *M = ops + 9 * g, c[9] = {0}, u[9], s[3], vt[9], uv[9], rt[9];
            const int *t = perm + (size_t)g * natom;
            for (int i = 0; i < natom; i++)
                for (int p = 0; p < 3; p++)
                    for (int q = 0; q < 3; q++) c[3 * p + q] += average[3 * i + p] * average[3 * t[i] + q];
            pg_svd(3, 3, c, u, s, vt);
            /* complete a basis when the geometry is flat or linear */
            for (int k = 1; k < 3; k++) {
                if (s[k] > 1e-10 * (s[0] > 0 ? s[0] : 1)) continue;
                double a[3] = {u[0], u[3], u[6]}, b[3] = {u[1], u[4], u[7]}, e[3];
                if (k == 2) {
                    scross(a, b, e);
                    for (int i = 0; i < 3; i++) u[3 * i + 2] = e[i];
                    scross(vt, vt + 3, e);
                    memcpy(vt + 6, e, sizeof(e));
                }
            }
            mul33(u, vt, uv);
            const double sign = (det33(M) > 0 ? 1 : -1) * (det33(uv) > 0 ? 1 : -1);
            for (int i = 0; i < 3; i++) u[3 * i + 2] *= sign;
            mul33(u, vt, rt);
            tr33(rt, M);
        }
    }
}
static int on_line(const double *x, int n, const double *d, double tol) {
    int count = 0;
    for (int i = 0; i < n; i++) {
        const double p = sdot(x + 3 * i, d);
        const double v[3] = {x[3 * i] - p * d[0], x[3 * i + 1] - p * d[1], x[3 * i + 2] - p * d[2]};
        count += snorm(v) < tol;
    }
    return count;
}
/* rows x, y, z of the conventional frame */
static void frame_of(const double *x, int natom, const double *ops, int nops, const double *normal, const double *axes,
                     double tol, double *frame) {
    sdesc d[SYM_MAXOPS];
    double principal[3 * SYM_MAXOPS], mirrors[3 * SYM_MAXOPS], lines[3 * SYM_MAXOPS], zdir[3], xdir[3];
    int np = 0, nm = 0, n = 0, nrot = 0;
    for (int i = 0; i < nops; i++) {
        d[i] = pg_sym_desc(ops + 9 * i);
        if (d[i].rotation && d[i].has_axis) {
            nrot++;
            if (order_of(d[i].angle) > n) n = order_of(d[i].angle);
        }
        if (!d[i].rotation && d[i].has_axis && d[i].angle < 1e-6) memcpy(mirrors + 3 * nm++, d[i].axis, 3 * sizeof(double));
    }
    if (nrot) {
        for (int i = 0; i < nops; i++)
            if (d[i].rotation && d[i].has_axis && order_of(d[i].angle) == n) memcpy(principal + 3 * np++, d[i].axis, 3 * sizeof(double));
        np = pg_sym_units(principal, np, principal);
        if (normal && np > 1) {
            int k = 0;
            double keep[3 * SYM_MAXOPS];
            for (int i = 0; i < np; i++)
                if (fabs(sdot(principal + 3 * i, normal)) < 1 - 1e-3) memcpy(keep + 3 * k++, principal + 3 * i, 3 * sizeof(double));
            if (k) { memcpy(principal, keep, (size_t)k * 3 * sizeof(double)); np = k; }
        }
        int best = 0, bc = -1;
        for (int i = 0; i < np; i++) {
            const int c = on_line(x, natom, principal + 3 * i, tol);
            if (c > bc) { bc = c; best = i; }
        }
        memcpy(zdir, principal + 3 * best, sizeof(zdir));
    } else if (nm) memcpy(zdir, mirrors, sizeof(zdir));
    else for (int i = 0; i < 3; i++) zdir[i] = axes[3 * i];
    int nl = 0;
    for (int i = 0; i < nops; i++)
        if (d[i].rotation && d[i].has_axis && order_of(d[i].angle) == 2 && fabs(sdot(d[i].axis, zdir)) < 1e-3)
            memcpy(lines + 3 * nl++, d[i].axis, 3 * sizeof(double));
    nl = pg_sym_units(lines, nl, lines);
    if (!nl) {
        for (int i = 0; i < nm; i++)
            if (fabs(sdot(mirrors + 3 * i, zdir)) < 1e-3) scross(zdir, mirrors + 3 * i, lines + 3 * nl++);
        nl = pg_sym_units(lines, nl, lines);
    }
    if (nl) {
        const int planar = normal && fabs(sdot(normal, zdir)) < 1e-3;
        int best = 0, bf = -1, bc = -1;
        for (int i = 0; i < nl; i++) {
            const int f = planar && fabs(sdot(lines + 3 * i, normal)) > 1 - 1e-3, c = on_line(x, natom, lines + 3 * i, tol);
            if (f > bf || (f == bf && c > bc)) { bf = f; bc = c; best = i; }
        }
        memcpy(xdir, lines + 3 * best, sizeof(xdir));
    } else {
        const double e[3] = {fabs(zdir[0]) < 0.9 ? 1 : 0, fabs(zdir[0]) < 0.9 ? 0 : 1, 0};
        scross(zdir, e, xdir);
    }
    const double p = sdot(xdir, zdir);
    for (int i = 0; i < 3; i++) xdir[i] -= p * zdir[i];
    const double len = snorm(xdir);
    for (int i = 0; i < 3; i++) xdir[i] /= len;
    memcpy(frame, xdir, sizeof(xdir));
    scross(zdir, xdir, frame + 3);
    memcpy(frame + 6, zdir, sizeof(zdir));
}
pg_group *pg_point_group(pg_arena *a, const int64_t *numbers, const double *xyz, int natom, double tolerance) {
    if (natom < 1) return NULL;
    if (tolerance <= 0) tolerance = 0.02;
    pg_group *g = pg_alloc(a, sizeof(*g));
    g->natom = natom;
    if (natom == 1) {
        double *op = pg_alloc(a, 9 * sizeof(double)), *one = pg_alloc(a, sizeof(double));
        op[0] = op[4] = op[8] = 1;
        one[0] = 1;
        g->name = "K_{h}";
        g->order = 1;
        g->operations = op;
        g->permutations = pg_alloc(a, sizeof(int));
        g->frame[0] = g->frame[4] = g->frame[8] = 1;
        g->irreps = pg_alloc(a, sizeof(pg_irrep));
        g->irreps[0] = (pg_irrep){"A", 1, one, NULL};
        g->nirrep = 1;
        return g;
    }
    const size_t mark = pg_mark(pg_tmp());
    double *x = pg_tmalloc((size_t)natom * 3 * sizeof(double)), com[3] = {0}, total = 0;
    for (int i = 0; i < natom; i++) {
        total += (double)numbers[i];
        for (int k = 0; k < 3; k++) com[k] += (double)numbers[i] * xyz[3 * i + k];
    }
    for (int i = 0; i < natom; i++) for (int k = 0; k < 3; k++) x[3 * i + k] = xyz[3 * i + k] - com[k] / total;
    double tensor[9] = {0}, moments[3], axes[9];
    for (int i = 0; i < natom; i++) {
        const double *r = x + 3 * i, r2 = sdot(r, r), w = (double)numbers[i];
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) tensor[3 * p + q] += w * (r2 * (p == q) - r[p] * r[q]);
    }
    pg_eigh(3, tensor, moments, axes);
    const int linear = moments[0] < 1e-6 * (moments[2] > 1e-9 ? moments[2] : 1e-9);
    double *found = NULL;
    pg_cells cells;
    pg_cells_build(x, natom, fmax(4.0 * tolerance, 1e-3), &cells);
    int *perm = pg_tmalloc((size_t)natom * sizeof(int));
    char *used = pg_tmalloc((size_t)natom);
    int nfound = 0, fcap = 0, nseen = 0, scap = 0;
    double *seen = NULL; /* candidates tried, distinct within 1e-6 */
#define TRY(matrix)                                                                                       \
    do {                                                                                                  \
        const double *m_ = (matrix);                                                                      \
        int k_ = 0;                                                                                       \
        while (k_ < nseen && differs(seen + 9 * k_, m_, 1e-6)) k_++;                                      \
        if (k_ == nseen) {                                                                                \
            if (nseen == scap) { scap = scap * 2 + 256; seen = pg_trealloc(seen, (size_t)scap * 72); }    \
            memcpy(seen + 9 * nseen++, m_, 72);                                                           \
            if (permutation(m_, numbers, x, natom, tolerance, &cells, perm, used)) {                              \
                if (nfound == fcap) { fcap = fcap * 2 + 64; found = pg_trealloc(found, (size_t)fcap * 72); } \
                memcpy(found + 9 * nfound++, m_, 72);                                                     \
            }                                                                                             \
        }                                                                                                 \
    } while (0)
    {
        const double id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, inv[9] = {-1, 0, 0, 0, -1, 0, 0, 0, -1};
        TRY(id);
        TRY(inv);
    }
    if (linear) {
        vecs dirs = directions(numbers, x, natom, moments, axes, 1);
        for (int index = 0; index < dirs.n; index++) {
            const double *dir = dirs.v + 3 * index;
            const int lo = index == 0 ? LINEAR_ORDER : 2;
            double ref[9], rot[9], imp[9];
            reflection(dir, ref);
            TRY(ref);
            rotation(dir, 2 * M_PI / lo, rot);
            mul33(ref, rot, imp);
            TRY(rot);
            TRY(imp);
        }
    } else {
        double *rad = pg_tmalloc((size_t)natom * sizeof(double));
        for (int i = 0; i < natom; i++) rad[i] = snorm(x + 3 * i);
        int a0 = -1, best0 = natom + 1;
        for (int i = 0; i < natom; i++) {
            if (rad[i] <= tolerance) continue;
            int cnt = 0;
            for (int j = 0; j < natom; j++)
                if (numbers[j] == numbers[i] && fabs(rad[j] - rad[i]) <= 2 * tolerance) cnt++;
            if (cnt < best0) { best0 = cnt; a0 = i; }
        }
        int a1 = -1;
        double best_score = 1e30;
        if (a0 >= 0) {
            for (int j = 0; j < natom; j++) {
                if (j == a0 || rad[j] <= tolerance) continue;
                double c[3];
                scross(x + 3 * a0, x + 3 * j, c);
                const double sin_a = snorm(c) / (rad[a0] * rad[j]);
                if (sin_a < 0.05) continue;
                const double dx = x[3 * j] - x[3 * a0], dy = x[3 * j + 1] - x[3 * a0 + 1], dz = x[3 * j + 2] - x[3 * a0 + 2];
                const double d01 = sqrt(dx * dx + dy * dy + dz * dz);
                /* prefer atoms with small shell and small distance-degree */
                int cnt = 0;
                for (int k = 0; k < natom; k++)
                    if (numbers[k] == numbers[j] && fabs(rad[k] - rad[j]) <= 2 * tolerance) cnt++;
                const double score = (double)cnt * (1.0 + d01);
                if (score < best_score) { best_score = score; a1 = j; }
            }
        }
        if (a0 >= 0 && a1 >= 0) {
            const double *p0 = x + 3 * a0, *p1 = x + 3 * a1;
            const double dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
            const double d01 = sqrt(dx * dx + dy * dy + dz * dz);
            double u0[3] = {p0[0] / rad[a0], p0[1] / rad[a0], p0[2] / rad[a0]}, u2[3], u1[3];
            scross(u0, p1, u2);
            const double nu2 = snorm(u2);
            for (int k = 0; k < 3; k++) u2[k] /= nu2;
            scross(u2, u0, u1);
            const double ut[9] = {u0[0], u0[1], u0[2], u1[0], u1[1], u1[2], u2[0], u2[1], u2[2]};
            for (int b = 0; b < natom && nfound <= 120; b++) {
                if (numbers[b] != numbers[a0] || fabs(rad[b] - rad[a0]) > 2 * tolerance) continue;
                const double *qb = x + 3 * b;
                const double v0[3] = {qb[0] / rad[b], qb[1] / rad[b], qb[2] / rad[b]};
                for (int c = 0; c < natom && nfound <= 120; c++) {
                    if (c == b || numbers[c] != numbers[a1] || fabs(rad[c] - rad[a1]) > 2 * tolerance) continue;
                    const double *qc = x + 3 * c;
                    const double ex = qc[0] - qb[0], ey = qc[1] - qb[1], ez = qc[2] - qb[2];
                    if (fabs(sqrt(ex * ex + ey * ey + ez * ez) - d01) > 2 * tolerance) continue;
                    double v2[3], v1[3];
                    scross(v0, qc, v2);
                    const double nv2 = snorm(v2);
                    if (nv2 < 1e-4 * rad[c]) continue;
                    for (int k = 0; k < 3; k++) v2[k] /= nv2;
                    scross(v2, v0, v1);
                    const double vp[9] = {v0[0], v1[0], v2[0], v0[1], v1[1], v2[1], v0[2], v1[2], v2[2]};
                    const double vm[9] = {v0[0], v1[0], -v2[0], v0[1], v1[1], -v2[1], v0[2], v1[2], -v2[2]};
                    double mp[9], mm[9];
                    mul33(vp, ut, mp);
                    mul33(vm, ut, mm);
                    TRY(mp);
                    TRY(mm);
                }
            }
        }
    }
    nfound = distinct(found, nfound, 1e-2);
    double *ops = pg_tmalloc(121 * 9 * sizeof(double));
    int *perms = pg_tmalloc(121 * (size_t)natom * sizeof(int));
    if (nfound > 120) goto fail;
    memcpy(ops, found, (size_t)nfound * 72);
    int order = closure(ops, nfound, numbers, x, natom, tolerance, &cells, perms, used);
    if (order < 1) goto fail;
    if (!linear) idealize(ops, order, perms, x, natom);
    double normal[3] = {0};
    int planar = 0;
    if (natom > 2) {
        double c[9] = {0}, w[3], v[9];
        for (int i = 0; i < natom; i++)
            for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) c[3 * p + q] += x[3 * i + p] * x[3 * i + q];
        pg_eigh(3, c, w, v);
        for (int k = 0; k < 3; k++) normal[k] = v[3 * k];
        planar = 1;
        for (int i = 0; i < natom; i++) planar &= fabs(sdot(x + 3 * i, normal)) < tolerance;
    }
    frame_of(x, natom, ops, order, planar ? normal : NULL, axes, tolerance, g->frame);
    double *local = pg_tmalloc((size_t)order * 72), ft[9], t[9];
    tr33(g->frame, ft);
    for (int i = 0; i < order; i++) { mul33(g->frame, ops + 9 * i, t); mul33(t, ft, local + 9 * i); }
    g->order = order;
    double *keep_ops = pg_alloc_raw(a, (size_t)order * 72);
    int *keep_perm = pg_alloc_raw(a, (size_t)order * natom * sizeof(int));
    memcpy(keep_ops, ops, (size_t)order * 72);
    memcpy(keep_perm, perms, (size_t)order * natom * sizeof(int));
    g->operations = keep_ops;
    g->permutations = keep_perm;
    g->linear = linear;
    g->planar = planar;
    if (planar) memcpy(g->normal, normal, sizeof(normal));
    g->name = pg_sym_schoenflies(a, local, order, linear);
    const int ni = pg_sym_irreps(a, local, order, &g->irreps);
    if (ni < 0) goto fail;
    g->nirrep = pg_sym_name(a, g->irreps, ni, local, order, linear);
    for (int r = 0; r < g->nirrep; r++) {
        double p[9] = {0};
        for (int i = 0; i < order; i++) for (int k = 0; k < 9; k++) p[k] += g->irreps[r].characters[i] * local[9 * i + k];
        char axes_s[8] = "";
        int len = 0;
        for (int c = 0; c < 3; c++)
            if (sqrt(p[c] * p[c] + p[3 + c] * p[3 + c] + p[6 + c] * p[6 + c]) > 1e-6) {
                if (len) axes_s[len++] = ',';
                axes_s[len++] = "xyz"[c];
            }
        axes_s[len] = 0;
        g->irreps[r].dipole = len ? pg_dup(a, axes_s, (size_t)len) : NULL;
    }
    pg_release(pg_tmp(), mark);
    return g;
fail:
    pg_release(pg_tmp(), mark);
    return NULL;
}
void pg_group_reduce(const pg_group *g, const double *chars, double *out) {
    for (int r = 0; r < g->nirrep; r++) {
        double num = 0, den = 0;
        for (int i = 0; i < g->order; i++) {
            num += g->irreps[r].characters[i] * chars[i];
            den += g->irreps[r].characters[i] * g->irreps[r].characters[i];
        }
        out[r] = num / den;
    }
}
int pg_group_assign(const pg_group *g, const double *chars, int dimension, double tolerance) {
    double counts[SYM_MAXOPS];
    if (tolerance <= 0) tolerance = 0.2;
    pg_group_reduce(g, chars, counts);
    int best = 0;
    for (int r = 1; r < g->nirrep; r++) if (counts[r] > counts[best]) best = r;
    if (!(fabs(counts[best] - 1) < tolerance)) return -1;
    for (int r = 0; r < g->nirrep; r++) if (r != best && !(fabs(counts[r]) < tolerance)) return -1;
    return g->irreps[best].dimension == dimension ? best : -1;
}
const char *pg_orbital_label(pg_arena *a, const char *label) {
    static const char *const upper[] = {"\\Sigma", "\\Pi", "\\Delta", "\\Phi", "\\Gamma"};
    static const char *const lower[] = {"\\sigma", "\\pi", "\\delta", "\\phi", "\\gamma"};
    for (int k = 0; k < 5; k++)
        if (!strncmp(label, upper[k], strlen(upper[k]))) return pg_fmt(a, "%s%s", lower[k], label + strlen(upper[k]));
    char *out = pg_dup(a, label, strlen(label));
    if (out[0] >= 'A' && out[0] <= 'Z') out[0] += 32;
    return out;
}
