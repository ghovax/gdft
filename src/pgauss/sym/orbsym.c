/* Symmetry of canonical orbitals and excited states: each operation moves basis functions to the equivalent atom and
 * rotates their angular parts. */
#include "sym.h"
#include <stdlib.h>

enum { MAXL = 3 };
static const int _cart2[6][3] = {{2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1}};
static const int _cart3[10][3] = {{3, 0, 0}, {0, 3, 0}, {0, 0, 3}, {1, 2, 0}, {2, 1, 0}, {2, 0, 1}, {1, 0, 2}, {0, 1, 2}, {0, 2, 1}, {1, 1, 1}};
typedef struct { int a, b, c; double w; } term;
#define S3 1.7320508075688772
#define S15 3.872983346207417
#define SA 0.61237243569579452 /* sqrt(3/8) */
#define SB 0.79056941504209488 /* sqrt(5/8) */
static const term _pure2[5][4] = {
    {{0, 0, 2, 1}, {2, 0, 0, -0.5}, {0, 2, 0, -0.5}}, {{1, 0, 1, S3}}, {{0, 1, 1, S3}},
    {{2, 0, 0, S3 / 2}, {0, 2, 0, -S3 / 2}}, {{1, 1, 0, S3}}};
static const term _pure3[7][4] = {
    {{0, 0, 3, 1}, {2, 0, 1, -1.5}, {0, 2, 1, -1.5}}, {{1, 0, 2, 4 * SA}, {3, 0, 0, -SA}, {1, 2, 0, -SA}},
    {{0, 1, 2, 4 * SA}, {2, 1, 0, -SA}, {0, 3, 0, -SA}}, {{2, 0, 1, S15 / 2}, {0, 2, 1, -S15 / 2}}, {{1, 1, 1, S15}},
    {{3, 0, 0, SB}, {1, 2, 0, -3 * SB}}, {{2, 1, 0, 3 * SB}, {0, 3, 0, -SB}}};

static int shell_size(int64_t kind) {
    if (kind == -1) return 4;
    if (kind == 0) return 1;
    if (kind == 1) return 3;
    if (kind == 2) return 6;
    if (kind == 3) return 10;
    return (int)(2 * -kind + 1);
}
static int position_of(int degree, const int *p) {
    const int skip = degree - p[0];
    return skip * (skip + 1) / 2 + (degree - p[0] - p[1]);
}
static double odd_factorial(int e) { double v = 1; for (int k = 2 * e - 1; k > 0; k -= 2) v *= k; return v; }
/* D[q][p]: share of function q in the image of function p, for one shell kind */
static void shell_matrix(const double *R, int kind, double *D) {
    if (kind == -1) {
        memset(D, 0, 16 * sizeof(double));
        D[0] = 1;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) D[(i + 1) * 4 + j + 1] = R[3 * i + j];
        return;
    }
    const int degree = abs(kind), n = shell_size(kind);
    if (degree == 0) { D[0] = 1; return; }
    if (degree == 1) { memcpy(D, R, 9 * sizeof(double)); return; }
    const int ncart = pg_sym_powers(degree, NULL);
    double U[100];
    pg_sym_rotated(R, degree, U);
    if (kind > 0) {
        const int(*powers)[3] = degree == 2 ? _cart2 : _cart3;
        double norm[10];
        for (int i = 0; i < n; i++) norm[i] = 1 / sqrt(odd_factorial(powers[i][0]) * odd_factorial(powers[i][1]) * odd_factorial(powers[i][2]));
        for (int q = 0; q < n; q++)
            for (int p = 0; p < n; p++)
                D[q * n + p] = U[position_of(degree, powers[q]) * ncart + position_of(degree, powers[p])] * norm[p] / norm[q];
        return;
    }
    double H[10 * 7] = {0}, Hi[7 * 10], UH[10 * 7];
    for (int f = 0; f < n; f++) {
        const term *t = degree == 2 ? _pure2[f] : _pure3[f];
        for (int k = 0; k < 4 && t[k].w != 0; k++) {
            const int p[3] = {t[k].a, t[k].b, t[k].c};
            H[position_of(degree, p) * n + f] = t[k].w;
        }
    }
    pg_pinv(ncart, n, H, Hi);
    pg_mm(U, H, UH, ncart, ncart, n);
    pg_mm(Hi, UH, D, n, ncart, n);
}
typedef struct { const int64_t *types, *map; size_t nshell; int *start, nbasis; } shells;
static int load_shells(const pg_fchk *f, const pg_group *g, shells *s) {
    size_t nm;
    s->types = pg_fchk_ints(f, "Shell types", &s->nshell);
    s->map = pg_fchk_ints(f, "Shell to atom map", &nm);
    if (!s->types || !s->map || nm != s->nshell) return 0;
    s->start = pg_tmalloc((s->nshell + 1) * sizeof(int));
    s->start[0] = 0;
    for (size_t i = 0; i < s->nshell; i++) {
        const int64_t k = s->types[i];
        if (!(k == 0 || k == 1 || k == -1 || k == 2 || k == 3 || k == -2 || k == -3)) return 0;
        if (s->map[i] < 1 || s->map[i] > g->natom) return 0;
        s->start[i + 1] = s->start[i] + shell_size(k);
    }
    s->nbasis = s->start[s->nshell];
    return 1;
}
/* destination shell of every shell under one operation; 0 when equivalent atoms carry different shells */
static int shell_targets(const shells *s, const pg_group *g, int op, int *target) {
    const int natom = g->natom;
    int *count = pg_tzalloc((size_t)natom + 1, sizeof(int)), *first = pg_tzalloc((size_t)natom + 1, sizeof(int));
    int *own = pg_tmalloc((s->nshell + 1) * sizeof(int)), *rank = pg_tmalloc((s->nshell + 1) * sizeof(int));
    for (size_t i = 0; i < s->nshell; i++) count[s->map[i] - 1]++;
    for (int a = 1; a < natom; a++) first[a] = first[a - 1] + count[a - 1];
    memset(count, 0, (size_t)natom * sizeof(int));
    for (size_t i = 0; i < s->nshell; i++) {
        const int a = (int)s->map[i] - 1;
        rank[i] = count[a];
        own[first[a] + count[a]++] = (int)i;
    }
    for (size_t i = 0; i < s->nshell; i++) {
        const int a = (int)s->map[i] - 1, b = g->permutations[(size_t)op * natom + a];
        if (count[a] != count[b]) return 0;
        const int t = own[first[b] + rank[i]];
        if (s->types[t] != s->types[i]) return 0;
        target[i] = t;
    }
    return 1;
}
static void move_with(const shells *s, const double *R, const int *target, const double *columns, int ncol, double *out) {
    double D[7][100];
    int have[7] = {0};
    for (size_t i = 0; i < s->nshell; i++) {
        const int kind = (int)s->types[i], key = kind + 3, n = shell_size(kind);
        if (!have[key]) { shell_matrix(R, kind, D[key]); have[key] = 1; }
        const double *src = columns + (size_t)s->start[i] * ncol;
        double *dst = out + (size_t)s->start[target[i]] * ncol;
        pg_mm(D[key], src, dst, n, n, ncol);
    }
}
int pg_basis_move(const pg_fchk *f, const pg_group *g, int op, const double *columns, int ncol, double *out) {
    const size_t mark = pg_mark(pg_tmp());
    shells s;
    int ok = load_shells(f, g, &s);
    if (ok) {
        int *target = pg_tmalloc((s.nshell + 1) * sizeof(int));
        ok = shell_targets(&s, g, op, target);
        if (ok) move_with(&s, g->operations + 9 * op, target, columns, ncol, out);
    }
    pg_release(pg_tmp(), mark);
    return ok;
}
const char *pg_frontier_label(pg_arena *a, int index, int homo) {
    if (index <= homo) return index < homo ? pg_fmt(a, "\\mathrm{HOMO}_{%d}", homo - index) : "\\mathrm{HOMO}";
    return index > homo + 1 ? pg_fmt(a, "\\mathrm{LUMO}_{%d}", index - homo - 1) : "\\mathrm{LUMO}";
}
const char *pg_orbset_label(pg_arena *a, const pg_orbsym *s, int set) {
    const pg_orbset *o = &s->sets[set];
    if (o->irrep >= 0) return pg_fmt(a, "%d%s", o->number, pg_orbital_label(a, s->group->irreps[o->irrep].label));
    const char *out = pg_frontier_label(a, o->first, o->homo);
    for (int i = 1; i < o->count; i++) out = pg_fmt(a, "%s,%s", out, pg_frontier_label(a, o->first + i, o->homo));
    return out;
}
const char *pg_orbset_character(pg_arena *a, const pg_orbset *o) {
    return o->character ? pg_fmt(a, "\\%s%s", o->character, o->occupied ? "" : "^{*}") : NULL;
}
/* a polynomial's coefficients as LaTeX, scaled so its smallest coefficient is one and its first positive */
static const char *polynomial(pg_arena *a, const double *v, int (*powers)[3], int n) {
    double biggest = 0;
    for (int i = 0; i < n; i++) if (fabs(v[i]) > biggest) biggest = fabs(v[i]);
    int order[64], k = 0;
    /* descending power of x, stable */
    for (int p = 12; p >= 0; p--)
        for (int i = 0; i < n; i++) if (powers[i][0] == p && fabs(v[i]) > 1e-6 * biggest) order[k++] = i;
    if (!k) return "";
    double scale = INFINITY;
    for (int i = 0; i < k; i++) if (fabs(v[order[i]]) < scale) scale = fabs(v[order[i]]);
    scale *= v[order[0]] > 0 ? 1 : -1;
    const char *text = "";
    for (int i = 0; i < k; i++) {
        const double value = v[order[i]] / scale, rounded = rint(value);
        const char *number = fabs(fabs(value) - 1) < 1e-3 ? ""
                             : fabs(value - rounded) < 1e-3 ? pg_fmt(a, "%.0f", fabs(rounded)) : pg_fmt(a, "%.3g", fabs(value));
        const char *mono = "";
        for (int q = 0; q < 3; q++) {
            const int e = powers[order[i]][q];
            if (e) mono = e > 1 ? pg_fmt(a, "%s%c^{%d}", mono, "xyz"[q], e) : pg_fmt(a, "%s%c", mono, "xyz"[q]);
        }
        text = pg_fmt(a, "%s%s%s%s", text, value < 0 ? "-" : *text ? "+" : "", number, mono);
    }
    return text;
}
int pg_partners(pg_arena *a, const pg_group *g, int irrep, const char ***names, double **matrices) {
    const pg_irrep *ir = &g->irreps[irrep];
    const int order = g->order, d = ir->dimension;
    const size_t mark = pg_mark(pg_tmp());
    double *local = pg_tmalloc((size_t)order * 72), ft[9], t[9];
    tr33(g->frame, ft);
    for (int i = 0; i < order; i++) { mul33(g->frame, g->operations + 9 * i, t); mul33(t, ft, local + 9 * i); }
    double norm = 0;
    for (int i = 0; i < order; i++) norm += ir->characters[i] * ir->characters[i];
    norm /= order;
    for (int degree = 1; degree <= 4; degree++) {
        int powers[64][3];
        const int n = pg_sym_powers(degree, powers), n2 = n * n;
        double *rep = pg_tmalloc((size_t)order * n2 * sizeof(double)), *proj = pg_tzalloc((size_t)n2, sizeof(double));
        for (int i = 0; i < order; i++) {
            pg_sym_rotated(local + 9 * i, degree, rep + (size_t)i * n2);
            for (int q = 0; q < n2; q++) proj[q] += d / (order * norm) * ir->characters[i] * rep[(size_t)i * n2 + q];
        }
        if (pg_rank(n, n, proj, 1e-8) < d) continue;
        /* sparsity: how many coefficients stand above 1e-8 of the largest */
#define SPARSITY(v, out_)                                                    \
    do {                                                                     \
        double mx_ = 0;                                                      \
        int c_ = 0;                                                          \
        for (int z_ = 0; z_ < n; z_++) if (fabs((v)[z_]) > mx_) mx_ = fabs((v)[z_]); \
        for (int z_ = 0; z_ < n; z_++) c_ += fabs((v)[z_]) > 1e-8 * mx_;     \
        (out_) = c_;                                                         \
    } while (0)
        double first[64] = {0};
        int best = 1 << 30;
        for (int q = 0; q < n; q++) {
            double col[64], mx = 0;
            for (int i = 0; i < n; i++) { col[i] = proj[i * n + q]; if (fabs(col[i]) > mx) mx = fabs(col[i]); }
            if (!(mx > 1e-8)) continue;
            int c;
            SPARSITY(col, c);
            if (c < best) { best = c; memcpy(first, col, (size_t)n * sizeof(double)); }
        }
        double *orbit = pg_tmalloc((size_t)n * order * sizeof(double));
        for (int i = 0; i < order; i++)
            for (int r = 0; r < n; r++) {
                double x = 0;
                for (int c = 0; c < n; c++) x += rep[(size_t)i * n2 + r * n + c] * first[c];
                orbit[r * order + i] = x;
            }
        const int k = n < order ? n : order;
        double *u = pg_tmalloc((size_t)n * k * sizeof(double)), *s = pg_tmalloc((size_t)k * sizeof(double));
        double *vt = pg_tmalloc((size_t)k * order * sizeof(double));
        pg_svd(n, order, orbit, u, s, vt);
        int rank = 0;
        for (int i = 0; i < k; i++) rank += s[i] > 1e-8 * s[0];
        if (rank != d) continue;
        /* the sparsest projections of monomials onto that copy */
        double cand[64][64];
        int cs[64], idx[64];
        for (int q = 0; q < n; q++) {
            for (int i = 0; i < n; i++) {
                double x = 0;
                for (int c = 0; c < d; c++) x += u[i * k + c] * u[q * k + c];
                cand[q][i] = x;
            }
            SPARSITY(cand[q], cs[q]);
            int p = q;
            while (p && cs[idx[p - 1]] > cs[q]) idx[p] = idx[p - 1], p--;
            idx[p] = q;
        }
        double *chosen = pg_tzalloc((size_t)n * d, sizeof(double));
        int have = 0;
        for (int ci = 0; ci < n && have < d; ci++) {
            const double *v = cand[idx[ci]];
            double mx = 0;
            for (int i = 0; i < n; i++) if (fabs(v[i]) > mx) mx = fabs(v[i]);
            if (!(mx > 1e-8)) continue;
            double *trial = pg_tzalloc((size_t)n * (have + 1), sizeof(double));
            for (int i = 0; i < n; i++) { for (int c = 0; c < have; c++) trial[i * (have + 1) + c] = chosen[i * d + c]; trial[i * (have + 1) + have] = v[i]; }
            if (pg_rank(n, have + 1, trial, 1e-8) > have) { for (int i = 0; i < n; i++) chosen[i * d + have] = v[i]; have++; }
        }
        if (have < d) continue;
        double *inverse = pg_tmalloc((size_t)d * n * sizeof(double)), *rf = pg_tmalloc((size_t)n * d * sizeof(double));
        double *mats = pg_tmalloc((size_t)order * d * d * sizeof(double)), gram[25] = {0}, w[5], v[25], root[25], inv[25];
        pg_pinv(n, d, chosen, inverse);
        for (int i = 0; i < order; i++) {
            pg_mm(rep + (size_t)i * n2, chosen, rf, n, n, d);
            pg_mm(inverse, rf, mats + (size_t)i * d * d, d, n, d);
            const double *m = mats + (size_t)i * d * d;
            for (int p = 0; p < d; p++) for (int q = 0; q < d; q++) for (int r = 0; r < d; r++) gram[p * d + q] += m[r * d + p] * m[r * d + q];
        }
        pg_eigh(d, gram, w, v);
        for (int p = 0; p < d; p++)
            for (int q = 0; q < d; q++) {
                root[p * d + q] = inv[p * d + q] = 0;
                for (int r = 0; r < d; r++) {
                    root[p * d + q] += v[p * d + r] * sqrt(w[r]) * v[q * d + r];
                    inv[p * d + q] += v[p * d + r] / sqrt(w[r]) * v[q * d + r];
                }
            }
        const char **nm = pg_alloc(a, (size_t)d * sizeof(*nm));
        double *out = pg_alloc_raw(a, (size_t)order * d * d * sizeof(double));
        for (int c = 0; c < d; c++) {
            double col[64];
            for (int i = 0; i < n; i++) col[i] = chosen[i * d + c];
            nm[c] = polynomial(a, col, powers, n);
        }
        for (int i = 0; i < order; i++) {
            double tmp[25];
            pg_mm(root, mats + (size_t)i * d * d, tmp, d, d, d);
            pg_mm(tmp, inv, out + (size_t)i * d * d, d, d, d);
        }
        *names = nm;
        *matrices = out;
        pg_release(pg_tmp(), mark);
        return 1;
    }
    pg_release(pg_tmp(), mark);
    return 0;
}
/* The orthogonal T with M(g) T = T D(g). The mixing numbers are the first of NumPy's default_rng(0).normal, so the
 * arbitrary phase matches the reference implementation. */
static void intertwiner(const double *orb, const double *part, int order, int d, double *T) {
    static const double mix[25] = {
        0.12573022109339361, -0.13210486313298676, 0.64042264935272381, 0.10490011715303971, -0.53566937131601043,
        0.36159505490948474, 1.3040000451301382, 0.94708095897115174, -0.70373524183649381, -1.2654214710460525,
        -0.62327446253128891, 0.041326000653495283, -2.3250308118194296, -0.21879166298279468, -1.2459108962745542,
        -0.73226734546995424, -0.54425897958399997, -0.31630015810215578, 0.41163053818823262, 1.0425133734987012,
        -0.12853466294028, 1.3664634643627647, -0.66519467348661418, 0.35151006643961532, 0.9034702291684058};
    double total[25] = {0}, md[25], p[25], u[25], s[5], vt[25];
    for (int g = 0; g < order; g++) {
        const double *M = orb + (size_t)g * d * d, *D = part + (size_t)g * d * d;
        pg_mm(M, mix, md, d, d, d);
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++) {
                double x = 0;
                for (int k = 0; k < d; k++) x += md[i * d + k] * D[j * d + k];
                p[i * d + j] = x;
            }
        for (int i = 0; i < d * d; i++) total[i] += p[i];
    }
    pg_svd(d, d, total, u, s, vt);
    pg_mm(u, vt, T, d, d, d);
}
pg_orbsym *pg_orbital_symmetry(pg_arena *a, const pg_fchk *f, double tolerance, double degeneracy, int beta) {
    pg_geom geom;
    if (pg_fchk_geometry(f, &geom)) return NULL;
    if (degeneracy <= 0) degeneracy = 1e-4;
    size_t ne, nc;
    const double *energies = pg_fchk_spin(f, beta, "Orbital Energies", &ne), *coef = pg_fchk_spin(f, beta, "MO coefficients", &nc);
    const int nbasis = (int)pg_fchk_int(f, "Number of basis functions", 0);
    const char *count_name = beta ? "Number of beta electrons" : "Number of alpha electrons";
    const int occupied = (int)pg_fchk_int(f, count_name, -1);
    if (!energies || !coef || nbasis <= 0 || occupied < 0 || nc % (size_t)nbasis) return NULL;
    pg_group *g = pg_point_group(a, geom.numbers, geom.xyz, geom.natom, tolerance);
    if (!g) return NULL;
    pg_orbsym *out = pg_alloc(a, sizeof(*out));
    out->group = g;
    out->sets = pg_alloc(a, (ne + 1) * sizeof(pg_orbset));
    for (size_t i = 0; i < ne; i++) {
        pg_orbset *last = out->nset ? &out->sets[out->nset - 1] : NULL;
        if (last && ((int)i < occupied) == last->occupied && fabs(energies[i] - energies[last->first + last->count - 1]) < degeneracy)
            last->count++;
        else {
            pg_orbset *s = &out->sets[out->nset++];
            s->first = (int)i;
            s->count = 1;
            s->energy = energies[i];
            s->occupied = (int)i < occupied;
            s->homo = occupied - 1;
            s->irrep = -1;
        }
    }
    const size_t mark = pg_mark(pg_tmp());
    shells sh;
    int movable = load_shells(f, g, &sh) && sh.nbasis == nbasis;
    int *targets = movable ? pg_tmalloc((size_t)g->order * sh.nshell * sizeof(int)) : NULL;
    for (int op = 0; movable && op < g->order; op++) movable = shell_targets(&sh, g, op, targets + (size_t)op * sh.nshell);
    int plane = -1;
    if (g->planar) {
        double R[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[3 * i + j] = (i == j) - 2 * g->normal[i] * g->normal[j];
        for (int op = 0; op < g->order && plane < 0; op++) {
            int same = 1;
            for (int k = 0; k < 9; k++) same &= fabs(g->operations[9 * op + k] - R[k]) <= 1e-6 + 1e-5 * fabs(R[k]);
            if (same) plane = op;
        }
    }
    int *counts = pg_tzalloc((size_t)g->nirrep, sizeof(int)), *tried = pg_tzalloc((size_t)g->nirrep, sizeof(int));
    const char ***pn = pg_tzalloc((size_t)g->nirrep, sizeof(*pn));
    double **pm = pg_tzalloc((size_t)g->nirrep, sizeof(*pm));
    const size_t nmo = nc / (size_t)nbasis;
    for (int si = 0; si < out->nset; si++) {
        pg_orbset *s = &out->sets[si];
        double sum = 0;
        for (int i = 0; i < s->count; i++) sum += energies[s->first + i];
        s->energy = sum / s->count;
        if (!movable || (size_t)(s->first + s->count) > nmo) continue;
        const int m = s->count;
        double *mats = pg_alloc_raw(a, (size_t)g->order * m * m * sizeof(double));
        const size_t inner = pg_mark(pg_tmp());
        double *cols = pg_tmalloc((size_t)nbasis * m * sizeof(double)), *moved = pg_tmalloc((size_t)nbasis * m * sizeof(double));
        double *inverse = pg_tmalloc((size_t)m * nbasis * sizeof(double)), *chars = pg_tmalloc((size_t)g->order * sizeof(double));
        for (int i = 0; i < nbasis; i++) for (int c = 0; c < m; c++) cols[i * m + c] = coef[(size_t)(s->first + c) * nbasis + i];
        pg_pinv(nbasis, m, cols, inverse);
        for (int op = 0; op < g->order; op++) {
            move_with(&sh, g->operations + 9 * op, targets + (size_t)op * sh.nshell, cols, m, moved);
            pg_mm(inverse, moved, mats + (size_t)op * m * m, m, nbasis, m);
            chars[op] = 0;
            for (int c = 0; c < m; c++) chars[op] += mats[(size_t)op * m * m + c * m + c];
        }
        s->matrices = mats;
        s->irrep = pg_group_assign(g, chars, m, 0);
        const double mirror = plane >= 0 ? chars[plane] / m : 0;
        pg_release(pg_tmp(), inner);
        if (s->irrep >= 0) {
            const int r = s->irrep;
            s->number = ++counts[r];
            if (g->irreps[r].dimension > 1) {
                if (!tried[r]) {
                    tried[r] = 1;
                    if (!pg_partners(a, g, r, &pn[r], &pm[r])) pm[r] = NULL;
                }
                if (pm[r]) {
                    double *T = pg_alloc_raw(a, (size_t)m * m * sizeof(double));
                    intertwiner(mats, pm[r], g->order, m, T);
                    s->components = pn[r];
                    s->rotation = T;
                }
            }
        }
        if (plane >= 0) s->character = mirror > 0.8 ? "sigma" : mirror < -0.8 ? "pi" : NULL;
    }
    pg_release(pg_tmp(), mark);
    return out;
}
static int set_of(const pg_orbsym *s, int index) {
    for (int i = 0; i < s->nset; i++)
        if (index >= s->sets[i].first && index < s->sets[i].first + s->sets[i].count) return i;
    return -1;
}
static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
int pg_state_symmetry(const pg_orbsym *s, const pg_config *const *states, const int *counts, int nstate, double tolerance) {
    for (int i = 0; i < s->nset; i++) if (!s->sets[i].matrices) return -1;
    const size_t mark = pg_mark(pg_tmp());
    int result = -1, total = 0;
    for (int k = 0; k < nstate; k++) total += counts[k];
    int *sel[2], nsel[2] = {0, 0}, *index[2], nidx[2] = {0, 0}, *orbs = pg_tmalloc((size_t)(total + 1) * sizeof(int));
    for (int side = 0; side < 2; side++) {
        int n = 0;
        for (int k = 0; k < nstate; k++)
            for (int c = 0; c < counts[k]; c++) orbs[n++] = (side ? states[k][c].virtual_ : states[k][c].occupied) - 1;
        pg_sort(orbs, (size_t)n, sizeof(int), cmp_int);
        sel[side] = pg_tmalloc((size_t)(s->nset + 1) * sizeof(int));
        for (int i = 0; i < n; i++) {
            const int q = set_of(s, orbs[i]);
            if (q < 0) goto done;
            int seen = 0;
            for (int p = 0; p < nsel[side]; p++) seen |= sel[side][p] == q;
            if (!seen) sel[side][nsel[side]++] = q;
        }
        int size = 0;
        for (int p = 0; p < nsel[side]; p++) size += s->sets[sel[side][p]].count;
        index[side] = pg_tmalloc((size_t)(size + 1) * sizeof(int));
        for (int p = 0; p < nsel[side]; p++)
            for (int i = 0; i < s->sets[sel[side][p]].count; i++) index[side][nidx[side]++] = s->sets[sel[side][p]].first + i;
    }
    const int no = nidx[0], nv = nidx[1], pairs = no * nv;
    if (!pairs || pairs > 20000) goto done;
    double *vec = pg_tzalloc((size_t)pairs * nstate, sizeof(double)), *inverse = pg_tmalloc((size_t)pairs * nstate * sizeof(double));
    for (int k = 0; k < nstate; k++)
        for (int c = 0; c < counts[k]; c++) {
            int i = 0, j = 0;
            while (i < no && index[0][i] != states[k][c].occupied - 1) i++;
            while (j < nv && index[1][j] != states[k][c].virtual_ - 1) j++;
            vec[(size_t)(i * nv + j) * nstate + k] += states[k][c].amplitude;
        }
    pg_pinv(pairs, nstate, vec, inverse);
    double *chars = pg_tmalloc((size_t)s->group->order * sizeof(double));
    double *O = pg_tmalloc((size_t)no * no * sizeof(double)), *V = pg_tmalloc((size_t)nv * nv * sizeof(double));
    double *half = pg_tmalloc((size_t)pairs * sizeof(double)), *moved = pg_tmalloc((size_t)pairs * sizeof(double));
    for (int g = 0; g < s->group->order; g++) {
        for (int side = 0; side < 2; side++) {
            double *B = side ? V : O;
            const int n = nidx[side];
            memset(B, 0, (size_t)n * n * sizeof(double));
            for (int p = 0, at = 0; p < nsel[side]; p++) {
                const pg_orbset *o = &s->sets[sel[side][p]];
                for (int i = 0; i < o->count; i++)
                    for (int j = 0; j < o->count; j++) B[(size_t)(at + i) * n + at + j] = o->matrices[(size_t)g * o->count * o->count + i * o->count + j];
                at += o->count;
            }
        }
        double trace = 0;
        for (int k = 0; k < nstate; k++) {
            for (int i = 0; i < no; i++)
                for (int b = 0; b < nv; b++) {
                    double x = 0;
                    for (int j = 0; j < nv; j++) x += V[b * nv + j] * vec[(size_t)(i * nv + j) * nstate + k];
                    half[i * nv + b] = x;
                }
            for (int i = 0; i < no; i++)
                for (int b = 0; b < nv; b++) {
                    double x = 0;
                    for (int j = 0; j < no; j++) x += O[i * no + j] * half[j * nv + b];
                    moved[i * nv + b] = x;
                }
            for (int q = 0; q < pairs; q++) trace += inverse[(size_t)k * pairs + q] * moved[q];
        }
        chars[g] = trace;
    }
    result = pg_group_assign(s->group, chars, nstate, tolerance);
done:
    pg_release(pg_tmp(), mark);
    return result;
}
