/* Conjugacy classes, symmetry elements and where the operations of each class act. */
#include "sym.h"
#include <stdlib.h>

enum { LARGEST = 12 };
static const double _x[3] = {1, 0, 0}, _z[3] = {0, 0, 1};
static int along(const sdesc *d, const double *v) { return d->has_axis && fabs(sdot(d->axis, v)) > 1 - 1e-3; }
static int across(const sdesc *d, const double *v) { return d->has_axis && fabs(sdot(d->axis, v)) < 1e-3; }
/* an angle as the fraction k/m of a turn in lowest terms */
static int fraction(double angle, int *m, int *k) {
    const double turn = angle / (2 * M_PI);
    for (int q = 1; q <= LARGEST; q++) {
        const int p = (int)lrint(turn * q);
        if (p && fabs(turn * q - p) < 1e-4) { *m = q; *k = p; return 1; }
    }
    return 0;
}
typedef struct { int members[SYM_MAXOPS], n, rep, kind, m, k, rank[4]; char symbol[48]; } cls;
static int cmp_cls(const void *a, const void *b) {
    const cls *x = a, *y = b;
    for (int i = 0; i < 4; i++) {
        if (i == 2 && x->rank[0] == 1 && x->rank[1] == 1) { const int c = strcmp(x->symbol, y->symbol); if (c) return c; }
        if (x->rank[i] != y->rank[i]) return x->rank[i] < y->rank[i] ? -1 : 1;
    }
    const int c = strcmp(x->symbol, y->symbol);
    return c ? c : x->members[0] - y->members[0];
}
static void local_desc(const pg_group *g, sdesc *local) {
    double ft[9], t[9], l[9];
    tr33(g->frame, ft);
    for (int i = 0; i < g->order; i++) {
        mul33(g->frame, g->operations + 9 * i, t);
        mul33(t, ft, l);
        local[i] = pg_sym_desc(l);
    }
}
/* 0 identity, 1 rotation, 2 inversion, 3 reflection, 4 improper */
pg_classes pg_symmetry_classes(pg_arena *a, const pg_group *g) {
    pg_classes none = {0};
    const int order = g->order;
    const size_t mark = pg_mark(pg_tmp());
    sdesc local[SYM_MAXOPS];
    local_desc(g, local);
    cls *c = pg_alloc(pg_tmp(), (size_t)order * sizeof(*c));
    int nc = 0;
    char seen[SYM_MAXOPS] = {0};
    for (int i = 0; i < order; i++) {
        if (seen[i]) continue;
        char member[SYM_MAXOPS] = {0};
        for (int h = 0; h < order; h++) {
            double ht[9], t[9], m[9];
            mul33(g->operations + 9 * h, g->operations + 9 * i, t);
            tr33(g->operations + 9 * h, ht);
            mul33(t, ht, m);
            int best = 0;
            double bd = INFINITY;
            for (int q = 0; q < order; q++) {
                double d = 0;
                for (int e = 0; e < 9; e++) { const double x = fabs(g->operations[9 * q + e] - m[e]); if (x > d) d = x; }
                if (d < bd) { bd = d; best = q; }
            }
            if (bd > 1e-4) goto fail;
            member[best] = 1;
        }
        for (int q = 0; q < order; q++) if (member[q]) { c[nc].members[c[nc].n++] = q; seen[q] = 1; }
        nc++;
    }
    int principal = 1;
    for (int i = 0; i < nc; i++) {
        /* the member whose axis lies closest to z stands for the class */
        double best = -1;
        for (int q = 0; q < c[i].n; q++) {
            const sdesc *d = &local[c[i].members[q]];
            const double v = d->has_axis ? fabs(sdot(d->axis, _z)) : 0.0;
            if (v > best) { best = v; c[i].rep = c[i].members[q]; }
        }
        c[i].kind = local[c[i].rep].kind;
        c[i].m = 1; c[i].k = 0;
        if ((c[i].kind == 1 || c[i].kind == 4) && !fraction(local[c[i].rep].angle, &c[i].m, &c[i].k)) goto fail;
        if (c[i].kind == 1 && c[i].m > principal) principal = c[i].m;
    }
    int ntwo = 0, nperp = 0, nvert = 0, all_single = 1, principal_twofold = 0;
    int two[SYM_MAXOPS], perp[SYM_MAXOPS], vert[SYM_MAXOPS];
    for (int i = 0; i < nc; i++) {
        const sdesc *d = &local[c[i].rep];
        if (c[i].kind == 1 && c[i].m == 2) {
            two[ntwo++] = i;
            if (across(d, _z)) perp[nperp++] = i;
            all_single &= c[i].n == 1;
            principal_twofold |= along(d, _z);
        }
        if (c[i].kind == 3 && across(d, _z)) vert[nvert++] = i;
    }
    const int coordinates = principal == 2 && ntwo == 3 && all_single;
    (void)two;
    for (int i = 0; i < nc; i++) {
        const sdesc *d = &local[c[i].rep];
        const int m = c[i].m, k = c[i].k, what = c[i].kind;
        char power[16] = "", ord[16], *s = c[i].symbol;
        if (k > 1) snprintf(power, sizeof(power), "^{%d}", k);
        snprintf(ord, sizeof(ord), m > 9 ? "{%d}" : "%d", m);
        int contains_x = 0;
        for (int q = 0; q < c[i].n; q++) contains_x |= what == 1 ? along(&local[c[i].members[q]], _x) : across(&local[c[i].members[q]], _x);
        int axis = 0;
        if (d->has_axis) for (int q = 1; q < 3; q++) if (fabs(d->axis[q]) > fabs(d->axis[axis])) axis = q;
        const int zyx = 2 - axis;
        int *r = c[i].rank;
#define SET_RANK(a_, b_, c_, d_) (r[0] = (a_), r[1] = (b_), r[2] = (c_), r[3] = (d_))
        int isperp = 0, isvert = 0;
        for (int q = 0; q < nperp; q++) isperp |= perp[q] == i;
        for (int q = 0; q < nvert; q++) isvert |= vert[q] == i;
        if (what == 0) { strcpy(s, "E"); SET_RANK(0, 0, 0, 0); }
        else if (what == 2) { strcpy(s, "i"); SET_RANK(2, 0, 0, 0); }
        else if (what == 1) {
            if (coordinates) { snprintf(s, 48, "C_2(%c)", "xyz"[axis]); SET_RANK(1, 0, zyx, 0); }
            else if (isperp) {
                if (nperp > 1) strcpy(s, contains_x ? "C_2'" : "C_2''");
                else strcpy(s, principal_twofold ? "C_2'" : "C_2");
                SET_RANK(1, 1, 0, 0);
            } else { snprintf(s, 48, "C_%s%s", ord, power); SET_RANK(1, along(d, _z) ? 0 : 2, -m, k); }
        } else if (what == 4) { snprintf(s, 48, "S_%s%s", ord, power); SET_RANK(3, m, k, 0); }
        else if (coordinates) {
            static const char *const planes[] = {"yz", "xz", "xy"};
            snprintf(s, 48, "\\sigma(%s)", planes[axis]);
            SET_RANK(4, zyx, 0, 0);
        } else if (along(d, _z)) { strcpy(s, "\\sigma_h"); SET_RANK(4, 0, 0, 0); }
        else if (isvert) {
            if (nvert > 1 && principal == 2 && !nperp) strcpy(s, contains_x ? "\\sigma_v(xz)" : "\\sigma_v'(yz)");
            else if (nvert > 1) strcpy(s, contains_x ? "\\sigma_v" : "\\sigma_d");
            else {
                /* one class of vertical planes: dihedral when they bisect the perpendicular twofold axes */
                int paxes = 0, holds = 0;
                for (int pp = 0; pp < nperp; pp++)
                    for (int e = 0; e < c[perp[pp]].n; e++) {
                        paxes++;
                        for (int q = 0; q < c[i].n; q++)
                            holds |= across(&local[c[i].members[q]], local[c[perp[pp]].members[e]].axis);
                    }
                strcpy(s, paxes && !holds ? "\\sigma_d" : "\\sigma_v");
            }
            const int rr = !strcmp(s, "\\sigma_v(xz)") ? 1 : !strcmp(s, "\\sigma_v'(yz)") ? 2 : !strcmp(s, "\\sigma_v") ? 1 : 3;
            SET_RANK(4, rr, 0, 0);
        } else { strcpy(s, "\\sigma_d"); SET_RANK(4, 3, 0, 0); }
    }
    /* classes still named alike are told apart by primes */
    for (int i = 0; i < nc; i++) {
        int count = 0;
        char base[48];
        strcpy(base, c[i].symbol);
        for (int q = i + 1; q < nc; q++)
            if (!strcmp(c[q].symbol, base)) {
                count++;
                size_t len = strlen(c[q].symbol);
                for (int e = 0; e < count && len < 46; e++) c[q].symbol[len++] = '\'';
                c[q].symbol[len] = 0;
            }
    }
    pg_sort(c, (size_t)nc, sizeof(*c), cmp_cls);
    pg_classes out = {pg_alloc(a, (size_t)nc * sizeof(pg_class)), nc};
    for (int i = 0; i < nc; i++) {
        int *ops = pg_alloc_raw(a, (size_t)c[i].n * sizeof(int));
        memcpy(ops, c[i].members, (size_t)c[i].n * sizeof(int));
        out.v[i].symbol = pg_dup(a, c[i].symbol, strlen(c[i].symbol));
        out.v[i].label = c[i].n > 1 ? pg_fmt(a, "%d%s", c[i].n, c[i].symbol) : out.v[i].symbol;
        out.v[i].count = c[i].n;
        out.v[i].operations = ops;
    }
    pg_release(pg_tmp(), mark);
    return out;
fail:
    pg_release(pg_tmp(), mark);
    return none;
}
static void class_of(const pg_classes *c, int *of) {
    for (int i = 0; i < c->n; i++) for (int q = 0; q < c->v[i].count; q++) of[c->v[i].operations[q]] = i;
}
int pg_symmetry_elements(pg_arena *a, const pg_group *g, const pg_classes *c, pg_element **out) {
    int of[SYM_MAXOPS] = {0};
    class_of(c, of);
    pg_element axes[SYM_MAXOPS], planes[SYM_MAXOPS], centre[2];
    int na = 0, np = 0, nz = 0;
    for (int i = 0; i < g->order; i++) {
        const sdesc d = pg_sym_desc(g->operations + 9 * i);
        if (d.kind == 1) {
            int m, k, at = 0;
            if (!fraction(d.angle, &m, &k)) return -1;
            while (at < na && !(fabs(sdot(axes[at].direction, d.axis)) > 1 - 1e-3)) at++;
            if (at == na) {
                axes[na] = (pg_element){0, {d.axis[0], d.axis[1], d.axis[2]}, m, k == 1 ? i : -1, 0};
                na++;
            } else if (k == 1 && m > axes[at].order) { axes[at].order = m; axes[at].operation = i; }
        } else if (d.kind == 2 && nz < 2) centre[nz++] = (pg_element){2, {0, 0, 0}, 1, i, of[i]};
        else if (d.kind == 3) planes[np++] = (pg_element){1, {d.axis[0], d.axis[1], d.axis[2]}, 1, i, of[i]};
    }
    pg_element *e = pg_alloc(a, (size_t)(na + np + nz + 1) * sizeof(*e));
    int n = 0;
    for (int i = 0; i < na; i++) { e[n] = axes[i]; e[n].symmetry_class = axes[i].operation >= 0 ? of[axes[i].operation] : -1; n++; }
    for (int i = 0; i < np; i++) e[n++] = planes[i];
    for (int i = 0; i < nz; i++) e[n++] = centre[i];
    *out = e;
    return n;
}
static int add_distinct(double *list, int n, const double *d) {
    for (int i = 0; i < n; i++) if (fabs(sdot(d, list + 3 * i)) > 1 - 1e-3) return n;
    memcpy(list + 3 * n, d, 3 * sizeof(double));
    return n + 1;
}
pg_class_geom *pg_class_geometry(pg_arena *a, const pg_group *g, const pg_classes *c) {
    const int order = g->order;
    int of[SYM_MAXOPS] = {0};
    class_of(c, of);
    sdesc d[SYM_MAXOPS];
    for (int i = 0; i < order; i++) d[i] = pg_sym_desc(g->operations + 9 * i);
    double lines[3 * SYM_MAXOPS];
    int lm[SYM_MAXOPS], nlines = 0;
    for (int i = 0; i < order; i++) {
        if (d[i].kind != 1) continue;
        int m, k, at = 0;
        if (!fraction(d[i].angle, &m, &k)) return NULL;
        while (at < nlines && !(fabs(sdot(lines + 3 * at, d[i].axis)) > 1 - 1e-3)) at++;
        if (at == nlines) { memcpy(lines + 3 * nlines, d[i].axis, 24); lm[nlines++] = m; }
        else if (m > lm[at]) lm[at] = m;
    }
    int largest = 1, ntop = 0, top = -1;
    for (int i = 0; i < nlines; i++) if (lm[i] > largest) largest = lm[i];
    for (int i = 0; i < nlines; i++) if (lm[i] == largest) { ntop++; top = i; }
    const double *principal = largest > 1 && ntop == 1 ? lines + 3 * top : NULL;
    const int framed = !principal && largest == 2 && nlines == 3;
    pg_class_geom *out = pg_alloc(a, (size_t)c->n * sizeof(*out));
    for (int ci = 0; ci < c->n; ci++) {
        const pg_class *entry = &c->v[ci];
        pg_class_geom *r = &out[ci];
        const sdesc *x = &d[entry->operations[0]];
        double axes[3 * SYM_MAXOPS];
        int naxes = 0;
        for (int q = 0; q < entry->count; q++)
            if (d[entry->operations[q]].has_axis) naxes = add_distinct(axes, naxes, d[entry->operations[q]].axis);
        r->count = entry->count;
        r->relation = "other";
        r->coordinate = "";
        if (!x->has_axis) { r->kind = x->rotation ? "identity" : "inversion"; continue; }
        int frame_axis = -1;
        for (int q = 0; q < 3; q++) if (fabs(sdot(g->frame + 3 * q, x->axis)) > 1 - 1e-3) { frame_axis = q; break; }
        r->lines = naxes;
        if (x->kind == 3) {
            r->kind = "reflection";
            if (principal && fabs(sdot(x->axis, principal)) > 1 - 1e-3) r->relation = "horizontal";
            else if (principal && fabs(sdot(x->axis, principal)) < 1e-3) r->relation = "vertical";
            else if (framed && naxes == 1 && frame_axis >= 0) {
                r->relation = "coordinate";
                r->coordinate = frame_axis == 0 ? "yz" : frame_axis == 1 ? "xz" : "xy";
            }
            /* the axes one plane of the class holds, by their rotations' classes */
            double *held = pg_alloc(pg_tmp(), (size_t)c->n * 3 * SYM_MAXOPS * sizeof(double));
            int nheld[SYM_MAXOPS] = {0};
            for (int i = 0; i < order; i++) {
                if (d[i].kind != 1) continue;
                if (fabs(sdot(d[i].axis, x->axis)) > 1e-3 || (principal && fabs(sdot(d[i].axis, principal)) > 1 - 1e-3)) continue;
                const int k = of[i];
                nheld[k] = add_distinct(held + (size_t)k * 3 * SYM_MAXOPS, nheld[k], d[i].axis);
            }
            int *pairs = pg_alloc(a, (size_t)c->n * 2 * sizeof(int)), np = 0;
            for (int k = 0; k < c->n; k++) if (nheld[k]) { pairs[2 * np] = k; pairs[2 * np + 1] = nheld[k]; np++; }
            r->containing = pairs;
            r->ncontaining = np;
            continue;
        }
        r->kind = x->rotation ? "rotation" : "improper";
        if (principal && fabs(sdot(x->axis, principal)) > 1 - 1e-3) r->relation = "principal";
        else if (principal && fabs(sdot(x->axis, principal)) < 1e-3) r->relation = "perpendicular";
        else if (framed && naxes == 1 && frame_axis >= 0) r->relation = "coordinate";
        char has[SYM_MAXOPS] = {0};
        for (int i = 0; i < order; i++) {
            if (d[i].kind != 3) continue;
            for (int q = 0; q < naxes; q++) if (fabs(sdot(axes + 3 * q, d[i].axis)) < 1e-3) { has[of[i]] = 1; break; }
        }
        int *within = pg_alloc(a, (size_t)c->n * sizeof(int)), nw = 0;
        for (int k = 0; k < c->n; k++) if (has[k]) within[nw++] = k;
        r->within = within;
        r->nwithin = nw;
        for (int i = 0; i < nlines; i++) if (fabs(sdot(lines + 3 * i, x->axis)) > 1 - 1e-3 && lm[i] > r->order) r->order = lm[i];
        r->both = entry->count == 2 * naxes && fabs(x->angle - M_PI) > 1e-6;
        if (!strcmp(r->relation, "coordinate")) r->coordinate = frame_axis == 0 ? "x" : frame_axis == 1 ? "y" : "z";
        r->angle = rint(x->angle * 180 / M_PI * 1e4) / 1e4;
    }
    return out;
}
