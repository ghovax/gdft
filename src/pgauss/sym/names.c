/* Mulliken names of representations and the Schoenflies name of a set of operations. */
#include "sym.h"
#include <stdlib.h>

static const double _x[3] = {1, 0, 0}, _y[3] = {0, 1, 0}, _z[3] = {0, 0, 1};
static inline int along(const sdesc *d, const double *v) { return d->has_axis && fabs(sdot(d->axis, v)) > 1 - 1e-3; }
static inline int across(const sdesc *d) { return d->has_axis && fabs(sdot(d->axis, _z)) < 1e-3; }
static inline int near(double a, double b) { return fabs(a - b) <= 1e-8 + 1e-5 * fabs(b); }
static inline int mirror(const sdesc *d) { return !d->rotation && d->has_axis && d->angle < 1e-6; }

/* number of distinct axes among rotations of order n (all rotations' maximum when n == 0) */
static int axes_of(const sdesc *d, int order, int n) {
    double axes[3 * SYM_MAXOPS];
    int k = 0;
    for (int i = 0; i < order; i++)
        if (d[i].rotation && d[i].has_axis && order_of(d[i].angle) == n) { memcpy(axes + 3 * k, d[i].axis, 3 * sizeof(double)); k++; }
    return pg_sym_units(axes, k, axes);
}
static int max_order(const sdesc *d, int order) {
    int n = 1;
    for (int i = 0; i < order; i++)
        if (d[i].rotation && d[i].has_axis && order_of(d[i].angle) > n) n = order_of(d[i].angle);
    return n;
}
typedef struct { pg_irrep irrep; const char *letter; char index[8]; } entry;

int pg_sym_name(pg_arena *a, pg_irrep *irreps, int count, const double *local, int order, int linear) {
    sdesc d[SYM_MAXOPS];
    for (int i = 0; i < order; i++) d[i] = pg_sym_desc(local + 9 * i);
#define FIND(var, cond)                                  \
    int var = -1;                                        \
    for (int i = 0; i < order; i++) {                    \
        const sdesc *e = &d[i];                          \
        if (cond) { var = i; break; }                    \
    }
    const int n = max_order(d, order);
    const int principal_axes = axes_of(d, order, n);
    FIND(inversion, !e->rotation && near(e->angle, M_PI))
    FIND(horizontal, mirror(e) && along(e, _z))
    FIND(principal0, e->rotation && along(e, _z) && near(e->angle, 2 * M_PI / n))
    int principal = principal0, s2n = 0;
    for (int i = 0; i < order; i++)
        if (!d[i].rotation && along(&d[i], _z) && 1e-6 < d[i].angle && d[i].angle < M_PI - 1e-6 && order_of(d[i].angle) > s2n)
            s2n = order_of(d[i].angle);
    if (s2n > n && inversion < 0) {
        FIND(p, !e->rotation && along(e, _z) && near(e->angle, 2 * M_PI / s2n))
        principal = p;
    }
    /* primary perpendicular C2 along x, else the primary vertical plane, xz */
    FIND(primary0, e->rotation && along(e, _x) && near(e->angle, M_PI))
    int primary = primary0;
    if (primary < 0) { FIND(p, mirror(e) && along(e, _y)) primary = p; }
    const int several = principal_axes > 1;
    int reference = principal;
    if (inversion >= 0 || horizontal >= 0) {
        FIND(p, e->rotation && along(e, _z) && near(e->angle, 2 * M_PI / n))
        reference = p;
    }
    const int reference_order = reference >= 0 ? order_of(d[reference].angle) : 1;
    double rot_chars[SYM_MAXOPS];
    for (int i = 0; i < order; i++) rot_chars[i] = det33(local + 9 * i) * (local[9 * i] + local[9 * i + 4] + local[9 * i + 8]);
    entry *names = pg_alloc(a, (size_t)count * sizeof(*names));
#define K(ir) (reference < 0 ? 1 : (int)lrint(acos(fmax(-1, fmin(1, (ir)->characters[reference] / 2))) * reference_order / (2 * M_PI)))
#define PARITY(ir) (inversion >= 0 ? ((ir)->characters[inversion] > 0 ? "g" : "u") \
                    : horizontal >= 0 ? ((ir)->characters[horizontal] > 0 ? "'" : "''") : "")
    for (int r = 0; r < count; r++) {
        const pg_irrep *ir = &irreps[r];
        const double *c = ir->characters;
        const int dim = ir->dimension;
        static const char *const letters[] = {"?", "A", "E", "T", "G", "H"};
        const char *letter = dim <= 5 ? letters[dim] : "?";
        char index[8] = "";
        if (linear) {
            if (dim == 1) {
                FIND(vertical, mirror(e) && across(e))
                letter = vertical < 0 || c[vertical] > 0 ? "\\Sigma^{+}" : "\\Sigma^{-}";
            } else {
                static const char *const greek[] = {NULL, "\\Pi", "\\Delta", "\\Phi", "\\Gamma"};
                const int k = K(ir);
                letter = k >= 1 && k <= 4 ? greek[k] : "E";
            }
        } else if (dim == 1) {
            if (several && n == 2) {
                const double *dirs[3] = {_z, _y, _x};
                int nsym = 0;
                char sym[4] = "";
                for (int k = 0; k < 3; k++) {
                    FIND(p, e->rotation && along(e, dirs[k]) && near(e->angle, M_PI))
                    if (p >= 0 && c[p] > 0) sym[nsym++] = (char)('1' + k);
                }
                if (nsym == 3) letter = "A";
                else { letter = "B"; index[0] = sym[0]; index[1] = 0; }
            } else if (!several) letter = principal < 0 || c[principal] > 0 ? "A" : "B";
        }
        names[r].irrep = *ir;
        names[r].letter = letter;
        memcpy(names[r].index, index, sizeof(index));
    }
    /* subscripts separating representations otherwise named alike, judged on the names before any is added */
    char(*before)[8] = pg_alloc(a, (size_t)count * 8);
    for (int r = 0; r < count; r++) memcpy(before[r], names[r].index, 8);
    for (int r = 0; r < count; r++) {
        const pg_irrep *ir = &names[r].irrep;
        int alike[SYM_MAXOPS], na = 0;
        for (int o = 0; o < count; o++)
            if (!strcmp(names[o].letter, names[r].letter) && !strcmp(before[o], before[r]) && !strcmp(PARITY(&names[o].irrep), PARITY(ir)))
                alike[na++] = o;
        if (na < 2 || linear) continue;
#define DIFFERS(i) ({ int differ_ = 0; for (int q = 1; q < na; q++) differ_ |= lrint(names[alike[q]].irrep.characters[i]) != lrint(names[alike[0]].irrep.characters[i]); differ_; })
        if (ir->dimension == 1) {
            int separating = primary >= 0 && DIFFERS(primary) ? primary : -1;
            for (int i = 0; separating < 0 && i < order; i++)
                if (d[i].rotation && near(d[i].angle, M_PI) && DIFFERS(i)) separating = i;
            for (int i = 0; separating < 0 && i < order; i++) if (DIFFERS(i)) separating = i;
            strcpy(names[r].index, separating < 0 || ir->characters[separating] > 0 ? "1" : "2");
        } else if (ir->dimension == 2) snprintf(names[r].index, 8, "%d", K(ir));
        else {
            int like = 1;
            for (int i = 0; i < order; i++) {
                if (inversion >= 0 && !d[i].rotation) continue;
                like &= fabs(ir->characters[i] - rot_chars[i]) <= 1e-5 + 1e-5 * fabs(rot_chars[i]);
            }
            strcpy(names[r].index, like ? "1" : "2");
        }
    }
    int kept = 0;
    for (int r = 0; r < count; r++) {
        const pg_irrep *ir = &names[r].irrep;
        const char *parity = PARITY(ir);
        const int prime = parity[0] == '\'';
        const char *sub = pg_fmt(a, "%s%s", names[r].index, prime ? "" : parity);
        pg_irrep out = *ir;
        out.label = pg_fmt(a, "%s%s%s%s%s", names[r].letter, *sub ? "_{" : "", sub, *sub ? "}" : "", prime ? parity : "");
        /* a finite order stands for the infinite axis; one-dimensional parts odd under it are dropped */
        if (linear && !(ir->dimension == 2 || principal < 0 || ir->characters[principal] > 0)) continue;
        irreps[kept++] = out;
    }
    /* order by type, then label */
    for (int i = 1; i < kept; i++) {
        const pg_irrep x = irreps[i];
        const char *t = "ABETGH";
        const int rx = strchr(t, x.label[0]) ? (int)(strchr(t, x.label[0]) - t) : 6;
        int k = i;
        while (k) {
            const pg_irrep *y = &irreps[k - 1];
            const int ry = strchr(t, y->label[0]) ? (int)(strchr(t, y->label[0]) - t) : 6;
            if (ry < rx || (ry == rx && strcmp(y->label, x.label) <= 0)) break;
            irreps[k] = irreps[k - 1];
            k--;
        }
        irreps[k] = x;
    }
    return kept;
}
const char *pg_sym_schoenflies(pg_arena *a, const double *local, int order, int linear) {
    sdesc d[SYM_MAXOPS];
    for (int i = 0; i < order; i++) d[i] = pg_sym_desc(local + 9 * i);
    const int n = max_order(d, order);
    const int principal_axes = axes_of(d, order, n);
    int inversion = 0, mir = 0, horizontal = 0, perp2 = 0, improper = 0;
    for (int i = 0; i < order; i++) {
        inversion |= !d[i].rotation && near(d[i].angle, M_PI);
        mir |= mirror(&d[i]);
        horizontal |= mirror(&d[i]) && along(&d[i], _z);
        perp2 |= d[i].rotation && d[i].has_axis && near(d[i].angle, M_PI) && across(&d[i]);
        improper |= !d[i].rotation;
    }
    if (linear) return inversion ? "D_{\\infty h}" : "C_{\\infty v}";
    if (axes_of(d, order, 3) > 1) {
        const char *family = n == 5 ? "I" : n == 4 ? "O" : "T";
        if (inversion) return pg_fmt(a, "%s_{h}", family);
        return family[0] == 'T' && mir ? "T_{d}" : family;
    }
    if (principal_axes > 1 || (n > 1 && perp2))
        return horizontal ? pg_fmt(a, "D_{%dh}", n) : mir ? pg_fmt(a, "D_{%dd}", n) : pg_fmt(a, "D_{%d}", n);
    if (n == 1) return mir ? "C_{s}" : inversion ? "C_{i}" : "C_{1}";
    if (horizontal) return pg_fmt(a, "C_{%dh}", n);
    if (mir) return pg_fmt(a, "C_{%dv}", n);
    if (improper) return pg_fmt(a, "S_{%d}", 2 * n);
    return pg_fmt(a, "C_{%d}", n);
}
