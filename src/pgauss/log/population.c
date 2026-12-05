#include "log.h"
#include <strings.h>

static int element_word(pg_span w) {
    return w.n >= 1 && w.n <= 2 && w.s[0] >= 'A' && w.s[0] <= 'Z' && (w.n == 1 || (w.s[1] >= 'a' && w.s[1] <= 'z'));
}
/* `<index> <element> <numbers...>` rows from an offset until the table ends */
typedef struct { long atom; pg_span element; int n; double v[12]; } arow;
static size_t atomic_rows(J *j, size_t from, size_t end, arow **out) {
    arow *r = NULL;
    size_t n = 0, cap = 0, p = from;
    while (p < end) {
        const char *q = memchr(j->s + p, '\n', end - p);
        size_t le = q ? (size_t)(q - j->s) : end;
        pg_span w[16];
        int nw = pg_words(j->s + p, le - p, w, 16);
        int ok = nw >= 3 && nw <= 14 && pg_isdigits(w[0].s, w[0].n) && element_word(w[1]);
        for (int k = 2; ok && k < nw; k++) ok = pg_isnum(w[k].s, w[k].n);
        if (ok) {
            if (n == cap) { cap = cap * 2 + 64; r = pg_trealloc(r, cap * sizeof(*r)); }
            r[n].atom = atol(w[0].s); r[n].element = w[1]; r[n].n = nw - 2;
            for (int k = 2; k < nw; k++) r[n].v[k - 2] = pg_pf(w[k].s, w[k].n);
            n++;
        } else if (n) break;
        p = le + 1;
    }
    *out = r;
    return n;
}
static pg_val *charge_analyses(J *j, size_t b, size_t e) {
    pg_val *records = ARR();
    const pg_re *r = pg_rx("^[ \\t]*(Mulliken|Lowdin|L\xc3\xb6wdin|APT|ESP)(?: atomic| Atomic)? charges([^\\n]*):\\s*\\n", PG_RE_M | PG_RE_I);
    pg_match m;
    offs at = {0};
    for (const char *p = j->s + b, *end = j->s + e; (p = pg_ifind(p, (size_t)(end - p), "charges")); p += 7) {
        size_t li = lineno(j, (size_t)(p - j->s)) - 1;
        if (!at.n || at.v[at.n - 1] != li) offs_push(&at, li);
    }
    for (size_t q = 0; q < at.n; q++) {
        size_t ls = j->t.off[at.v[q]];
        if (ls < b) continue;
        if (!pg_re_at(r, j->s, e, ls, &m)) continue;
        arow *rows;
        size_t n = atomic_rows(j, m.e[0], e, &rows);
        char *head = pg_dup(j->a, j->s + m.b[2], m.e[2] - m.b[2]);
        pg_lower(head);
        pg_val *atoms = ARR();
        for (size_t i = 0; i < n; i++) {
            pg_val *o = OBJ();
            ADD(o, "atom", INTV(rows[i].atom));
            ADD(o, "element", pg_strn(j->a, rows[i].element.s, rows[i].element.n));
            ADD(o, "charge", NUMV(rows[i].v[0]));
            ADD(o, "spin", strstr(head, "spin") && rows[i].n > 1 ? NUMV(rows[i].v[1]) : NUL());
            PUSH(atoms, o);
        }
        pg_tfree(rows);
        pg_val *o = OBJ();
        ADD(o, "scheme", caps(j, &m, 1));
        ADD(o, "hydrogens_summed", BOOLV(strstr(head, "hydrogens summed") != NULL));
        ADD(o, "atoms", atoms);
        PUSH(records, o);
    }
    pg_tfree(at.v);
    EACH(RX("Hirshfeld charges, spin densities, dipoles, and CM5 charges[^\\n]*\\n"), b, e) {
        arow *rows;
        size_t n = atomic_rows(j, m.e[0], e, &rows);
        for (int s = 0; s < 2; s++) {
            int column = s ? 5 : 0;
            pg_val *atoms = ARR();
            for (size_t i = 0; i < n; i++) {
                if (rows[i].n <= column) continue;
                pg_val *o = OBJ();
                ADD(o, "atom", INTV(rows[i].atom));
                ADD(o, "element", pg_strn(j->a, rows[i].element.s, rows[i].element.n));
                ADD(o, "charge", NUMV(rows[i].v[column]));
                ADD(o, "spin", !s && rows[i].n > 1 ? NUMV(rows[i].v[1]) : NUL());
                ADD(o, "dipole", !s && rows[i].n >= 5 ? pg_vec(j->a, rows[i].v + 2, 3, 0) : NUL());
                PUSH(atoms, o);
            }
            pg_val *o = OBJ();
            ADD(o, "scheme", STRV(s ? "CM5" : "Hirshfeld"));
            ADD(o, "hydrogens_summed", BOOLV(0));
            ADD(o, "atoms", atoms);
            PUSH(records, o);
        }
        pg_tfree(rows);
    }
    EACH(RX("Summary of Natural Population Analysis:"), b, e) {
        pg_val *atoms = ARR();
        size_t p = m.e[0];
        while (p < e) {
            const char *q = memchr(j->s + p, '\n', e - p);
            size_t le = q ? (size_t)(q - j->s) : e;
            pg_span w[8];
            int nw = pg_words(j->s + p, le - p, w, 8);
            int ok = nw == 7 && element_word(w[0]) && pg_isdigits(w[1].s, w[1].n);
            for (int k = 2; ok && k < 7; k++) ok = pg_isnum(w[k].s, w[k].n);
            if (ok) {
                pg_val *o = OBJ();
                ADD(o, "atom", INTV(atol(w[1].s)));
                ADD(o, "element", pg_strn(j->a, w[0].s, w[0].n));
                static const char *const keys[] = {"charge", "core", "valence", "rydberg", "population"};
                for (int k = 0; k < 5; k++) ADD(o, keys[k], NUMV(pg_pf(w[k + 2].s, w[k + 2].n)));
                PUSH(atoms, o);
            } else if (atoms->n) break;
            p = le + 1;
        }
        pg_val *o = OBJ();
        ADD(o, "scheme", STRV("Natural"));
        ADD(o, "hydrogens_summed", BOOLV(0));
        ADD(o, "atoms", atoms);
        PUSH(records, o);
    }
    return records;
}
/* every `LABEL= value` whose label is `order` letters of XYZ */
static int components(J *j, size_t b, size_t e, int order, pg_val *into) {
    pg_match m;
    int found = 0;
    const pg_re *r = order == 2 ? RX("([XYZ]{2})=\\s*(" NUM ")") : order == 3 ? RX("([XYZ]{3})=\\s*(" NUM ")")
                                                                           : RX("([XYZ]{4})=\\s*(" NUM ")");
    EACH(r, b, e) {
        char *k = pg_dup(j->a, j->s + m.b[1], m.e[1] - m.b[1]);
        pg_lower(k);
        SET(into, k, NUMV(capf(j, &m, 2)));
        found = 1;
    }
    return found;
}
static pg_val *multipoles(J *j, size_t b, size_t e) {
    pg_val *result = OBJ();
    static const struct { const char *key, *pattern; int order; } labels[] = {
        {"traceless_quadrupole", "(?:Traceless Quadrupole) moment[^\\n]*\\n", 2},
        {"octupole", "(?:Octapole|Octupole) moment[^\\n]*\\n", 3},
        {"hexadecapole", "(?:Hexadecapole) moment[^\\n]*\\n", 4}};
    for (int k = 0; k < 3; k++) {
        pg_match m;
        if (!first_in(pg_rx(labels[k].pattern, 0), j, b, e, &m)) continue;
        pg_val *comp = OBJ();
        size_t p = m.e[0];
        while (p < e) {
            const char *q = memchr(j->s + p, '\n', e - p);
            size_t le = q ? (size_t)(q - j->s) : e;
            if (!components(j, p, le, labels[k].order, comp)) break;
            p = le + 1;
        }
        SET(result, labels[k].key, comp);
    }
    return result;
}
pg_val *pg_read_populations(J *j, const offs *ev_off, const long *ev_geom, const offs *geo_off) {
    pg_val *out = ARR();
    pg_match *mk = NULL, m, x;
    size_t n = 0, cap = 0;
    for (const char *pp = j->s, *pe = j->s + j->n; (pp = pg_memfind(pp, (size_t)(pe - pp), "Population analysis using ")); pp += 26) {
        const char *nl = memchr(pp, '\n', (size_t)(pe - pp));
        size_t lend = nl ? (size_t)(nl - j->s) : j->n;
        if (pg_re_search(RXM("Population analysis using (.*?)\\.\\s*$"), j->s, lend, (size_t)(pp - j->s), &m)) {
            if (n == cap) { cap = cap * 2 + 32; mk = pg_trealloc(mk, cap * sizeof(*mk)); }
            mk[n++] = m;
        }
    }
    for (size_t i = 0; i < n; i++) {
        size_t b = mk[i].e[0], stop = i + 1 < n ? mk[i + 1].b[0] : j->n;
        size_t next = offs_lt(ev_off, b);
        if (next < ev_off->n && ev_off->v[next] < stop) stop = ev_off->v[next];
        long evaluation = next ? (long)next - 1 : -1;
        long geometry = evaluation >= 0 ? ev_geom[evaluation] : -1;
        if (evaluation >= 0 && offs_lt(geo_off, mk[i].b[0]) > offs_lt(geo_off, ev_off->v[evaluation])) geometry = -1;
        pg_val *dipole = NUL();
        if (first_in(RX("Dipole moment[^\\n]*\\n\\s*X=\\s*(" NUM ")\\s+Y=\\s*(" NUM ")\\s+Z=\\s*(" NUM ")\\s+Tot=\\s*(" NUM ")"), j, b, stop, &x)) {
            double d[4] = {capf(j, &x, 1), capf(j, &x, 2), capf(j, &x, 3), capf(j, &x, 4)};
            dipole = pg_vec(j->a, d, 4, 0);
        }
        pg_val *charges = ARR();
        if (first_in(RXM("^\\s*Mulliken charges:\\s*\\n\\s*1\\s*\\n"), j, b, stop, &x)) {
            for (size_t p = x.e[0]; p < stop;) {
                const char *q = memchr(j->s + p, '\n', stop - p);
                if (!q) break;
                size_t le = (size_t)(q - j->s);
                pg_span w[8];
                int nw = pg_words(j->s + p, le - p, w, 8);
                p = le + 1;
                if (!nw) continue;
                int ok = nw == 3 && pg_isdigits(w[0].s, w[0].n) && pg_isnum(w[2].s, w[2].n);
                for (size_t k = 0; ok && k < w[1].n; k++) ok = ((w[1].s[k] | 32) >= 'a' && (w[1].s[k] | 32) <= 'z');
                if (!ok) break;
                pg_val *o = OBJ();
                ADD(o, "atom", INTV(atol(w[0].s)));
                ADD(o, "element", pg_strn(j->a, w[1].s, w[1].n));
                ADD(o, "charge", NUMV(pg_pf(w[2].s, w[2].n)));
                PUSH(charges, o);
            }
        }
        pg_val *quad = OBJ();
        if (first_in(RXM("^\\s*Quadrupole moment[^\\n]*\\n([^\\n]+\\n[^\\n]+)"), j, b, stop, &x)) components(j, x.b[1], x.e[1], 2, quad);
        pg_val *o = OBJ();
        ADD(o, "line", INTV(lineno(j, mk[i].b[0])));
        ADD(o, "evaluation", evaluation >= 0 ? INTV(evaluation) : NUL());
        ADD(o, "geometry", geometry >= 0 ? INTV(geometry) : NUL());
        ADD(o, "density", caps(j, &mk[i], 1));
        ADD(o, "dipole", dipole);
        ADD(o, "quadrupole", quad);
        ADD(o, "mulliken_charges", charges);
        ADD(o, "charge_analyses", charge_analyses(j, b, stop));
        ADD(o, "multipoles", multipoles(j, b, stop));
        ADD(o, "spatial_extent", first_in(RX("Electronic spatial extent \\(au\\):\\s+<R\\*\\*2>=\\s*(" NUM ")"), j, b, stop, &x)
                                     ? NUMV(capf(j, &x, 1)) : NUL());
        PUSH(out, o);
    }
    pg_tfree(mk);
    return out;
}
long pg_natoms_last(J *j) {
    pg_match m;
    return last_lit("NAtoms=", RX("NAtoms=\\s*(\\d+)"), j, &m) ? capi(j, &m, 1) : 0;
}
typedef struct { size_t line, order; pg_val *o; } brec;
static int cmp_brec(const void *a, const void *b) {
    const brec *x = a, *y = b;
    if (x->line != y->line) return x->line < y->line ? -1 : 1;
    return (x->order > y->order) - (x->order < y->order);
}
/* strips "Atom " and the dot after a row number, and blanks rules of dashes, so the matrix reader sees plain rows */
static char *normalize(const char *s, size_t n, size_t *out_n) {
    char *out = pg_tmalloc(n + 1), *w = out;
    const char *p = s, *end = s + n;
    while (p < end) {
        const char *q = memchr(p, '\n', (size_t)(end - p));
        const char *le = q ? q : end, *c = p;
        while (c < le && (*c == ' ' || *c == '\t')) c++;
        const char *lead = c;
        if (le - c > 4 && !memcmp(c, "Atom", 4) && (c[4] == ' ' || c[4] == '\t')) { c += 4; while (c < le && (*c == ' ' || *c == '\t')) c++; }
        else c = lead;
        char *start = w;
        memcpy(w, p, (size_t)(lead - p)); w += lead - p;
        const char *d = c;
        while (d < le && *d >= '0' && *d <= '9') d++;
        if (d > c && d + 1 < le && *d == '.' && (d[1] == ' ' || d[1] == '\t')) {
            memcpy(w, c, (size_t)(d - c)); w += d - c;
            *w++ = ' ';
            c = d + 1;
            while (c < le && (*c == ' ' || *c == '\t')) c++;
        }
        memcpy(w, c, (size_t)(le - c)); w += le - c;
        pg_span t = pg_strip(start, (size_t)(w - start));
        size_t k = 0;
        while (k < t.n && t.s[k] == '-') k++;
        if (t.n && k == t.n) w = start;
        if (q) *w++ = '\n';
        p = q ? q + 1 : end;
    }
    *w = 0;
    *out_n = (size_t)(w - out);
    return out;
}
pg_val *pg_read_bonds(J *j) {
    if (!pg_has(j, PG_F_BONDS)) return ARR();
    static const char *const labels[] = {"Wiberg bond index matrix in the NAO basis",
                                         "Atom-atom overlap-weighted NAO bond order", "MO bond order"};
    int dimension = (int)pg_natoms_last(j);
    brec *v = NULL;
    size_t n = 0, cap = 0, order = 0;
    for (int k = 0; k < 3; k++) {
        offs at = {0};
        pg_find_all(&at, j->s, j->n, labels[k]);
        for (size_t q = 0; q < at.n; q++) {
            size_t p = at.v[q] + strlen(labels[k]);
            if (p >= j->n || j->s[p] != ':') continue;
            const char *nl = memchr(j->s + p, '\n', j->n - p);
            if (!nl) continue;
            size_t from = (size_t)(nl - j->s) + 1, len;
            /* a bond matrix of N atoms takes about N * (N / 6 + 2) lines */
            size_t window = 200u * (size_t)(dimension + 4) * (size_t)(dimension / 3 + 4);
            if (window > j->n - from) window = j->n - from;
            char *norm = normalize(j->s + from, window, &len);
            pg_arena *tmp = pg_arena_new();
            pg_text t = pg_index(tmp, norm, len);
            pg_matrix mx = pg_blocked_matrix(tmp, &t, 0, dimension, dimension, 0);
            if (mx.m) {
                size_t total = (size_t)mx.rows * (size_t)mx.cols;
                int complete = 1;
                for (size_t i = 0; i < total; i++) complete &= !isnan(mx.m[i]);
                pg_val *o = OBJ();
                size_t line = lineno(j, at.v[q]);
                ADD(o, "line", INTV(line));
                ADD(o, "method", STRV(labels[k]));
                ADD(o, "matrix", pg_vec(j->a, mx.m, total, mx.cols));
                ADD(o, "complete", BOOLV(complete));
                if (n == cap) { cap = cap * 2 + 8; v = pg_trealloc(v, cap * sizeof(*v)); }
                v[n++] = (brec){line, order++, o};
            }
            pg_arena_free(tmp);
            pg_tfree(norm);
        }
        pg_tfree(at.v);
    }
    if (n) pg_sort(v, n, sizeof(*v), cmp_brec);
    pg_val *out = ARR();
    for (size_t i = 0; i < n; i++) PUSH(out, v[i].o);
    pg_tfree(v);
    return out;
}
