/* Every linked job of a Gaussian input, shaped like the jobs of a log where the input defines them. */
#include "pgauss/pg_inp.h"
#include "pgauss/pg_mol.h"
#include "pgauss/pg_route.h"
#include <ctype.h>
#include <stdlib.h>
#include <strings.h>

typedef struct { const pg_span *l; size_t n; } lines;
static int blank(pg_span s) { return !pg_strip(s.s, s.n).n; }
/* the nonblank lines after the blank line that closes the previous section */
static lines block(const lines *all, size_t *index) {
    size_t i = *index + 1, start = i;
    while (i < all->n && !blank(all->l[i])) i++;
    *index = i;
    return (lines){all->l + (start < all->n ? start : all->n), i > start ? i - start : 0};
}
typedef struct { int *numbers; double *vectors; size_t n; char **names; size_t nn; } molecule;
static void atoms_of(lines rows, molecule *out) {
    int cartesian = 1;
    size_t cn = 0, cap = 0, vc = 0, vn = 0, nc = 0;
    for (size_t r = 0; r < rows.n; r++) {
        char *row = pg_dup(pg_tmp(), rows.l[r].s, rows.l[r].n);
        for (char *c = row; *c; c++) if (*c == ',') *c = ' ';
        pg_span f[8];
        const int nf = pg_words(row, strlen(row), f, 8);
        if (!nf) continue;
        size_t k = 0;
        while (k < f[0].n && isalpha((unsigned char)f[0].s[k])) k++;
        int element = 0;
        if (k) element = pg_atomic_number(f[0].s, k);
        else while (k < f[0].n && isdigit((unsigned char)f[0].s[k])) element = element * 10 + f[0].s[k++] - '0';
        for (int i = 1; i < nf && i < 8; i++) {
            const char *v = f[i].s;
            size_t n = f[i].n;
            if (n && (*v == '-' || *v == '+')) v++, n--;
            if (!n || !isalpha((unsigned char)*v)) continue;
            size_t q = 1;
            while (q < n && (isalnum((unsigned char)v[q]) || v[q] == '_')) q++;
            if (q != n) continue;
            const char *w = f[i].s;
            size_t wn = f[i].n;
            while (wn && (*w == '-' || *w == '+')) w++, wn--;
            char *name = pg_dup(pg_tmp(), w, wn);
            pg_lower(name);
            PG_VPUSH(out->names, out->nn, nc, name);
        }
        int numeric = element && (nf == 4 || nf == 5);
        for (int i = nf - 3; numeric && i < nf; i++) numeric = pg_isnum(f[i].s, f[i].n);
        if (!numeric) cartesian = 0;
        else if (cartesian) {
            PG_VPUSH(out->numbers, cn, cap, element);
            for (int i = nf - 3; i < nf; i++) PG_VPUSH(out->vectors, vn, vc, pg_pf(f[i].s, f[i].n));
        }
    }
    out->n = cartesian ? cn : 0;
}
typedef struct {
    const char *title;
    pg_val *charge, *multiplicity, *geometry, *connectivity, *read_optimize, *modredundant;
    lines gic;
    int *numbers;
    size_t natom, end;
} structure;
static structure read_structure(pg_arena *a, const lines *all, size_t index, const char *geom, const pg_val *asked,
                                const char *mode, int first) {
    structure s = {0};
    s.title = "";
    molecule mol = {0};
    if (!strstr(geom, "allcheck")) {
        lines heading = block(all, &index);
        char *title = "";
        for (size_t i = 0; i < heading.n; i++) {
            pg_span t = pg_strip(heading.l[i].s, heading.l[i].n);
            title = pg_fmt(a, "%s%s%.*s", title, i ? " " : "", (int)t.n, t.s);
        }
        s.title = title;
        lines rows = block(all, &index);
        if (rows.n) {
            char *head = pg_dup(a, rows.l[0].s, rows.l[0].n);
            for (char *c = head; *c; c++) if (*c == ',') *c = ' ';
            pg_span f[8];
            if (pg_words(head, strlen(head), f, 8) >= 2 && pg_isint(f[0].s, f[0].n) && pg_isint(f[1].s, f[1].n)) {
                s.charge = pg_int(a, atol(f[0].s));
                s.multiplicity = pg_int(a, atol(f[1].s));
            }
            if (!strstr(geom, "check")) {
                atoms_of((lines){rows.l + 1, rows.n - 1}, &mol);
                if (mol.nn) { /* Z-matrix variables and constants are sections that define the names used */
                    block(all, &index);
                    size_t end = index;
                    lines following = block(all, &end);
                    int defines = following.n > 0;
                    for (size_t i = 0; i < following.n && defines; i++) {
                        pg_span t = pg_strip(following.l[i].s, following.l[i].n);
                        if (!t.n) { defines = 0; break; }
                        size_t k = 0;
                        while (k < t.n && !(t.s[k] == '=' || t.s[k] == ' ' || t.s[k] == '\t')) k++;
                        int found = 0;
                        for (size_t q = 0; q < mol.nn; q++)
                            found |= strlen(mol.names[q]) == k && !strncasecmp(mol.names[q], t.s, k);
                        defines = found;
                    }
                    if (defines) index = end;
                }
            }
        }
    }
    if (pg_b(pg_get(asked, "connectivity"))) {
        lines sec = block(all, &index);
        s.connectivity = pg_connectivity(a, sec.l, sec.n);
    }
    if (pg_b(pg_get(asked, "read_optimize"))) {
        lines sec = block(all, &index);
        pg_val *rules = pg_atom_selection(a, sec.l, sec.n), *o = pg_obj(a);
        pg_add(a, o, "rules", rules);
        pg_add(a, o, "atoms", mol.n ? pg_resolve_selection(a, rules, mol.numbers, (int)mol.n) : NULL);
        s.read_optimize = o;
    }
    if (first && mode && (!strcmp(mode, "read-all") || !strcmp(mode, "add"))) s.gic = block(all, &index);
    else if (pg_b(pg_get(asked, "modredundant"))) {
        lines sec = block(all, &index);
        pg_val *entries = pg_modredundant_section(a, sec.l, sec.n), *o = pg_obj(a);
        pg_add(a, o, "entries", entries);
        pg_add(a, o, "problems", pg_modredundant_problems(a, entries, mol.n ? (long)mol.n : -1));
        s.modredundant = o;
    }
    pg_val *numbers = pg_arr(a), *vectors = pg_arr(a), *g = pg_obj(a);
    for (size_t i = 0; i < mol.n; i++) {
        pg_push(a, numbers, pg_int(a, mol.numbers[i]));
        pg_push(a, vectors, pg_vec(a, mol.vectors + 3 * i, 3, 0));
    }
    pg_add(a, g, "atomic_numbers", numbers);
    pg_add(a, g, "vectors", vectors);
    s.geometry = g;
    s.numbers = mol.numbers;
    s.natom = mol.n;
    s.end = index;
    return s;
}
static int link1(pg_span s) {
    pg_span t = pg_strip(s.s, s.n);
    return t.n == 9 && !strncasecmp(t.s, "--link1--", 9);
}
static pg_val *parse_section(pg_arena *a, const lines *all) {
    size_t index = 0;
    pg_val *commands = pg_obj(a);
    while (index < all->n) {
        pg_span t = pg_strip(all->l[index].s, all->l[index].n);
        if (t.n && *t.s != '%') break;
        if (t.n) {
            const char *eq = memchr(t.s, '=', t.n);
            pg_span k = pg_strip(t.s, eq ? (size_t)(eq - t.s) : t.n);
            pg_span v = eq ? pg_strip(eq + 1, (size_t)(t.s + t.n - eq - 1)) : (pg_span){"", 0};
            pg_set(a, commands, pg_dup(a, k.s, k.n), pg_strn(a, v.s, v.n));
        }
        index++;
    }
    if (index >= all->n) return NULL;
    pg_span head = pg_strip(all->l[index].s, all->l[index].n);
    if (!head.n || *head.s != '#') return NULL;
    char *route = "";
    for (int i = 0; index < all->n && !blank(all->l[index]); index++, i++) {
        pg_span t = pg_strip(all->l[index].s, all->l[index].n);
        route = pg_fmt(a, "%s%s%.*s", route, i ? " " : "", (int)t.n, t.s);
    }
    pg_val *kw = pg_route_keywords(a, route);
    const char *geom = "";
    for (size_t i = 0; i < pg_len(kw); i++)
        if (!strcasecmp(pg_s(pg_at(pg_at(kw, i), 0)), "geom")) {
            const char *o = pg_s(pg_at(pg_at(kw, i), 1));
            char *low = pg_dup(a, o, strlen(o));
            pg_lower(low);
            geom = low;
        }
    pg_val *asked = pg_route_sections(a, route);
    const char *mode = pg_gic_mode(a, route);
    structure first = {0};
    pg_val *further = pg_arr(a);
    int count = strstr(geom, "allcheck") ? 1 : (int)pg_i(pg_get(asked, "structures"));
    for (int pos = 0; pos < count; pos++) {
        structure s = read_structure(a, all, index, geom, asked, mode, pos == 0);
        index = s.end;
        if (!pos) first = s;
        else {
            pg_val *o = pg_obj(a);
            pg_add(a, o, "title", pg_str(a, s.title));
            pg_add(a, o, "charge", s.charge);
            pg_add(a, o, "multiplicity", s.multiplicity);
            pg_add(a, o, "geometry", s.geometry);
            pg_add(a, o, "connectivity", s.connectivity);
            pg_add(a, o, "read_optimize", s.read_optimize);
            pg_add(a, o, "modredundant", s.modredundant);
            pg_push(a, further, o);
        }
    }
    pg_val *gic = NULL;
    if (mode) {
        pg_val *entries = pg_gic_section(a, first.gic.l, first.gic.n);
        gic = pg_obj(a);
        pg_add(a, gic, "mode", pg_str(a, mode));
        pg_add(a, gic, "entries", entries);
        pg_add(a, gic, "problems", pg_gic_problems(a, entries, first.natom ? (long)first.natom : 1000000000L));
    }
    pg_val *link = pg_obj(a), *links = pg_arr(a), *archive = NULL, *geometries = pg_arr(a), *job = pg_obj(a);
    pg_add(a, link, "commands", commands);
    pg_push(a, links, link);
    if (*first.title) { archive = pg_obj(a); pg_add(a, archive, "title", pg_str(a, first.title)); }
    if (first.natom) pg_push(a, geometries, first.geometry);
    pg_add(a, job, "links", links);
    pg_add(a, job, "route", pg_str(a, route));
    pg_add(a, job, "request", pg_request(a, route));
    pg_add(a, job, "archive", archive);
    pg_add(a, job, "charge", first.charge);
    pg_add(a, job, "multiplicity", first.multiplicity);
    pg_add(a, job, "geometries", geometries);
    pg_add(a, job, "timing", NULL);
    pg_add(a, job, "gic", gic);
    pg_add(a, job, "connectivity", first.connectivity);
    pg_add(a, job, "read_optimize", first.read_optimize);
    pg_add(a, job, "modredundant", first.modredundant);
    pg_add(a, job, "structures", further);
    return job;
}
pg_val *pg_parse_gjf(pg_arena *a, const char *text, size_t n) {
    const size_t mark = pg_mark(pg_tmp());
    pg_text t = pg_index(pg_tmp(), text, n);
    pg_span *all = pg_alloc_raw(pg_tmp(), (t.nl + 1) * sizeof(*all));
    for (size_t i = 0; i < t.nl; i++) all[i] = pg_line(&t, i);
    pg_val *jobs = pg_arr(a);
    size_t start = 0;
    for (size_t i = 0; i <= t.nl; i++) {
        if (i < t.nl && !link1(all[i])) continue;
        lines section = {all + start, i - start};
        pg_val *job = parse_section(a, &section);
        if (job) pg_push(a, jobs, job);
        start = i + 1;
    }
    pg_release(pg_tmp(), mark);
    return jobs;
}
pg_val *pg_read_gjf(pg_arena *a, const char *path) {
    const size_t mark = pg_mark(a);
    size_t n;
    char *text = pg_slurp(a, path, &n);
    if (!text) { pg_release(a, mark); return NULL; }
    return pg_parse_gjf(a, text, n);
}
