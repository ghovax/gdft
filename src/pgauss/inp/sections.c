/* The ModRedundant, connectivity and ReadOptimize sections of an input. */
#include "pgauss/pg_inp.h"
#include "pgauss/pg_mol.h"
#include <math.h>
#include <stdlib.h>
#include <strings.h>

static const char _types[] = "XBADL";
static const char *const _measure[] = {"cartesian", "bond", "angle", "dihedral", "linear-bend"};
static const char *const _unit_of[] = {"angstrom", "angstrom", "degree", "degree", "degree"};
static const int _atom_counts[] = {1, 2, 3, 4, 4};
static const char _implied[] = "XBAD";
static const char _codes[] = "AFBKRDHS";
static const char *const _actions[] = {"activate", "freeze", "build", "kill", "remove", "diff", "hessian", "scan"};

static int tokens_of(const char *s, size_t n, pg_span *out, int cap) {
    int k = 0;
    size_t i = 0;
#define SEP(c) ((c) == ' ' || ((c) >= 9 && (c) <= 13) || (c) == ',' || (c) == '=')
    while (i < n) {
        while (i < n && SEP(s[i])) i++;
        if (i >= n) break;
        size_t b = i;
        while (i < n && !SEP(s[i])) i++;
        if (k < cap) out[k++] = (pg_span){s + b, i - b};
    }
#undef SEP
    return k;
}
static int upper_in(pg_span t, const char *set) {
    if (t.n != 1) return -1;
    const char c = (char)(t.s[0] >= 'a' && t.s[0] <= 'z' ? t.s[0] - 32 : t.s[0]);
    const char *p = c ? strchr(set, c) : NULL;
    return p ? (int)(p - set) : -1;
}
static int parse_int(pg_span t, long *out) {
    if (!pg_isint(t.s, t.n)) return 0;
    *out = strtol(t.s, NULL, 10);
    return 1;
}
pg_val *pg_modredundant_line(pg_arena *a, const char *text, size_t n, int number) {
    pg_span tk[64];
    const int nt = tokens_of(text, n, tk, 64);
    pg_span all = pg_strip(text, n);
    pg_val *atoms = pg_arr(a), *unparsed = pg_arr(a);
    const char *action = "add";
    pg_val *value = NULL, *hessian = NULL, *steps = NULL, *step = NULL, *minimum = NULL, *maximum = NULL;
    int type = -1, pos = 0;
    if (nt && (type = upper_in(tk[0], _types)) >= 0) pos = 1;
    const int limit = type >= 0 ? _atom_counts[type] : 4;
    while (pos < nt && (int)atoms->n < limit) {
        long x;
        if (pg_eq(tk[pos], "*")) pg_push(a, atoms, pg_str(a, "*"));
        else if (tk[pos].s[0] != '+' && parse_int(tk[pos], &x)) pg_push(a, atoms, pg_int(a, x));
        else break;
        pos++;
    }
    if (pos < nt && pg_isnum(tk[pos].s, tk[pos].n)) {
        pg_span t = tk[pos];
        while (t.n && (*t.s == '-' || *t.s == '+')) t.s++, t.n--;
        if (!pg_isdigits(t.s, t.n)) { value = pg_num(a, pg_pf(tk[pos].s, tk[pos].n)); pos++; }
    }
    int code;
    if (pos < nt && (code = upper_in(tk[pos], _codes)) >= 0) {
        action = _actions[code];
        pos++;
        int bad = 0;
        if (!strcmp(action, "hessian")) {
            double v = pos < nt ? pg_pf(tk[pos].s, tk[pos].n) : NAN;
            if (isnan(v)) bad = 1; else { hessian = pg_num(a, v); pos++; }
        } else if (!strcmp(action, "scan")) {
            long s;
            if (pos + 1 < nt && parse_int(tk[pos], &s) && !isnan(pg_pf(tk[pos + 1].s, tk[pos + 1].n))) {
                steps = pg_int(a, s);
                step = pg_num(a, pg_pf(tk[pos + 1].s, tk[pos + 1].n));
                pos += 2;
            } else bad = 1;
        }
        if (bad) pg_push(a, unparsed, pg_str(a, pg_fmt(a, "%.*s needs its parameters", (int)tk[pos - 1].n, tk[pos - 1].s)));
    }
    double lim[2];
    int nl = 0;
    while (pos < nt && pg_isnum(tk[pos].s, tk[pos].n) && nl < 2) { lim[nl++] = pg_pf(tk[pos].s, tk[pos].n); pos++; }
    if (nl == 1) maximum = pg_num(a, lim[0]);
    if (nl == 2) { minimum = pg_num(a, lim[0]); maximum = pg_num(a, lim[1]); }
    for (; pos < nt; pos++) pg_push(a, unparsed, pg_strn(a, tk[pos].s, tk[pos].n));
    if (type < 0 && atoms->n >= 1 && atoms->n <= 4) type = (int)(strchr(_types, _implied[atoms->n - 1]) - _types);
    pg_val *o = pg_obj(a);
    pg_add(a, o, "line", pg_int(a, number));
    pg_add(a, o, "text", pg_strn(a, all.s, all.n));
    pg_add(a, o, "type", type >= 0 ? pg_strn(a, _types + type, 1) : NULL);
    pg_add(a, o, "atoms", atoms);
    pg_add(a, o, "value", value);
    pg_add(a, o, "action", pg_str(a, action));
    pg_add(a, o, "hessian", hessian);
    pg_add(a, o, "steps", steps);
    pg_add(a, o, "step", step);
    pg_add(a, o, "minimum", minimum);
    pg_add(a, o, "maximum", maximum);
    pg_add(a, o, "measure", type >= 0 ? pg_str(a, _measure[type]) : NULL);
    pg_add(a, o, "unit", type >= 0 ? pg_str(a, _unit_of[type]) : NULL);
    pg_add(a, o, "unparsed", unparsed);
    return o;
}
pg_val *pg_modredundant_section(pg_arena *a, const pg_span *lines, size_t n) {
    pg_val *out = pg_arr(a);
    for (size_t i = 0; i < n; i++)
        if (pg_strip(lines[i].s, lines[i].n).n) pg_push(a, out, pg_modredundant_line(a, lines[i].s, lines[i].n, (int)i + 1));
    return out;
}
static int implied_count(const char *type) {
    const char *p = *type ? strchr(_implied, *type) : NULL;
    return p ? (int)(p - _implied) + 1 : 0;
}
pg_val *pg_modredundant_problems(pg_arena *a, const pg_val *entries, long atom_count) {
    pg_val *out = pg_arr(a);
#define SAY(...) pg_push(a, out, pg_str(a, pg_fmt(a, __VA_ARGS__)))
    for (size_t i = 0; i < pg_len(entries); i++) {
        pg_val *e = pg_at(entries, i), *atoms = pg_get(e, "atoms"), *un = pg_get(e, "unparsed");
        const long line = (long)pg_i(pg_get(e, "line"));
        const char *type = pg_s(pg_get(e, "type"));
        if (!*type || !pg_len(atoms)) SAY("line %ld: no coordinate type or atoms", line);
        else if (strcmp(type, "L") && (int)pg_len(atoms) != implied_count(type))
            SAY("line %ld: %s takes %d atoms, not %zu", line, type, implied_count(type), pg_len(atoms));
        for (size_t p = 0; p < pg_len(atoms); p++) {
            pg_val *atom = pg_at(atoms, p);
            if (atom->t == PG_STR) continue;
            const long x = (long)pg_i(atom);
            const int closing = !strcmp(type, "L") && p == 3 && x == -1;
            if (!closing && (x < 1 || (atom_count >= 0 && x > atom_count))) SAY("line %ld: atom %ld is not in the molecule", line, x);
        }
        if (!strcmp(pg_s(pg_get(e, "action")), "scan") && (!pg_get(e, "steps") || !pg_get(e, "step")))
            SAY("line %ld: a scan needs its number of steps and step size", line);
        for (size_t p = 0; p < pg_len(un); p++) SAY("line %ld: '%s' is not understood", line, pg_s(pg_at(un, p)));
    }
    return out;
}
/* integer atoms of an entry; 0 when any is a wildcard */
static int entry_atoms(const pg_val *e, int *out, int cap) {
    pg_val *atoms = pg_get(e, "atoms");
    int n = (int)pg_len(atoms);
    if (n > cap) return 0;
    for (int i = 0; i < n; i++) {
        if (pg_at(atoms, (size_t)i)->t != PG_INT) return 0;
        out[i] = (int)pg_i(pg_at(atoms, (size_t)i));
    }
    return n;
}
pg_val *pg_modredundant_values(pg_arena *a, const pg_val *entries, const double *xyz, int natom) {
    pg_val *out = pg_arr(a);
    for (size_t i = 0; i < pg_len(entries); i++) {
        pg_val *e = pg_at(entries, i);
        const char *type = pg_s(pg_get(e, "type"));
        int atoms[4], n = entry_atoms(e, atoms, 4);
        double v = NAN;
        if ((!strcmp(type, "B") || !strcmp(type, "A") || !strcmp(type, "D")) && n == implied_count(type)) {
            const char *f = *type == 'B' ? "R" : type;
            v = pg_measure(f, atoms, n, xyz, natom);
            if (*type != 'B') v *= 180.0 / M_PI;
        }
        pg_push(a, out, isnan(v) ? NULL : pg_num(a, v));
    }
    return out;
}
pg_val *pg_modredundant_merge(pg_arena *a, const pg_val *entries, const pg_val *table) {
    pg_val *printed = pg_obj(a), *out = pg_arr(a);
    for (size_t r = 0; r < pg_len(table); r++) {
        pg_val *row = pg_at(table, r);
        const char *d = pg_s(pg_get(row, "definition"));
        const size_t n = strlen(d);
        if (n < 4 || d[0] < 'A' || d[0] > 'Z' || d[1] != '(' || d[n - 1] != ')' || strspn(d + 2, "-0123456789,") != n - 3) continue;
        long atoms[64];
        int k = 0;
        for (const char *p = d + 2; k < 64 && *p != ')';) {
            char *q;
            atoms[k++] = strtol(p, &q, 10);
            p = *q == ',' ? q + 1 : q;
            if (q == p && *p != ')') break;
        }
        for (int dir = 0; dir < 2; dir++) {
            char key[512];
            int len = snprintf(key, sizeof(key), "%c", d[0]);
            for (int i = 0; i < k && len < 480; i++) len += snprintf(key + len, sizeof(key) - (size_t)len, ",%ld", atoms[dir ? k - 1 - i : i]);
            if (!pg_get(printed, key)) pg_add(a, printed, pg_dup(a, key, (size_t)len), row);
        }
    }
    for (size_t i = 0; i < pg_len(entries); i++) {
        pg_val *e = pg_at(entries, i), *row = NULL;
        const char *type = pg_s(pg_get(e, "type"));
        int atoms[8], n = entry_atoms(e, atoms, 8);
        if (*type && n) {
            char key[256];
            int len = snprintf(key, sizeof(key), "%c", *type == 'B' ? 'R' : *type);
            for (int k = 0; k < n; k++) len += snprintf(key + len, sizeof(key) - (size_t)len, ",%d", atoms[k]);
            row = pg_get(printed, key);
        }
        pg_val *o = pg_obj(a);
        pg_merge(a, o, e);
        pg_set(a, o, "name", row ? pg_get(row, "name") : NULL);
        pg_set(a, o, "start", row ? pg_get(row, "value") : NULL);
        pg_set(a, o, "frozen", row ? pg_get(row, "frozen") : NULL);
        pg_set(a, o, "scan", row ? pg_get(row, "scan") : NULL);
        pg_push(a, out, o);
    }
    return out;
}
pg_val *pg_modredundant_echo(pg_arena *a, const char *text, size_t n) {
    static const char head[] = "The following ModRedundant input section has been read:\n";
    const char *p = pg_memfind(text, n, head);
    if (!p) return pg_arr(a);
    p += sizeof(head) - 1;
    pg_span *lines = NULL;
    size_t nl = 0, cap = 0;
    const char *end = text + n;
    while (p < end) {
        const char *q = memchr(p, '\n', (size_t)(end - p));
        const size_t len = (size_t)((q ? q : end) - p);
        size_t k = 0;
        while (k < len && (p[k] == ' ' || p[k] == '\t')) k++;
        if (k == len && nl) break;
        PG_VPUSH(lines, nl, cap, ((pg_span){p, len}));
        p = q ? q + 1 : end;
    }
    return pg_modredundant_section(a, lines, nl);
}
pg_val *pg_connectivity(pg_arena *a, const pg_span *lines, size_t n) {
    pg_val *out = pg_arr(a);
    for (size_t i = 0; i < n; i++) {
        pg_span w[256];
        char *copy = pg_dup(pg_tmp(), lines[i].s, lines[i].n);
        for (char *c = copy; *c; c++) if (*c == ',') *c = ' ';
        int nt = pg_words(copy, lines[i].n, w, 256);
        if (nt > 256) nt = 256;
        if (!nt) continue;
        pg_val *bonds = pg_arr(a), *unparsed = pg_arr(a), *o = pg_obj(a);
        const int has_atom = pg_isdigits(w[0].s, w[0].n);
        pg_span *rest = has_atom ? w + 1 : w;
        const int nr = has_atom ? nt - 1 : nt;
        for (int p = 0; p + 1 < nr; p += 2) {
            if (pg_isdigits(rest[p].s, rest[p].n) && pg_isnum(rest[p + 1].s, rest[p + 1].n)) {
                pg_val *b = pg_obj(a);
                pg_add(a, b, "atom", pg_int(a, atol(rest[p].s)));
                pg_add(a, b, "order", pg_num(a, pg_pf(rest[p + 1].s, rest[p + 1].n)));
                pg_push(a, bonds, b);
            } else {
                pg_push(a, unparsed, pg_strn(a, rest[p].s, rest[p].n));
                pg_push(a, unparsed, pg_strn(a, rest[p + 1].s, rest[p + 1].n));
            }
        }
        if (nr % 2) pg_push(a, unparsed, pg_strn(a, rest[nr - 1].s, rest[nr - 1].n));
        pg_add(a, o, "line", pg_int(a, (long long)i + 1));
        pg_add(a, o, "atom", has_atom ? pg_int(a, atol(w[0].s)) : NULL);
        pg_add(a, o, "bonds", bonds);
        pg_add(a, o, "unparsed", unparsed);
        pg_push(a, out, o);
    }
    return out;
}
static pg_val *rule(pg_arena *a, const char *selection, int include) {
    pg_val *r = pg_obj(a);
    pg_add(a, r, "selection", pg_str(a, selection));
    pg_add(a, r, "include", pg_bool(a, include));
    pg_add(a, r, "items", pg_arr(a));
    return r;
}
pg_val *pg_atom_selection(pg_arena *a, const pg_span *lines, size_t n) {
    static const char *const keys[] = {"atoms", "notatoms", "block", "notblock", "layer", "notlayer", "residue", "notresidue"};
    static const char *const names[] = {"atoms", "atoms", "block", "block", "layer", "layer", "residue", "residue"};
    pg_val *rules = pg_arr(a), *current = NULL;
    for (size_t li = 0; li < n; li++) {
        const char *s = lines[li].s, *end = s + lines[li].n;
        while (s < end) {
            while (s < end && (*s == ',' || *s == ' ' || (*s >= 9 && *s <= 13))) s++;
            const char *b = s;
            while (s < end && !(*s == ',' || *s == ' ' || (*s >= 9 && *s <= 13))) s++;
            if (s == b) continue;
            pg_span tok = {b, (size_t)(s - b)};
            const char *eq = memchr(b, '=', tok.n);
            const size_t nk = eq ? (size_t)(eq - b) : tok.n;
            if (!eq && nk == 7 && !strncasecmp(b, "noatoms", 7)) {
                pg_push(a, rules, rule(a, "none", 0));
                current = NULL;
                continue;
            }
            int k = 0;
            while (k < 8 && !(strlen(keys[k]) == nk && !strncasecmp(b, keys[k], nk))) k++;
            if (k < 8 && eq) {
                current = rule(a, names[k], !(k & 1));
                pg_push(a, rules, current);
                tok = (pg_span){eq + 1, (size_t)(s - eq - 1)};
                if (!tok.n) continue;
            }
            if (!current) { current = rule(a, "atoms", 1); pg_push(a, rules, current); }
            pg_push(a, pg_get(current, "items"), pg_strn(a, tok.s, tok.n));
        }
    }
    return rules;
}
pg_val *pg_resolve_selection(pg_arena *a, const pg_val *rules, const int *numbers, int natom) {
    const size_t mark = pg_mark(pg_tmp());
    char *sel = pg_alloc_raw(pg_tmp(), (size_t)natom + 1), *match = pg_alloc_raw(pg_tmp(), (size_t)natom + 1);
    memset(sel, 1, (size_t)natom + 1);
    for (size_t r = 0; r < pg_len(rules); r++) {
        pg_val *ru = pg_at(rules, r), *items = pg_get(ru, "items");
        const char *kind = pg_s(pg_get(ru, "selection"));
        if (!strcmp(kind, "none")) { memset(sel, 0, (size_t)natom + 1); continue; }
        if (strcmp(kind, "atoms")) goto unknown;
        memset(match, 0, (size_t)natom + 1);
        for (size_t i = 0; i < pg_len(items); i++) {
            const char *item = pg_s(pg_at(items, i));
            const size_t len = strlen(item), d = strspn(item, "0123456789");
            long lo, hi;
            if (d && item[d] == '-' && pg_isdigits(item + d + 1, len - d - 1)) { lo = atol(item); hi = atol(item + d + 1); }
            else if (d == len && len) lo = hi = atol(item);
            else {
                const int z = pg_atomic_number(item, len);
                if (!z) goto unknown;
                for (int k = 0; k < natom; k++) if (numbers[k] == z) match[k] = 1;
                continue;
            }
            for (long k = lo < 1 ? 1 : lo; k <= hi && k <= natom; k++) match[k - 1] = 1;
        }
        const int include = pg_b(pg_get(ru, "include"));
        for (int k = 0; k < natom; k++) if (match[k]) sel[k] = (char)include;
    }
    pg_val *out = pg_arr(a);
    for (int k = 0; k < natom; k++) if (sel[k]) pg_push(a, out, pg_int(a, k + 1));
    pg_release(pg_tmp(), mark);
    return out;
unknown:
    pg_release(pg_tmp(), mark);
    return NULL;
}
