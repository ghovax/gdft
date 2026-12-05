/* Lines of a GIC section, their problems and values. */
#include "gic.h"
#include "pgauss/pg_mol.h"
#include <math.h>
#include <stdlib.h>
#include <strings.h>

static const struct { const char *spelling, *action; } _actions[] = {
    {"a", "active"}, {"active", "active"}, {"activate", "active"}, {"add", "active"}, {"build", "active"},
    {"f", "frozen"}, {"frozen", "frozen"}, {"freeze", "frozen"}, {"r", "inactive"}, {"inactive", "inactive"},
    {"remove", "inactive"}, {"k", "kill"}, {"kill", "kill"}, {"removeall", "kill"}, {"printonly", "printonly"},
    {"modify", "modify"}, {"d", "diff"}, {"diff", "diff"}};
static const char *const _numeric[] = {"stepsize", "nsteps", "min", "max", "fc", "forceconstant", "value"};
static const char *action_of(const char *key) {
    for (size_t i = 0; i < sizeof(_actions) / sizeof(*_actions); i++)
        if (!strcmp(key, _actions[i].spelling)) return _actions[i].action;
    return NULL;
}
static int numeric_of(const char *key) {
    for (int i = 0; i < 7; i++) if (!strcmp(key, _numeric[i])) return i;
    return -1;
}
/* splits name=value; returns the lower-case name and sets value */
static const char *key_of(pg_arena *a, const char *word, const char **value) {
    const char *eq = strchr(word, '=');
    char *k = pg_dup(a, word, eq ? (size_t)(eq - word) : strlen(word));
    pg_lower(k);
    *value = eq ? eq + 1 : "";
    return k;
}
static void option_state(pg_arena *a, pg_val *items, pg_val *options, pg_val *actions, pg_val *unparsed) {
    const char *pending = NULL;
    for (size_t i = 0; i < pg_len(items); i++) {
        const char *item = pg_s(pg_at(items, i)), *value, *key = key_of(a, item, &value);
        if (pending) { pg_set(a, options, pending, pg_str(a, item)); pending = NULL; }
        else if ((!strcmp(key, "onlyif") || !strcmp(key, "ifnot")) && !*value) pending = key;
        else if (numeric_of(key) >= 0 && *value) {
            char *v = pg_dup(a, value, strlen(value)), *end;
            for (char *c = v; *c; c++) if (*c == 'D' || *c == 'd') *c = 'e';
            const double d = strtod(v, &end);
            const int integral = numeric_of(key) == 1;
            if (*end || (integral && !pg_isint(v, strlen(v)))) pg_push(a, unparsed, pg_str(a, item));
            else pg_set(a, options, key, integral ? pg_int(a, strtoll(v, NULL, 10)) : pg_num(a, d));
        } else if (action_of(key) && !*value) pg_push(a, actions, pg_str(a, action_of(key)));
        else pg_push(a, unparsed, pg_str(a, item));
    }
    if (pending) pg_push(a, unparsed, pg_str(a, pending));
}
static int is_option(pg_arena *a, const char *word) {
    const char *value, *key = key_of(a, word, &value);
    return (action_of(key) && !*value) || (numeric_of(key) >= 0 && *value) || !strcmp(key, "onlyif") || !strcmp(key, "ifnot");
}
static pg_val *base_entry(pg_arena *a, int number, const char *text) {
    pg_val *e = pg_obj(a);
    pg_add(a, e, "line", pg_int(a, number));
    pg_add(a, e, "text", pg_str(a, text));
    pg_add(a, e, "kind", pg_str(a, "coordinate"));
    pg_add(a, e, "label", NULL);
    pg_add(a, e, "expression", NULL);
    pg_add(a, e, "actions", pg_arr(a));
    pg_add(a, e, "options", pg_obj(a));
    pg_add(a, e, "unparsed", pg_arr(a));
    return e;
}
pg_val *pg_gic_line(pg_arena *a, const char *source, size_t n, int number) {
    pg_span sp = pg_strip(source, n);
    const char *text = pg_dup(a, sp.s, sp.n);
    pg_val *e = base_entry(a, number, text);
    char *line = pg_dup(a, sp.s, sp.n);
    for (char *c = line; *c; c++) *c = *c == '[' || *c == '{' ? '(' : *c == ']' || *c == '}' ? ')' : *c;
    char *lowered = pg_collapse(a, line, strlen(line));
    pg_lower(lowered);
    if (!strcmp(lowered, "freezeall") || !strcmp(lowered, "unfreezeall") || !strcmp(lowered, "removeall")) {
        pg_set(a, e, "kind", pg_str(a, "standalone"));
        pg_set(a, e, "command", pg_str(a, lowered));
        pg_set(a, e, "atom", NULL);
        return e;
    }
    pg_match m;
    if (pg_re_at(pg_rx("atom (\\S+) (\\w+)$", 0), lowered, strlen(lowered), 0, &m)) {
        static const char *const from[] = {"active", "freeze", "unfreeze", "remove", "removeall", "xyzonly"};
        static const char *const to[] = {"active", "frozen", "unfrozen", "inactive", "kill", "xyzonly"};
        const char *which = pg_dup(a, lowered + m.b[1], m.e[1] - m.b[1]), *word = pg_dup(a, lowered + m.b[2], m.e[2] - m.b[2]);
        const char *action = NULL;
        for (int k = 0; k < 6; k++) if (!strcmp(word, from[k])) action = to[k];
        pg_val *atom = !strcmp(which, "*") ? pg_str(a, "*") : pg_isdigits(which, strlen(which)) ? pg_int(a, atol(which)) : pg_null(a);
        pg_set(a, e, "kind", pg_str(a, "standalone"));
        pg_set(a, e, "command", pg_str(a, "atom"));
        pg_set(a, e, "atom", atom);
        if (action) pg_push(a, pg_get(e, "actions") ? pg_get(e, "actions") : e->u.o[5].v, pg_str(a, action));
        if (!action || atom->t == PG_NULL) pg_push(a, e->u.o[7].v, pg_str(a, text));
        return e;
    }
    const char *rest = line, *label = NULL, *options = "";
    const size_t len = strlen(line);
    size_t id = 0;
    if (((line[0] | 32) >= 'a' && (line[0] | 32) <= 'z'))
        while (((line[id] | 32) >= 'a' && (line[id] | 32) <= 'z') || (line[id] >= '0' && line[id] <= '9') || line[id] == '_') id++;
    if (id) {
        size_t cursor = id;
        const char *group = NULL;
        if (cursor < len && line[cursor] == '(') {
            const long close = pg_balanced(line, len, cursor);
            if (close > 0) { group = pg_dup(a, line + cursor + 1, (size_t)close - 1 - cursor - 1); cursor = (size_t)close; }
        }
        const char *after = line + cursor;
        while (*after == ' ' || (*after >= 9 && *after <= 13)) after++;
        const char *name = pg_dup(a, line, id);
        char *low = pg_dup(a, line, id);
        pg_lower(low);
        static const char *const spellings[] = {"r", "b", "bond", "stretch", "a", "angle", "bend", "d", "dihedral",
            "torsion", "l", "linear", "linearbend", "x", "y", "z", "cartesian", "cart", "xcntr", "ycntr", "zcntr", "dotdiff"};
        int function = 0;
        for (int k = 0; k < 22; k++) function |= !strcmp(low, spellings[k]);
        if (*after == '=') {
            label = name;
            options = group ? group : "";
            pg_span r = pg_strip(after + 1, strlen(after + 1));
            rest = pg_dup(a, r.s, r.n);
        } else if (group && !function) {
            label = name;
            options = group;
            rest = after;
        }
    }
    pg_set(a, e, "label", label ? pg_str(a, label) : NULL);
    pg_val *opts = e->u.o[6].v, *actions = e->u.o[5].v, *unparsed = e->u.o[7].v;
    option_state(a, pg_split_items(a, options, " \t,"), opts, actions, unparsed);
    pg_val *words = pg_split_items(a, rest, NULL);
    size_t nw = pg_len(words), first = nw;
#define W(i) pg_s(pg_at(words, (i)))
    while (first > 1) {
        const char *value;
        if (is_option(a, W(first - 1))) { first--; continue; }
        if (first > 2) {
            const char *k = key_of(a, W(first - 2), &value);
            if (!strcmp(k, "onlyif") || !strcmp(k, "ifnot")) { first--; continue; }
        }
        break;
    }
    size_t head = first, from = first;
    pg_val *trailing = pg_arr(a);
    if (head == 1 && *W(0) && is_option(a, W(0)) && label && *W(0) != '(') { pg_push(a, trailing, pg_at(words, 0)); head = 0; }
    for (size_t i = from; i < nw; i++) pg_push(a, trailing, pg_at(words, i));
    option_state(a, trailing, opts, actions, unparsed);
    char *expression = "";
    for (size_t i = 0; i < head; i++) expression = pg_fmt(a, "%s%s%s", expression, i ? " " : "", W(i));
#undef W
    pg_span x = pg_strip(expression, strlen(expression));
    if (x.n) pg_set(a, e, "expression", pg_strn(a, x.s, x.n));
    return e;
}
static void walk(pg_arena *a, const gnode *t, pg_val *terms, pg_val *refs) {
    if (!t) return;
    if (t->kind == GIC_COORD) {
        const char *function = t->name;
        pg_val *atoms = pg_gic_atoms(a, t);
        if (!strcmp(function, "Cartesian")) {
            const char *component = "";
            for (size_t i = 1; i < pg_len(atoms) && !*component; i++) {
                pg_val *v = pg_at(atoms, i);
                const char *s = v->t == PG_INT ? pg_fmt(a, "%lld", (long long)pg_i(v)) : pg_s(v);
                if (pg_gic_component(s)) component = s;
            }
            function = pg_gic_component(component) ? pg_gic_component(component) : "X";
            if (atoms->n > 1) atoms->n = 1;
        }
        pg_val *o = pg_obj(a);
        pg_add(a, o, "function", pg_str(a, function));
        pg_add(a, o, "atoms", atoms);
        pg_push(a, terms, o);
    } else if (t->kind == GIC_REF) pg_push(a, refs, pg_str(a, t->name));
    if (t->kind == GIC_BIN || t->kind == GIC_NEG) { walk(a, t->left, terms, refs); walk(a, t->right, terms, refs); }
    if (t->kind == GIC_MATH) for (int i = 0; i < t->nargs; i++) walk(a, t->args[i], terms, refs);
}
static void kind_of(const char *function, const char **measure, const char **unit) {
    static const char *const f[] = {"R", "A", "D", "L", "X", "Y", "Z", "XCntr", "YCntr", "ZCntr", "DotDiff"};
    static const char *const m[] = {"bond", "angle", "dihedral", "linear-bend", "cartesian", "cartesian", "cartesian",
                                    "centroid", "centroid", "centroid", "dot-product"};
    static const char *const u[] = {"angstrom", "degree", "degree", "degree", "angstrom", "angstrom", "angstrom",
                                    "angstrom", "angstrom", "angstrom", NULL};
    for (int k = 0; k < 11; k++) if (!strcmp(function, f[k])) { *measure = m[k]; *unit = u[k]; }
}
static pg_val *describe(pg_arena *a, pg_val *e) {
    pg_val *terms = pg_arr(a), *refs = pg_arr(a);
    const char *measure = "none", *unit = NULL, *error = NULL;
    const char *expression = pg_s(pg_get(e, "expression"));
    if (!strcmp(pg_s(pg_get(e, "kind")), "coordinate") && *expression) {
        const gnode *tree = pg_gic_tree(a, expression, &error);
        if (tree) {
            walk(a, tree, terms, refs);
            if (tree->kind == GIC_COORD && terms->n) kind_of(pg_s(pg_get(pg_at(terms, 0), "function")), &measure, &unit);
            else measure = "formula";
        }
    }
    pg_add(a, e, "terms", terms);
    pg_add(a, e, "references", refs);
    pg_add(a, e, "measure", pg_str(a, measure));
    pg_add(a, e, "unit", unit ? pg_str(a, unit) : NULL);
    pg_add(a, e, "error", error ? pg_str(a, error) : NULL);
    return e;
}
pg_val *pg_gic_section(pg_arena *a, const pg_span *lines, size_t n) {
    pg_val *out = pg_arr(a);
    for (size_t i = 0; i < n; i++) {
        if (!pg_strip(lines[i].s, lines[i].n).n) continue;
        pg_val *e = pg_gic_line(a, lines[i].s, lines[i].n, (int)i + 1);
        if (!strcmp(pg_s(pg_get(e, "kind")), "coordinate")) describe(a, e);
        pg_push(a, out, e);
    }
    return out;
}
pg_val *pg_gic_problems(pg_arena *a, const pg_val *entries, long atom_count) {
    pg_val *out = pg_arr(a), *defined = pg_obj(a);
#define SAY(...) pg_push(a, out, pg_str(a, pg_fmt(a, __VA_ARGS__)))
    for (size_t i = 0; i < pg_len(entries); i++) {
        pg_val *e = pg_at(entries, i), *un = pg_get(e, "unparsed");
        const long line = (long)pg_i(pg_get(e, "line"));
        if (!strcmp(pg_s(pg_get(e, "kind")), "standalone")) {
            pg_val *atom = pg_get(e, "atom");
            if (atom && atom->t == PG_INT && (pg_i(atom) < 1 || pg_i(atom) > atom_count))
                SAY("line %ld: atom %lld is not in the molecule", line, (long long)pg_i(atom));
        } else {
            pg_val *terms = pg_get(e, "terms"), *refs = pg_get(e, "references");
            for (size_t t = 0; t < pg_len(terms); t++) {
                pg_val *atoms = pg_get(pg_at(terms, t), "atoms");
                for (size_t k = 0; k < pg_len(atoms); k++) {
                    pg_val *x = pg_at(atoms, k);
                    if (x->t == PG_INT && (pg_i(x) < 1 || pg_i(x) > atom_count))
                        SAY("line %ld: atom %lld is not in the molecule", line, (long long)pg_i(x));
                }
            }
            for (size_t k = 0; k < pg_len(refs); k++)
                if (!pg_get(defined, pg_s(pg_at(refs, k)))) SAY("line %ld: %s is used before its definition", line, pg_s(pg_at(refs, k)));
            if (pg_get(e, "error")) SAY("line %ld: %s", line, pg_s(pg_get(e, "error")));
            if (*pg_s(pg_get(e, "label"))) {
                const char *label = pg_s(pg_get(e, "label"));
                char *low = pg_dup(a, label, strlen(label));
                pg_lower(low);
                pg_set(a, defined, low, pg_bool(a, 1));
            }
        }
        for (size_t k = 0; k < pg_len(un); k++) SAY("line %ld: option '%s' is not understood", line, pg_s(pg_at(un, k)));
    }
    return out;
}
/* NaN marks a formula that cannot be evaluated */
static double eval(pg_arena *a, const gnode *t, const pg_val *values, const double *xyz, int natom) {
    switch (t->kind) {
    case GIC_NUM: return t->value;
    case GIC_REF: return pg_f(pg_get(values, t->name));
    case GIC_NEG: return -eval(a, t->left, values, xyz, natom);
    case GIC_MATH: {
        const double x = eval(a, t->args[0], values, xyz, natom);
        if (t->nargs != 1) return NAN;
        if (!strcmp(t->name, "sqrt")) return sqrt(x);
        if (!strcmp(t->name, "exp")) { const double r = exp(x); return isfinite(r) ? r : NAN; }
        if (!strcmp(t->name, "sin")) return sin(x);
        if (!strcmp(t->name, "cos")) return cos(x);
        if (!strcmp(t->name, "tan")) return tan(x);
        return acos(x);
    }
    case GIC_COORD: {
        pg_val *list = pg_gic_atoms(a, t);
        const char *function = t->name;
        if (!strcmp(function, "Cartesian")) {
            pg_val *c = pg_at(list, 1);
            const char *s = !c ? "X" : c->t == PG_INT ? pg_fmt(a, "%lld", (long long)pg_i(c)) : pg_s(c);
            function = pg_gic_component(s) ? pg_gic_component(s) : s;
            if (list->n > 1) list->n = 1;
        }
        int *atoms = pg_alloc(a, (pg_len(list) + 1) * sizeof(int));
        for (size_t i = 0; i < pg_len(list); i++) {
            if (pg_at(list, i)->t != PG_INT) return NAN;
            atoms[i] = (int)pg_i(pg_at(list, i));
        }
        return pg_measure(function, atoms, (int)pg_len(list), xyz, natom);
    }
    default: break;
    }
    const double l = eval(a, t->left, values, xyz, natom), r = eval(a, t->right, values, xyz, natom);
    switch (t->op) {
    case '+': return l + r;
    case '-': return l - r;
    case '*': return l * r;
    case '/': return r == 0 ? NAN : l / r;
    default: { const double p = pow(l, r); return isfinite(p) ? p : NAN; }
    }
}
pg_val *pg_gic_values(pg_arena *a, const pg_val *entries, const double *xyz, int natom) {
    pg_val *values = pg_obj(a);
    double *bohr = pg_alloc(a, (size_t)(3 * natom + 1) * sizeof(double));
    for (int i = 0; i < 3 * natom; i++) bohr[i] = xyz[i] * (1.0 / PG_BOHR_ANGSTROM);
    for (size_t i = 0; i < pg_len(entries); i++) {
        pg_val *e = pg_at(entries, i);
        const char *expression = pg_s(pg_get(e, "expression")), *label = pg_s(pg_get(e, "label")), *error;
        if (strcmp(pg_s(pg_get(e, "kind")), "coordinate") || !*expression || !*label || pg_get(e, "error")) continue;
        const gnode *tree = pg_gic_tree(a, expression, &error);
        if (!tree) continue;
        const double v = eval(a, tree, values, bohr, natom);
        if (isnan(v)) continue;
        char *low = pg_dup(a, label, strlen(label));
        pg_lower(low);
        pg_set(a, values, low, pg_num(a, v));
    }
    return values;
}
pg_val *pg_gic_merge(pg_arena *a, const pg_val *entries, const pg_val *table) {
    pg_val *labeled = pg_obj(a), *out = pg_arr(a);
    for (size_t i = 0; i < pg_len(entries); i++) {
        pg_val *e = pg_at(entries, i);
        const char *label = pg_s(pg_get(e, "label"));
        if (strcmp(pg_s(pg_get(e, "kind")), "coordinate") || !*label) continue;
        char *low = pg_dup(a, label, strlen(label));
        pg_lower(low);
        pg_set(a, labeled, low, e);
    }
    for (size_t r = 0; r < pg_len(table); r++) {
        pg_val *row = pg_at(table, r);
        const char *name = pg_s(pg_get(row, "name"));
        char *low = pg_dup(a, name, strlen(name));
        pg_lower(low);
        pg_val *e = pg_get(labeled, low), *o = pg_obj(a);
        pg_merge(a, o, row);
        static const char *const keys[] = {"expression", "measure", "unit", "actions", "options"};
        for (int k = 0; k < 5; k++) pg_set(a, o, keys[k], e ? pg_get(e, keys[k]) : NULL);
        pg_push(a, out, o);
    }
    return out;
}
