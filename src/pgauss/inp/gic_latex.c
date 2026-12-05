/* A GIC formula in LaTeX. */
#include "gic.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* the shortest decimal that reads back, written as Python writes a float */
static const char *shortest(pg_arena *a, double v) {
    char b[40];
    int p = 1;
    for (; p <= 17; p++) {
        snprintf(b, sizeof(b), "%.*e", p - 1, v);
        if (strtod(b, NULL) == v) break;
    }
    const int ex = atoi(strchr(b, 'e') + 1);
    if (ex >= -4 && ex < 16) {
        const int dec = p - 1 - ex;
        return pg_fmt(a, "%.*f", dec > 0 ? dec : 1, v);
    }
    char *e = strchr(b, 'e');
    return pg_fmt(a, "%.*s\\times 10^{%d}", (int)(e - b), b, ex);
}
static const char *number(pg_arena *a, double v) {
    if (isfinite(v) && v == floor(v) && fabs(v) < 1e15) return pg_fmt(a, "%lld", (long long)v);
    return shortest(a, v);
}
static const char *symbol(pg_arena *a, const char *name) {
    if (strlen(name) == 1) return name;
    char *out = pg_alloc(a, 2 * strlen(name) + 16), *q = out;
    q = stpcpy(q, "\\mathrm{");
    for (const char *p = name; *p; p++) { if (*p == '_') *q++ = '\\'; *q++ = *p; }
    *q++ = '}';
    return out;
}
typedef struct { pg_arena *a; const char *expression; } ctx;
/* the spelling of a lower-case label as the formula writes it (the last one) */
static const char *original(ctx *c, const char *name) {
    const char *found = name, *p = c->expression;
    const size_t n = strlen(name);
    while (*p) {
        if (((*p | 32) >= 'a' && (*p | 32) <= 'z') || *p == '_') {
            const char *b = p;
            while (((*p | 32) >= 'a' && (*p | 32) <= 'z') || *p == '_' || (*p >= '0' && *p <= '9')) p++;
            if ((size_t)(p - b) == n && !strncasecmp(b, name, n)) found = pg_dup(c->a, b, n);
        } else p++;
    }
    return found;
}
static const char *latex(ctx *c, const gnode *t);
static const char *grouped(ctx *c, const gnode *n, const char *ops, int negative) {
    const char *text = latex(c, n);
    const int wrap = (n->kind == GIC_BIN && strchr(ops, n->op)) || (negative && n->kind == GIC_NEG);
    return wrap ? pg_fmt(c->a, "\\left(%s\\right)", text) : text;
}
static const char *atom_list(ctx *c, const char *const *args, int n) {
    const char *out = "";
    int first = 1;
    for (int i = 0; i < n; i++) {
        pg_span s = pg_strip(args[i], strlen(args[i]));
        if (!s.n) continue;
        char *t = pg_dup(c->a, s.s, s.n);
        const char *w = t;
        if (!strcmp(t, "*")) w = "\\ast";
        else {
            char *d = t + 1;
            for (; *d; d++)
                if (*d == '-' && d[-1] >= '0' && d[-1] <= '9' && d[1] >= '0' && d[1] <= '9') {
                    w = pg_fmt(c->a, "%.*s\\text{\xe2\x80\x93}%s", (int)(d - t), t, d + 1);
                    break;
                }
        }
        out = pg_fmt(c->a, "%s%s%s", out, first ? "" : ",", w);
        first = 0;
    }
    return out;
}
static const char *latex(ctx *c, const gnode *t) {
    pg_arena *a = c->a;
    switch (t->kind) {
    case GIC_NUM: return number(a, t->value);
    case GIC_REF: {
        const char *name = original(c, t->name);
        size_t n = strlen(name), k = n;
        while (k && name[k - 1] >= '0' && name[k - 1] <= '9') k--;
        if (k < n && k && !(name[k - 1] >= '0' && name[k - 1] <= '9'))
            return pg_fmt(a, "%s_{%s}", symbol(a, pg_dup(a, name, k)), name + k);
        return symbol(a, name);
    }
    case GIC_NEG: return pg_fmt(a, "-%s", grouped(c, t->left, "+-", 0));
    case GIC_MATH: {
        const char *args = latex(c, t->args[0]);
        if (!strcmp(t->name, "sqrt")) return pg_fmt(a, "\\sqrt{%s}", args);
        for (int i = 1; i < t->nargs; i++) args = pg_fmt(a, "%s, %s", args, latex(c, t->args[i]));
        return pg_fmt(a, "\\%s\\left(%s\\right)", t->name, args);
    }
    case GIC_COORD: {
        const char *function = t->name;
        const char *const *args = t->text;
        int nargs = t->nargs, n = 0;
        const char *atoms[4];
        for (int i = 0; i < nargs; i++) {
            pg_span s = pg_strip(args[i], strlen(args[i]));
            if (s.n) { if (n < 4) atoms[n] = pg_dup(a, s.s, s.n); n++; }
        }
        if (!strcmp(function, "DotDiff") && n == 4)
            return pg_fmt(a, "\\left(\\mathbf{r}_{%s}-\\mathbf{r}_{%s}\\right)\\cdot\\left(\\mathbf{r}_{%s}-\\mathbf{r}_{%s}\\right)",
                          atoms[0], atoms[1], atoms[2], atoms[3]);
        if (!strcmp(function, "Cartesian")) {
            pg_val *list = pg_gic_atoms(a, t);
            function = "X";
            for (size_t i = 1; i < pg_len(list); i++) {
                pg_val *v = pg_at(list, i);
                const char *s = v->t == PG_INT ? pg_fmt(a, "%lld", (long long)pg_i(v)) : pg_s(v);
                if (pg_gic_component(s)) { function = pg_gic_component(s); break; }
            }
            nargs = nargs > 1 ? 1 : nargs;
        }
        const char *list = atom_list(c, args, nargs);
        return *list ? pg_fmt(a, "%s(%s)", symbol(a, function), list) : symbol(a, function);
    }
    default: break;
    }
    const gnode *l = t->left, *r = t->right;
    if (t->op == '/') return pg_fmt(a, "\\frac{%s}{%s}", latex(c, l), latex(c, r));
    if (t->op == '^') {
        const char *base = latex(c, l);
        if (l->kind == GIC_BIN || l->kind == GIC_NEG || (l->kind == GIC_NUM && l->value < 0))
            base = pg_fmt(a, "\\left(%s\\right)", base);
        return pg_fmt(a, "%s^{%s}", base, latex(c, r));
    }
    if (t->op == '+' || t->op == '-')
        return pg_fmt(a, "%s%c%s", latex(c, l), t->op, grouped(c, r, t->op == '-' ? "+-" : "", 1));
    return pg_fmt(a, "%s\\cdot %s", grouped(c, l, "+-", 0), grouped(c, r, "+-", 1));
}
const char *pg_gic_latex(pg_arena *a, const char *expression) {
    const char *error;
    const gnode *tree = pg_gic_tree(a, expression, &error);
    ctx c = {a, expression};
    return tree ? latex(&c, tree) : NULL;
}
