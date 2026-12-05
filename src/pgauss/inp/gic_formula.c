/* Recursive-descent reader of a GIC formula into a small tree. */
#include "gic.h"
#include <math.h>
#include <stdlib.h>
#include <strings.h>

static const struct { const char *spelling, *function; } _functions[] = {
    {"r", "R"}, {"b", "R"}, {"bond", "R"}, {"stretch", "R"}, {"a", "A"}, {"angle", "A"}, {"bend", "A"}, {"d", "D"},
    {"dihedral", "D"}, {"torsion", "D"}, {"l", "L"}, {"linear", "L"}, {"linearbend", "L"}, {"x", "X"}, {"y", "Y"},
    {"z", "Z"}, {"cartesian", "Cartesian"}, {"cart", "Cartesian"}, {"xcntr", "XCntr"}, {"ycntr", "YCntr"},
    {"zcntr", "ZCntr"}, {"dotdiff", "DotDiff"}};
static const char *const _math[] = {"sqrt", "exp", "sin", "cos", "tan", "arccos"};

typedef struct { pg_arena *a; const char **tok; int n, pos; const char *error; int depth; } gp;
static int isd(char c) { return c >= '0' && c <= '9'; }
static int isa(char c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
static int tokenize(gp *p, const char *s) {
    size_t len = strlen(s);
    while (len && (s[len - 1] == ' ' || (s[len - 1] >= 9 && s[len - 1] <= 13))) len--;
    p->tok = pg_alloc(p->a, (len + 1) * sizeof(char *));
    const char *c = s, *end = s + len;
    while (c < end) {
        while (c < end && (*c == ' ' || (*c >= 9 && *c <= 13))) c++;
        const char *b = c;
        if (isd(*c) || (*c == '.' && isd(c[1]))) {
            while (isd(*c)) c++;
            if (*c == '.' ) { c++; while (isd(*c)) c++; }
            if (*c && strchr("eEdD", *c)) {
                const char *q = c + 1;
                if (*q == '-' || *q == '+') q++;
                if (isd(*q)) { while (isd(*q)) q++; c = q; }
            }
        } else if (isa(*c) || *c == '_') {
            while (isa(*c) || isd(*c) || *c == '_') c++;
        } else if (c[0] == '*' && c[1] == '*') c += 2;
        else if (*c && strchr("-+*/^(),", *c)) c++;
        else {
            p->error = pg_fmt(p->a, "Unreadable formula text at '%s'", b);
            return 0;
        }
        p->tok[p->n++] = pg_dup(p->a, b, (size_t)(c - b));
    }
    return 1;
}
static const char *peek(gp *p) { return p->pos < p->n ? p->tok[p->pos] : NULL; }
static const char *take(gp *p, const char *expected) {
    const char *t = peek(p);
    if (p->error) return "";
    if (!t || (expected && strcmp(t, expected))) {
        p->error = pg_fmt(p->a, "Expected %s%s%s but found %s%s%s", expected ? "'" : "", expected ? expected : "None",
                          expected ? "'" : "", t ? "'" : "", t ? t : "None", t ? "'" : "");
        return "";
    }
    p->pos++;
    return t;
}
static int is_(gp *p, const char *s) { const char *t = peek(p); return !p->error && t && !strcmp(t, s); }
static gnode *node(gp *p, int kind) { gnode *n = pg_alloc(p->a, sizeof(*n)); n->kind = kind; return n; }
static gnode *expr(gp *p);
static gnode *bin(gp *p, char op, gnode *l, gnode *r) {
    gnode *n = node(p, GIC_BIN);
    n->op = op; n->left = l; n->right = r;
    return n;
}
static gnode *unary(gp *p);
static gnode *atom(gp *p) {
    const char *t = take(p, NULL);
    if (p->error) return node(p, GIC_NUM);
    if (!strcmp(t, "(")) {
        gnode *n = expr(p);
        take(p, ")");
        return n;
    }
    if (isd(*t) || *t == '.') {
        gnode *n = node(p, GIC_NUM);
        n->value = pg_pf(t, strlen(t));
        return n;
    }
    if (!isa(*t) && *t != '_') {
        p->error = pg_fmt(p->a, "Unexpected '%s'", t);
        return node(p, GIC_NUM);
    }
    char *name = pg_dup(p->a, t, strlen(t));
    pg_lower(name);
    if (!is_(p, "(")) {
        gnode *n = node(p, GIC_REF);
        n->name = name;
        return n;
    }
    take(p, "(");
    for (size_t k = 0; k < sizeof(_functions) / sizeof(*_functions); k++) {
        if (strcmp(name, _functions[k].spelling)) continue;
        gnode *n = node(p, GIC_COORD);
        n->name = _functions[k].function;
        n->text = pg_alloc(p->a, (size_t)(p->n + 1) * sizeof(char *));
        int depth = 1;
        char *cur = pg_alloc(p->a, 1);
        while (depth && !p->error) {
            const char *part = take(p, NULL);
            depth += !strcmp(part, "(") - !strcmp(part, ")");
            if (depth == 0 || (!strcmp(part, ",") && depth == 1)) {
                n->text[n->nargs++] = cur;
                cur = pg_alloc(p->a, 1);
            } else cur = pg_fmt(p->a, "%s%s", cur, part);
        }
        return n;
    }
    gnode **args = pg_alloc(p->a, (size_t)(p->n + 1) * sizeof(*args));
    int na = 0;
    args[na++] = expr(p);
    while (is_(p, ",")) { take(p, NULL); args[na++] = expr(p); }
    take(p, ")");
    for (int k = 0; k < 6; k++)
        if (!strcmp(name, _math[k])) {
            gnode *n = node(p, GIC_MATH);
            n->name = _math[k]; n->args = args; n->nargs = na;
            return n;
        }
    if (!p->error) p->error = pg_fmt(p->a, "Unknown function '%s'", t);
    return node(p, GIC_NUM);
}
static gnode *unary(gp *p) {
    if (++p->depth > 200) { p->error = "Formula nested too deeply"; return node(p, GIC_NUM); }
    gnode *out;
    if (is_(p, "-") || is_(p, "+")) {
        const char *sign = take(p, NULL);
        gnode *operand = unary(p);
        if (*sign == '-') { out = node(p, GIC_NEG); out->left = operand; }
        else out = operand;
    } else {
        out = atom(p);
        if (is_(p, "**") || is_(p, "^")) {
            take(p, NULL);
            out = bin(p, '^', out, unary(p));
        }
    }
    p->depth--;
    return out;
}
static gnode *term(gp *p) {
    gnode *n = unary(p);
    while (is_(p, "*") || is_(p, "/")) {
        const char op = *take(p, NULL);
        n = bin(p, op, n, unary(p));
    }
    return n;
}
static gnode *expr(gp *p) {
    gnode *n = term(p);
    while (is_(p, "+") || is_(p, "-")) {
        const char op = *take(p, NULL);
        n = bin(p, op, n, term(p));
    }
    return n;
}
gnode *pg_gic_tree(pg_arena *a, const char *expression, const char **error) {
    gp p = {a, NULL, 0, 0, NULL, 0};
    char *s = pg_dup(a, expression, strlen(expression));
    for (char *c = s; *c; c++) *c = *c == '[' || *c == '{' ? '(' : *c == ']' || *c == '}' ? ')' : *c;
    gnode *tree = NULL;
    if (tokenize(&p, s)) {
        tree = expr(&p);
        if (!p.error && peek(&p)) p.error = pg_fmt(a, "Unexpected '%s' after the formula", peek(&p));
    }
    *error = p.error;
    return p.error ? NULL : tree;
}
const char *pg_gic_component(const char *t) {
    static const char *const keys[] = {"-1", "1", "X", "-2", "2", "Y", "-3", "3", "Z"};
    static const char *const comp[] = {"X", "Y", "Z"};
    for (int k = 0; k < 9; k++) if (!strcmp(t, keys[k])) return comp[k / 3];
    return NULL;
}
pg_val *pg_gic_atoms(pg_arena *a, const gnode *call) {
    pg_val *out = pg_arr(a);
    for (int i = 0; i < call->nargs; i++) {
        pg_span s = pg_strip(call->text[i], strlen(call->text[i]));
        if (!s.n) continue;
        const char *t = pg_dup(a, s.s, s.n);
        const size_t d = strspn(t, "0123456789");
        if (d && t[d] == '-' && pg_isdigits(t + d + 1, s.n - d - 1)) {
            for (long k = atol(t), hi = atol(t + d + 1), c = 0; k <= hi && c < 100000; k++, c++) pg_push(a, out, pg_int(a, k));
        } else if (*t != '+' && pg_isint(t, s.n)) pg_push(a, out, pg_int(a, atol(t)));
        else {
            char *u = pg_dup(a, t, s.n);
            for (char *c = u; *c; c++) if (*c >= 'a' && *c <= 'z') *c -= 32;
            pg_push(a, out, pg_str(a, strcmp(t, "*") ? u : "*"));
        }
    }
    return out;
}
