/* gentbl: compiles the TOML catalogues in data/ into the C tables of pg_tbl.h.
 * Usage: gentbl out.c catalogue.toml lines-core.toml ... lines-generic.toml (rules are tried in this order). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { POOL = 1 << 23, NODES = 1 << 16 };
static char pool[POOL];
static size_t used;
typedef struct node { int kind; const char *key, *str; long num; struct node *child, *next, *tail; } node;
enum { T_STR, T_INT, T_ARR, T_TAB };
static node nodes[NODES];
static int nnodes;
static const char *p, *file;

static void die(const char *what) {
    fprintf(stderr, "gentbl: %s: %s near %.40s\n", file, what, p);
    exit(1);
}
static node *mk(int kind, const char *key) {
    if (nnodes >= NODES) die("too many values");
    node *n = &nodes[nnodes++];
    n->kind = kind;
    n->key = key;
    return n;
}
static void put(node *parent, node *child) {
    if (parent->tail) parent->tail->next = child; else parent->child = child;
    parent->tail = child;
}
static node *find(const node *t, const char *key) {
    for (node *c = t ? t->child : NULL; c; c = c->next) if (c->key && !strcmp(c->key, key)) return c;
    return NULL;
}
static void push_char(char c) {
    if (used >= POOL) die("pool full");
    pool[used++] = c;
}
static void skip(int newlines) {
    for (;;) {
        while (*p == ' ' || *p == '\t' || (newlines && (*p == '\n' || *p == '\r'))) p++;
        if (*p != '#') return;
        while (*p && *p != '\n') p++;
        if (!newlines) return;
    }
}
static const char *string(void) {
    const char q = *p;
    const int multi = p[1] == q && p[2] == q;
    const char *out = pool + used;
    p += multi ? 3 : 1;
    if (multi && *p == '\n') p++;
    for (;;) {
        if (!*p) die("unterminated string");
        if (*p == q && (!multi || (p[1] == q && p[2] == q && p[3] != q))) break;
        if (q == '"' && *p == '\\') {
            p++;
            const char e = *p++;
            if (e == 'n') push_char('\n');
            else if (e == 't') push_char('\t');
            else if (e == '"' || e == '\\') push_char(e);
            else if (e == '\n') while (*p == ' ' || *p == '\n' || *p == '\t') p++;
            else die("unsupported escape");
            continue;
        }
        push_char(*p++);
    }
    p += multi ? 3 : 1;
    push_char(0);
    return out;
}
static const char *key(void) {
    const char *out = pool + used;
    if (*p == '"' || *p == '\'') return string();
    while (*p && !strchr(" \t=].}\n", *p)) push_char(*p++);
    push_char(0);
    return out;
}
static node *value(const char *k) {
    if (*p == '"' || *p == '\'') {
        node *n = mk(T_STR, k);
        n->str = string();
        return n;
    }
    if (*p == '[') {
        node *n = mk(T_ARR, k);
        for (p++;;) {
            skip(1);
            if (*p == ']') break;
            put(n, value(NULL));
            skip(1);
            if (*p == ',') p++;
            else if (*p != ']') die("expected , or ]");
        }
        p++;
        return n;
    }
    if (*p == '{') {
        node *n = mk(T_TAB, k);
        for (p++;;) {
            skip(0);
            if (*p == '}') break;
            const char *name = key();
            skip(0);
            if (*p != '=') die("expected =");
            p++;
            skip(0);
            put(n, value(name));
            skip(0);
            if (*p == ',') p++;
        }
        p++;
        return n;
    }
    node *n = mk(T_INT, k);
    if (!strncmp(p, "true", 4)) { n->num = 1; p += 4; }
    else if (!strncmp(p, "false", 5)) p += 5;
    else {
        char *end;
        n->num = strtol(p, &end, 10);
        if (end == p) die("unreadable value");
        p = end;
    }
    return n;
}
static node *child_table(node *t, const char *name) {
    node *c = find(t, name);
    if (!c) { c = mk(T_TAB, name); put(t, c); }
    if (c->kind == T_ARR) return c->tail;
    return c;
}
static void parse(const char *text, node *root) {
    node *table = root;
    p = text;
    for (;;) {
        skip(1);
        if (!*p) return;
        if (*p == '[') {
            const int array = p[1] == '[';
            p += array ? 2 : 1;
            table = root;
            for (;;) {
                skip(0);
                const char *name = key();
                skip(0);
                if (*p == '.') { p++; table = child_table(table, name); continue; }
                if (array) {
                    node *list = find(table, name);
                    if (!list) { list = mk(T_ARR, name); put(table, list); }
                    table = mk(T_TAB, NULL);
                    put(list, table);
                } else table = child_table(table, name);
                break;
            }
            while (*p == ']') p++;
            continue;
        }
        const char *name = key();
        skip(0);
        if (*p != '=') die("expected =");
        p++;
        skip(0);
        put(table, value(name));
    }
}
static node *load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "gentbl: cannot read %s\n", path); exit(1); }
    static char text[1 << 21];
    const size_t n = fread(text, 1, sizeof(text) - 1, f);
    fclose(f);
    text[n] = 0;
    file = path;
    node *root = mk(T_TAB, NULL);
    parse(text, root);
    return root;
}
static void cstr(FILE *o, const node *v) {
    if (!v) { fputs("0", o); return; }
    fputc('"', o);
    int column = 0;
    for (const unsigned char *s = (const unsigned char *)v->str; *s; s++, column++) {
        if (column > 100) { fputs("\"\n    \"", o); column = 0; }
        if (*s == '"' || *s == '\\') fprintf(o, "\\%c", *s);
        else if (*s < 32 || *s >= 127) fprintf(o, "\\%03o", *s);
        else if (*s == '?') fputs("\\?", o);
        else fputc(*s, o);
    }
    fputc('"', o);
}
static void list(FILE *o, const char *name, int index, const node *v) {
    fprintf(o, "static const char *const %s%d[] = {", name, index);
    if (v && v->kind == T_STR) { cstr(o, v); fputs(", ", o); }
    else for (node *c = v ? v->child : NULL; c; c = c->next) { cstr(o, c); fputs(", ", o); }
    fputs("0};\n", o);
}
static void pairs(FILE *o, const char *name, const node *t) {
    fprintf(o, "const pg_codepat %s[] = {\n", name);
    for (node *c = t ? t->child : NULL; c; c = c->next) {
        node k = {T_STR, 0, c->key, 0, 0, 0, 0};
        fputs("    {", o); cstr(o, &k); fputs(", ", o); cstr(o, c); fputs("},\n", o);
    }
    fputs("    {0, 0}};\n", o);
}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: gentbl out.c catalogue.toml lines.toml...\n"); return 2; }
    FILE *o = fopen(argv[1], "w");
    if (!o) return 1;
    fputs("/* generated by gentbl from data/; do not edit */\n#include \"pgauss/pg_tbl.h\"\n\n", o);
    const node *cat = load(argv[2]);
    fputs("const char *const pg_tbl_sections[] = {\n", o);
    for (node *c = find(cat, "sections")->child; c; c = c->next) { fputs("    ", o); cstr(o, c); fputs(",\n", o); }
    fputs("    0};\n", o);
    pairs(o, "pg_tbl_errors", find(cat, "errors"));
    const node *warnings = find(cat, "warnings");
    pairs(o, "pg_tbl_warn_gaussian", find(warnings, "gaussian"));
    pairs(o, "pg_tbl_warn_runflow", find(warnings, "runflow"));
    const node *coverage = find(cat, "coverage");
    int k = 0;
    for (node *c = coverage->child; c; c = c->next, k++) list(o, "req", k, find(c, "requested"));
    fputs("const pg_cover pg_tbl_coverage[] = {\n", o);
    k = 0;
    for (node *c = coverage->child; c; c = c->next, k++) {
        const node *records = find(c, "records");
        node name = {T_STR, 0, c->key, 0, 0, 0, 0};
        fputs("    {", o); cstr(o, &name); fputs(", ", o);
        cstr(o, records->child); fputs(", ", o);
        cstr(o, records->child->next); fputs(", ", o);
        cstr(o, find(c, "heading"));
        fprintf(o, ", req%d},\n", k);
    }
    fputs("    {0, 0, 0, 0, 0}};\n", o);

    node *rules[4096];
    int n = 0;
    for (int f = 3; f < argc; f++) {
        const node *t = load(argv[f]);
        if (f == 3) pairs(o, "pg_tbl_reasons", find(t, "reasons"));
        const node *r = find(t, "rule");
        for (node *c = r ? r->child : NULL; c && n < 4096; c = c->next) rules[n++] = c;
    }
    for (int i = 0; i < n; i++) {
        list(o, "fld", i, find(rules[i], "field"));
        list(o, "unt", i, find(rules[i], "until"));
        for (int q = 0; q < i; q++)
            if (!strcmp(find(rules[q], "id")->str, find(rules[i], "id")->str)) {
                fprintf(stderr, "gentbl: rule %s is defined twice\n", find(rules[i], "id")->str);
                return 1;
            }
        if (!find(rules[i], "field") == !find(rules[i], "ignore")) {
            fprintf(stderr, "gentbl: rule %s needs one field or one reason\n", find(rules[i], "id")->str);
            return 1;
        }
    }
    fputs("const pg_rule pg_tbl_rules[] = {\n", o);
    for (int i = 0; i < n; i++) {
        const node *r = rules[i], *epi = find(r, "epilogue"), *within = find(r, "within"), *joined = find(r, "joined");
        fputs("    {", o);
        const char *const strs[] = {"id", "start", "ignore", "rows"};
        for (int s = 0; s < 4; s++) { cstr(o, find(r, strs[s])); fputs(", ", o); }
        fprintf(o, "fld%d, unt%d, ", i, i);
        cstr(o, find(r, "skip")); fputs(", ", o);
        cstr(o, find(r, "ahead")); fputs(", ", o);
        cstr(o, find(r, "repeat")); fputs(", ", o);
        cstr(o, find(epi, "until")); fputs(", ", o);
        cstr(o, find(epi, "ignore"));
        fprintf(o, ", %ld, %ld},\n", within ? within->num : 0, joined ? joined->num : 0);
    }
    fprintf(o, "};\nconst int pg_tbl_nrules = %d;\n", n);
    return fclose(o) ? 1 : 0;
}
