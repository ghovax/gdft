#include "re.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *pg_re_pool(pg_re *r, size_t n) { return pg_alloc(r->arena, n); }
#define pool pg_re_pool
typedef struct { const char *p; pg_re *r; int err; } parser;
static ast *mk(parser *ps, int t) { (void)ps; ast *a = pg_alloc(pg_tmp(), sizeof(*a)); a->t = t; return a; }
static void kid(parser *ps, ast *a, ast *k) {
    (void)ps;
    if (a->nk == a->cap) {
        int cap = a->cap ? a->cap * 2 : 4;
        ast **n = pg_alloc_raw(pg_tmp(), (size_t)cap * sizeof(*n));
        if (a->nk) memcpy(n, a->k, (size_t)a->nk * sizeof(*n));
        a->k = n; a->cap = cap;
    }
    a->k[a->nk++] = k;
}
static void set_range(cset *s, int a, int b) { for (int c = a; c <= b; c++) add(s, (unsigned char)c); }
static int escape_set(char e, cset *s) {
    cset t = {{0}};
    switch (e) {
    case 'd': case 'D': set_range(&t, '0', '9'); break;
    case 's': case 'S': add(&t, ' '); set_range(&t, 9, 13); break;
    case 'w': case 'W': set_range(&t, '0', '9'); set_range(&t, 'a', 'z'); set_range(&t, 'A', 'Z'); add(&t, '_');
        set_range(&t, 128, 255); break;
    default: return 0;
    }
    if (e == 'D' || e == 'S' || e == 'W') for (int i = 0; i < 32; i++) t.b[i] = (unsigned char)~t.b[i];
    for (int i = 0; i < 32; i++) s->b[i] |= t.b[i];
    return 1;
}
static int hexv(char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }
static int esc_char(parser *ps) {
    char e = *ps->p++;
    switch (e) {
    case 'n': return '\n';
    case 't': return '\t';
    case 'r': return '\r';
    case 'f': return '\f';
    case 'v': return '\v';
    case 'x': { int v = hexv(ps->p[0]) * 16 + hexv(ps->p[1]); ps->p += 2; return v; }
    default: return (unsigned char)e;
    }
}
static ast *p_alt(parser *ps);
static ast *p_class(parser *ps) {
    ast *a = mk(ps, A_SET);
    int neg = 0, first = 1;
    if (*ps->p == '^') { neg = 1; ps->p++; }
    while (*ps->p && (*ps->p != ']' || first)) {
        first = 0;
        int c;
        if (*ps->p == '\\') {
            ps->p++;
            if (escape_set(*ps->p, &a->set)) { ps->p++; continue; }
            c = esc_char(ps);
        } else c = (unsigned char)*ps->p++;
        if (*ps->p == '-' && ps->p[1] && ps->p[1] != ']') {
            ps->p++;
            int d = *ps->p == '\\' ? (ps->p++, esc_char(ps)) : (unsigned char)*ps->p++;
            set_range(&a->set, c, d);
        } else add(&a->set, (unsigned char)c);
    }
    if (*ps->p != ']') ps->err = 1; else ps->p++;
    if (ps->r->flags & PG_RE_I)
        for (int c = 'a'; c <= 'z'; c++) if (has(&a->set, (unsigned char)c) || has(&a->set, (unsigned char)(c - 32))) {
            add(&a->set, (unsigned char)c); add(&a->set, (unsigned char)(c - 32));
        }
    if (neg) for (int i = 0; i < 32; i++) a->set.b[i] = (unsigned char)~a->set.b[i];
    return a;
}
static ast *lit(parser *ps, int c) {
    if ((ps->r->flags & PG_RE_I) && ((c | 32) >= 'a' && (c | 32) <= 'z')) {
        ast *a = mk(ps, A_SET);
        add(&a->set, (unsigned char)(c | 32)); add(&a->set, (unsigned char)(c & ~32));
        a->c = (unsigned char)(c | 32);
        return a;
    }
    ast *a = mk(ps, A_LIT);
    a->c = (unsigned char)c;
    return a;
}
static ast *p_atom(parser *ps) {
    char c = *ps->p++;
    ast *a;
    switch (c) {
    case '.':
        a = mk(ps, A_SET);
        memset(a->set.b, 0xff, 32);
        if (!(ps->r->flags & PG_RE_S)) a->set.b['\n' >> 3] &= (unsigned char)~(1 << ('\n' & 7));
        return a;
    case '^': return mk(ps, A_BOL);
    case '$': return mk(ps, A_EOL);
    case '[': return p_class(ps);
    case '(': {
        int capture = 1, look = 0, neg = 0, behind = 0;
        if (*ps->p == '?') {
            ps->p++;
            if (*ps->p == ':') { ps->p++; capture = 0; }
            else if (*ps->p == '=') { ps->p++; look = 1; }
            else if (*ps->p == '!') { ps->p++; look = neg = 1; }
            else if (*ps->p == '<' && (ps->p[1] == '=' || ps->p[1] == '!')) { look = behind = 1; neg = ps->p[1] == '!'; ps->p += 2; }
            else if (*ps->p == 'P') { while (*ps->p && *ps->p != '>') ps->p++; if (*ps->p) ps->p++; }
            else ps->err = 1;
        }
        int g = 0;
        if (!look && capture) { g = ++ps->r->ngrp; if (g >= PG_RE_MAXG) ps->err = 1; }
        ast *body = p_alt(ps);
        if (*ps->p != ')') ps->err = 1; else ps->p++;
        if (look) { a = mk(ps, A_LOOK); a->neg = neg; a->behind = behind; }
        else if (capture) { a = mk(ps, A_GRP); a->grp = g; }
        else return body;
        kid(ps, a, body);
        return a;
    }
    case '\\': {
        char e = *ps->p;
        if (e == 'b') { ps->p++; return mk(ps, A_WB); }
        if (e == 'B') { ps->p++; return mk(ps, A_NWB); }
        if (e == 'A') { ps->p++; return mk(ps, A_SOS); }
        if (e == 'Z') { ps->p++; return mk(ps, A_EOS); }
        if (e >= '1' && e <= '9') { ps->p++; a = mk(ps, A_BREF); a->grp = e - '0'; return a; }
        a = mk(ps, A_SET);
        if (escape_set(e, &a->set)) { ps->p++; return a; }
        return lit(ps, esc_char(ps));
    }
    default:
        if ((unsigned char)c >= 0xc0) { /* one UTF-8 character is one atom */
            a = mk(ps, A_SEQ);
            kid(ps, a, lit(ps, (unsigned char)c));
            while (((unsigned char)*ps->p & 0xc0) == 0x80) kid(ps, a, lit(ps, (unsigned char)*ps->p++));
            return a;
        }
        return lit(ps, (unsigned char)c);
    }
}
static ast *p_seq(parser *ps) {
    ast *s = mk(ps, A_SEQ);
    while (*ps->p && *ps->p != '|' && *ps->p != ')' && !ps->err) {
        ast *a = p_atom(ps);
        int min = -1, max = -1;
        char c = *ps->p;
        if (c == '*') { min = 0; ps->p++; }
        else if (c == '+') { min = 1; ps->p++; }
        else if (c == '?') { min = 0; max = 1; ps->p++; }
        else if (c == '{' && ((ps->p[1] >= '0' && ps->p[1] <= '9') || ps->p[1] == ',')) {
            char *q;
            const char *p = ps->p + 1;
            min = (int)strtol(p, &q, 10);
            max = min;
            if (*q == ',') { p = q + 1; max = (*p == '}') ? -1 : (int)strtol(p, &q, 10); if (*p == '}') q = (char *)p; }
            if (*q != '}') ps->err = 1;
            ps->p = q + 1;
        }
        if (min >= 0) {
            ast *r = mk(ps, A_REP);
            r->min = min; r->max = max; r->greedy = 1;
            if (*ps->p == '?') { r->greedy = 0; ps->p++; }
            kid(ps, r, a);
            a = r;
        }
        kid(ps, s, a);
    }
    return s;
}
static ast *p_alt(parser *ps) {
    ast *a = p_seq(ps);
    if (*ps->p != '|') return a;
    ast *alt = mk(ps, A_ALT);
    kid(ps, alt, a);
    while (*ps->p == '|') { ps->p++; kid(ps, alt, p_seq(ps)); }
    return alt;
}

ast *pg_re_parse(pg_re *r, const char *pattern) {
    parser ps = {pattern, r, 0};
    ast *a = p_alt(&ps);
    return ps.err || *ps.p ? NULL : a;
}
