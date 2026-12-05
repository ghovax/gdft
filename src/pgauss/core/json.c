/* The JSON writer of value trees. */
#include "pgauss/pg_val.h"
#include <math.h>
#include <string.h>

typedef struct { char *p; size_t n, cap; pg_arena *a; FILE *f; } sb;
static void put(sb *s, const char *d, size_t n) {
    if (s->n + n + 1 > s->cap) {
        if (s->f) {
            fwrite(s->p, 1, s->n, s->f);
            s->n = 0;
            if (n + 1 > s->cap) { fwrite(d, 1, n, s->f); return; }
        } else {
            size_t cap = (s->n + n + 1) * 2 + 65536;
            s->p = pg_grow(s->a, s->p, s->cap, cap);
            s->cap = cap;
        }
    }
    memcpy(s->p + s->n, d, n);
    s->n += n;
}
static void putc_(sb *s, char c) { put(s, &c, 1); }
static void jstr(sb *s, const char *p, size_t n) {
    putc_(s, '"');
    size_t from = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        if (c >= 0x20 && c != '"' && c != '\\' && c < 0x80) continue;
        if (c >= 0x80) {
            int len = c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc2 ? 2 : 0, ok = len && i + len <= n;
            for (int k = 1; ok && k < len; k++) ok = ((unsigned char)p[i + k] & 0xc0) == 0x80;
            if (ok) { i += len - 1; continue; }
        }
        put(s, p + from, i - from);
        from = i + 1;
        char e[8];
        if (c == '"' || c == '\\') { e[0] = '\\'; e[1] = (char)c; put(s, e, 2); }
        else if (c == '\n') put(s, "\\n", 2);
        else if (c == '\t') put(s, "\\t", 2);
        else put(s, e, (size_t)snprintf(e, sizeof(e), "\\u%04x", c));
    }
    put(s, p + from, n - from);
    putc_(s, '"');
}
/* decimal digits of m, at least `min` of them; returns the length */
static int digits(char *out, uint64_t m, int min) {
    char t[24];
    int n = 0;
    while (m || n < min) { t[n++] = (char)('0' + m % 10); m /= 10; }
    for (int i = 0; i < n; i++) out[i] = t[n - 1 - i];
    return n;
}
/* Shortest fixed form that reads back exactly: with m < 2^53 and k <= 22, m / 10^k is correctly rounded, which is
 * what a reader of the printed digits computes. Other magnitudes fall back to printf. */
static void jnum(sb *s, double d) {
    static const double p10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16};
    char b[48];
    if (!isfinite(d)) { put(s, "null", 4); return; }
    const double x = fabs(d);
    if (x < 1e15) {
        for (int k = 0; k <= 16; k++) {
            const double scaled = x * p10[k];
            if (scaled >= 9.0e15) break;
            const double m = nearbyint(scaled);
            if (m / p10[k] != x) continue;
            char *q = b;
            if (signbit(d)) *q++ = '-';
            char t[24];
            const int n = digits(t, (uint64_t)m, k + 1);
            memcpy(q, t, (size_t)(n - k)); q += n - k;
            if (k) { *q++ = '.'; memcpy(q, t + n - k, (size_t)k); q += k; }
            put(s, b, (size_t)(q - b));
            return;
        }
    }
    int n = snprintf(b, sizeof(b), "%.17g", d);
    put(s, b, (size_t)n);
}
static void jint(sb *s, long long i) {
    char b[32], *q = b;
    uint64_t m = i < 0 ? 0 - (uint64_t)i : (uint64_t)i;
    if (i < 0) *q++ = '-';
    q += digits(q, m, 1);
    put(s, b, (size_t)(q - b));
}
static void emit(sb *s, const pg_val *v) {
    if (!v) { put(s, "null", 4); return; }
    switch (v->t) {
    case PG_NULL: put(s, "null", 4); break;
    case PG_BOOL: put(s, v->u.i ? "true" : "false", v->u.i ? 4 : 5); break;
    case PG_INT: jint(s, v->u.i); break;
    case PG_NUM: jnum(s, v->u.d); break;
    case PG_STR: jstr(s, v->u.s, v->n); break;
    case PG_ARR:
        putc_(s, '[');
        for (uint32_t i = 0; i < v->n; i++) { if (i) putc_(s, ','); emit(s, v->u.a[i]); }
        putc_(s, ']');
        break;
    case PG_OBJ:
        putc_(s, '{');
        for (uint32_t i = 0; i < v->n; i++) {
            if (i) putc_(s, ',');
            jstr(s, v->u.o[i].k, strlen(v->u.o[i].k));
            putc_(s, ':');
            emit(s, v->u.o[i].v);
        }
        putc_(s, '}');
        break;
    case PG_VEC:
    case PG_IVEC: {
        uint32_t nc = v->nc;
        putc_(s, '[');
        for (uint32_t i = 0; i < v->n; i++) {
            if (i) putc_(s, ',');
            if (nc && i % nc == 0) putc_(s, '[');
            if (v->t == PG_VEC) jnum(s, v->u.f[i]); else jint(s, v->u.l[i]);
            if (nc && i % nc == nc - 1) putc_(s, ']');
        }
        putc_(s, ']');
        break;
    }
    }
}
char *pg_json(pg_arena *a, const pg_val *v, size_t *len) {
    sb s = {0};
    s.a = a;
    emit(&s, v);
    put(&s, "", 0);
    s.p[s.n] = 0;
    if (len) *len = s.n;
    return s.p;
}
void pg_json_write(const pg_val *v, FILE *f) {
    char buf[4096];
    sb s = {buf, 0, sizeof(buf), NULL, f};
    emit(&s, v);
    fwrite(s.p, 1, s.n, f);
}
