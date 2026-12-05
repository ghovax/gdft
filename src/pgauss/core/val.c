#include "pgauss/pg_val.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static pg_val *mk(pg_arena *a, int t) { pg_val *v = pg_alloc(a, sizeof(*v)); v->t = (uint8_t)t; return v; }
pg_val *pg_null(pg_arena *a) { return mk(a, PG_NULL); }
pg_val *pg_bool(pg_arena *a, int b) { pg_val *v = mk(a, PG_BOOL); v->u.i = b != 0; return v; }
pg_val *pg_int(pg_arena *a, int64_t i) { pg_val *v = mk(a, PG_INT); v->u.i = i; return v; }
pg_val *pg_num(pg_arena *a, double d) { pg_val *v = mk(a, PG_NUM); v->u.d = d; return v; }
pg_val *pg_strn(pg_arena *a, const char *s, size_t n) {
    pg_val *v = mk(a, PG_STR);
    v->u.s = pg_dup(a, s, n);
    v->n = (uint32_t)n;
    return v;
}
pg_val *pg_str(pg_arena *a, const char *s) { return s ? pg_strn(a, s, strlen(s)) : pg_null(a); }
pg_val *pg_obj(pg_arena *a) { return mk(a, PG_OBJ); }
pg_val *pg_arr(pg_arena *a) { return mk(a, PG_ARR); }
pg_val *pg_vec(pg_arena *a, const double *x, size_t n, int nc) {
    pg_val *v = mk(a, PG_VEC);
    v->u.f = pg_alloc_raw(a, (n ? n : 1) * sizeof(double));
    if (x && n) memcpy(v->u.f, x, n * sizeof(double));
    v->n = (uint32_t)n; v->nc = (uint32_t)nc;
    return v;
}
pg_val *pg_ivec(pg_arena *a, const int64_t *x, size_t n, int nc) {
    pg_val *v = mk(a, PG_IVEC);
    v->u.l = pg_alloc_raw(a, (n ? n : 1) * sizeof(int64_t));
    if (x && n) memcpy(v->u.l, x, n * sizeof(int64_t));
    v->n = (uint32_t)n; v->nc = (uint32_t)nc;
    return v;
}
void pg_push(pg_arena *a, pg_val *arr, pg_val *v) {
    if (arr->n == arr->cap) {
        uint32_t cap = arr->cap ? arr->cap * 2 : 4;
        pg_val **p = pg_alloc_raw(a, cap * sizeof(*p));
        if (arr->n) memcpy(p, arr->u.a, arr->n * sizeof(*p));
        arr->u.a = p; arr->cap = cap;
    }
    arr->u.a[arr->n++] = v ? v : pg_null(a);
}
void pg_add(pg_arena *a, pg_val *o, const char *key, pg_val *v) {
    if (o->n == o->cap) {
        uint32_t cap = o->cap ? o->cap * 2 : 4;
        pg_kv *p = pg_alloc_raw(a, cap * sizeof(*p));
        if (o->n) memcpy(p, o->u.o, o->n * sizeof(*p));
        o->u.o = p; o->cap = cap;
    }
    o->u.o[o->n].k = key;
    o->u.o[o->n++].v = v ? v : pg_null(a);
}
void pg_set(pg_arena *a, pg_val *o, const char *key, pg_val *v) {
    for (uint32_t i = 0; i < o->n; i++)
        if (!strcmp(o->u.o[i].k, key)) { o->u.o[i].v = v ? v : pg_null(a); return; }
    pg_add(a, o, key, v);
}
void pg_merge(pg_arena *a, pg_val *dst, const pg_val *src) {
    for (uint32_t i = 0; src && i < src->n; i++) pg_set(a, dst, src->u.o[i].k, src->u.o[i].v);
}
pg_val *pg_get(const pg_val *v, const char *key) {
    if (!v || v->t != PG_OBJ) return NULL;
    for (uint32_t i = 0; i < v->n; i++)
        if (!strcmp(v->u.o[i].k, key)) return v->u.o[i].v->t == PG_NULL ? NULL : v->u.o[i].v;
    return NULL;
}
pg_val *pg_at(const pg_val *v, size_t i) { return v && v->t == PG_ARR && i < v->n ? v->u.a[i] : NULL; }
pg_val *pg_path(const pg_val *v, const char *p) {
    char key[128];
    while (v && *p) {
        size_t n = strcspn(p, ".");
        if (n >= sizeof(key)) return NULL;
        memcpy(key, p, n); key[n] = 0;
        p += n + (p[n] == '.');
        if (v->t == PG_ARR) {
            long i = strtol(key, NULL, 10);
            v = pg_at(v, i < 0 ? v->n + i : (size_t)i);
        } else v = pg_get(v, key);
    }
    return (pg_val *)v;
}
size_t pg_len(const pg_val *v) {
    if (!v) return 0;
    if (v->t == PG_VEC || v->t == PG_IVEC) return v->nc ? v->n / v->nc : v->n;
    return v->t == PG_ARR || v->t == PG_OBJ || v->t == PG_STR ? v->n : 0;
}
double pg_f(const pg_val *v) {
    if (!v) return NAN;
    if (v->t == PG_NUM) return v->u.d;
    if (v->t == PG_INT || v->t == PG_BOOL) return (double)v->u.i;
    return NAN;
}
double pg_fi(const pg_val *v, size_t i) {
    if (!v) return NAN;
    if (v->t == PG_VEC) return i < v->n ? v->u.f[i] : NAN;
    if (v->t == PG_IVEC) return i < v->n ? (double)v->u.l[i] : NAN;
    return pg_f(pg_at(v, i));
}
int64_t pg_i(const pg_val *v) {
    if (!v) return 0;
    if (v->t == PG_NUM) return (int64_t)v->u.d;
    return v->t == PG_INT || v->t == PG_BOOL ? v->u.i : 0;
}
const char *pg_s(const pg_val *v) { return v && v->t == PG_STR ? v->u.s : ""; }
int pg_b(const pg_val *v) {
    if (!v) return 0;
    switch (v->t) {
    case PG_NULL: return 0;
    case PG_BOOL: case PG_INT: return v->u.i != 0;
    case PG_NUM: return v->u.d != 0;
    default: return v->n != 0;
    }
}
int pg_doubles(const pg_val *v, double *out, int cap) {
    int n = 0;
    if (!v) return 0;
    if (v->t == PG_VEC || v->t == PG_IVEC)
        for (uint32_t i = 0; i < v->n && n < cap; i++) out[n++] = pg_fi(v, i);
    else if (v->t == PG_ARR)
        for (uint32_t i = 0; i < v->n && n < cap; i++) n += pg_doubles(v->u.a[i], out + n, cap - n);
    else if (v->t != PG_NULL && n < cap) out[n++] = pg_f(v);
    return n;
}

