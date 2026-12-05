#pragma once
/* Arena allocation and the value tree every reader returns, with its JSON writer. */
#include "pgauss/pg_mem.h"
#include <stdint.h>
#include <stdio.h>

/* PG_VEC and PG_IVEC are packed number arrays; nc > 0 means rows of nc columns. NaN in a PG_VEC reads as null. */
typedef enum { PG_NULL, PG_BOOL, PG_INT, PG_NUM, PG_STR, PG_ARR, PG_OBJ, PG_VEC, PG_IVEC } pg_type;
typedef struct pg_val pg_val;
typedef struct { const char *k; pg_val *v; } pg_kv;
struct pg_val {
    uint8_t t;
    uint32_t n, cap, nc;
    union { int64_t i; double d; const char *s; pg_val **a; pg_kv *o; double *f; int64_t *l; } u;
};

pg_val *pg_null(pg_arena *a);
pg_val *pg_bool(pg_arena *a, int b);
pg_val *pg_int(pg_arena *a, int64_t i);
pg_val *pg_num(pg_arena *a, double d);
pg_val *pg_str(pg_arena *a, const char *s);              /* NULL gives null */
pg_val *pg_strn(pg_arena *a, const char *s, size_t n);
pg_val *pg_obj(pg_arena *a);
pg_val *pg_arr(pg_arena *a);
pg_val *pg_vec(pg_arena *a, const double *x, size_t n, int nc);
pg_val *pg_ivec(pg_arena *a, const int64_t *x, size_t n, int nc);
void pg_push(pg_arena *a, pg_val *arr, pg_val *v);
void pg_set(pg_arena *a, pg_val *obj, const char *key, pg_val *v); /* key must outlive the arena; replaces */
void pg_add(pg_arena *a, pg_val *obj, const char *key, pg_val *v); /* append without lookup */
void pg_merge(pg_arena *a, pg_val *dst, const pg_val *src);

pg_val *pg_get(const pg_val *v, const char *key);        /* NULL when absent or null */
pg_val *pg_at(const pg_val *v, size_t i);                /* PG_ARR only */
pg_val *pg_path(const pg_val *v, const char *dotted);    /* "jobs.0.energies.1.energy" */
size_t pg_len(const pg_val *v);
double pg_f(const pg_val *v);                            /* NaN when not a number */
double pg_fi(const pg_val *v, size_t i);                 /* element of any number array */
int64_t pg_i(const pg_val *v);                           /* 0 when not a number */
const char *pg_s(const pg_val *v);                       /* "" when not a string */
int pg_b(const pg_val *v);                               /* truth as in Python */
int pg_doubles(const pg_val *v, double *out, int cap);   /* flattens numbers; returns count */

char *pg_json(pg_arena *a, const pg_val *v, size_t *len);  /* NUL-terminated, in the arena */
void pg_json_write(const pg_val *v, FILE *f);
