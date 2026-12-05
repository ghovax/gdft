#pragma once
/* Native number notation, lines, item lists, identifiers and digests, as every reader of program text needs them. */
#include "pgauss/pg_re.h"
#include "pgauss/pg_val.h"
#include <string.h>

#define PG_NUMBER "[-+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[DEde][-+]?\\d+)?"

typedef struct { const char *s; size_t n; } pg_span;
double pg_pf(const char *s, size_t n);               /* Fortran or decimal notation; NaN when not a number */
size_t pg_numlen(const char *s, const char *end);    /* length of the PG_NUMBER that starts at s, or 0 */
int pg_isnum(const char *s, size_t n);
int pg_isint(const char *s, size_t n);               /* [-+]?digits */
int pg_isdigits(const char *s, size_t n);
int pg_nums(const char *s, size_t n, double *out, int cap); /* every PG_NUMBER in order; returns count (<= cap) */
pg_val *pg_numvec(pg_arena *a, const char *s, size_t n);    /* the same as a PG_VEC */
int pg_words(const char *s, size_t n, pg_span *out, int cap); /* split on whitespace; returns total count */
pg_span pg_strip(const char *s, size_t n);
int pg_starts(pg_span s, const char *prefix);
const char *pg_memfind(const char *s, size_t n, const char *needle);  /* first occurrence or NULL */
const char *pg_rfind(const char *s, size_t n, const char *needle);
int pg_contains(const char *s, size_t n, const char *needle);
int pg_eq(pg_span s, const char *lit);
int pg_ieq(const char *a, const char *b);
void pg_lower(char *s);
char *pg_collapse(pg_arena *a, const char *s, size_t n); /* runs of whitespace become one space, ends stripped */

/* A text and its line offsets; line i runs from off[i] to off[i + 1] without its newline. */
typedef struct { const char *s; size_t n; size_t *off; size_t nl; } pg_text;
pg_text pg_index(pg_arena *a, const char *s, size_t n);
pg_span pg_line(const pg_text *t, size_t i);
size_t pg_lineno(const pg_text *t, size_t offset);   /* one-based */

/* whole file with \r\n and \r turned into \n and a closing NUL, in the arena; NULL when it cannot be read */
char *pg_slurp(pg_arena *a, const char *path, size_t *n);

/* Items separated outside parentheses by any byte of seps (NULL: whitespace); returns a PG_ARR of strings. */
pg_val *pg_split_items(pg_arena *a, const char *s, const char *seps);
const char *pg_unwrap(pg_arena *a, const char *s);   /* without one pair of enclosing parentheses */
long pg_balanced(const char *s, size_t n, size_t start); /* index past the closing parenthesis, or -1 */
char *pg_identifier(pg_arena *a, const char *name);  /* lower-case hyphen-joined words */

/* Native indexed matrix blocks starting at line `start`; unprinted entries are NaN. */
typedef struct { double *m; int rows, cols; const char **labels; size_t end; } pg_matrix;
pg_matrix pg_blocked_matrix(pg_arena *a, const pg_text *t, size_t start, int rows, int cols, int symmetric);

void pg_sha256(const void *data, size_t n, char hex[65]);
