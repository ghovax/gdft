#pragma once
/* A backtracking regular-expression engine for the subset of Python's syntax Gaussian output needs: classes,
 * groups, alternation, greedy and lazy repeats, anchors, \b, lookahead, fixed-width lookbehind and backreferences.
 * Searches skip with the pattern's required literal, so most patterns scan at memchr speed. */
#include <stddef.h>

enum { PG_RE_I = 1, PG_RE_M = 2, PG_RE_S = 4 };
enum { PG_RE_MAXG = 12 };
typedef struct pg_re pg_re;
typedef struct { size_t b[PG_RE_MAXG], e[PG_RE_MAXG]; } pg_match; /* group 0 is the match; unset groups are SIZE_MAX */

pg_re *pg_re_new(const char *pattern, int flags);             /* NULL on a pattern it cannot read */
void pg_re_free(pg_re *r);
const pg_re *pg_rx(const char *pattern, int flags);           /* compiled once and kept for the calling thread */
int pg_re_search(const pg_re *r, const char *s, size_t n, size_t from, pg_match *m); /* first match at or after from */
int pg_re_at(const pg_re *r, const char *s, size_t n, size_t pos, pg_match *m);      /* match anchored at pos */
int pg_re_has(const char *pattern, int flags, const char *s, size_t n);
/* bytes a match can start with (256-bit set), after optional leading whitespace when *ws is set; 0 when unknown */
int pg_re_first(const pg_re *r, unsigned char set[32], int *ws);
