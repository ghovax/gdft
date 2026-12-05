#pragma once
/* Internal types of the regular-expression engine: syntax tree (re_parse.c), node program (re_compile.c),
 * matcher (re_match.c) and search planner (re_search.c). */
#include "pgauss/pg_mem.h"
#include "pgauss/pg_re.h"

typedef struct { unsigned char b[32]; } cset;
static inline int has(const cset *s, unsigned char c) { return (s->b[c >> 3] >> (c & 7)) & 1; }
static inline void add(cset *s, unsigned char c) { s->b[c >> 3] |= (unsigned char)(1 << (c & 7)); }

enum { A_SEQ, A_ALT, A_SET, A_LIT, A_BOL, A_EOL, A_SOS, A_EOS, A_WB, A_NWB, A_GRP, A_REP, A_LOOK, A_BREF };
typedef struct ast { int t, min, max, greedy, grp, neg, behind; unsigned char c; cset set; struct ast **k; int nk, cap; } ast;
struct node;
struct pg_re {
    struct node *start;
    int flags, ngrp, nrep;
    pg_arena *arena;
    /* search plan */
    int plan; /* 0 scan, 1 literal prefix, 2 literal later on the line of a ^ match, 3 line starts, 4 literal later */
    char lit[64];
    int nlit, rare, spans; /* spans: text before the literal can cross newlines */
    cset first;
    int has_first;
};
enum { N_OK, N_SET, N_STR, N_BOL, N_EOL, N_SOS, N_EOS, N_WB, N_NWB, N_SAVE, N_ALT, N_STAR1, N_REP, N_REPEND, N_LOOK, N_BREF };
typedef struct node {
    int t, min, max, greedy, id, neg, behind, width, nb;
    cset set;
    const unsigned char *str;
    int len;
    struct node *next, *body, **br;
    cset *brfirst;          /* per branch; all-ones when a branch may match empty */
    unsigned short **disp;  /* large alternations: branch lists by first byte */
    unsigned short *ndisp;
} node;
void *pg_re_pool(pg_re *r, size_t n);
ast *pg_re_parse(pg_re *r, const char *pattern);
node *pg_re_emit(pg_re *r, const ast *a, node *next);
node *pg_re_node(pg_re *r, int t, node *next);
int pg_re_firstset(const node *n, cset *s, int depth);
void pg_re_plan(pg_re *r, const ast *root);
int pg_re_attempt(const pg_re *r, const char *s, size_t n, size_t pos, pg_match *m);
