#include "re.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define firstset pg_re_firstset
static pg_re *build(pg_arena *a, const char *pattern, int flags) {
    pg_re *r = pg_alloc(a, sizeof(*r));
    r->arena = a;
    r->flags = flags;
    const size_t mark = pg_mark(pg_tmp());
    ast *tree = pg_re_parse(r, pattern);
    if (!tree) { pg_release(pg_tmp(), mark); return NULL; }
    r->start = pg_re_emit(r, tree, pg_re_node(r, N_OK, NULL));
    pg_re_plan(r, tree);
    pg_release(pg_tmp(), mark);
    return r;
}
pg_re *pg_re_new(const char *pattern, int flags) {
    pg_arena *a = pg_arena_new();
    pg_re *r = build(a, pattern, flags);
    if (!r) pg_arena_free(a);
    return r;
}
void pg_re_free(pg_re *r) {
    if (r) pg_arena_free(r->arena);
}
int pg_re_first(const pg_re *r, unsigned char set[32], int *ws) {
    const node *n = r->start;
    *ws = 0;
    while (n->t == N_BOL || n->t == N_SAVE) n = n->next;
    if (n->t == N_STAR1 && n->min == 0 && has(&n->set, ' ') && !has(&n->set, 'a')) { *ws = 1; n = n->next; }
    cset s = {{0}};
    if (!firstset(n, &s, 0)) return 0;
    memcpy(set, s.b, 32);
    return 1;
}

typedef struct ent { struct ent *next; const char *own; int flags; const pg_re *r; } ent;
static _Thread_local ent *table[1024];
static _Thread_local pg_arena *store; /* compiled patterns live as long as the thread */
const pg_re *pg_rx(const char *pattern, int flags) {
    uint64_t h = 1469598103934665603ull;
    for (const char *p = pattern; *p; p++) h = (h ^ (unsigned char)*p) * 1099511628211ull;
    ent **slot = &table[(h ^ (uint64_t)flags) & 1023];
    ent *e = *slot;
    while (e && !(e->flags == flags && !strcmp(e->own, pattern))) e = e->next;
    if (!e) {
        if (!store) store = pg_arena_new();
        const pg_re *r = build(store, pattern, flags);
        if (!r) abort();
        e = pg_alloc(store, sizeof(*e));
        e->own = pg_dup(store, pattern, strlen(pattern));
        e->flags = flags;
        e->r = r;
        e->next = *slot;
        *slot = e;
    }
    return e->r;
}
int pg_re_has(const char *pattern, int flags, const char *s, size_t n) {
    pg_match m;
    return pg_re_search(pg_rx(pattern, flags), s, n, 0, &m);
}
