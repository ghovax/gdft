#pragma once
/* Memory without the heap. An arena is one pre-reserved span of address space (or a caller's buffer) that only
 * moves a cursor; the kernel commits pages as they are touched. Temporaries live in a per-thread scratch arena
 * used as a stack: take a mark, allocate, release the mark. */
#include <stddef.h>

typedef struct pg_arena pg_arena;

pg_arena *pg_arena_new(void);                       /* reserves its own span with mmap */
pg_arena *pg_arena_in(void *buffer, size_t size);   /* lives entirely in the caller's buffer; NULL if too small */
void pg_arena_free(pg_arena *a);                    /* unmaps a reserved arena; a caller's buffer is left alone */
void pg_arena_reset(pg_arena *a);                   /* empties it, keeping committed pages */
size_t pg_arena_used(const pg_arena *a);
size_t pg_mark(const pg_arena *a);
void pg_release(pg_arena *a, size_t mark);

void *pg_alloc_raw(pg_arena *a, size_t n);          /* 16-byte aligned, uninitialized; aborts when the span is full */
void *pg_alloc(pg_arena *a, size_t n);              /* the same, zeroed */
void *pg_grow(pg_arena *a, void *p, size_t old, size_t n); /* in place when p is the last block */
char *pg_dup(pg_arena *a, const char *s, size_t n); /* NUL-terminated copy */
char *pg_fmt(pg_arena *a, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

/* qsort's interface, stable, with its workspace in the scratch arena */
void pg_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *));

pg_arena *pg_tmp(void);                             /* this thread's scratch arena */
void *pg_tmalloc(size_t n);                         /* resizable scratch blocks */
void *pg_tzalloc(size_t count, size_t size);
void *pg_trealloc(void *p, size_t n);
void pg_tfree(void *p);                             /* reclaims the block when it is the last one */

/* push onto a scratch vector (ptr, count, capacity) */
#define PG_VPUSH(v, n, cap, x)                                         \
    do {                                                               \
        if ((n) == (cap)) {                                            \
            (cap) = (cap) * 2 + 32;                                    \
            (v) = pg_trealloc((v), (size_t)(cap) * sizeof(*(v)));      \
        }                                                              \
        (v)[(n)++] = (x);                                              \
    } while (0)
