#include "pgauss/pg_mem.h"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define PG_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define PG_ASAN 1
#endif
#ifdef PG_ASAN
#include <sanitizer/asan_interface.h>
#define POISON(p, n) __asan_poison_memory_region((p), (n))
#define UNPOISON(p, n) __asan_unpoison_memory_region((p), (n))
enum { REDZONE = 32, RESERVE_LOG2 = 30 }; /* poisoning a span writes its shadow, so it stays small */
#else
#define POISON(p, n) ((void)0)
#define UNPOISON(p, n) ((void)0)
#if defined(__wasm__) || SIZE_MAX < 0xffffffffffffffffULL
enum { REDZONE = 0, RESERVE_LOG2 = 26 }; /* 64 MB in 32-bit/wasm */ /* 32-bit address space (e.g. wasm32) */
#else
enum { REDZONE = 0, RESERVE_LOG2 = 36 };
#endif
#endif

struct pg_arena { char *base; size_t used, cap, mapped; };
enum { HEAD = 64 };

static void die(const char *what) {
    static const char pre[] = "pgauss: out of arena memory: ";
    (void)!write(2, pre, sizeof(pre) - 1);
    (void)!write(2, what, strlen(what));
    (void)!write(2, "\n", 1);
    _exit(70);
}
pg_arena *pg_arena_in(void *buffer, size_t size) {
    uintptr_t b = ((uintptr_t)buffer + 63) & ~(uintptr_t)63, e = (uintptr_t)buffer + size;
    if (b + HEAD + 64 > e) return NULL;
    pg_arena *a = (pg_arena *)b;
    a->base = (char *)b + HEAD;
    a->used = 0;
    a->cap = (size_t)(e - b) - HEAD;
    a->mapped = 0;
    POISON(a->base, a->cap);
    return a;
}
pg_arena *pg_arena_new(void) {
    for (size_t size = (size_t)1 << RESERVE_LOG2; size >= (size_t)1 << 24; size >>= 1) {
        void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) continue;
        pg_arena *a = pg_arena_in(p, size);
        a->mapped = size;
        return a;
    }
    die("mmap failed");
    return NULL;
}
void pg_arena_free(pg_arena *a) {
    if (!a || !a->mapped) return;
    UNPOISON(a->base, a->cap);
    munmap(a, a->mapped);
}
void pg_arena_reset(pg_arena *a) { pg_release(a, 0); }
size_t pg_arena_used(const pg_arena *a) { return a->used; }
size_t pg_mark(const pg_arena *a) { return a->used; }
void pg_release(pg_arena *a, size_t mark) {
    if (mark > a->used) return;
#if !defined(__wasm__) && (defined(MADV_FREE) || defined(MADV_DONTNEED))
    if (a->mapped && a->used - mark >= (1u << 20)) {
        const size_t ps = 4096;
        const uintptr_t lo = ((uintptr_t)(a->base + mark) + ps - 1) & ~(ps - 1);
        const uintptr_t hi = (uintptr_t)(a->base + a->used) & ~(ps - 1);
        if (hi > lo) {
#ifdef MADV_FREE
            madvise((void *)lo, hi - lo, MADV_FREE);
#else
            madvise((void *)lo, hi - lo, MADV_DONTNEED);
#endif
        }
    }
#endif
    POISON(a->base + mark, a->used - mark);
    a->used = mark;
}
void *pg_alloc_raw(pg_arena *a, size_t n) {
    const size_t at = a->used, size = (n + 7) & ~(size_t)7;
    if (size > a->cap || at + size + REDZONE > a->cap) die("arena full");
    a->used = at + size + REDZONE;
    UNPOISON(a->base + at, n);
    return a->base + at;
}
void *pg_alloc(pg_arena *a, size_t n) { return memset(pg_alloc_raw(a, n ? n : 1), 0, n ? n : 1); }
void *pg_grow(pg_arena *a, void *p, size_t old, size_t n) {
    if (p && (char *)p + ((old + 7) & ~(size_t)7) + REDZONE == a->base + a->used) {
        const size_t at = (size_t)((char *)p - a->base), size = (n + 7) & ~(size_t)7;
        if (at + size + REDZONE > a->cap) die("arena full");
        a->used = at + size + REDZONE;
        UNPOISON(p, n);
        return p;
    }
    void *q = pg_alloc_raw(a, n);
    if (p && old) memcpy(q, p, old < n ? old : n);
    return q;
}
char *pg_dup(pg_arena *a, const char *s, size_t n) {
    char *p = pg_alloc_raw(a, n + 1);
    if (n) memcpy(p, s, n);
    p[n] = 0;
    return p;
}
char *pg_fmt(pg_arena *a, const char *fmt, ...) {
    va_list ap, aq;
    va_start(ap, fmt);
    va_copy(aq, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    char *p = pg_alloc_raw(a, (size_t)n + 1);
    vsnprintf(p, (size_t)n + 1, fmt, aq);
    va_end(aq);
    return p;
}
static _Thread_local pg_arena *scratch;
pg_arena *pg_tmp(void) {
    if (!scratch) scratch = pg_arena_new();
    return scratch;
}
/* a 16-byte header keeps each block's size */
void *pg_tmalloc(size_t n) {
    size_t *h = pg_alloc_raw(pg_tmp(), n + 16);
    h[0] = n;
    return h + 2;
}
void *pg_tzalloc(size_t count, size_t size) { return memset(pg_tmalloc(count * size), 0, count * size); }
void *pg_trealloc(void *p, size_t n) {
    if (!p) return pg_tmalloc(n);
    size_t *h = (size_t *)p - 2, old = h[0];
    size_t *g = pg_grow(pg_tmp(), h, old + 16, n + 16);
    g[0] = n;
    return g + 2;
}
void pg_tfree(void *p) {
    if (!p) return;
    pg_arena *a = pg_tmp();
    size_t *h = (size_t *)p - 2;
    if ((char *)h + ((h[0] + 16 + 7) & ~(size_t)7) + REDZONE == a->base + a->used) pg_release(a, (size_t)((char *)h - a->base));
}
