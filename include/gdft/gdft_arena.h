/* Per-thread stack allocator for hot paths: take a mark, take buffers, release the mark. Chunks are kept after a
 * release, so only the first (or a larger) use reaches the system allocator. Buffers are 64-byte aligned and
 * uninitialized; do not free them. */
#pragma once
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum { GDFT_ARENA_CHUNKS = 64 };

typedef struct {
    char *chunks[GDFT_ARENA_CHUNKS];
    size_t sizes[GDFT_ARENA_CHUNKS];
    size_t used;
    int cur;
} gdft_arena_state;

typedef struct {
    size_t used;
    int chunk;
} gdft_mark;

/* one arena per thread and library: the weak definitions of all translation units merge */
__attribute__((weak, visibility("hidden"))) _Thread_local gdft_arena_state gdft_arena;

static inline gdft_mark gdft_arena_mark(void) { return (gdft_mark){gdft_arena.used, gdft_arena.cur}; }

static inline void gdft_arena_release(gdft_mark mark) {
    gdft_arena.used = mark.used;
    gdft_arena.cur = mark.chunk;
}

static inline void *gdft_take(size_t bytes) {
    gdft_arena_state *arena = &gdft_arena;
    bytes = (bytes + 63) & ~(size_t)63;
    if (!bytes) bytes = 64;
    while (arena->used + bytes > arena->sizes[arena->cur]) {
        if (arena->used == 0) { /* an empty chunk is simply replaced by a large enough one */
            void *chunk = NULL;
            const size_t flr = (size_t)1 << 20, size = bytes > flr ? bytes : flr;
            free(arena->chunks[arena->cur]);
            if (posix_memalign(&chunk, 64, size)) abort();
            arena->chunks[arena->cur] = chunk;
            arena->sizes[arena->cur] = size;
            break;
        }
        if (++arena->cur == GDFT_ARENA_CHUNKS) abort();
        arena->used = 0;
    }
    void *buf = arena->chunks[arena->cur] + arena->used;
    arena->used += bytes;
    return buf;
}

static inline void *gdft_take_zeros(size_t bytes) { return memset(gdft_take(bytes), 0, bytes); }
