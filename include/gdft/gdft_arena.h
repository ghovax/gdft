/**
 * @file gdft_arena.h
 * @brief Per-thread stack arena allocator for hot paths.
 *
 * Take a mark with gdft_arena_mark(), allocate 64-byte aligned uninitialized buffers
 * with gdft_take() or gdft_take_zeros(), and release the mark with gdft_arena_free().
 * Chunks are retained across releases; never pass returned pointers to free().
 */
#pragma once
#include "gdft_trc.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/** @brief Maximum number of chunks in a per-thread arena. */
enum { GDFT_NCHUNK = 64 };

/** @brief Per-thread arena chunk table and bump-allocation cursor. */
typedef struct {
    char *chunks[GDFT_NCHUNK]; /**< Base pointers of allocated 64-byte aligned chunks. */
    size_t sizes[GDFT_NCHUNK]; /**< Byte capacities of each allocated chunk. */
    size_t used;                     /**< Bytes currently consumed in the active chunk. */
    int cur;                         /**< Index of the active chunk in chunks[]. */
} gdft_arena_state;

/** @brief Saved position in the per-thread arena for scoped bulk release. */
typedef struct {
    size_t used; /**< Saved byte offset in the active chunk. */
    int chunk;   /**< Saved active chunk index. */
} gdft_mark;

/** @brief Thread-local arena state merged weakly across translation units. */
__attribute__((weak, visibility("hidden"))) _Thread_local gdft_arena_state gdft_arena;

/**
 * @brief Capture the current allocation mark of the thread-local arena.
 * @return Mark representing the current arena high-water state.
 */
static inline gdft_mark gdft_arena_mark(void) { return (gdft_mark){gdft_arena.used, gdft_arena.cur}; }

/**
 * @brief Restore the thread-local arena to a previously captured mark.
 * @param mark Mark previously returned by gdft_arena_mark().
 */
static inline void gdft_arena_free(gdft_mark mark) {
    gdft_arena.used = mark.used;
    gdft_arena.cur = mark.chunk;
}

/** @brief Arms the calling thread's arena destructor; defined once in runtime.c. */
void gdft_arena_arm(void);

/** @brief Free every chunk of the calling thread's arena and reset it. Idempotent. */
static inline void gdft_arena_release(void) {
    gdft_arena_state *arena = &gdft_arena;
    for (int i = 0; i < GDFT_NCHUNK; i++) {
        free(arena->chunks[i]);
        arena->chunks[i] = NULL;
        arena->sizes[i] = 0;
    }
    arena->used = 0;
    arena->cur = 0;
}

/**
 * @brief Allocate a 64-byte aligned, uninitialized buffer from the thread-local arena.
 * @param bytes Number of bytes requested (rounded up to a 64-byte multiple).
 * @return Pointer to 64-byte aligned memory; aborts on allocation failure or chunk exhaustion.
 */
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
            GDFT_MEM(GDFT_MEM_ARENA, size);
            gdft_arena_arm();
            break;
        }
        if (++arena->cur == GDFT_NCHUNK) abort();
        arena->used = 0;
    }
    void *buf = arena->chunks[arena->cur] + arena->used;
    arena->used += bytes;
    return buf;
}

/**
 * @brief Allocate a 64-byte aligned, zero-initialized buffer from the thread-local arena.
 * @param bytes Number of bytes to allocate and zero.
 * @return Pointer to zeroed 64-byte aligned memory.
 */
static inline void *gdft_take_zeros(size_t bytes) { return memset(gdft_take(bytes), 0, bytes); }
