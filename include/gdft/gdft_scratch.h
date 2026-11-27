/**
 * @file gdft_scratch.h
 * @brief Persistent per-thread scratch allocator that grows on demand and is never freed.
 *
 * Buffers are 64-byte aligned and uninitialized; one fixed slot is assigned per live
 * buffer of a function so hot paths avoid malloc and page faults after first use.
 */
#pragma once
#include <stddef.h>
#include <stdlib.h>

/** @brief Number of per-thread persistent scratch slots available per translation unit. */
enum { GDFT_SCRATCH_SLOTS = 16 };

/**
 * @brief Obtain a 64-byte aligned per-thread scratch buffer of at least @p bytes.
 *
 * Aborts if @p slot is out of range. Returned memory persists across calls and must not be freed.
 *
 * @param slot  Fixed slot index in [0, GDFT_SCRATCH_SLOTS).
 * @param bytes Minimum required buffer size in bytes.
 * @return Pointer to 64-byte aligned buffer, or NULL if posix_memalign() fails.
 */
static inline void *gdft_scr(int slot, size_t bytes) {
    static _Thread_local void *buffers[GDFT_SCRATCH_SLOTS];
    static _Thread_local size_t sizes[GDFT_SCRATCH_SLOTS];
    /* A slot is a fixed index chosen per call site, never a loop or a formula: one past the array silently wrote over
     * the neighbouring thread-local and corrupted the next buffers of that thread. */
    if ((unsigned)slot >= (unsigned)GDFT_SCRATCH_SLOTS) abort();
    if (bytes > sizes[slot]) {
        free(buffers[slot]);
        buffers[slot] = NULL;
        sizes[slot] = 0;
        if (posix_memalign(&buffers[slot], 64, bytes)) return NULL;
        sizes[slot] = bytes;
    }
    return buffers[slot];
}
