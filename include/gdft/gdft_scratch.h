/**
 * @file gdft_scratch.h
 * @brief Persistent per-thread scratch allocator that grows on demand and is never freed.
 *
 * Buffers are 64-byte aligned and uninitialized; one fixed slot is assigned per live
 * buffer of a function so hot paths avoid malloc and page faults after first use.
 */
#pragma once
#include "gdft_trc.h"
#include <stddef.h>
#include <stdlib.h>

/** @brief Number of per-thread persistent scratch slots available per translation unit. */
enum { GDFT_NSCR = 16 };

/**
 * @brief Obtain a 64-byte aligned per-thread scratch buffer of at least @p bytes.
 *
 * Aborts if @p slot is out of range. Returned memory persists across calls and must not be freed.
 *
 * @param slot  Fixed slot index in [0, GDFT_NSCR).
 * @param bytes Minimum required buffer size in bytes.
 * @return Pointer to 64-byte aligned buffer, or NULL if posix_memalign() fails.
 */
static inline void *gdft_scr(int slot, size_t bytes) {
    static _Thread_local void *bufs[GDFT_NSCR];
    static _Thread_local size_t sizes[GDFT_NSCR];
    /* A slot is a fixed index chosen per call site, never a loop or a formula: one past the array silently wrote over
     * the neighbouring thread-local and corrupted the next buffers of that thread. */
    if ((unsigned)slot >= (unsigned)GDFT_NSCR) abort();
    if (bytes > sizes[slot]) {
        free(bufs[slot]);
        bufs[slot] = NULL;
        sizes[slot] = 0;
        if (posix_memalign(&bufs[slot], 64, bytes)) return NULL;
        sizes[slot] = bytes;
        GDFT_MEM(GDFT_MEM_SCR, bytes);
    }
    return bufs[slot];
}
