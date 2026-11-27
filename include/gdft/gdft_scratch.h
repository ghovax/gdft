/* Per-thread scratch that outlives calls: grows when needed, is never freed, and keeps its pages faulted in, so hot
 * paths neither call malloc nor take page faults after the first use. One slot per live buffer of a function; the
 * result is 64-byte aligned, uninitialized, and NULL when memory runs out. Do not free it. Fixed small buffers belong
 * on the stack instead. */
#pragma once
#include <stddef.h>
#include <stdlib.h>

enum { GDFT_SCRATCH_SLOTS = 16 };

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
