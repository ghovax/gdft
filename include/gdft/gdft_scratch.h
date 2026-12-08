/**
 * @file gdft_scratch.h
 * @brief Persistent per-thread scratch allocator that grows on demand and is never freed.
 *
 * Buffers are 64-byte aligned and uninitialized; one fixed slot is assigned per live
 * buffer of a function so hot paths avoid malloc and page faults after first use.
 */
#pragma once
#include "gdft_trc.h"
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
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
/* Per-translation-unit calling-thread caches: slots are fixed per call site, so each unit frees only its own. */
static _Thread_local void *gdft_scr_bufs[GDFT_NSCR];
static _Thread_local size_t gdft_scr_sizes[GDFT_NSCR];
static _Thread_local int gdft_scr_armed;
static pthread_key_t gdft_scr_key;
static pthread_once_t gdft_scr_once = PTHREAD_ONCE_INIT;

/** @brief Free the calling thread's scratch buffers of this translation unit. Idempotent. */
static inline void gdft_scr_release(void) {
    for (int i = 0; i < GDFT_NSCR; i++) {
        free(gdft_scr_bufs[i]);
        gdft_scr_bufs[i] = NULL;
        gdft_scr_sizes[i] = 0;
    }
}

/* Thread-local destructor releasing all scratch slots owned by a terminating thread. */
static inline void gdft_scr_done(void *p) {
    (void)p;
    gdft_scr_release();
    gdft_scr_armed = 0;
    pthread_setspecific(gdft_scr_key, NULL);
}

/* Initialize the POSIX thread-specific key for thread-local scratch pools once per process. */
static inline void gdft_scr_key_init(void) { pthread_key_create(&gdft_scr_key, gdft_scr_done); }

/* Return a 64-byte aligned thread-local scratch buffer for `slot` of at least `bytes`, growing on demand. */
static inline void *gdft_scr(int slot, size_t bytes) {
    /* A slot is a fixed index chosen per call site, never a loop or a formula: one past the array silently wrote over
     * the neighbouring thread-local and corrupted the next buffers of that thread. */
    if ((unsigned)slot >= (unsigned)GDFT_NSCR)
        abort();
    if (bytes > gdft_scr_sizes[slot]) {
        free(gdft_scr_bufs[slot]);
        gdft_scr_bufs[slot] = NULL;
        gdft_scr_sizes[slot] = 0;
        if (posix_memalign(&gdft_scr_bufs[slot], 64, bytes))
            return NULL;
        gdft_scr_sizes[slot] = bytes;
        GDFT_MEM(GDFT_MEM_SCR, bytes);
        /* arming rides the growth path, so steady-state calls pay one thread-local check at most */
        pthread_once(&gdft_scr_once, gdft_scr_key_init);
        if (!gdft_scr_armed) {
            pthread_setspecific(gdft_scr_key, (void *)(uintptr_t)1);
            gdft_scr_armed = 1;
        }
    }
    return gdft_scr_bufs[slot];
}
