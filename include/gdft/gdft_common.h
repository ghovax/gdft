/* Helpers shared by the C libraries: scratch buffers, dot product, thread index and per-thread reduction. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "gdft_scratch.h"
#ifdef _OPENMP
#include <omp.h>
#define THREAD_ID() omp_get_thread_num()
#else
#define THREAD_ID() 0
#endif

/* Per-thread scratch of count doubles that persists across calls (see gdft_scratch.h): one slot per call site of a
 * source file, never freed. Aborts when memory is exhausted. */
static inline void *scr(int slot, int64_t cnt) {
    void *pointer = gdft_scr(slot, (size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
    if (!pointer) abort();
    return pointer;
}

/* The same persistent per-thread scratch as `scratch`, sized in floats for a single-precision kernel. */
static inline void *float_scr(int slot, int64_t cnt) {
    void *pointer = gdft_scr(slot, (size_t)(cnt > 0 ? cnt : 1) * sizeof(float));
    if (!pointer) abort();
    return pointer;
}

/* The same persistent scratch for an index array, which holds int64 counts and never a float. */
static inline void *int_scr(int slot, int64_t cnt) {
    void *pointer = gdft_scr(slot, (size_t)(cnt > 0 ? cnt : 1) * sizeof(int64_t));
    if (!pointer) abort();
    return pointer;
}

static inline void *float_scr_zeroed(int slot, int64_t cnt) {
    void *pointer = float_scr(slot, cnt);
    memset(pointer, 0, (size_t)(cnt > 0 ? cnt : 1) * sizeof(float));
    return pointer;
}

/* Sum per-thread single-precision accumulators parts[thread][count] into output[count]. */
static inline void float_reduce(float *restrict out, const float *parts, int64_t cnt, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t t = 0; t < cnt; t++) {
        float tot = 0.0f;
        for (int64_t thr = 0; thr < nthreads; thr++) tot += parts[thr * cnt + t];
        out[t] = tot;
    }
}

static inline float float_dot(const float *restrict a, const float *restrict b, int64_t n) {
    float tot = 0.0f;
#pragma omp simd reduction(+ : total)
    for (int64_t k = 0; k < n; k++) tot += a[k] * b[k];
    return tot;
}

static inline void *scr_zeroed(int slot, int64_t cnt) {
    void *pointer = scr(slot, cnt);
    memset(pointer, 0, (size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
    return pointer;
}

static inline double dot(const double *restrict a, const double *restrict b, int64_t n) {
    double tot = 0.0;
#pragma omp simd reduction(+ : total)
    for (int64_t k = 0; k < n; k++) tot += a[k] * b[k];
    return tot;
}

/* Sum per-thread accumulators parts[thread][count] into output[count]. */
static inline void reduce(double *restrict out, const double *parts, int64_t cnt, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t t = 0; t < cnt; t++) {
        double tot = 0.0;
        for (int64_t thr = 0; thr < nthreads; thr++) tot += parts[thr * cnt + t];
        out[t] = tot;
    }
}
