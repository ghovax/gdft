/* Kernels of src/runtime.c. */
#pragma once
#include "../gdft_drv.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Accumulate per-item rows into per-group output rows by owner index.
 *
 * Zeroes @p out and computes @f$ \text{out}[g, c] = \sum_{i:\,\text{owners}[i]=g} \text{rows}[i, c] @f$ for each group @f$ g \in [0, \text{groups}) @f$ and column @f$ c \in [0, \text{wid}) @f$.
 * @param[out] out Output group-summed matrix of shape `(groups, wid)` in row-major order.
 * @param[in] groups Number of destination groups.
 * @param[in] owners Group index array of length `items`, with entries in `[0, groups)`.
 * @param[in] rows Input row matrix of shape `(items, wid)` in row-major order.
 * @param[in] items Number of input rows.
 * @param[in] wid Row width (number of columns per row).
 */
void gdft_grp_sum(double *out, int64_t grps, const int64_t *own, const double *rows, int64_t items, int64_t wid);

/* NUMA first-touch parallel buffer initialization matching static OpenMP consumer schedules. */
void gdft_numa_zero(double *buf, int64_t n, int nthreads);
/* Parallel-fill `n` doubles in `buf` with `val` across `nthreads` threads for NUMA first-touch placement. */
void gdft_numa_fill(double *buf, int64_t n, double val, int nthreads);


/* Top-level 64-byte aligned NUMA first-touch allocation (setup paths only, never hot loops). */
void *gdft_numa_alloc_touch(size_t bytes, int nthreads);

#ifdef __cplusplus
}
#endif
