/* Kernels of src/runtime.c. */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../gdft_drv.h"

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
void gdft_grp_sum(float * out, int64_t grps, const int64_t * own, const float * rows, int64_t items, int64_t wid);

#ifdef __cplusplus
}
#endif
