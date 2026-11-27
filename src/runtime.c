#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "gdft_align.h"


/* Reductions that turn per-item rows into per-group rows, such as per-function gradient rows into per-atom rows. */


/* Accumulate rows (items, width) into output (groups, width) by the owner of each row, zeroing the output first. */
void gdft_grouped_sum(float *out, int64_t groups, const int64_t *owners, const float *rows, int64_t items,
                      int64_t wid) {
    memset(out, 0, (size_t)(groups * wid) * sizeof(float));
    for (int64_t item = 0; item < items; item++) {
        const int64_t group = owners[item];
        const float *restrict src = rows + item * wid;
        float *restrict tgt = out + group * wid;
#pragma omp simd
        for (int64_t col = 0; col < wid; col++) tgt[col] += src[col];
    }
}
