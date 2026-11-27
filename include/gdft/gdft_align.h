/* Cache-line packing for the hot kernels: every buffer the scratch allocators hand out starts on a 64-byte boundary,
 * so a kernel that tells the compiler that fact gets aligned loads and stores and vectors the loop with the widest
 * instruction the target has instead of falling back to unaligned moves with a split-load penalty. A row of a matrix
 * whose width is not a multiple of the vector width is worse than unaligned: it starts each row at a different offset
 * and no loop over it can be assumed aligned at all, which is why widths are padded with GDFT_ROWS. */
#pragma once
#include <stddef.h>

/* Bytes in a cache line, and in a 256-bit AVX register; rounding strides to the former keeps every row aligned. */
enum { GDFT_CACHE_LINE = 64, GDFT_FLOATS_PER_LINE = 16 };

/* Round a row width in floats up to a whole number of cache lines, so consecutive rows stay aligned. */
static inline size_t gdft_rows(size_t wid) { return (wid + GDFT_FLOATS_PER_LINE - 1) & ~(size_t)(GDFT_FLOATS_PER_LINE - 1); }

/* Tell the compiler a pointer handed out by gdft_scratch, gdft_take or an aligned allocation is 64-byte aligned. */
#if defined(__clang__) || defined(__GNUC__)
#define GDFT_ALIGNED(pointer, bytes) __builtin_assume_aligned((pointer), (bytes))
#else
#define GDFT_ALIGNED(pointer, bytes) (pointer)
#endif
