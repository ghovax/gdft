/**
 * @file gdft_align.h
 * @brief Cache-line alignment and row-stride padding helpers for hot kernels.
 *
 * Every buffer handed out by the scratch and arena allocators starts on a 64-byte boundary.
 * Rounding matrix row widths with gdft_rows() ensures every row remains 64-byte aligned.
 */
#pragma once
#include <stddef.h>

/** @brief Alignment constants for cache lines and 256-bit AVX float vectors. */
enum {
    GDFT_CACHE_LINE = 64, /**< Size of a CPU cache line in bytes. */
    GDFT_FLINE = 8, /**< Number of float64 elements per 64-byte cache line. */
    GDFT_DLINE = 8 /**< Alias: number of float64 elements per 64-byte cache line. */
};

/**
 * @brief Round a row width in doubles up to a whole number of cache lines.
 * @param wid Unpadded row width in float64 elements.
 * @return Padded row width in float64 elements (multiple of GDFT_FLINE).
 */
static inline size_t gdft_rows(size_t wid) { return (wid + GDFT_FLINE - 1) & ~(size_t)(GDFT_FLINE - 1); }

/**
 * @def GDFT_ALIGNED(pointer, bytes)
 * @brief Hint to the compiler that a pointer has the given byte alignment.
 * @param pointer Pointer expression to annotate.
 * @param bytes   Alignment in bytes (typically GDFT_CACHE_LINE).
 */
#if defined(__clang__) || defined(__GNUC__)
#define GDFT_ALIGNED(pointer, bytes) __builtin_assume_aligned((pointer), (bytes))
#else
#define GDFT_ALIGNED(pointer, bytes) (pointer)
#endif
