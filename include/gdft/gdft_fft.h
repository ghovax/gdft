/**
 * @file gdft_fft.h
 * @brief Portable double-precision 1D and 3D complex Fast Fourier Transforms.
 *
 * Implements radix-2 Cooley-Tukey and arbitrary-length Bluestein chirp-Z
 * transforms backed by thread-local gdft_arena scratch with OpenMP axis
 * parallelism and zero hot-path heap allocation.
 */
#pragma once
#include <stdint.h>

/**
 * @brief Compute an in-place 1D complex FFT on split real/imaginary arrays.
 *
 * Evaluates @f$ X_m = \sum_{k=0}^{n-1} x_k \exp(\mathrm{sign} \cdot 2\pi i k m / n) @f$,
 * optionally divided by @p n when @p normalize is non-zero.
 *
 * @param n         Transform length (arbitrary positive integer).
 * @param re        Real part array of length @p n, transformed in place.
 * @param im        Imaginary part array of length @p n, transformed in place.
 * @param sign      Transform exponent sign (-1 for forward, +1 for backward).
 * @param normalize Non-zero to divide the transformed output by @p n.
 * @return 0 on success, or -1 on invalid arguments or arena exhaustion.
 */
int gdft_fft1d(int64_t n, double *re, double *im, int sign, int normalize);

/**
 * @brief Compute an in-place 1D complex FFT on an interleaved complex array.
 *
 * Operates on @p z laid out as @c [re_0, im_0, re_1, im_1, ...] (binary
 * identical to C11 @c double _Complex[n]).
 *
 * @param n         Transform length (arbitrary positive integer).
 * @param z         Interleaved complex buffer of length @c 2 * n, transformed in place.
 * @param sign      Transform exponent sign (-1 for forward, +1 for backward).
 * @param normalize Non-zero to divide the transformed output by @p n.
 * @return 0 on success, or -1 on invalid arguments or arena exhaustion.
 */
int gdft_fft1d_z(int64_t n, double *z, int sign, int normalize);

/**
 * @brief Compute an in-place 3D complex FFT on split real/imaginary grids.
 *
 * Grids are stored in row-major @c (nx, ny, nz) order with @c nz fastest.
 * Uses OpenMP parallelism across independent 1D transform lines.
 *
 * @param nx        Grid extent along the first axis.
 * @param ny        Grid extent along the second axis.
 * @param nz        Grid extent along the third (contiguous) axis.
 * @param re        Real part grid of length @c nx * ny * nz, transformed in place.
 * @param im        Imaginary part grid of length @c nx * ny * nz, transformed in place.
 * @param sign      Transform exponent sign (-1 for forward, +1 for backward).
 * @param normalize Non-zero to divide the transformed output by @c nx * ny * nz.
 * @param nthreads  Worker thread count (values <= 1 run serially).
 * @return 0 on success, or -1 on invalid arguments or arena exhaustion.
 */
int gdft_fft3d(int64_t nx, int64_t ny, int64_t nz, double *re, double *im, int sign, int normalize, int nthreads);

/**
 * @brief Compute an in-place 3D complex FFT on an interleaved complex grid.
 *
 * Grid is stored in row-major @c (nx, ny, nz) order with interleaved
 * @c [re, im] pairs (binary identical to C11 @c double _Complex[nx*ny*nz]).
 *
 * @param nx        Grid extent along the first axis.
 * @param ny        Grid extent along the second axis.
 * @param nz        Grid extent along the third (contiguous) axis.
 * @param z         Interleaved complex grid of length @c 2 * nx * ny * nz, transformed in place.
 * @param sign      Transform exponent sign (-1 for forward, +1 for backward).
 * @param normalize Non-zero to divide the transformed output by @c nx * ny * nz.
 * @param nthreads  Worker thread count (values <= 1 run serially).
 * @return 0 on success, or -1 on invalid arguments or arena exhaustion.
 */
int gdft_fft3d_z(int64_t nx, int64_t ny, int64_t nz, double *z, int sign, int normalize, int nthreads);
