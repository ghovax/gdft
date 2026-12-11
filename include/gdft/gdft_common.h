/**
 * @file gdft_common.h
 * @brief Helpers shared by the C libraries: scratch buffers, dot products, thread IDs, and reductions.
 */
#pragma once
#include "gdft_trc.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "gdft_scratch.h"

/* CODATA 2022 physical constants (synchronized 1:1 with pint / Python). */
#define GDFT_PLANCK_JS 6.62607015e-34
#define GDFT_BOLTZMANN_JK 1.380649e-23
#define GDFT_LIGHT_CMS 2.99792458e10 /* speed of light in cm/s */
#define GDFT_HARTREE_J 4.3597447222059776e-18
#define GDFT_BOHR_M 5.291772105438828e-11
#define GDFT_DALTON_KG 1.66053906892e-27
#define GDFT_AVOGADRO 6.02214076e23
#define GDFT_ATM_PA 101325.0
#define GDFT_CALORIE_J 4.184

#define GDFT_BOHR_ANG 0.5291772105438828
#define GDFT_HA_EV 27.21138624598103
#define GDFT_HA_CM 219474.63136314
#define GDFT_HA_KCAL 627.5094740628942
#define GDFT_HA_KJ 2625.4996394791497
#define GDFT_HA_J 4.3597447222059776e-18
#define GDFT_AMU_ME 1822.8884862827604
#define GDFT_SPEED_LIGHT_AU 137.03599917685017
#define GDFT_ALPHA_FS (1.0 / GDFT_SPEED_LIGHT_AU)
#define GDFT_AU_KELVIN 315775.0248039855
#define GDFT_KB_HA (1.0 / GDFT_AU_KELVIN)
#define GDFT_AU_DEBYE 2.5417464714691644
#define GDFT_AU_FS 0.024188843265863413
#define GDFT_AU_GPA 29421.01575641275

/**
 * @def THREAD_ID()
 * @brief Current OpenMP thread index, or 0 when compiled without OpenMP.
 */
#ifdef _OPENMP
#include <omp.h>
#define THREAD_ID() omp_get_thread_num()
#else
#define THREAD_ID() 0
#endif

/**
 * @brief Return a persistent per-thread scratch buffer of @p cnt doubles.
 *
 * One fixed @p slot is assigned per call site of a translation unit; never freed.
 * Aborts if memory is exhausted.
 *
 * @param slot Fixed scratch slot index in [0, GDFT_NSCR).
 * @param cnt  Minimum number of double elements required.
 * @return 64-byte aligned pointer to at least @p cnt doubles.
 */
static inline void *scr(int slot, int64_t cnt) {
    void *pointer = gdft_scr(slot, (size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
    if (!pointer)
        abort();
    return pointer;
}

/**
 * @brief Return a persistent per-thread scratch buffer of @p cnt floats.
 * @param slot Fixed scratch slot index in [0, GDFT_NSCR).
 * @param cnt  Minimum number of float elements required.
 * @return 64-byte aligned pointer to at least @p cnt floats.
 */
static inline void *fscr(int slot, int64_t cnt) {
    void *pointer = gdft_scr(slot, (size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
    if (!pointer)
        abort();
    return pointer;
}

/**
 * @brief Return a persistent per-thread scratch buffer of @p cnt int64_t indices.
 * @param slot Fixed scratch slot index in [0, GDFT_NSCR).
 * @param cnt  Minimum number of int64_t elements required.
 * @return 64-byte aligned pointer to at least @p cnt int64_t values.
 */
static inline void *iscr(int slot, int64_t cnt) {
    void *pointer = gdft_scr(slot, (size_t)(cnt > 0 ? cnt : 1) * sizeof(int64_t));
    if (!pointer)
        abort();
    return pointer;
}

/**
 * @brief Return a zero-initialized per-thread scratch buffer of @p cnt floats.
 * @param slot Fixed scratch slot index in [0, GDFT_NSCR).
 * @param cnt  Number of float elements to allocate and zero.
 * @return 64-byte aligned pointer to @p cnt zeroed floats.
 */
static inline void *fscr_zero(int slot, int64_t cnt) {
    void *pointer = fscr(slot, cnt);
    memset(pointer, 0, (size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
    return pointer;
}

/**
 * @brief Sum per-thread single-precision accumulators @p parts[thread][cnt] into @p out[cnt].
 * @param out      Output array of length @p cnt.
 * @param parts    Per-thread partial sums of shape (@p nthreads, @p cnt).
 * @param cnt      Number of elements per thread buffer.
 * @param nthreads Number of thread buffers to reduce.
 */
static inline void freduce(double *restrict out, const double *parts, int64_t cnt, int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("linalg");
#pragma omp for schedule(static) nowait
        for (int64_t t = 0; t < cnt; t++) {
            double tot = 0.0;
            for (int64_t thr = 0; thr < nthreads; thr++)
                tot += parts[thr * cnt + t];
            out[t] = tot;
        }
    }
}

/**
 * @brief Compute single-precision SIMD dot product of two vectors of length @p n.
 * @param a First input vector of length @p n.
 * @param b Second input vector of length @p n.
 * @param n Vector length.
 * @return Dot product sum_k a[k] * b[k].
 */
static inline double fdot(const double *restrict a, const double *restrict b, int64_t n) {
    double tot = 0.0;
#pragma omp simd reduction(+ : tot)
    for (int64_t k = 0; k < n; k++)
        tot += a[k] * b[k];
    return tot;
}

/**
 * @brief Return a zero-initialized per-thread scratch buffer of @p cnt doubles.
 * @param slot Fixed scratch slot index in [0, GDFT_NSCR).
 * @param cnt  Number of double elements to allocate and zero.
 * @return 64-byte aligned pointer to @p cnt zeroed doubles.
 */
static inline void *dscr_zero(int slot, int64_t cnt) {
    void *pointer = scr(slot, cnt);
    memset(pointer, 0, (size_t)(cnt > 0 ? cnt : 1) * sizeof(double));
    return pointer;
}

/**
 * @brief Compute double-precision SIMD dot product of two vectors of length @p n.
 * @param a First input vector of length @p n.
 * @param b Second input vector of length @p n.
 * @param n Vector length.
 * @return Dot product sum_k a[k] * b[k].
 */
static inline double dot(const double *restrict a, const double *restrict b, int64_t n) {
    double tot = 0.0;
#pragma omp simd reduction(+ : tot)
    for (int64_t k = 0; k < n; k++)
        tot += a[k] * b[k];
    return tot;
}

/**
 * @brief Sum per-thread double-precision accumulators @p parts[thread][cnt] into @p out[cnt].
 * @param out      Output array of length @p cnt.
 * @param parts    Per-thread partial sums of shape (@p nthreads, @p cnt).
 * @param cnt      Number of elements per thread buffer.
 * @param nthreads Number of thread buffers to reduce.
 */
static inline void reduce(double *restrict out, const double *parts, int64_t cnt, int64_t nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("linalg");
#pragma omp for schedule(static) nowait
        for (int64_t t = 0; t < cnt; t++) {
            double tot = 0.0;
            for (int64_t thr = 0; thr < nthreads; thr++)
                tot += parts[thr * cnt + t];
            out[t] = tot;
        }
    }
}
