/**
 * @file gdft_rng.h
 * @brief Shared deterministic C11 splitmix64 and xoshiro256** PRNG helpers.
 */
#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Full circle constant 2*pi used by Box-Muller Gaussian sampling. */
#define GDFT_RNG_TWO_PI 6.283185307179586476925286766559
/** @brief Reciprocal of 2^53 for 53-bit IEEE 754 float64 uniform conversion. */
#define GDFT_RNG_INV_2P53 (1.0 / 9007199254740992.0)
/** @brief Lower clamp on uniform variate u1 in closed-open Box-Muller sampling. */
#define GDFT_RNG_U_MIN 1e-300

/** @brief Deterministic 256-bit xoshiro256** PRNG state with optional Box-Muller spare. */
typedef struct {
    uint64_t s[4]; /**< 256-bit xoshiro256** state words. */
    int has_spare; /**< Non-zero when @ref spare holds an unused Box-Muller normal variate. */
    double spare;  /**< Cached second standard normal variate from Box-Muller pair. */
} gdft_rng;

/**
 * @brief Advance a 64-bit splitmix64 mixing state and return the mixed word.
 *
 * @param[in,out] x Pointer to 64-bit splitmix64 state.
 * @return Mixed 64-bit unsigned integer.
 */
static inline uint64_t gdft_splitmix64(uint64_t *x) {
    uint64_t z = (*x += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

/**
 * @brief Rotate a 64-bit unsigned integer left by @p k bits.
 *
 * @param[in] x Value to rotate.
 * @param[in] k Bit rotation count in [1, 63].
 * @return Rotated 64-bit unsigned integer.
 */
static inline uint64_t gdft_rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

/**
 * @brief Seed a xoshiro256** PRNG state from a 64-bit seed via splitmix64.
 *
 * @param[out] r    PRNG state to initialize.
 * @param[in]  seed 64-bit deterministic seed.
 */
static inline void gdft_rng_seed(gdft_rng *r, uint64_t seed) {
    uint64_t z = seed;
    r->s[0] = gdft_splitmix64(&z);
    r->s[1] = gdft_splitmix64(&z);
    r->s[2] = gdft_splitmix64(&z);
    r->s[3] = gdft_splitmix64(&z);
    r->has_spare = 0;
    r->spare = 0.0;
}

/**
 * @brief Seed an independent PRNG stream from a base seed and stream index.
 *
 * @param[out] r      PRNG state to initialize.
 * @param[in]  seed   64-bit base deterministic seed.
 * @param[in]  stream Non-negative stream index (e.g. walker index).
 */
static inline void gdft_rng_seed_stream(gdft_rng *r, uint64_t seed, uint64_t stream) {
    gdft_rng_seed(r, seed + UINT64_C(0x9E3779B97F4A7C15) * (stream + 1ULL));
}

/**
 * @brief Generate the next 64-bit unsigned integer using xoshiro256**.
 *
 * @param[in,out] r PRNG state.
 * @return Uniformly distributed 64-bit unsigned integer.
 */
static inline uint64_t gdft_rng_u64(gdft_rng *r) {
    const uint64_t result = gdft_rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = gdft_rotl64(r->s[3], 45);
    return result;
}

/**
 * @brief Generate a 53-bit uniform float64 in the half-open interval [0, 1).
 *
 * @param[in,out] r PRNG state.
 * @return Uniform float64 in [0, 1).
 */
static inline double gdft_rng_u01(gdft_rng *r) {
    return (double)(gdft_rng_u64(r) >> 11) * GDFT_RNG_INV_2P53;
}

/**
 * @brief Generate a 53-bit uniform float64 in the open interval (0, 1).
 *
 * @param[in,out] r PRNG state.
 * @return Strictly positive uniform float64 in (0, 1).
 */
static inline double gdft_rng_u01_open(gdft_rng *r) {
    return ((double)(gdft_rng_u64(r) >> 11) + 0.5) * GDFT_RNG_INV_2P53;
}

/**
 * @brief Draw a single standard normal variate N(0, 1) via cached Box-Muller.
 *
 * @param[in,out] r PRNG state.
 * @return Standard normal float64 variate.
 */
static inline double gdft_rng_gauss(gdft_rng *r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    double u1 = gdft_rng_u01(r);
    if (u1 < GDFT_RNG_U_MIN)
        u1 = GDFT_RNG_U_MIN;
    const double u2 = gdft_rng_u01(r);
    const double mag = sqrt(-2.0 * log(u1));
    r->spare = mag * sin(GDFT_RNG_TWO_PI * u2);
    r->has_spare = 1;
    return mag * cos(GDFT_RNG_TWO_PI * u2);
}

/**
 * @brief Fill a vector of @p n standard normal variates N(0, 1) via pairwise Box-Muller.
 *
 * Uses open-interval (0, 1) uniform draws without mutating the scalar spare cache.
 *
 * @param[in,out] r   PRNG state.
 * @param[in]     n   Number of normal variates to generate.
 * @param[out]    out Caller-allocated buffer of length @p n.
 */
static inline void gdft_rng_gauss_vec(gdft_rng *r, int64_t n, double *out) {
    for (int64_t i = 0; i < n; i += 2) {
        const double u1 = gdft_rng_u01_open(r);
        const double u2 = gdft_rng_u01_open(r);
        const double rad = sqrt(-2.0 * log(u1));
        const double ang = GDFT_RNG_TWO_PI * u2;
        out[i] = rad * cos(ang);
        if (i + 1 < n)
            out[i + 1] = rad * sin(ang);
    }
}

#ifdef __cplusplus
}
#endif
