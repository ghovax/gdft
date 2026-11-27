/**
 * @file gdft_vmath.h
 * @brief Inlinable, vectorizable exp, log, and cube-root approximations in float64 and float32.
 *
 * The @c _f variants are single-precision kernels accurate to ~2 ulp (exp within 8e-8 relative,
 * log within 8e-6 absolute). Arguments of gdft_log() and gdft_cbrt() must be positive and normal.
 */
#pragma once
#include <stdint.h>
#include <string.h>

/**
 * @brief Reinterpret a 64-bit unsigned integer bit pattern as a double.
 * @param bits IEEE-754 binary64 bit pattern.
 * @return Double-precision floating-point value.
 */
__attribute__((always_inline)) static inline double gdft_from_bits(uint64_t bits) {
    double val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

/**
 * @brief Reinterpret a double-precision value as a 64-bit unsigned integer bit pattern.
 * @param val Double-precision floating-point value.
 * @return IEEE-754 binary64 bit pattern.
 */
__attribute__((always_inline)) static inline uint64_t gdft_to_bits(double val) {
    uint64_t bits;
    memcpy(&bits, &val, sizeof(bits));
    return bits;
}

/**
 * @brief Vectorizable double-precision exponential @c exp(x).
 *
 * Computes @c 2^k * exp(r) with @c |r| <= ln(2)/2; arguments outside [-708, 709] saturate.
 *
 * @param x Input exponent.
 * @return Approximation to @c exp(x).
 */
__attribute__((always_inline)) static inline double gdft_exp(double x) {
    x = x < -708.0 ? -708.0 : (x > 709.0 ? 709.0 : x);
    const double k = __builtin_nearbyint(x * 1.44269504088896340736);
    const double r = __builtin_fma(k, -1.90821492927058770002e-10, __builtin_fma(k, -6.93147180369123816490e-01, x));
    double p = 1.6059043836821613e-10;
    p = p * r + 2.08767569878681e-09;
    p = p * r + 2.505210838544172e-08;
    p = p * r + 2.755731922398589e-07;
    p = p * r + 2.7557319223985893e-06;
    p = p * r + 2.48015873015873e-05;
    p = p * r + 1.984126984126984e-04;
    p = p * r + 1.388888888888889e-03;
    p = p * r + 8.333333333333333e-03;
    p = p * r + 4.1666666666666664e-02;
    p = p * r + 1.6666666666666666e-01;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return p * gdft_from_bits((uint64_t)(uint32_t)((int32_t)k + 1023) << 52);
}

/**
 * @brief Vectorizable double-precision natural logarithm @c log(x).
 * @param x Positive normal double-precision argument.
 * @return Approximation to @c ln(x).
 */
__attribute__((always_inline)) static inline double gdft_log(double x) {
    const uint64_t bits = gdft_to_bits(x);
    const uint64_t shifted = bits - 0x3fe6a09e667f3bcdULL + (1023ULL << 52);
    const int32_t expo = (int32_t)(shifted >> 52) - 1023;
    const double m = gdft_from_bits(bits - ((uint64_t)(int64_t)expo << 52));
    const double f = (m - 1.0) / (m + 1.0), s = f * f;
    double p = 1.0 / 21.0;
    p = p * s + 1.0 / 19.0;
    p = p * s + 1.0 / 17.0;
    p = p * s + 1.0 / 15.0;
    p = p * s + 1.0 / 13.0;
    p = p * s + 1.0 / 11.0;
    p = p * s + 1.0 / 9.0;
    p = p * s + 1.0 / 7.0;
    p = p * s + 1.0 / 5.0;
    p = p * s + 1.0 / 3.0;
    const double e = (double)expo;
    return e * 6.93147180369123816490e-01 + (2.0 * f + (2.0 * f * s * p + e * 1.90821492927058770002e-10));
}

/**
 * @brief Vectorizable double-precision cube root @c cbrt(val) with one Halley refinement step.
 * @param val Positive normal double-precision argument.
 * @return Approximation to @c val^(1/3).
 */
__attribute__((always_inline)) static inline double gdft_cbrt(double val) {
    const double estimate = gdft_exp((1.0 / 3.0) * gdft_log(val));
    const double cubed = estimate * estimate * estimate;
    return estimate * ((cubed + 2.0 * val) / (2.0 * cubed + val));
}

/**
 * @brief Reinterpret a 32-bit unsigned integer bit pattern as a float.
 * @param bits IEEE-754 binary32 bit pattern.
 * @return Single-precision floating-point value.
 */
__attribute__((always_inline)) static inline float gdft_from_bits_f(uint32_t bits) {
    float val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

/**
 * @brief Reinterpret a single-precision value as a 32-bit unsigned integer bit pattern.
 * @param val Single-precision floating-point value.
 * @return IEEE-754 binary32 bit pattern.
 */
__attribute__((always_inline)) static inline uint32_t gdft_to_bits_f(float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    return bits;
}

/**
 * @brief Vectorizable single-precision exponential @c exp(x) within 8e-8 relative error.
 *
 * Arguments outside [-87, 88] saturate at those bounds.
 *
 * @param x Input exponent.
 * @return Approximation to @c exp(x).
 */
__attribute__((always_inline)) static inline float gdft_exp_f(float x) {
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    const float k = __builtin_nearbyintf(x * 1.4426950408889634f);
    const float r = __builtin_fmaf(k, -6.9314575195312500e-01f, x);
    const float rem = __builtin_fmaf(k, -1.4286067653032e-06f, r);
    float p = 1.9875691500e-4f;
    p = __builtin_fmaf(p, rem, 1.3981999507e-3f);
    p = __builtin_fmaf(p, rem, 8.3334519073e-3f);
    p = __builtin_fmaf(p, rem, 4.1665795894e-2f);
    p = __builtin_fmaf(p, rem, 1.6666665459e-1f);
    p = __builtin_fmaf(p, rem, 5.0000001201e-1f);
    p = __builtin_fmaf(p, rem, 1.0f);
    p = __builtin_fmaf(p, rem, 1.0f);
    return p * gdft_from_bits_f((uint32_t)((int32_t)k + 127) << 23);
}

/**
 * @brief Vectorizable single-precision natural logarithm @c log(x) within 8e-6 absolute error.
 *
 * Subnormal positive inputs are rescaled by @c 2^24 before evaluation.
 *
 * @param x Positive single-precision argument.
 * @return Approximation to @c ln(x).
 */
__attribute__((always_inline)) static inline float gdft_log_f(float x) {
    const int subnormal = x < 1.17549435e-38f;
    x = subnormal ? x * 1.6777216e7f : x;
    const uint32_t bits = gdft_to_bits_f(x);
    const uint32_t shifted = bits - 0x3f3504f3u + (127u << 23);
    const int32_t expo = (int32_t)(shifted >> 23) - 127;
    const float m = gdft_from_bits_f(bits - ((uint32_t)(int64_t)expo << 23));
    const float f = (m - 1.0f) / (m + 1.0f), squared = f * f;
    float p = 1.0f / 15.0f;
    p = __builtin_fmaf(p, squared, 1.0f / 13.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 11.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 9.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 7.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 5.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 3.0f);
    const float val = __builtin_fmaf((float)expo, 6.93147180369123816490e-01f, 2.0f * f + 2.0f * f * squared * p);
    return subnormal ? val - 1.6635532e1f : val;
}

/**
 * @brief Vectorizable single-precision cube root @c cbrt(val) within 2 ulp.
 *
 * Uses exponent splitting, a degree-4 polynomial on [1, 2), and one Newton refinement step.
 *
 * @param val Positive single-precision argument.
 * @return Approximation to @c val^(1/3).
 */
__attribute__((always_inline)) static inline float gdft_cbrt_f(float val) {
    const int subnormal = val < 1.17549435e-38f;
    val = subnormal ? val * 1.6777216e7f : val; /* 2^24, whose cube root is 256 */
    const uint32_t bits = gdft_to_bits_f(val);
    const int32_t expo = (int32_t)(bits >> 23) - 127;
    const int32_t quotient = expo >= 0 ? expo / 3 : -((-expo + 2) / 3);
    const int32_t rest = expo - 3 * quotient;
    const float m = gdft_from_bits_f((bits & 0x807fffffu) | (127u << 23));
    float p = -1.018009265e-02f;
    p = __builtin_fmaf(p, m, 8.337199228e-02f);
    p = __builtin_fmaf(p, m, -2.941968546e-01f);
    p = __builtin_fmaf(p, m, 7.115675455e-01f);
    p = __builtin_fmaf(p, m, 5.094611874e-01f);
    const float scl = rest == 0 ? 1.0f : (rest == 1 ? 1.2599210498948732f : 1.5874010519681994f);
    const float estimate = p * scl * gdft_from_bits_f((uint32_t)(quotient + 127) << 23);
    const float root = (2.0f * estimate + val / (estimate * estimate)) * (1.0f / 3.0f);
    return subnormal ? root * 3.90625e-3f : root; /* /256 */
}
