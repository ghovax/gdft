/**
 * @file gdft_vmath.h
 * @brief Inlinable, vectorizable single-precision exp, log, log1p, and cube-root approximations.
 *
 * Accurate to ~2 ulp (exp within 8e-8 relative, log within 8e-6 absolute).
 */
#pragma once
#include <stdint.h>
#include <string.h>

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
    const uint32_t shft = bits - 0x3f3504f3u + (127u << 23);
    const int32_t expn = (int32_t)(shft >> 23) - 127;
    const float m = gdft_from_bits_f(bits - ((uint32_t)(int64_t)expn << 23));
    const float f = (m - 1.0f) / (m + 1.0f), squared = f * f;
    float p = 1.0f / 15.0f;
    p = __builtin_fmaf(p, squared, 1.0f / 13.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 11.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 9.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 7.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 5.0f);
    p = __builtin_fmaf(p, squared, 1.0f / 3.0f);
    const float val = __builtin_fmaf((float)expn, 6.93147180369123816490e-01f, 2.0f * f + 2.0f * f * squared * p);
    return subnormal ? val - 1.6635532e1f : val;
}

/**
 * @brief Vectorizable single-precision @c log(1 + x) for @c x > -1 with a small relative error.
 *
 * Near zero the series runs on @c x / (2 + x), which never forms @c 1 + x and so survives reassociating compiler
 * flags; elsewhere the logarithm is large enough that rounding @c 1 + x costs nothing relative to it.
 *
 * @param x Argument above -1.
 * @return Approximation to @c ln(1 + x).
 */
__attribute__((always_inline)) static inline float gdft_log1p_f(float x) {
    const int ok = x > -0.29f && x < 0.41f;
    const float f = ok ? x / (2.0f + x) : 0.0f, f2 = f * f;
    float p = 1.0f / 11.0f;
    p = __builtin_fmaf(p, f2, 1.0f / 9.0f);
    p = __builtin_fmaf(p, f2, 1.0f / 7.0f);
    p = __builtin_fmaf(p, f2, 1.0f / 5.0f);
    p = __builtin_fmaf(p, f2, 1.0f / 3.0f);
    const float ser = 2.0f * f + 2.0f * f * f2 * p;
    const float lg = gdft_log_f(ok ? 2.0f : 1.0f + x);
    return ok ? ser : lg;
}

/**
 * @brief Vectorizable single-precision arc tangent of a non-negative argument within 3 ulp.
 *
 * @param x Non-negative argument.
 * @return Approximation to @c atan(x).
 */
__attribute__((always_inline)) static inline float gdft_atan_f(float x) {
    const int far = x > 2.4142135f, mid = x > 0.41421357f;
    const float base = far ? 1.5707963f : (mid ? 0.7853982f : 0.0f);
    const float t = far ? -1.0f / (x > 0.5f ? x : 0.5f) : (mid ? (x - 1.0f) / (x + 1.0f) : x);
    const float z = t * t;
    float p = 8.05374449538e-2f;
    p = __builtin_fmaf(p, z, -1.38776856032e-1f);
    p = __builtin_fmaf(p, z, 1.99777106478e-1f);
    p = __builtin_fmaf(p, z, -3.33329491539e-1f);
    return base + __builtin_fmaf(p * z, t, t);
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
    const int32_t expn = (int32_t)(bits >> 23) - 127;
    const int32_t quotient = expn >= 0 ? expn / 3 : -((-expn + 2) / 3);
    const int32_t rest = expn - 3 * quotient;
    const float m = gdft_from_bits_f((bits & 0x807fffffu) | (127u << 23));
    float p = -1.018009265e-02f;
    p = __builtin_fmaf(p, m, 8.337199228e-02f);
    p = __builtin_fmaf(p, m, -2.941968546e-01f);
    p = __builtin_fmaf(p, m, 7.115675455e-01f);
    p = __builtin_fmaf(p, m, 5.094611874e-01f);
    const float scl = rest == 0 ? 1.0f : (rest == 1 ? 1.2599210498948732f : 1.5874010519681994f);
    const float est = p * scl * gdft_from_bits_f((uint32_t)(quotient + 127) << 23);
    const float root = (2.0f * est + val / (est * est)) * (1.0f / 3.0f);
    return subnormal ? root * 3.90625e-3f : root; /* /256 */
}
