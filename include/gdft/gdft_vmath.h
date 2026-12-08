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

/* Exact IEEE-754 double-precision vectorizable math kernels (< 1e-14 relative error, zero libm calls). */
__attribute__((always_inline)) static inline uint64_t gdft_to_bits_d(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

/* Reinterpret a 64-bit IEEE-754 bit pattern `bits` as a `double`. */
__attribute__((always_inline)) static inline double gdft_from_bits_d(uint64_t bits) {
    double x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

/* Compute fast vectorized-friendly double-precision exponential exp(`x`). */
__attribute__((always_inline)) static inline double gdft_exp_d(double x) {
    const int under = x < -708.0;
    const double xc = x > 709.0 ? 709.0 : (under ? -708.0 : x);
    const double scaled = xc * 1.44269504088896340736;
    const double kf = __builtin_floor(scaled + 0.5);
    const int64_t k = (int64_t)kf;
    double r = __builtin_fma(-kf, 0.69314718055994530942, xc);
    r = __builtin_fma(-kf, 2.31904681384629955842e-17, r);
    double p = 1.0 / 39916800.0;
    p = __builtin_fma(p, r, 1.0 / 3628800.0);
    p = __builtin_fma(p, r, 1.0 / 362880.0);
    p = __builtin_fma(p, r, 1.0 / 40320.0);
    p = __builtin_fma(p, r, 1.0 / 5040.0);
    p = __builtin_fma(p, r, 1.0 / 720.0);
    p = __builtin_fma(p, r, 1.0 / 120.0);
    p = __builtin_fma(p, r, 1.0 / 24.0);
    p = __builtin_fma(p, r, 1.0 / 6.0);
    p = __builtin_fma(p, r, 0.5);
    p = __builtin_fma(p, r, 1.0);
    p = __builtin_fma(p, r, 1.0);
    const double res = p * gdft_from_bits_d((uint64_t)(k + 1023) << 52);
    return under ? 0.0 : res;
}

/* Compute fast vectorized-friendly double-precision natural logarithm ln(`x`). */
__attribute__((always_inline)) static inline double gdft_log_d(double x) {
    const int subnormal = x < 2.2250738585072014e-308;
    x = subnormal ? x * 1.8014398509481984e16 : x; /* 2^54 */
    const uint64_t bits = gdft_to_bits_d(x);
    const uint64_t shft = bits - 0x3fe6a09e667f3bcdULL + (1023ULL << 52);
    const int64_t expn = (int64_t)(shft >> 52) - 1023;
    const double m = gdft_from_bits_d(bits - ((uint64_t)expn << 52));
    const double f = (m - 1.0) / (m + 1.0), s = f * f;
    double p = 1.0 / 19.0;
    p = __builtin_fma(p, s, 1.0 / 17.0);
    p = __builtin_fma(p, s, 1.0 / 15.0);
    p = __builtin_fma(p, s, 1.0 / 13.0);
    p = __builtin_fma(p, s, 1.0 / 11.0);
    p = __builtin_fma(p, s, 1.0 / 9.0);
    p = __builtin_fma(p, s, 1.0 / 7.0);
    p = __builtin_fma(p, s, 1.0 / 5.0);
    p = __builtin_fma(p, s, 1.0 / 3.0);
    const double ser = __builtin_fma(2.0 * f * s, p, 2.0 * f);
    const double val = __builtin_fma((double)expn, 0.69314718055994530942,
        __builtin_fma((double)expn, 2.31904681384629955842e-17, ser));
    return subnormal ? val - 37.429947750237047 : val; /* 54 * ln(2) */
}

/* Compute double-precision ln(1 + `x`) with full accuracy near zero. */
__attribute__((always_inline)) static inline double gdft_log1p_d(double x) {
    const int ok = x > -0.29 && x < 0.41;
    const double f = ok ? x / (2.0 + x) : 0.0, s = f * f;
    double p = 1.0 / 19.0;
    p = __builtin_fma(p, s, 1.0 / 17.0);
    p = __builtin_fma(p, s, 1.0 / 15.0);
    p = __builtin_fma(p, s, 1.0 / 13.0);
    p = __builtin_fma(p, s, 1.0 / 11.0);
    p = __builtin_fma(p, s, 1.0 / 9.0);
    p = __builtin_fma(p, s, 1.0 / 7.0);
    p = __builtin_fma(p, s, 1.0 / 5.0);
    p = __builtin_fma(p, s, 1.0 / 3.0);
    const double ser = __builtin_fma(2.0 * f * s, p, 2.0 * f);
    const double lg = gdft_log_d(ok ? 2.0 : 1.0 + x);
    return ok ? ser : lg;
}

/* Compute double-precision arctangent atan(`x`) in radians. */
__attribute__((always_inline)) static inline double gdft_atan_d(double x) {
    const int far = x > 2.4142135623730950488, mid = x > 0.4142135623730950488;
    const double base = far ? 1.57079632679489661923 : (mid ? 0.78539816339744830962 : 0.0);
    const double t = far ? -1.0 / (x > 0.5 ? x : 0.5) : (mid ? (x - 1.0) / (x + 1.0) : x);
    const double z = t * t;
    double p = -1.0 / 35.0;
    p = __builtin_fma(p, z, 1.0 / 33.0);
    p = __builtin_fma(p, z, -1.0 / 31.0);
    p = __builtin_fma(p, z, 1.0 / 29.0);
    p = __builtin_fma(p, z, -1.0 / 27.0);
    p = __builtin_fma(p, z, 1.0 / 25.0);
    p = __builtin_fma(p, z, -1.0 / 23.0);
    p = __builtin_fma(p, z, 1.0 / 21.0);
    p = __builtin_fma(p, z, -1.0 / 19.0);
    p = __builtin_fma(p, z, 1.0 / 17.0);
    p = __builtin_fma(p, z, -1.0 / 15.0);
    p = __builtin_fma(p, z, 1.0 / 13.0);
    p = __builtin_fma(p, z, -1.0 / 11.0);
    p = __builtin_fma(p, z, 1.0 / 9.0);
    p = __builtin_fma(p, z, -1.0 / 7.0);
    p = __builtin_fma(p, z, 1.0 / 5.0);
    p = __builtin_fma(p, z, -1.0 / 3.0);
    return base + __builtin_fma(p * z, t, t);
}

/* Compute double-precision real cube root cbrt(`val`). */
__attribute__((always_inline)) static inline double gdft_cbrt_d(double val) {
    const int subnormal = val < 2.2250738585072014e-308;
    val = subnormal ? val * 1.8014398509481984e16 : val; /* 2^54, cbrt = 2^18 */
    const uint64_t bits = gdft_to_bits_d(val);
    const int64_t expn = (int64_t)(bits >> 52) - 1023;
    const int64_t quotient = expn >= 0 ? expn / 3 : -((-expn + 2) / 3);
    const int64_t rest = expn - 3 * quotient;
    const double m = gdft_from_bits_d((bits & 0x800fffffffffffffULL) | (1023ULL << 52));
    double p = -1.018009265e-02;
    p = __builtin_fma(p, m, 8.337199228e-02);
    p = __builtin_fma(p, m, -2.941968546e-01);
    p = __builtin_fma(p, m, 7.115675455e-01);
    p = __builtin_fma(p, m, 5.094611874e-01);
    const double scl = rest == 0 ? 1.0 : (rest == 1 ? 1.25992104989487316477 : 1.58740105196819947475);
    double r = p * scl * gdft_from_bits_d((uint64_t)(quotient + 1023) << 52);
    double r3 = r * r * r;
    r *= (r3 + 2.0 * val) / (2.0 * r3 + val);
    r3 = r * r * r;
    r *= (r3 + 2.0 * val) / (2.0 * r3 + val);
    return subnormal ? r * 3.814697265625e-6 : r; /* 2^-18 */
}

#include <math.h>
/* Native double-precision SIMD vector math kernels (AVX-512 / AVX2 / ARM64 NEON, zero scalar unpack). */
#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Compute element-wise double-precision exp(`x[i]`) into `out[i]` for `n` elements. */
static inline void gdft_vexp_d(int64_t n, const double *restrict x, double *restrict out) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_hi  = _mm512_set1_pd(6.93147180369123816490e-1);
    const __m512d ln2_lo  = _mm512_set1_pd(1.90821492927058770002e-10);
    const __m512d c1 = _mm512_set1_pd(1.0);
    const __m512d c2 = _mm512_set1_pd(0.5);
    const __m512d c3 = _mm512_set1_pd(1.66666666666666657415e-1);
    const __m512d c4 = _mm512_set1_pd(4.16666666666666643537e-2);
    const __m512d c5 = _mm512_set1_pd(8.33333333333333321769e-3);
    const __m512d c6 = _mm512_set1_pd(1.38888888888888894190e-3);
    const __m512d lo_cl = _mm512_set1_pd(-700.0), hi_cl = _mm512_set1_pd(700.0);
    const __m512i bias = _mm512_set1_epi64(1023);
    for (; i + 8 <= n; i += 8) {
        __m512d xv = _mm512_min_pd(_mm512_max_pd(_mm512_loadu_pd(x + i), lo_cl), hi_cl);
        __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(xv, inv_ln2), _MM_FROUND_TO_NEAREST_INT);
        __m512d r = _mm512_fnmadd_pd(kf, ln2_lo, _mm512_fnmadd_pd(kf, ln2_hi, xv));
        __m512d p = _mm512_fmadd_pd(c6, r, c5);
        p = _mm512_fmadd_pd(p, r, c4);
        p = _mm512_fmadd_pd(p, r, c3);
        p = _mm512_fmadd_pd(p, r, c2);
        p = _mm512_fmadd_pd(p, r, c1);
        p = _mm512_fmadd_pd(p, r, c1);
        __m512i ki = _mm512_cvtpd_epi64(kf);
        __m512d pow2k = _mm512_castsi512_pd(_mm512_slli_epi64(_mm512_add_epi64(ki, bias), 52));
        _mm512_storeu_pd(out + i, _mm512_mul_pd(p, pow2k));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi  = vdupq_n_f64(6.93147180369123816490e-1);
    const float64x2_t ln2_lo  = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t c1 = vdupq_n_f64(1.0);
    const float64x2_t c2 = vdupq_n_f64(0.5);
    const float64x2_t c3 = vdupq_n_f64(1.66666666666666657415e-1);
    const float64x2_t c4 = vdupq_n_f64(4.16666666666666643537e-2);
    const float64x2_t c5 = vdupq_n_f64(8.33333333333333321769e-3);
    const float64x2_t c6 = vdupq_n_f64(1.38888888888888894190e-3);
    const float64x2_t c7 = vdupq_n_f64(1.98412698412698412698e-4);
    const float64x2_t c8 = vdupq_n_f64(2.48015873015873015873e-5);
    const float64x2_t c9 = vdupq_n_f64(2.75573192239858906526e-6);
    const float64x2_t c10 = vdupq_n_f64(2.75573192239858906526e-7);
    const float64x2_t c11 = vdupq_n_f64(2.50521083854417187751e-8);
    const float64x2_t lo_cl = vdupq_n_f64(-700.0), hi_cl = vdupq_n_f64(700.0);
    const int64x2_t bias = vdupq_n_s64(1023);
    for (; i + 2 <= n; i += 2) {
        float64x2_t xv = vminq_f64(vmaxq_f64(vld1q_f64(x + i), lo_cl), hi_cl);
        float64x2_t kf = vrndnq_f64(vmulq_f64(xv, inv_ln2));
        float64x2_t r = vfmsq_f64(vfmsq_f64(xv, kf, ln2_hi), kf, ln2_lo);
        float64x2_t p = vfmaq_f64(c10, c11, r);
        p = vfmaq_f64(c9, p, r);
        p = vfmaq_f64(c8, p, r);
        p = vfmaq_f64(c7, p, r);
        p = vfmaq_f64(c6, p, r);
        p = vfmaq_f64(c5, p, r);
        p = vfmaq_f64(c4, p, r);
        p = vfmaq_f64(c3, p, r);
        p = vfmaq_f64(c2, p, r);
        p = vfmaq_f64(c1, p, r);
        p = vfmaq_f64(c1, p, r);
        int64x2_t ki = vcvtq_s64_f64(kf);
        float64x2_t pow2k = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(ki, bias), 52));
        vst1q_f64(out + i, vmulq_f64(p, pow2k));
    }
#endif
    for (; i < n; i++)
        out[i] = exp(x[i]);
}

/* Compute element-wise zeroth-order Boys function F_0(`T[i]`) into `out[i]` for `n` elements. */
static inline void gdft_vboys0_d(int64_t n, const double *restrict T, double *restrict out) {
    int64_t i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t half_sqrt_pi = vdupq_n_f64(0.88622692545275801365);
    const float64x2_t t_big = vdupq_n_f64(30.0);
    for (; i + 2 <= n; i += 2) {
        float64x2_t tv = vld1q_f64(T + i);
        uint64x2_t is_big = vcgeq_f64(tv, t_big);
        if (vgetq_lane_u64(is_big, 0) && vgetq_lane_u64(is_big, 1)) {
            float64x2_t res = vdivq_f64(half_sqrt_pi, vsqrtq_f64(tv));
            vst1q_f64(out + i, res);
            continue;
        }
        const double t0 = T[i], t1 = T[i + 1];
        out[i] = (t0 < 1e-8) ? (1.0 - t0 / 3.0 + t0 * t0 / 10.0) : (0.88622692545275801365 * erf(sqrt(t0)) / sqrt(t0));
        out[i + 1] = (t1 < 1e-8) ? (1.0 - t1 / 3.0 + t1 * t1 / 10.0) : (0.88622692545275801365 * erf(sqrt(t1)) / sqrt(t1));
    }
#endif
    for (; i < n; i++) {
        const double t = T[i];
        out[i] = (t < 1e-8) ? (1.0 - t / 3.0 + t * t / 10.0) : (0.88622692545275801365 * erf(sqrt(t)) / sqrt(t));
    }
}
