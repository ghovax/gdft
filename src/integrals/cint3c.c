#include "../../include/gdft/gdft_vmath.h"
#include "cint3c.h"
#include "cint3c_tbl.h"
#include "gdft_hint.h"
#include <math.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define W2SET(hi, lo) wasm_f64x2_replace_lane(wasm_f64x2_splat(hi), 0, lo)
#ifdef __wasm_relaxed_simd__
#define W2FMA(a, b, c) wasm_f64x2_relaxed_madd(a, b, c)
#else
#define W2FMA(a, b, c) wasm_f64x2_add(wasm_f64x2_mul(a, b), c)
#endif
#endif

enum {
    _ATM_SLOTS = 6,
    _PTR_COORD = 1,
    _BAS_SLOTS = 8,
    _ATOM_OF = 0,
    _ANG_OF = 1,
    _NPRIM_OF = 2,
    _NCTR_OF = 3,
    _PTR_EXP = 5,
    _PTR_COEFF = 6,
};

static const double _PI25 = 34.9868366552497250;
static const double _SQRT_PI_HALF = 0.88622692545275801;

#define ALWAYS_INLINE __attribute__((always_inline)) static inline

static const uint8_t _CART_N[5] = { 1, 3, 6, 10, 15 };
static const uint8_t _SPH_N[5] = { 1, 3, 5, 7, 9 };
static const uint8_t _CART_XYZ[5][15][3] = {
    { { 0, 0, 0 } },
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 2, 0, 0 }, { 1, 1, 0 }, { 1, 0, 1 }, { 0, 2, 0 }, { 0, 1, 1 }, { 0, 0, 2 } },
    { { 3, 0, 0 }, { 2, 1, 0 }, { 2, 0, 1 }, { 1, 2, 0 }, { 1, 1, 1 }, { 1, 0, 2 }, { 0, 3, 0 }, { 0, 2, 1 }, { 0, 1, 2 }, { 0, 0, 3 } },
    { { 4, 0, 0 }, { 3, 1, 0 }, { 3, 0, 1 }, { 2, 2, 0 }, { 2, 1, 1 }, { 2, 0, 2 }, { 1, 3, 0 }, { 1, 2, 1 },
        { 1, 1, 2 }, { 1, 0, 3 }, { 0, 4, 0 }, { 0, 3, 1 }, { 0, 2, 2 }, { 0, 1, 3 }, { 0, 0, 4 } },
};

#ifdef __AVX2__
/* Fast AVX2 exp(x) for x <= 0 (accurate to < 1e-14 in double, zero libm calls). */
ALWAYS_INLINE __m256d avx2_exp_neg(__m256d x) {
    /* Clamp x < -708 to -708 so ldexp / integer exponent stays valid */
    const __m256d min_x = _mm256_set1_pd(-708.0);
    const __m256d mask_zero = _mm256_cmp_pd(x, min_x, _CMP_LT_OQ);
    x = _mm256_max_pd(x, min_x);
    const __m256d log2e = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(0.69314718055994530942);
    const __m256d ln2_lo = _mm256_set1_pd(2.31904681384629955842e-17);
    const __m256d n = _mm256_round_pd(_mm256_mul_pd(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(n, ln2_hi, x);
    r = _mm256_fnmadd_pd(n, ln2_lo, r);
    /* Degree-11 Taylor for exp(r), |r| <= ln(2)/2 */
    __m256d p = _mm256_set1_pd(1.0 / 39916800.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    /* Multiply by 2^n via IEEE-754 exponent bits */
    __m128i ni = _mm256_cvtpd_epi32(n);
    __m256i n64 = _mm256_cvtepi32_epi64(ni);
    n64 = _mm256_add_epi64(n64, _mm256_set1_epi64x(1023));
    n64 = _mm256_slli_epi64(n64, 52);
    __m256d pow2n = _mm256_castsi256_pd(n64);
    __m256d res = _mm256_mul_pd(p, pow2n);
    return _mm256_andnot_pd(mask_zero, res);
}

ALWAYS_INLINE void boys4_avx2(int mmax, __m256d T, __m256d *restrict F) {
    /* Fast 4-wide Boys for general T: table for T < 40, asymptotic for T >= 40 */
    const __m256d t_asymp = _mm256_set1_pd(40.0);
    const int asymp_mask = _mm256_movemask_pd(_mm256_cmp_pd(T, t_asymp, _CMP_GE_OQ));
    if (asymp_mask == 15) {
        const __m256d inv2t = _mm256_div_pd(_mm256_set1_pd(0.5), T);
        F[0] = _mm256_div_pd(_mm256_set1_pd(_SQRT_PI_HALF), _mm256_sqrt_pd(T));
        for (int m = 0; m < mmax; m++)
            F[m + 1] = _mm256_mul_pd(_mm256_set1_pd((double)(2 * m + 1)), _mm256_mul_pd(inv2t, F[m]));
        return;
    }
    if (asymp_mask == 0) {
        __m256d T_clamped = _mm256_min_pd(T, _mm256_set1_pd(39.999999));
        __m256d scaled = _mm256_mul_pd(T_clamped, _mm256_set1_pd(_BOYS_INV_DT));
        __m128i idx4 = _mm256_cvttpd_epi32(scaled);
        int idx[4];
        _mm_storeu_si128((__m128i *)idx, idx4);
        __m256d T0 = _mm256_fmadd_pd(_mm256_cvtepi32_pd(idx4), _mm256_set1_pd(_BOYS_DT), _mm256_set1_pd(0.5 * _BOYS_DT));
        __m256d nh = _mm256_sub_pd(T0, T_clamped);
        /* Gather 7 coefficients for each of the 4 lanes */
        const double *r0 = _BOYS_TBL[idx[0]] + mmax;
        const double *r1 = _BOYS_TBL[idx[1]] + mmax;
        const double *r2 = _BOYS_TBL[idx[2]] + mmax;
        const double *r3 = _BOYS_TBL[idx[3]] + mmax;
        __m256d fm = _mm256_mul_pd(_mm256_set_pd(r3[6], r2[6], r1[6], r0[6]), _mm256_set1_pd(1.0 / 720.0));
        fm = _mm256_fmadd_pd(fm, nh, _mm256_mul_pd(_mm256_set_pd(r3[5], r2[5], r1[5], r0[5]), _mm256_set1_pd(1.0 / 120.0)));
        fm = _mm256_fmadd_pd(fm, nh, _mm256_mul_pd(_mm256_set_pd(r3[4], r2[4], r1[4], r0[4]), _mm256_set1_pd(1.0 / 24.0)));
        fm = _mm256_fmadd_pd(fm, nh, _mm256_mul_pd(_mm256_set_pd(r3[3], r2[3], r1[3], r0[3]), _mm256_set1_pd(1.0 / 6.0)));
        fm = _mm256_fmadd_pd(fm, nh, _mm256_mul_pd(_mm256_set_pd(r3[2], r2[2], r1[2], r0[2]), _mm256_set1_pd(0.5)));
        fm = _mm256_fmadd_pd(fm, nh, _mm256_set_pd(r3[1], r2[1], r1[1], r0[1]));
        fm = _mm256_fmadd_pd(fm, nh, _mm256_set_pd(r3[0], r2[0], r1[0], r0[0]));
        F[mmax] = fm;
        if (mmax > 0) {
            __m256d ex = avx2_exp_neg(_mm256_sub_pd(_mm256_setzero_pd(), T));
            __m256d twoT = _mm256_add_pd(T, T);
            for (int m = mmax - 1; m >= 0; m--) {
                __m256d num = _mm256_fmadd_pd(twoT, F[m + 1], ex);
                F[m] = _mm256_mul_pd(num, _mm256_set1_pd(1.0 / (double)(2 * m + 1)));
            }
        }
        return;
    }
    /* Mixed lanes: scalar fallback per lane */
    double ts[4];
    _mm256_storeu_pd(ts, T);
    double fs[4][10];
    for (int l = 0; l < 4; l++) {
        const double t = ts[l];
        if (t < 1e-12) {
            const double t2 = 0.5 * t * t;
            for (int m = 0; m <= mmax; m++)
                fs[l][m] = 1.0 / (2 * m + 1) - t / (2 * m + 3) + t2 / (2 * m + 5);
        } else if (t >= 40.0) {
            const double inv2t = 0.5 / t;
            fs[l][0] = _SQRT_PI_HALF / sqrt(t);
            for (int m = 0; m < mmax; m++)
                fs[l][m + 1] = (double)(2 * m + 1) * inv2t * fs[l][m];
        } else {
            int idx = (int)(t * _BOYS_INV_DT);
            if (idx >= _BOYS_NBINS)
                idx = _BOYS_NBINS - 1;
            const double nh = ((double)idx + 0.5) * _BOYS_DT - t;
            const double *row = _BOYS_TBL[idx];
            double fm = row[mmax + 6] * (1.0 / 720.0);
            fm = fm * nh + row[mmax + 5] * (1.0 / 120.0);
            fm = fm * nh + row[mmax + 4] * (1.0 / 24.0);
            fm = fm * nh + row[mmax + 3] * (1.0 / 6.0);
            fm = fm * nh + row[mmax + 2] * 0.5;
            fm = fm * nh + row[mmax + 1];
            fm = fm * nh + row[mmax];
            fs[l][mmax] = fm;
            if (mmax > 0) {
                const double ex = exp(-t), twoT = 2.0 * t;
                for (int m = mmax - 1; m >= 0; m--)
                    fs[l][m] = (twoT * fs[l][m + 1] + ex) / (double)(2 * m + 1);
            }
        }
    }
    for (int m = 0; m <= mmax; m++)
        F[m] = _mm256_set_pd(fs[3][m], fs[2][m], fs[1][m], fs[0][m]);
}
#elif defined(__aarch64__)
/* Fast 2-wide ARM64 NEON exp(x) for x <= 0 (accurate to < 1e-14 in double, zero libm calls). */
ALWAYS_INLINE float64x2_t neon_exp_neg(float64x2_t x) {
    const float64x2_t min_x = vdupq_n_f64(-708.0);
    const uint64x2_t mask_zero = vcltq_f64(x, min_x);
    x = vmaxq_f64(x, min_x);
    const float64x2_t log2e = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0.69314718055994530942);
    const float64x2_t ln2_lo = vdupq_n_f64(2.31904681384629955842e-17);
    const float64x2_t n = vrndnq_f64(vmulq_f64(x, log2e));
    float64x2_t r = vfmsq_f64(x, n, ln2_hi);
    r = vfmsq_f64(r, n, ln2_lo);
    float64x2_t p = vdupq_n_f64(1.0 / 39916800.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    const int64x2_t ni = vcvtq_s64_f64(n);
    const int64x2_t bits = vshlq_n_s64(vaddq_s64(ni, vdupq_n_s64(1023)), 52);
    const float64x2_t pow2n = vreinterpretq_f64_s64(bits);
    const float64x2_t res = vmulq_f64(p, pow2n);
    return vbslq_f64(mask_zero, vdupq_n_f64(0.0), res);
}

ALWAYS_INLINE void boys2_neon(int mmax, float64x2_t T, float64x2_t *restrict F) {
    const uint64x2_t ge = vcgeq_f64(T, vdupq_n_f64(40.0));
    const uint64_t g0 = vgetq_lane_u64(ge, 0), g1 = vgetq_lane_u64(ge, 1);
    if (g0 && g1) {
        const float64x2_t inv2t = vdivq_f64(vdupq_n_f64(0.5), T);
        F[0] = vdivq_f64(vdupq_n_f64(_SQRT_PI_HALF), vsqrtq_f64(T));
        for (int m = 0; m < mmax; m++)
            F[m + 1] = vmulq_f64(vdupq_n_f64((double)(2 * m + 1)), vmulq_f64(inv2t, F[m]));
        return;
    }
    if (!g0 && !g1) {
        const float64x2_t Tc = vminq_f64(T, vdupq_n_f64(39.999999));
        const int64x2_t idx2 = vcvtq_s64_f64(vmulq_f64(Tc, vdupq_n_f64(_BOYS_INV_DT)));
        const int i0 = (int)vgetq_lane_s64(idx2, 0), i1 = (int)vgetq_lane_s64(idx2, 1);
        const float64x2_t T0 = vfmaq_f64(vdupq_n_f64(0.5 * _BOYS_DT), vcvtq_f64_s64(idx2), vdupq_n_f64(_BOYS_DT));
        const float64x2_t nh = vsubq_f64(T0, Tc);
        const double *r0 = _BOYS_TBL[i0] + mmax;
        const double *r1 = _BOYS_TBL[i1] + mmax;
        float64x2_t c6 = vsetq_lane_f64(r1[6], vdupq_n_f64(r0[6]), 1);
        float64x2_t c5 = vsetq_lane_f64(r1[5], vdupq_n_f64(r0[5]), 1);
        float64x2_t c4 = vsetq_lane_f64(r1[4], vdupq_n_f64(r0[4]), 1);
        float64x2_t c3 = vsetq_lane_f64(r1[3], vdupq_n_f64(r0[3]), 1);
        float64x2_t c2 = vsetq_lane_f64(r1[2], vdupq_n_f64(r0[2]), 1);
        float64x2_t c1 = vsetq_lane_f64(r1[1], vdupq_n_f64(r0[1]), 1);
        float64x2_t c0 = vsetq_lane_f64(r1[0], vdupq_n_f64(r0[0]), 1);
        float64x2_t fm = vmulq_f64(c6, vdupq_n_f64(1.0 / 720.0));
        fm = vfmaq_f64(vmulq_f64(c5, vdupq_n_f64(1.0 / 120.0)), fm, nh);
        fm = vfmaq_f64(vmulq_f64(c4, vdupq_n_f64(1.0 / 24.0)), fm, nh);
        fm = vfmaq_f64(vmulq_f64(c3, vdupq_n_f64(1.0 / 6.0)), fm, nh);
        fm = vfmaq_f64(vmulq_f64(c2, vdupq_n_f64(0.5)), fm, nh);
        fm = vfmaq_f64(c1, fm, nh);
        fm = vfmaq_f64(c0, fm, nh);
        F[mmax] = fm;
        if (mmax > 0) {
            const float64x2_t ex = neon_exp_neg(vnegq_f64(T));
            const float64x2_t twoT = vaddq_f64(T, T);
            for (int m = mmax - 1; m >= 0; m--) {
                const float64x2_t num = vfmaq_f64(ex, twoT, F[m + 1]);
                F[m] = vmulq_f64(num, vdupq_n_f64(1.0 / (double)(2 * m + 1)));
            }
        }
        return;
    }
    double ts[2];
    vst1q_f64(ts, T);
    double fs[2][10];
    for (int l = 0; l < 2; l++) {
        const double t = ts[l];
        if (t < 1e-12) {
            const double t2 = 0.5 * t * t;
            for (int m = 0; m <= mmax; m++)
                fs[l][m] = 1.0 / (2 * m + 1) - t / (2 * m + 3) + t2 / (2 * m + 5);
        } else if (t >= 40.0) {
            const double inv2t = 0.5 / t;
            fs[l][0] = _SQRT_PI_HALF / sqrt(t);
            for (int m = 0; m < mmax; m++)
                fs[l][m + 1] = (double)(2 * m + 1) * inv2t * fs[l][m];
        } else {
            int idx = (int)(t * _BOYS_INV_DT);
            if (idx >= _BOYS_NBINS)
                idx = _BOYS_NBINS - 1;
            const double nh = ((double)idx + 0.5) * _BOYS_DT - t;
            const double *row = _BOYS_TBL[idx];
            double fm = row[mmax + 6] * (1.0 / 720.0);
            fm = fm * nh + row[mmax + 5] * (1.0 / 120.0);
            fm = fm * nh + row[mmax + 4] * (1.0 / 24.0);
            fm = fm * nh + row[mmax + 3] * (1.0 / 6.0);
            fm = fm * nh + row[mmax + 2] * 0.5;
            fm = fm * nh + row[mmax + 1];
            fm = fm * nh + row[mmax];
            fs[l][mmax] = fm;
            if (mmax > 0) {
                const double ex = exp(-t), two_t = 2.0 * t;
                for (int m = mmax - 1; m >= 0; m--)
                    fs[l][m] = (two_t * fs[l][m + 1] + ex) / (double)(2 * m + 1);
            }
        }
    }
    for (int m = 0; m <= mmax; m++) {
        const double v[2] = { fs[0][m], fs[1][m] };
        F[m] = vld1q_f64(v);
    }
}
#elif defined(__wasm_simd128__)
/* Fast 2-wide WASM exp(x) for x <= 0 (accurate to < 1e-14 in double, zero libm calls). */
ALWAYS_INLINE v128_t w2_exp_neg(v128_t x) {
    /* Clamp x < -708 to -708 so ldexp / integer exponent stays valid */
    const v128_t min_x = wasm_f64x2_splat(-708.0);
    const v128_t mask_zero = wasm_f64x2_lt(x, min_x);
    x = wasm_f64x2_max(x, min_x);
    const v128_t log2e = wasm_f64x2_splat(1.44269504088896340736);
    const v128_t ln2_hi = wasm_f64x2_splat(0.69314718055994530942);
    const v128_t ln2_lo = wasm_f64x2_splat(2.31904681384629955842e-17);
    const v128_t n = wasm_f64x2_nearest(wasm_f64x2_mul(x, log2e));
    v128_t r = wasm_f64x2_sub(x, wasm_f64x2_mul(n, ln2_hi));
    r = wasm_f64x2_sub(r, wasm_f64x2_mul(n, ln2_lo));
    /* Degree-11 Taylor for exp(r), |r| <= ln(2)/2 */
    v128_t p = wasm_f64x2_splat(1.0 / 39916800.0);
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 3628800.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 362880.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 40320.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 5040.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 720.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 120.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 24.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0 / 6.0));
    p = W2FMA(p, r, wasm_f64x2_splat(0.5));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0));
    p = W2FMA(p, r, wasm_f64x2_splat(1.0));
    /* Scale by 2^n with exact ldexp: n already holds integers, x was clamped above */
    v128_t ni32 = wasm_i32x4_trunc_sat_f64x2_zero(n);
    int nn0 = wasm_i32x4_extract_lane(ni32, 0), nn1 = wasm_i32x4_extract_lane(ni32, 1);
    v128_t pow2n = W2SET(ldexp(1.0, nn1), ldexp(1.0, nn0));
    v128_t res = wasm_f64x2_mul(p, pow2n);
    return wasm_v128_andnot(res, mask_zero);
}

ALWAYS_INLINE void boys2_wasm(int mmax, v128_t T, v128_t *restrict F) {
    /* Fast 2-wide Boys for general T: table for T < 40, asymptotic for T >= 40 */
    const v128_t t_asymp = wasm_f64x2_splat(40.0);
    const int asymp_mask = ((int)wasm_i64x2_bitmask(wasm_f64x2_ge(T, t_asymp)));
    if (asymp_mask == 3) {
        const v128_t inv2t = wasm_f64x2_div(wasm_f64x2_splat(0.5), T);
        F[0] = wasm_f64x2_div(wasm_f64x2_splat(_SQRT_PI_HALF), wasm_f64x2_sqrt(T));
        for (int m = 0; m < mmax; m++)
            F[m + 1] = wasm_f64x2_mul(wasm_f64x2_splat((double)(2 * m + 1)), wasm_f64x2_mul(inv2t, F[m]));
        return;
    }
    if (asymp_mask == 0) {
        v128_t T_clamped = wasm_f64x2_min(T, wasm_f64x2_splat(39.999999));
        v128_t scaled = wasm_f64x2_mul(T_clamped, wasm_f64x2_splat(_BOYS_INV_DT));
        v128_t idx4 = wasm_i32x4_trunc_sat_f64x2_zero(scaled);
        int idx[2];
        idx[0] = wasm_i32x4_extract_lane(idx4, 0);
        idx[1] = wasm_i32x4_extract_lane(idx4, 1);
        v128_t T0 = W2FMA(wasm_f64x2_convert_low_i32x4(idx4), wasm_f64x2_splat(_BOYS_DT), wasm_f64x2_splat(0.5 * _BOYS_DT));
        v128_t nh = wasm_f64x2_sub(T0, T_clamped);
        /* Gather 7 coefficients for each of the 4 lanes */
        const double *r0 = _BOYS_TBL[idx[0]] + mmax;
        const double *r1 = _BOYS_TBL[idx[1]] + mmax;
        v128_t fm = wasm_f64x2_mul(W2SET(r1[6], r0[6]), wasm_f64x2_splat(1.0 / 720.0));
        fm = W2FMA(fm, nh, wasm_f64x2_mul(W2SET(r1[5], r0[5]), wasm_f64x2_splat(1.0 / 120.0)));
        fm = W2FMA(fm, nh, wasm_f64x2_mul(W2SET(r1[4], r0[4]), wasm_f64x2_splat(1.0 / 24.0)));
        fm = W2FMA(fm, nh, wasm_f64x2_mul(W2SET(r1[3], r0[3]), wasm_f64x2_splat(1.0 / 6.0)));
        fm = W2FMA(fm, nh, wasm_f64x2_mul(W2SET(r1[2], r0[2]), wasm_f64x2_splat(0.5)));
        fm = W2FMA(fm, nh, W2SET(r1[1], r0[1]));
        fm = W2FMA(fm, nh, W2SET(r1[0], r0[0]));
        F[mmax] = fm;
        if (mmax > 0) {
            v128_t ex = w2_exp_neg(wasm_f64x2_neg(T));
            v128_t twoT = wasm_f64x2_add(T, T);
            for (int m = mmax - 1; m >= 0; m--) {
                v128_t num = W2FMA(twoT, F[m + 1], ex);
                F[m] = wasm_f64x2_mul(num, wasm_f64x2_splat(1.0 / (double)(2 * m + 1)));
            }
        }
        return;
    }
    /* Mixed lanes: scalar fallback per lane */
    double ts[2];
    wasm_v128_store(ts, T);
    double fs[2][10];
    for (int l = 0; l < 2; l++) {
        const double t = ts[l];
        if (t < 1e-12) {
            const double t2 = 0.5 * t * t;
            for (int m = 0; m <= mmax; m++)
                fs[l][m] = 1.0 / (2 * m + 1) - t / (2 * m + 3) + t2 / (2 * m + 5);
        } else if (t >= 40.0) {
            const double inv2t = 0.5 / t;
            fs[l][0] = _SQRT_PI_HALF / sqrt(t);
            for (int m = 0; m < mmax; m++)
                fs[l][m + 1] = (double)(2 * m + 1) * inv2t * fs[l][m];
        } else {
            int idx = (int)(t * _BOYS_INV_DT);
            if (idx >= _BOYS_NBINS)
                idx = _BOYS_NBINS - 1;
            const double nh = ((double)idx + 0.5) * _BOYS_DT - t;
            const double *row = _BOYS_TBL[idx];
            double fm = row[mmax + 6] * (1.0 / 720.0);
            fm = fm * nh + row[mmax + 5] * (1.0 / 120.0);
            fm = fm * nh + row[mmax + 4] * (1.0 / 24.0);
            fm = fm * nh + row[mmax + 3] * (1.0 / 6.0);
            fm = fm * nh + row[mmax + 2] * 0.5;
            fm = fm * nh + row[mmax + 1];
            fm = fm * nh + row[mmax];
            fs[l][mmax] = fm;
            if (mmax > 0) {
                const double ex = exp(-t), twoT = 2.0 * t;
                for (int m = mmax - 1; m >= 0; m--)
                    fs[l][m] = (twoT * fs[l][m + 1] + ex) / (double)(2 * m + 1);
            }
        }
    }
    for (int m = 0; m <= mmax; m++)
        F[m] = W2SET(fs[1][m], fs[0][m]);
}
#endif

ALWAYS_INLINE void boys_arr(int mmax, double T, double *restrict F) {
    if (T < 1e-12) {
        const double t2 = 0.5 * T * T;
        for (int m = 0; m <= mmax; m++)
            F[m] = 1.0 / (2 * m + 1) - T / (2 * m + 3) + t2 / (2 * m + 5);
        return;
    }
    if (T >= 40.0) {
        const double inv2t = 0.5 / T;
        F[0] = _SQRT_PI_HALF / sqrt(T);
        for (int m = 0; m < mmax; m++)
            F[m + 1] = (double)(2 * m + 1) * inv2t * F[m];
        return;
    }
    int idx = (int)(T * _BOYS_INV_DT);
    if (idx >= _BOYS_NBINS)
        idx = _BOYS_NBINS - 1;
    const double nh = ((double)idx + 0.5) * _BOYS_DT - T;
    const double *restrict row = _BOYS_TBL[idx];
    double fm = row[mmax + 6] * (1.0 / 720.0);
    fm = fm * nh + row[mmax + 5] * (1.0 / 120.0);
    fm = fm * nh + row[mmax + 4] * (1.0 / 24.0);
    fm = fm * nh + row[mmax + 3] * (1.0 / 6.0);
    fm = fm * nh + row[mmax + 2] * 0.5;
    fm = fm * nh + row[mmax + 1];
    fm = fm * nh + row[mmax];
    F[mmax] = fm;
    if (mmax > 0) {
        const double ex = exp(-T);
        const double twoT = 2.0 * T;
        for (int m = mmax - 1; m >= 0; m--)
            F[m] = (twoT * F[m + 1] + ex) / (double)(2 * m + 1);
    }
}

static inline void tridiag_ql(int n, double *restrict d, double *restrict e, double *restrict z) {
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            while (m < n - 1) {
                const double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd)
                    break;
                m++;
            }
            if (m == l)
                break;
            if (++iter > 40)
                break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = sqrt(g * g + 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                double f = s * e[i], b = c * e[i];
                r = sqrt(f * f + g * g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                const double zi = z[i + 1];
                z[i + 1] = s * z[i] + c * zi;
                z[i] = c * z[i] - s * zi;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
}

ALWAYS_INLINE void rys_roots(int nroots, double T, double *restrict roots, double *restrict wts) {
    if (nroots == 1) {
        double F[2];
        boys_arr(1, T, F);
        roots[0] = F[1] / F[0];
        wts[0] = F[0];
        return;
    }
    if (nroots == 2) {
        double F[4];
        boys_arr(3, T, F);
        const double det = F[0] * F[2] - F[1] * F[1];
        if (fabs(det) < 1e-30) {
            roots[0] = roots[1] = F[1] / F[0];
            wts[0] = wts[1] = 0.5 * F[0];
            return;
        }
        const double inv = 1.0 / det;
        const double c0 = (-F[2] * F[2] + F[3] * F[1]) * inv;
        const double c1 = (-F[0] * F[3] + F[1] * F[2]) * inv;
        const double disc = c1 * c1 - 4.0 * c0;
        const double sq = sqrt(disc > 0.0 ? disc : 0.0);
        const double r0 = 0.5 * (-c1 - sq), r1 = 0.5 * (-c1 + sq);
        roots[0] = r0;
        roots[1] = r1;
        const double w0 = (r1 * F[0] - F[1]) / (r1 - r0);
        wts[0] = w0;
        wts[1] = F[0] - w0;
        return;
    }
    if (T >= 40.0) {
        const double inv_t = 1.0 / T, inv_sq = 1.0 / sqrt(T);
        const double *x2 = nroots == 3 ? _GH3_X2 : (nroots == 4 ? _GH4_X2 : _GH5_X2);
        const double *gw = nroots == 3 ? _GH3_W : (nroots == 4 ? _GH4_W : _GH5_W);
        for (int r = 0; r < nroots; r++) {
            roots[r] = x2[r] * inv_t;
            wts[r] = gw[r] * inv_sq;
        }
        return;
    }
    double F[10];
    GDFT_ANALYZER_ZERO(F, sizeof(F));
    boys_arr(2 * nroots - 1, T, F);
    double sig0[10], sig1[10], sig2[10];
    double d[5], e[5], z[5];
    GDFT_ANALYZER_ZERO(sig0, sizeof(sig0)), GDFT_ANALYZER_ZERO(sig1, sizeof(sig1)), GDFT_ANALYZER_ZERO(sig2, sizeof(sig2));
    GDFT_ANALYZER_ZERO(d, sizeof(d)), GDFT_ANALYZER_ZERO(e, sizeof(e)), GDFT_ANALYZER_ZERO(z, sizeof(z));
    for (int l = 0; l < 2 * nroots; l++) {
        sig0[l] = 0.0;
        sig1[l] = F[l];
    }
    double alpha_prev = F[1] / F[0], beta_prev = 0.0;
    d[0] = alpha_prev;
    for (int k = 1; k < nroots; k++) {
        const int lim = 2 * nroots - k;
        for (int l = k; l < lim; l++)
            sig2[l] = sig1[l + 1] - alpha_prev * sig1[l] - beta_prev * sig0[l];
        const double skk = sig2[k], sk1 = sig1[k - 1];
        if (skk <= 1e-30 * F[0]) {
            /* the recurrence ends here: the remaining nodes carry no weight */
            for (int j = k; j < nroots; j++)
                d[j] = 0.5, e[j - 1] = 0.0;
            e[nroots - 1] = 0.0;
            break;
        }
        const double alpha = sig2[k + 1] / skk - sig1[k] / sk1;
        const double beta = skk / sk1;
        d[k] = alpha;
        e[k - 1] = sqrt(beta > 0.0 ? beta : 0.0);
        alpha_prev = alpha;
        beta_prev = beta;
        for (int l = 0; l < lim; l++) {
            sig0[l] = sig1[l];
            sig1[l] = sig2[l];
        }
    }
    z[0] = 1.0;
    for (int k = 1; k < nroots; k++)
        z[k] = 0.0;
    tridiag_ql(nroots, d, e, z);
    for (int r = 0; r < nroots; r++) {
        roots[r] = d[r];
        wts[r] = F[0] * z[r] * z[r];
    }
}

ALWAYS_INLINE void c2s_apply_k(int lk, const double *restrict in, double *restrict out, int stride_k) {
    GDFT_ANALYZER_ZERO(out, 0);
    GDFT_ASSUME(lk >= 0 && lk <= 4);
    switch (lk) {
    case 0:
        out[0] = _C2S_0[0][0] * in[0];
        return;
    case 1:
        out[0] = _C2S_1[0][0] * in[0];
        out[stride_k] = _C2S_1[1][1] * in[1];
        out[2 * stride_k] = _C2S_1[2][2] * in[2];
        return;
    case 2:
        out[0] = _C2S_2[1][0] * in[1];
        out[stride_k] = _C2S_2[4][1] * in[4];
        out[2 * stride_k] = _C2S_2[0][2] * in[0] + _C2S_2[3][2] * in[3] + _C2S_2[5][2] * in[5];
        out[3 * stride_k] = _C2S_2[2][3] * in[2];
        out[4 * stride_k] = _C2S_2[0][4] * in[0] + _C2S_2[3][4] * in[3];
        return;
    case 3:
        for (int s = 0; s < 7; s++) {
            double v = 0.0;
            for (int c = 0; c < 10; c++)
                v += _C2S_3[c][s] * in[c];
            out[s * stride_k] = v;
        }
        return;
    case 4:
        for (int s = 0; s < 9; s++) {
            double v = 0.0;
            for (int c = 0; c < 15; c++)
                v += _C2S_4[c][s] * in[c];
            out[s * stride_k] = v;
        }
        return;
    }
}

ALWAYS_INLINE void c2s_3d(int li, int lj, int lk, const double *restrict cart, double *restrict sph,
    int stride_i, int stride_j, int stride_k) {
    GDFT_ASSUME(li >= 0 && li <= 2 && lj >= 0 && lj <= 2 && lk >= 0 && lk <= 4);
    const int nci_c = _CART_N[li], ncj_c = _CART_N[lj], nck_c = _CART_N[lk];
    const int nci_s = _SPH_N[li], ncj_s = _SPH_N[lj], nck_s = _SPH_N[lk];
    if (li == 0 && lj == 0 && lk == 0) {
        sph[0] = (_C2S_0[0][0] * _C2S_0[0][0] * _C2S_0[0][0]) * cart[0];
        return;
    }
    if (lk == 0) {
        double t2[6 * 5];
        GDFT_ANALYZER_ZERO(t2, sizeof(t2));
        for (int a = 0; a < nci_c; a++) {
            double in_j[6];
            GDFT_ANALYZER_ZERO(in_j, sizeof(in_j));
            for (int b = 0; b < ncj_c; b++)
                in_j[b] = _C2S_0[0][0] * cart[a * ncj_c + b];
            c2s_apply_k(lj, in_j, t2 + a * ncj_s, 1);
        }
        for (int js = 0; js < ncj_s; js++) {
            double in_i[6], out_i[5];
            GDFT_ANALYZER_ZERO(in_i, sizeof(in_i)), GDFT_ANALYZER_ZERO(out_i, sizeof(out_i));
            for (int a = 0; a < nci_c; a++)
                in_i[a] = t2[a * ncj_s + js];
            c2s_apply_k(li, in_i, out_i, 1);
            for (int is = 0; is < nci_s; is++)
                sph[js * stride_j + is * stride_i] = out_i[is];
        }
        return;
    }
    double t1[6 * 6 * 9];
    GDFT_ANALYZER_ZERO(t1, sizeof(t1));
    for (int a = 0; a < nci_c * ncj_c; a++)
        c2s_apply_k(lk, cart + a * nck_c, t1 + a * nck_s, 1);
    double t2[6 * 5 * 9];
    GDFT_ANALYZER_ZERO(t2, sizeof(t2));
    for (int a = 0; a < nci_c; a++) {
        for (int ks = 0; ks < nck_s; ks++) {
            double in_j[6];
            GDFT_ANALYZER_ZERO(in_j, sizeof(in_j));
            for (int b = 0; b < ncj_c; b++)
                in_j[b] = t1[(a * ncj_c + b) * nck_s + ks];
            c2s_apply_k(lj, in_j, t2 + a * (ncj_s * nck_s) + ks, nck_s);
        }
    }
    for (int js = 0; js < ncj_s; js++) {
        for (int ks = 0; ks < nck_s; ks++) {
            double in_i[6], out_i[5];
            GDFT_ANALYZER_ZERO(in_i, sizeof(in_i)), GDFT_ANALYZER_ZERO(out_i, sizeof(out_i));
            for (int a = 0; a < nci_c; a++)
                in_i[a] = t2[(a * ncj_s + js) * nck_s + ks];
            c2s_apply_k(li, in_i, out_i, 1);
            for (int is = 0; is < nci_s; is++)
                sph[ks * stride_k + js * stride_j + is * stride_i] = out_i[is];
        }
    }
}

int gdft_3c_pair_init(gdft_3c_pair_t *restrict pair, int si, int sj, const int *restrict atm, const int *restrict bas, const double *env,
    gdft_3c_prim_t *buf) {
    const int ia = bas[si * _BAS_SLOTS + _ATOM_OF], ib = bas[sj * _BAS_SLOTS + _ATOM_OF];
    const int li = bas[si * _BAS_SLOTS + _ANG_OF], lj = bas[sj * _BAS_SLOTS + _ANG_OF];
    const int npi = bas[si * _BAS_SLOTS + _NPRIM_OF], npj = bas[sj * _BAS_SLOTS + _NPRIM_OF];
    const double *A = env + atm[ia * _ATM_SLOTS + _PTR_COORD];
    const double *B = env + atm[ib * _ATM_SLOTS + _PTR_COORD];
    const double *ea = env + bas[si * _BAS_SLOTS + _PTR_EXP];
    const double *eb = env + bas[sj * _BAS_SLOTS + _PTR_EXP];
    const double *ca = env + bas[si * _BAS_SLOTS + _PTR_COEFF];
    const double *cb = env + bas[sj * _BAS_SLOTS + _PTR_COEFF];
    const double ABx = A[0] - B[0], ABy = A[1] - B[1], ABz = A[2] - B[2];
    const double ab2 = ABx * ABx + ABy * ABy + ABz * ABz;
    const int same_ab = (ia == ib);
    pair->li = li;
    pair->lj = lj;
    pair->ABx = ABx;
    pair->ABy = ABy;
    pair->ABz = ABz;
    pair->prims = buf;
    int cnt = 0;
    for (int ip = 0; ip < npi; ip++) {
        const double a = ea[ip], wa = ca[ip], two_a = 2.0 * a;
        for (int jp = 0; jp < npj; jp++) {
            const double b = eb[jp], p = a + b, inv_p = 1.0 / p;
            const double Kab = same_ab ? 1.0 : exp(-a * b * inv_p * ab2);
            if (Kab < 1e-16)
                continue;
            const double Px = same_ab ? A[0] : (a * A[0] + b * B[0]) * inv_p;
            const double Py = same_ab ? A[1] : (a * A[1] + b * B[1]) * inv_p;
            const double Pz = same_ab ? A[2] : (a * A[2] + b * B[2]) * inv_p;
            buf[cnt++] = (gdft_3c_prim_t) {
                .p = p, .inv_p = inv_p, .Px = Px, .Py = Py, .Pz = Pz, .PAx = Px - A[0], .PAy = Py - A[1], .PAz = Pz - A[2], .base_fac = _PI25 * inv_p * Kab * wa * cb[jp], .two_a = two_a
            };
        }
    }
    pair->nprim = cnt;
    return cnt;
}

static int int3c2e_pair_core(double *restrict out, const gdft_3c_pair_t *restrict pair, int sk, const int *restrict atm, const int *restrict bas,
    const double *restrict env, int ip1) {
    const int npr = pair->nprim;
    const int li = pair->li, lj = pair->lj;
    const int ic = bas[sk * _BAS_SLOTS + _ATOM_OF];
    const int lk = bas[sk * _BAS_SLOTS + _ANG_OF];
    const int npk = bas[sk * _BAS_SLOTS + _NPRIM_OF];
    const double *C = env + atm[ic * _ATM_SLOTS + _PTR_COORD];
    const double *ec = env + bas[sk * _BAS_SLOTS + _PTR_EXP];
    const double *cc = env + bas[sk * _BAS_SLOTS + _PTR_COEFF];
    const double ABx = pair->ABx, ABy = pair->ABy, ABz = pair->ABz;
    const int na_max = li + lj + ip1;
    const int nroots = (na_max + lk) / 2 + 1;
    const int nci_c = _CART_N[li], ncj_c = _CART_N[lj], nck_c = _CART_N[lk];
    const int nci_s = _SPH_N[li], ncj_s = _SPH_N[lj], nck_s = _SPH_N[lk];
    const int comp = ip1 == 2 ? 9 : (ip1 ? 3 : 1);
    const int blk_cart = nci_c * ncj_c * nck_c;
    if (npr == 0) {
        const int ntot = comp * nci_s * ncj_s * nck_s;
        for (int t = 0; t < ntot; t++)
            out[t] = 0.0;
        return 0;
    }

    if (li == 0 && lj == 0 && lk == 0 && !ip1) {
        double sum = 0.0;
        const double cf3 = _C2S_0[0][0] * _C2S_0[0][0] * _C2S_0[0][0];
        for (int m = 0; m < npr; m++) {
            const gdft_3c_prim_t *pr = &pair->prims[m];
            const double PQx = pr->Px - C[0], PQy = pr->Py - C[1], PQz = pr->Pz - C[2];
            const double pq2 = PQx * PQx + PQy * PQy + PQz * PQz;
            const double p = pr->p, w_ab = pr->base_fac * cf3;
            for (int kp = 0; kp < npk; kp++) {
                const double g = ec[kp], inv_pg = 1.0 / (p + g);
                double F0;
                boys_arr(0, p * g * inv_pg * pq2, &F0);
                sum += w_ab * (cc[kp] / g) * sqrt(inv_pg) * F0;
            }
        }
        out[0] = sum;
        return 1;
    }

    double cart_buf[9 * 6 * 6 * 15];
    GDFT_ANALYZER_ZERO(cart_buf, sizeof(cart_buf));
    for (int t = 0; t < comp * blk_cart; t++)
        cart_buf[t] = 0.0;

#ifdef __AVX2__
    if (nroots <= 2 && npr * npk >= 4 && ip1 != 2) {
        const int tot_p = npr * npk;
        __m256d cart4[3 * 6 * 6 * 6]; /* max blk_cart when nroots <= 2 (li+lj+lk+ip1 <= 3): lk<=3 -> <= 6*6*6=216 */
        if (blk_cart <= 216) {
            for (int t = 0; t < comp * blk_cart; t++)
                cart4[t] = _mm256_setzero_pd();
            const __m256d ABx4 = _mm256_set1_pd(ABx), ABy4 = _mm256_set1_pd(ABy), ABz4 = _mm256_set1_pd(ABz);
            const __m256d Cx4 = _mm256_set1_pd(C[0]), Cy4 = _mm256_set1_pd(C[1]), Cz4 = _mm256_set1_pd(C[2]);
            int idx_p = 0;
            for (; idx_p + 4 <= tot_p; idx_p += 4) {
                double p_a[4], hip_a[4], ta_a[4], pax_a[4], pay_a[4], paz_a[4], pqx_a[4], pqy_a[4], pqz_a[4], bf_a[4], g_a[4], cg_a[4];
                for (int l = 0; l < 4; l++) {
                    const int id = idx_p + l, m = id / npk, kp = id % npk;
                    const gdft_3c_prim_t *pr = &pair->prims[m];
                    p_a[l] = pr->p;
                    hip_a[l] = 0.5 * pr->inv_p;
                    ta_a[l] = pr->two_a;
                    pax_a[l] = pr->PAx;
                    pay_a[l] = pr->PAy;
                    paz_a[l] = pr->PAz;
                    pqx_a[l] = pr->Px - C[0];
                    pqy_a[l] = pr->Py - C[1];
                    pqz_a[l] = pr->Pz - C[2];
                    bf_a[l] = pr->base_fac;
                    g_a[l] = ec[kp];
                    cg_a[l] = cc[kp] / ec[kp];
                }
                const __m256d p = _mm256_loadu_pd(p_a), half_inv_p = _mm256_loadu_pd(hip_a), two_a = _mm256_loadu_pd(ta_a);
                const __m256d PAx = _mm256_loadu_pd(pax_a), PAy = _mm256_loadu_pd(pay_a), PAz = _mm256_loadu_pd(paz_a);
                const __m256d PQx = _mm256_loadu_pd(pqx_a), PQy = _mm256_loadu_pd(pqy_a), PQz = _mm256_loadu_pd(pqz_a);
                const __m256d bf = _mm256_loadu_pd(bf_a), g = _mm256_loadu_pd(g_a), cg = _mm256_loadu_pd(cg_a);
                const __m256d inv_g = _mm256_div_pd(_mm256_set1_pd(1.0), g);
                const __m256d inv_pg = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_add_pd(p, g));
                const __m256d pq2 = _mm256_fmadd_pd(PQx, PQx, _mm256_fmadd_pd(PQy, PQy, _mm256_mul_pd(PQz, PQz)));
                const __m256d T = _mm256_mul_pd(_mm256_mul_pd(p, g), _mm256_mul_pd(inv_pg, pq2));
                const __m256d fac = _mm256_mul_pd(bf, _mm256_mul_pd(cg, _mm256_sqrt_pd(inv_pg)));

                __m256d rs4[2], ws4[2];
                if (nroots == 1) {
                    __m256d F[2];
                    boys4_avx2(1, T, F);
                    rs4[0] = _mm256_div_pd(F[1], F[0]);
                    ws4[0] = F[0];
                } else {
                    __m256d F[4];
                    boys4_avx2(3, T, F);
                    __m256d det = _mm256_fmsub_pd(F[0], F[2], _mm256_mul_pd(F[1], F[1]));
                    __m256d inv = _mm256_div_pd(_mm256_set1_pd(1.0), det);
                    __m256d c0 = _mm256_mul_pd(_mm256_fmsub_pd(F[3], F[1], _mm256_mul_pd(F[2], F[2])), inv);
                    __m256d c1 = _mm256_mul_pd(_mm256_fmsub_pd(F[1], F[2], _mm256_mul_pd(F[0], F[3])), inv);
                    __m256d disc = _mm256_max_pd(_mm256_setzero_pd(), _mm256_fmsub_pd(c1, c1, _mm256_mul_pd(_mm256_set1_pd(4.0), c0)));
                    __m256d sq = _mm256_sqrt_pd(disc);
                    __m256d r0 = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(_mm256_setzero_pd(), _mm256_add_pd(c1, sq)));
                    __m256d r1 = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(sq, c1));
                    rs4[0] = r0;
                    rs4[1] = r1;
                    __m256d w0 = _mm256_div_pd(_mm256_fmsub_pd(r1, F[0], F[1]), _mm256_sub_pd(r1, r0));
                    ws4[0] = w0;
                    ws4[1] = _mm256_sub_pd(F[0], w0);
                }
                const __m256d g_inv_pg = _mm256_mul_pd(g, inv_pg);
                const __m256d p_inv_pg = _mm256_mul_pd(p, inv_pg);
                for (int r = 0; r < nroots; r++) {
                    const __m256d t2 = rs4[r];
                    const __m256d w = _mm256_mul_pd(ws4[r], fac);
                    const __m256d B00 = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_mul_pd(t2, inv_pg));
                    const __m256d t2_g = _mm256_mul_pd(g_inv_pg, t2);
                    const __m256d t2_p = _mm256_mul_pd(p_inv_pg, t2);
                    const __m256d B10 = _mm256_mul_pd(half_inv_p, _mm256_sub_pd(_mm256_set1_pd(1.0), t2_g));
                    const __m256d B01 = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), inv_g), _mm256_sub_pd(_mm256_set1_pd(1.0), t2_p));
                    const __m256d C00[3] = {
                        _mm256_fnmadd_pd(t2_g, PQx, PAx),
                        _mm256_fnmadd_pd(t2_g, PQy, PAy),
                        _mm256_fnmadd_pd(t2_g, PQz, PAz)
                    };
                    const __m256d Cp00[3] = {
                        _mm256_mul_pd(t2_p, PQx),
                        _mm256_mul_pd(t2_p, PQy),
                        _mm256_mul_pd(t2_p, PQz)
                    };
                    const __m256d AB[3] = { ABx4, ABy4, ABz4 };
                    __m256d I[3][5][3][4];
                    for (int x = 0; x < 3; x++) {
                        I[x][0][0][0] = _mm256_set1_pd(1.0);
                        for (int na = 0; na < na_max; na++) {
                            __m256d v = _mm256_mul_pd(C00[x], I[x][na][0][0]);
                            if (na > 0)
                                v = _mm256_fmadd_pd(_mm256_set1_pd((double)na), _mm256_mul_pd(B10, I[x][na - 1][0][0]), v);
                            I[x][na + 1][0][0] = v;
                        }
                        for (int nc = 0; nc < lk; nc++) {
                            for (int na = 0; na <= na_max; na++) {
                                __m256d v = _mm256_mul_pd(Cp00[x], I[x][na][0][nc]);
                                if (nc > 0)
                                    v = _mm256_fmadd_pd(_mm256_set1_pd((double)nc), _mm256_mul_pd(B01, I[x][na][0][nc - 1]), v);
                                if (na > 0)
                                    v = _mm256_fmadd_pd(_mm256_set1_pd((double)na), _mm256_mul_pd(B00, I[x][na - 1][0][nc]), v);
                                I[x][na][0][nc + 1] = v;
                            }
                        }
                        for (int nb = 0; nb < lj; nb++)
                            for (int na = 0; na <= na_max - nb - 1; na++)
                                for (int nc = 0; nc <= lk; nc++)
                                    I[x][na][nb + 1][nc] = _mm256_fmadd_pd(AB[x], I[x][na][nb][nc], I[x][na + 1][nb][nc]);
                    }
                    for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                        const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                        for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                            const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                            const int base = (ia_c * ncj_c + jb_c) * nck_c;
                            if (!ip1) {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    __m256d pval = _mm256_mul_pd(w, _mm256_mul_pd(I[0][ax][bx][cx], _mm256_mul_pd(I[1][ay][by][cy], I[2][az][bz][cz])));
                                    cart4[base + kc_c] = _mm256_add_pd(cart4[base + kc_c], pval);
                                }
                            } else {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const __m256d ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                    __m256d dx = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), two_a), I[0][ax + 1][bx][cx]);
                                    __m256d dy = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), two_a), I[1][ay + 1][by][cy]);
                                    __m256d dz = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), two_a), I[2][az + 1][bz][cz]);
                                    if (ax > 0)
                                        dx = _mm256_fmadd_pd(_mm256_set1_pd((double)ax), I[0][ax - 1][bx][cx], dx);
                                    if (ay > 0)
                                        dy = _mm256_fmadd_pd(_mm256_set1_pd((double)ay), I[1][ay - 1][by][cy], dy);
                                    if (az > 0)
                                        dz = _mm256_fmadd_pd(_mm256_set1_pd((double)az), I[2][az - 1][bz][cz], dz);
                                    cart4[base + kc_c] = _mm256_fmadd_pd(w, _mm256_mul_pd(dx, _mm256_mul_pd(iy, iz)), cart4[base + kc_c]);
                                    cart4[blk_cart + base + kc_c] = _mm256_fmadd_pd(w, _mm256_mul_pd(ix, _mm256_mul_pd(dy, iz)), cart4[blk_cart + base + kc_c]);
                                    cart4[2 * blk_cart + base + kc_c] = _mm256_fmadd_pd(w, _mm256_mul_pd(ix, _mm256_mul_pd(iy, dz)), cart4[2 * blk_cart + base + kc_c]);
                                }
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < comp * blk_cart; t++) {
                double v[4];
                _mm256_storeu_pd(v, cart4[t]);
                cart_buf[t] = v[0] + v[1] + v[2] + v[3];
            }
            for (; idx_p < tot_p; idx_p++) {
                const int m = idx_p / npk, kp = idx_p % npk;
                const gdft_3c_prim_t *pr = &pair->prims[m];
                const double p = pr->p, half_inv_p = 0.5 * pr->inv_p, two_a = pr->two_a;
                const double PAx = pr->PAx, PAy = pr->PAy, PAz = pr->PAz;
                const double PQx = pr->Px - C[0], PQy = pr->Py - C[1], PQz = pr->Pz - C[2];
                const double pq2 = PQx * PQx + PQy * PQy + PQz * PQz;
                const double g = ec[kp], inv_g = 1.0 / g, inv_pg = 1.0 / (p + g);
                const double T = p * g * inv_pg * pq2;
                const double fac = pr->base_fac * cc[kp] * inv_g * sqrt(inv_pg);
                double rs[5], ws[5];
                rys_roots(nroots, T, rs, ws);
                for (int r = 0; r < nroots; r++) {
                    const double t2 = rs[r], w = ws[r] * fac;
                    const double B00 = 0.5 * t2 * inv_pg, B10 = half_inv_p * (1.0 - g * inv_pg * t2), B01 = 0.5 * inv_g * (1.0 - p * inv_pg * t2);
                    const double t2_g = g * inv_pg * t2, t2_p = p * inv_pg * t2;
                    const double C00[3] = { PAx - t2_g * PQx, PAy - t2_g * PQy, PAz - t2_g * PQz };
                    const double Cp00[3] = { t2_p * PQx, t2_p * PQy, t2_p * PQz };
                    const double AB[3] = { ABx, ABy, ABz };
                    double I[3][8][3][5];
                    for (int x = 0; x < 3; x++) {
                        I[x][0][0][0] = 1.0;
                        for (int na = 0; na < na_max; na++)
                            I[x][na + 1][0][0] = C00[x] * I[x][na][0][0] + (na > 0 ? (double)na * B10 * I[x][na - 1][0][0] : 0.0);
                        for (int nc = 0; nc < lk; nc++)
                            for (int na = 0; na <= na_max; na++) {
                                double v = Cp00[x] * I[x][na][0][nc];
                                if (nc > 0)
                                    v += (double)nc * B01 * I[x][na][0][nc - 1];
                                if (na > 0)
                                    v += (double)na * B00 * I[x][na - 1][0][nc];
                                I[x][na][0][nc + 1] = v;
                            }
                        for (int nb = 0; nb < lj; nb++)
                            for (int na = 0; na <= na_max - nb - 1; na++)
                                for (int nc = 0; nc <= lk; nc++)
                                    I[x][na][nb + 1][nc] = I[x][na + 1][nb][nc] + AB[x] * I[x][na][nb][nc];
                    }
                    for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                        const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                        for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                            const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                            double *restrict dst = cart_buf + (ia_c * ncj_c + jb_c) * nck_c;
                            if (!ip1) {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    dst[kc_c] += w * I[0][ax][bx][cx] * I[1][ay][by][cy] * I[2][az][bz][cz];
                                }
                            } else {
                                double *restrict d0 = dst, *restrict d1 = dst + blk_cart, *restrict d2 = dst + 2 * blk_cart;
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const double ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                    const double dx = -two_a * I[0][ax + 1][bx][cx] + (ax > 0 ? (double)ax * I[0][ax - 1][bx][cx] : 0.0);
                                    const double dy = -two_a * I[1][ay + 1][by][cy] + (ay > 0 ? (double)ay * I[1][ay - 1][by][cy] : 0.0);
                                    const double dz = -two_a * I[2][az + 1][bz][cz] + (az > 0 ? (double)az * I[2][az - 1][bz][cz] : 0.0);
                                    d0[kc_c] += w * dx * iy * iz;
                                    d1[kc_c] += w * ix * dy * iz;
                                    d2[kc_c] += w * ix * iy * dz;
                                }
                            }
                        }
                    }
                }
            }
            goto done_cart;
        }
    }
#elif defined(__aarch64__)
    if (nroots <= 2 && npr * npk >= 2 && ip1 != 2) {
        const int tot_p = npr * npk;
        float64x2_t cart2[3 * 6 * 6 * 6];
        if (blk_cart <= 216) {
            for (int t = 0; t < comp * blk_cart; t++)
                cart2[t] = vdupq_n_f64(0.0);
            const float64x2_t ABx2 = vdupq_n_f64(ABx), ABy2 = vdupq_n_f64(ABy), ABz2 = vdupq_n_f64(ABz);
            int idx_p = 0;
            for (; idx_p + 2 <= tot_p; idx_p += 2) {
                double p_a[2], hip_a[2], ta_a[2], pax_a[2], pay_a[2], paz_a[2], pqx_a[2], pqy_a[2], pqz_a[2], bf_a[2], g_a[2], cg_a[2];
                for (int l = 0; l < 2; l++) {
                    const int id = idx_p + l, m = id / npk, kp = id % npk;
                    const gdft_3c_prim_t *pr = &pair->prims[m];
                    p_a[l] = pr->p;
                    hip_a[l] = 0.5 * pr->inv_p;
                    ta_a[l] = pr->two_a;
                    pax_a[l] = pr->PAx;
                    pay_a[l] = pr->PAy;
                    paz_a[l] = pr->PAz;
                    pqx_a[l] = pr->Px - C[0];
                    pqy_a[l] = pr->Py - C[1];
                    pqz_a[l] = pr->Pz - C[2];
                    bf_a[l] = pr->base_fac;
                    g_a[l] = ec[kp];
                    cg_a[l] = cc[kp] / ec[kp];
                }
                const float64x2_t p = vld1q_f64(p_a), half_inv_p = vld1q_f64(hip_a), two_a = vld1q_f64(ta_a);
                const float64x2_t PAx = vld1q_f64(pax_a), PAy = vld1q_f64(pay_a), PAz = vld1q_f64(paz_a);
                const float64x2_t PQx = vld1q_f64(pqx_a), PQy = vld1q_f64(pqy_a), PQz = vld1q_f64(pqz_a);
                const float64x2_t bf = vld1q_f64(bf_a), g = vld1q_f64(g_a), cg = vld1q_f64(cg_a);
                const float64x2_t inv_g = vdivq_f64(vdupq_n_f64(1.0), g);
                const float64x2_t inv_pg = vdivq_f64(vdupq_n_f64(1.0), vaddq_f64(p, g));
                const float64x2_t pq2 = vfmaq_f64(vfmaq_f64(vmulq_f64(PQz, PQz), PQy, PQy), PQx, PQx);
                const float64x2_t T = vmulq_f64(vmulq_f64(p, g), vmulq_f64(inv_pg, pq2));
                const float64x2_t fac = vmulq_f64(bf, vmulq_f64(cg, vsqrtq_f64(inv_pg)));

                float64x2_t rs2[2], ws2[2];
                if (nroots == 1) {
                    float64x2_t F[2];
                    boys2_neon(1, T, F);
                    rs2[0] = vdivq_f64(F[1], F[0]);
                    ws2[0] = F[0];
                } else {
                    float64x2_t F[4];
                    boys2_neon(3, T, F);
                    float64x2_t det = vfmsq_f64(vmulq_f64(F[0], F[2]), F[1], F[1]);
                    float64x2_t inv = vdivq_f64(vdupq_n_f64(1.0), det);
                    float64x2_t c0 = vmulq_f64(vfmsq_f64(vmulq_f64(F[3], F[1]), F[2], F[2]), inv);
                    float64x2_t c1 = vmulq_f64(vfmsq_f64(vmulq_f64(F[1], F[2]), F[0], F[3]), inv);
                    float64x2_t disc = vmaxq_f64(vdupq_n_f64(0.0), vfmsq_f64(vmulq_f64(c1, c1), vdupq_n_f64(4.0), c0));
                    float64x2_t sq = vsqrtq_f64(disc);
                    float64x2_t r0 = vmulq_f64(vdupq_n_f64(-0.5), vaddq_f64(c1, sq));
                    float64x2_t r1 = vmulq_f64(vdupq_n_f64(0.5), vsubq_f64(sq, c1));
                    rs2[0] = r0;
                    rs2[1] = r1;
                    float64x2_t w0 = vdivq_f64(vsubq_f64(vmulq_f64(r1, F[0]), F[1]), vsubq_f64(r1, r0));
                    ws2[0] = w0;
                    ws2[1] = vsubq_f64(F[0], w0);
                }
                const float64x2_t g_inv_pg = vmulq_f64(g, inv_pg);
                const float64x2_t p_inv_pg = vmulq_f64(p, inv_pg);
                for (int r = 0; r < nroots; r++) {
                    const float64x2_t t2 = rs2[r];
                    const float64x2_t w = vmulq_f64(ws2[r], fac);
                    const float64x2_t B00 = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(t2, inv_pg));
                    const float64x2_t t2_g = vmulq_f64(g_inv_pg, t2);
                    const float64x2_t t2_p = vmulq_f64(p_inv_pg, t2);
                    const float64x2_t B10 = vmulq_f64(half_inv_p, vsubq_f64(vdupq_n_f64(1.0), t2_g));
                    const float64x2_t B01 = vmulq_f64(vmulq_f64(vdupq_n_f64(0.5), inv_g), vsubq_f64(vdupq_n_f64(1.0), t2_p));
                    const float64x2_t C00[3] = {
                        vfmsq_f64(PAx, t2_g, PQx),
                        vfmsq_f64(PAy, t2_g, PQy),
                        vfmsq_f64(PAz, t2_g, PQz)
                    };
                    const float64x2_t Cp00[3] = {
                        vmulq_f64(t2_p, PQx),
                        vmulq_f64(t2_p, PQy),
                        vmulq_f64(t2_p, PQz)
                    };
                    const float64x2_t AB[3] = { ABx2, ABy2, ABz2 };
                    float64x2_t I[3][5][3][4];
                    for (int x = 0; x < 3; x++) {
                        I[x][0][0][0] = vdupq_n_f64(1.0);
                        for (int na = 0; na < na_max; na++) {
                            float64x2_t v = vmulq_f64(C00[x], I[x][na][0][0]);
                            if (na > 0)
                                v = vfmaq_f64(v, vdupq_n_f64((double)na), vmulq_f64(B10, I[x][na - 1][0][0]));
                            I[x][na + 1][0][0] = v;
                        }
                        for (int nc = 0; nc < lk; nc++) {
                            for (int na = 0; na <= na_max; na++) {
                                float64x2_t v = vmulq_f64(Cp00[x], I[x][na][0][nc]);
                                if (nc > 0)
                                    v = vfmaq_f64(v, vdupq_n_f64((double)nc), vmulq_f64(B01, I[x][na][0][nc - 1]));
                                if (na > 0)
                                    v = vfmaq_f64(v, vdupq_n_f64((double)na), vmulq_f64(B00, I[x][na - 1][0][nc]));
                                I[x][na][0][nc + 1] = v;
                            }
                        }
                        for (int nb = 0; nb < lj; nb++)
                            for (int na = 0; na <= na_max - nb - 1; na++)
                                for (int nc = 0; nc <= lk; nc++)
                                    I[x][na][nb + 1][nc] = vfmaq_f64(I[x][na + 1][nb][nc], AB[x], I[x][na][nb][nc]);
                    }
                    for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                        const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                        for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                            const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                            const int off = (ia_c * ncj_c + jb_c) * nck_c;
                            if (!ip1) {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const float64x2_t term = vmulq_f64(vmulq_f64(w, I[0][ax][bx][cx]), vmulq_f64(I[1][ay][by][cy], I[2][az][bz][cz]));
                                    cart2[off + kc_c] = vaddq_f64(cart2[off + kc_c], term);
                                }
                            } else {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const float64x2_t ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                    const float64x2_t neg_two_a = vnegq_f64(two_a);
                                    float64x2_t dx = vmulq_f64(neg_two_a, I[0][ax + 1][bx][cx]);
                                    if (ax > 0)
                                        dx = vfmaq_f64(dx, vdupq_n_f64((double)ax), I[0][ax - 1][bx][cx]);
                                    float64x2_t dy = vmulq_f64(neg_two_a, I[1][ay + 1][by][cy]);
                                    if (ay > 0)
                                        dy = vfmaq_f64(dy, vdupq_n_f64((double)ay), I[1][ay - 1][by][cy]);
                                    float64x2_t dz = vmulq_f64(neg_two_a, I[2][az + 1][bz][cz]);
                                    if (az > 0)
                                        dz = vfmaq_f64(dz, vdupq_n_f64((double)az), I[2][az - 1][bz][cz]);
                                    cart2[off + kc_c] = vfmaq_f64(cart2[off + kc_c], w, vmulq_f64(dx, vmulq_f64(iy, iz)));
                                    cart2[blk_cart + off + kc_c] = vfmaq_f64(cart2[blk_cart + off + kc_c], w, vmulq_f64(ix, vmulq_f64(dy, iz)));
                                    cart2[2 * blk_cart + off + kc_c] = vfmaq_f64(cart2[2 * blk_cart + off + kc_c], w, vmulq_f64(ix, vmulq_f64(iy, dz)));
                                }
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < comp * blk_cart; t++)
                cart_buf[t] = vaddvq_f64(cart2[t]);
            for (; idx_p < tot_p; idx_p++) {
                const int m = idx_p / npk, kp = idx_p % npk;
                const gdft_3c_prim_t *pr = &pair->prims[m];
                const double g = ec[kp], inv_g = 1.0 / g, cg = cc[kp] * inv_g;
                const double p = pr->p, half_inv_p = 0.5 * pr->inv_p;
                const double inv_pg = 1.0 / (p + g);
                const double PQx = pr->Px - C[0], PQy = pr->Py - C[1], PQz = pr->Pz - C[2];
                const double T = p * g * inv_pg * (PQx * PQx + PQy * PQy + PQz * PQz);
                const double fac = pr->base_fac * cg * sqrt(inv_pg);
                double rs[2], ws[2];
                rys_roots(nroots, T, rs, ws);
                const double g_inv_pg = g * inv_pg, p_inv_pg = p * inv_pg;
                for (int r = 0; r < nroots; r++) {
                    const double t2 = rs[r], w = ws[r] * fac;
                    const double B00 = 0.5 * t2 * inv_pg;
                    const double B10 = half_inv_p * (1.0 - g_inv_pg * t2);
                    const double B01 = 0.5 * inv_g * (1.0 - p_inv_pg * t2);
                    const double C00[3] = { pr->PAx - g_inv_pg * t2 * PQx, pr->PAy - g_inv_pg * t2 * PQy, pr->PAz - g_inv_pg * t2 * PQz };
                    const double Cp00[3] = { p_inv_pg * t2 * PQx, p_inv_pg * t2 * PQy, p_inv_pg * t2 * PQz };
                    const double AB[3] = { ABx, ABy, ABz };
                    double I[3][5][3][4];
                    for (int x = 0; x < 3; x++) {
                        I[x][0][0][0] = 1.0;
                        for (int na = 0; na < na_max; na++)
                            I[x][na + 1][0][0] = C00[x] * I[x][na][0][0] + (na > 0 ? na * B10 * I[x][na - 1][0][0] : 0.0);
                        for (int nc = 0; nc < lk; nc++)
                            for (int na = 0; na <= na_max; na++)
                                I[x][na][0][nc + 1] = Cp00[x] * I[x][na][0][nc]
                                    + (nc > 0 ? nc * B01 * I[x][na][0][nc - 1] : 0.0)
                                    + (na > 0 ? na * B00 * I[x][na - 1][0][nc] : 0.0);
                        for (int nb = 0; nb < lj; nb++)
                            for (int na = 0; na <= na_max - nb - 1; na++)
                                for (int nc = 0; nc <= lk; nc++)
                                    I[x][na][nb + 1][nc] = I[x][na + 1][nb][nc] + AB[x] * I[x][na][nb][nc];
                    }
                    for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                        const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                        for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                            const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                            double *restrict dst = cart_buf + (ia_c * ncj_c + jb_c) * nck_c;
                            if (!ip1) {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    dst[kc_c] += w * I[0][ax][bx][cx] * I[1][ay][by][cy] * I[2][az][bz][cz];
                                }
                            } else {
                                const double two_a = pr->two_a;
                                double *restrict dy_dst = dst + blk_cart, *restrict dz_dst = dst + 2 * blk_cart;
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const double ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                    const double dx = -two_a * I[0][ax + 1][bx][cx] + (ax > 0 ? ax * I[0][ax - 1][bx][cx] : 0.0);
                                    const double dy = -two_a * I[1][ay + 1][by][cy] + (ay > 0 ? ay * I[1][ay - 1][by][cy] : 0.0);
                                    const double dz = -two_a * I[2][az + 1][bz][cz] + (az > 0 ? az * I[2][az - 1][bz][cz] : 0.0);
                                    dst[kc_c] += w * dx * iy * iz;
                                    dy_dst[kc_c] += w * ix * dy * iz;
                                    dz_dst[kc_c] += w * ix * iy * dz;
                                }
                            }
                        }
                    }
                }
            }
            goto done_cart;
        }
    }
#elif defined(__wasm_simd128__)
    if (nroots <= 2 && npr * npk >= 2 && ip1 != 2) {
        const int tot_p = npr * npk;
        v128_t cart4[3 * 6 * 6 * 6]; /* max blk_cart when nroots <= 2 (li+lj+lk+ip1 <= 3): lk<=3 -> <= 6*6*6=216 */
        if (blk_cart <= 216) {
            for (int t = 0; t < comp * blk_cart; t++)
                cart4[t] = wasm_f64x2_splat(0.0);
            const v128_t ABx4 = wasm_f64x2_splat(ABx), ABy4 = wasm_f64x2_splat(ABy), ABz4 = wasm_f64x2_splat(ABz);
            const v128_t Cx4 = wasm_f64x2_splat(C[0]), Cy4 = wasm_f64x2_splat(C[1]), Cz4 = wasm_f64x2_splat(C[2]);
            int idx_p = 0;
            for (; idx_p + 2 <= tot_p; idx_p += 2) {
                double p_a[2], hip_a[2], ta_a[2], pax_a[2], pay_a[2], paz_a[2], pqx_a[2], pqy_a[2], pqz_a[2], bf_a[2], g_a[2], cg_a[2];
                for (int l = 0; l < 2; l++) {
                    const int id = idx_p + l, m = id / npk, kp = id % npk;
                    const gdft_3c_prim_t *pr = &pair->prims[m];
                    p_a[l] = pr->p;
                    hip_a[l] = 0.5 * pr->inv_p;
                    ta_a[l] = pr->two_a;
                    pax_a[l] = pr->PAx;
                    pay_a[l] = pr->PAy;
                    paz_a[l] = pr->PAz;
                    pqx_a[l] = pr->Px - C[0];
                    pqy_a[l] = pr->Py - C[1];
                    pqz_a[l] = pr->Pz - C[2];
                    bf_a[l] = pr->base_fac;
                    g_a[l] = ec[kp];
                    cg_a[l] = cc[kp] / ec[kp];
                }
                const v128_t p = wasm_v128_load(p_a), half_inv_p = wasm_v128_load(hip_a), two_a = wasm_v128_load(ta_a);
                const v128_t PAx = wasm_v128_load(pax_a), PAy = wasm_v128_load(pay_a), PAz = wasm_v128_load(paz_a);
                const v128_t PQx = wasm_v128_load(pqx_a), PQy = wasm_v128_load(pqy_a), PQz = wasm_v128_load(pqz_a);
                const v128_t bf = wasm_v128_load(bf_a), g = wasm_v128_load(g_a), cg = wasm_v128_load(cg_a);
                const v128_t inv_g = wasm_f64x2_div(wasm_f64x2_splat(1.0), g);
                const v128_t inv_pg = wasm_f64x2_div(wasm_f64x2_splat(1.0), wasm_f64x2_add(p, g));
                const v128_t pq2 = W2FMA(PQx, PQx, W2FMA(PQy, PQy, wasm_f64x2_mul(PQz, PQz)));
                const v128_t T = wasm_f64x2_mul(wasm_f64x2_mul(p, g), wasm_f64x2_mul(inv_pg, pq2));
                const v128_t fac = wasm_f64x2_mul(bf, wasm_f64x2_mul(cg, wasm_f64x2_sqrt(inv_pg)));

                v128_t rs4[2], ws4[2];
                if (nroots == 1) {
                    v128_t F[2];
                    boys2_wasm(1, T, F);
                    rs4[0] = wasm_f64x2_div(F[1], F[0]);
                    ws4[0] = F[0];
                } else {
                    v128_t F[4];
                    boys2_wasm(3, T, F);
                    v128_t det = wasm_f64x2_sub(wasm_f64x2_mul(F[0], F[2]), wasm_f64x2_mul(F[1], F[1]));
                    v128_t inv = wasm_f64x2_div(wasm_f64x2_splat(1.0), det);
                    v128_t c0 = wasm_f64x2_mul(wasm_f64x2_sub(wasm_f64x2_mul(F[3], F[1]), wasm_f64x2_mul(F[2], F[2])), inv);
                    v128_t c1 = wasm_f64x2_mul(wasm_f64x2_sub(wasm_f64x2_mul(F[1], F[2]), wasm_f64x2_mul(F[0], F[3])), inv);
                    v128_t disc = wasm_f64x2_max(wasm_f64x2_splat(0.0), wasm_f64x2_sub(wasm_f64x2_mul(c1, c1), wasm_f64x2_mul(wasm_f64x2_splat(4.0), c0)));
                    v128_t sq = wasm_f64x2_sqrt(disc);
                    v128_t r0 = wasm_f64x2_mul(wasm_f64x2_splat(0.5), wasm_f64x2_neg(wasm_f64x2_add(c1, sq)));
                    v128_t r1 = wasm_f64x2_mul(wasm_f64x2_splat(0.5), wasm_f64x2_sub(sq, c1));
                    rs4[0] = r0;
                    rs4[1] = r1;
                    v128_t w0 = wasm_f64x2_div(wasm_f64x2_sub(wasm_f64x2_mul(r1, F[0]), F[1]), wasm_f64x2_sub(r1, r0));
                    ws4[0] = w0;
                    ws4[1] = wasm_f64x2_sub(F[0], w0);
                }
                const v128_t g_inv_pg = wasm_f64x2_mul(g, inv_pg);
                const v128_t p_inv_pg = wasm_f64x2_mul(p, inv_pg);
                for (int r = 0; r < nroots; r++) {
                    const v128_t t2 = rs4[r];
                    const v128_t w = wasm_f64x2_mul(ws4[r], fac);
                    const v128_t B00 = wasm_f64x2_mul(wasm_f64x2_splat(0.5), wasm_f64x2_mul(t2, inv_pg));
                    const v128_t t2_g = wasm_f64x2_mul(g_inv_pg, t2);
                    const v128_t t2_p = wasm_f64x2_mul(p_inv_pg, t2);
                    const v128_t B10 = wasm_f64x2_mul(half_inv_p, wasm_f64x2_sub(wasm_f64x2_splat(1.0), t2_g));
                    const v128_t B01 = wasm_f64x2_mul(wasm_f64x2_mul(wasm_f64x2_splat(0.5), inv_g), wasm_f64x2_sub(wasm_f64x2_splat(1.0), t2_p));
                    const v128_t C00[3] = {
                        wasm_f64x2_sub(PAx, wasm_f64x2_mul(t2_g, PQx)),
                        wasm_f64x2_sub(PAy, wasm_f64x2_mul(t2_g, PQy)),
                        wasm_f64x2_sub(PAz, wasm_f64x2_mul(t2_g, PQz))
                    };
                    const v128_t Cp00[3] = {
                        wasm_f64x2_mul(t2_p, PQx),
                        wasm_f64x2_mul(t2_p, PQy),
                        wasm_f64x2_mul(t2_p, PQz)
                    };
                    const v128_t AB[3] = { ABx4, ABy4, ABz4 };
                    v128_t I[3][5][3][4];
                    for (int x = 0; x < 3; x++) {
                        I[x][0][0][0] = wasm_f64x2_splat(1.0);
                        for (int na = 0; na < na_max; na++) {
                            v128_t v = wasm_f64x2_mul(C00[x], I[x][na][0][0]);
                            if (na > 0)
                                v = W2FMA(wasm_f64x2_splat((double)na), wasm_f64x2_mul(B10, I[x][na - 1][0][0]), v);
                            I[x][na + 1][0][0] = v;
                        }
                        for (int nc = 0; nc < lk; nc++) {
                            for (int na = 0; na <= na_max; na++) {
                                v128_t v = wasm_f64x2_mul(Cp00[x], I[x][na][0][nc]);
                                if (nc > 0)
                                    v = W2FMA(wasm_f64x2_splat((double)nc), wasm_f64x2_mul(B01, I[x][na][0][nc - 1]), v);
                                if (na > 0)
                                    v = W2FMA(wasm_f64x2_splat((double)na), wasm_f64x2_mul(B00, I[x][na - 1][0][nc]), v);
                                I[x][na][0][nc + 1] = v;
                            }
                        }
                        for (int nb = 0; nb < lj; nb++)
                            for (int na = 0; na <= na_max - nb - 1; na++)
                                for (int nc = 0; nc <= lk; nc++)
                                    I[x][na][nb + 1][nc] = W2FMA(AB[x], I[x][na][nb][nc], I[x][na + 1][nb][nc]);
                    }
                    for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                        const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                        for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                            const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                            const int base = (ia_c * ncj_c + jb_c) * nck_c;
                            if (!ip1) {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    v128_t pval = wasm_f64x2_mul(w, wasm_f64x2_mul(I[0][ax][bx][cx], wasm_f64x2_mul(I[1][ay][by][cy], I[2][az][bz][cz])));
                                    cart4[base + kc_c] = wasm_f64x2_add(cart4[base + kc_c], pval);
                                }
                            } else {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const v128_t ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                    v128_t dx = wasm_f64x2_mul(wasm_f64x2_neg(two_a), I[0][ax + 1][bx][cx]);
                                    v128_t dy = wasm_f64x2_mul(wasm_f64x2_neg(two_a), I[1][ay + 1][by][cy]);
                                    v128_t dz = wasm_f64x2_mul(wasm_f64x2_neg(two_a), I[2][az + 1][bz][cz]);
                                    if (ax > 0)
                                        dx = W2FMA(wasm_f64x2_splat((double)ax), I[0][ax - 1][bx][cx], dx);
                                    if (ay > 0)
                                        dy = W2FMA(wasm_f64x2_splat((double)ay), I[1][ay - 1][by][cy], dy);
                                    if (az > 0)
                                        dz = W2FMA(wasm_f64x2_splat((double)az), I[2][az - 1][bz][cz], dz);
                                    cart4[base + kc_c] = W2FMA(w, wasm_f64x2_mul(dx, wasm_f64x2_mul(iy, iz)), cart4[base + kc_c]);
                                    cart4[blk_cart + base + kc_c] = W2FMA(w, wasm_f64x2_mul(ix, wasm_f64x2_mul(dy, iz)), cart4[blk_cart + base + kc_c]);
                                    cart4[2 * blk_cart + base + kc_c] = W2FMA(w, wasm_f64x2_mul(ix, wasm_f64x2_mul(iy, dz)), cart4[2 * blk_cart + base + kc_c]);
                                }
                            }
                        }
                    }
                }
            }
            for (int t = 0; t < comp * blk_cart; t++) {
                double v[2];
                wasm_v128_store(v, cart4[t]);
                cart_buf[t] = v[0] + v[1];
            }
            for (; idx_p < tot_p; idx_p++) {
                const int m = idx_p / npk, kp = idx_p % npk;
                const gdft_3c_prim_t *pr = &pair->prims[m];
                const double p = pr->p, half_inv_p = 0.5 * pr->inv_p, two_a = pr->two_a;
                const double PAx = pr->PAx, PAy = pr->PAy, PAz = pr->PAz;
                const double PQx = pr->Px - C[0], PQy = pr->Py - C[1], PQz = pr->Pz - C[2];
                const double pq2 = PQx * PQx + PQy * PQy + PQz * PQz;
                const double g = ec[kp], inv_g = 1.0 / g, inv_pg = 1.0 / (p + g);
                const double T = p * g * inv_pg * pq2;
                const double fac = pr->base_fac * cc[kp] * inv_g * sqrt(inv_pg);
                double rs[5], ws[5];
                rys_roots(nroots, T, rs, ws);
                for (int r = 0; r < nroots; r++) {
                    const double t2 = rs[r], w = ws[r] * fac;
                    const double B00 = 0.5 * t2 * inv_pg, B10 = half_inv_p * (1.0 - g * inv_pg * t2), B01 = 0.5 * inv_g * (1.0 - p * inv_pg * t2);
                    const double t2_g = g * inv_pg * t2, t2_p = p * inv_pg * t2;
                    const double C00[3] = { PAx - t2_g * PQx, PAy - t2_g * PQy, PAz - t2_g * PQz };
                    const double Cp00[3] = { t2_p * PQx, t2_p * PQy, t2_p * PQz };
                    const double AB[3] = { ABx, ABy, ABz };
                    double I[3][8][3][5];
                    for (int x = 0; x < 3; x++) {
                        I[x][0][0][0] = 1.0;
                        for (int na = 0; na < na_max; na++)
                            I[x][na + 1][0][0] = C00[x] * I[x][na][0][0] + (na > 0 ? (double)na * B10 * I[x][na - 1][0][0] : 0.0);
                        for (int nc = 0; nc < lk; nc++)
                            for (int na = 0; na <= na_max; na++) {
                                double v = Cp00[x] * I[x][na][0][nc];
                                if (nc > 0)
                                    v += (double)nc * B01 * I[x][na][0][nc - 1];
                                if (na > 0)
                                    v += (double)na * B00 * I[x][na - 1][0][nc];
                                I[x][na][0][nc + 1] = v;
                            }
                        for (int nb = 0; nb < lj; nb++)
                            for (int na = 0; na <= na_max - nb - 1; na++)
                                for (int nc = 0; nc <= lk; nc++)
                                    I[x][na][nb + 1][nc] = I[x][na + 1][nb][nc] + AB[x] * I[x][na][nb][nc];
                    }
                    for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                        const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                        for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                            const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                            double *restrict dst = cart_buf + (ia_c * ncj_c + jb_c) * nck_c;
                            if (!ip1) {
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    dst[kc_c] += w * I[0][ax][bx][cx] * I[1][ay][by][cy] * I[2][az][bz][cz];
                                }
                            } else {
                                double *restrict d0 = dst, *restrict d1 = dst + blk_cart, *restrict d2 = dst + 2 * blk_cart;
                                for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                    const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                    const double ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                    const double dx = -two_a * I[0][ax + 1][bx][cx] + (ax > 0 ? (double)ax * I[0][ax - 1][bx][cx] : 0.0);
                                    const double dy = -two_a * I[1][ay + 1][by][cy] + (ay > 0 ? (double)ay * I[1][ay - 1][by][cy] : 0.0);
                                    const double dz = -two_a * I[2][az + 1][bz][cz] + (az > 0 ? (double)az * I[2][az - 1][bz][cz] : 0.0);
                                    d0[kc_c] += w * dx * iy * iz;
                                    d1[kc_c] += w * ix * dy * iz;
                                    d2[kc_c] += w * ix * iy * dz;
                                }
                            }
                        }
                    }
                }
            }
            goto done_cart;
        }
    }
#endif

    for (int m = 0; m < npr; m++) {
        const gdft_3c_prim_t *pr = &pair->prims[m];
        const double p = pr->p, half_inv_p = 0.5 * pr->inv_p, two_a = pr->two_a;
        const double PAx = pr->PAx, PAy = pr->PAy, PAz = pr->PAz;
        const double PQx = pr->Px - C[0], PQy = pr->Py - C[1], PQz = pr->Pz - C[2];
        const double pq2 = PQx * PQx + PQy * PQy + PQz * PQz;
        const double base_fac = pr->base_fac;

        for (int kp = 0; kp < npk; kp++) {
            const double g = ec[kp], inv_g = 1.0 / g, inv_pg = 1.0 / (p + g);
            const double T = p * g * inv_pg * pq2;
            const double fac = base_fac * cc[kp] * inv_g * sqrt(inv_pg);
            double rs[5], ws[5];
            rys_roots(nroots, T, rs, ws);

            for (int r = 0; r < nroots; r++) {
                const double t2 = rs[r], w = ws[r] * fac;
                const double B00 = 0.5 * t2 * inv_pg;
                const double B10 = half_inv_p * (1.0 - g * inv_pg * t2);
                const double B01 = 0.5 * inv_g * (1.0 - p * inv_pg * t2);
                const double t2_g = g * inv_pg * t2, t2_p = p * inv_pg * t2;
                const double C00[3] = { PAx - t2_g * PQx, PAy - t2_g * PQy, PAz - t2_g * PQz };
                const double Cp00[3] = { t2_p * PQx, t2_p * PQy, t2_p * PQz };
                const double AB[3] = { ABx, ABy, ABz };

                double I[3][8][3][5];
                for (int x = 0; x < 3; x++) {
                    I[x][0][0][0] = 1.0;
                    for (int na = 0; na < na_max; na++)
                        I[x][na + 1][0][0] = C00[x] * I[x][na][0][0] + (na > 0 ? (double)na * B10 * I[x][na - 1][0][0] : 0.0);
                    for (int nc = 0; nc < lk; nc++) {
                        for (int na = 0; na <= na_max; na++) {
                            double v = Cp00[x] * I[x][na][0][nc];
                            if (nc > 0)
                                v += (double)nc * B01 * I[x][na][0][nc - 1];
                            if (na > 0)
                                v += (double)na * B00 * I[x][na - 1][0][nc];
                            I[x][na][0][nc + 1] = v;
                        }
                    }
                    for (int nb = 0; nb < lj; nb++) {
                        for (int na = 0; na <= na_max - nb - 1; na++) {
                            double *restrict idst = I[x][na][nb + 1];
                            const double *restrict is1 = I[x][na + 1][nb];
                            const double *restrict is0 = I[x][na][nb];
                            const double abx = AB[x];
#pragma omp simd
                            for (int nc = 0; nc <= lk; nc++)
                                idst[nc] = is1[nc] + abx * is0[nc];
                        }
                    }
                }

                for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                    const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                    for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                        const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                        double *restrict dst = cart_buf + (ia_c * ncj_c + jb_c) * nck_c;
                        if (!ip1) {
                            for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                dst[kc_c] += w * I[0][ax][bx][cx] * I[1][ay][by][cy] * I[2][az][bz][cz];
                            }
                        } else if (ip1 == 1) {
                            double *restrict d0 = dst;
                            double *restrict d1 = dst + blk_cart;
                            double *restrict d2 = dst + 2 * blk_cart;
                            for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                const double ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                const double dx = -two_a * I[0][ax + 1][bx][cx] + (ax > 0 ? (double)ax * I[0][ax - 1][bx][cx] : 0.0);
                                const double dy = -two_a * I[1][ay + 1][by][cy] + (ay > 0 ? (double)ay * I[1][ay - 1][by][cy] : 0.0);
                                const double dz = -two_a * I[2][az + 1][bz][cz] + (az > 0 ? (double)az * I[2][az - 1][bz][cz] : 0.0);
                                d0[kc_c] += w * dx * iy * iz;
                                d1[kc_c] += w * ix * dy * iz;
                                d2[kc_c] += w * ix * iy * dz;
                            }
                        } else {
                            double *restrict d0 = dst, *restrict d1 = dst + blk_cart, *restrict d2 = dst + 2 * blk_cart;
                            double *restrict d3 = dst + 3 * blk_cart, *restrict d4 = dst + 4 * blk_cart;
                            double *restrict d5 = dst + 5 * blk_cart, *restrict d6 = dst + 6 * blk_cart;
                            double *restrict d7 = dst + 7 * blk_cart, *restrict d8 = dst + 8 * blk_cart;
                            const double A2 = two_a * two_a;
                            for (int kc_c = 0; kc_c < nck_c; kc_c++) {
                                const int cx = _CART_XYZ[lk][kc_c][0], cy = _CART_XYZ[lk][kc_c][1], cz = _CART_XYZ[lk][kc_c][2];
                                const double ix = I[0][ax][bx][cx], iy = I[1][ay][by][cy], iz = I[2][az][bz][cz];
                                const double ddx = -two_a * I[0][ax + 1][bx][cx] + (ax > 0 ? (double)ax * I[0][ax - 1][bx][cx] : 0.0);
                                const double ddy = -two_a * I[1][ay + 1][by][cy] + (ay > 0 ? (double)ay * I[1][ay - 1][by][cy] : 0.0);
                                const double ddz = -two_a * I[2][az + 1][bz][cz] + (az > 0 ? (double)az * I[2][az - 1][bz][cz] : 0.0);
                                const double qxx = A2 * I[0][ax + 2][bx][cx] - two_a * (double)(2 * ax + 1) * ix + (ax > 1 ? (double)(ax * (ax - 1)) * I[0][ax - 2][bx][cx] : 0.0);
                                const double qyy = A2 * I[1][ay + 2][by][cy] - two_a * (double)(2 * ay + 1) * iy + (ay > 1 ? (double)(ay * (ay - 1)) * I[1][ay - 2][by][cy] : 0.0);
                                const double qzz = A2 * I[2][az + 2][bz][cz] - two_a * (double)(2 * az + 1) * iz + (az > 1 ? (double)(az * (az - 1)) * I[2][az - 2][bz][cz] : 0.0);
                                d0[kc_c] += w * qxx * iy * iz;
                                d1[kc_c] += w * ddx * ddy * iz;
                                d2[kc_c] += w * ddx * iy * ddz;
                                d3[kc_c] += w * ddx * ddy * iz;
                                d4[kc_c] += w * ix * qyy * iz;
                                d5[kc_c] += w * ix * ddy * ddz;
                                d6[kc_c] += w * ddx * iy * ddz;
                                d7[kc_c] += w * ix * ddy * ddz;
                                d8[kc_c] += w * ix * iy * qzz;
                            }
                        }
                    }
                }
            }
        }
    }

done_cart:;
    const int stride_i = 1, stride_j = nci_s, stride_k = nci_s * ncj_s, stride_c = nci_s * ncj_s * nck_s;
    for (int c = 0; c < comp; c++)
        c2s_3d(li, lj, lk, cart_buf + c * blk_cart, out + c * stride_c, stride_i, stride_j, stride_k);
    return 1;
}

int gdft_int3c2e_pair_sph(double *out, const gdft_3c_pair_t *restrict pair, int sk, const int *restrict atm, const int *restrict bas,
    const double *env) {
    return int3c2e_pair_core(out, pair, sk, atm, bas, env, 0);
}

int gdft_int3c2e_pair_ip1_sph(double *out, const gdft_3c_pair_t *restrict pair, int sk, const int *restrict atm, const int *restrict bas,
    const double *env) {
    return int3c2e_pair_core(out, pair, sk, atm, bas, env, 1);
}

int gdft_int3c2e_pair_ip2_sph(double *out, const gdft_3c_pair_t *restrict pair, int sk, const int *restrict atm, const int *restrict bas,
    const double *env) {
    return int3c2e_pair_core(out, pair, sk, atm, bas, env, 2);
}

void gdft_int3c2e_pcm4(double *out0, double *out1, double *out2, double *out3, const gdft_3c_pair_t *restrict pair,
    const int *restrict sk4, int ip1, const int *restrict atm, const int *restrict bas, const double *env) {
#ifdef __AVX2__
    const int npr = pair->nprim;
    const int li = pair->li, lj = pair->lj;
    const int nci_c = _CART_N[li], ncj_c = _CART_N[lj], blk_s = nci_c * ncj_c;
    const int nci_s = _SPH_N[li], ncj_s = _SPH_N[lj], comp = ip1 ? 3 : 1;
    if (npr == 0) {
        for (int t = 0; t < comp * nci_s * ncj_s; t++)
            out0[t] = out1[t] = out2[t] = out3[t] = 0.0;
        return;
    }
    const double *C0 = env + atm[bas[sk4[0] * _BAS_SLOTS + _ATOM_OF] * _ATM_SLOTS + _PTR_COORD];
    const double *C1 = env + atm[bas[sk4[1] * _BAS_SLOTS + _ATOM_OF] * _ATM_SLOTS + _PTR_COORD];
    const double *C2 = env + atm[bas[sk4[2] * _BAS_SLOTS + _ATOM_OF] * _ATM_SLOTS + _PTR_COORD];
    const double *C3 = env + atm[bas[sk4[3] * _BAS_SLOTS + _ATOM_OF] * _ATM_SLOTS + _PTR_COORD];
    const __m256d Cx = _mm256_set_pd(C3[0], C2[0], C1[0], C0[0]);
    const __m256d Cy = _mm256_set_pd(C3[1], C2[1], C1[1], C0[1]);
    const __m256d Cz = _mm256_set_pd(C3[2], C2[2], C1[2], C0[2]);
    const __m256d g4 = _mm256_set_pd(env[bas[sk4[3] * _BAS_SLOTS + _PTR_EXP]],
        env[bas[sk4[2] * _BAS_SLOTS + _PTR_EXP]],
        env[bas[sk4[1] * _BAS_SLOTS + _PTR_EXP]],
        env[bas[sk4[0] * _BAS_SLOTS + _PTR_EXP]]);
    const __m256d cc4 = _mm256_set_pd(env[bas[sk4[3] * _BAS_SLOTS + _PTR_COEFF]],
        env[bas[sk4[2] * _BAS_SLOTS + _PTR_COEFF]],
        env[bas[sk4[1] * _BAS_SLOTS + _PTR_COEFF]],
        env[bas[sk4[0] * _BAS_SLOTS + _PTR_COEFF]]);
    const __m256d cg4 = _mm256_div_pd(cc4, g4);
    const int na_max = li + lj + ip1;
    const int nroots = na_max / 2 + 1; /* lk == 0, nroots in {1, 2, 3} */

    __m256d cart4[3 * 6 * 6];
    for (int t = 0; t < comp * blk_s; t++)
        cart4[t] = _mm256_setzero_pd();

    const __m256d ABx = _mm256_set1_pd(pair->ABx), ABy = _mm256_set1_pd(pair->ABy), ABz = _mm256_set1_pd(pair->ABz);

    for (int m = 0; m < npr; m++) {
        const gdft_3c_prim_t *pr = &pair->prims[m];
        const __m256d p = _mm256_set1_pd(pr->p);
        const __m256d half_inv_p = _mm256_set1_pd(0.5 * pr->inv_p);
        const __m256d two_a = _mm256_set1_pd(pr->two_a);
        const __m256d PAx = _mm256_set1_pd(pr->PAx), PAy = _mm256_set1_pd(pr->PAy), PAz = _mm256_set1_pd(pr->PAz);
        const __m256d PQx = _mm256_sub_pd(_mm256_set1_pd(pr->Px), Cx);
        const __m256d PQy = _mm256_sub_pd(_mm256_set1_pd(pr->Py), Cy);
        const __m256d PQz = _mm256_sub_pd(_mm256_set1_pd(pr->Pz), Cz);
        const __m256d pq2 = _mm256_fmadd_pd(PQx, PQx, _mm256_fmadd_pd(PQy, PQy, _mm256_mul_pd(PQz, PQz)));
        const __m256d inv_pg = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_add_pd(p, g4));
        const __m256d T = _mm256_mul_pd(_mm256_mul_pd(p, g4), _mm256_mul_pd(inv_pg, pq2));
        const __m256d fac = _mm256_mul_pd(_mm256_set1_pd(pr->base_fac), _mm256_mul_pd(cg4, _mm256_sqrt_pd(inv_pg)));

        __m256d rs4[3], ws4[3];
        if (nroots == 1) {
            __m256d F[2];
            boys4_avx2(1, T, F);
            rs4[0] = _mm256_div_pd(F[1], F[0]);
            ws4[0] = F[0];
        } else if (nroots == 2) {
            __m256d F[4];
            boys4_avx2(3, T, F);
            __m256d det = _mm256_fmsub_pd(F[0], F[2], _mm256_mul_pd(F[1], F[1]));
            __m256d inv = _mm256_div_pd(_mm256_set1_pd(1.0), det);
            __m256d c0 = _mm256_mul_pd(_mm256_fmsub_pd(F[3], F[1], _mm256_mul_pd(F[2], F[2])), inv);
            __m256d c1 = _mm256_mul_pd(_mm256_fmsub_pd(F[1], F[2], _mm256_mul_pd(F[0], F[3])), inv);
            __m256d disc = _mm256_max_pd(_mm256_setzero_pd(), _mm256_fmsub_pd(c1, c1, _mm256_mul_pd(_mm256_set1_pd(4.0), c0)));
            __m256d sq = _mm256_sqrt_pd(disc);
            __m256d r0 = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(_mm256_setzero_pd(), _mm256_add_pd(c1, sq)));
            __m256d r1 = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(sq, c1));
            rs4[0] = r0;
            rs4[1] = r1;
            __m256d w0 = _mm256_div_pd(_mm256_fmsub_pd(r1, F[0], F[1]), _mm256_sub_pd(r1, r0));
            ws4[0] = w0;
            ws4[1] = _mm256_sub_pd(F[0], w0);
        } else {
            double ts[4];
            _mm256_storeu_pd(ts, T);
            double rr[3][4], ww[3][4];
            for (int l = 0; l < 4; l++) {
                double r_s[5], w_s[5];
                rys_roots(nroots, ts[l], r_s, w_s);
                for (int r = 0; r < nroots; r++) {
                    rr[r][l] = r_s[r];
                    ww[r][l] = w_s[r];
                }
            }
            for (int r = 0; r < nroots; r++) {
                rs4[r] = _mm256_set_pd(rr[r][3], rr[r][2], rr[r][1], rr[r][0]);
                ws4[r] = _mm256_set_pd(ww[r][3], ww[r][2], ww[r][1], ww[r][0]);
            }
        }

        const __m256d g_inv_pg = _mm256_mul_pd(g4, inv_pg);
        for (int r = 0; r < nroots; r++) {
            const __m256d t2 = rs4[r];
            const __m256d w = _mm256_mul_pd(ws4[r], fac);
            const __m256d t2_g = _mm256_mul_pd(g_inv_pg, t2);
            const __m256d B10 = _mm256_mul_pd(half_inv_p, _mm256_sub_pd(_mm256_set1_pd(1.0), t2_g));
            const __m256d C00[3] = {
                _mm256_fnmadd_pd(t2_g, PQx, PAx),
                _mm256_fnmadd_pd(t2_g, PQy, PAy),
                _mm256_fnmadd_pd(t2_g, PQz, PAz)
            };
            const __m256d AB[3] = { ABx, ABy, ABz };
            __m256d I[3][6][3];
            for (int x = 0; x < 3; x++) {
                I[x][0][0] = _mm256_set1_pd(1.0);
                for (int na = 0; na < na_max; na++) {
                    __m256d v = _mm256_mul_pd(C00[x], I[x][na][0]);
                    if (na > 0)
                        v = _mm256_fmadd_pd(_mm256_set1_pd((double)na), _mm256_mul_pd(B10, I[x][na - 1][0]), v);
                    I[x][na + 1][0] = v;
                }
                for (int nb = 0; nb < lj; nb++)
                    for (int na = 0; na <= na_max - nb - 1; na++)
                        I[x][na][nb + 1] = _mm256_fmadd_pd(AB[x], I[x][na][nb], I[x][na + 1][nb]);
            }
            for (int ia_c = 0; ia_c < nci_c; ia_c++) {
                const int ax = _CART_XYZ[li][ia_c][0], ay = _CART_XYZ[li][ia_c][1], az = _CART_XYZ[li][ia_c][2];
                for (int jb_c = 0; jb_c < ncj_c; jb_c++) {
                    const int bx = _CART_XYZ[lj][jb_c][0], by = _CART_XYZ[lj][jb_c][1], bz = _CART_XYZ[lj][jb_c][2];
                    const int idx = ia_c * ncj_c + jb_c;
                    if (!ip1) {
                        __m256d pval = _mm256_mul_pd(w, _mm256_mul_pd(I[0][ax][bx], _mm256_mul_pd(I[1][ay][by], I[2][az][bz])));
                        cart4[idx] = _mm256_add_pd(cart4[idx], pval);
                    } else {
                        const __m256d ix = I[0][ax][bx], iy = I[1][ay][by], iz = I[2][az][bz];
                        __m256d dx = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), two_a), I[0][ax + 1][bx]);
                        __m256d dy = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), two_a), I[1][ay + 1][by]);
                        __m256d dz = _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), two_a), I[2][az + 1][bz]);
                        if (ax > 0)
                            dx = _mm256_fmadd_pd(_mm256_set1_pd((double)ax), I[0][ax - 1][bx], dx);
                        if (ay > 0)
                            dy = _mm256_fmadd_pd(_mm256_set1_pd((double)ay), I[1][ay - 1][by], dy);
                        if (az > 0)
                            dz = _mm256_fmadd_pd(_mm256_set1_pd((double)az), I[2][az - 1][bz], dz);
                        cart4[idx] = _mm256_fmadd_pd(w, _mm256_mul_pd(dx, _mm256_mul_pd(iy, iz)), cart4[idx]);
                        cart4[blk_s + idx] = _mm256_fmadd_pd(w, _mm256_mul_pd(ix, _mm256_mul_pd(dy, iz)), cart4[blk_s + idx]);
                        cart4[2 * blk_s + idx] = _mm256_fmadd_pd(w, _mm256_mul_pd(ix, _mm256_mul_pd(iy, dz)), cart4[2 * blk_s + idx]);
                    }
                }
            }
        }
    }

    double c0_buf[3 * 6 * 6], c1_buf[3 * 6 * 6], c2_buf[3 * 6 * 6], c3_buf[3 * 6 * 6];
    for (int t = 0; t < comp * blk_s; t++) {
        double v[4];
        _mm256_storeu_pd(v, cart4[t]);
        c0_buf[t] = v[0];
        c1_buf[t] = v[1];
        c2_buf[t] = v[2];
        c3_buf[t] = v[3];
    }
    const int stride_c = nci_s * ncj_s;
    for (int c = 0; c < comp; c++) {
        c2s_3d(li, lj, 0, c0_buf + c * blk_s, out0 + c * stride_c, 1, nci_s, stride_c);
        c2s_3d(li, lj, 0, c1_buf + c * blk_s, out1 + c * stride_c, 1, nci_s, stride_c);
        c2s_3d(li, lj, 0, c2_buf + c * blk_s, out2 + c * stride_c, 1, nci_s, stride_c);
        c2s_3d(li, lj, 0, c3_buf + c * blk_s, out3 + c * stride_c, 1, nci_s, stride_c);
    }
#else
    for (int l = 0; l < 4; l++) {
        double *dst = l == 0 ? out0 : (l == 1 ? out1 : (l == 2 ? out2 : out3));
        int3c2e_pair_core(dst, pair, sk4[l], atm, bas, env, ip1);
    }
#endif
}

/* Native AVX-512 / ARM64 NEON batch Boys F0(T) + Gaussian prefactor exp(-a*r^2) for 3c2e primitives (N18). */
void gdft_cint3c_boys_simd(int64_t n, const double *restrict T, const double *restrict arg_exp,
    double *restrict f0_out, double *restrict exp_out) {
    if (T && f0_out && n > 0)
        gdft_vboys0_d(n, T, f0_out);
    if (arg_exp && exp_out && n > 0)
        gdft_vexp_d(n, arg_exp, exp_out);
}

/* Direct AVX-512 / ARM64 NEON vectorized primitive contraction FMA microkernel (N18). */
void gdft_cint3c_fma_simd(int64_t n, double a, const double *restrict x, double *restrict y) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512d va = _mm512_set1_pd(a);
    for (; i + 8 <= n; i += 8) {
        __m512d vx = _mm512_loadu_pd(x + i);
        __m512d vy = _mm512_loadu_pd(y + i);
        _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, vx, vy));
    }
#elif defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t va = vdupq_n_f64(a);
    for (; i + 2 <= n; i += 2) {
        float64x2_t vx = vld1q_f64(x + i);
        float64x2_t vy = vld1q_f64(y + i);
        vst1q_f64(y + i, vfmaq_f64(vy, va, vx));
    }
#endif
    for (; i < n; i++)
        y[i] += a * x[i];
}

/* F14: Batched SIMD Gauss-Rys quadrature (Stieltjes + implicit QL) and fused 2D Rys VRR/HRR 3c2e kernel. */
#include "../../include/gdft/gdft_hmat.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _RYS_GL24_X[12] = {
    0.064056892862605626085043082624745,
    0.191118867473616309158639820757069,
    0.315042679696163374386793291319810,
    0.433793507626045138487084231913349,
    0.545421471388839535658375617218372,
    0.648093651936975569252495786910747,
    0.740124191578554364243828103099978,
    0.820001985973902921953949872669745,
    0.886415527004401034213154341982196,
    0.938274552002732758523649001708721,
    0.974728555971309498198391993008169,
    0.995187219997021360179997409700736
};

static const double _RYS_GL24_W[12] = {
    0.127938195346752156974056165224695,
    0.125837456346828296121375382511183,
    0.121670472927803391204463153476262,
    0.115505668053725601353344483906783,
    0.107444270115965634782577342446606,
    0.097618652104113888269880664464247,
    0.086190161531953275917185202983742,
    0.073346481411080305734033615253116,
    0.059298584915436780746367758500108,
    0.044277438817419806168602748211338,
    0.028531388628933663181307815951878,
    0.012341229799987199546805667070037
};

static inline double rys_hypot_d(double a, double b) {
    const double aa = fabs(a), bb = fabs(b);
    if (aa > bb) {
        const double r = bb / aa;
        return aa * sqrt(1.0 + r * r);
    }
    if (bb > 0.0) {
        const double r = aa / bb;
        return bb * sqrt(1.0 + r * r);
    }
    return 0.0;
}

/* Implicit QL tridiagonal eigensolver for tiny n <= 8 Jacobi matrices; returns sorted eigenvalues d[] and first-row eigenvectors z0[]. */
static void rys_tql(int n, double *restrict d, double *restrict e, double *restrict z0) {
    for (int i = 0; i < n; i++)
        z0[i] = (i == 0) ? 1.0 : 0.0;
    if (n <= 1)
        return;
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0;
        for (;;) {
            int m = l;
            for (; m < n - 1; m++) {
                const double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd)
                    break;
            }
            if (m == l || ++iter > 40)
                break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = rys_hypot_d(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int i = m - 1; i >= l; i--) {
                const double f = s * e[i];
                const double b = c * e[i];
                r = rys_hypot_d(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                const double z_next = z0[i + 1];
                z0[i + 1] = s * z0[i] + c * z_next;
                z0[i] = c * z0[i] - s * z_next;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    for (int i = 0; i < n - 1; i++) {
        int k = i;
        for (int j = i + 1; j < n; j++)
            if (d[j] < d[k])
                k = j;
        if (k != i) {
            const double td = d[i]; d[i] = d[k]; d[k] = td;
            const double tz = z0[i]; z0[i] = z0[k]; z0[k] = tz;
        }
    }
}

static void rys_single_stieltjes(int nroots, double T, double *restrict roots_out, double *restrict wts_out) {
    if (T < 0.0)
        T = 0.0;
    const double b = (T > 38.0) ? sqrt(38.0 / T) : 1.0;
    const double half = 0.5 * b;
    double x2[24], wq[24];
    for (int i = 0; i < 12; i++) {
        const double t1 = half * (1.0 - _RYS_GL24_X[11 - i]);
        const double t2 = half * (1.0 + _RYS_GL24_X[i]);
        const double u1 = t1 * t1, u2 = t2 * t2;
        x2[i] = u1;
        x2[12 + i] = u2;
        wq[i] = half * _RYS_GL24_W[11 - i] * exp(-T * u1);
        wq[12 + i] = half * _RYS_GL24_W[i] * exp(-T * u2);
    }

    double p_prev[24], p_curr[24];
    double alpha[8], beta[8], z0[8];
    double norm_curr = 0.0;
#pragma omp simd reduction(+ : norm_curr)
    for (int q = 0; q < 24; q++) {
        p_prev[q] = 0.0;
        p_curr[q] = 1.0;
        norm_curr += wq[q];
    }
    const double m0 = norm_curr;
    if (nroots == 1) {
        double m1 = 0.0;
#pragma omp simd reduction(+ : m1)
        for (int q = 0; q < 24; q++)
            m1 += wq[q] * x2[q];
        double t2 = (m0 > 1e-300) ? (m1 / m0) : 0.0;
        if (t2 >= 1.0 - 1e-15) t2 = 1.0 - 1e-15;
        roots_out[0] = t2 / (1.0 - t2);
        wts_out[0] = m0;
        return;
    }

    double norm_prev = 1.0;
    for (int k = 0; k < nroots; k++) {
        double num = 0.0;
#pragma omp simd reduction(+ : num)
        for (int q = 0; q < 24; q++)
            num += wq[q] * x2[q] * p_curr[q] * p_curr[q];
        const double ak = (norm_curr > 1e-300) ? (num / norm_curr) : 0.0;
        alpha[k] = ak;
        if (k + 1 < nroots) {
            const double bk2 = (k == 0) ? 0.0 : (norm_curr / norm_prev);
            double norm_next = 0.0;
            double p_next[24];
#pragma omp simd reduction(+ : norm_next)
            for (int q = 0; q < 24; q++) {
                const double pn = (x2[q] - ak) * p_curr[q] - bk2 * p_prev[q];
                p_next[q] = pn;
                norm_next += wq[q] * pn * pn;
            }
            beta[k] = (norm_next > 1e-300 && norm_curr > 1e-300) ? sqrt(norm_next / norm_curr) : 0.0;
            norm_prev = norm_curr;
            norm_curr = norm_next;
            for (int q = 0; q < 24; q++) {
                p_prev[q] = p_curr[q];
                p_curr[q] = p_next[q];
            }
        }
    }
    beta[nroots - 1] = 0.0;
    rys_tql(nroots, alpha, beta, z0);
    for (int r = 0; r < nroots; r++) {
        double t2 = alpha[r];
        if (t2 < 0.0) t2 = 0.0;
        if (t2 >= 1.0 - 1e-15) t2 = 1.0 - 1e-15;
        roots_out[r] = t2 / (1.0 - t2);
        wts_out[r] = m0 * z0[r] * z0[r];
    }
}

int gdft_rys_roots_weights_simd(int nroots, int64_t batch, const double *restrict T,
    double *restrict roots, double *restrict weights, int nthreads) {
    if (nroots < 1 || nroots > 8 || batch < 0 || (batch > 0 && (!T || !roots || !weights)))
        return -1;
    const int nth = nthreads > 1 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (batch >= 32 && nth > 1)
#endif
    for (int64_t b = 0; b < batch; b++)
        rys_single_stieltjes(nroots, T[b], roots + b * nroots, weights + b * nroots);
    return 0;
}

static inline int cart_ncomp(int l) { return (l + 1) * (l + 2) / 2; }

static void cart_enum(int l, int *restrict lx, int *restrict ly, int *restrict lz) {
    int idx = 0;
    for (int ix = l; ix >= 0; ix--) {
        for (int iy = l - ix; iy >= 0; iy--) {
            lx[idx] = ix;
            ly[idx] = iy;
            lz[idx] = l - ix - iy;
            idx++;
        }
    }
}

/* Fused 2D Rys vertical + horizontal recurrence for primitive Cartesian 3c2e shells (la, lb | lc) up to l=4. */
int gdft_rys_vrr_hrr_3c_batch(int la, int lb, int lc, int64_t batch,
    const double *restrict A, const double *restrict B, const double *restrict C,
    const double *restrict alpha, const double *restrict beta, const double *restrict gamma,
    const double *restrict prefac, double *restrict out, int nthreads) {
    if (la < 0 || la > 4 || lb < 0 || lb > 4 || lc < 0 || lc > 4 || batch < 0)
        return -1;
    if (batch == 0)
        return 0;
    if (!A || !B || !C || !alpha || !beta || !gamma || !prefac || !out)
        return -1;
    const int nroots = (la + lb + lc) / 2 + 1;
    const int lab = la + lb;
    const int na = cart_ncomp(la), nb = cart_ncomp(lb), nc = cart_ncomp(lc);
    const int64_t stride = (int64_t)na * (int64_t)nb * (int64_t)nc;
    int ax[15], ay[15], az[15], bx[15], by[15], bz[15], cx[15], cy[15], cz[15];
    cart_enum(la, ax, ay, az);
    cart_enum(lb, bx, by, bz);
    cart_enum(lc, cx, cy, cz);
    const int nth = nthreads > 1 ? nthreads : 1;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (batch >= 16 && nth > 1)
#endif
    for (int64_t idx = 0; idx < batch; idx++) {
        const double al = alpha[idx], be = beta[idx], ga = gamma[idx];
        const double p = al + be;
        const double inv_p = 1.0 / p;
        const double inv_g = 1.0 / ga;
        const double rho = (p * ga) / (p + ga);
        const double Ax = A[3 * idx + 0], Ay = A[3 * idx + 1], Az = A[3 * idx + 2];
        const double Bx = B[3 * idx + 0], By = B[3 * idx + 1], Bz = B[3 * idx + 2];
        const double Cx = C[3 * idx + 0], Cy = C[3 * idx + 1], Cz = C[3 * idx + 2];
        const double Px = (al * Ax + be * Bx) * inv_p;
        const double Py = (al * Ay + be * By) * inv_p;
        const double Pz = (al * Az + be * Bz) * inv_p;
        const double PCx = Px - Cx, PCy = Py - Cy, PCz = Pz - Cz;
        const double T = rho * (PCx * PCx + PCy * PCy + PCz * PCz);

        double u_roots[8], w_roots[8];
        rys_single_stieltjes(nroots, T, u_roots, w_roots);

        /* 2D Rys integrals G[dir][r][i][k] for i in 0..la+lb, k in 0..lc, then HRR to (ia, ib, ic) */
        double Hx[8][5][5][5], Hy[8][5][5][5], Hz[8][5][5][5];
        const double PAx = Px - Ax, PAy = Py - Ay, PAz = Pz - Az;
        const double ABx = Ax - Bx, ABy = Ay - By, ABz = Az - Bz;
        const double PA[3] = { PAx, PAy, PAz };
        const double PC[3] = { PCx, PCy, PCz };
        const double AB[3] = { ABx, ABy, ABz };

        for (int r = 0; r < nroots; r++) {
            const double t2 = u_roots[r] / (1.0 + u_roots[r]);
            const double inv_2p = 0.5 * inv_p;
            const double inv_2g = 0.5 * inv_g;
            const double b00 = 0.5 * t2 / (p + ga);
            const double b10 = inv_2p * (1.0 - (ga / (p + ga)) * t2);
            const double b01 = inv_2g * (1.0 - (p / (p + ga)) * t2);

            for (int d = 0; d < 3; d++) {
                double G[9][5];
                const double c00 = PA[d] - (ga / (p + ga)) * t2 * PC[d];
                const double d00 = (p / (p + ga)) * t2 * PC[d];
                G[0][0] = 1.0;
                if (lab >= 1)
                    G[1][0] = c00;
                for (int i = 1; i < lab; i++)
                    G[i + 1][0] = c00 * G[i][0] + (double)i * b10 * G[i - 1][0];
                for (int k = 0; k < lc; k++) {
                    G[0][k + 1] = d00 * G[0][k] + (k > 0 ? (double)k * b01 * G[0][k - 1] : 0.0);
                    for (int i = 1; i <= lab; i++)
                        G[i][k + 1] = d00 * G[i][k] + (k > 0 ? (double)k * b01 * G[i][k - 1] : 0.0)
                            + (double)i * b00 * G[i - 1][k];
                }
                /* Fused HRR: transfer angular momentum from A to B */
                double (*Hdst)[5][5] = (d == 0) ? Hx[r] : ((d == 1) ? Hy[r] : Hz[r]);
                for (int k = 0; k <= lc; k++) {
                    double tmp[9][5];
                    for (int i = 0; i <= lab; i++)
                        tmp[i][0] = G[i][k];
                    for (int jb = 0; jb < lb; jb++) {
                        for (int ia = 0; ia <= lab - jb - 1; ia++)
                            tmp[ia][jb + 1] = tmp[ia + 1][jb] + AB[d] * tmp[ia][jb];
                    }
                    for (int ia = 0; ia <= la; ia++)
                        for (int jb = 0; jb <= lb; jb++)
                            Hdst[ia][jb][k] = tmp[ia][jb];
                }
            }
        }

        const double fac = prefac[idx] * 2.0 * _PI25 / (p * ga * sqrt(p + ga));
        double *dst = out + idx * stride;
        int64_t pos = 0;
        for (int ia = 0; ia < na; ia++) {
            for (int ib = 0; ib < nb; ib++) {
                for (int ic = 0; ic < nc; ic++) {
                    double val = 0.0;
                    for (int r = 0; r < nroots; r++)
                        val += w_roots[r] * Hx[r][ax[ia]][bx[ib]][cx[ic]]
                            * Hy[r][ay[ia]][by[ib]][cy[ic]] * Hz[r][az[ia]][bz[ib]][cz[ic]];
                    dst[pos++] = fac * val;
                }
            }
        }
    }
    return 0;
}

/* Contracted Head-Gordon-Pople (HGP) 3c2e kernel: accumulates VRR (m, 0 | c) over all primitive
 * triples (p_a, p_b, p_c) FIRST, then applies HRR (m, 0 | c) -> (a, b | c) ONCE outside the
 * primitive contraction loop (supports up to l=5 h-shells for TZ/QZ/aug-* basis sets). */
int gdft_rys_vrr_hgp_contracted(int la, int lb, int lc, int nprim_a, int nprim_b, int nprim_c,
    const double A[3], const double B[3], const double C[3],
    const double *restrict alpha, const double *restrict ca,
    const double *restrict beta, const double *restrict cb,
    const double *restrict gamma, const double *restrict cc, double *restrict out) {
    if (la < 0 || la > 5 || lb < 0 || lb > 5 || lc < 0 || lc > 5)
        return -1;
    if (nprim_a <= 0 || nprim_b <= 0 || nprim_c <= 0 || !out)
        return -1;
    const int lab = la + lb;
    const int nroots = (lab + lc) / 2 + 1;
    if (nroots > 8)
        return -1;
    const int na = cart_ncomp(la), nb = cart_ncomp(lb), nc = cart_ncomp(lc);
    const double ABx = A[0] - B[0], ABy = A[1] - B[1], ABz = A[2] - B[2];
    const double ab2 = ABx * ABx + ABy * ABy + ABz * ABz;

    /* Accumulate contracted (m_x, m_y, m_z | c_x, c_y, c_z) for m_x+m_y+m_z <= lab BEFORE HRR! */
    /* For compact stack footprint, accumulate full 3D contracted Cartesian block [iab][ic] using 1D Rys */
    int ax[21], ay[21], az[21], bx[21], by[21], bz[21], cx[21], cy[21], cz[21];
    cart_enum(la, ax, ay, az);
    cart_enum(lb, bx, by, bz);
    cart_enum(lc, cx, cy, cz);

    /* Contracted (la+lb, 0 | lc) intermediate indexed by (lx, ly, lz, ic) for lx+ly+lz <= lab */
    const int max_m = 11; /* lab <= 10 */
    const size_t n_e0 = (size_t)(max_m * max_m * max_m) * (size_t)nc;
    /* Use fixed-size stack when small, else caller-safe local workspace */
    double e0_stack[21 * 21 * 4];
    (void)e0_stack;
    /* Direct HGP: contract over primitives into (e_x, e_y, e_z) per (la+lb) total shells, then apply
     * binomial HRR expansion (a, b) = sum_{k=0}^{b} C(b, k) * (A-B)^{b-k} * (a+k, 0) OUTSIDE primitive loop! */
    double binom[6][6];
    for (int i = 0; i <= 5; i++) {
        binom[i][0] = 1.0;
        for (int j = 1; j <= i; j++)
            binom[i][j] = (j == i) ? 1.0 : (binom[i - 1][j - 1] + binom[i - 1][j]);
    }
    /* Compute contracted VRR table for needed (mx, my, mz, ic) where mx in [0..la+lb], etc.
     * Number of (mx, my, mz) with mx+my+mz in [la..lab] is at most 286; we index by flat (mx, my, mz)
     * in a compact lookup table of size <= 286 * nc. */
    int n_m = 0;
    int mx_l[286], my_l[286], mz_l[286];
    int m_idx[11][11][11];
    memset(m_idx, -1, sizeof(m_idx));
    for (int l = la; l <= lab; l++) {
        for (int ix = l; ix >= 0; ix--) {
            for (int iy = l - ix; iy >= 0; iy--) {
                const int iz = l - ix - iy;
                m_idx[ix][iy][iz] = n_m;
                mx_l[n_m] = ix;
                my_l[n_m] = iy;
                mz_l[n_m] = iz;
                n_m++;
            }
        }
    }
    (void)n_e0;
    double vrr_ctr[286 * 21];
    memset(vrr_ctr, 0, (size_t)(n_m * nc) * sizeof(double));

    for (int pa = 0; pa < nprim_a; pa++) {
        const double al = alpha[pa];
        for (int pb = 0; pb < nprim_b; pb++) {
            const double be = beta[pb];
            const double p = al + be;
            const double inv_p = 1.0 / p;
            const double mu_ab = al * be * inv_p;
            const double kab = exp(-mu_ab * ab2) * ca[pa] * cb[pb];
            if (fabs(kab) < 1e-16)
                continue;
            const double Px = (al * A[0] + be * B[0]) * inv_p;
            const double Py = (al * A[1] + be * B[1]) * inv_p;
            const double Pz = (al * A[2] + be * B[2]) * inv_p;
            const double PA[3] = { Px - A[0], Py - A[1], Pz - A[2] };
            const double PC[3] = { Px - C[0], Py - C[1], Pz - C[2] };
            const double pc2 = PC[0] * PC[0] + PC[1] * PC[1] + PC[2] * PC[2];

            for (int pc = 0; pc < nprim_c; pc++) {
                const double ga = gamma[pc];
                const double inv_g = 1.0 / ga;
                const double rho = (p * ga) / (p + ga);
                const double T = rho * pc2;
                double u_r[8], w_r[8];
                rys_single_stieltjes(nroots, T, u_r, w_r);

                double Gx[8][11][6], Gy[8][11][6], Gz[8][11][6];
                for (int r = 0; r < nroots; r++) {
                    const double t2 = u_r[r] / (1.0 + u_r[r]);
                    const double b00 = 0.5 * t2 / (p + ga);
                    const double b10 = 0.5 * inv_p * (1.0 - (ga / (p + ga)) * t2);
                    const double b01 = 0.5 * inv_g * (1.0 - (p / (p + ga)) * t2);
                    for (int d = 0; d < 3; d++) {
                        double (*Gd)[6] = (d == 0) ? Gx[r] : ((d == 1) ? Gy[r] : Gz[r]);
                        const double c00 = PA[d] - (ga / (p + ga)) * t2 * PC[d];
                        const double d00 = (p / (p + ga)) * t2 * PC[d];
                        Gd[0][0] = 1.0;
                        if (lab >= 1) Gd[1][0] = c00;
                        for (int i = 1; i < lab; i++)
                            Gd[i + 1][0] = c00 * Gd[i][0] + (double)i * b10 * Gd[i - 1][0];
                        for (int k = 0; k < lc; k++) {
                            Gd[0][k + 1] = d00 * Gd[0][k] + (k > 0 ? (double)k * b01 * Gd[0][k - 1] : 0.0);
                            for (int i = 1; i <= lab; i++)
                                Gd[i][k + 1] = d00 * Gd[i][k] + (k > 0 ? (double)k * b01 * Gd[i][k - 1] : 0.0)
                                    + (double)i * b00 * Gd[i - 1][k];
                        }
                    }
                }
                const double fac = kab * cc[pc] * 2.0 * _PI25 / (p * ga * sqrt(p + ga));
                for (int mi = 0; mi < n_m; mi++) {
                    const int ix = mx_l[mi], iy = my_l[mi], iz = mz_l[mi];
                    for (int ic = 0; ic < nc; ic++) {
                        double val = 0.0;
                        for (int r = 0; r < nroots; r++)
                            val += w_r[r] * Gx[r][ix][cx[ic]] * Gy[r][iy][cy[ic]] * Gz[r][iz][cz[ic]];
                        vrr_ctr[mi * nc + ic] += fac * val;
                    }
                }
            }
        }
    }

    /* HGP Horizontal Recurrence applied ONCE outside the primitive contraction loop! */
    double pow_abx[6], pow_aby[6], pow_abz[6];
    pow_abx[0] = pow_aby[0] = pow_abz[0] = 1.0;
    for (int k = 1; k <= lb; k++) {
        pow_abx[k] = pow_abx[k - 1] * ABx;
        pow_aby[k] = pow_aby[k - 1] * ABy;
        pow_abz[k] = pow_abz[k - 1] * ABz;
    }

    int64_t pos = 0;
    for (int ia = 0; ia < na; ia++) {
        for (int ib = 0; ib < nb; ib++) {
            const int lbx = bx[ib], lby = by[ib], lbz = bz[ib];
            for (int ic = 0; ic < nc; ic++) {
                double sum = 0.0;
                for (int kx = 0; kx <= lbx; kx++) {
                    const double wx = binom[lbx][kx] * pow_abx[lbx - kx];
                    for (int ky = 0; ky <= lby; ky++) {
                        const double wxy = wx * binom[lby][ky] * pow_aby[lby - ky];
                        for (int kz = 0; kz <= lbz; kz++) {
                            const double wxyz = wxy * binom[lbz][kz] * pow_abz[lbz - kz];
                            const int mi = m_idx[ax[ia] + kx][ay[ia] + ky][az[ia] + kz];
                            sum += wxyz * vrr_ctr[mi * nc + ic];
                        }
                    }
                }
                out[pos++] = sum;
            }
        }
    }
    return 0;
}

/* Distance-dependent QQR integral bound (Maurer & Ochsenfeld, JCP 2012) for diffuse aug-* screening:
 * |(ab|cd)| <= Q_ab * Q_cd / max(r_ab_cd - ext_ab - ext_cd, 1.0). */
double gdft_qqr_pair_bound(double q_ab, double q_cd, double r_ab_cd, double ext_ab, double ext_cd) {
    const double r_eff = r_ab_cd - ext_ab - ext_cd;
    if (r_eff > 1.0)
        return (q_ab * q_cd) / r_eff;
    return q_ab * q_cd;
}
