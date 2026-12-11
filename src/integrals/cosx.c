/* Seminumeric Chain-of-Spheres Exchange (COSX) in float64 with overlap-fitting Q matrix, far-field multipoles, and SIMD-batched OS near-field. */
#include "gdft/gdft_align.h"
#include "gdft/gdft_bcsr.h"
#include "gdft_linalg.h"
#include "gdft_hint.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../drv/priv.h"
#include "gdft/gdft_corr_qed.h"
#include "../gdft/gdft_arena.h"
#include "../include/gdft/gdft_parallel.h"
#include "../include/gdft/gdft_trc.h"
#include "../include/gdft/gdft_xc.h"
#include "cint3c_tbl.h"

static const double _COSX_PI = 3.14159265358979323846;

enum { PTR_RINV = 4,
    PTR_RANGE_OMEGA = 8,
    COSX_BLK_NP = 64,
    COSX_OS_VLEN = 16,
    COSX_HI_VLEN = 8,
    _COSX_MAX_NP = 256 };
static const double _COSX_BOYS_ASYMP = 34.0;
static const double _COSX_HALF_SQRT_PI = 0.8862269254527580;
static const double _COSX_D_TINY = 1e-18;
static const double _COSX_EFF_TOL_MIN = 1e-13;
static const double _COSX_MP_ERR_FAC = 0.02;
static const double _COSX_PRIM_SCREEN_FAC = 0.02;
static const double _COSX_TIGHT_P_RATIO = 4.0;
static const double _COSX_CHOL_DIAG_TOL = 1e-15;
static inline int thr_idx(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
static const int _COSX_CART[5][15][3] = {
    { { 0, 0, 0 } },
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 2, 0, 0 }, { 1, 1, 0 }, { 1, 0, 1 }, { 0, 2, 0 }, { 0, 1, 1 }, { 0, 0, 2 } },
    { { 3, 0, 0 }, { 2, 1, 0 }, { 2, 0, 1 }, { 1, 2, 0 }, { 1, 1, 1 },
      { 1, 0, 2 }, { 0, 3, 0 }, { 0, 2, 1 }, { 0, 1, 2 }, { 0, 0, 3 } },
    { { 4, 0, 0 }, { 3, 1, 0 }, { 3, 0, 1 }, { 2, 2, 0 }, { 2, 1, 1 },
      { 2, 0, 2 }, { 1, 3, 0 }, { 1, 2, 1 }, { 1, 1, 2 }, { 1, 0, 3 },
      { 0, 4, 0 }, { 0, 3, 1 }, { 0, 2, 2 }, { 0, 1, 3 }, { 0, 0, 4 } },
};

typedef struct {
    double p, inv_p, Px, Py, Pz, PAx, PAy, PAz, fac, f0c, pbound, pbound_a;
} cosx_prim_t;

typedef struct {
    int32_t sh_a, sh_b, atom_a, atom_b, la, lb, nsa, nsb, nca, ncb;
    int64_t ao_a, ao_b;
    double Px, Py, Pz, ABx, ABy, ABz, rcut2, bound;
    double qmax, dmax, m2max, r_far, m3max, m4max;
    double max_dp, max_sip20;
    double r_far_m, max_dp_m, dmax_m, m2max_m, m3max_m, m4max_m;
    double Px_t, Py_t, Pz_t, r_far_t, max_dp_t, max_sip20_t;
    double dmax_t, m2max_t, m3max_t, m4max_t;
    int32_t nprim, ntight;
    uint8_t mp_ord_max, mp_exact, mp3_exact, has_mp_m, mp_t_exact, mp3_t_exact;
    cosx_prim_t *prims;
    double *mp; /* (1|4|10|20) * nsa * nsb: q(1), d(3), q2(6), q3(10) around Px */
    double *mp_m; /* 20 * nsa * nsb: q(1), d(3), q2(6), q3(10) around atom-pair midpoint */
    double *mp_t; /* 20 * nsa * nsb: tight-primitive multipoles around (Px_t, Py_t, Pz_t) */
} cosx_pair_t;

typedef struct {
    int32_t atom_a, atom_b;
    int64_t p0, p1;
    double mx, my, mz;
    double max_bound, max_qmax, max_dmax, max_m2max, max_m3max, max_m4max, max_dp_m;
    int32_t all_low_l;
} cosx_apair_t;

typedef struct {
    int64_t npair;
    int64_t nap;
    cosx_pair_t *pairs;
    cosx_apair_t *apairs;
    cosx_prim_t *prims_slab;
    double *mp_slab;
    double *mp_m_slab;
    double *mp_t_slab;
    int32_t *atom_ap_off;
    int32_t *atom_ap_idx;
    double *atom_max_bnd;
    int natm;
    double *sh_max_bnd;
    double *sh_max_q;
    double *sh_max_d;
    double *sh_max_m2;
    double *sh_max_m3;
    double *sh_max_m4;
    double *sh_max_dp;
    double *sh_max_rfar;
    uint8_t *sh_all_mp;
    gdft_xcbas xcbas;
    int has_xcbas;
} cosx_table_t;

static const double _INV_2M1[9] = {
    1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0, 1.0 / 13.0, 1.0 / 15.0, 1.0 / 17.0
};

/* Dual-arch SIMD 53-bit reciprocal square root over n <= COSX_BLK_NP elements. */
static inline void cosx_inv_sqrt_blk(int64_t n, const double *restrict r2, double *restrict out) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    for (; g + 4 <= n; g += 4) {
        const float64x2_t x0 = vld1q_f64(r2 + g);
        const float64x2_t x1 = vld1q_f64(r2 + g + 2);
        float64x2_t y0 = vrsqrteq_f64(x0);
        float64x2_t y1 = vrsqrteq_f64(x1);
        y0 = vmulq_f64(y0, vrsqrtsq_f64(vmulq_f64(x0, y0), y0));
        y1 = vmulq_f64(y1, vrsqrtsq_f64(vmulq_f64(x1, y1), y1));
        y0 = vmulq_f64(y0, vrsqrtsq_f64(vmulq_f64(x0, y0), y0));
        y1 = vmulq_f64(y1, vrsqrtsq_f64(vmulq_f64(x1, y1), y1));
        y0 = vmulq_f64(y0, vrsqrtsq_f64(vmulq_f64(x0, y0), y0));
        y1 = vmulq_f64(y1, vrsqrtsq_f64(vmulq_f64(x1, y1), y1));
        vst1q_f64(out + g, y0);
        vst1q_f64(out + g + 2, y1);
    }
    for (; g + 2 <= n; g += 2) {
        const float64x2_t x = vld1q_f64(r2 + g);
        float64x2_t y = vrsqrteq_f64(x);
        y = vmulq_f64(y, vrsqrtsq_f64(vmulq_f64(x, y), y));
        y = vmulq_f64(y, vrsqrtsq_f64(vmulq_f64(x, y), y));
        y = vmulq_f64(y, vrsqrtsq_f64(vmulq_f64(x, y), y));
        vst1q_f64(out + g, y);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d one = _mm256_set1_pd(1.0);
    for (; g + 4 <= n; g += 4) {
        const __m256d x = _mm256_loadu_pd(r2 + g);
        _mm256_storeu_pd(out + g, _mm256_div_pd(one, _mm256_sqrt_pd(x)));
    }
#endif
    for (; g < n; g++)
        out[g] = 1.0 / sqrt(r2[g]);
}


#if defined(__ARM_NEON) && defined(__aarch64__)
static inline float64x2_t vexp_neg_f64x2(float64x2_t t) {
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0.69314718036912381649);
    const float64x2_t ln2_lo = vdupq_n_f64(1.90821492927058770002e-10);
    const float64x2_t kf = vrndnq_f64(vmulq_f64(t, inv_ln2));
    const float64x2_t r = vfmaq_f64(vfmsq_f64(vnegq_f64(t), kf, vnegq_f64(ln2_hi)), kf, ln2_lo);
    float64x2_t p = vdupq_n_f64(1.0 / 3628800.0);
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
    const int64x2_t ki = vsubq_s64(vdupq_n_s64(1023), vcvtq_s64_f64(kf));
    const float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(ki, 52));
    return vmulq_f64(p, scale);
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256d vexp_neg_f64x4(__m256d t) {
    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(0.69314718036912381649);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
    const __m256d kf = _mm256_round_pd(_mm256_mul_pd(t, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_fmadd_pd(kf, ln2_lo, _mm256_fmsub_pd(kf, ln2_hi, t));
    __m256d p = _mm256_set1_pd(1.0 / 3628800.0);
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
    const __m128i ki32 = _mm256_cvtpd_epi32(kf);
    const __m256i ki64 = _mm256_sub_epi64(_mm256_set1_epi64x(1023), _mm256_cvtepi32_epi64(ki32));
    const __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(ki64, 52));
    return _mm256_mul_pd(p, scale);
}
#endif

/* Vectorized batch Boys F_0..F_mmax for T[0..vl-1] (0 <= T < 40); outputs F_out[m][k] scaled by qpow[m]. */
static inline void boys_blk_lt40(int mmax, int vl, const double *restrict Tv, const double *restrict qpow,
    double F_out[][COSX_OS_VLEN]) {
    int k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t k5 = vdupq_n_f64(1.0 / 120.0);
    const float64x2_t k4 = vdupq_n_f64(1.0 / 24.0), k3 = vdupq_n_f64(1.0 / 6.0), k2 = vdupq_n_f64(0.5);
    const float64x2_t qmmax = vdupq_n_f64(qpow[mmax]);
    for (; k + 3 < vl; k += 4) {
        const double t0 = Tv[k], t1 = Tv[k + 1], t2 = Tv[k + 2], t3 = Tv[k + 3];
        const int i0 = (int)(t0 * (double)_BOYS_INV_DT), i1 = (int)(t1 * (double)_BOYS_INV_DT);
        const int i2 = (int)(t2 * (double)_BOYS_INV_DT), i3 = (int)(t3 * (double)_BOYS_INV_DT);
        const double *restrict r0 = _BOYS_TBL[i0] + mmax, *restrict r1 = _BOYS_TBL[i1] + mmax;
        const double *restrict r2 = _BOYS_TBL[i2] + mmax, *restrict r3 = _BOYS_TBL[i3] + mmax;
        const float64x2_t vn0 = { ((double)i0 + 0.5) * (double)_BOYS_DT - t0, ((double)i1 + 0.5) * (double)_BOYS_DT - t1 };
        const float64x2_t vn1 = { ((double)i2 + 0.5) * (double)_BOYS_DT - t2, ((double)i3 + 0.5) * (double)_BOYS_DT - t3 };
        const float64x2_t a0_45 = vld1q_f64(r0 + 4), a1_45 = vld1q_f64(r1 + 4);
        const float64x2_t b0_45 = vld1q_f64(r2 + 4), b1_45 = vld1q_f64(r3 + 4);
        float64x2_t fm0 = vfmaq_f64(vmulq_f64(vtrn1q_f64(a0_45, a1_45), k4), vmulq_f64(vtrn2q_f64(a0_45, a1_45), k5), vn0);
        float64x2_t fm1 = vfmaq_f64(vmulq_f64(vtrn1q_f64(b0_45, b1_45), k4), vmulq_f64(vtrn2q_f64(b0_45, b1_45), k5), vn1);
        const float64x2_t a0_23 = vld1q_f64(r0 + 2), a1_23 = vld1q_f64(r1 + 2);
        const float64x2_t b0_23 = vld1q_f64(r2 + 2), b1_23 = vld1q_f64(r3 + 2);
        fm0 = vfmaq_f64(vmulq_f64(vtrn2q_f64(a0_23, a1_23), k3), fm0, vn0);
        fm1 = vfmaq_f64(vmulq_f64(vtrn2q_f64(b0_23, b1_23), k3), fm1, vn1);
        fm0 = vfmaq_f64(vmulq_f64(vtrn1q_f64(a0_23, a1_23), k2), fm0, vn0);
        fm1 = vfmaq_f64(vmulq_f64(vtrn1q_f64(b0_23, b1_23), k2), fm1, vn1);
        const float64x2_t a0_01 = vld1q_f64(r0), a1_01 = vld1q_f64(r1);
        const float64x2_t b0_01 = vld1q_f64(r2), b1_01 = vld1q_f64(r3);
        fm0 = vfmaq_f64(vtrn2q_f64(a0_01, a1_01), fm0, vn0);
        fm1 = vfmaq_f64(vtrn2q_f64(b0_01, b1_01), fm1, vn1);
        fm0 = vfmaq_f64(vtrn1q_f64(a0_01, a1_01), fm0, vn0);
        fm1 = vfmaq_f64(vtrn1q_f64(b0_01, b1_01), fm1, vn1);
        vst1q_f64(F_out[mmax] + k, vmulq_f64(fm0, qmmax));
        vst1q_f64(F_out[mmax] + k + 2, vmulq_f64(fm1, qmmax));
        if (mmax == 1) {
            const float64x2_t q0 = vdupq_n_f64(qpow[0]);
            const float64x2_t z0 = { r0[-1], r1[-1] }, z1 = { r2[-1], r3[-1] };
            float64x2_t f0_0 = vfmaq_f64(vmulq_f64(vtrn2q_f64(a0_23, a1_23), k4), vmulq_f64(vtrn1q_f64(a0_45, a1_45), k5), vn0);
            float64x2_t f0_1 = vfmaq_f64(vmulq_f64(vtrn2q_f64(b0_23, b1_23), k4), vmulq_f64(vtrn1q_f64(b0_45, b1_45), k5), vn1);
            f0_0 = vfmaq_f64(vmulq_f64(vtrn1q_f64(a0_23, a1_23), k3), f0_0, vn0);
            f0_1 = vfmaq_f64(vmulq_f64(vtrn1q_f64(b0_23, b1_23), k3), f0_1, vn1);
            f0_0 = vfmaq_f64(vmulq_f64(vtrn2q_f64(a0_01, a1_01), k2), f0_0, vn0);
            f0_1 = vfmaq_f64(vmulq_f64(vtrn2q_f64(b0_01, b1_01), k2), f0_1, vn1);
            f0_0 = vfmaq_f64(vtrn1q_f64(a0_01, a1_01), f0_0, vn0);
            f0_1 = vfmaq_f64(vtrn1q_f64(b0_01, b1_01), f0_1, vn1);
            f0_0 = vfmaq_f64(z0, f0_0, vn0);
            f0_1 = vfmaq_f64(z1, f0_1, vn1);
            vst1q_f64(F_out[0] + k, vmulq_f64(f0_0, q0));
            vst1q_f64(F_out[0] + k + 2, vmulq_f64(f0_1, q0));
        } else if (mmax > 1) {
            const float64x2_t vt0 = vld1q_f64(Tv + k), vt1 = vld1q_f64(Tv + k + 2);
            const float64x2_t ex0 = vexp_neg_f64x2(vt0), ex1 = vexp_neg_f64x2(vt1);
            const float64x2_t twoT0 = vaddq_f64(vt0, vt0), twoT1 = vaddq_f64(vt1, vt1);
            for (int m = mmax - 1; m >= 0; m--) {
                const float64x2_t im = vdupq_n_f64(_INV_2M1[m]), qm = vdupq_n_f64(qpow[m]);
                fm0 = vmulq_f64(vfmaq_f64(ex0, twoT0, fm0), im);
                fm1 = vmulq_f64(vfmaq_f64(ex1, twoT1, fm1), im);
                vst1q_f64(F_out[m] + k, vmulq_f64(fm0, qm));
                vst1q_f64(F_out[m] + k + 2, vmulq_f64(fm1, qm));
            }
        }
    }
    for (; k + 1 < vl; k += 2) {
        const double t0 = Tv[k], t1 = Tv[k + 1];
        const int i0 = (int)(t0 * (double)_BOYS_INV_DT), i1 = (int)(t1 * (double)_BOYS_INV_DT);
        const double *restrict r0 = _BOYS_TBL[i0] + mmax;
        const double *restrict r1 = _BOYS_TBL[i1] + mmax;
        const float64x2_t vn = { ((double)i0 + 0.5) * (double)_BOYS_DT - t0, ((double)i1 + 0.5) * (double)_BOYS_DT - t1 };
        const float64x2_t a0_45 = vld1q_f64(r0 + 4), a1_45 = vld1q_f64(r1 + 4);
        const float64x2_t a0_23 = vld1q_f64(r0 + 2), a1_23 = vld1q_f64(r1 + 2);
        const float64x2_t a0_01 = vld1q_f64(r0), a1_01 = vld1q_f64(r1);
        const float64x2_t v3 = vtrn2q_f64(a0_23, a1_23), v2 = vtrn1q_f64(a0_23, a1_23);
        const float64x2_t v1 = vtrn2q_f64(a0_01, a1_01), v0 = vtrn1q_f64(a0_01, a1_01);
        float64x2_t fm = vfmaq_f64(vmulq_f64(vtrn1q_f64(a0_45, a1_45), k4), vmulq_f64(vtrn2q_f64(a0_45, a1_45), k5), vn);
        fm = vfmaq_f64(vmulq_f64(v3, k3), fm, vn);
        fm = vfmaq_f64(vmulq_f64(v2, k2), fm, vn);
        fm = vfmaq_f64(v1, fm, vn);
        fm = vfmaq_f64(v0, fm, vn);
        vst1q_f64(F_out[mmax] + k, vmulq_f64(fm, qmmax));
        if (mmax > 0) {
            const float64x2_t vt = vld1q_f64(Tv + k);
            const float64x2_t ex = vexp_neg_f64x2(vt);
            const float64x2_t twoT = vaddq_f64(vt, vt);
            for (int m = mmax - 1; m >= 0; m--) {
                fm = vmulq_f64(vfmaq_f64(ex, twoT, fm), vdupq_n_f64(_INV_2M1[m]));
                vst1q_f64(F_out[m] + k, vmulq_f64(fm, vdupq_n_f64(qpow[m])));
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d k5 = _mm256_set1_pd(1.0 / 120.0);
    const __m256d k4 = _mm256_set1_pd(1.0 / 24.0), k3 = _mm256_set1_pd(1.0 / 6.0), k2 = _mm256_set1_pd(0.5);
    for (; k + 3 < vl; k += 4) {
        const double t0 = Tv[k], t1 = Tv[k + 1], t2 = Tv[k + 2], t3 = Tv[k + 3];
        const int i0 = (int)(t0 * (double)_BOYS_INV_DT), i1 = (int)(t1 * (double)_BOYS_INV_DT);
        const int i2 = (int)(t2 * (double)_BOYS_INV_DT), i3 = (int)(t3 * (double)_BOYS_INV_DT);
        const double *restrict r0 = _BOYS_TBL[i0] + mmax, *restrict r1 = _BOYS_TBL[i1] + mmax;
        const double *restrict r2 = _BOYS_TBL[i2] + mmax, *restrict r3 = _BOYS_TBL[i3] + mmax;
        const __m256d vn = _mm256_set_pd(((double)i3 + 0.5) * (double)_BOYS_DT - t3,
            ((double)i2 + 0.5) * (double)_BOYS_DT - t2, ((double)i1 + 0.5) * (double)_BOYS_DT - t1,
            ((double)i0 + 0.5) * (double)_BOYS_DT - t0);
        const __m256d v4 = _mm256_set_pd(r3[4], r2[4], r1[4], r0[4]);
        const __m256d v3 = _mm256_set_pd(r3[3], r2[3], r1[3], r0[3]);
        const __m256d v2 = _mm256_set_pd(r3[2], r2[2], r1[2], r0[2]);
        const __m256d v1 = _mm256_set_pd(r3[1], r2[1], r1[1], r0[1]);
        const __m256d v0 = _mm256_set_pd(r3[0], r2[0], r1[0], r0[0]);
        __m256d fm = _mm256_fmadd_pd(_mm256_mul_pd(_mm256_set_pd(r3[5], r2[5], r1[5], r0[5]), k5), vn, _mm256_mul_pd(v4, k4));
        fm = _mm256_fmadd_pd(fm, vn, _mm256_mul_pd(v3, k3));
        fm = _mm256_fmadd_pd(fm, vn, _mm256_mul_pd(v2, k2));
        fm = _mm256_fmadd_pd(fm, vn, v1);
        fm = _mm256_fmadd_pd(fm, vn, v0);
        _mm256_storeu_pd(F_out[mmax] + k, _mm256_mul_pd(fm, _mm256_set1_pd(qpow[mmax])));
        if (mmax == 1) {
            __m256d f0 = _mm256_fmadd_pd(_mm256_mul_pd(v4, k5), vn, _mm256_mul_pd(v3, k4));
            f0 = _mm256_fmadd_pd(f0, vn, _mm256_mul_pd(v2, k3));
            f0 = _mm256_fmadd_pd(f0, vn, _mm256_mul_pd(v1, k2));
            f0 = _mm256_fmadd_pd(f0, vn, v0);
            f0 = _mm256_fmadd_pd(f0, vn, _mm256_set_pd(r3[-1], r2[-1], r1[-1], r0[-1]));
            _mm256_storeu_pd(F_out[0] + k, _mm256_mul_pd(f0, _mm256_set1_pd(qpow[0])));
        } else if (mmax > 1) {
            const __m256d vt = _mm256_loadu_pd(Tv + k);
            const __m256d ex = vexp_neg_f64x4(vt);
            const __m256d twoT = _mm256_add_pd(vt, vt);
            for (int m = mmax - 1; m >= 0; m--) {
                fm = _mm256_mul_pd(_mm256_fmadd_pd(twoT, fm, ex), _mm256_set1_pd(_INV_2M1[m]));
                _mm256_storeu_pd(F_out[m] + k, _mm256_mul_pd(fm, _mm256_set1_pd(qpow[m])));
            }
        }
    }
#endif
    for (; k < vl; k++) {
        const double t = Tv[k];
        const int idx = (int)(t * (double)_BOYS_INV_DT);
        const double vn = ((double)idx + 0.5) * (double)_BOYS_DT - t;
        const double *restrict row = _BOYS_TBL[idx] + mmax;
        double fm = row[5] * (1.0 / 120.0);
        fm = fm * vn + row[4] * (1.0 / 24.0);
        fm = fm * vn + row[3] * (1.0 / 6.0);
        fm = fm * vn + row[2] * 0.5;
        fm = fm * vn + row[1];
        fm = fm * vn + row[0];
        F_out[mmax][k] = fm * qpow[mmax];
        if (mmax == 1) {
            double f0 = row[4] * (1.0 / 120.0);
            f0 = f0 * vn + row[3] * (1.0 / 24.0);
            f0 = f0 * vn + row[2] * (1.0 / 6.0);
            f0 = f0 * vn + row[1] * 0.5;
            f0 = f0 * vn + row[0];
            f0 = f0 * vn + row[-1];
            F_out[0][k] = f0 * qpow[0];
        } else if (mmax > 1) {
            const double ex = exp(-Tv[k]), twoT = 2.0 * Tv[k];
            for (int m = mmax - 1; m >= 0; m--) {
                fm = (twoT * fm + ex) * _INV_2M1[m];
                F_out[m][k] = fm * qpow[m];
            }
        }
    }
}

/* 1D Gaussian moment int (x - A)^a (x - B)^b (x - P0)^k exp(-p (x - P)^2) dx for a,b<=2, k<=3 */
/* Evaluate Boys vector F_out[0..mmax][0..vl-1] without scalar erfc() on mixed T>=40 chunks. */
static inline void boys_blk_eval(int mmax, int vl, const double *restrict Tv, const double *restrict qpow,
    double tmax, double F_out[][COSX_OS_VLEN]) {
    if (tmax < _COSX_BOYS_ASYMP) {
        boys_blk_lt40(mmax, vl, Tv, qpow, F_out);
        return;
    }
    double tmin = Tv[0];
    for (int k = 1; k < vl; k++)
        if (Tv[k] < tmin) tmin = Tv[k];
    if (tmin >= _COSX_BOYS_ASYMP) {
        double irv[COSX_OS_VLEN];
        cosx_inv_sqrt_blk(vl, Tv, irv);
        const double q0 = qpow[0] * _COSX_HALF_SQRT_PI;
#pragma omp simd
        for (int k = 0; k < vl; k++)
            F_out[0][k] = q0 * irv[k];
        if (mmax >= 1) {
            double inv2t[COSX_OS_VLEN];
#pragma omp simd
            for (int k = 0; k < vl; k++)
                inv2t[k] = 0.5 * irv[k] * irv[k];
            for (int m = 1; m <= mmax; m++) {
                const double c = (double)(2 * m - 1) * (qpow[m] / qpow[m - 1]);
#pragma omp simd
                for (int k = 0; k < vl; k++)
                    F_out[m][k] = F_out[m - 1][k] * c * inv2t[k];
            }
        }
        return;
    }
    for (int k = 0; k < vl; k++) {
        const double t = Tv[k];
        if (t >= _COSX_BOYS_ASYMP) {
            const double ir = 1.0 / sqrt(t), inv2t = 0.5 * ir * ir;
            double fm = _COSX_HALF_SQRT_PI * ir;
            F_out[0][k] = qpow[0] * fm;
            for (int m = 1; m <= mmax; m++) {
                fm *= (double)(2 * m - 1) * inv2t;
                F_out[m][k] = qpow[m] * fm;
            }
        } else {
            const int idx = (int)(t * (double)_BOYS_INV_DT);
            const double vn = ((double)idx + 0.5) * (double)_BOYS_DT - t;
            const double *restrict row = _BOYS_TBL[idx] + mmax;
            double fm = row[6] * (1.0 / 720.0);
            fm = fm * vn + row[5] * (1.0 / 120.0);
            fm = fm * vn + row[4] * (1.0 / 24.0);
            fm = fm * vn + row[3] * (1.0 / 6.0);
            fm = fm * vn + row[2] * 0.5;
            fm = fm * vn + row[1];
            fm = fm * vn + row[0];
            F_out[mmax][k] = fm * qpow[mmax];
            if (mmax > 0) {
                const double ex = exp(-t), twoT = 2.0 * t;
                for (int m = mmax - 1; m >= 0; m--) {
                    fm = (twoT * fm + ex) * _INV_2M1[m];
                    F_out[m][k] = fm * qpow[m];
                }
            }
        }
    }
}

/* SIMD-vectorized PC = P - C and T = pq * |PC|^2 with branchless min/max. */
static inline void cosx_tv_minmax_blk(int vl, double px, double py, double pz, double pq,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double *restrict PCx, double *restrict PCy, double *restrict PCz,
    double *restrict Tv, double *out_tmin, double *out_tmax) {
    double tmin = 1e30, tmax = 0.0;
    int k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz), vpq = vdupq_n_f64(pq);
    float64x2_t vmin0 = vdupq_n_f64(1e30), vmax0 = vdupq_n_f64(0.0);
    float64x2_t vmin1 = vmin0, vmax1 = vmax0;
    for (; k + 4 <= vl; k += 4) {
        const float64x2_t dx0 = vsubq_f64(vpx, vld1q_f64(Cx + k)), dx1 = vsubq_f64(vpx, vld1q_f64(Cx + k + 2));
        const float64x2_t dy0 = vsubq_f64(vpy, vld1q_f64(Cy + k)), dy1 = vsubq_f64(vpy, vld1q_f64(Cy + k + 2));
        const float64x2_t dz0 = vsubq_f64(vpz, vld1q_f64(Cz + k)), dz1 = vsubq_f64(vpz, vld1q_f64(Cz + k + 2));
        vst1q_f64(PCx + k, dx0); vst1q_f64(PCx + k + 2, dx1);
        vst1q_f64(PCy + k, dy0); vst1q_f64(PCy + k + 2, dy1);
        vst1q_f64(PCz + k, dz0); vst1q_f64(PCz + k + 2, dz1);
        const float64x2_t r20 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx0, dx0), dy0, dy0), dz0, dz0);
        const float64x2_t r21 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx1, dx1), dy1, dy1), dz1, dz1);
        const float64x2_t tv0 = vmulq_f64(vpq, r20), tv1 = vmulq_f64(vpq, r21);
        vst1q_f64(Tv + k, tv0); vst1q_f64(Tv + k + 2, tv1);
        vmin0 = vminq_f64(vmin0, tv0); vmax0 = vmaxq_f64(vmax0, tv0);
        vmin1 = vminq_f64(vmin1, tv1); vmax1 = vmaxq_f64(vmax1, tv1);
    }
    tmin = vminvq_f64(vminq_f64(vmin0, vmin1));
    tmax = vmaxvq_f64(vmaxq_f64(vmax0, vmax1));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz), vpq = _mm256_set1_pd(pq);
    __m256d vmin = _mm256_set1_pd(1e30), vmax = _mm256_setzero_pd();
    for (; k + 4 <= vl; k += 4) {
        const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(Cx + k));
        const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(Cy + k));
        const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(Cz + k));
        _mm256_storeu_pd(PCx + k, dx); _mm256_storeu_pd(PCy + k, dy); _mm256_storeu_pd(PCz + k, dz);
        const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
        const __m256d tv = _mm256_mul_pd(vpq, r2);
        _mm256_storeu_pd(Tv + k, tv);
        vmin = _mm256_min_pd(vmin, tv);
        vmax = _mm256_max_pd(vmax, tv);
    }
    double mn[4], mx[4];
    _mm256_storeu_pd(mn, vmin); _mm256_storeu_pd(mx, vmax);
    for (int i = 0; i < 4; i++) {
        if (mn[i] < tmin) tmin = mn[i];
        if (mx[i] > tmax) tmax = mx[i];
    }
#endif
    for (; k < vl; k++) {
        const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
        PCx[k] = dx; PCy[k] = dy; PCz[k] = dz;
        const double tv = pq * (dx * dx + dy * dy + dz * dz);
        Tv[k] = tv;
        if (tv < tmin) tmin = tv;
        if (tv > tmax) tmax = tv;
    }
    *out_tmin = tmin;
    *out_tmax = tmax;
}

static inline void cosx_tv_minmax_only(int vl, double px, double py, double pz, double pq,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double *restrict Tv, double *out_tmin, double *out_tmax) {
    double tmin = 1e30, tmax = 0.0;
    int k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t vpx = vdupq_n_f64(px), vpy = vdupq_n_f64(py), vpz = vdupq_n_f64(pz), vpq = vdupq_n_f64(pq);
    float64x2_t vmin0 = vdupq_n_f64(1e30), vmax0 = vdupq_n_f64(0.0);
    float64x2_t vmin1 = vmin0, vmax1 = vmax0;
    for (; k + 4 <= vl; k += 4) {
        const float64x2_t dx0 = vsubq_f64(vpx, vld1q_f64(Cx + k)), dx1 = vsubq_f64(vpx, vld1q_f64(Cx + k + 2));
        const float64x2_t dy0 = vsubq_f64(vpy, vld1q_f64(Cy + k)), dy1 = vsubq_f64(vpy, vld1q_f64(Cy + k + 2));
        const float64x2_t dz0 = vsubq_f64(vpz, vld1q_f64(Cz + k)), dz1 = vsubq_f64(vpz, vld1q_f64(Cz + k + 2));
        const float64x2_t r20 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx0, dx0), dy0, dy0), dz0, dz0);
        const float64x2_t r21 = vfmaq_f64(vfmaq_f64(vmulq_f64(dx1, dx1), dy1, dy1), dz1, dz1);
        const float64x2_t tv0 = vmulq_f64(vpq, r20), tv1 = vmulq_f64(vpq, r21);
        vst1q_f64(Tv + k, tv0); vst1q_f64(Tv + k + 2, tv1);
        vmin0 = vminq_f64(vmin0, tv0); vmax0 = vmaxq_f64(vmax0, tv0);
        vmin1 = vminq_f64(vmin1, tv1); vmax1 = vmaxq_f64(vmax1, tv1);
    }
    tmin = vminvq_f64(vminq_f64(vmin0, vmin1));
    tmax = vmaxvq_f64(vmaxq_f64(vmax0, vmax1));
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d vpx = _mm256_set1_pd(px), vpy = _mm256_set1_pd(py), vpz = _mm256_set1_pd(pz), vpq = _mm256_set1_pd(pq);
    __m256d vmin = _mm256_set1_pd(1e30), vmax = _mm256_setzero_pd();
    for (; k + 4 <= vl; k += 4) {
        const __m256d dx = _mm256_sub_pd(vpx, _mm256_loadu_pd(Cx + k));
        const __m256d dy = _mm256_sub_pd(vpy, _mm256_loadu_pd(Cy + k));
        const __m256d dz = _mm256_sub_pd(vpz, _mm256_loadu_pd(Cz + k));
        const __m256d r2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
        const __m256d tv = _mm256_mul_pd(vpq, r2);
        _mm256_storeu_pd(Tv + k, tv);
        vmin = _mm256_min_pd(vmin, tv);
        vmax = _mm256_max_pd(vmax, tv);
    }
    double mn[4], mx[4];
    _mm256_storeu_pd(mn, vmin); _mm256_storeu_pd(mx, vmax);
    for (int i = 0; i < 4; i++) {
        if (mn[i] < tmin) tmin = mn[i];
        if (mx[i] > tmax) tmax = mx[i];
    }
#endif
    for (; k < vl; k++) {
        const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
        const double tv = pq * (dx * dx + dy * dy + dz * dz);
        Tv[k] = tv;
        if (tv < tmin) tmin = tv;
        if (tv > tmax) tmax = tv;
    }
    *out_tmin = tmin;
    *out_tmax = tmax;
}

static inline void cosx_binom_1d(int l, double d, double *restrict p) {
    if (l == 0) {
        p[0] = 1.0;
    } else if (l == 1) {
        p[0] = d; p[1] = 1.0;
    } else if (l == 2) {
        p[0] = d * d; p[1] = 2.0 * d; p[2] = 1.0;
    } else if (l == 3) {
        const double d2 = d * d;
        p[0] = d2 * d; p[1] = 3.0 * d2; p[2] = 3.0 * d; p[3] = 1.0;
    } else {
        const double d2 = d * d;
        p[0] = d2 * d2; p[1] = 4.0 * d2 * d; p[2] = 6.0 * d2; p[3] = 4.0 * d; p[4] = 1.0;
    }
}

static void moment_1d(int a, int b, double p, double P, double A, double B, double P0, double *restrict out_k) {
    const double PA = P - A, PB = P - B, PP0 = P - P0;
    double ab[9] = { 0 };
    double pa[5] = { 0 }, pb[5] = { 0 };
    cosx_binom_1d(a, PA, pa);
    cosx_binom_1d(b, PB, pb);
    for (int i = 0; i <= a; i++)
        for (int j = 0; j <= b; j++)
            ab[i + j] += pa[i] * pb[j];
    const double s = sqrt((double)_COSX_PI / p), i2p = 0.5 / p;
    const double i2p2 = i2p * i2p, i2p3 = i2p2 * i2p, i2p4 = i2p2 * i2p2, i2p5 = i2p4 * i2p;
    const double g[12] = { s, 0.0, s * i2p, 0.0, s * 3.0 * i2p2, 0.0, s * 15.0 * i2p3, 0.0,
        s * 105.0 * i2p4, 0.0, s * 945.0 * i2p5, 0.0 };
    const double pp2 = PP0 * PP0, pp3 = pp2 * PP0;
    double m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
    for (int d = 0; d <= a + b; d++) {
        m0 += ab[d] * g[d];
        m1 += ab[d] * (g[d + 1] + PP0 * g[d]);
        m2 += ab[d] * (g[d + 2] + 2.0 * PP0 * g[d + 1] + pp2 * g[d]);
        m3 += ab[d] * (g[d + 3] + 3.0 * PP0 * g[d + 2] + 3.0 * pp2 * g[d + 1] + pp3 * g[d]);
    }
    out_k[0] = m0;
    out_k[1] = m1;
    out_k[2] = m2;
    out_k[3] = m3;
}

_Static_assert(GDFT_CACHE_LINE == 64 && GDFT_FLINE == 8, "cache-line alignment ABI");

static inline void c2s_apply_1d(int l, const double *restrict in, double *restrict out, int stride) {
    if (l == 0) {
        out[0] = (double)_C2S_0[0][0] * in[0];
        return;
    }
    if (l == 1) {
        out[0] = (double)_C2S_1[0][0] * in[0];
        out[stride] = (double)_C2S_1[1][1] * in[1];
        out[2 * stride] = (double)_C2S_1[2][2] * in[2];
        return;
    }
    if (l == 2) {
        for (int s = 0; s < 5; s++) {
            double v = 0.0;
            for (int c = 0; c < 6; c++)
                v += (double)_C2S_2[c][s] * in[c];
            out[s * stride] = v;
        }
        return;
    }
    if (l == 3) {
        for (int s = 0; s < 7; s++) {
            double v = 0.0;
            for (int c = 0; c < 10; c++)
                v += (double)_C2S_3[c][s] * in[c];
            out[s * stride] = v;
        }
        return;
    }
    for (int s = 0; s < 9; s++) {
        double v = 0.0;
        for (int c = 0; c < 15; c++)
            v += (double)_C2S_4[c][s] * in[c];
        out[s * stride] = v;
    }
}

static void c2s_2d(int la, int lb, const double *restrict cart, double *restrict sph) {
    const int nca = (la + 1) * (la + 2) / 2, ncb = (lb + 1) * (lb + 2) / 2;
    const int nsb = 2 * lb + 1;
    double tmp[15 * 9];
    GDFT_ANALYZER_ZERO(tmp, sizeof(tmp));
    for (int ia = 0; ia < nca; ia++)
        c2s_apply_1d(lb, cart + ia * ncb, tmp + ia * nsb, 1);
    for (int jb = 0; jb < nsb; jb++) {
        double col[15];
        GDFT_ANALYZER_ZERO(col, sizeof(col));
        for (int ia = 0; ia < nca; ia++)
            col[ia] = tmp[ia * nsb + jb];
        c2s_apply_1d(la, col, sph + jb, nsb);
    }
}

/* SIMD-batched c2s_2d across ng <= COSX_BLK_NP points for la, lb <= 2. */
static void c2s_2d_blk(int la, int lb, int ng, const double cart[][COSX_BLK_NP], double sph[][COSX_BLK_NP]) {
    const int nca = (la + 1) * (la + 2) / 2;
    const int nsb = 2 * lb + 1;
    if (la <= 1 && lb <= 1) {
        const double ca = (la == 0) ? (double)_C2S_0[0][0] : (double)_C2S_1[0][0];
        const double cb = (lb == 0) ? (double)_C2S_0[0][0] : (double)_C2S_1[0][0];
        const double c = ca * cb;
        const int ntot = nca * nsb;
        for (int idx = 0; idx < ntot; idx++) {
#pragma omp simd
            for (int k = 0; k < ng; k++)
                sph[idx][k] = c * cart[idx][k];
        }
        return;
    }
    if (la <= 1 && lb == 2) {
        const double ca = (la == 0) ? (double)_C2S_0[0][0] : (double)_C2S_1[0][0];
        for (int ia = 0; ia < nca; ia++) {
            for (int s = 0; s < 5; s++) {
                const double c0 = ca * (double)_C2S_2[0][s], c1 = ca * (double)_C2S_2[1][s], c2 = ca * (double)_C2S_2[2][s];
                const double c3 = ca * (double)_C2S_2[3][s], c4 = ca * (double)_C2S_2[4][s], c5 = ca * (double)_C2S_2[5][s];
#pragma omp simd
                for (int k = 0; k < ng; k++)
                    sph[ia * 5 + s][k] = c0 * cart[ia * 6 + 0][k] + c1 * cart[ia * 6 + 1][k] + c2 * cart[ia * 6 + 2][k]
                        + c3 * cart[ia * 6 + 3][k] + c4 * cart[ia * 6 + 4][k] + c5 * cart[ia * 6 + 5][k];
            }
        }
        return;
    }
    if (la == 2 && lb <= 1) {
        const double cb = (lb == 0) ? (double)_C2S_0[0][0] : (double)_C2S_1[0][0];
        for (int jb = 0; jb < nsb; jb++) {
            for (int s = 0; s < 5; s++) {
                const double c0 = cb * (double)_C2S_2[0][s], c1 = cb * (double)_C2S_2[1][s], c2 = cb * (double)_C2S_2[2][s];
                const double c3 = cb * (double)_C2S_2[3][s], c4 = cb * (double)_C2S_2[4][s], c5 = cb * (double)_C2S_2[5][s];
#pragma omp simd
                for (int k = 0; k < ng; k++)
                    sph[s * nsb + jb][k] = c0 * cart[0 * nsb + jb][k] + c1 * cart[1 * nsb + jb][k] + c2 * cart[2 * nsb + jb][k]
                        + c3 * cart[3 * nsb + jb][k] + c4 * cart[4 * nsb + jb][k] + c5 * cart[5 * nsb + jb][k];
            }
        }
        return;
    }
    double tmp[6 * 5][COSX_BLK_NP];
    GDFT_ANALYZER_ZERO(tmp, sizeof(tmp));
    for (int ia = 0; ia < nca; ia++) {
        if (lb == 0) {
            const double c = (double)_C2S_0[0][0];
#pragma omp simd
            for (int k = 0; k < ng; k++)
                tmp[ia * nsb][k] = c * cart[ia][k];
        } else if (lb == 1) {
            const double c0 = (double)_C2S_1[0][0], c1 = (double)_C2S_1[1][1], c2 = (double)_C2S_1[2][2];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                tmp[ia * nsb + 0][k] = c0 * cart[ia * 3 + 0][k];
                tmp[ia * nsb + 1][k] = c1 * cart[ia * 3 + 1][k];
                tmp[ia * nsb + 2][k] = c2 * cart[ia * 3 + 2][k];
            }
        } else {
            for (int s = 0; s < 5; s++) {
                const double c0 = (double)_C2S_2[0][s], c1 = (double)_C2S_2[1][s], c2 = (double)_C2S_2[2][s];
                const double c3 = (double)_C2S_2[3][s], c4 = (double)_C2S_2[4][s], c5 = (double)_C2S_2[5][s];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    tmp[ia * nsb + s][k] = c0 * cart[ia * 6 + 0][k] + c1 * cart[ia * 6 + 1][k] + c2 * cart[ia * 6 + 2][k]
                        + c3 * cart[ia * 6 + 3][k] + c4 * cart[ia * 6 + 4][k] + c5 * cart[ia * 6 + 5][k];
                }
            }
        }
    }
    for (int jb = 0; jb < nsb; jb++) {
        if (la == 0) {
            const double c = (double)_C2S_0[0][0];
#pragma omp simd
            for (int k = 0; k < ng; k++)
                sph[jb][k] = c * tmp[jb][k];
        } else if (la == 1) {
            const double c0 = (double)_C2S_1[0][0], c1 = (double)_C2S_1[1][1], c2 = (double)_C2S_1[2][2];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                sph[0 * nsb + jb][k] = c0 * tmp[0 * nsb + jb][k];
                sph[1 * nsb + jb][k] = c1 * tmp[1 * nsb + jb][k];
                sph[2 * nsb + jb][k] = c2 * tmp[2 * nsb + jb][k];
            }
        } else {
            for (int s = 0; s < 5; s++) {
                const double c0 = (double)_C2S_2[0][s], c1 = (double)_C2S_2[1][s], c2 = (double)_C2S_2[2][s];
                const double c3 = (double)_C2S_2[3][s], c4 = (double)_C2S_2[4][s], c5 = (double)_C2S_2[5][s];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    sph[s * nsb + jb][k] = c0 * tmp[0 * nsb + jb][k] + c1 * tmp[1 * nsb + jb][k] + c2 * tmp[2 * nsb + jb][k]
                        + c3 * tmp[3 * nsb + jb][k] + c4 * tmp[4 * nsb + jb][k] + c5 * tmp[5 * nsb + jb][k];
                }
            }
        }
    }
}

/* Compact SIMD-batched c2s for high-L (la <= 4, lb <= 4) across ng <= COSX_BLK_NP points. */
static void c2s_2d_blk_hi(int la, int lb, int swap_ab, int ng,
    const double cart[][COSX_BLK_NP], double sph[][COSX_BLK_NP]) {
    static const double *const c2s_tbl[5] = {
        &_C2S_0[0][0], &_C2S_1[0][0], &_C2S_2[0][0], &_C2S_3[0][0], &_C2S_4[0][0]
    };
    const int nca = (la + 1) * (la + 2) / 2, ncb = (lb + 1) * (lb + 2) / 2;
    const int nsa = 2 * la + 1, nsb = 2 * lb + 1;
    const double *restrict ca = c2s_tbl[la], *restrict cb = c2s_tbl[lb];
    double tmp[15 * 9][COSX_BLK_NP];
    for (int ia = 0; ia < nca; ia++) {
        for (int sb = 0; sb < nsb; sb++) {
            double *restrict dst = tmp[ia * nsb + sb];
            memset(dst, 0, (size_t)ng * sizeof(double));
            for (int jb = 0; jb < ncb; jb++) {
                const double c = cb[jb * nsb + sb];
                if (c == 0.0) continue;
                const double *restrict src = cart[ia * ncb + jb];
#pragma omp simd
                for (int k = 0; k < ng; k++)
                    dst[k] += c * src[k];
            }
        }
    }
    for (int sa = 0; sa < nsa; sa++) {
        for (int sb = 0; sb < nsb; sb++) {
            double *restrict out = swap_ab ? sph[sb * nsa + sa] : sph[sa * nsb + sb];
            memset(out, 0, (size_t)ng * sizeof(double));
            for (int ia = 0; ia < nca; ia++) {
                const double c = ca[ia * nsa + sa];
                if (c == 0.0) continue;
                const double *restrict src = tmp[ia * nsb + sb];
#pragma omp simd
                for (int k = 0; k < ng; k++)
                    out[k] += c * src[k];
            }
        }
    }
}

/* SIMD-batched VRR across ng points (chunked by COSX_HI_VLEN) for la >= lb, mmax = 5..8. */
static void eval_rinv_os_hi_vrr(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int mmax, int n_os,
    const int idx3[9][9][9], int swap_ab, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double acc[][COSX_BLK_NP]) {
    double V_buf[9 * 165 * COSX_HI_VLEN];
    const int v_stride = n_os * COSX_HI_VLEN;
    const int same_atm = (pr->atom_a == pr->atom_b);
    if (t_asym < 32.0) t_asym = 32.0;
    double dmin_sa = -1.0;
    if (same_atm && w2 == 0.0) {
        const double bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
        dmin_sa = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
    }
    const double sabx = swap_ab ? pr->ABx : 0.0;
    const double saby = swap_ab ? pr->ABy : 0.0;
    const double sabz = swap_ab ? pr->ABz : 0.0;
    for (int ip = ip0; ip < ip1; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        if (eff_tol > 0.0 && xab * pm->pbound < _COSX_PRIM_SCREEN_FAC * eff_tol)
            continue;
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const double pax = pm->PAx + sabx, pay = pm->PAy + saby, paz = pm->PAz + sabz;
        const double inv2p = 0.5 * pm->inv_p;
        int is_asym = 0;
        if (w2 == 0.0) {
            double dmin = dmin_sa;
            if (!same_atm) {
                const double bdx = bx - px, bdy = by - py, bdz = bz - pz;
                dmin = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
            }
            if (dmin > 0.0 && p * dmin * dmin >= t_asym) {
                if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * dmin)
                    continue;
                is_asym = 1;
            }
        }
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
        const double pq = p * q;
        double qpow[9];
        qpow[0] = fac * sq;
        for (int m = 1; m <= mmax; m++)
            qpow[m] = qpow[m - 1] * q;
        for (int k0 = 0; k0 < ng; k0 += COSX_HI_VLEN) {
            const int vl = ng - k0 < COSX_HI_VLEN ? ng - k0 : COSX_HI_VLEN;
            double PCx[COSX_HI_VLEN], PCy[COSX_HI_VLEN], PCz[COSX_HI_VLEN];
            if (is_asym) {
                double r2v[COSX_HI_VLEN], irv[COSX_HI_VLEN];
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double dx = px - Cx[k0 + k], dy = py - Cy[k0 + k], dz = pz - Cz[k0 + k];
                    PCx[k] = dx; PCy[k] = dy; PCz[k] = dz;
                    r2v[k] = dx * dx + dy * dy + dz * dz;
                }
                cosx_inv_sqrt_blk(vl, r2v, irv);
                const double f0c = pm->f0c;
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double ir = irv[k], inv2t = inv2p * (ir * ir);
                    double fm = f0c * ir;
                    V_buf[k] = fm;
                    for (int m = 1; m <= mmax; m++) {
                        fm *= (double)(2 * m - 1) * inv2t;
                        V_buf[m * v_stride + k] = fm;
                    }
                }
            } else {
                double Tv[COSX_HI_VLEN], Fv[9][COSX_OS_VLEN];
                double tmin, tmax;
                cosx_tv_minmax_blk(vl, px, py, pz, pq, Cx + k0, Cy + k0, Cz + k0, PCx, PCy, PCz, Tv, &tmin, &tmax);
                if (w2 == 0.0 && tmin >= t_asym) {
                    double irv[COSX_HI_VLEN];
                    cosx_inv_sqrt_blk(vl, Tv, irv);
                    const double fc0 = fac * _COSX_HALF_SQRT_PI;
#pragma omp simd
                    for (int k = 0; k < vl; k++) {
                        const double ir = irv[k], inv2t = 0.5 * (ir * ir);
                        double fm = fc0 * ir;
                        V_buf[k] = fm;
                        for (int m = 1; m <= mmax; m++) {
                            fm *= (double)(2 * m - 1) * inv2t;
                            V_buf[m * v_stride + k] = fm;
                        }
                    }
                } else {
                    boys_blk_eval(mmax, vl, Tv, qpow, tmax, Fv);
                    for (int m = 0; m <= mmax; m++)
                        memcpy(V_buf + m * v_stride, Fv[m], (size_t)vl * sizeof(double));
                }
            }
            for (int L = 1; L <= mmax; L++) {
                const int mlim = mmax - L;
                for (int ax = L; ax >= 0; ax--) {
                    for (int ay = L - ax; ay >= 0; ay--) {
                        const int az = L - ax - ay;
                        const int dst = idx3[ax][ay][az];
                        int s1, s2 = 0;
                        double pa_c, c2 = 0.0;
                        const double *restrict pc_c;
                        if (ax > 0) {
                            s1 = idx3[ax - 1][ay][az];
                            pa_c = pax; pc_c = PCx;
                            if (ax > 1) { s2 = idx3[ax - 2][ay][az]; c2 = (double)(ax - 1) * inv2p; }
                        } else if (ay > 0) {
                            s1 = idx3[0][ay - 1][az];
                            pa_c = pay; pc_c = PCy;
                            if (ay > 1) { s2 = idx3[0][ay - 2][az]; c2 = (double)(ay - 1) * inv2p; }
                        } else {
                            s1 = idx3[0][0][az - 1];
                            pa_c = paz; pc_c = PCz;
                            if (az > 1) { s2 = idx3[0][0][az - 2]; c2 = (double)(az - 1) * inv2p; }
                        }
                        if (c2 != 0.0) {
                            for (int m = 0; m <= mlim; m++) {
                                double *restrict vd = V_buf + m * v_stride + dst * COSX_HI_VLEN;
                                const double *restrict v10 = V_buf + m * v_stride + s1 * COSX_HI_VLEN;
                                const double *restrict v11 = V_buf + (m + 1) * v_stride + s1 * COSX_HI_VLEN;
                                const double *restrict v20 = V_buf + m * v_stride + s2 * COSX_HI_VLEN;
                                const double *restrict v21 = V_buf + (m + 1) * v_stride + s2 * COSX_HI_VLEN;
#pragma omp simd
                                for (int k = 0; k < vl; k++)
                                    vd[k] = pa_c * v10[k] - pc_c[k] * v11[k] + c2 * (v20[k] - v21[k]);
                            }
                        } else {
                            for (int m = 0; m <= mlim; m++) {
                                double *restrict vd = V_buf + m * v_stride + dst * COSX_HI_VLEN;
                                const double *restrict v10 = V_buf + m * v_stride + s1 * COSX_HI_VLEN;
                                const double *restrict v11 = V_buf + (m + 1) * v_stride + s1 * COSX_HI_VLEN;
#pragma omp simd
                                for (int k = 0; k < vl; k++)
                                    vd[k] = pa_c * v10[k] - pc_c[k] * v11[k];
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < n_os; i++) {
                double *restrict ad = acc[i] + k0;
                const double *restrict vs = V_buf + i * COSX_HI_VLEN;
#pragma omp simd
                for (int k = 0; k < vl; k++)
                    ad[k] += vs[k];
            }
        }
    }
}

/* Compact HRR for la >= lb (lb = 0..4), avoiding large stack tables for lb <= 2. */
static void eval_rinv_os_hi_hrr_blk(int la, int lb, int swap_ab, int ng,
    double abx, double aby, double abz, const int idx3[9][9][9],
    const double acc[][COSX_BLK_NP], double sph_out[][COSX_BLK_NP]) {
    const int nca = (la + 1) * (la + 2) / 2, ncb = (lb + 1) * (lb + 2) / 2;
    const int mmax = la + lb;
    const int a_off = (la == 0) ? 0 : (la * (la + 1) * (la + 2) / 6);
    double cart[15 * 15][COSX_BLK_NP];
    if (lb == 0) {
        for (int ia = 0; ia < nca; ia++)
            memcpy(cart[ia], acc[a_off + ia], (size_t)ng * sizeof(double));
    } else if (lb == 1) {
        for (int ia = 0; ia < nca; ia++) {
            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
            const double *restrict v0 = acc[idx3[ax][ay][az]];
            const double *restrict vx = acc[idx3[ax + 1][ay][az]];
            const double *restrict vy = acc[idx3[ax][ay + 1][az]];
            const double *restrict vz = acc[idx3[ax][ay][az + 1]];
            double *restrict c0 = cart[ia * 3 + 0], *restrict c1 = cart[ia * 3 + 1], *restrict c2 = cart[ia * 3 + 2];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                c0[k] = vx[k] + abx * v0[k];
                c1[k] = vy[k] + aby * v0[k];
                c2[k] = vz[k] + abz * v0[k];
            }
        }
    } else if (lb == 2) {
        const double abx2 = abx * abx, aby2 = aby * aby, abz2 = abz * abz;
        const double abxy = abx * aby, abxz = abx * abz, abyz = aby * abz;
        for (int ia = 0; ia < nca; ia++) {
            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
            const double *restrict v0 = acc[idx3[ax][ay][az]];
            const double *restrict vx = acc[idx3[ax + 1][ay][az]];
            const double *restrict vy = acc[idx3[ax][ay + 1][az]];
            const double *restrict vz = acc[idx3[ax][ay][az + 1]];
            const double *restrict vxx = acc[idx3[ax + 2][ay][az]], *restrict vxy = acc[idx3[ax + 1][ay + 1][az]];
            const double *restrict vxz = acc[idx3[ax + 1][ay][az + 1]], *restrict vyy = acc[idx3[ax][ay + 2][az]];
            const double *restrict vyz = acc[idx3[ax][ay + 1][az + 1]], *restrict vzz = acc[idx3[ax][ay][az + 2]];
            double *restrict c0 = cart[ia * 6 + 0], *restrict c1 = cart[ia * 6 + 1], *restrict c2 = cart[ia * 6 + 2];
            double *restrict c3 = cart[ia * 6 + 3], *restrict c4 = cart[ia * 6 + 4], *restrict c5 = cart[ia * 6 + 5];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                c0[k] = vxx[k] + 2.0 * abx * vx[k] + abx2 * v0[k];
                c1[k] = vxy[k] + abx * vy[k] + aby * vx[k] + abxy * v0[k];
                c2[k] = vxz[k] + abx * vz[k] + abz * vx[k] + abxz * v0[k];
                c3[k] = vyy[k] + 2.0 * aby * vy[k] + aby2 * v0[k];
                c4[k] = vyz[k] + aby * vz[k] + abz * vy[k] + abyz * v0[k];
                c5[k] = vzz[k] + 2.0 * abz * vz[k] + abz2 * v0[k];
            }
        }
    } else {
        int b_idx[5][5][5];
        for (int Lb = 0; Lb <= lb; Lb++) {
            int c = 0;
            for (int b_x = Lb; b_x >= 0; b_x--)
                for (int b_y = Lb - b_x; b_y >= 0; b_y--)
                    b_idx[b_x][b_y][Lb - b_x - b_y] = c++;
        }
        const int n_os = (mmax + 1) * (mmax + 2) * (mmax + 3) / 6;
        for (int k0 = 0; k0 < ng; k0 += 4) {
            const int vl = ng - k0 < 4 ? ng - k0 : 4;
            double hrr[2][165][15][4];
            int cur = 0;
            for (int i = 0; i < n_os; i++)
                memcpy(hrr[0][i][0], acc[i] + k0, (size_t)vl * sizeof(double));
            for (int Lb = 1; Lb <= lb; Lb++) {
                const int nxt = 1 - cur, alim = mmax - Lb;
                for (int bx_i = Lb; bx_i >= 0; bx_i--) {
                    for (int by_i = Lb - bx_i; by_i >= 0; by_i--) {
                        const int bz_i = Lb - bx_i - by_i;
                        const int bi = b_idx[bx_i][by_i][bz_i];
                        const int bi_p = (bx_i > 0) ? b_idx[bx_i - 1][by_i][bz_i]
                            : (by_i > 0 ? b_idx[0][by_i - 1][bz_i] : b_idx[0][0][bz_i - 1]);
                        const double ab_c = (bx_i > 0) ? abx : (by_i > 0 ? aby : abz);
                        for (int La = 0; La <= alim; La++) {
                            for (int ax = La; ax >= 0; ax--) {
                                for (int ay = La - ax; ay >= 0; ay--) {
                                    const int az = La - ax - ay;
                                    const int ai = idx3[ax][ay][az];
                                    const int ai_p = (bx_i > 0) ? idx3[ax + 1][ay][az]
                                        : (by_i > 0 ? idx3[ax][ay + 1][az] : idx3[ax][ay][az + 1]);
                                    double *restrict dst = hrr[nxt][ai][bi];
                                    const double *restrict s_hi = hrr[cur][ai_p][bi_p];
                                    const double *restrict s_lo = hrr[cur][ai][bi_p];
#pragma omp simd
                                    for (int k = 0; k < vl; k++)
                                        dst[k] = s_hi[k] + ab_c * s_lo[k];
                                }
                            }
                        }
                    }
                }
                cur = nxt;
            }
            for (int ia = 0; ia < nca; ia++)
                for (int jb = 0; jb < ncb; jb++)
                    memcpy(cart[ia * ncb + jb] + k0, hrr[cur][a_off + ia][jb], (size_t)vl * sizeof(double));
        }
    }
    c2s_2d_blk_hi(la, lb, swap_ab, ng, cart, sph_out);
}

static void eval_rinv_os_hi_blk(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    const int swap_ab = (pr->la < pr->lb);
    const int la = swap_ab ? pr->lb : pr->la;
    const int lb = swap_ab ? pr->la : pr->lb;
    const int mmax = la + lb;
    int idx3[9][9][9];
    int n_os = 0;
    for (int L = 0; L <= mmax; L++)
        for (int lx = L; lx >= 0; lx--)
            for (int ly = L - lx; ly >= 0; ly--)
                idx3[lx][ly][L - lx - ly] = n_os++;
    double acc[165][COSX_BLK_NP];
    for (int i = 0; i < n_os; i++)
        memset(acc[i], 0, (size_t)ng * sizeof(double));
    eval_rinv_os_hi_vrr(pr, ip0, ip1, xab, eff_tol, mmax, n_os, idx3, swap_ab, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, acc);
    const double abx = swap_ab ? -pr->ABx : pr->ABx;
    const double aby = swap_ab ? -pr->ABy : pr->ABy;
    const double abz = swap_ab ? -pr->ABz : pr->ABz;
    eval_rinv_os_hi_hrr_blk(la, lb, swap_ab, ng, abx, aby, abz, idx3, acc, sph_out);
}

static void eval_rinv_os_m0(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    double *restrict acc = sph_out[0];
    memset(acc, 0, (size_t)ng * sizeof(double));
    const double c = (double)(_C2S_0[0][0] * _C2S_0[0][0]);
    const int same_atm = (pr->atom_a == pr->atom_b);
    double asym_s0 = 0.0;
    double r2_same[COSX_BLK_NP];
    double r2_min_same = 1e300;
    if (same_atm) {
        const double px0 = pr->Px, py0 = pr->Py, pz0 = pr->Pz;
        for (int k = 0; k < ng; k++) {
            const double dx = px0 - Cx[k], dy = py0 - Cy[k], dz = pz0 - Cz[k];
            const double r2 = dx * dx + dy * dy + dz * dz;
            r2_same[k] = r2;
            if (r2 < r2_min_same) r2_min_same = r2;
        }
    }
    for (int ip = ip0; ip < ip1; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        if (eff_tol > 0.0 && xab * pm->pbound < _COSX_PRIM_SCREEN_FAC * eff_tol)
            continue;
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac * c;
        if (w2 == 0.0) {
            if (same_atm) {
                if (p * r2_min_same >= t_asym) {
                    if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * sqrt(r2_min_same))
                        continue;
                    asym_s0 += pm->f0c * c;
                    continue;
                }
            } else {
                const double bdx = bx - px, bdy = by - py, bdz = bz - pz;
                const double dmin = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
                if (dmin > 0.0 && p * dmin * dmin >= t_asym) {
                    if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * dmin)
                        continue;
                    const double f0c = pm->f0c * c;
                    double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
#pragma omp simd
                    for (int k = 0; k < ng; k++) {
                        const double dkx = px - Cx[k], dky = py - Cy[k], dkz = pz - Cz[k];
                        r2v[k] = dkx * dkx + dky * dky + dkz * dkz;
                    }
                    cosx_inv_sqrt_blk(ng, r2v, irv);
#pragma omp simd
                    for (int k = 0; k < ng; k++)
                        acc[k] += f0c * irv[k];
                    continue;
                }
            }
        }
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
        const double pq = p * q, fsq = fac * sq;
        const double qpow[1] = { fsq };
        for (int k0 = 0; k0 < ng; k0 += COSX_OS_VLEN) {
            const int vl = ng - k0 < COSX_OS_VLEN ? ng - k0 : COSX_OS_VLEN;
            double Tv[COSX_OS_VLEN], Fv[1][COSX_OS_VLEN];
            double tmin, tmax;
            if (same_atm) {
                tmin = 1e300; tmax = 0.0;
                for (int k = 0; k < vl; k++) {
                    const double tv = pq * r2_same[k0 + k];
                    Tv[k] = tv;
                    if (tv < tmin) tmin = tv;
                    if (tv > tmax) tmax = tv;
                }
            } else {
                cosx_tv_minmax_only(vl, px, py, pz, pq, Cx + k0, Cy + k0, Cz + k0, Tv, &tmin, &tmax);
            }
            if (w2 == 0.0 && tmin >= t_asym) {
                double irv[COSX_OS_VLEN];
                cosx_inv_sqrt_blk(vl, Tv, irv);
                const double fc0 = fac * _COSX_HALF_SQRT_PI;
#pragma omp simd
                for (int k = 0; k < vl; k++)
                    acc[k0 + k] += fc0 * irv[k];
            } else {
                boys_blk_eval(0, vl, Tv, qpow, tmax, Fv);
#pragma omp simd
                for (int k = 0; k < vl; k++)
                    acc[k0 + k] += Fv[0][k];
            }
        }
    }
    if (asym_s0 != 0.0) {
        double irv[COSX_BLK_NP];
        cosx_inv_sqrt_blk(ng, r2_same, irv);
#pragma omp simd
        for (int k = 0; k < ng; k++)
            acc[k] += asym_s0 * irv[k];
    }
}

static void eval_rinv_os_m1(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    const int need_s0 = (pr->la == 0);
    double s0[COSX_BLK_NP], sx[COSX_BLK_NP], sy[COSX_BLK_NP], sz[COSX_BLK_NP];
    if (need_s0) memset(s0, 0, (size_t)ng * sizeof(double));
    memset(sx, 0, (size_t)ng * sizeof(double));
    memset(sy, 0, (size_t)ng * sizeof(double));
    memset(sz, 0, (size_t)ng * sizeof(double));
    const int same_atm = (pr->atom_a == pr->atom_b);
    double dx_sa[COSX_BLK_NP], dy_sa[COSX_BLK_NP], dz_sa[COSX_BLK_NP], r2_sa[COSX_BLK_NP];
    double r2_min_sa = 1e300;
    if (same_atm) {
        const double px0 = pr->Px, py0 = pr->Py, pz0 = pr->Pz;
        for (int k = 0; k < ng; k++) {
            const double dx = px0 - Cx[k], dy = py0 - Cy[k], dz = pz0 - Cz[k];
            dx_sa[k] = dx; dy_sa[k] = dy; dz_sa[k] = dz;
            const double r2 = dx * dx + dy * dy + dz * dz;
            r2_sa[k] = r2;
            if (r2 < r2_min_sa) r2_min_sa = r2;
        }
    }
    double as0 = 0.0, as1 = 0.0;
    for (int ip = ip0; ip < ip1; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        if (eff_tol > 0.0 && xab * pm->pbound < _COSX_PRIM_SCREEN_FAC * eff_tol)
            continue;
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const double pax = pm->PAx, pay = pm->PAy, paz = pm->PAz;
        if (w2 == 0.0) {
            if (same_atm) {
                if (p * r2_min_sa >= t_asym) {
                    if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * sqrt(r2_min_sa))
                        continue;
                    const double f0c = pm->f0c;
                    as0 += f0c;
                    as1 += f0c * (0.5 * pm->inv_p);
                    continue;
                }
            } else {
                const double bdx = bx - px, bdy = by - py, bdz = bz - pz;
                const double dmin = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
                if (dmin > 0.0 && p * dmin * dmin >= t_asym) {
                    if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * dmin)
                        continue;
                    const double f0c = pm->f0c, inv2p = 0.5 * pm->inv_p;
                double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
                double dxv[COSX_BLK_NP], dyv[COSX_BLK_NP], dzv[COSX_BLK_NP];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
                    dxv[k] = dx; dyv[k] = dy; dzv[k] = dz;
                    r2v[k] = dx * dx + dy * dy + dz * dz;
                }
                cosx_inv_sqrt_blk(ng, r2v, irv);
                if (need_s0) {
#pragma omp simd
                    for (int k = 0; k < ng; k++) {
                        const double ir = irv[k], v0 = f0c * ir, v1 = v0 * inv2p * (ir * ir);
                        s0[k] += v0;
                        sx[k] += pax * v0 - dxv[k] * v1;
                        sy[k] += pay * v0 - dyv[k] * v1;
                        sz[k] += paz * v0 - dzv[k] * v1;
                    }
                } else {
#pragma omp simd
                    for (int k = 0; k < ng; k++) {
                        const double ir = irv[k], v0 = f0c * ir, v1 = v0 * inv2p * (ir * ir);
                        sx[k] += pax * v0 - dxv[k] * v1;
                        sy[k] += pay * v0 - dyv[k] * v1;
                        sz[k] += paz * v0 - dzv[k] * v1;
                    }
                }
                    continue;
                }
            }
        }
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
        const double pq = p * q, f0s = fac * sq, f1s = f0s * q;
        const double qpow[2] = { f0s, f1s };
        for (int k0 = 0; k0 < ng; k0 += COSX_OS_VLEN) {
            const int vl = ng - k0 < COSX_OS_VLEN ? ng - k0 : COSX_OS_VLEN;
            double PCx[COSX_OS_VLEN], PCy[COSX_OS_VLEN], PCz[COSX_OS_VLEN], Tv[COSX_OS_VLEN];
            double Fv[2][COSX_OS_VLEN];
            double tmin, tmax;
            if (same_atm) {
                tmin = 1e300; tmax = 0.0;
                for (int k = 0; k < vl; k++) {
                    const double tv = pq * r2_sa[k0 + k];
                    Tv[k] = tv;
                    if (tv < tmin) tmin = tv;
                    if (tv > tmax) tmax = tv;
                }
            } else {
                cosx_tv_minmax_blk(vl, px, py, pz, pq, Cx + k0, Cy + k0, Cz + k0, PCx, PCy, PCz, Tv, &tmin, &tmax);
            }
            if (w2 == 0.0 && tmin >= t_asym) {
                double irv[COSX_OS_VLEN];
                cosx_inv_sqrt_blk(vl, Tv, irv);
                const double fc0 = fac * _COSX_HALF_SQRT_PI;
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double f0 = fc0 * irv[k];
                    Fv[0][k] = f0;
                    Fv[1][k] = f0 * 0.5 * (irv[k] * irv[k]);
                }
            } else {
                boys_blk_eval(1, vl, Tv, qpow, tmax, Fv);
            }
            if (same_atm) {
                const double *restrict dxs = dx_sa + k0, *restrict dys = dy_sa + k0, *restrict dzs = dz_sa + k0;
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double v1 = Fv[1][k];
                    sx[k0 + k] -= dxs[k] * v1;
                    sy[k0 + k] -= dys[k] * v1;
                    sz[k0 + k] -= dzs[k] * v1;
                }
            } else if (need_s0) {
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double v0 = Fv[0][k], v1 = Fv[1][k];
                    s0[k0 + k] += v0;
                    sx[k0 + k] += pax * v0 - PCx[k] * v1;
                    sy[k0 + k] += pay * v0 - PCy[k] * v1;
                    sz[k0 + k] += paz * v0 - PCz[k] * v1;
                }
            } else {
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double v0 = Fv[0][k], v1 = Fv[1][k];
                    sx[k0 + k] += pax * v0 - PCx[k] * v1;
                    sy[k0 + k] += pay * v0 - PCy[k] * v1;
                    sz[k0 + k] += paz * v0 - PCz[k] * v1;
                }
            }
        }
    }
    if (as0 != 0.0 || as1 != 0.0) {
        double irv[COSX_BLK_NP];
        cosx_inv_sqrt_blk(ng, r2_sa, irv);
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            const double ir = irv[k], v1 = as1 * ir * ir * ir;
            sx[k] -= dx_sa[k] * v1;
            sy[k] -= dy_sa[k] * v1;
            sz[k] -= dz_sa[k] * v1;
        }
    }
    const double c = (double)(_C2S_0[0][0] * _C2S_1[0][0]);
    if (pr->la == 1) {
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            sph_out[0][k] = c * sx[k];
            sph_out[1][k] = c * sy[k];
            sph_out[2][k] = c * sz[k];
        }
    } else {
        const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            sph_out[0][k] = c * (sx[k] + abx * s0[k]);
            sph_out[1][k] = c * (sy[k] + aby * s0[k]);
            sph_out[2][k] = c * (sz[k] + abz * s0[k]);
        }
    }
}

static void eval_rinv_os_m2(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    const int la = pr->la, lb = pr->lb;
    double a0[COSX_BLK_NP], a1[COSX_BLK_NP], a2[COSX_BLK_NP], a3[COSX_BLK_NP];
    double a4[COSX_BLK_NP], a5[COSX_BLK_NP], a6[COSX_BLK_NP], a7[COSX_BLK_NP];
    double a8[COSX_BLK_NP], a9[COSX_BLK_NP];
    memset(a0, 0, (size_t)ng * sizeof(double));
    memset(a1, 0, (size_t)ng * sizeof(double));
    memset(a2, 0, (size_t)ng * sizeof(double));
    memset(a3, 0, (size_t)ng * sizeof(double));
    memset(a4, 0, (size_t)ng * sizeof(double));
    memset(a5, 0, (size_t)ng * sizeof(double));
    memset(a6, 0, (size_t)ng * sizeof(double));
    memset(a7, 0, (size_t)ng * sizeof(double));
    memset(a8, 0, (size_t)ng * sizeof(double));
    memset(a9, 0, (size_t)ng * sizeof(double));
    const int same_atm = (pr->atom_a == pr->atom_b);
    double as0 = 0.0, as1 = 0.0, as2 = 0.0, dmin_sa = -1.0;
    if (same_atm && w2 == 0.0) {
        const double bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
        dmin_sa = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
    }
    for (int ip = ip0; ip < ip1; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        if (eff_tol > 0.0 && xab * pm->pbound < _COSX_PRIM_SCREEN_FAC * eff_tol)
            continue;
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const double pax = pm->PAx, pay = pm->PAy, paz = pm->PAz, inv2p = 0.5 * pm->inv_p;
        if (w2 == 0.0) {
            double dmin = dmin_sa;
            if (!same_atm) {
                const double bdx = bx - px, bdy = by - py, bdz = bz - pz;
                dmin = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
            }
            if (dmin > 0.0 && p * dmin * dmin >= t_asym) {
                if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * dmin)
                    continue;
                const double f0c = pm->f0c;
                if (same_atm) {
                    as0 += f0c;
                    as1 += f0c * inv2p;
                    as2 += f0c * inv2p * inv2p;
                    continue;
                }
                double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
                    r2v[k] = dx * dx + dy * dy + dz * dz;
                }
                cosx_inv_sqrt_blk(ng, r2v, irv);
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
                    const double ir = irv[k], inv2t = inv2p * (ir * ir);
                    const double f0 = f0c * ir, f1 = f0 * inv2t, f2 = 3.0 * f1 * inv2t;
                    const double x0 = pax * f0 - dx * f1, x1 = pax * f1 - dx * f2;
                    const double y0 = pay * f0 - dy * f1, y1 = pay * f1 - dy * f2;
                    const double z0 = paz * f0 - dz * f1, z1 = paz * f1 - dz * f2;
                    const double diag = inv2p * (f0 - f1);
                    a0[k] += f0; a1[k] += x0; a2[k] += y0; a3[k] += z0;
                    a4[k] += pax * x0 - dx * x1 + diag;
                    a5[k] += pax * y0 - dx * y1;
                    a6[k] += pax * z0 - dx * z1;
                    a7[k] += pay * y0 - dy * y1 + diag;
                    a8[k] += pay * z0 - dy * z1;
                    a9[k] += paz * z0 - dz * z1 + diag;
                }
                continue;
            }
        }
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
        const double pq = p * q, f0s = fac * sq, f1s = f0s * q, f2s = f1s * q;
        const double qpow[3] = { f0s, f1s, f2s };
        for (int k0 = 0; k0 < ng; k0 += COSX_OS_VLEN) {
            const int vl = ng - k0 < COSX_OS_VLEN ? ng - k0 : COSX_OS_VLEN;
            double PCx[COSX_OS_VLEN], PCy[COSX_OS_VLEN], PCz[COSX_OS_VLEN], Tv[COSX_OS_VLEN];
            double Fv[3][COSX_OS_VLEN];
            double tmin, tmax;
            cosx_tv_minmax_blk(vl, px, py, pz, pq, Cx + k0, Cy + k0, Cz + k0, PCx, PCy, PCz, Tv, &tmin, &tmax);
            if (w2 == 0.0 && tmin >= t_asym) {
                double irv[COSX_OS_VLEN];
                cosx_inv_sqrt_blk(vl, Tv, irv);
                const double fc0 = fac * _COSX_HALF_SQRT_PI;
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double inv2t = 0.5 * (irv[k] * irv[k]);
                    const double f0 = fc0 * irv[k];
                    const double f1 = f0 * inv2t;
                    Fv[0][k] = f0; Fv[1][k] = f1; Fv[2][k] = 3.0 * f1 * inv2t;
                }
            } else {
                boys_blk_eval(2, vl, Tv, qpow, tmax, Fv);
            }
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const double f0 = Fv[0][k], f1 = Fv[1][k], f2 = Fv[2][k];
                const double x0 = pax * f0 - dx * f1, x1 = pax * f1 - dx * f2;
                const double y0 = pay * f0 - dy * f1, y1 = pay * f1 - dy * f2;
                const double z0 = paz * f0 - dz * f1, z1 = paz * f1 - dz * f2;
                const double diag = inv2p * (f0 - f1);
                const int idx = k0 + k;
                a0[idx] += f0; a1[idx] += x0; a2[idx] += y0; a3[idx] += z0;
                a4[idx] += pax * x0 - dx * x1 + diag;
                a5[idx] += pax * y0 - dx * y1;
                a6[idx] += pax * z0 - dx * z1;
                a7[idx] += pay * y0 - dy * y1 + diag;
                a8[idx] += pay * z0 - dy * z1;
                a9[idx] += paz * z0 - dz * z1 + diag;
            }
        }
    }
    if (as0 != 0.0 || as1 != 0.0 || as2 != 0.0) {
        const double px = pr->Px, py = pr->Py, pz = pr->Pz;
        double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
            r2v[k] = dx * dx + dy * dy + dz * dz;
        }
        cosx_inv_sqrt_blk(ng, r2v, irv);
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
            const double ir = irv[k], ir2 = ir * ir, ir3 = ir * ir2, ir5 = ir3 * ir2;
            const double v1 = as1 * ir3, d = as1 * ir - as2 * ir3, q5 = 3.0 * as2 * ir5;
            a0[k] += as0 * ir; a1[k] -= dx * v1; a2[k] -= dy * v1; a3[k] -= dz * v1;
            a4[k] += dx * dx * q5 + d; a5[k] += dx * dy * q5; a6[k] += dx * dz * q5;
            a7[k] += dy * dy * q5 + d; a8[k] += dy * dz * q5; a9[k] += dz * dz * q5 + d;
        }
    }
    const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
    if (la == 1 && lb == 1) {
        const double c = (double)(_C2S_1[0][0] * _C2S_1[0][0]);
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            sph_out[0][k] = c * (a4[k] + abx * a1[k]);
            sph_out[1][k] = c * (a5[k] + aby * a1[k]);
            sph_out[2][k] = c * (a6[k] + abz * a1[k]);
            sph_out[3][k] = c * (a5[k] + abx * a2[k]);
            sph_out[4][k] = c * (a7[k] + aby * a2[k]);
            sph_out[5][k] = c * (a8[k] + abz * a2[k]);
            sph_out[6][k] = c * (a6[k] + abx * a3[k]);
            sph_out[7][k] = c * (a8[k] + aby * a3[k]);
            sph_out[8][k] = c * (a9[k] + abz * a3[k]);
        }
        return;
    }
    double cart[6][COSX_BLK_NP];
    if (lb == 0) {
        memcpy(cart[0], a4, (size_t)ng * sizeof(double));
        memcpy(cart[1], a5, (size_t)ng * sizeof(double));
        memcpy(cart[2], a6, (size_t)ng * sizeof(double));
        memcpy(cart[3], a7, (size_t)ng * sizeof(double));
        memcpy(cart[4], a8, (size_t)ng * sizeof(double));
        memcpy(cart[5], a9, (size_t)ng * sizeof(double));
    } else {
        const double abx2 = abx * abx, aby2 = aby * aby, abz2 = abz * abz;
        const double abxy = abx * aby, abxz = abx * abz, abyz = aby * abz;
#pragma omp simd
        for (int k = 0; k < ng; k++) {
            cart[0][k] = a4[k] + 2.0 * abx * a1[k] + abx2 * a0[k];
            cart[1][k] = a5[k] + abx * a2[k] + aby * a1[k] + abxy * a0[k];
            cart[2][k] = a6[k] + abx * a3[k] + abz * a1[k] + abxz * a0[k];
            cart[3][k] = a7[k] + 2.0 * aby * a2[k] + aby2 * a0[k];
            cart[4][k] = a8[k] + aby * a3[k] + abz * a2[k] + abyz * a0[k];
            cart[5][k] = a9[k] + 2.0 * abz * a3[k] + abz2 * a0[k];
        }
    }
    c2s_2d_blk(la, lb, ng, cart, sph_out);
}

static void eval_rinv_os_m3(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    const int la = pr->la, lb = pr->lb, same_atm = (pr->atom_a == pr->atom_b);
    const int swap_sf = (la == 0 && lb == 3);
    const double sabx = swap_sf ? pr->ABx : 0.0, saby = swap_sf ? pr->ABy : 0.0, sabz = swap_sf ? pr->ABz : 0.0;
    double acc[20][COSX_BLK_NP];
    for (int i = 1; i < 20; i++)
        memset(acc[i], 0, (size_t)ng * sizeof(double));
    double dmin_sa = -1.0;
    if (same_atm && w2 == 0.0) {
        const double bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
        dmin_sa = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
    }
    for (int ip = ip0; ip < ip1; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        if (eff_tol > 0.0 && xab * pm->pbound < _COSX_PRIM_SCREEN_FAC * eff_tol)
            continue;
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const double pax = pm->PAx + sabx, pay = pm->PAy + saby, paz = pm->PAz + sabz, inv2p = 0.5 * pm->inv_p;
        const double two_inv2p = 2.0 * inv2p;
        int is_asym = 0;
        if (w2 == 0.0) {
            double dmin = dmin_sa;
            if (!same_atm) {
                const double bdx = bx - px, bdy = by - py, bdz = bz - pz;
                dmin = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
            }
            if (dmin > 0.0 && p * dmin * dmin >= t_asym) {
                if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * dmin)
                    continue;
                is_asym = 1;
            }
        }
        const double f0c = pm->f0c;
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
        const double pq = p * q, f0s = fac * sq, f1s = f0s * q, f2s = f1s * q, f3s = f2s * q;
        const double qpow[4] = { f0s, f1s, f2s, f3s };
        for (int k0 = 0; k0 < ng; k0 += COSX_OS_VLEN) {
            const int vl = ng - k0 < COSX_OS_VLEN ? ng - k0 : COSX_OS_VLEN;
            double PCx[COSX_OS_VLEN], PCy[COSX_OS_VLEN], PCz[COSX_OS_VLEN];
            double Fv[4][COSX_OS_VLEN];
            if (is_asym) {
                double r2v[COSX_OS_VLEN], irv[COSX_OS_VLEN];
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double dx = px - Cx[k0 + k], dy = py - Cy[k0 + k], dz = pz - Cz[k0 + k];
                    PCx[k] = dx; PCy[k] = dy; PCz[k] = dz;
                    r2v[k] = dx * dx + dy * dy + dz * dz;
                }
                cosx_inv_sqrt_blk(vl, r2v, irv);
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double ir = irv[k], inv2t = inv2p * (ir * ir);
                    const double f0 = f0c * ir, f1 = f0 * inv2t, f2 = 3.0 * f1 * inv2t;
                    Fv[0][k] = f0; Fv[1][k] = f1; Fv[2][k] = f2; Fv[3][k] = 5.0 * f2 * inv2t;
                }
            } else {
                double Tv[COSX_OS_VLEN];
                double tmin, tmax;
                cosx_tv_minmax_blk(vl, px, py, pz, pq, Cx + k0, Cy + k0, Cz + k0, PCx, PCy, PCz, Tv, &tmin, &tmax);
                if (w2 == 0.0 && tmin >= t_asym) {
                    double irv[COSX_OS_VLEN];
                    cosx_inv_sqrt_blk(vl, Tv, irv);
                    const double fc0 = fac * _COSX_HALF_SQRT_PI;
#pragma omp simd
                    for (int k = 0; k < vl; k++) {
                        const double inv2t = 0.5 * (irv[k] * irv[k]);
                        const double f0 = fc0 * irv[k];
                        const double f1 = f0 * inv2t, f2 = 3.0 * f1 * inv2t;
                        Fv[0][k] = f0; Fv[1][k] = f1; Fv[2][k] = f2; Fv[3][k] = 5.0 * f2 * inv2t;
                    }
                } else {
                    boys_blk_eval(3, vl, Tv, qpow, tmax, Fv);
                }
            }
            double x0[COSX_OS_VLEN], x1[COSX_OS_VLEN], x2[COSX_OS_VLEN];
            double y0[COSX_OS_VLEN], y1[COSX_OS_VLEN], y2[COSX_OS_VLEN];
            double z0[COSX_OS_VLEN], z1[COSX_OS_VLEN], z2[COSX_OS_VLEN];
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const double f0 = Fv[0][k], f1 = Fv[1][k], f2 = Fv[2][k], f3 = Fv[3][k];
                x0[k] = pax * f0 - dx * f1; x1[k] = pax * f1 - dx * f2; x2[k] = pax * f2 - dx * f3;
                y0[k] = pay * f0 - dy * f1; y1[k] = pay * f1 - dy * f2; y2[k] = pay * f2 - dy * f3;
                z0[k] = paz * f0 - dz * f1; z1[k] = paz * f1 - dz * f2; z2[k] = paz * f2 - dz * f3;
                acc[1][k0 + k] += x0[k]; acc[2][k0 + k] += y0[k]; acc[3][k0 + k] += z0[k];
            }
            double xx0[COSX_OS_VLEN], xx1[COSX_OS_VLEN], yy0[COSX_OS_VLEN], yy1[COSX_OS_VLEN];
            double zz0[COSX_OS_VLEN], zz1[COSX_OS_VLEN], yz0[COSX_OS_VLEN], yz1[COSX_OS_VLEN];
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const double d01 = inv2p * (Fv[0][k] - Fv[1][k]), d12 = inv2p * (Fv[1][k] - Fv[2][k]);
                xx0[k] = pax * x0[k] - dx * x1[k] + d01; xx1[k] = pax * x1[k] - dx * x2[k] + d12;
                yy0[k] = pay * y0[k] - dy * y1[k] + d01; yy1[k] = pay * y1[k] - dy * y2[k] + d12;
                zz0[k] = paz * z0[k] - dz * z1[k] + d01; zz1[k] = paz * z1[k] - dz * z2[k] + d12;
                yz0[k] = pay * z0[k] - dy * z1[k]; yz1[k] = pay * z1[k] - dy * z2[k];
                const int idx = k0 + k;
                acc[4][idx] += xx0[k]; acc[5][idx] += pax * y0[k] - dx * y1[k];
                acc[6][idx] += pax * z0[k] - dx * z1[k]; acc[7][idx] += yy0[k];
                acc[8][idx] += yz0[k]; acc[9][idx] += zz0[k];
            }
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const int idx = k0 + k;
                acc[10][idx] += pax * xx0[k] - dx * xx1[k] + two_inv2p * (x0[k] - x1[k]);
                acc[11][idx] += pay * xx0[k] - dy * xx1[k];
                acc[12][idx] += paz * xx0[k] - dz * xx1[k];
                acc[13][idx] += pax * yy0[k] - dx * yy1[k];
                acc[14][idx] += pax * yz0[k] - dx * yz1[k];
                acc[15][idx] += pax * zz0[k] - dx * zz1[k];
                acc[16][idx] += pay * yy0[k] - dy * yy1[k] + two_inv2p * (y0[k] - y1[k]);
                acc[17][idx] += paz * yy0[k] - dz * yy1[k];
                acc[18][idx] += pay * zz0[k] - dy * zz1[k];
                acc[19][idx] += paz * zz0[k] - dz * zz1[k] + two_inv2p * (z0[k] - z1[k]);
            }
        }
    }
    if (la == 3 || lb == 3) {
        double cart[10][COSX_BLK_NP];
        for (int i = 0; i < 10; i++)
            memcpy(cart[i], acc[10 + i], (size_t)ng * sizeof(double));
        c2s_2d_blk_hi(3, 0, swap_sf, ng, cart, sph_out);
        return;
    }
    double cart[18][COSX_BLK_NP];
    const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
    if (lb == 1) {
        static const int l2i[6] = { 4, 5, 6, 7, 8, 9 };
        static const int l3x[6] = { 10, 11, 12, 13, 14, 15 };
        static const int l3y[6] = { 11, 13, 14, 16, 17, 18 };
        static const int l3z[6] = { 12, 14, 15, 17, 18, 19 };
        for (int ia = 0; ia < 6; ia++) {
            double *restrict c0 = cart[ia * 3 + 0], *restrict c1 = cart[ia * 3 + 1], *restrict c2 = cart[ia * 3 + 2];
            const double *restrict vx = acc[l3x[ia]], *restrict vy = acc[l3y[ia]], *restrict vz = acc[l3z[ia]];
            if (same_atm) {
                memcpy(c0, vx, (size_t)ng * sizeof(double));
                memcpy(c1, vy, (size_t)ng * sizeof(double));
                memcpy(c2, vz, (size_t)ng * sizeof(double));
            } else {
                const double *restrict v0 = acc[l2i[ia]];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    c0[k] = vx[k] + abx * v0[k];
                    c1[k] = vy[k] + aby * v0[k];
                    c2[k] = vz[k] + abz * v0[k];
                }
            }
        }
    } else {
        static const int b0i[3] = { 1, 2, 3 };
        static const int bx1[3] = { 4, 5, 6 }, by1[3] = { 5, 7, 8 }, bz1[3] = { 6, 8, 9 };
        static const int bxx[3] = { 10, 11, 12 }, bxy[3] = { 11, 13, 14 }, bxz[3] = { 12, 14, 15 };
        static const int byy[3] = { 13, 16, 17 }, byz[3] = { 14, 17, 18 }, bzz[3] = { 15, 18, 19 };
        if (same_atm) {
            for (int ia = 0; ia < 3; ia++) {
                memcpy(cart[ia * 6 + 0], acc[bxx[ia]], (size_t)ng * sizeof(double));
                memcpy(cart[ia * 6 + 1], acc[bxy[ia]], (size_t)ng * sizeof(double));
                memcpy(cart[ia * 6 + 2], acc[bxz[ia]], (size_t)ng * sizeof(double));
                memcpy(cart[ia * 6 + 3], acc[byy[ia]], (size_t)ng * sizeof(double));
                memcpy(cart[ia * 6 + 4], acc[byz[ia]], (size_t)ng * sizeof(double));
                memcpy(cart[ia * 6 + 5], acc[bzz[ia]], (size_t)ng * sizeof(double));
            }
        } else {
            const double abx2 = abx * abx, aby2 = aby * aby, abz2 = abz * abz;
            const double abxy = abx * aby, abxz = abx * abz, abyz = aby * abz;
            for (int ia = 0; ia < 3; ia++) {
                const double *restrict v0 = acc[b0i[ia]], *restrict vx = acc[bx1[ia]];
                const double *restrict vy = acc[by1[ia]], *restrict vz = acc[bz1[ia]];
                const double *restrict vxx = acc[bxx[ia]], *restrict vxy = acc[bxy[ia]], *restrict vxz = acc[bxz[ia]];
                const double *restrict vyy = acc[byy[ia]], *restrict vyz = acc[byz[ia]], *restrict vzz = acc[bzz[ia]];
                double *restrict c0 = cart[ia * 6 + 0], *restrict c1 = cart[ia * 6 + 1], *restrict c2 = cart[ia * 6 + 2];
                double *restrict c3 = cart[ia * 6 + 3], *restrict c4 = cart[ia * 6 + 4], *restrict c5 = cart[ia * 6 + 5];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    c0[k] = vxx[k] + 2.0 * abx * vx[k] + abx2 * v0[k];
                    c1[k] = vxy[k] + abx * vy[k] + aby * vx[k] + abxy * v0[k];
                    c2[k] = vxz[k] + abx * vz[k] + abz * vx[k] + abxz * v0[k];
                    c3[k] = vyy[k] + 2.0 * aby * vy[k] + aby2 * v0[k];
                    c4[k] = vyz[k] + aby * vz[k] + abz * vy[k] + abyz * v0[k];
                    c5[k] = vzz[k] + 2.0 * abz * vz[k] + abz2 * v0[k];
                }
            }
        }
    }
    c2s_2d_blk(la, lb, ng, cart, sph_out);
}

static void eval_rinv_os_m4(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double w2, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    const int la = pr->la, lb = pr->lb, same_atm = (pr->atom_a == pr->atom_b);
    const int swap_ab = (la < lb);
    const double sabx = swap_ab ? pr->ABx : 0.0, saby = swap_ab ? pr->ABy : 0.0, sabz = swap_ab ? pr->ABz : 0.0;
    double acc[35][COSX_BLK_NP];
    for (int i = 4; i < 35; i++)
        memset(acc[i], 0, (size_t)ng * sizeof(double));
    double dmin_sa = -1.0;
    if (same_atm && w2 == 0.0) {
        const double bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
        dmin_sa = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
    }
    for (int ip = ip0; ip < ip1; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        if (eff_tol > 0.0 && xab * pm->pbound < _COSX_PRIM_SCREEN_FAC * eff_tol)
            continue;
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const double pax = pm->PAx + sabx, pay = pm->PAy + saby, paz = pm->PAz + sabz, inv2p = 0.5 * pm->inv_p;
        const double two_inv2p = 2.0 * inv2p, three_inv2p = 3.0 * inv2p;
        int is_asym = 0;
        if (w2 == 0.0) {
            double dmin = dmin_sa;
            if (!same_atm) {
                const double bdx = bx - px, bdy = by - py, bdz = bz - pz;
                dmin = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
            }
            if (dmin > 0.0 && p * dmin * dmin >= t_asym) {
                if (eff_tol > 0.0 && xab * pm->pbound_a < _COSX_PRIM_SCREEN_FAC * eff_tol * dmin)
                    continue;
                is_asym = 1;
            }
        }
        const double f0c = pm->f0c;
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
        const double pq = p * q, f0s = fac * sq, f1s = f0s * q, f2s = f1s * q, f3s = f2s * q, f4s = f3s * q;
        const double qpow[5] = { f0s, f1s, f2s, f3s, f4s };
        for (int k0 = 0; k0 < ng; k0 += COSX_OS_VLEN) {
            const int vl = ng - k0 < COSX_OS_VLEN ? ng - k0 : COSX_OS_VLEN;
            double PCx[COSX_OS_VLEN], PCy[COSX_OS_VLEN], PCz[COSX_OS_VLEN];
            double Fv[5][COSX_OS_VLEN];
            if (is_asym) {
                double r2v[COSX_OS_VLEN], irv[COSX_OS_VLEN];
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double dx = px - Cx[k0 + k], dy = py - Cy[k0 + k], dz = pz - Cz[k0 + k];
                    PCx[k] = dx; PCy[k] = dy; PCz[k] = dz;
                    r2v[k] = dx * dx + dy * dy + dz * dz;
                }
                cosx_inv_sqrt_blk(vl, r2v, irv);
#pragma omp simd
                for (int k = 0; k < vl; k++) {
                    const double ir = irv[k], inv2t = inv2p * (ir * ir);
                    const double f0 = f0c * ir, f1 = f0 * inv2t, f2 = 3.0 * f1 * inv2t, f3 = 5.0 * f2 * inv2t;
                    Fv[0][k] = f0; Fv[1][k] = f1; Fv[2][k] = f2; Fv[3][k] = f3; Fv[4][k] = 7.0 * f3 * inv2t;
                }
            } else {
                double Tv[COSX_OS_VLEN];
                double tmin, tmax;
                cosx_tv_minmax_blk(vl, px, py, pz, pq, Cx + k0, Cy + k0, Cz + k0, PCx, PCy, PCz, Tv, &tmin, &tmax);
                if (w2 == 0.0 && tmin >= t_asym) {
                    double irv[COSX_OS_VLEN];
                    cosx_inv_sqrt_blk(vl, Tv, irv);
                    const double fc0 = fac * _COSX_HALF_SQRT_PI;
#pragma omp simd
                    for (int k = 0; k < vl; k++) {
                        const double inv2t = 0.5 * (irv[k] * irv[k]);
                        const double f0 = fc0 * irv[k];
                        const double f1 = f0 * inv2t, f2 = 3.0 * f1 * inv2t, f3 = 5.0 * f2 * inv2t;
                        Fv[0][k] = f0; Fv[1][k] = f1; Fv[2][k] = f2; Fv[3][k] = f3; Fv[4][k] = 7.0 * f3 * inv2t;
                    }
                } else {
                    boys_blk_eval(4, vl, Tv, qpow, tmax, Fv);
                }
            }
            double x0[COSX_OS_VLEN], x1[COSX_OS_VLEN], x2[COSX_OS_VLEN], x3[COSX_OS_VLEN];
            double y0[COSX_OS_VLEN], y1[COSX_OS_VLEN], y2[COSX_OS_VLEN], y3[COSX_OS_VLEN];
            double z0[COSX_OS_VLEN], z1[COSX_OS_VLEN], z2[COSX_OS_VLEN], z3[COSX_OS_VLEN];
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const double f0 = Fv[0][k], f1 = Fv[1][k], f2 = Fv[2][k], f3 = Fv[3][k], f4 = Fv[4][k];
                x0[k] = pax * f0 - dx * f1; x1[k] = pax * f1 - dx * f2; x2[k] = pax * f2 - dx * f3; x3[k] = pax * f3 - dx * f4;
                y0[k] = pay * f0 - dy * f1; y1[k] = pay * f1 - dy * f2; y2[k] = pay * f2 - dy * f3; y3[k] = pay * f3 - dy * f4;
                z0[k] = paz * f0 - dz * f1; z1[k] = paz * f1 - dz * f2; z2[k] = paz * f2 - dz * f3; z3[k] = paz * f3 - dz * f4;
            }
            double xx0[COSX_OS_VLEN], xx1[COSX_OS_VLEN], xx2[COSX_OS_VLEN];
            double yy0[COSX_OS_VLEN], yy1[COSX_OS_VLEN], yy2[COSX_OS_VLEN];
            double zz0[COSX_OS_VLEN], zz1[COSX_OS_VLEN], zz2[COSX_OS_VLEN];
            double yz0[COSX_OS_VLEN], yz1[COSX_OS_VLEN], yz2[COSX_OS_VLEN];
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const double d01 = inv2p * (Fv[0][k] - Fv[1][k]);
                const double d12 = inv2p * (Fv[1][k] - Fv[2][k]);
                const double d23 = inv2p * (Fv[2][k] - Fv[3][k]);
                xx0[k] = pax * x0[k] - dx * x1[k] + d01; xx1[k] = pax * x1[k] - dx * x2[k] + d12; xx2[k] = pax * x2[k] - dx * x3[k] + d23;
                yy0[k] = pay * y0[k] - dy * y1[k] + d01; yy1[k] = pay * y1[k] - dy * y2[k] + d12; yy2[k] = pay * y2[k] - dy * y3[k] + d23;
                zz0[k] = paz * z0[k] - dz * z1[k] + d01; zz1[k] = paz * z1[k] - dz * z2[k] + d12; zz2[k] = paz * z2[k] - dz * z3[k] + d23;
                yz0[k] = pay * z0[k] - dy * z1[k]; yz1[k] = pay * z1[k] - dy * z2[k]; yz2[k] = pay * z2[k] - dy * z3[k];
                const int idx = k0 + k;
                acc[4][idx] += xx0[k]; acc[5][idx] += pax * y0[k] - dx * y1[k];
                acc[6][idx] += pax * z0[k] - dx * z1[k]; acc[7][idx] += yy0[k];
                acc[8][idx] += yz0[k]; acc[9][idx] += zz0[k];
            }
            double xxx0[COSX_OS_VLEN], xxx1[COSX_OS_VLEN], xxy0[COSX_OS_VLEN], xxy1[COSX_OS_VLEN];
            double xxz0[COSX_OS_VLEN], xxz1[COSX_OS_VLEN], xyy0[COSX_OS_VLEN], xyy1[COSX_OS_VLEN];
            double xyz0[COSX_OS_VLEN], xyz1[COSX_OS_VLEN], xzz0[COSX_OS_VLEN], xzz1[COSX_OS_VLEN];
            double yyy0[COSX_OS_VLEN], yyy1[COSX_OS_VLEN], yyz0[COSX_OS_VLEN], yyz1[COSX_OS_VLEN];
            double yzz0[COSX_OS_VLEN], yzz1[COSX_OS_VLEN], zzz0[COSX_OS_VLEN], zzz1[COSX_OS_VLEN];
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                xxx0[k] = pax * xx0[k] - dx * xx1[k] + two_inv2p * (x0[k] - x1[k]);
                xxx1[k] = pax * xx1[k] - dx * xx2[k] + two_inv2p * (x1[k] - x2[k]);
                xxy0[k] = pay * xx0[k] - dy * xx1[k]; xxy1[k] = pay * xx1[k] - dy * xx2[k];
                xxz0[k] = paz * xx0[k] - dz * xx1[k]; xxz1[k] = paz * xx1[k] - dz * xx2[k];
                xyy0[k] = pax * yy0[k] - dx * yy1[k]; xyy1[k] = pax * yy1[k] - dx * yy2[k];
                xyz0[k] = pax * yz0[k] - dx * yz1[k]; xyz1[k] = pax * yz1[k] - dx * yz2[k];
                xzz0[k] = pax * zz0[k] - dx * zz1[k]; xzz1[k] = pax * zz1[k] - dx * zz2[k];
                yyy0[k] = pay * yy0[k] - dy * yy1[k] + two_inv2p * (y0[k] - y1[k]);
                yyy1[k] = pay * yy1[k] - dy * yy2[k] + two_inv2p * (y1[k] - y2[k]);
                yyz0[k] = paz * yy0[k] - dz * yy1[k]; yyz1[k] = paz * yy1[k] - dz * yy2[k];
                yzz0[k] = pay * zz0[k] - dy * zz1[k]; yzz1[k] = pay * zz1[k] - dy * zz2[k];
                zzz0[k] = paz * zz0[k] - dz * zz1[k] + two_inv2p * (z0[k] - z1[k]);
                zzz1[k] = paz * zz1[k] - dz * zz2[k] + two_inv2p * (z1[k] - z2[k]);
                const int idx = k0 + k;
                acc[10][idx] += xxx0[k]; acc[11][idx] += xxy0[k]; acc[12][idx] += xxz0[k];
                acc[13][idx] += xyy0[k]; acc[14][idx] += xyz0[k]; acc[15][idx] += xzz0[k];
                acc[16][idx] += yyy0[k]; acc[17][idx] += yyz0[k]; acc[18][idx] += yzz0[k]; acc[19][idx] += zzz0[k];
            }
#pragma omp simd
            for (int k = 0; k < vl; k++) {
                const double dx = PCx[k], dy = PCy[k], dz = PCz[k];
                const int idx = k0 + k;
                acc[20][idx] += pax * xxx0[k] - dx * xxx1[k] + three_inv2p * (xx0[k] - xx1[k]);
                acc[21][idx] += pay * xxx0[k] - dy * xxx1[k];
                acc[22][idx] += paz * xxx0[k] - dz * xxx1[k];
                acc[23][idx] += pay * xxy0[k] - dy * xxy1[k] + inv2p * (xx0[k] - xx1[k]);
                acc[24][idx] += paz * xxy0[k] - dz * xxy1[k];
                acc[25][idx] += paz * xxz0[k] - dz * xxz1[k] + inv2p * (xx0[k] - xx1[k]);
                acc[26][idx] += pax * yyy0[k] - dx * yyy1[k];
                acc[27][idx] += pax * yyz0[k] - dx * yyz1[k];
                acc[28][idx] += pax * yzz0[k] - dx * yzz1[k];
                acc[29][idx] += pax * zzz0[k] - dx * zzz1[k];
                acc[30][idx] += pay * yyy0[k] - dy * yyy1[k] + three_inv2p * (yy0[k] - yy1[k]);
                acc[31][idx] += paz * yyy0[k] - dz * yyy1[k];
                acc[32][idx] += paz * yyz0[k] - dz * yyz1[k] + inv2p * (yy0[k] - yy1[k]);
                acc[33][idx] += pay * zzz0[k] - dy * zzz1[k];
                acc[34][idx] += paz * zzz0[k] - dz * zzz1[k] + three_inv2p * (zz0[k] - zz1[k]);
            }
        }
    }
    if (la > 2 || lb > 2) {
        const int eff_lb = swap_ab ? la : lb;
        if (eff_lb == 0) {
            double cart[15][COSX_BLK_NP];
            for (int i = 0; i < 15; i++)
                memcpy(cart[i], acc[20 + i], (size_t)ng * sizeof(double));
            c2s_2d_blk_hi(4, 0, swap_ab, ng, cart, sph_out);
        } else {
            static const int f3x[10] = { 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 };
            static const int f3y[10] = { 21, 23, 24, 26, 27, 28, 30, 31, 32, 33 };
            static const int f3z[10] = { 22, 24, 25, 27, 28, 29, 31, 32, 33, 34 };
            const double abx = swap_ab ? -pr->ABx : pr->ABx;
            const double aby = swap_ab ? -pr->ABy : pr->ABy;
            const double abz = swap_ab ? -pr->ABz : pr->ABz;
            double cart[30][COSX_BLK_NP];
            for (int ia = 0; ia < 10; ia++) {
                const double *restrict v0 = acc[10 + ia];
                const double *restrict vx = acc[f3x[ia]], *restrict vy = acc[f3y[ia]], *restrict vz = acc[f3z[ia]];
                double *restrict c0 = cart[ia * 3 + 0], *restrict c1 = cart[ia * 3 + 1], *restrict c2 = cart[ia * 3 + 2];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    c0[k] = vx[k] + abx * v0[k];
                    c1[k] = vy[k] + aby * v0[k];
                    c2[k] = vz[k] + abz * v0[k];
                }
            }
            c2s_2d_blk_hi(3, 1, swap_ab, ng, cart, sph_out);
        }
        return;
    }
    static const int d0[6] = { 4, 5, 6, 7, 8, 9 };
    static const int dx1[6] = { 10, 11, 12, 13, 14, 15 }, dy1[6] = { 11, 13, 14, 16, 17, 18 }, dz1[6] = { 12, 14, 15, 17, 18, 19 };
    static const int dxx[6] = { 20, 21, 22, 23, 24, 25 }, dxy[6] = { 21, 23, 24, 26, 27, 28 }, dxz[6] = { 22, 24, 25, 27, 28, 29 };
    static const int dyy[6] = { 23, 26, 27, 30, 31, 32 }, dyz[6] = { 24, 27, 28, 31, 32, 33 }, dzz[6] = { 25, 28, 29, 32, 33, 34 };
    double cart[36][COSX_BLK_NP];
    if (same_atm) {
        for (int ia = 0; ia < 6; ia++) {
            memcpy(cart[ia * 6 + 0], acc[dxx[ia]], (size_t)ng * sizeof(double));
            memcpy(cart[ia * 6 + 1], acc[dxy[ia]], (size_t)ng * sizeof(double));
            memcpy(cart[ia * 6 + 2], acc[dxz[ia]], (size_t)ng * sizeof(double));
            memcpy(cart[ia * 6 + 3], acc[dyy[ia]], (size_t)ng * sizeof(double));
            memcpy(cart[ia * 6 + 4], acc[dyz[ia]], (size_t)ng * sizeof(double));
            memcpy(cart[ia * 6 + 5], acc[dzz[ia]], (size_t)ng * sizeof(double));
        }
    } else {
        const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
        const double abx2 = abx * abx, aby2 = aby * aby, abz2 = abz * abz;
        const double abxy = abx * aby, abxz = abx * abz, abyz = aby * abz;
        for (int ia = 0; ia < 6; ia++) {
            const double *restrict v0 = acc[d0[ia]], *restrict vx = acc[dx1[ia]];
            const double *restrict vy = acc[dy1[ia]], *restrict vz = acc[dz1[ia]];
            const double *restrict vxx = acc[dxx[ia]], *restrict vxy = acc[dxy[ia]], *restrict vxz = acc[dxz[ia]];
            const double *restrict vyy = acc[dyy[ia]], *restrict vyz = acc[dyz[ia]], *restrict vzz = acc[dzz[ia]];
            double *restrict c0 = cart[ia * 6 + 0], *restrict c1 = cart[ia * 6 + 1], *restrict c2 = cart[ia * 6 + 2];
            double *restrict c3 = cart[ia * 6 + 3], *restrict c4 = cart[ia * 6 + 4], *restrict c5 = cart[ia * 6 + 5];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                c0[k] = vxx[k] + 2.0 * abx * vx[k] + abx2 * v0[k];
                c1[k] = vxy[k] + abx * vy[k] + aby * vx[k] + abxy * v0[k];
                c2[k] = vxz[k] + abx * vz[k] + abz * vx[k] + abxz * v0[k];
                c3[k] = vyy[k] + 2.0 * aby * vy[k] + aby2 * v0[k];
                c4[k] = vyz[k] + aby * vz[k] + abz * vy[k] + abyz * v0[k];
                c5[k] = vzz[k] + 2.0 * abz * vz[k] + abz2 * v0[k];
            }
        }
    }
    c2s_2d_blk(2, 2, ng, cart, sph_out);
}

/* SIMD-batched Obara-Saika near-field rinv for all shell pairs with la <= 4, lb <= 4. */
static void eval_rinv_os_blk(const cosx_pair_t *restrict pr, int ip0, int ip1,
    double xab, double eff_tol, int ng,
    const double *restrict Cx, const double *restrict Cy, const double *restrict Cz,
    double bx, double by, double bz, double brad, double omega, double t_asym,
    double sph_out[][COSX_BLK_NP]) {
    const double w2 = omega > 0.0 ? omega * omega : 0.0;
    const int la = pr->la, lb = pr->lb, mmax = la + lb;
    if (mmax > 4) {
        eval_rinv_os_hi_blk(pr, ip0, ip1, xab, eff_tol, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, sph_out);
        return;
    }
    if (mmax == 0) {
        eval_rinv_os_m0(pr, ip0, ip1, xab, eff_tol, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, sph_out);
    } else if (mmax == 1) {
        eval_rinv_os_m1(pr, ip0, ip1, xab, eff_tol, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, sph_out);
    } else if (mmax == 2) {
        eval_rinv_os_m2(pr, ip0, ip1, xab, eff_tol, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, sph_out);
    } else if (mmax == 3) {
        eval_rinv_os_m3(pr, ip0, ip1, xab, eff_tol, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, sph_out);
    } else {
        eval_rinv_os_m4(pr, ip0, ip1, xab, eff_tol, ng, Cx, Cy, Cz, bx, by, bz, brad, w2, t_asym, sph_out);
    }
}

typedef struct {
    double px, py, pz;
    int max_ord;
    int valid;
    double t0[COSX_BLK_NP], t1[COSX_BLK_NP], t2[COSX_BLK_NP], t3[COSX_BLK_NP];
    double t4[COSX_BLK_NP], t5[COSX_BLK_NP], t6[COSX_BLK_NP], t7[COSX_BLK_NP], t8[COSX_BLK_NP], t9[COSX_BLK_NP];
    double t10[COSX_BLK_NP], t11[COSX_BLK_NP], t12[COSX_BLK_NP], t13[COSX_BLK_NP], t14[COSX_BLK_NP];
    double t15[COSX_BLK_NP], t16[COSX_BLK_NP], t17[COSX_BLK_NP], t18[COSX_BLK_NP], t19[COSX_BLK_NP];
} cosx_mp_cache_t;

/* Dual-arch SIMD multipole contraction helpers (monopole, dipole, quadrupole, pure-quadrupole, octupole). */
static inline void cosx_mp_acc_m0(int64_t np, const double *restrict t0, double m0,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t v0 = vdupq_n_f64(m0);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            const float64x2_t a0 = vmulq_f64(v0, vld1q_f64(t0 + g));
            const float64x2_t a1 = vmulq_f64(v0, vld1q_f64(t0 + g + 2));
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            const float64x2_t a0 = vmulq_f64(v0, vld1q_f64(t0 + g));
            const float64x2_t a1 = vmulq_f64(v0, vld1q_f64(t0 + g + 2));
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            const float64x2_t a0 = vmulq_f64(v0, vld1q_f64(t0 + g));
            const float64x2_t a1 = vmulq_f64(v0, vld1q_f64(t0 + g + 2));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d v0 = _mm256_set1_pd(m0);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            const __m256d a = _mm256_mul_pd(v0, _mm256_loadu_pd(t0 + g));
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            const __m256d a = _mm256_mul_pd(v0, _mm256_loadu_pd(t0 + g));
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            const __m256d a = _mm256_mul_pd(v0, _mm256_loadu_pd(t0 + g));
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    }
#endif
    for (; g < np; g++) {
        const double aij = m0 * t0[g];
        if (do_b) yj[g] += xi[g] * aij;
        if (do_a) yi[g] += xj[g] * aij;
    }
}

static inline void cosx_mp_acc_d(int64_t np,
    const double *restrict t0, const double *restrict t1, const double *restrict t2, const double *restrict t3,
    double m0, double m1, double m2, double m3,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t v0 = vdupq_n_f64(m0), v1 = vdupq_n_f64(m1);
    const float64x2_t v2 = vdupq_n_f64(m2), v3 = vdupq_n_f64(m3);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(t0 + g)), v1, vld1q_f64(t1 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(t0 + g + 2)), v1, vld1q_f64(t1 + g + 2));
            a0 = vfmaq_f64(a0, v2, vld1q_f64(t2 + g));
            a1 = vfmaq_f64(a1, v2, vld1q_f64(t2 + g + 2));
            a0 = vfmaq_f64(a0, v3, vld1q_f64(t3 + g));
            a1 = vfmaq_f64(a1, v3, vld1q_f64(t3 + g + 2));
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(t0 + g)), v1, vld1q_f64(t1 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(t0 + g + 2)), v1, vld1q_f64(t1 + g + 2));
            a0 = vfmaq_f64(a0, v2, vld1q_f64(t2 + g));
            a1 = vfmaq_f64(a1, v2, vld1q_f64(t2 + g + 2));
            a0 = vfmaq_f64(a0, v3, vld1q_f64(t3 + g));
            a1 = vfmaq_f64(a1, v3, vld1q_f64(t3 + g + 2));
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(t0 + g)), v1, vld1q_f64(t1 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(t0 + g + 2)), v1, vld1q_f64(t1 + g + 2));
            a0 = vfmaq_f64(a0, v2, vld1q_f64(t2 + g));
            a1 = vfmaq_f64(a1, v2, vld1q_f64(t2 + g + 2));
            a0 = vfmaq_f64(a0, v3, vld1q_f64(t3 + g));
            a1 = vfmaq_f64(a1, v3, vld1q_f64(t3 + g + 2));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d v0 = _mm256_set1_pd(m0), v1 = _mm256_set1_pd(m1);
    const __m256d v2 = _mm256_set1_pd(m2), v3 = _mm256_set1_pd(m3);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v1, _mm256_loadu_pd(t1 + g), _mm256_mul_pd(v0, _mm256_loadu_pd(t0 + g)));
            a = _mm256_fmadd_pd(v2, _mm256_loadu_pd(t2 + g), a);
            a = _mm256_fmadd_pd(v3, _mm256_loadu_pd(t3 + g), a);
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v1, _mm256_loadu_pd(t1 + g), _mm256_mul_pd(v0, _mm256_loadu_pd(t0 + g)));
            a = _mm256_fmadd_pd(v2, _mm256_loadu_pd(t2 + g), a);
            a = _mm256_fmadd_pd(v3, _mm256_loadu_pd(t3 + g), a);
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v1, _mm256_loadu_pd(t1 + g), _mm256_mul_pd(v0, _mm256_loadu_pd(t0 + g)));
            a = _mm256_fmadd_pd(v2, _mm256_loadu_pd(t2 + g), a);
            a = _mm256_fmadd_pd(v3, _mm256_loadu_pd(t3 + g), a);
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    }
#endif
    for (; g < np; g++) {
        const double a = m0 * t0[g] + m1 * t1[g] + m2 * t2[g] + m3 * t3[g];
        if (do_b) yj[g] += xi[g] * a;
        if (do_a) yi[g] += xj[g] * a;
    }
}

static inline void cosx_mp_acc_q6(int64_t np,
    const double *restrict t4, const double *restrict t5, const double *restrict t6,
    const double *restrict t7, const double *restrict t8, const double *restrict t9,
    double m4, double m5, double m6, double m7, double m8, double m9,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t v4 = vdupq_n_f64(m4), v5 = vdupq_n_f64(m5), v6 = vdupq_n_f64(m6);
    const float64x2_t v7 = vdupq_n_f64(m7), v8 = vdupq_n_f64(m8), v9 = vdupq_n_f64(m9);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v4, vld1q_f64(t4 + g)), v5, vld1q_f64(t5 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v4, vld1q_f64(t4 + g + 2)), v5, vld1q_f64(t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(t6 + g + 2));
            a0 = vfmaq_f64(a0, v7, vld1q_f64(t7 + g)); a1 = vfmaq_f64(a1, v7, vld1q_f64(t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(t8 + g + 2));
            a0 = vfmaq_f64(a0, v9, vld1q_f64(t9 + g)); a1 = vfmaq_f64(a1, v9, vld1q_f64(t9 + g + 2));
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v4, vld1q_f64(t4 + g)), v5, vld1q_f64(t5 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v4, vld1q_f64(t4 + g + 2)), v5, vld1q_f64(t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(t6 + g + 2));
            a0 = vfmaq_f64(a0, v7, vld1q_f64(t7 + g)); a1 = vfmaq_f64(a1, v7, vld1q_f64(t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(t8 + g + 2));
            a0 = vfmaq_f64(a0, v9, vld1q_f64(t9 + g)); a1 = vfmaq_f64(a1, v9, vld1q_f64(t9 + g + 2));
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v4, vld1q_f64(t4 + g)), v5, vld1q_f64(t5 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v4, vld1q_f64(t4 + g + 2)), v5, vld1q_f64(t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(t6 + g + 2));
            a0 = vfmaq_f64(a0, v7, vld1q_f64(t7 + g)); a1 = vfmaq_f64(a1, v7, vld1q_f64(t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(t8 + g + 2));
            a0 = vfmaq_f64(a0, v9, vld1q_f64(t9 + g)); a1 = vfmaq_f64(a1, v9, vld1q_f64(t9 + g + 2));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d v4 = _mm256_set1_pd(m4), v5 = _mm256_set1_pd(m5), v6 = _mm256_set1_pd(m6);
    const __m256d v7 = _mm256_set1_pd(m7), v8 = _mm256_set1_pd(m8), v9 = _mm256_set1_pd(m9);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v5, _mm256_loadu_pd(t5 + g), _mm256_mul_pd(v4, _mm256_loadu_pd(t4 + g)));
            a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(t6 + g), a);
            a = _mm256_fmadd_pd(v7, _mm256_loadu_pd(t7 + g), a);
            a = _mm256_fmadd_pd(v8, _mm256_loadu_pd(t8 + g), a);
            a = _mm256_fmadd_pd(v9, _mm256_loadu_pd(t9 + g), a);
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v5, _mm256_loadu_pd(t5 + g), _mm256_mul_pd(v4, _mm256_loadu_pd(t4 + g)));
            a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(t6 + g), a);
            a = _mm256_fmadd_pd(v7, _mm256_loadu_pd(t7 + g), a);
            a = _mm256_fmadd_pd(v8, _mm256_loadu_pd(t8 + g), a);
            a = _mm256_fmadd_pd(v9, _mm256_loadu_pd(t9 + g), a);
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v5, _mm256_loadu_pd(t5 + g), _mm256_mul_pd(v4, _mm256_loadu_pd(t4 + g)));
            a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(t6 + g), a);
            a = _mm256_fmadd_pd(v7, _mm256_loadu_pd(t7 + g), a);
            a = _mm256_fmadd_pd(v8, _mm256_loadu_pd(t8 + g), a);
            a = _mm256_fmadd_pd(v9, _mm256_loadu_pd(t9 + g), a);
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    }
#endif
    for (; g < np; g++) {
        const double a = m4 * t4[g] + m5 * t5[g] + m6 * t6[g] + m7 * t7[g] + m8 * t8[g] + m9 * t9[g];
        if (do_b) yj[g] += xi[g] * a;
        if (do_a) yi[g] += xj[g] * a;
    }
}

static inline void cosx_mp_acc_q(int64_t np, const cosx_mp_cache_t *restrict mc,
    double m0, double m1, double m2, double m3, double m4, double m5, double m6, double m7, double m8, double m9,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t v0 = vdupq_n_f64(m0), v1 = vdupq_n_f64(m1), v2 = vdupq_n_f64(m2), v3 = vdupq_n_f64(m3);
    const float64x2_t v4 = vdupq_n_f64(m4), v5 = vdupq_n_f64(m5), v6 = vdupq_n_f64(m6);
    const float64x2_t v7 = vdupq_n_f64(m7), v8 = vdupq_n_f64(m8), v9 = vdupq_n_f64(m9);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g)), v1, vld1q_f64(mc->t1 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g + 2)), v1, vld1q_f64(mc->t1 + g + 2));
            float64x2_t b0 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g)), v3, vld1q_f64(mc->t3 + g));
            float64x2_t b1 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g + 2)), v3, vld1q_f64(mc->t3 + g + 2));
            a0 = vfmaq_f64(a0, v4, vld1q_f64(mc->t4 + g)); a1 = vfmaq_f64(a1, v4, vld1q_f64(mc->t4 + g + 2));
            b0 = vfmaq_f64(b0, v5, vld1q_f64(mc->t5 + g)); b1 = vfmaq_f64(b1, v5, vld1q_f64(mc->t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(mc->t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(mc->t6 + g + 2));
            b0 = vfmaq_f64(b0, v7, vld1q_f64(mc->t7 + g)); b1 = vfmaq_f64(b1, v7, vld1q_f64(mc->t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(mc->t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(mc->t8 + g + 2));
            b0 = vfmaq_f64(b0, v9, vld1q_f64(mc->t9 + g)); b1 = vfmaq_f64(b1, v9, vld1q_f64(mc->t9 + g + 2));
            a0 = vaddq_f64(a0, b0); a1 = vaddq_f64(a1, b1);
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g)), v1, vld1q_f64(mc->t1 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g + 2)), v1, vld1q_f64(mc->t1 + g + 2));
            float64x2_t b0 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g)), v3, vld1q_f64(mc->t3 + g));
            float64x2_t b1 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g + 2)), v3, vld1q_f64(mc->t3 + g + 2));
            a0 = vfmaq_f64(a0, v4, vld1q_f64(mc->t4 + g)); a1 = vfmaq_f64(a1, v4, vld1q_f64(mc->t4 + g + 2));
            b0 = vfmaq_f64(b0, v5, vld1q_f64(mc->t5 + g)); b1 = vfmaq_f64(b1, v5, vld1q_f64(mc->t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(mc->t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(mc->t6 + g + 2));
            b0 = vfmaq_f64(b0, v7, vld1q_f64(mc->t7 + g)); b1 = vfmaq_f64(b1, v7, vld1q_f64(mc->t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(mc->t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(mc->t8 + g + 2));
            b0 = vfmaq_f64(b0, v9, vld1q_f64(mc->t9 + g)); b1 = vfmaq_f64(b1, v9, vld1q_f64(mc->t9 + g + 2));
            a0 = vaddq_f64(a0, b0); a1 = vaddq_f64(a1, b1);
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g)), v1, vld1q_f64(mc->t1 + g));
            float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g + 2)), v1, vld1q_f64(mc->t1 + g + 2));
            float64x2_t b0 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g)), v3, vld1q_f64(mc->t3 + g));
            float64x2_t b1 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g + 2)), v3, vld1q_f64(mc->t3 + g + 2));
            a0 = vfmaq_f64(a0, v4, vld1q_f64(mc->t4 + g)); a1 = vfmaq_f64(a1, v4, vld1q_f64(mc->t4 + g + 2));
            b0 = vfmaq_f64(b0, v5, vld1q_f64(mc->t5 + g)); b1 = vfmaq_f64(b1, v5, vld1q_f64(mc->t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(mc->t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(mc->t6 + g + 2));
            b0 = vfmaq_f64(b0, v7, vld1q_f64(mc->t7 + g)); b1 = vfmaq_f64(b1, v7, vld1q_f64(mc->t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(mc->t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(mc->t8 + g + 2));
            b0 = vfmaq_f64(b0, v9, vld1q_f64(mc->t9 + g)); b1 = vfmaq_f64(b1, v9, vld1q_f64(mc->t9 + g + 2));
            a0 = vaddq_f64(a0, b0); a1 = vaddq_f64(a1, b1);
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d v0 = _mm256_set1_pd(m0), v1 = _mm256_set1_pd(m1), v2 = _mm256_set1_pd(m2), v3 = _mm256_set1_pd(m3);
    const __m256d v4 = _mm256_set1_pd(m4), v5 = _mm256_set1_pd(m5), v6 = _mm256_set1_pd(m6);
    const __m256d v7 = _mm256_set1_pd(m7), v8 = _mm256_set1_pd(m8), v9 = _mm256_set1_pd(m9);
    if (do_a && do_b) {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v1, _mm256_loadu_pd(mc->t1 + g), _mm256_mul_pd(v0, _mm256_loadu_pd(mc->t0 + g)));
            __m256d b = _mm256_fmadd_pd(v3, _mm256_loadu_pd(mc->t3 + g), _mm256_mul_pd(v2, _mm256_loadu_pd(mc->t2 + g)));
            a = _mm256_fmadd_pd(v4, _mm256_loadu_pd(mc->t4 + g), a); b = _mm256_fmadd_pd(v5, _mm256_loadu_pd(mc->t5 + g), b);
            a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(mc->t6 + g), a); b = _mm256_fmadd_pd(v7, _mm256_loadu_pd(mc->t7 + g), b);
            a = _mm256_fmadd_pd(v8, _mm256_loadu_pd(mc->t8 + g), a); b = _mm256_fmadd_pd(v9, _mm256_loadu_pd(mc->t9 + g), b);
            a = _mm256_add_pd(a, b);
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    } else if (do_b) {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v1, _mm256_loadu_pd(mc->t1 + g), _mm256_mul_pd(v0, _mm256_loadu_pd(mc->t0 + g)));
            __m256d b = _mm256_fmadd_pd(v3, _mm256_loadu_pd(mc->t3 + g), _mm256_mul_pd(v2, _mm256_loadu_pd(mc->t2 + g)));
            a = _mm256_fmadd_pd(v4, _mm256_loadu_pd(mc->t4 + g), a); b = _mm256_fmadd_pd(v5, _mm256_loadu_pd(mc->t5 + g), b);
            a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(mc->t6 + g), a); b = _mm256_fmadd_pd(v7, _mm256_loadu_pd(mc->t7 + g), b);
            a = _mm256_fmadd_pd(v8, _mm256_loadu_pd(mc->t8 + g), a); b = _mm256_fmadd_pd(v9, _mm256_loadu_pd(mc->t9 + g), b);
            a = _mm256_add_pd(a, b);
            _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
        }
    } else {
        for (; g + 4 <= np; g += 4) {
            __m256d a = _mm256_fmadd_pd(v1, _mm256_loadu_pd(mc->t1 + g), _mm256_mul_pd(v0, _mm256_loadu_pd(mc->t0 + g)));
            __m256d b = _mm256_fmadd_pd(v3, _mm256_loadu_pd(mc->t3 + g), _mm256_mul_pd(v2, _mm256_loadu_pd(mc->t2 + g)));
            a = _mm256_fmadd_pd(v4, _mm256_loadu_pd(mc->t4 + g), a); b = _mm256_fmadd_pd(v5, _mm256_loadu_pd(mc->t5 + g), b);
            a = _mm256_fmadd_pd(v6, _mm256_loadu_pd(mc->t6 + g), a); b = _mm256_fmadd_pd(v7, _mm256_loadu_pd(mc->t7 + g), b);
            a = _mm256_fmadd_pd(v8, _mm256_loadu_pd(mc->t8 + g), a); b = _mm256_fmadd_pd(v9, _mm256_loadu_pd(mc->t9 + g), b);
            a = _mm256_add_pd(a, b);
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
        }
    }
#endif
    for (; g < np; g++) {
        const double a = m0 * mc->t0[g] + m1 * mc->t1[g] + m2 * mc->t2[g] + m3 * mc->t3[g]
            + m4 * mc->t4[g] + m5 * mc->t5[g] + m6 * mc->t6[g] + m7 * mc->t7[g] + m8 * mc->t8[g] + m9 * mc->t9[g];
        if (do_b) yj[g] += xi[g] * a;
        if (do_a) yi[g] += xj[g] * a;
    }
}

static inline void cosx_mp_acc_o(int64_t np, const cosx_mp_cache_t *restrict mc,
    const double *restrict m, int nz2,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t v0 = vdupq_n_f64(m[0]), v1 = vdupq_n_f64(m[1]), v2 = vdupq_n_f64(m[2]), v3 = vdupq_n_f64(m[3]);
    const float64x2_t v4 = vdupq_n_f64(m[4]), v5 = vdupq_n_f64(m[5]), v6 = vdupq_n_f64(m[6]);
    const float64x2_t v7 = vdupq_n_f64(m[7]), v8 = vdupq_n_f64(m[8]), v9 = vdupq_n_f64(m[9]);
    const float64x2_t v10 = vdupq_n_f64(m[10]), v11 = vdupq_n_f64(m[11]), v12 = vdupq_n_f64(m[12]), v13 = vdupq_n_f64(m[13]);
    const float64x2_t v14 = vdupq_n_f64(m[14]), v15 = vdupq_n_f64(m[15]), v16 = vdupq_n_f64(m[16]);
    const float64x2_t v17 = vdupq_n_f64(m[17]), v18 = vdupq_n_f64(m[18]), v19 = vdupq_n_f64(m[19]);
    for (; g + 4 <= np; g += 4) {
        float64x2_t a0 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g)), v1, vld1q_f64(mc->t1 + g));
        float64x2_t a1 = vfmaq_f64(vmulq_f64(v0, vld1q_f64(mc->t0 + g + 2)), v1, vld1q_f64(mc->t1 + g + 2));
        float64x2_t b0 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g)), v3, vld1q_f64(mc->t3 + g));
        float64x2_t b1 = vfmaq_f64(vmulq_f64(v2, vld1q_f64(mc->t2 + g + 2)), v3, vld1q_f64(mc->t3 + g + 2));
        if (nz2) {
            a0 = vfmaq_f64(a0, v4, vld1q_f64(mc->t4 + g)); a1 = vfmaq_f64(a1, v4, vld1q_f64(mc->t4 + g + 2));
            b0 = vfmaq_f64(b0, v5, vld1q_f64(mc->t5 + g)); b1 = vfmaq_f64(b1, v5, vld1q_f64(mc->t5 + g + 2));
            a0 = vfmaq_f64(a0, v6, vld1q_f64(mc->t6 + g)); a1 = vfmaq_f64(a1, v6, vld1q_f64(mc->t6 + g + 2));
            b0 = vfmaq_f64(b0, v7, vld1q_f64(mc->t7 + g)); b1 = vfmaq_f64(b1, v7, vld1q_f64(mc->t7 + g + 2));
            a0 = vfmaq_f64(a0, v8, vld1q_f64(mc->t8 + g)); a1 = vfmaq_f64(a1, v8, vld1q_f64(mc->t8 + g + 2));
            b0 = vfmaq_f64(b0, v9, vld1q_f64(mc->t9 + g)); b1 = vfmaq_f64(b1, v9, vld1q_f64(mc->t9 + g + 2));
        }
        a0 = vfmaq_f64(a0, v10, vld1q_f64(mc->t10 + g)); a1 = vfmaq_f64(a1, v10, vld1q_f64(mc->t10 + g + 2));
        b0 = vfmaq_f64(b0, v11, vld1q_f64(mc->t11 + g)); b1 = vfmaq_f64(b1, v11, vld1q_f64(mc->t11 + g + 2));
        a0 = vfmaq_f64(a0, v12, vld1q_f64(mc->t12 + g)); a1 = vfmaq_f64(a1, v12, vld1q_f64(mc->t12 + g + 2));
        b0 = vfmaq_f64(b0, v13, vld1q_f64(mc->t13 + g)); b1 = vfmaq_f64(b1, v13, vld1q_f64(mc->t13 + g + 2));
        a0 = vfmaq_f64(a0, v14, vld1q_f64(mc->t14 + g)); a1 = vfmaq_f64(a1, v14, vld1q_f64(mc->t14 + g + 2));
        b0 = vfmaq_f64(b0, v15, vld1q_f64(mc->t15 + g)); b1 = vfmaq_f64(b1, v15, vld1q_f64(mc->t15 + g + 2));
        a0 = vfmaq_f64(a0, v16, vld1q_f64(mc->t16 + g)); a1 = vfmaq_f64(a1, v16, vld1q_f64(mc->t16 + g + 2));
        b0 = vfmaq_f64(b0, v17, vld1q_f64(mc->t17 + g)); b1 = vfmaq_f64(b1, v17, vld1q_f64(mc->t17 + g + 2));
        a0 = vfmaq_f64(a0, v18, vld1q_f64(mc->t18 + g)); a1 = vfmaq_f64(a1, v18, vld1q_f64(mc->t18 + g + 2));
        b0 = vfmaq_f64(b0, v19, vld1q_f64(mc->t19 + g)); b1 = vfmaq_f64(b1, v19, vld1q_f64(mc->t19 + g + 2));
        a0 = vaddq_f64(a0, b0); a1 = vaddq_f64(a1, b1);
        if (do_b) {
            vst1q_f64(yj + g, vfmaq_f64(vld1q_f64(yj + g), vld1q_f64(xi + g), a0));
            vst1q_f64(yj + g + 2, vfmaq_f64(vld1q_f64(yj + g + 2), vld1q_f64(xi + g + 2), a1));
        }
        if (do_a) {
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), vld1q_f64(xj + g), a0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), vld1q_f64(xj + g + 2), a1));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; g + 4 <= np; g += 4) {
        __m256d a = _mm256_fmadd_pd(_mm256_set1_pd(m[1]), _mm256_loadu_pd(mc->t1 + g), _mm256_mul_pd(_mm256_set1_pd(m[0]), _mm256_loadu_pd(mc->t0 + g)));
        __m256d b = _mm256_fmadd_pd(_mm256_set1_pd(m[3]), _mm256_loadu_pd(mc->t3 + g), _mm256_mul_pd(_mm256_set1_pd(m[2]), _mm256_loadu_pd(mc->t2 + g)));
        if (nz2) {
            a = _mm256_fmadd_pd(_mm256_set1_pd(m[4]), _mm256_loadu_pd(mc->t4 + g), a);
            b = _mm256_fmadd_pd(_mm256_set1_pd(m[5]), _mm256_loadu_pd(mc->t5 + g), b);
            a = _mm256_fmadd_pd(_mm256_set1_pd(m[6]), _mm256_loadu_pd(mc->t6 + g), a);
            b = _mm256_fmadd_pd(_mm256_set1_pd(m[7]), _mm256_loadu_pd(mc->t7 + g), b);
            a = _mm256_fmadd_pd(_mm256_set1_pd(m[8]), _mm256_loadu_pd(mc->t8 + g), a);
            b = _mm256_fmadd_pd(_mm256_set1_pd(m[9]), _mm256_loadu_pd(mc->t9 + g), b);
        }
        a = _mm256_fmadd_pd(_mm256_set1_pd(m[10]), _mm256_loadu_pd(mc->t10 + g), a);
        b = _mm256_fmadd_pd(_mm256_set1_pd(m[11]), _mm256_loadu_pd(mc->t11 + g), b);
        a = _mm256_fmadd_pd(_mm256_set1_pd(m[12]), _mm256_loadu_pd(mc->t12 + g), a);
        b = _mm256_fmadd_pd(_mm256_set1_pd(m[13]), _mm256_loadu_pd(mc->t13 + g), b);
        a = _mm256_fmadd_pd(_mm256_set1_pd(m[14]), _mm256_loadu_pd(mc->t14 + g), a);
        b = _mm256_fmadd_pd(_mm256_set1_pd(m[15]), _mm256_loadu_pd(mc->t15 + g), b);
        a = _mm256_fmadd_pd(_mm256_set1_pd(m[16]), _mm256_loadu_pd(mc->t16 + g), a);
        b = _mm256_fmadd_pd(_mm256_set1_pd(m[17]), _mm256_loadu_pd(mc->t17 + g), b);
        a = _mm256_fmadd_pd(_mm256_set1_pd(m[18]), _mm256_loadu_pd(mc->t18 + g), a);
        b = _mm256_fmadd_pd(_mm256_set1_pd(m[19]), _mm256_loadu_pd(mc->t19 + g), b);
        a = _mm256_add_pd(a, b);
        if (do_b) _mm256_storeu_pd(yj + g, _mm256_fmadd_pd(_mm256_loadu_pd(xi + g), a, _mm256_loadu_pd(yj + g)));
        if (do_a) _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(_mm256_loadu_pd(xj + g), a, _mm256_loadu_pd(yi + g)));
    }
#endif
    for (; g < np; g++) {
        double a = m[0] * mc->t0[g] + m[1] * mc->t1[g] + m[2] * mc->t2[g] + m[3] * mc->t3[g];
        if (nz2)
            a += m[4] * mc->t4[g] + m[5] * mc->t5[g] + m[6] * mc->t6[g]
                + m[7] * mc->t7[g] + m[8] * mc->t8[g] + m[9] * mc->t9[g];
        a += m[10] * mc->t10[g] + m[11] * mc->t11[g] + m[12] * mc->t12[g] + m[13] * mc->t13[g] + m[14] * mc->t14[g]
            + m[15] * mc->t15[g] + m[16] * mc->t16[g] + m[17] * mc->t17[g] + m[18] * mc->t18[g] + m[19] * mc->t19[g];
        if (do_b) yj[g] += xi[g] * a;
        if (do_a) yi[g] += xj[g] * a;
    }
}

static inline void cosx_os_acc_ab(int64_t np, const double *restrict aij,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj) {
    int64_t k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    for (; k + 4 <= np; k += 4) {
        const float64x2_t a0 = vld1q_f64(aij + k), a1 = vld1q_f64(aij + k + 2);
        vst1q_f64(yj + k, vfmaq_f64(vld1q_f64(yj + k), vld1q_f64(xi + k), a0));
        vst1q_f64(yj + k + 2, vfmaq_f64(vld1q_f64(yj + k + 2), vld1q_f64(xi + k + 2), a1));
        vst1q_f64(yi + k, vfmaq_f64(vld1q_f64(yi + k), vld1q_f64(xj + k), a0));
        vst1q_f64(yi + k + 2, vfmaq_f64(vld1q_f64(yi + k + 2), vld1q_f64(xj + k + 2), a1));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; k + 4 <= np; k += 4) {
        const __m256d a = _mm256_loadu_pd(aij + k);
        _mm256_storeu_pd(yj + k, _mm256_fmadd_pd(_mm256_loadu_pd(xi + k), a, _mm256_loadu_pd(yj + k)));
        _mm256_storeu_pd(yi + k, _mm256_fmadd_pd(_mm256_loadu_pd(xj + k), a, _mm256_loadu_pd(yi + k)));
    }
#endif
    for (; k < np; k++) {
        const double av = aij[k];
        yj[k] += xi[k] * av;
        yi[k] += xj[k] * av;
    }
}

static inline void cosx_os_acc_single(int64_t np, const double *restrict aij,
    const double *restrict x, double *restrict y) {
    int64_t k = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    for (; k + 4 <= np; k += 4) {
        vst1q_f64(y + k, vfmaq_f64(vld1q_f64(y + k), vld1q_f64(x + k), vld1q_f64(aij + k)));
        vst1q_f64(y + k + 2, vfmaq_f64(vld1q_f64(y + k + 2), vld1q_f64(x + k + 2), vld1q_f64(aij + k + 2)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; k + 4 <= np; k += 4)
        _mm256_storeu_pd(y + k, _mm256_fmadd_pd(_mm256_loadu_pd(x + k), _mm256_loadu_pd(aij + k), _mm256_loadu_pd(y + k)));
#endif
    for (; k < np; k++)
        y[k] += x[k] * aij[k];
}

/* Far-field contracted multipole contraction into Y with center-tensor reuse (up to octupole). */
static inline void cosx_os_acc_row3(int64_t np, const double *restrict a0, const double *restrict a1,
    const double *restrict a2, const double *restrict xi, const double *restrict x0,
    const double *restrict x1, const double *restrict x2, double *restrict yi,
    double *restrict y0, double *restrict y1, double *restrict y2, int do_a, int do_b) {
    if (do_a && do_b) {
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double xv = xi[g], v0 = a0[g], v1 = a1[g], v2 = a2[g];
            y0[g] += xv * v0;
            y1[g] += xv * v1;
            y2[g] += xv * v2;
            yi[g] += x0[g] * v0 + x1[g] * v1 + x2[g] * v2;
        }
    } else if (do_a) {
#pragma omp simd
        for (int64_t g = 0; g < np; g++)
            yi[g] += x0[g] * a0[g] + x1[g] * a1[g] + x2[g] * a2[g];
    } else {
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double xv = xi[g];
            y0[g] += xv * a0[g];
            y1[g] += xv * a1[g];
            y2[g] += xv * a2[g];
        }
    }
}

static inline void cosx_os_acc_row5(int64_t np, const double *restrict a0, const double *restrict a1,
    const double *restrict a2, const double *restrict a3, const double *restrict a4,
    const double *restrict xi, const double *restrict x0, const double *restrict x1,
    const double *restrict x2, const double *restrict x3, const double *restrict x4,
    double *restrict yi, double *restrict y0, double *restrict y1, double *restrict y2,
    double *restrict y3, double *restrict y4, int do_a, int do_b) {
    if (do_a && do_b) {
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double xv = xi[g], v0 = a0[g], v1 = a1[g], v2 = a2[g], v3 = a3[g], v4 = a4[g];
            y0[g] += xv * v0;
            y1[g] += xv * v1;
            y2[g] += xv * v2;
            y3[g] += xv * v3;
            y4[g] += xv * v4;
            yi[g] += x0[g] * v0 + x1[g] * v1 + x2[g] * v2 + x3[g] * v3 + x4[g] * v4;
        }
    } else if (do_a) {
#pragma omp simd
        for (int64_t g = 0; g < np; g++)
            yi[g] += x0[g] * a0[g] + x1[g] * a1[g] + x2[g] * a2[g] + x3[g] * a3[g] + x4[g] * a4[g];
    } else {
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double xv = xi[g];
            y0[g] += xv * a0[g];
            y1[g] += xv * a1[g];
            y2[g] += xv * a2[g];
            y3[g] += xv * a3[g];
            y4[g] += xv * a4[g];
        }
    }
}

static inline void cosx_mp_acc_m0_row3(int64_t np, const double *restrict t0,
    double c0, double c1, double c2,
    const double *restrict xi, const double *restrict x0, const double *restrict x1, const double *restrict x2,
    double *restrict yi, double *restrict y0, double *restrict y1, double *restrict y2,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const float64x2_t m0 = vdupq_n_f64(c0), m1 = vdupq_n_f64(c1), m2 = vdupq_n_f64(c2);
    for (; g + 4 <= np; g += 4) {
        const float64x2_t t_0 = vld1q_f64(t0 + g), t_1 = vld1q_f64(t0 + g + 2);
        if (do_b) {
            const float64x2_t xt0 = vmulq_f64(vld1q_f64(xi + g), t_0);
            const float64x2_t xt1 = vmulq_f64(vld1q_f64(xi + g + 2), t_1);
            vst1q_f64(y0 + g, vfmaq_f64(vld1q_f64(y0 + g), xt0, m0));
            vst1q_f64(y0 + g + 2, vfmaq_f64(vld1q_f64(y0 + g + 2), xt1, m0));
            vst1q_f64(y1 + g, vfmaq_f64(vld1q_f64(y1 + g), xt0, m1));
            vst1q_f64(y1 + g + 2, vfmaq_f64(vld1q_f64(y1 + g + 2), xt1, m1));
            vst1q_f64(y2 + g, vfmaq_f64(vld1q_f64(y2 + g), xt0, m2));
            vst1q_f64(y2 + g + 2, vfmaq_f64(vld1q_f64(y2 + g + 2), xt1, m2));
        }
        if (do_a) {
            float64x2_t s0 = vmulq_f64(vld1q_f64(x0 + g), m0);
            float64x2_t s1 = vmulq_f64(vld1q_f64(x0 + g + 2), m0);
            s0 = vfmaq_f64(s0, vld1q_f64(x1 + g), m1);
            s1 = vfmaq_f64(s1, vld1q_f64(x1 + g + 2), m1);
            s0 = vfmaq_f64(s0, vld1q_f64(x2 + g), m2);
            s1 = vfmaq_f64(s1, vld1q_f64(x2 + g + 2), m2);
            vst1q_f64(yi + g, vfmaq_f64(vld1q_f64(yi + g), s0, t_0));
            vst1q_f64(yi + g + 2, vfmaq_f64(vld1q_f64(yi + g + 2), s1, t_1));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256d m0 = _mm256_set1_pd(c0), m1 = _mm256_set1_pd(c1), m2 = _mm256_set1_pd(c2);
    for (; g + 4 <= np; g += 4) {
        const __m256d tv = _mm256_loadu_pd(t0 + g);
        if (do_b) {
            const __m256d xt = _mm256_mul_pd(_mm256_loadu_pd(xi + g), tv);
            _mm256_storeu_pd(y0 + g, _mm256_fmadd_pd(xt, m0, _mm256_loadu_pd(y0 + g)));
            _mm256_storeu_pd(y1 + g, _mm256_fmadd_pd(xt, m1, _mm256_loadu_pd(y1 + g)));
            _mm256_storeu_pd(y2 + g, _mm256_fmadd_pd(xt, m2, _mm256_loadu_pd(y2 + g)));
        }
        if (do_a) {
            __m256d sv = _mm256_mul_pd(_mm256_loadu_pd(x0 + g), m0);
            sv = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + g), m1, sv);
            sv = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + g), m2, sv);
            _mm256_storeu_pd(yi + g, _mm256_fmadd_pd(sv, tv, _mm256_loadu_pd(yi + g)));
        }
    }
#endif
    for (; g < np; g++) {
        const double tv = t0[g];
        if (do_b) {
            const double xt = xi[g] * tv;
            y0[g] += c0 * xt; y1[g] += c1 * xt; y2[g] += c2 * xt;
        }
        if (do_a)
            yi[g] += (c0 * x0[g] + c1 * x1[g] + c2 * x2[g]) * tv;
    }
}

static inline void cosx_mp_acc_d_row3(int64_t np,
    const double *restrict t0, const double *restrict t1, const double *restrict t2, const double *restrict t3,
    const double m[3][4],
    const double *restrict xi, const double *restrict x0, const double *restrict x1, const double *restrict x2,
    double *restrict yi, double *restrict y0, double *restrict y1, double *restrict y2,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    for (; g + 2 <= np; g += 2) {
        const float64x2_t vt0 = vld1q_f64(t0 + g), vt1 = vld1q_f64(t1 + g);
        const float64x2_t vt2 = vld1q_f64(t2 + g), vt3 = vld1q_f64(t3 + g);
        const float64x2_t a0 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vdupq_n_f64(m[0][0]), vt0), vdupq_n_f64(m[0][1]), vt1), vdupq_n_f64(m[0][2]), vt2), vdupq_n_f64(m[0][3]), vt3);
        const float64x2_t a1 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vdupq_n_f64(m[1][0]), vt0), vdupq_n_f64(m[1][1]), vt1), vdupq_n_f64(m[1][2]), vt2), vdupq_n_f64(m[1][3]), vt3);
        const float64x2_t a2 = vfmaq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(vdupq_n_f64(m[2][0]), vt0), vdupq_n_f64(m[2][1]), vt1), vdupq_n_f64(m[2][2]), vt2), vdupq_n_f64(m[2][3]), vt3);
        if (do_b) {
            const float64x2_t vxi = vld1q_f64(xi + g);
            vst1q_f64(y0 + g, vfmaq_f64(vld1q_f64(y0 + g), vxi, a0));
            vst1q_f64(y1 + g, vfmaq_f64(vld1q_f64(y1 + g), vxi, a1));
            vst1q_f64(y2 + g, vfmaq_f64(vld1q_f64(y2 + g), vxi, a2));
        }
        if (do_a) {
            float64x2_t vyi = vld1q_f64(yi + g);
            vyi = vfmaq_f64(vyi, vld1q_f64(x0 + g), a0);
            vyi = vfmaq_f64(vyi, vld1q_f64(x1 + g), a1);
            vyi = vfmaq_f64(vyi, vld1q_f64(x2 + g), a2);
            vst1q_f64(yi + g, vyi);
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; g + 4 <= np; g += 4) {
        const __m256d vt0 = _mm256_loadu_pd(t0 + g), vt1 = _mm256_loadu_pd(t1 + g);
        const __m256d vt2 = _mm256_loadu_pd(t2 + g), vt3 = _mm256_loadu_pd(t3 + g);
        const __m256d a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][3]), vt3, _mm256_fmadd_pd(_mm256_set1_pd(m[0][2]), vt2, _mm256_fmadd_pd(_mm256_set1_pd(m[0][1]), vt1, _mm256_mul_pd(_mm256_set1_pd(m[0][0]), vt0))));
        const __m256d a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][3]), vt3, _mm256_fmadd_pd(_mm256_set1_pd(m[1][2]), vt2, _mm256_fmadd_pd(_mm256_set1_pd(m[1][1]), vt1, _mm256_mul_pd(_mm256_set1_pd(m[1][0]), vt0))));
        const __m256d a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][3]), vt3, _mm256_fmadd_pd(_mm256_set1_pd(m[2][2]), vt2, _mm256_fmadd_pd(_mm256_set1_pd(m[2][1]), vt1, _mm256_mul_pd(_mm256_set1_pd(m[2][0]), vt0))));
        if (do_b) {
            const __m256d vxi = _mm256_loadu_pd(xi + g);
            _mm256_storeu_pd(y0 + g, _mm256_fmadd_pd(vxi, a0, _mm256_loadu_pd(y0 + g)));
            _mm256_storeu_pd(y1 + g, _mm256_fmadd_pd(vxi, a1, _mm256_loadu_pd(y1 + g)));
            _mm256_storeu_pd(y2 + g, _mm256_fmadd_pd(vxi, a2, _mm256_loadu_pd(y2 + g)));
        }
        if (do_a) {
            __m256d vyi = _mm256_loadu_pd(yi + g);
            vyi = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + g), a0, vyi);
            vyi = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + g), a1, vyi);
            vyi = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + g), a2, vyi);
            _mm256_storeu_pd(yi + g, vyi);
        }
    }
#endif
    for (; g < np; g++) {
        const double vt0 = t0[g], vt1 = t1[g], vt2 = t2[g], vt3 = t3[g];
        const double a0 = m[0][0] * vt0 + m[0][1] * vt1 + m[0][2] * vt2 + m[0][3] * vt3;
        const double a1 = m[1][0] * vt0 + m[1][1] * vt1 + m[1][2] * vt2 + m[1][3] * vt3;
        const double a2 = m[2][0] * vt0 + m[2][1] * vt1 + m[2][2] * vt2 + m[2][3] * vt3;
        if (do_b) {
            const double xv = xi[g];
            y0[g] += xv * a0; y1[g] += xv * a1; y2[g] += xv * a2;
        }
        if (do_a)
            yi[g] += x0[g] * a0 + x1[g] * a1 + x2[g] * a2;
    }
}

static inline void cosx_mp_acc_q_row3(int64_t np, const cosx_mp_cache_t *restrict mc,
    const double m[3][10],
    const double *restrict xi, const double *restrict x0, const double *restrict x1, const double *restrict x2,
    double *restrict yi, double *restrict y0, double *restrict y1, double *restrict y2,
    int do_a, int do_b) {
    int64_t g = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
    const double *const tp[10] = { mc->t0, mc->t1, mc->t2, mc->t3, mc->t4, mc->t5, mc->t6, mc->t7, mc->t8, mc->t9 };
    for (; g + 4 <= np; g += 4) {
        const float64x2_t t0a = vld1q_f64(tp[0] + g), t0b = vld1q_f64(tp[0] + g + 2);
        float64x2_t a0a = vmulq_f64(vdupq_n_f64(m[0][0]), t0a), a0b = vmulq_f64(vdupq_n_f64(m[0][0]), t0b);
        float64x2_t a1a = vmulq_f64(vdupq_n_f64(m[1][0]), t0a), a1b = vmulq_f64(vdupq_n_f64(m[1][0]), t0b);
        float64x2_t a2a = vmulq_f64(vdupq_n_f64(m[2][0]), t0a), a2b = vmulq_f64(vdupq_n_f64(m[2][0]), t0b);
        for (int c = 1; c < 10; c++) {
            const float64x2_t ta = vld1q_f64(tp[c] + g), tb = vld1q_f64(tp[c] + g + 2);
            const float64x2_t c0 = vdupq_n_f64(m[0][c]), c1 = vdupq_n_f64(m[1][c]), c2 = vdupq_n_f64(m[2][c]);
            a0a = vfmaq_f64(a0a, c0, ta); a0b = vfmaq_f64(a0b, c0, tb);
            a1a = vfmaq_f64(a1a, c1, ta); a1b = vfmaq_f64(a1b, c1, tb);
            a2a = vfmaq_f64(a2a, c2, ta); a2b = vfmaq_f64(a2b, c2, tb);
        }
        if (do_b) {
            const float64x2_t xia = vld1q_f64(xi + g), xib = vld1q_f64(xi + g + 2);
            vst1q_f64(y0 + g, vfmaq_f64(vld1q_f64(y0 + g), xia, a0a));
            vst1q_f64(y0 + g + 2, vfmaq_f64(vld1q_f64(y0 + g + 2), xib, a0b));
            vst1q_f64(y1 + g, vfmaq_f64(vld1q_f64(y1 + g), xia, a1a));
            vst1q_f64(y1 + g + 2, vfmaq_f64(vld1q_f64(y1 + g + 2), xib, a1b));
            vst1q_f64(y2 + g, vfmaq_f64(vld1q_f64(y2 + g), xia, a2a));
            vst1q_f64(y2 + g + 2, vfmaq_f64(vld1q_f64(y2 + g + 2), xib, a2b));
        }
        if (do_a) {
            float64x2_t yia = vld1q_f64(yi + g), yib = vld1q_f64(yi + g + 2);
            yia = vfmaq_f64(yia, vld1q_f64(x0 + g), a0a); yib = vfmaq_f64(yib, vld1q_f64(x0 + g + 2), a0b);
            yia = vfmaq_f64(yia, vld1q_f64(x1 + g), a1a); yib = vfmaq_f64(yib, vld1q_f64(x1 + g + 2), a1b);
            yia = vfmaq_f64(yia, vld1q_f64(x2 + g), a2a); yib = vfmaq_f64(yib, vld1q_f64(x2 + g + 2), a2b);
            vst1q_f64(yi + g, yia); vst1q_f64(yi + g + 2, yib);
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; g + 4 <= np; g += 4) {
        const __m256d vt0 = _mm256_loadu_pd(mc->t0 + g), vt1 = _mm256_loadu_pd(mc->t1 + g);
        const __m256d vt2 = _mm256_loadu_pd(mc->t2 + g), vt3 = _mm256_loadu_pd(mc->t3 + g);
        const __m256d vt4 = _mm256_loadu_pd(mc->t4 + g), vt5 = _mm256_loadu_pd(mc->t5 + g);
        const __m256d vt6 = _mm256_loadu_pd(mc->t6 + g), vt7 = _mm256_loadu_pd(mc->t7 + g);
        const __m256d vt8 = _mm256_loadu_pd(mc->t8 + g), vt9 = _mm256_loadu_pd(mc->t9 + g);
        __m256d a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][1]), vt1, _mm256_mul_pd(_mm256_set1_pd(m[0][0]), vt0));
        __m256d a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][1]), vt1, _mm256_mul_pd(_mm256_set1_pd(m[1][0]), vt0));
        __m256d a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][1]), vt1, _mm256_mul_pd(_mm256_set1_pd(m[2][0]), vt0));
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][2]), vt2, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][2]), vt2, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][2]), vt2, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][3]), vt3, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][3]), vt3, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][3]), vt3, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][4]), vt4, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][4]), vt4, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][4]), vt4, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][5]), vt5, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][5]), vt5, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][5]), vt5, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][6]), vt6, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][6]), vt6, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][6]), vt6, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][7]), vt7, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][7]), vt7, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][7]), vt7, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][8]), vt8, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][8]), vt8, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][8]), vt8, a2);
        a0 = _mm256_fmadd_pd(_mm256_set1_pd(m[0][9]), vt9, a0); a1 = _mm256_fmadd_pd(_mm256_set1_pd(m[1][9]), vt9, a1); a2 = _mm256_fmadd_pd(_mm256_set1_pd(m[2][9]), vt9, a2);
        if (do_b) {
            const __m256d vxi = _mm256_loadu_pd(xi + g);
            _mm256_storeu_pd(y0 + g, _mm256_fmadd_pd(vxi, a0, _mm256_loadu_pd(y0 + g)));
            _mm256_storeu_pd(y1 + g, _mm256_fmadd_pd(vxi, a1, _mm256_loadu_pd(y1 + g)));
            _mm256_storeu_pd(y2 + g, _mm256_fmadd_pd(vxi, a2, _mm256_loadu_pd(y2 + g)));
        }
        if (do_a) {
            __m256d vyi = _mm256_loadu_pd(yi + g);
            vyi = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + g), a0, vyi);
            vyi = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + g), a1, vyi);
            vyi = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + g), a2, vyi);
            _mm256_storeu_pd(yi + g, vyi);
        }
    }
#endif
    for (; g < np; g++) {
        const double vt0 = mc->t0[g], vt1 = mc->t1[g], vt2 = mc->t2[g], vt3 = mc->t3[g];
        const double vt4 = mc->t4[g], vt5 = mc->t5[g], vt6 = mc->t6[g], vt7 = mc->t7[g], vt8 = mc->t8[g], vt9 = mc->t9[g];
        const double a0 = m[0][0] * vt0 + m[0][1] * vt1 + m[0][2] * vt2 + m[0][3] * vt3 + m[0][4] * vt4 + m[0][5] * vt5 + m[0][6] * vt6 + m[0][7] * vt7 + m[0][8] * vt8 + m[0][9] * vt9;
        const double a1 = m[1][0] * vt0 + m[1][1] * vt1 + m[1][2] * vt2 + m[1][3] * vt3 + m[1][4] * vt4 + m[1][5] * vt5 + m[1][6] * vt6 + m[1][7] * vt7 + m[1][8] * vt8 + m[1][9] * vt9;
        const double a2 = m[2][0] * vt0 + m[2][1] * vt1 + m[2][2] * vt2 + m[2][3] * vt3 + m[2][4] * vt4 + m[2][5] * vt5 + m[2][6] * vt6 + m[2][7] * vt7 + m[2][8] * vt8 + m[2][9] * vt9;
        if (do_b) {
            const double xv = xi[g];
            y0[g] += xv * a0; y1[g] += xv * a1; y2[g] += xv * a2;
        }
        if (do_a)
            yi[g] += x0[g] * a0 + x1[g] * a1 + x2[g] * a2;
    }
}

/* Register-fused 1x1 multipole contraction when center is uncached (avoids t0..t9 stack round-trip). */
static inline void cosx_mp_1x1_direct(int64_t np, int eff_ord, double px, double py, double pz,
    const double *restrict mp, const double *restrict cx_n, const double *restrict cy_n, const double *restrict cz_n,
    const double *restrict xi, const double *restrict xj, double *restrict yi, double *restrict yj,
    int do_a, int do_b) {
    double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
    double rxv[COSX_BLK_NP], ryv[COSX_BLK_NP], rzv[COSX_BLK_NP];
#pragma omp simd
    for (int64_t g = 0; g < np; g++) {
        const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
        rxv[g] = rx; ryv[g] = ry; rzv[g] = rz;
        r2v[g] = rx * rx + ry * ry + rz * rz;
    }
    cosx_inv_sqrt_blk(np, r2v, irv);
    if (eff_ord == 0) {
        const double m0 = mp[0];
        if (m0 == 0.0) return;
        cosx_mp_acc_m0(np, irv, m0, xi, xj, yi, yj, do_a, do_b);
    } else if (eff_ord == 1) {
        const double m0 = mp[0], m1 = mp[1], m2 = mp[2], m3 = mp[3];
        if (fabs(m0) + fabs(m1) + fabs(m2) + fabs(m3) == 0.0) return;
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double ir = irv[g], ir3 = ir * ir * ir;
            const double a = m0 * ir + (m1 * rxv[g] + m2 * ryv[g] + m3 * rzv[g]) * ir3;
            if (do_b) yj[g] += xi[g] * a;
            if (do_a) yi[g] += xj[g] * a;
        }
    } else {
        const double m0 = mp[0], m1 = mp[1], m2 = mp[2], m3 = mp[3];
        const double m4 = mp[4], m5 = mp[5], m6 = mp[6], m7 = mp[7], m8 = mp[8], m9 = mp[9];
        if (fabs(m0) + fabs(m1) + fabs(m2) + fabs(m3) + fabs(m4) + fabs(m5) + fabs(m6) + fabs(m7) + fabs(m8) + fabs(m9) == 0.0)
            return;
        const double h4 = 0.5 * m4, h7 = 0.5 * m7, h9 = 0.5 * m9;
        const double t5 = 3.0 * m5, t6 = 3.0 * m6, t8 = 3.0 * m8;
        const double tr = -(h4 + h7 + h9);
        const double c4 = 3.0 * h4, c7 = 3.0 * h7, c9 = 3.0 * h9;
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double rx = rxv[g], ry = ryv[g], rz = rzv[g], r2 = r2v[g];
            const double ir = irv[g], ir2 = ir * ir, ir3 = ir * ir2, ir5 = ir3 * ir2;
            const double q2 = c4 * rx * rx + c7 * ry * ry + c9 * rz * rz + tr * r2
                + t5 * rx * ry + t6 * rx * rz + t8 * ry * rz;
            const double a = m0 * ir + (m1 * rx + m2 * ry + m3 * rz) * ir3 + q2 * ir5;
            if (do_b) yj[g] += xi[g] * a;
            if (do_a) yi[g] += xj[g] * a;
        }
    }
}

static void cosx_mp_eval_ord3(cosx_mp_cache_t *restrict mc, int same_ctr, int nsa, int nsb,
    int64_t a0, int64_t b0, double px, double py, double pz, const double *restrict mp,
    int64_t np, int do_a, int do_b, const double *restrict cx_n, const double *restrict cy_n,
    const double *restrict cz_n, const double *restrict X, double *restrict Y) {
    const int nij = nsa * nsb;
    double *restrict t0 = mc->t0, *restrict t1 = mc->t1, *restrict t2 = mc->t2, *restrict t3 = mc->t3;
    double *restrict t4 = mc->t4, *restrict t5 = mc->t5, *restrict t6 = mc->t6, *restrict t7 = mc->t7;
    double *restrict t8 = mc->t8, *restrict t9 = mc->t9;
    double *restrict t10 = mc->t10, *restrict t11 = mc->t11, *restrict t12 = mc->t12, *restrict t13 = mc->t13;
    double *restrict t14 = mc->t14, *restrict t15 = mc->t15, *restrict t16 = mc->t16, *restrict t17 = mc->t17;
    double *restrict t18 = mc->t18, *restrict t19 = mc->t19;
    if (!same_ctr || mc->max_ord < 3) {
        double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
        double rxv[COSX_BLK_NP], ryv[COSX_BLK_NP], rzv[COSX_BLK_NP];
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
            rxv[g] = rx; ryv[g] = ry; rzv[g] = rz;
            r2v[g] = rx * rx + ry * ry + rz * rz;
        }
        const double *restrict irp = same_ctr ? t0 : irv;
        if (!same_ctr) cosx_inv_sqrt_blk(np, r2v, irv);
#pragma omp simd
        for (int64_t g = 0; g < np; g++) {
            const double rx = rxv[g], ry = ryv[g], rz = rzv[g], r2 = r2v[g], ir = irp[g];
            const double ir2 = ir * ir, ir3 = ir * ir2, ir5 = ir3 * ir2, ir7 = ir5 * ir2;
            const double rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
            t0[g] = ir; t1[g] = rx * ir3; t2[g] = ry * ir3; t3[g] = rz * ir3;
            t4[g] = 0.5 * (3.0 * rx2 - r2) * ir5; t5[g] = 3.0 * rx * ry * ir5; t6[g] = 3.0 * rx * rz * ir5;
            t7[g] = 0.5 * (3.0 * ry2 - r2) * ir5; t8[g] = 3.0 * ry * rz * ir5; t9[g] = 0.5 * (3.0 * rz2 - r2) * ir5;
            t10[g] = 0.5 * (5.0 * rx2 - 3.0 * r2) * rx * ir7;
            t11[g] = 1.5 * (5.0 * rx2 - r2) * ry * ir7;
            t12[g] = 1.5 * (5.0 * rx2 - r2) * rz * ir7;
            t13[g] = 1.5 * (5.0 * ry2 - r2) * rx * ir7;
            t14[g] = 15.0 * rx * ry * rz * ir7;
            t15[g] = 1.5 * (5.0 * rz2 - r2) * rx * ir7;
            t16[g] = 0.5 * (5.0 * ry2 - 3.0 * r2) * ry * ir7;
            t17[g] = 1.5 * (5.0 * ry2 - r2) * rz * ir7;
            t18[g] = 1.5 * (5.0 * rz2 - r2) * ry * ir7;
            t19[g] = 0.5 * (5.0 * rz2 - 3.0 * r2) * rz * ir7;
        }
        mc->px = px; mc->py = py; mc->pz = pz; mc->max_ord = 3; mc->valid = 1;
    }
    for (int i = 0; i < nsa; i++) {
        const double *restrict xi = X + (a0 + i) * np;
        double *restrict yi_dst = Y + (a0 + i) * np;
        double yi_loc[COSX_BLK_NP];
        const int use_loc = (do_a && nsb > 1);
        if (use_loc) memcpy(yi_loc, yi_dst, (size_t)np * sizeof(double));
        double *restrict yi = use_loc ? yi_loc : yi_dst;
        for (int j = 0; j < nsb; j++) {
            const int ij = i * nsb + j;
            double mv[20];
            for (int c = 0; c < 20; c++) mv[c] = mp[c * nij + ij];
            const double s03 = fabs(mv[0]) + fabs(mv[1]) + fabs(mv[2]) + fabs(mv[3]);
            const double s49 = fabs(mv[4]) + fabs(mv[5]) + fabs(mv[6]) + fabs(mv[7]) + fabs(mv[8]) + fabs(mv[9]);
            const double s10 = fabs(mv[10]) + fabs(mv[11]) + fabs(mv[12]) + fabs(mv[13]) + fabs(mv[14])
                + fabs(mv[15]) + fabs(mv[16]) + fabs(mv[17]) + fabs(mv[18]) + fabs(mv[19]);
            if (s03 + s49 + s10 == 0.0) continue;
            const double *restrict xj = X + (b0 + j) * np;
            double *restrict yj = Y + (b0 + j) * np;
            if (s10 > 0.0)
                cosx_mp_acc_o(np, mc, mv, s49 > 0.0, xi, xj, yi, yj, do_a, do_b);
            else if (s49 == 0.0)
                cosx_mp_acc_d(np, t0, t1, t2, t3, mv[0], mv[1], mv[2], mv[3], xi, xj, yi, yj, do_a, do_b);
            else if (s03 == 0.0)
                cosx_mp_acc_q6(np, t4, t5, t6, t7, t8, t9, mv[4], mv[5], mv[6], mv[7], mv[8], mv[9], xi, xj, yi, yj, do_a, do_b);
            else
                cosx_mp_acc_q(np, mc, mv[0], mv[1], mv[2], mv[3], mv[4], mv[5], mv[6], mv[7], mv[8], mv[9], xi, xj, yi, yj, do_a, do_b);
        }
        if (use_loc) memcpy(yi_dst, yi_loc, (size_t)np * sizeof(double));
    }
}

static void eval_rinv_mp_acc(cosx_mp_cache_t *restrict mc, const cosx_pair_t *restrict pr,
    double px, double py, double pz, const double *restrict mp, int64_t np,
    int req_ord, int do_a, int do_b, const double *restrict cx_n, const double *restrict cy_n, const double *restrict cz_n,
    const double *restrict X, double *restrict Y) {
    const int nsa = pr->nsa, nsb = pr->nsb, nij = nsa * nsb;
    const int64_t a0 = pr->ao_a, b0 = pr->ao_b;
    const int max_l = pr->la + pr->lb;
    const int ord_lim = (mp == pr->mp || mp == pr->mp_t) ? (int)pr->mp_ord_max : 3;
    int eff_ord = req_ord < ord_lim ? req_ord : ord_lim;
    if (mp == pr->mp && pr->mp_exact && eff_ord > max_l) eff_ord = max_l;
    const int has_q2 = (eff_ord == 2);
    const int has_q3 = (eff_ord >= 3);
    const int same_ctr = (mc->valid && mc->px == px && mc->py == py && mc->pz == pz);
    if (!same_ctr && nsa == 1 && nsb == 1 && eff_ord <= 2) {
        cosx_mp_1x1_direct(np, eff_ord, px, py, pz, mp, cx_n, cy_n, cz_n,
            X + a0 * np, X + b0 * np, Y + a0 * np, Y + b0 * np, do_a, do_b);
        return;
    }
    double *restrict t0 = mc->t0, *restrict t1 = mc->t1, *restrict t2 = mc->t2, *restrict t3 = mc->t3;
    double *restrict t4 = mc->t4, *restrict t5 = mc->t5, *restrict t6 = mc->t6;
    double *restrict t7 = mc->t7, *restrict t8 = mc->t8, *restrict t9 = mc->t9;
    if (has_q3) {
        cosx_mp_eval_ord3(mc, same_ctr, nsa, nsb, a0, b0, px, py, pz, mp, np, do_a, do_b, cx_n, cy_n, cz_n, X, Y);
    } else if (has_q2) {
        if (!same_ctr || mc->max_ord < 2) {
            double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
#pragma omp simd
            for (int64_t g = 0; g < np; g++) {
                const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
                r2v[g] = rx * rx + ry * ry + rz * rz;
            }
            const double *restrict irp = same_ctr ? t0 : irv;
            if (!same_ctr)
                cosx_inv_sqrt_blk(np, r2v, irv);
#pragma omp simd
            for (int64_t g = 0; g < np; g++) {
                const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
                const double r2 = r2v[g], ir = irp[g];
                const double ir2 = ir * ir, ir3 = ir * ir2, ir5 = ir3 * ir2;
                t0[g] = ir; t1[g] = rx * ir3; t2[g] = ry * ir3; t3[g] = rz * ir3;
                t4[g] = 0.5 * (3.0 * rx * rx - r2) * ir5;
                t5[g] = 3.0 * rx * ry * ir5;
                t6[g] = 3.0 * rx * rz * ir5;
                t7[g] = 0.5 * (3.0 * ry * ry - r2) * ir5;
                t8[g] = 3.0 * ry * rz * ir5;
                t9[g] = 0.5 * (3.0 * rz * rz - r2) * ir5;
            }
            mc->px = px; mc->py = py; mc->pz = pz; mc->max_ord = 2; mc->valid = 1;
        }
        if (nsb == 3) {
            const double *restrict xb0 = X + b0 * np, *restrict xb1 = X + (b0 + 1) * np, *restrict xb2 = X + (b0 + 2) * np;
            double *restrict yb0 = Y + b0 * np, *restrict yb1 = Y + (b0 + 1) * np, *restrict yb2 = Y + (b0 + 2) * np;
            for (int i = 0; i < nsa; i++) {
                double mv[3][10];
                for (int j = 0; j < 3; j++) {
                    const int ij = i * 3 + j;
                    for (int c = 0; c < 10; c++) mv[j][c] = mp[c * nij + ij];
                }
                cosx_mp_acc_q_row3(np, mc, mv, X + (a0 + i) * np, xb0, xb1, xb2, Y + (a0 + i) * np, yb0, yb1, yb2, do_a, do_b);
            }
        } else if (nsa == 3 && nsb == 1) {
            double mv[3][10];
            for (int i = 0; i < 3; i++)
                for (int c = 0; c < 10; c++) mv[i][c] = mp[c * nij + i];
            cosx_mp_acc_q_row3(np, mc, mv, X + b0 * np, X + a0 * np, X + (a0 + 1) * np, X + (a0 + 2) * np,
                Y + b0 * np, Y + a0 * np, Y + (a0 + 1) * np, Y + (a0 + 2) * np, do_b, do_a);
        } else {
            for (int i = 0; i < nsa; i++) {
                const double *restrict xi = X + (a0 + i) * np;
                double *restrict yi_dst = Y + (a0 + i) * np;
                double yi_loc[COSX_BLK_NP];
                const int use_loc = (do_a && nsb > 1);
                if (use_loc) memcpy(yi_loc, yi_dst, (size_t)np * sizeof(double));
                double *restrict yi = use_loc ? yi_loc : yi_dst;
                for (int j = 0; j < nsb; j++) {
                    const int ij = i * nsb + j;
                    const double m0 = mp[0 * nij + ij], m1 = mp[1 * nij + ij], m2 = mp[2 * nij + ij], m3 = mp[3 * nij + ij];
                    const double m4 = mp[4 * nij + ij], m5 = mp[5 * nij + ij], m6 = mp[6 * nij + ij];
                    const double m7 = mp[7 * nij + ij], m8 = mp[8 * nij + ij], m9 = mp[9 * nij + ij];
                    const double s03 = fabs(m0) + fabs(m1) + fabs(m2) + fabs(m3);
                    const double s49 = fabs(m4) + fabs(m5) + fabs(m6) + fabs(m7) + fabs(m8) + fabs(m9);
                    if (s03 + s49 == 0.0) continue;
                    const double *restrict xj = X + (b0 + j) * np;
                    double *restrict yj = Y + (b0 + j) * np;
                    if (s49 == 0.0) {
                        cosx_mp_acc_d(np, t0, t1, t2, t3, m0, m1, m2, m3, xi, xj, yi, yj, do_a, do_b);
                    } else if (s03 == 0.0) {
                        cosx_mp_acc_q6(np, t4, t5, t6, t7, t8, t9, m4, m5, m6, m7, m8, m9, xi, xj, yi, yj, do_a, do_b);
                    } else {
                        cosx_mp_acc_q(np, mc, m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, xi, xj, yi, yj, do_a, do_b);
                    }
                }
                if (use_loc) memcpy(yi_dst, yi_loc, (size_t)np * sizeof(double));
            }
        }
    } else if (eff_ord == 1) {
        if (!same_ctr || mc->max_ord < 1) {
            double r2v[COSX_BLK_NP], irv[COSX_BLK_NP];
            const double *restrict irp = same_ctr ? t0 : irv;
            if (!same_ctr) {
#pragma omp simd
                for (int64_t g = 0; g < np; g++) {
                    const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
                    r2v[g] = rx * rx + ry * ry + rz * rz;
                }
                cosx_inv_sqrt_blk(np, r2v, irv);
            }
#pragma omp simd
            for (int64_t g = 0; g < np; g++) {
                const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
                const double ir = irp[g], ir3 = ir * ir * ir;
                t0[g] = ir; t1[g] = rx * ir3; t2[g] = ry * ir3; t3[g] = rz * ir3;
            }
            mc->px = px; mc->py = py; mc->pz = pz; mc->max_ord = 1; mc->valid = 1;
        }
        if (nsb == 3) {
            const double *restrict xb0 = X + b0 * np, *restrict xb1 = X + (b0 + 1) * np, *restrict xb2 = X + (b0 + 2) * np;
            double *restrict yb0 = Y + b0 * np, *restrict yb1 = Y + (b0 + 1) * np, *restrict yb2 = Y + (b0 + 2) * np;
            for (int i = 0; i < nsa; i++) {
                double mv[3][4];
                for (int j = 0; j < 3; j++) {
                    const int ij = i * 3 + j;
                    for (int c = 0; c < 4; c++) mv[j][c] = mp[c * nij + ij];
                }
                cosx_mp_acc_d_row3(np, t0, t1, t2, t3, mv, X + (a0 + i) * np, xb0, xb1, xb2, Y + (a0 + i) * np, yb0, yb1, yb2, do_a, do_b);
            }
        } else if (nsa == 3 && nsb == 1) {
            double mv[3][4];
            for (int i = 0; i < 3; i++)
                for (int c = 0; c < 4; c++) mv[i][c] = mp[c * nij + i];
            cosx_mp_acc_d_row3(np, t0, t1, t2, t3, mv, X + b0 * np, X + a0 * np, X + (a0 + 1) * np, X + (a0 + 2) * np,
                Y + b0 * np, Y + a0 * np, Y + (a0 + 1) * np, Y + (a0 + 2) * np, do_b, do_a);
        } else {
            for (int i = 0; i < nsa; i++) {
                const double *restrict xi = X + (a0 + i) * np;
                double *restrict yi_dst = Y + (a0 + i) * np;
                double yi_loc[COSX_BLK_NP];
                const int use_loc = (do_a && nsb > 1);
                if (use_loc) memcpy(yi_loc, yi_dst, (size_t)np * sizeof(double));
                double *restrict yi = use_loc ? yi_loc : yi_dst;
                for (int j = 0; j < nsb; j++) {
                    const int ij = i * nsb + j;
                    const double m0 = mp[0 * nij + ij], m1 = mp[1 * nij + ij], m2 = mp[2 * nij + ij], m3 = mp[3 * nij + ij];
                    const double s13 = fabs(m1) + fabs(m2) + fabs(m3);
                    if (fabs(m0) + s13 == 0.0) continue;
                    const double *restrict xj = X + (b0 + j) * np;
                    double *restrict yj = Y + (b0 + j) * np;
                    if (s13 == 0.0)
                        cosx_mp_acc_m0(np, t0, m0, xi, xj, yi, yj, do_a, do_b);
                    else
                        cosx_mp_acc_d(np, t0, t1, t2, t3, m0, m1, m2, m3, xi, xj, yi, yj, do_a, do_b);
                }
                if (use_loc) memcpy(yi_dst, yi_loc, (size_t)np * sizeof(double));
            }
        }
    } else {
        if (!same_ctr) {
            double r2v[COSX_BLK_NP];
#pragma omp simd
            for (int64_t g = 0; g < np; g++) {
                const double rx = cx_n[g] - px, ry = cy_n[g] - py, rz = cz_n[g] - pz;
                r2v[g] = rx * rx + ry * ry + rz * rz;
            }
            cosx_inv_sqrt_blk(np, r2v, t0);
            mc->px = px; mc->py = py; mc->pz = pz; mc->max_ord = 0; mc->valid = 1;
        }
        if (nsb == 3) {
            const double *restrict xb0 = X + b0 * np, *restrict xb1 = X + (b0 + 1) * np, *restrict xb2 = X + (b0 + 2) * np;
            double *restrict yb0 = Y + b0 * np, *restrict yb1 = Y + (b0 + 1) * np, *restrict yb2 = Y + (b0 + 2) * np;
            for (int i = 0; i < nsa; i++) {
                const double c0 = mp[i * 3], c1 = mp[i * 3 + 1], c2 = mp[i * 3 + 2];
                if (fabs(c0) + fabs(c1) + fabs(c2) == 0.0) continue;
                cosx_mp_acc_m0_row3(np, t0, c0, c1, c2, X + (a0 + i) * np, xb0, xb1, xb2, Y + (a0 + i) * np, yb0, yb1, yb2, do_a, do_b);
            }
        } else if (nsa == 3 && nsb == 1) {
            const double c0 = mp[0], c1 = mp[1], c2 = mp[2];
            if (fabs(c0) + fabs(c1) + fabs(c2) != 0.0)
                cosx_mp_acc_m0_row3(np, t0, c0, c1, c2, X + b0 * np, X + a0 * np, X + (a0 + 1) * np, X + (a0 + 2) * np,
                    Y + b0 * np, Y + a0 * np, Y + (a0 + 1) * np, Y + (a0 + 2) * np, do_b, do_a);
        } else {
            for (int i = 0; i < nsa; i++) {
                const double *restrict xi = X + (a0 + i) * np;
                double *restrict yi_dst = Y + (a0 + i) * np;
                double yi_loc[COSX_BLK_NP];
                const int use_loc = (do_a && nsb > 1);
                if (use_loc) memcpy(yi_loc, yi_dst, (size_t)np * sizeof(double));
                double *restrict yi = use_loc ? yi_loc : yi_dst;
                for (int j = 0; j < nsb; j++) {
                    const double m0 = mp[i * nsb + j];
                    if (m0 == 0.0) continue;
                    const double *restrict xj = X + (b0 + j) * np;
                    double *restrict yj = Y + (b0 + j) * np;
                    cosx_mp_acc_m0(np, t0, m0, xi, xj, yi, yj, do_a, do_b);
                }
                if (use_loc) memcpy(yi_dst, yi_loc, (size_t)np * sizeof(double));
            }
        }
    }
}

static const double _COSX_PAIR_TOL = 1e-12;
/* Relative overlap-eigenvalue cutoff and orthonormal grid-overlap spectral floor for symmetric COSX overlap fitting. */
static const double _COSX_OVLP_REL_TOL = 1e-12;
static const double _COSX_MORTH_FLOOR = 0.1;
/* Shell-pair and multipole screening threshold inside the COSX grid contraction. */
static const double _COSX_SCREEN_TOL = 1e-8;

/* Resolves the staged Acc2E cutoff to the pair threshold this build consumes; non-positive keeps the
 * default. Exported without a header (test_scf.c declares it extern, as test_pcm.c does for
 * gdft_smd_radius) so the pin proves the staged field reaches the engine. */
double gdft_cosx_pair_tol(const gdft_job *job) {
    return job->int_acc2e > 0.0 ? job->int_acc2e : _COSX_PAIR_TOL;
}

static void *cosx_alloc64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes ? bytes : 64))
        return NULL;
    return p;
}

static void *cosx_zalloc64(size_t bytes) {
    void *p = cosx_alloc64(bytes);
    if (p && bytes)
        memset(p, 0, bytes);
    return p;
}

/* Pure-C11 thread-safe micro-kernels so OpenMP parallel COSX blocks never serialize when BLAS lacks set_threads. */
static void cosx_dgemm_tn(int64_t n, int64_t np, int64_t na, const double *restrict D_sub,
    const double *restrict F, int64_t ldf, double *restrict X) {
    memset(X, 0, (size_t)(n * np) * sizeof(double));
    int64_t k = 0;
    for (; k + 4 <= na; k += 4) {
        const double *restrict d0 = D_sub + (k + 0) * n;
        const double *restrict d1 = D_sub + (k + 1) * n;
        const double *restrict d2 = D_sub + (k + 2) * n;
        const double *restrict d3 = D_sub + (k + 3) * n;
        const double *restrict f0 = F + (k + 0) * ldf;
        const double *restrict f1 = F + (k + 1) * ldf;
        const double *restrict f2 = F + (k + 2) * ldf;
        const double *restrict f3 = F + (k + 3) * ldf;
        for (int64_t mu = 0; mu < n; mu++) {
            const double a0 = d0[mu], a1 = d1[mu], a2 = d2[mu], a3 = d3[mu];
            if (fabs(a0) + fabs(a1) + fabs(a2) + fabs(a3) < _COSX_D_TINY)
                continue;
            double *restrict xm = X + mu * np;
#pragma omp simd
            for (int64_t g = 0; g < np; g++)
                xm[g] += a0 * f0[g] + a1 * f1[g] + a2 * f2[g] + a3 * f3[g];
        }
    }
    for (; k < na; k++) {
        const double *restrict dk = D_sub + k * n;
        const double *restrict fk = F + k * ldf;
        for (int64_t mu = 0; mu < n; mu++) {
            const double d = dk[mu];
            if (fabs(d) < _COSX_D_TINY)
                continue;
            double *restrict xm = X + mu * np;
#pragma omp simd
            for (int64_t g = 0; g < np; g++)
                xm[g] += d * fk[g];
        }
    }
}

static inline void cosx_dot2x2(int64_t np, const double *restrict f0, const double *restrict f1,
    const double *restrict y0, const double *restrict y1,
    double *c00, double *c01, double *c10, double *c11) {
#if defined(__ARM_NEON) && defined(__aarch64__)
    float64x2_t v00 = vdupq_n_f64(0.0), v01 = vdupq_n_f64(0.0);
    float64x2_t v10 = vdupq_n_f64(0.0), v11 = vdupq_n_f64(0.0);
    int64_t g = 0;
    for (; g + 2 <= np; g += 2) {
        const float64x2_t a0 = vld1q_f64(f0 + g);
        const float64x2_t a1 = vld1q_f64(f1 + g);
        const float64x2_t b0 = vld1q_f64(y0 + g);
        const float64x2_t b1 = vld1q_f64(y1 + g);
        v00 = vfmaq_f64(v00, a0, b0);
        v01 = vfmaq_f64(v01, a0, b1);
        v10 = vfmaq_f64(v10, a1, b0);
        v11 = vfmaq_f64(v11, a1, b1);
    }
    double s00 = vaddvq_f64(v00), s01 = vaddvq_f64(v01);
    double s10 = vaddvq_f64(v10), s11 = vaddvq_f64(v11);
    for (; g < np; g++) {
        s00 += f0[g] * y0[g]; s01 += f0[g] * y1[g];
        s10 += f1[g] * y0[g]; s11 += f1[g] * y1[g];
    }
    *c00 = s00; *c01 = s01; *c10 = s10; *c11 = s11;
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d v00 = _mm256_setzero_pd(), v01 = _mm256_setzero_pd();
    __m256d v10 = _mm256_setzero_pd(), v11 = _mm256_setzero_pd();
    int64_t g = 0;
    for (; g + 4 <= np; g += 4) {
        const __m256d a0 = _mm256_loadu_pd(f0 + g);
        const __m256d a1 = _mm256_loadu_pd(f1 + g);
        const __m256d b0 = _mm256_loadu_pd(y0 + g);
        const __m256d b1 = _mm256_loadu_pd(y1 + g);
        v00 = _mm256_fmadd_pd(a0, b0, v00);
        v01 = _mm256_fmadd_pd(a0, b1, v01);
        v10 = _mm256_fmadd_pd(a1, b0, v10);
        v11 = _mm256_fmadd_pd(a1, b1, v11);
    }
    double t00[4], t01[4], t10[4], t11[4];
    _mm256_storeu_pd(t00, v00); _mm256_storeu_pd(t01, v01);
    _mm256_storeu_pd(t10, v10); _mm256_storeu_pd(t11, v11);
    double s00 = t00[0] + t00[1] + t00[2] + t00[3];
    double s01 = t01[0] + t01[1] + t01[2] + t01[3];
    double s10 = t10[0] + t10[1] + t10[2] + t10[3];
    double s11 = t11[0] + t11[1] + t11[2] + t11[3];
    for (; g < np; g++) {
        s00 += f0[g] * y0[g]; s01 += f0[g] * y1[g];
        s10 += f1[g] * y0[g]; s11 += f1[g] * y1[g];
    }
    *c00 = s00; *c01 = s01; *c10 = s10; *c11 = s11;
#else
    double s00 = 0.0, s01 = 0.0, s10 = 0.0, s11 = 0.0;
#pragma omp simd reduction(+ : s00, s01, s10, s11)
    for (int64_t g = 0; g < np; g++) {
        const double a0 = f0[g], a1 = f1[g], b0 = y0[g], b1 = y1[g];
        s00 += a0 * b0; s01 += a0 * b1;
        s10 += a1 * b0; s11 += a1 * b1;
    }
    *c00 = s00; *c01 = s01; *c10 = s10; *c11 = s11;
#endif
}

static void cosx_dgemm_nt(int64_t na, int64_t n, int64_t np, const double *restrict F, int64_t ldf,
    const double *restrict Y, double beta, double *restrict K_sub, int32_t *restrict nz_idx) {
    if (beta == 0.0)
        memset(K_sub, 0, (size_t)(na * n) * sizeof(double));
    int64_t nz_cnt = 0;
    for (int64_t nu = 0; nu < n; nu++) {
        const double *restrict yn = Y + nu * np;
        double y2 = 0.0;
#pragma omp simd reduction(+ : y2)
        for (int64_t g = 0; g < np; g++)
            y2 += yn[g] * yn[g];
        if (y2 > 0.0)
            nz_idx[nz_cnt++] = (int32_t)nu;
    }
    int64_t mu = 0;
    for (; mu + 2 <= na; mu += 2) {
        const double *restrict f0 = F + (mu + 0) * ldf;
        const double *restrict f1 = F + (mu + 1) * ldf;
        double *restrict k0 = K_sub + (mu + 0) * n;
        double *restrict k1 = K_sub + (mu + 1) * n;
        int64_t j = 0;
        for (; j + 2 <= nz_cnt; j += 2) {
            const int64_t nu0 = (int64_t)nz_idx[j + 0];
            const int64_t nu1 = (int64_t)nz_idx[j + 1];
            double c00, c01, c10, c11;
            cosx_dot2x2(np, f0, f1, Y + nu0 * np, Y + nu1 * np, &c00, &c01, &c10, &c11);
            k0[nu0] += c00; k0[nu1] += c01;
            k1[nu0] += c10; k1[nu1] += c11;
        }
        for (; j < nz_cnt; j++) {
            const int64_t nu = (int64_t)nz_idx[j];
            const double *restrict yn = Y + nu * np;
            double c0 = 0.0, c1 = 0.0;
#pragma omp simd reduction(+ : c0, c1)
            for (int64_t g = 0; g < np; g++) {
                c0 += f0[g] * yn[g];
                c1 += f1[g] * yn[g];
            }
            k0[nu] += c0; k1[nu] += c1;
        }
    }
    for (; mu < na; mu++) {
        const double *restrict fm = F + mu * ldf;
        double *restrict km = K_sub + mu * n;
        for (int64_t j = 0; j < nz_cnt; j++) {
            const int64_t nu = (int64_t)nz_idx[j];
            const double *restrict yn = Y + nu * np;
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (int64_t g = 0; g < np; g++)
                s += fm[g] * yn[g];
            km[nu] += s;
        }
    }
}

/* Build symmetric overlap-fitting matrix Q = S^{1/2} (S^{-1/2} M S^{-1/2})^{-1/2} S^{-1/2} on grid. */
/* Return cached AO values for block blk, or evaluate on the fly when grid->offs[blk] < 0 (_XC_CACHE_BUDGET overflow). */
static const double *cosx_blk_phi(const gdft_xcbas *restrict xb, const gdft_xcgrid *restrict grid,
    int64_t blk, int64_t na, int64_t np, const int64_t *restrict fns,
    int64_t *restrict shs_tmp, int64_t *restrict geom_tmp, double *restrict pts_soa,
    double *restrict raw_tmp, double *restrict phi_buf) {
    if (grid->cache && grid->offs[blk] >= 0)
        return grid->cache + grid->offs[blk];
    if (!xb || !shs_tmp || !geom_tmp || !pts_soa || !raw_tmp || !phi_buf)
        return NULL;
    int64_t nsh = 0, ngeom = 0, fi = 0;
    int64_t s0 = 0, hi = xb->nshell;
    if (na > 0) {
        const int64_t first = fns[0];
        while (s0 < hi) {
            const int64_t mid = s0 + (hi - s0) / 2;
            if (xb->fn0[mid] + xb->nfn[mid] <= first)
                s0 = mid + 1;
            else
                hi = mid;
        }
    }
    for (int64_t s = s0; s < xb->nshell && fi < na; s++) {
        const int64_t f0 = xb->fn0[s], nf = xb->nfn[s], f1 = f0 + nf;
        if (fns[fi] < f1) {
            shs_tmp[nsh++] = s;
            for (int64_t f = 0; f < nf; f++)
                geom_tmp[ngeom++] = f0 + f;
            while (fi < na && fns[fi] < f1)
                fi++;
        }
    }
    if (!nsh || !ngeom)
        return NULL;
    const double *pts = grid->pts + 3 * grid->blks[blk];
    for (int64_t p = 0; p < np; p++) {
        pts_soa[0 * np + p] = pts[3 * p + 0];
        pts_soa[1 * np + p] = pts[3 * p + 1];
        pts_soa[2 * np + p] = pts[3 * p + 2];
    }
    double *dst = (ngeom == na) ? phi_buf : raw_tmp;
    if (gdft_xc_bas_eval(xb, pts_soa, np, np, 0, shs_tmp, nsh, ngeom, 1, dst) != 0)
        return NULL;
    if (ngeom != na) {
        int64_t gi = 0;
        for (int64_t k = 0; k < na; k++) {
            const int64_t want = fns[k];
            while (gi < ngeom && geom_tmp[gi] < want)
                gi++;
            memcpy(phi_buf + k * np, raw_tmp + gi * np, (size_t)np * sizeof(double));
        }
    }
    return phi_buf;
}

static int cosx_build_qmat(int64_t n, const gdft_blas *restrict bl, const gdft_xcbas *restrict xcbas,
    const gdft_xcgrid *restrict grid, const double *S_d, int nthreads, double *Q) {
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    const int nth = nthreads > 1 ? nthreads : 1;
    const int use_blas = (bl->set_threads || nth <= 1 || gdft_blas_single_thr());
    int64_t max_na = 1, max_np = 1;
    int any_uncached = 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        if (grid->act[blk] > max_na)
            max_na = grid->act[blk];
        const int64_t bnp = grid->blks[blk + 1] - grid->blks[blk];
        if (bnp > max_np)
            max_np = bnp;
        if (grid->act[blk] > 0 && (!grid->cache || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    if (any_uncached && !xcbas) {
        gdft_arena_free(mark);
        return 1;
    }
    double *M = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!M) {
        gdft_arena_free(mark);
        return 1;
    }
    const gdft_mark mmark = gdft_arena_mark();
    const size_t nn_pad = gdft_rows((size_t)nn);
    double *M_parts = (nth > 1) ? gdft_take_zeros((size_t)(nth - 1) * nn_pad * sizeof(double)) : NULL;
    if (nth > 1 && !M_parts) {
        gdft_arena_free(mark);
        return 1;
    }
    const int saved_thr = bl->get_threads ? bl->get_threads() : 0;
    if (use_blas && bl->set_threads && nth > 1)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        const gdft_mark tmark = gdft_arena_mark();
        const int tid = thr_idx();
        double *M_mine = (tid == 0) ? M : (M_parts + (size_t)(tid - 1) * nn_pad);
        double *sw = gdft_take((size_t)max_np * sizeof(double));
        double *F = gdft_take((size_t)(max_na * max_np) * sizeof(double));
        double *loc = gdft_take((size_t)(max_na * max_na) * sizeof(double));
        int64_t *shs_tmp = any_uncached ? gdft_take((size_t)(xcbas->nshell > 0 ? xcbas->nshell : 1) * sizeof(int64_t)) : NULL;
        int64_t *geom_tmp = any_uncached ? gdft_take((size_t)(n > 0 ? n : 1) * sizeof(int64_t)) : NULL;
        double *pts_soa = any_uncached ? gdft_take((size_t)(3 * max_np) * sizeof(double)) : NULL;
        double *raw_tmp = any_uncached ? gdft_take((size_t)(n * max_np) * sizeof(double)) : NULL;
        double *phi_buf = any_uncached ? gdft_take((size_t)(max_na * max_np) * sizeof(double)) : NULL;
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            const int64_t na = grid->act[blk], np = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np || !sw || !F || !loc)
                continue;
            const int64_t h0 = grid->blks[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            const double *phi = cosx_blk_phi(xcbas, grid, blk, na, np, fns, shs_tmp, geom_tmp, pts_soa, raw_tmp, phi_buf);
            if (!phi)
                continue;
#pragma omp simd
            for (int64_t p = 0; p < np; p++)
                sw[p] = sqrt(grid->wts[h0 + p]);
            for (int64_t mu = 0; mu < na; mu++) {
                const double *restrict pm = phi + mu * np;
                double *restrict fm = F + mu * np;
#pragma omp simd
                for (int64_t p = 0; p < np; p++)
                    fm[p] = sw[p] * pm[p];
            }
            bl->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, na, np, 1.0, F, np, 0.0, loc, na);
            for (int64_t i = 0; i < na; i++) {
                const int64_t gi = fns[i];
                double *restrict mrow = M_mine + gi * n;
                const double *restrict lrow = loc + i * na;
                for (int64_t j = 0; j <= i; j++)
                    mrow[fns[j]] += lrow[j];
            }
        }
        gdft_arena_free(tmark);
    }
    if (use_blas && bl->set_threads && saved_thr > 0 && nth > 1)
        bl->set_threads(saved_thr);
    for (int t = 1; t < nth; t++) {
        const double *restrict mp_t = M_parts + (size_t)(t - 1) * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            M[e] += mp_t[e];
    }
    gdft_arena_free(mmark);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++)
            M[j * n + i] = M[i * n + j];
    int rc_eig = 0;
    double *U_s = gdft_take((size_t)nn * sizeof(double));
    double *lam_s = gdft_take((size_t)n * sizeof(double));
    double *X_s = gdft_take((size_t)nn * sizeof(double));
    double *Y_s = gdft_take((size_t)nn * sizeof(double));
    double *T_s = gdft_take((size_t)nn * sizeof(double));
    double *M_o = gdft_take((size_t)nn * sizeof(double));
    double *sig_m = gdft_take((size_t)n * sizeof(double));
    if (!U_s || !lam_s || !X_s || !Y_s || !T_s || !M_o || !sig_m) {
        gdft_arena_free(mark);
        return 1;
    }
    memcpy(U_s, S_d, (size_t)nn * sizeof(double));
    rc_eig = gdft_eigh(bl, n, U_s, lam_s);
    int64_t nkeep = 0;
    if (!rc_eig) {
        const double lmax = lam_s[n - 1] > 0.0 ? lam_s[n - 1] : 1.0;
        const double lcut = _COSX_OVLP_REL_TOL * lmax;
        int64_t k0 = 0;
        while (k0 < n && lam_s[k0] <= lcut)
            k0++;
        nkeep = n - k0;
        if (nkeep <= 0)
            rc_eig = 1;
        else {
            for (int64_t c = 0; c < nkeep; c++) {
                const double ev = lam_s[k0 + c];
                const double s_ev = sqrt(ev), inv_s = 1.0 / s_ev;
                const double *ucol = U_s + (k0 + c) * n;
                for (int64_t r = 0; r < n; r++) {
                    X_s[r * nkeep + c] = ucol[r] * inv_s;
                    Y_s[r * nkeep + c] = ucol[r] * s_ev;
                }
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nkeep, n, 1.0, M, n, X_s, nkeep, 0.0, T_s, nkeep);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nkeep, nkeep, n, 1.0, X_s, nkeep, T_s, nkeep, 0.0, M_o, nkeep);
            rc_eig = gdft_eigh(bl, nkeep, M_o, sig_m);
        }
    }
    if (!rc_eig) {
        double *V_scl = M;
        for (int64_t c = 0; c < nkeep; c++) {
            const double se = sig_m[c] > _COSX_MORTH_FLOOR ? sig_m[c] : _COSX_MORTH_FLOOR;
            const double isq = 1.0 / sqrt(se);
            const double *restrict vrow = M_o + c * nkeep;
            double *restrict drow = V_scl + c * nkeep;
            for (int64_t r = 0; r < nkeep; r++)
                drow[r] = vrow[r] * isq;
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nkeep, nkeep, nkeep, 1.0, M_o, nkeep, V_scl, nkeep, 0.0, U_s, nkeep);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nkeep, nkeep, 1.0, Y_s, nkeep, U_s, nkeep, 0.0, T_s, nkeep);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nkeep, 1.0, T_s, nkeep, X_s, nkeep, 0.0, Q, n);
    }
    gdft_arena_free(mark);
    return rc_eig;
}

int gdft_cosx_regrid(gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_xcgrid *restrict grid,
    const double *S_d, int nthreads) {
    GDFT_SPAN_FN("ints");
    if (!cx || !cx->qmat || !bl || !grid || !S_d)
        return 1;
    const cosx_table_t *tbl = (const cosx_table_t *)cx->pairs;
    return cosx_build_qmat(cx->n, bl, (tbl && tbl->has_xcbas) ? &tbl->xcbas : NULL, grid, S_d, nthreads, cx->qmat);
}

static int cosx_pair_cmp(const void *pa, const void *pb) {
    const cosx_pair_t *a = (const cosx_pair_t *)pa;
    const cosx_pair_t *b = (const cosx_pair_t *)pb;
    if (a->atom_a != b->atom_a) return a->atom_a < b->atom_a ? -1 : 1;
    if (a->atom_b != b->atom_b) return a->atom_b < b->atom_b ? -1 : 1;
    const int la_s = a->la + a->lb, lb_s = b->la + b->lb;
    if (la_s != lb_s) return la_s > lb_s ? -1 : 1;
    if (a->sh_a != b->sh_a) return a->sh_a < b->sh_a ? -1 : 1;
    return a->sh_b < b->sh_b ? -1 : (a->sh_b > b->sh_b ? 1 : 0);
}

static int64_t cosx_build_cand_pairs(const int *restrict atm, const int *restrict bas, int nbas,
    const double *restrict env, const double *restrict schwarz, double ptol,
    int32_t **out_a, int32_t **out_b) {
    const double log_cut = -log(ptol > 1e-16 ? ptol : 1e-16) + 4.0;
    const double r_cap = 16.0, h = 2.0 * r_cap, inv_h = 1.0 / h;
    double *sh_r = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
    int64_t *cx_s = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int64_t));
    int64_t *cy_s = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int64_t));
    int64_t *cz_s = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int64_t));
    int32_t *s_next = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
    int32_t *diff_sh = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
    uint64_t nbits = 8;
    while (((uint64_t)1ULL << nbits) < (uint64_t)(4 * (nbas > 1 ? nbas : 1)))
        nbits++;
    const uint64_t nbuck = (uint64_t)1ULL << nbits, mask = nbuck - 1ULL;
    int32_t *s_head = gdft_take((size_t)nbuck * sizeof(int32_t));
    if (!sh_r || !cx_s || !cy_s || !cz_s || !s_next || !diff_sh || !s_head)
        return -1;
    int64_t ndiff = 0;
    for (uint64_t bk = 0; bk < nbuck; bk++)
        s_head[bk] = -1;
    for (int a = 0; a < nbas; a++) {
        const int *ba = bas + a * BAS_SLOTS;
        const double *ea = env + ba[PTR_EXP];
        double amin = ea[0];
        for (int k = 1; k < ba[NPRIM_OF]; k++)
            if (ea[k] < amin) amin = ea[k];
        const double ra = (amin > 1e-8) ? sqrt(log_cut / amin) : 32.0;
        sh_r[a] = ra;
        if (ra > r_cap)
            diff_sh[ndiff++] = a;
        const double *A = env + atm[ba[ATOM_OF] * ATM_SLOTS + PTR_COORD];
        cx_s[a] = (int64_t)floor(A[0] * inv_h);
        cy_s[a] = (int64_t)floor(A[1] * inv_h);
        cz_s[a] = (int64_t)floor(A[2] * inv_h);
        if (ra <= r_cap) {
            const uint64_t hv = ((uint64_t)cx_s[a] * 73856093ULL ^ (uint64_t)cy_s[a] * 19349663ULL ^ (uint64_t)cz_s[a] * 83492791ULL) & mask;
            s_next[a] = s_head[hv];
            s_head[hv] = a;
        }
    }
    int64_t cap = 0;
    int32_t *cand_a = NULL, *cand_b = NULL;
    for (int pass = 0; pass < 2; pass++) {
        int64_t pos = 0;
        if (pass == 1) {
            cand_a = gdft_take((size_t)(cap ? cap : 1) * sizeof(int32_t));
            cand_b = gdft_take((size_t)(cap ? cap : 1) * sizeof(int32_t));
            if (!cand_a || !cand_b)
                return -1;
        }
        for (int a = 0; a < nbas; a++) {
            if (sh_r[a] > r_cap) {
                for (int b = a; b < nbas; b++) {
                    if (schwarz[a * nbas + b] > ptol) {
                        if (pass == 1) { cand_a[pos] = a; cand_b[pos] = b; }
                        pos++;
                    }
                }
            } else {
                for (int64_t dx = -1; dx <= 1; dx++)
                    for (int64_t dy = -1; dy <= 1; dy++)
                        for (int64_t dz = -1; dz <= 1; dz++) {
                            const uint64_t hv = ((uint64_t)(cx_s[a] + dx) * 73856093ULL
                                ^ (uint64_t)(cy_s[a] + dy) * 19349663ULL ^ (uint64_t)(cz_s[a] + dz) * 83492791ULL) & mask;
                            for (int32_t b = s_head[hv]; b >= 0; b = s_next[b]) {
                                if (b < a || cx_s[b] != cx_s[a] + dx || cy_s[b] != cy_s[a] + dy || cz_s[b] != cz_s[a] + dz)
                                    continue;
                                if (schwarz[a * nbas + b] > ptol) {
                                    if (pass == 1) { cand_a[pos] = a; cand_b[pos] = b; }
                                    pos++;
                                }
                            }
                        }
                for (int64_t di = 0; di < ndiff; di++) {
                    const int b = diff_sh[di];
                    if (b > a && schwarz[a * nbas + b] > ptol) {
                        if (pass == 1) { cand_a[pos] = a; cand_b[pos] = b; }
                        pos++;
                    }
                }
            }
        }
        if (pass == 0)
            cap = pos;
    }
    *out_a = cand_a;
    *out_b = cand_b;
    return cap;
}

static inline int cosx_mp_ncomp(int ord) {
    return ord == 0 ? 1 : (ord == 1 ? 4 : (ord == 2 ? 10 : 20));
}

static void cosx_accum_cart_mp(int la, int lb, int nca, int ncb, int cnt,
    const cosx_prim_t *restrict pbuf, const double *restrict A, const double *restrict B,
    double ox, double oy, double oz, double *restrict cm) {
    const int ncc = nca * ncb;
    memset(cm, 0, (size_t)(20 * ncc) * sizeof(double));
    for (int k = 0; k < cnt; k++) {
        const double pv = pbuf[k].p;
        const double kw = pbuf[k].fac / (2.0 * _COSX_PI * pbuf[k].inv_p);
        for (int ia = 0; ia < nca; ia++) {
            const int *ea_c = _COSX_CART[la][ia];
            for (int jb = 0; jb < ncb; jb++) {
                const int *eb_c = _COSX_CART[lb][jb];
                double vx[4], vy[4], vz[4];
                moment_1d(ea_c[0], eb_c[0], pv, pbuf[k].Px, A[0], B[0], ox, vx);
                moment_1d(ea_c[1], eb_c[1], pv, pbuf[k].Py, A[1], B[1], oy, vy);
                moment_1d(ea_c[2], eb_c[2], pv, pbuf[k].Pz, A[2], B[2], oz, vz);
                const int ij = ia * ncb + jb;
                cm[0 * ncc + ij] += kw * vx[0] * vy[0] * vz[0];
                cm[1 * ncc + ij] += kw * vx[1] * vy[0] * vz[0];
                cm[2 * ncc + ij] += kw * vx[0] * vy[1] * vz[0];
                cm[3 * ncc + ij] += kw * vx[0] * vy[0] * vz[1];
                cm[4 * ncc + ij] += kw * vx[2] * vy[0] * vz[0];
                cm[5 * ncc + ij] += kw * vx[1] * vy[1] * vz[0];
                cm[6 * ncc + ij] += kw * vx[1] * vy[0] * vz[1];
                cm[7 * ncc + ij] += kw * vx[0] * vy[2] * vz[0];
                cm[8 * ncc + ij] += kw * vx[0] * vy[1] * vz[1];
                cm[9 * ncc + ij] += kw * vx[0] * vy[0] * vz[2];
                cm[10 * ncc + ij] += kw * vx[3] * vy[0] * vz[0];
                cm[11 * ncc + ij] += kw * vx[2] * vy[1] * vz[0];
                cm[12 * ncc + ij] += kw * vx[2] * vy[0] * vz[1];
                cm[13 * ncc + ij] += kw * vx[1] * vy[2] * vz[0];
                cm[14 * ncc + ij] += kw * vx[1] * vy[1] * vz[1];
                cm[15 * ncc + ij] += kw * vx[1] * vy[0] * vz[2];
                cm[16 * ncc + ij] += kw * vx[0] * vy[3] * vz[0];
                cm[17 * ncc + ij] += kw * vx[0] * vy[2] * vz[1];
                cm[18 * ncc + ij] += kw * vx[0] * vy[1] * vz[2];
                cm[19 * ncc + ij] += kw * vx[0] * vy[0] * vz[3];
            }
        }
    }
}

static void cosx_init_pair_mp(cosx_pair_t *restrict pr, const double *restrict A, const double *restrict B,
    double ab2, int same_atom, double *restrict mp, double *restrict mp_m) {
    const int la = pr->la, lb = pr->lb, nca = pr->nca, ncb = pr->ncb;
    const int nsa = pr->nsa, nsb = pr->nsb, nij = nsa * nsb, ncc = nca * ncb, cnt = pr->nprim;
    const cosx_prim_t *pbuf = pr->prims;
    double cm[20 * 225];
    double sph_all[20 * 81];
    cosx_accum_cart_mp(la, lb, nca, ncb, cnt, pbuf, A, B, pr->Px, pr->Py, pr->Pz, cm);
    const int ncomp = cosx_mp_ncomp(pr->mp_ord_max);
    for (int comp = 0; comp < 20; comp++)
        c2s_2d(la, lb, cm + comp * ncc, sph_all + comp * nij);
    memcpy(mp, sph_all, (size_t)(ncomp * nij) * sizeof(double));
    double qm = 0.0, dm = 0.0, m2m = 0.0, m3m = 0.0;
    for (int ij = 0; ij < nij; ij++) {
        const double aq = fabs(sph_all[0 * nij + ij]);
        const double ad = fabs(sph_all[1 * nij + ij]) + fabs(sph_all[2 * nij + ij]) + fabs(sph_all[3 * nij + ij]);
        const double am2 = fabs(sph_all[4 * nij + ij]) + fabs(sph_all[5 * nij + ij]) + fabs(sph_all[6 * nij + ij])
            + fabs(sph_all[7 * nij + ij]) + fabs(sph_all[8 * nij + ij]) + fabs(sph_all[9 * nij + ij]);
        double am3 = 0.0;
        for (int c = 10; c < 20; c++)
            am3 += fabs(sph_all[c * nij + ij]);
        if (aq > qm) qm = aq;
        if (ad > dm) dm = ad;
        if (am2 > m2m) m2m = am2;
        if (am3 > m3m) m3m = am3;
    }
    pr->qmax = qm;
    pr->dmax = dm;
    pr->m2max = m2m;
    double r_far = 0.0, max_ext = 0.0, max_dp = 0.0, max_sip20 = 0.0;
    for (int k = 0; k < cnt; k++) {
        const double dpx = pbuf[k].Px - pr->Px, dpy = pbuf[k].Py - pr->Py, dpz = pbuf[k].Pz - pr->Pz;
        const double dp = sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
        const double sip20 = sqrt((la + lb >= 5 ? 32.0 : 20.0) * pbuf[k].inv_p);
        const double rf = dp + sip20;
        if (rf > r_far) r_far = rf;
        if (dp > max_dp) max_dp = dp;
        if (sip20 > max_sip20) max_sip20 = sip20;
        const double ext = dp + sqrt((double)(la + lb + 1) * 0.5 * pbuf[k].inv_p);
        if (ext > max_ext) max_ext = ext;
    }
    pr->r_far = r_far;
    pr->max_dp = max_dp;
    pr->max_sip20 = max_sip20;
    pr->mp_exact = ((ab2 == 0.0 || cnt == 1) && la + lb <= 2) ? 1 : 0;
    pr->mp3_exact = ((ab2 == 0.0 || cnt == 1) && la + lb <= 3) ? 1 : 0;
    pr->m3max = pr->mp_exact ? 0.0 : m3m;
    const double me2 = max_ext * max_ext;
    const double m4_est = (la + lb <= 3)
        ? (max_ext * (m3m + 0.25 * max_ext * m2m))
        : (4.0 * max_ext * (m3m + max_ext * (m2m + max_ext * (dm + max_ext * qm))) + pr->bound * me2 * me2);
    pr->m4max = pr->mp3_exact ? 0.0 : m4_est;
    pr->mp = mp;
    if (!same_atom && mp_m) {
        const double mx = 0.5 * (A[0] + B[0]), my = 0.5 * (A[1] + B[1]), mz = 0.5 * (A[2] + B[2]);
        cosx_accum_cart_mp(la, lb, nca, ncb, cnt, pbuf, A, B, mx, my, mz, cm);
        for (int comp = 0; comp < 20; comp++)
            c2s_2d(la, lb, cm + comp * ncc, mp_m + comp * nij);
        double dm_m = 0.0, m2m_m = 0.0, m3m_m = 0.0;
        for (int ij = 0; ij < nij; ij++) {
            const double ad = fabs(mp_m[1 * nij + ij]) + fabs(mp_m[2 * nij + ij]) + fabs(mp_m[3 * nij + ij]);
            const double am2 = fabs(mp_m[4 * nij + ij]) + fabs(mp_m[5 * nij + ij]) + fabs(mp_m[6 * nij + ij])
                + fabs(mp_m[7 * nij + ij]) + fabs(mp_m[8 * nij + ij]) + fabs(mp_m[9 * nij + ij]);
            double am3 = 0.0;
            for (int c = 10; c < 20; c++)
                am3 += fabs(mp_m[c * nij + ij]);
            if (ad > dm_m) dm_m = ad;
            if (am2 > m2m_m) m2m_m = am2;
            if (am3 > m3m_m) m3m_m = am3;
        }
        double rfm = 0.0, mdpm = 0.0, max_ext_m = 0.0;
        for (int k = 0; k < cnt; k++) {
            const double dpx = pbuf[k].Px - mx, dpy = pbuf[k].Py - my, dpz = pbuf[k].Pz - mz;
            const double dpm = sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
            const double rf = dpm + sqrt((la + lb >= 5 ? 32.0 : 20.0) * pbuf[k].inv_p);
            if (rf > rfm) rfm = rf;
            if (dpm > mdpm) mdpm = dpm;
            const double ext_m = dpm + sqrt((double)(la + lb + 1) * 0.5 * pbuf[k].inv_p);
            if (ext_m > max_ext_m) max_ext_m = ext_m;
        }
        const double mem2 = max_ext_m * max_ext_m;
        const double m4m_est = (la + lb <= 3)
            ? (max_ext_m * (m3m_m + 0.25 * max_ext_m * m2m_m))
            : (4.0 * max_ext_m * (m3m_m + max_ext_m * (m2m_m + max_ext_m * (dm_m + max_ext_m * qm))) + pr->bound * mem2 * mem2);
        pr->mp_m = mp_m;
        pr->r_far_m = rfm;
        pr->max_dp_m = mdpm;
        pr->dmax_m = dm_m;
        pr->m2max_m = m2m_m;
        pr->m3max_m = m3m_m;
        pr->m4max_m = m4m_est;
        pr->has_mp_m = 1;
    }
}

static void cosx_init_pair_mp_tight(cosx_pair_t *restrict pr, const double *restrict A,
    const double *restrict B, double ab2, double *restrict mp_t) {
    const int la = pr->la, lb = pr->lb, nca = pr->nca, ncb = pr->ncb;
    const int nsa = pr->nsa, nsb = pr->nsb, nij = nsa * nsb, ncc = nca * ncb, nt = pr->ntight;
    const cosx_prim_t *pbuf = pr->prims;
    double wsum = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    for (int k = 0; k < nt; k++) {
        const double w = fabs(pbuf[k].fac);
        wsum += w; px += w * pbuf[k].Px; py += w * pbuf[k].Py; pz += w * pbuf[k].Pz;
    }
    if (wsum > 0.0) {
        pr->Px_t = px / wsum; pr->Py_t = py / wsum; pr->Pz_t = pz / wsum;
    } else {
        pr->Px_t = pr->Px; pr->Py_t = pr->Py; pr->Pz_t = pr->Pz;
    }
    double cm[20 * 225];
    double sph_all[20 * 81];
    cosx_accum_cart_mp(la, lb, nca, ncb, nt, pbuf, A, B, pr->Px_t, pr->Py_t, pr->Pz_t, cm);
    const int ncomp = cosx_mp_ncomp(pr->mp_ord_max);
    for (int comp = 0; comp < 20; comp++)
        c2s_2d(la, lb, cm + comp * ncc, sph_all + comp * nij);
    memcpy(mp_t, sph_all, (size_t)(ncomp * nij) * sizeof(double));
    double qm = 0.0, dm = 0.0, m2m = 0.0, m3m = 0.0;
    for (int ij = 0; ij < nij; ij++) {
        const double aq = fabs(sph_all[0 * nij + ij]);
        const double ad = fabs(sph_all[1 * nij + ij]) + fabs(sph_all[2 * nij + ij]) + fabs(sph_all[3 * nij + ij]);
        const double am2 = fabs(sph_all[4 * nij + ij]) + fabs(sph_all[5 * nij + ij]) + fabs(sph_all[6 * nij + ij])
            + fabs(sph_all[7 * nij + ij]) + fabs(sph_all[8 * nij + ij]) + fabs(sph_all[9 * nij + ij]);
        double am3 = 0.0;
        for (int c = 10; c < 20; c++)
            am3 += fabs(sph_all[c * nij + ij]);
        if (aq > qm) qm = aq;
        if (ad > dm) dm = ad;
        if (am2 > m2m) m2m = am2;
        if (am3 > m3m) m3m = am3;
    }
    double r_far = 0.0, max_ext = 0.0, max_dp = 0.0, max_sip20 = 0.0;
    for (int k = 0; k < nt; k++) {
        const double dpx = pbuf[k].Px - pr->Px_t, dpy = pbuf[k].Py - pr->Py_t, dpz = pbuf[k].Pz - pr->Pz_t;
        const double dp = sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
        const double sip20 = sqrt((la + lb >= 5 ? 32.0 : 20.0) * pbuf[k].inv_p);
        const double rf = dp + sip20;
        if (rf > r_far) r_far = rf;
        if (dp > max_dp) max_dp = dp;
        if (sip20 > max_sip20) max_sip20 = sip20;
        const double ext = dp + sqrt((double)(la + lb + 1) * 0.5 * pbuf[k].inv_p);
        if (ext > max_ext) max_ext = ext;
    }
    const double me2 = max_ext * max_ext;
    pr->r_far_t = r_far;
    pr->max_dp_t = max_dp;
    pr->max_sip20_t = max_sip20;
    pr->dmax_t = dm;
    pr->m2max_t = m2m;
    pr->mp_t_exact = ((ab2 == 0.0 || nt == 1) && la + lb <= 2) ? 1 : 0;
    pr->mp3_t_exact = ((ab2 == 0.0 || nt == 1) && la + lb <= 3) ? 1 : 0;
    pr->m3max_t = pr->mp_t_exact ? 0.0 : m3m;
    const double m4_est = (la + lb <= 3)
        ? (max_ext * (m3m + 0.25 * max_ext * m2m))
        : (4.0 * max_ext * (m3m + max_ext * (m2m + max_ext * (dm + max_ext * qm))) + pr->bound * me2 * me2);
    pr->m4max_t = pr->mp3_t_exact ? 0.0 : m4_est;
    pr->mp_t = mp_t;
}

static int cosx_build_apairs(cosx_table_t *restrict tbl, const int *restrict atm, int natm,
    const int *restrict bas, int nbas, const double *restrict env) {
    const cosx_pair_t *pairs = tbl->pairs;
    const int64_t npair = tbl->npair;
    int64_t nap = 0;
    for (int64_t i = 0; i < npair; ) {
        int64_t j = i + 1;
        while (j < npair && pairs[j].atom_a == pairs[i].atom_a && pairs[j].atom_b == pairs[i].atom_b)
            j++;
        nap++;
        i = j;
    }
    const size_t nbs = (size_t)(nbas > 0 ? nbas : 1);
    cosx_apair_t *apairs = cosx_zalloc64((size_t)(nap ? nap : 1) * sizeof(cosx_apair_t));
    double *sh_max_bnd = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_q = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_d = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_m2 = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_m3 = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_m4 = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_dp = cosx_zalloc64(nbs * sizeof(double));
    double *sh_max_rfar = cosx_zalloc64(nbs * sizeof(double));
    uint8_t *sh_all_mp = cosx_alloc64(nbs * sizeof(uint8_t));
    if (!apairs || !sh_max_bnd || !sh_max_q || !sh_max_d || !sh_max_m2 || !sh_max_m3 || !sh_max_m4 || !sh_max_dp || !sh_max_rfar || !sh_all_mp) {
        free(apairs); free(sh_max_bnd); free(sh_max_q); free(sh_max_d);
        free(sh_max_m2); free(sh_max_m3); free(sh_max_m4); free(sh_max_dp); free(sh_max_rfar); free(sh_all_mp);
        return 1;
    }
    memset(sh_all_mp, 1, nbs);
    for (int64_t k = 0; k < npair; k++) {
        const cosx_pair_t *pr = &pairs[k];
        const int32_t shs[2] = { pr->sh_a, pr->sh_b };
        for (int side = 0; side < 2; side++) {
            const int32_t s = shs[side];
            if (pr->bound > sh_max_bnd[s]) sh_max_bnd[s] = pr->bound;
            if (!pr->mp || pr->rcut2 >= 1e20) {
                sh_all_mp[s] = 0;
            } else {
                const double *R = env + atm[bas[s * BAS_SLOTS + ATOM_OF] * ATM_SLOTS + PTR_COORD];
                const double dpx = pr->Px - R[0], dpy = pr->Py - R[1], dpz = pr->Pz - R[2];
                const double dp = sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
                const double rf = dp + pr->r_far;
                if (pr->qmax > sh_max_q[s]) sh_max_q[s] = pr->qmax;
                if (pr->dmax > sh_max_d[s]) sh_max_d[s] = pr->dmax;
                if (pr->m2max > sh_max_m2[s]) sh_max_m2[s] = pr->m2max;
                if (pr->m3max > sh_max_m3[s]) sh_max_m3[s] = pr->m3max;
                if (pr->m4max > sh_max_m4[s]) sh_max_m4[s] = pr->m4max;
                if (dp > sh_max_dp[s]) sh_max_dp[s] = dp;
                if (rf > sh_max_rfar[s]) sh_max_rfar[s] = rf;
            }
        }
    }
    int64_t ai = 0;
    for (int64_t i = 0; i < npair; ) {
        int64_t j = i + 1;
        while (j < npair && pairs[j].atom_a == pairs[i].atom_a && pairs[j].atom_b == pairs[i].atom_b)
            j++;
        double mb = 0.0, mq = 0.0, md = 0.0, mm2 = 0.0, mm3 = 0.0, mm4 = 0.0, mdpm = 0.0;
        int32_t all_low = 1;
        for (int64_t k = i; k < j; k++) {
            const cosx_pair_t *pr = &pairs[k];
            if (pr->bound > mb) mb = pr->bound;
            if (pr->la > 4 || pr->lb > 4 || !pr->mp)
                all_low = 0;
            else {
                if (pr->qmax > mq) mq = pr->qmax;
                if (pr->dmax > md) md = pr->dmax;
                if (pr->m2max > mm2) mm2 = pr->m2max;
                if (pr->m3max > mm3) mm3 = pr->m3max;
                if (pr->m4max > mm4) mm4 = pr->m4max;
                const double dpm = pr->has_mp_m ? pr->max_dp_m : pr->max_dp;
                if (dpm > mdpm) mdpm = dpm;
            }
        }
        const double *A = env + atm[pairs[i].atom_a * ATM_SLOTS + PTR_COORD];
        const double *B = env + atm[pairs[i].atom_b * ATM_SLOTS + PTR_COORD];
        apairs[ai++] = (cosx_apair_t) {
            .atom_a = pairs[i].atom_a, .atom_b = pairs[i].atom_b,
            .p0 = i, .p1 = j,
            .mx = 0.5 * (A[0] + B[0]), .my = 0.5 * (A[1] + B[1]), .mz = 0.5 * (A[2] + B[2]),
            .max_bound = mb, .max_qmax = mq, .max_dmax = md, .max_m2max = mm2,
            .max_m3max = mm3, .max_m4max = mm4, .max_dp_m = mdpm,
            .all_low_l = all_low,
        };
        i = j;
    }
    const size_t nas = (size_t)(natm > 0 ? natm : 1);
    int32_t *atom_ap_off = cosx_zalloc64((nas + 1) * sizeof(int32_t));
    double *atom_max_bnd = cosx_zalloc64(nas * sizeof(double));
    int64_t nedge = 0;
    for (int64_t k = 0; k < nap; k++) {
        const int32_t aa = apairs[k].atom_a, bb = apairs[k].atom_b;
        nedge += (aa == bb) ? 1 : 2;
        if (atom_ap_off && atom_max_bnd) {
            atom_ap_off[aa + 1]++;
            if (apairs[k].max_bound > atom_max_bnd[aa]) atom_max_bnd[aa] = apairs[k].max_bound;
            if (bb != aa) {
                atom_ap_off[bb + 1]++;
                if (apairs[k].max_bound > atom_max_bnd[bb]) atom_max_bnd[bb] = apairs[k].max_bound;
            }
        }
    }
    int32_t *atom_ap_idx = cosx_alloc64((size_t)(nedge ? nedge : 1) * sizeof(int32_t));
    if (!atom_ap_off || !atom_max_bnd || !atom_ap_idx) {
        free(atom_ap_off); free(atom_max_bnd); free(atom_ap_idx);
        free(apairs); free(sh_max_bnd); free(sh_max_q); free(sh_max_d);
        free(sh_max_m2); free(sh_max_m3); free(sh_max_m4); free(sh_max_dp); free(sh_max_rfar); free(sh_all_mp);
        return 1;
    }
    for (int a = 0; a < natm; a++)
        atom_ap_off[a + 1] += atom_ap_off[a];
    int32_t *cur = cosx_alloc64(nas * sizeof(int32_t));
    if (!cur) {
        free(atom_ap_off); free(atom_max_bnd); free(atom_ap_idx);
        free(apairs); free(sh_max_bnd); free(sh_max_q); free(sh_max_d);
        free(sh_max_m2); free(sh_max_m3); free(sh_max_m4); free(sh_max_dp); free(sh_max_rfar); free(sh_all_mp);
        return 1;
    }
    memcpy(cur, atom_ap_off, nas * sizeof(int32_t));
    for (int64_t k = 0; k < nap; k++) {
        const int32_t aa = apairs[k].atom_a, bb = apairs[k].atom_b;
        atom_ap_idx[cur[aa]++] = (int32_t)k;
        if (bb != aa)
            atom_ap_idx[cur[bb]++] = (int32_t)k;
    }
    free(cur);
    tbl->nap = nap;
    tbl->natm = natm;
    tbl->apairs = apairs;
    tbl->atom_ap_off = atom_ap_off;
    tbl->atom_ap_idx = atom_ap_idx;
    tbl->atom_max_bnd = atom_max_bnd;
    tbl->sh_max_bnd = sh_max_bnd;
    tbl->sh_max_q = sh_max_q;
    tbl->sh_max_d = sh_max_d;
    tbl->sh_max_m2 = sh_max_m2;
    tbl->sh_max_m3 = sh_max_m3;
    tbl->sh_max_m4 = sh_max_m4;
    tbl->sh_max_dp = sh_max_dp;
    tbl->sh_max_rfar = sh_max_rfar;
    tbl->sh_all_mp = sh_all_mp;
    return 0;
}

int gdft_cosx_init(gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcbas *restrict xcbas,
    const gdft_xcgrid *restrict grid, const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env,
    const int64_t *restrict ao_offs, const double *schwarz, const double *S_d, int nthreads, double pair_tol) {
    GDFT_SPAN_FN("ints");
    memset(cx, 0, sizeof(*cx));
    const int64_t n = xcbas->nao, nn = n * n;
    cx->n = n;
    double *Q = cosx_alloc64((size_t)nn * sizeof(double));
    if (!Q)
        return 1;
    if (cosx_build_qmat(n, bl, xcbas, grid, S_d, nthreads, Q) != 0) {
        free(Q);
        return 1;
    }
    cx->qmat = Q;
    const double ptol = pair_tol > 0.0 ? pair_tol : _COSX_PAIR_TOL;
    const gdft_mark spm = gdft_arena_mark();
    int32_t *cand_a = NULL, *cand_b = NULL;
    const int64_t cap = cosx_build_cand_pairs(atm, bas, nbas, env, schwarz, ptol, &cand_a, &cand_b);
    if (cap < 0) {
        gdft_arena_free(spm);
        free(Q);
        cx->qmat = NULL;
        return 1;
    }
    size_t tot_prims = 0, tot_mp = 0, tot_mp_m = 0;
    for (int64_t pi = 0; pi < cap; pi++) {
        const int *ba = bas + cand_a[pi] * BAS_SLOTS, *bb = bas + cand_b[pi] * BAS_SLOTS;
        const int la = ba[ANG_OF], lb = bb[ANG_OF];
        const int npa = ba[NPRIM_OF], npb = bb[NPRIM_OF];
        tot_prims += (size_t)npa * (size_t)npb;
        if (la <= 4 && lb <= 4 && ba[NCTR_OF] == 1 && bb[NCTR_OF] == 1) {
            const size_t nij = (size_t)(2 * la + 1) * (size_t)(2 * lb + 1);
            const int same_at = (ba[ATOM_OF] == bb[ATOM_OF]);
            const int ord_max = (same_at && la + lb <= 2) ? (la + lb) : 3;
            tot_mp += (size_t)cosx_mp_ncomp(ord_max) * nij;
            if (!same_at)
                tot_mp_m += 20 * nij;
        }
    }
    cosx_table_t *tbl = cosx_zalloc64(sizeof(cosx_table_t));
    cosx_pair_t *pairs = cosx_zalloc64((size_t)(cap ? cap : 1) * sizeof(cosx_pair_t));
    cosx_prim_t *prims_slab = cosx_alloc64((tot_prims ? tot_prims : 1) * sizeof(cosx_prim_t));
    double *mp_slab = cosx_zalloc64((tot_mp ? tot_mp : 1) * sizeof(double));
    double *mp_m_slab = cosx_zalloc64((tot_mp_m ? tot_mp_m : 1) * sizeof(double));
    if (!tbl || !pairs || !prims_slab || !mp_slab || !mp_m_slab) {
        free(tbl); free(pairs); free(prims_slab); free(mp_slab); free(mp_m_slab);
        gdft_arena_free(spm);
        free(Q);
        cx->qmat = NULL;
        return 1;
    }
    size_t prim_off = 0, mp_off = 0, mp_m_off = 0, tot_mp_t = 0;
    int64_t npair = 0;
    for (int64_t pi = 0; pi < cap; pi++) {
        const int a = cand_a[pi], b = cand_b[pi];
        const int *ba = bas + a * BAS_SLOTS, *bb = bas + b * BAS_SLOTS;
        const int la = ba[ANG_OF], npa = ba[NPRIM_OF], nca = (la + 1) * (la + 2) / 2, nsa = 2 * la + 1;
        const int lb = bb[ANG_OF], npb = bb[NPRIM_OF], ncb = (lb + 1) * (lb + 2) / 2, nsb = 2 * lb + 1;
        const double *A = env + atm[ba[ATOM_OF] * ATM_SLOTS + PTR_COORD];
        const double *B = env + atm[bb[ATOM_OF] * ATM_SLOTS + PTR_COORD];
        const double *ea = env + ba[PTR_EXP], *ca = env + ba[PTR_COEFF];
        const double *eb = env + bb[PTR_EXP], *cb = env + bb[PTR_COEFF];
        const int fast_l = (la <= 4 && lb <= 4 && ba[NCTR_OF] == 1 && bb[NCTR_OF] == 1);
        if (!fast_l)
            cx->has_high_l = 1;
        cosx_pair_t *pr = &pairs[npair++];
        const int aa_id = ba[ATOM_OF], bb_id = bb[ATOM_OF];
        pr->sh_a = a; pr->sh_b = b;
        pr->atom_a = aa_id <= bb_id ? aa_id : bb_id;
        pr->atom_b = aa_id <= bb_id ? bb_id : aa_id;
        pr->la = la; pr->lb = lb;
        pr->nsa = nsa; pr->nsb = nsb;
        pr->nca = nca; pr->ncb = ncb;
        pr->ao_a = ao_offs[a]; pr->ao_b = ao_offs[b];
        pr->ABx = A[0] - B[0]; pr->ABy = A[1] - B[1]; pr->ABz = A[2] - B[2];
        const double ab2 = pr->ABx * pr->ABx + pr->ABy * pr->ABy + pr->ABz * pr->ABz;
        cosx_prim_t *pbuf = prims_slab + prim_off;
        int cnt = 0;
        double wsum = 0.0, px = 0.0, py = 0.0, pz = 0.0;
        for (int ip = 0; ip < npa; ip++) {
            const double aa = ea[ip], wa = ca[ip];
            for (int jp = 0; jp < npb; jp++) {
                const double bbv = eb[jp], pv = aa + bbv, inv_p = 1.0 / pv;
                const double Kab = (a == b) ? 1.0 : exp(-aa * bbv * inv_p * ab2);
                if (Kab < 1e-16) continue;
                const double Px = (a == b) ? A[0] : (aa * A[0] + bbv * B[0]) * inv_p;
                const double Py = (a == b) ? A[1] : (aa * A[1] + bbv * B[1]) * inv_p;
                const double Pz = (a == b) ? A[2] : (aa * A[2] + bbv * B[2]) * inv_p;
                const double w = Kab * fabs(wa * cb[jp]);
                wsum += w; px += w * Px; py += w * Py; pz += w * Pz;
                const double fac = 2.0 * _COSX_PI * inv_p * Kab * wa * cb[jp];
                const double f0c = fac * _COSX_HALF_SQRT_PI * sqrt(inv_p);
                const double pax = Px - A[0], pay = Py - A[1], paz = Pz - A[2];
                const double pbx = Px - B[0], pby = Py - B[1], pbz = Pz - B[2];
                double ang_sc = 1.0;
                if (la + lb > 0) {
                    const double ra = sqrt(pax * pax + pay * pay + paz * paz) + sqrt((double)(la + 1) * 0.5 * inv_p);
                    const double rb = sqrt(pbx * pbx + pby * pby + pbz * pbz) + sqrt((double)(lb + 1) * 0.5 * inv_p);
                    double pa_pow = 1.0, pb_pow = 1.0;
                    for (int t = 0; t < la; t++) pa_pow *= ra;
                    for (int t = 0; t < lb; t++) pb_pow *= rb;
                    ang_sc = 4.0 * (double)(nsa * nsb) * pa_pow * pb_pow;
                }
                pbuf[cnt++] = (cosx_prim_t) {
                    .p = pv, .inv_p = inv_p, .Px = Px, .Py = Py, .Pz = Pz,
                    .PAx = pax, .PAy = pay, .PAz = paz,
                    .fac = fac, .f0c = f0c,
                    .pbound = fabs(fac) * ang_sc, .pbound_a = fabs(f0c) * ang_sc,
                };
            }
        }
        for (int ki = 1; ki < cnt; ki++) {
            const cosx_prim_t key = pbuf[ki];
            int kj = ki - 1;
            while (kj >= 0 && pbuf[kj].p < key.p) {
                pbuf[kj + 1] = pbuf[kj];
                kj--;
            }
            pbuf[kj + 1] = key;
        }
        prim_off += (size_t)cnt;
        pr->prims = pbuf;
        pr->nprim = cnt;
        pr->bound = schwarz[a * nbas + b];
        if (wsum > 0.0) {
            pr->Px = px / wsum; pr->Py = py / wsum; pr->Pz = pz / wsum;
            pr->rcut2 = (fast_l && cnt > 0) ? 1.0 : 1e30;
        } else {
            pr->Px = 0.5 * (A[0] + B[0]); pr->Py = 0.5 * (A[1] + B[1]); pr->Pz = 0.5 * (A[2] + B[2]);
            pr->rcut2 = 1e30;
        }
        if (fast_l && cnt > 0) {
            const int same_at = (aa_id == bb_id);
            const int ord_max = (same_at && la + lb <= 2) ? (la + lb) : 3;
            pr->mp_ord_max = (uint8_t)ord_max;
            double *mp = mp_slab + mp_off;
            mp_off += (size_t)cosx_mp_ncomp(ord_max) * (size_t)(nsa * nsb);
            double *mp_m = NULL;
            if (!same_at) {
                mp_m = mp_m_slab + mp_m_off;
                mp_m_off += 20 * (size_t)(nsa * nsb);
            }
            cosx_init_pair_mp(pr, A, B, ab2, same_at, mp, mp_m);
            if (cnt >= 3 && pbuf[0].p >= _COSX_TIGHT_P_RATIO * pbuf[cnt - 1].p) {
                const double p_cut = _COSX_TIGHT_P_RATIO * pbuf[cnt - 1].p;
                int nt = 0;
                while (nt < cnt && pbuf[nt].p >= p_cut)
                    nt++;
                if (nt >= 2 && nt < cnt) {
                    pr->ntight = nt;
                    tot_mp_t += (size_t)cosx_mp_ncomp(ord_max) * (size_t)(nsa * nsb);
                }
            }
        }
    }
    gdft_arena_free(spm);
    double *mp_t_slab = tot_mp_t ? cosx_zalloc64(tot_mp_t * sizeof(double)) : NULL;
    if (tot_mp_t && !mp_t_slab) {
        free(tbl); free(pairs); free(prims_slab); free(mp_slab); free(mp_m_slab);
        free(Q);
        cx->qmat = NULL;
        return 1;
    }
    if (mp_t_slab) {
        size_t mp_t_off = 0;
        for (int64_t pi = 0; pi < npair; pi++) {
            cosx_pair_t *pr = &pairs[pi];
            if (pr->ntight <= 0) continue;
            const double *A = env + atm[bas[pr->sh_a * BAS_SLOTS + ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double *B = env + atm[bas[pr->sh_b * BAS_SLOTS + ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double ab2 = pr->ABx * pr->ABx + pr->ABy * pr->ABy + pr->ABz * pr->ABz;
            double *mp_t = mp_t_slab + mp_t_off;
            mp_t_off += (size_t)cosx_mp_ncomp(pr->mp_ord_max) * (size_t)(pr->nsa * pr->nsb);
            cosx_init_pair_mp_tight(pr, A, B, ab2, mp_t);
        }
    }
    if (npair > 1)
        qsort(pairs, (size_t)npair, sizeof(cosx_pair_t), cosx_pair_cmp);
    tbl->npair = npair;
    tbl->pairs = pairs;
    tbl->prims_slab = prims_slab;
    tbl->mp_slab = mp_slab;
    tbl->mp_m_slab = mp_m_slab;
    tbl->mp_t_slab = mp_t_slab;
    if (cosx_build_apairs(tbl, atm, natm, bas, nbas, env) != 0) {
        free(tbl); free(pairs); free(prims_slab); free(mp_slab); free(mp_m_slab); free(mp_t_slab);
        free(Q);
        cx->qmat = NULL;
        return 1;
    }
    if (xcbas) {
        tbl->xcbas = *xcbas;
        tbl->has_xcbas = 1;
    }
    cx->npair = npair;
    cx->pairs = tbl;
    (void)ci;
    return 0;
}

void gdft_cosx_free(gdft_cosx *cx) {
    if (!cx)
        return;
    cosx_table_t *tbl = (cosx_table_t *)cx->pairs;
    if (tbl) {
        free(tbl->sh_all_mp);
        free(tbl->sh_max_rfar);
        free(tbl->sh_max_dp);
        free(tbl->sh_max_m4);
        free(tbl->sh_max_m3);
        free(tbl->sh_max_m2);
        free(tbl->sh_max_d);
        free(tbl->sh_max_q);
        free(tbl->sh_max_bnd);
        free(tbl->atom_max_bnd);
        free(tbl->atom_ap_idx);
        free(tbl->atom_ap_off);
        free(tbl->apairs);
        free(tbl->prims_slab);
        free(tbl->mp_slab);
        free(tbl->mp_m_slab);
        free(tbl->mp_t_slab);
        free(tbl->pairs);
        free(tbl);
    }
    free(cx->qmat);
    memset(cx, 0, sizeof(*cx));
}

static double cosx_d_shell_max(int nbas, int64_t n, const int64_t *restrict sh_ao,
    const double *restrict D_eff, double *restrict d_sh_max) {
    double d_max = 0.0;
    for (int s1 = 0; s1 < nbas; s1++) {
        const int64_t a0 = sh_ao[s1], a1 = sh_ao[s1 + 1];
        double *restrict drow = d_sh_max + (size_t)s1 * (size_t)nbas;
        for (int64_t i = a0; i < a1; i++) {
            const double *restrict de = D_eff + i * n;
            for (int s2 = 0; s2 < nbas; s2++) {
                double mx = drow[s2];
                for (int64_t j = sh_ao[s2]; j < sh_ao[s2 + 1]; j++) {
                    const double av = fabs(de[j]);
                    if (av > mx) mx = av;
                }
                drow[s2] = mx;
                if (mx > d_max) d_max = mx;
            }
        }
    }
    return d_max;
}

static int64_t cosx_blk_active_cols(int nbas, int64_t n, int64_t na, int64_t np_tot,
    const int *restrict atm, const int *restrict bas, const double *restrict env,
    const double *restrict blk_pts, const int64_t *restrict fns, const int32_t *restrict ao_sh,
    const int64_t *restrict sh_ao, const double *restrict F_blk, const double *restrict d_sh_max,
    const cosx_table_t *restrict tbl, double omega, double eff_tol,
    double *restrict f_sh_sum, int32_t *restrict blk_shs,
    int32_t *restrict x_shs, int32_t *restrict x_cols, int32_t *restrict out_nxsh) {
    int32_t n_bsh = 0;
    double f_blk_max = 0.0;
    for (int64_t mu = 0; mu < na; mu++) {
        const double *restrict fm = F_blk + mu * np_tot;
        double s2 = 0.0;
#pragma omp simd reduction(+ : s2)
        for (int64_t p = 0; p < np_tot; p++)
            s2 += fm[p] * fm[p];
        const double fnm = sqrt(s2);
        if (fnm > f_blk_max) f_blk_max = fnm;
        const int32_t sh = ao_sh[fns[mu]];
        if (n_bsh == 0 || blk_shs[n_bsh - 1] != sh) {
            blk_shs[n_bsh++] = sh;
            f_sh_sum[sh] = fnm;
        } else {
            f_sh_sum[sh] += fnm;
        }
    }
    if (f_blk_max == 0.0) {
        *out_nxsh = 0;
        return 0;
    }
    double bx = 0.0, by = 0.0, bz = 0.0;
    for (int64_t p = 0; p < np_tot; p++) {
        bx += blk_pts[3 * p + 0];
        by += blk_pts[3 * p + 1];
        bz += blk_pts[3 * p + 2];
    }
    const double inv_np = 1.0 / (double)np_tot;
    bx *= inv_np; by *= inv_np; bz *= inv_np;
    double brad2 = 0.0;
    for (int64_t p = 0; p < np_tot; p++) {
        const double dx = blk_pts[3 * p + 0] - bx, dy = blk_pts[3 * p + 1] - by, dz = blk_pts[3 * p + 2] - bz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > brad2) brad2 = d2;
    }
    const double brad = sqrt(brad2);
    const double *restrict sh_max_bnd = tbl->sh_max_bnd;
    const double *restrict sh_max_q = tbl->sh_max_q;
    const double *restrict sh_max_d = tbl->sh_max_d;
    const double *restrict sh_max_m2 = tbl->sh_max_m2;
    const double *restrict sh_max_m3 = tbl->sh_max_m3;
    const double *restrict sh_max_m4 = tbl->sh_max_m4;
    const double *restrict sh_max_dp = tbl->sh_max_dp;
    const double *restrict sh_max_rfar = tbl->sh_max_rfar;
    const uint8_t *restrict sh_all_mp = tbl->sh_all_mp;
    int32_t n_xsh = 0;
    int64_t nc = 0;
    for (int s2 = 0; s2 < nbas; s2++) {
        double sb = sh_max_bnd[s2];
        if (sb <= 0.0)
            continue;
        if (omega == 0.0 && sh_all_mp[s2]) {
            const double *R = env + atm[bas[s2 * BAS_SLOTS + ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double dx = bx - R[0], dy = by - R[1], dz = bz - R[2];
            const double d_blk = sqrt(dx * dx + dy * dy + dz * dz) - brad;
            if (d_blk > sh_max_rfar[s2]) {
                const double r_min = d_blk - sh_max_dp[s2];
                if (r_min > 0.0) {
                    const double ir = 1.0 / r_min, ir2 = ir * ir, ir4 = ir2 * ir2;
                    const double fb = sh_max_q[s2] * ir + sh_max_d[s2] * ir2 + sh_max_m2[s2] * ir2 * ir
                        + sh_max_m3[s2] * ir4 + sh_max_m4[s2] * ir4 * ir;
                    if (fb < sb) sb = fb;
                }
            }
        }
        double xub = 0.0;
        for (int32_t bi = 0; bi < n_bsh; bi++) {
            const int32_t s1 = blk_shs[bi];
            xub += f_sh_sum[s1] * d_sh_max[(size_t)s1 * (size_t)nbas + (size_t)s2];
        }
        if (f_blk_max * xub * sb >= eff_tol) {
            x_shs[n_xsh++] = s2;
            for (int64_t nu = sh_ao[s2]; nu < sh_ao[s2 + 1]; nu++)
                x_cols[nc++] = (int32_t)nu;
        }
    }
    if (nc > 0 && nc * 2 >= n) {
        n_xsh = (int32_t)nbas;
        for (int s2 = 0; s2 < nbas; s2++)
            x_shs[s2] = s2;
        nc = n;
    }
    *out_nxsh = n_xsh;
    return nc;
}

static inline void cosx_t_asym_sel(double xb_val, double eff_tol, double *t_asym, double *s_asym) {
    if (eff_tol > 0.0) {
        if (xb_val < 1e2 * eff_tol) {
            *t_asym = 11.0;
            *s_asym = 0.7416198487095663;
            return;
        }
        if (xb_val < 1e4 * eff_tol) {
            *t_asym = 15.0;
            *s_asym = 0.8660254037844386;
            return;
        }
        if (xb_val < 1e6 * eff_tol) {
            *t_asym = 18.0;
            *s_asym = 0.9486832980505138;
            return;
        }
    }
    *t_asym = 20.0;
    *s_asym = 1.0;
}

static inline void cosx_touch_y_sh(int32_t sh, int64_t ao0, int nsh_ao, int64_t np,
    uint8_t *restrict y_mark, int32_t *restrict y_shs, int32_t *restrict ny_sh, double *restrict Y) {
    if (!y_mark[sh]) {
        y_mark[sh] = 1;
        y_shs[(*ny_sh)++] = sh;
        memset(Y + ao0 * np, 0, (size_t)((int64_t)nsh_ao * np) * sizeof(double));
    }
}

static void cosx_os_acc_pair(int nsa, int nsb, int64_t a0, int64_t b0, int64_t np,
    int do_a, int do_b, const double sph[][COSX_BLK_NP], const double *restrict X, double *restrict Y) {
    if (nsb == 1) {
        if (nsa == 3) {
            cosx_os_acc_row3(np, sph[0], sph[1], sph[2], X + b0 * np,
                X + a0 * np, X + (a0 + 1) * np, X + (a0 + 2) * np, Y + b0 * np,
                Y + a0 * np, Y + (a0 + 1) * np, Y + (a0 + 2) * np, do_b, do_a);
        } else if (nsa == 5) {
            cosx_os_acc_row5(np, sph[0], sph[1], sph[2], sph[3], sph[4], X + b0 * np,
                X + a0 * np, X + (a0 + 1) * np, X + (a0 + 2) * np, X + (a0 + 3) * np, X + (a0 + 4) * np, Y + b0 * np,
                Y + a0 * np, Y + (a0 + 1) * np, Y + (a0 + 2) * np, Y + (a0 + 3) * np, Y + (a0 + 4) * np, do_b, do_a);
        } else {
            for (int i = 0; i < nsa; i++) {
                if (do_a && do_b)
                    cosx_os_acc_ab(np, sph[i], X + (a0 + i) * np, X + b0 * np, Y + (a0 + i) * np, Y + b0 * np);
                else if (do_a)
                    cosx_os_acc_single(np, sph[i], X + b0 * np, Y + (a0 + i) * np);
                else
                    cosx_os_acc_single(np, sph[i], X + (a0 + i) * np, Y + b0 * np);
            }
        }
    } else if (nsb == 3) {
        const double *restrict xb0 = X + b0 * np, *restrict xb1 = X + (b0 + 1) * np, *restrict xb2 = X + (b0 + 2) * np;
        double *restrict yb0 = Y + b0 * np, *restrict yb1 = Y + (b0 + 1) * np, *restrict yb2 = Y + (b0 + 2) * np;
        for (int i = 0; i < nsa; i++)
            cosx_os_acc_row3(np, sph[i * 3], sph[i * 3 + 1], sph[i * 3 + 2],
                X + (a0 + i) * np, xb0, xb1, xb2, Y + (a0 + i) * np, yb0, yb1, yb2, do_a, do_b);
    } else if (nsb == 5) {
        const double *restrict xb0 = X + b0 * np, *restrict xb1 = X + (b0 + 1) * np, *restrict xb2 = X + (b0 + 2) * np;
        const double *restrict xb3 = X + (b0 + 3) * np, *restrict xb4 = X + (b0 + 4) * np;
        double *restrict yb0 = Y + b0 * np, *restrict yb1 = Y + (b0 + 1) * np, *restrict yb2 = Y + (b0 + 2) * np;
        double *restrict yb3 = Y + (b0 + 3) * np, *restrict yb4 = Y + (b0 + 4) * np;
        for (int i = 0; i < nsa; i++)
            cosx_os_acc_row5(np, sph[i * 5], sph[i * 5 + 1], sph[i * 5 + 2], sph[i * 5 + 3], sph[i * 5 + 4],
                X + (a0 + i) * np, xb0, xb1, xb2, xb3, xb4, Y + (a0 + i) * np, yb0, yb1, yb2, yb3, yb4, do_a, do_b);
    } else if (nsb == 7) {
        const double *restrict xb0 = X + b0 * np, *restrict xb1 = X + (b0 + 1) * np, *restrict xb2 = X + (b0 + 2) * np;
        const double *restrict xb3 = X + (b0 + 3) * np, *restrict xb4 = X + (b0 + 4) * np;
        const double *restrict xb5 = X + (b0 + 5) * np, *restrict xb6 = X + (b0 + 6) * np;
        double *restrict yb0 = Y + b0 * np, *restrict yb1 = Y + (b0 + 1) * np, *restrict yb2 = Y + (b0 + 2) * np;
        double *restrict yb3 = Y + (b0 + 3) * np, *restrict yb4 = Y + (b0 + 4) * np;
        double *restrict yb5 = Y + (b0 + 5) * np, *restrict yb6 = Y + (b0 + 6) * np;
        for (int i = 0; i < nsa; i++) {
            const double *restrict xi = X + (a0 + i) * np;
            double *restrict yi = Y + (a0 + i) * np;
            cosx_os_acc_row5(np, sph[i * 7], sph[i * 7 + 1], sph[i * 7 + 2], sph[i * 7 + 3], sph[i * 7 + 4],
                xi, xb0, xb1, xb2, xb3, xb4, yi, yb0, yb1, yb2, yb3, yb4, do_a, do_b);
            if (do_a && do_b) {
                cosx_os_acc_ab(np, sph[i * 7 + 5], xi, xb5, yi, yb5);
                cosx_os_acc_ab(np, sph[i * 7 + 6], xi, xb6, yi, yb6);
            } else if (do_a) {
                cosx_os_acc_single(np, sph[i * 7 + 5], xb5, yi);
                cosx_os_acc_single(np, sph[i * 7 + 6], xb6, yi);
            } else {
                cosx_os_acc_single(np, sph[i * 7 + 5], xi, yb5);
                cosx_os_acc_single(np, sph[i * 7 + 6], xi, yb6);
            }
        }
    } else {
        for (int i = 0; i < nsa; i++) {
            const double *restrict xi = X + (a0 + i) * np;
            double *restrict yi_dst = Y + (a0 + i) * np;
            double yi_loc[COSX_BLK_NP];
            if (do_a) memcpy(yi_loc, yi_dst, (size_t)np * sizeof(double));
            double *restrict yi = do_a ? yi_loc : yi_dst;
            for (int j = 0; j < nsb; j++) {
                if (do_a && do_b)
                    cosx_os_acc_ab(np, sph[i * nsb + j], xi, X + (b0 + j) * np, yi, Y + (b0 + j) * np);
                else if (do_a)
                    cosx_os_acc_single(np, sph[i * nsb + j], X + (b0 + j) * np, yi);
                else
                    cosx_os_acc_single(np, sph[i * nsb + j], xi, Y + (b0 + j) * np);
            }
            if (do_a) memcpy(yi_dst, yi_loc, (size_t)np * sizeof(double));
        }
    }
}

static void cosx_highl_acc_pair(const cosx_pair_t *restrict pr, const gdft_cint *ci,
    const int *restrict atm, int natm, const int *restrict bas, int nbas,
    double *restrict cenv, double *restrict cbuf, double *restrict ccache,
    const double *restrict pts, int64_t np, double omega, double eff_tol,
    double xa, double xb, int same, const double *restrict X, double *restrict Y,
    uint8_t *restrict y_mark, int32_t *restrict y_shs, int32_t *restrict ny_sh) {
    typedef int (*cint1e_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
    GDFT_ASSUME(cenv && cbuf);
    const int nsa = pr->nsa, nsb = pr->nsb, nij = nsa * nsb;
    const int64_t a0 = pr->ao_a, b0 = pr->ao_b;
    const int has_xa = (xa > 0.0), has_xb = (!same && xb > 0.0);
    (void)omega;
    for (int64_t g = 0; g < np; g++) {
        double xg = 0.0;
        if (has_xa) {
            for (int i = 0; i < nsa; i++) {
                const double ax = fabs(X[(a0 + i) * np + g]);
                if (ax > xg) xg = ax;
            }
        }
        if (has_xb) {
            for (int j = 0; j < nsb; j++) {
                const double bxv = fabs(X[(b0 + j) * np + g]);
                if (bxv > xg) xg = bxv;
            }
        }
        if (xg * pr->bound < eff_tol)
            continue;
        if (has_xb) cosx_touch_y_sh(pr->sh_a, a0, nsa, np, y_mark, y_shs, ny_sh, Y);
        if (has_xa) cosx_touch_y_sh(pr->sh_b, b0, nsb, np, y_mark, y_shs, ny_sh, Y);
        cenv[PTR_RINV + 0] = pts[3 * g + 0];
        cenv[PTR_RINV + 1] = pts[3 * g + 1];
        cenv[PTR_RINV + 2] = pts[3 * g + 2];
        int shls[2] = { pr->sh_a, pr->sh_b };
        if (!((cint1e_fn)ci->rinv)(cbuf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, ccache))
            memset(cbuf, 0, (size_t)nij * sizeof(double));
        for (int i = 0; i < nsa; i++) {
            const double xi = has_xa ? X[(a0 + i) * np + g] : 0.0;
            double yi = 0.0;
            for (int j = 0; j < nsb; j++) {
                const double aij = cbuf[j * nsa + i];
                if (has_xa) Y[(b0 + j) * np + g] += xi * aij;
                if (has_xb) yi += X[(b0 + j) * np + g] * aij;
            }
            if (has_xb) Y[(a0 + i) * np + g] += yi;
        }
    }
}

static int32_t cosx_subblk_pairs(const cosx_table_t *restrict tbl, const gdft_cint *ci,
    const int *restrict atm, int natm, const int *restrict bas, int nbas,
    double *restrict cenv, double *restrict cbuf, double *restrict ccache,
    const double *restrict pts, int64_t np, double bx, double by, double bz, double brad,
    const double *restrict cx_n, const double *restrict cy_n, const double *restrict cz_n,
    const double *restrict sh_max, const double *restrict atm_max,
    uint8_t *restrict atm_act, int32_t *restrict act_atms,
    double omega, double eff_tol, const double *restrict X, double *restrict Y,
    uint8_t *restrict y_mark, int32_t *restrict y_shs) {
    const cosx_apair_t *restrict apairs = tbl->apairs;
    const cosx_pair_t *restrict pairs = tbl->pairs;
    const int32_t *restrict ap_off = tbl->atom_ap_off;
    const int32_t *restrict ap_idx = tbl->atom_ap_idx;
    const double *restrict a_bnd = tbl->atom_max_bnd;
    int32_t n_act_atm = 0;
    for (int a = 0; a < natm; a++) {
        const uint8_t act = (atm_max[a] * a_bnd[a] >= eff_tol) ? 1 : 0;
        atm_act[a] = act;
        if (act) act_atms[n_act_atm++] = a;
    }
    if (n_act_atm == 0)
        return 0;
    cosx_mp_cache_t mp_cache, ap_mp_cache;
    mp_cache.valid = 0;
    ap_mp_cache.valid = 0;
    int32_t ny_sh = 0;
    for (int32_t ai = 0; ai < n_act_atm; ai++) {
        const int32_t at = act_atms[ai];
        const int32_t e0 = ap_off[at], e1 = ap_off[at + 1];
        for (int32_t e = e0; e < e1; e++) {
            const cosx_apair_t *ap = &apairs[ap_idx[e]];
            if (ap->atom_a != at && atm_act[ap->atom_a])
                continue;
            const double xAB = atm_max[ap->atom_a] > atm_max[ap->atom_b]
                ? atm_max[ap->atom_a] : atm_max[ap->atom_b];
            if (xAB * ap->max_bound < eff_tol)
                continue;
        const double mdx = bx - ap->mx, mdy = by - ap->my, mdz = bz - ap->mz;
        const double bdist_m = sqrt(mdx * mdx + mdy * mdy + mdz * mdz) - brad;
        if (ap->all_low_l && bdist_m > ap->max_dp_m) {
            const double b_min = bdist_m - ap->max_dp_m;
            const double ir_ap = 1.0 / b_min, ir2_ap = ir_ap * ir_ap, ir4_ap = ir2_ap * ir2_ap;
            const double fb_ap = ap->max_qmax * ir_ap + ap->max_dmax * ir2_ap + ap->max_m2max * ir2_ap * ir_ap
                + ap->max_m3max * ir4_ap + ap->max_m4max * ir4_ap * ir_ap;
            if (xAB * fb_ap < eff_tol)
                continue;
        }
        const double b2_m = bdist_m * bdist_m, b4_m = b2_m * b2_m;
        const int same_at_ap = (ap->atom_a == ap->atom_b);
        for (int64_t ip = ap->p0; ip < ap->p1; ip++) {
            const cosx_pair_t *pr = &pairs[ip];
            const int nsa = pr->nsa, nsb = pr->nsb;
            const int64_t a0 = pr->ao_a, b0 = pr->ao_b;
            const double xa = sh_max[pr->sh_a], xb = sh_max[pr->sh_b];
            const double xab = xa > xb ? xa : xb;
            if (xab * pr->bound < eff_tol)
                continue;
            const int same = (pr->sh_a == pr->sh_b);
            double t_asym = 20.0, s_asym = 1.0;
            if (omega == 0.0 && pr->has_mp_m && bdist_m > 0.0 && pr->la <= 4 && pr->lb <= 4) {
                const double invr_m = 1.0 / bdist_m, invr2_m = invr_m * invr_m, invr4_m = invr2_m * invr2_m;
                const double f_bnd_m = pr->qmax * invr_m + pr->dmax_m * invr2_m + pr->m2max_m * invr2_m * invr_m
                    + pr->m3max_m * invr4_m + pr->m4max_m * invr4_m * invr_m;
                const double b_eff_m = f_bnd_m < pr->bound ? f_bnd_m : pr->bound;
                const double xb_m = xab * b_eff_m;
                if (xb_m < eff_tol)
                    continue;
                if (pr->la + pr->lb <= 4)
                    cosx_t_asym_sel(xb_m, eff_tol, &t_asym, &s_asym);
                double rfm_eff = pr->max_dp_m + s_asym * pr->max_sip20;
                if (rfm_eff > pr->r_far_m) rfm_eff = pr->r_far_m;
                const double mp_fac_m = (pr->la + pr->lb <= 3) ? _COSX_MP_ERR_FAC : 0.1 * _COSX_MP_ERR_FAC;
                if (bdist_m >= rfm_eff && xab * pr->m4max_m < mp_fac_m * eff_tol * b4_m * bdist_m) {
                    const int do_b = same || (xa * b_eff_m >= eff_tol);
                    const int do_a = !same && (xb * b_eff_m >= eff_tol);
                    if (!do_a && !do_b)
                        continue;
                    if (do_a) cosx_touch_y_sh(pr->sh_a, a0, nsa, np, y_mark, y_shs, &ny_sh, Y);
                    if (do_b) cosx_touch_y_sh(pr->sh_b, b0, nsb, np, y_mark, y_shs, &ny_sh, Y);
                    int mp_ord_m = 3;
                    if (xab * pr->m3max_m < _COSX_MP_ERR_FAC * eff_tol * b4_m) {
                        const double b3_m = b2_m * bdist_m;
                        mp_ord_m = 2;
                        if (xab * pr->m2max_m < _COSX_MP_ERR_FAC * eff_tol * b3_m)
                            mp_ord_m = (xab * pr->dmax_m < _COSX_MP_ERR_FAC * eff_tol * b2_m) ? 0 : 1;
                    }
                    eval_rinv_mp_acc(&ap_mp_cache, pr, ap->mx, ap->my, ap->mz, pr->mp_m, np, mp_ord_m, do_a, do_b, cx_n, cy_n, cz_n, X, Y);
                    continue;
                }
            }
            double bdist = bdist_m;
            if (!same_at_ap) {
                const double bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
                bdist = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
            }
            double f_bnd = pr->bound;
            if (pr->rcut2 < 1e20 && bdist > 0.0 && ((pr->la <= 2 && pr->lb <= 2) || bdist >= pr->r_far)) {
                const double invr_b = 1.0 / bdist, invr2_b = invr_b * invr_b, invr4_b = invr2_b * invr2_b;
                const double fb = pr->qmax * invr_b + pr->dmax * invr2_b + pr->m2max * invr2_b * invr_b
                    + pr->m3max * invr4_b + pr->m4max * invr4_b * invr_b;
                if (xab * fb < eff_tol)
                    continue;
                if (fb < f_bnd)
                    f_bnd = fb;
            }
            if (pr->la <= 4 && pr->lb <= 4 && pr->nprim > 0 && pr->mp) {
                if (omega == 0.0 && pr->la + pr->lb <= 4)
                    cosx_t_asym_sel(xab * f_bnd, eff_tol, &t_asym, &s_asym);
                double r_far_eff = pr->max_dp + s_asym * pr->max_sip20;
                if (r_far_eff > pr->r_far) r_far_eff = pr->r_far;
                const int do_b = same || (xa * f_bnd >= eff_tol);
                const int do_a = !same && (xb * f_bnd >= eff_tol);
                if (!do_a && !do_b)
                    continue;
                if (do_a) cosx_touch_y_sh(pr->sh_a, a0, nsa, np, y_mark, y_shs, &ny_sh, Y);
                if (do_b) cosx_touch_y_sh(pr->sh_b, b0, nsb, np, y_mark, y_shs, &ny_sh, Y);
                if (omega == 0.0 && bdist >= r_far_eff && bdist > 0.0 && pr->la <= 4 && pr->lb <= 4) {
                    const double b2 = bdist * bdist, b3 = b2 * bdist, b4 = b2 * b2;
                    const double mp_fac = (pr->la + pr->lb <= 3) ? _COSX_MP_ERR_FAC : 0.1 * _COSX_MP_ERR_FAC;
                    if (pr->mp_exact || (pr->la + pr->lb <= 3 && xab * pr->m3max < mp_fac * eff_tol * b4)) {
                        int mp_ord = 2;
                        if (xab * pr->m2max < mp_fac * eff_tol * b3)
                            mp_ord = (xab * pr->dmax < mp_fac * eff_tol * b2) ? 0 : 1;
                        eval_rinv_mp_acc(&mp_cache, pr, pr->Px, pr->Py, pr->Pz, pr->mp, np, mp_ord, do_a, do_b, cx_n, cy_n, cz_n, X, Y);
                        continue;
                    }
                    if (pr->mp3_exact || xab * pr->m4max < mp_fac * eff_tol * b4 * bdist) {
                        eval_rinv_mp_acc(&mp_cache, pr, pr->Px, pr->Py, pr->Pz, pr->mp, np, 3, do_a, do_b, cx_n, cy_n, cz_n, X, Y);
                        continue;
                    }
                }
                int ip0 = 0;
                if (omega == 0.0 && pr->mp_t && pr->ntight > 0) {
                    double bdist_t = bdist;
                    if (!same_at_ap) {
                        const double tdx = bx - pr->Px_t, tdy = by - pr->Py_t, tdz = bz - pr->Pz_t;
                        bdist_t = sqrt(tdx * tdx + tdy * tdy + tdz * tdz) - brad;
                    }
                    double r_far_t_eff = pr->max_dp_t + s_asym * pr->max_sip20_t;
                    if (r_far_t_eff > pr->r_far_t) r_far_t_eff = pr->r_far_t;
                    if (bdist_t >= r_far_t_eff && bdist_t > 0.0) {
                        const double bt2 = bdist_t * bdist_t, bt3 = bt2 * bdist_t, bt4 = bt2 * bt2;
                        const double mp_fac = (pr->la + pr->lb <= 3) ? _COSX_MP_ERR_FAC : 0.1 * _COSX_MP_ERR_FAC;
                        if (pr->mp_t_exact || (pr->la + pr->lb <= 3 && xab * pr->m3max_t < mp_fac * eff_tol * bt4)) {
                            int mp_ord_t = 2;
                            if (xab * pr->m2max_t < mp_fac * eff_tol * bt3)
                                mp_ord_t = (xab * pr->dmax_t < mp_fac * eff_tol * bt2) ? 0 : 1;
                            eval_rinv_mp_acc(&mp_cache, pr, pr->Px_t, pr->Py_t, pr->Pz_t, pr->mp_t, np, mp_ord_t, do_a, do_b, cx_n, cy_n, cz_n, X, Y);
                            ip0 = pr->ntight;
                        } else if (pr->mp3_t_exact || xab * pr->m4max_t < mp_fac * eff_tol * bt4 * bdist_t) {
                            eval_rinv_mp_acc(&mp_cache, pr, pr->Px_t, pr->Py_t, pr->Pz_t, pr->mp_t, np, 3, do_a, do_b, cx_n, cy_n, cz_n, X, Y);
                            ip0 = pr->ntight;
                        }
                    }
                }
                if (pr->la <= 2 && pr->lb <= 2) {
                    double sph[25][COSX_BLK_NP];
                    eval_rinv_os_blk(pr, ip0, pr->nprim, xab, eff_tol, (int)np, cx_n, cy_n, cz_n, bx, by, bz, brad, omega, t_asym, sph);
                    cosx_os_acc_pair(nsa, nsb, a0, b0, np, do_a, do_b, sph, X, Y);
                } else {
                    double sph[81][COSX_BLK_NP];
                    eval_rinv_os_blk(pr, ip0, pr->nprim, xab, eff_tol, (int)np, cx_n, cy_n, cz_n, bx, by, bz, brad, omega, t_asym, sph);
                    cosx_os_acc_pair(nsa, nsb, a0, b0, np, do_a, do_b, sph, X, Y);
                }
            } else if (ci && ci->rinv) {
                cosx_highl_acc_pair(pr, ci, atm, natm, bas, nbas, cenv, cbuf, ccache,
                    pts, np, omega, eff_tol, xa, xb, same, X, Y, y_mark, y_shs, &ny_sh);
            }
        }
        }
    }
    return ny_sh;
}

static void cosx_subblk_k_acc(const gdft_blas *restrict bl, int use_blas,
    int nbas, int64_t n, int64_t na, int64_t np, int64_t np_tot,
    const int64_t *restrict fns, const int64_t *restrict sh_ao,
    const double *restrict F_sub, double *restrict Y, double *restrict XY_c,
    double *restrict K_tile, int32_t *restrict nz_idx, uint8_t *restrict y_mark, const int32_t *restrict y_shs,
    int32_t ny_sh, double *restrict K_mine) {
    int64_t ny = 0;
    for (int32_t yi = 0; yi < ny_sh; yi++) {
        const int32_t sh = y_shs[yi];
        y_mark[sh] = 0;
        ny += sh_ao[sh + 1] - sh_ao[sh];
    }
    const int dense_y = (ny * 2 >= n);
    const double *Y_src = Y;
    int64_t ny_eff = n;
    if (dense_y) {
        if (ny < n) {
            for (int32_t yi = 0; yi < ny_sh; yi++)
                y_mark[y_shs[yi]] = 1;
            for (int sh = 0; sh < nbas; sh++) {
                if (!y_mark[sh])
                    memset(Y + sh_ao[sh] * np, 0, (size_t)((sh_ao[sh + 1] - sh_ao[sh]) * np) * sizeof(double));
                else
                    y_mark[sh] = 0;
            }
        }
    } else {
        int64_t row = 0;
        for (int32_t yi = 0; yi < ny_sh; yi++) {
            const int32_t sh = y_shs[yi];
            const int64_t r0 = sh_ao[sh], rlen = sh_ao[sh + 1] - r0;
            memcpy(XY_c + row * np, Y + r0 * np, (size_t)(rlen * np) * sizeof(double));
            row += rlen;
        }
        Y_src = XY_c;
        ny_eff = ny;
    }
    const int64_t tile_m = 2 * COSX_BLK_NP;
    for (int64_t mu0 = 0; mu0 < na; mu0 += tile_m) {
        const int64_t mlen = na - mu0 < tile_m ? na - mu0 : tile_m;
        if (use_blas)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, mlen, ny_eff, np, 1.0, F_sub + mu0 * np_tot, np_tot, Y_src, np, 0.0, K_tile, ny_eff);
        else
            cosx_dgemm_nt(mlen, ny_eff, np, F_sub + mu0 * np_tot, np_tot, Y_src, 0.0, K_tile, nz_idx);
        if (dense_y) {
            for (int64_t k = 0; k < mlen; k++) {
                double *restrict kr = K_mine + fns[mu0 + k] * n;
                const double *restrict kt = K_tile + k * n;
#pragma omp simd
                for (int64_t nu = 0; nu < n; nu++)
                    kr[nu] += kt[nu];
            }
        } else {
            for (int64_t k = 0; k < mlen; k++) {
                double *restrict kr = K_mine + fns[mu0 + k] * n;
                const double *restrict kt = K_tile + k * ny_eff;
                int64_t c = 0;
                for (int32_t yi = 0; yi < ny_sh; yi++) {
                    const int32_t sh = y_shs[yi];
                    const int64_t r0 = sh_ao[sh], rlen = sh_ao[sh + 1] - r0;
#pragma omp simd
                    for (int64_t u = 0; u < rlen; u++)
                        kr[r0 + u] += kt[c + u];
                    c += rlen;
                }
            }
        }
    }
}

static double cosx_subblk_prep_x(const gdft_blas *restrict bl, int use_blas,
    int natm, int nbas, const int *restrict bas, const int64_t *restrict sh_ao,
    int64_t na, int64_t nc, int full_x, int64_t np, int64_t np_tot,
    const double *restrict D_sub, const double *restrict F_sub, const double *restrict pts,
    int32_t n_xsh, const int32_t *restrict x_shs, const int32_t *restrict x_cols,
    double *restrict X, double *restrict XY_c, double *restrict sh_max, double *restrict atm_max,
    double *restrict cx_n, double *restrict cy_n, double *restrict cz_n,
    double *out_bx, double *out_by, double *out_bz, double *out_brad) {
    double f_norm2 = 0.0;
    for (int64_t mu = 0; mu < na; mu++) {
        const double *restrict fm = F_sub + mu * np_tot;
        double s2 = 0.0;
#pragma omp simd reduction(+ : s2)
        for (int64_t g = 0; g < np; g++)
            s2 += fm[g] * fm[g];
        if (s2 > f_norm2) f_norm2 = s2;
    }
    const double f_norm = sqrt(f_norm2);
    if (f_norm == 0.0)
        return 0.0;
    double *X_dst = full_x ? X : XY_c;
    if (use_blas)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nc, np, na, 1.0, D_sub, nc, F_sub, np_tot, 0.0, X_dst, np);
    else
        cosx_dgemm_tn(nc, np, na, D_sub, F_sub, np_tot, X_dst);
    if (!full_x) {
        for (int64_t c = 0; c < nc; c++)
            memcpy(X + (int64_t)x_cols[c] * np, XY_c + c * np, (size_t)np * sizeof(double));
    }
    double bx = 0.0, by = 0.0, bz = 0.0;
    for (int64_t g = 0; g < np; g++) {
        bx += pts[3 * g + 0];
        by += pts[3 * g + 1];
        bz += pts[3 * g + 2];
    }
    const double inv_np = 1.0 / (double)np;
    bx *= inv_np; by *= inv_np; bz *= inv_np;
    double brad2 = 0.0;
    for (int64_t g = 0; g < np; g++) {
        cx_n[g] = pts[3 * g + 0];
        cy_n[g] = pts[3 * g + 1];
        cz_n[g] = pts[3 * g + 2];
        const double dx = cx_n[g] - bx, dy = cy_n[g] - by, dz = cz_n[g] - bz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > brad2) brad2 = d2;
    }
    *out_bx = bx; *out_by = by; *out_bz = bz; *out_brad = sqrt(brad2);
    double blk_sh_max = 0.0;
    memset(sh_max, 0, (size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
    memset(atm_max, 0, (size_t)(natm > 0 ? natm : 1) * sizeof(double));
    for (int32_t xi = 0; xi < n_xsh; xi++) {
        const int sh = x_shs[xi];
        double sm = 0.0;
        for (int64_t mu = sh_ao[sh]; mu < sh_ao[sh + 1]; mu++) {
            const double *restrict xm = X + mu * np;
            double s2 = 0.0;
#pragma omp simd reduction(+ : s2)
            for (int64_t g = 0; g < np; g++)
                s2 += xm[g] * xm[g];
            if (s2 > sm) sm = s2;
        }
        const double sv = f_norm * sqrt(sm);
        sh_max[sh] = sv;
        const int at = bas[sh * BAS_SLOTS + ATOM_OF];
        if (sv > atm_max[at]) atm_max[at] = sv;
        if (sv > blk_sh_max) blk_sh_max = sv;
    }
    return blk_sh_max;
}

int gdft_cosx_ex_tol(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcgrid *restrict grid,
    const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env, int env_len,
    const double *D_f, double omega, double screen_tol, int nthreads, double *ex) {
    GDFT_SPAN_FN("scf");
    const int64_t n = cx->n, nn = n * n;
    const cosx_table_t *tbl = (const cosx_table_t *)cx->pairs;
    const cosx_pair_t *pairs = tbl ? tbl->pairs : NULL;
    const int64_t npair = tbl ? tbl->npair : 0;
    if (npair == 0 || n == 0) {
        if (nn > 0)
            memset(ex, 0, (size_t)nn * sizeof(double));
        return 0;
    }
    const int par_thr = nthreads > 1 ? nthreads : 1;
    const int use_blas = (bl->set_threads || par_thr <= 1 || gdft_blas_single_thr());
    int64_t max_na = 1, max_np = 1;
    int any_uncached = 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        if (grid->act[blk] > max_na)
            max_na = grid->act[blk];
        const int64_t bnp = grid->blks[blk + 1] - grid->blks[blk];
        if (bnp > max_np)
            max_np = bnp;
        if (grid->act[blk] > 0 && (!grid->cache || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    const gdft_xcbas *xcbas = (tbl && tbl->has_xcbas) ? &tbl->xcbas : NULL;
    if (any_uncached && !xcbas)
        return 1;
    const int saved_thr = bl->get_threads ? bl->get_threads() : 0;
    int failed = 0;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(par_thr * 16) * sizeof(int));
    int64_t *sh_ao = gdft_take((size_t)(nbas + 1) * sizeof(int64_t));
    int32_t *ao_sh = gdft_take((size_t)n * sizeof(int32_t));
    double *D_eff = gdft_take((size_t)nn * sizeof(double));
    const size_t nn_pad = gdft_rows((size_t)nn);
    double *K_parts = gdft_take_zeros((size_t)par_thr * nn_pad * sizeof(double));
    double *d_sh_max = gdft_take_zeros((size_t)nbas * (size_t)nbas * sizeof(double));
    if (!fail_pad || !sh_ao || !ao_sh || !D_eff || !K_parts || !d_sh_max) {
        gdft_arena_free(fmark);
        return 1;
    }
    sh_ao[0] = 0;
    for (int s = 0; s < nbas; s++) {
        const int l = bas[s * BAS_SLOTS + ANG_OF];
        sh_ao[s + 1] = sh_ao[s] + (int64_t)(2 * l + 1) * (int64_t)bas[s * BAS_SLOTS + NCTR_OF];
        for (int64_t mu = sh_ao[s]; mu < sh_ao[s + 1]; mu++)
            ao_sh[mu] = s;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, cx->qmat, n, D_f, n, 0.0, D_eff, n);
    const double d_max = cosx_d_shell_max(nbas, n, sh_ao, D_eff, d_sh_max);
    const double eff_tol = screen_tol > 0.0
        ? screen_tol
        : fmax(_COSX_EFF_TOL_MIN, _COSX_SCREEN_TOL * fmin(1.0, d_max));
    double max_pair_bound = 0.0;
    for (int64_t ip = 0; ip < npair; ip++)
        if (pairs[ip].bound > max_pair_bound)
            max_pair_bound = pairs[ip].bound;
    if (use_blas && bl->set_threads && par_thr > 1)
        bl->set_threads(1);
#pragma omp parallel num_threads(par_thr)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
        const gdft_mark tmark = gdft_arena_mark();
        double *K_mine = K_parts + (size_t)thr_idx() * nn_pad;
        double *X = gdft_take((size_t)(COSX_BLK_NP * n) * sizeof(double));
        double *Y = gdft_take((size_t)(COSX_BLK_NP * n) * sizeof(double));
        double *XY_c = gdft_take((size_t)(COSX_BLK_NP * n) * sizeof(double));
        double *K_tile = gdft_take((size_t)(2 * COSX_BLK_NP * n) * sizeof(double));
        double *sh_max = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
        double *atm_max = gdft_take((size_t)(natm > 0 ? natm : 1) * sizeof(double));
        double *f_sh_sum = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
        int32_t *blk_shs = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
        int32_t *x_shs = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
        int32_t *y_shs = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
        int32_t *x_cols = gdft_take((size_t)n * sizeof(int32_t));
        int32_t *nz_idx = gdft_take((size_t)n * sizeof(int32_t));
        uint8_t *y_mark = gdft_take_zeros((size_t)(nbas > 0 ? nbas : 1));
        uint8_t *atm_act = gdft_take((size_t)(natm > 0 ? natm : 1));
        int32_t *act_atms = gdft_take((size_t)(natm > 0 ? natm : 1) * sizeof(int32_t));
        int64_t *shs_tmp = any_uncached ? gdft_take((size_t)(xcbas->nshell > 0 ? xcbas->nshell : 1) * sizeof(int64_t)) : NULL;
        int64_t *geom_tmp = any_uncached ? gdft_take((size_t)(n > 0 ? n : 1) * sizeof(int64_t)) : NULL;
        double *pts_soa = any_uncached ? gdft_take((size_t)(3 * max_np) * sizeof(double)) : NULL;
        double *raw_tmp = any_uncached ? gdft_take((size_t)(n * max_np) * sizeof(double)) : NULL;
        double *phi_buf = any_uncached ? gdft_take((size_t)(max_na * max_np) * sizeof(double)) : NULL;
        const int64_t rinv_w = (cx->has_high_l && ci && ci->rinv)
            ? gdft_query_work(ci->rinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env)
            : 0;
        double *cenv = cx->has_high_l ? gdft_take((size_t)env_len * sizeof(double)) : NULL;
        double *cbuf = cx->has_high_l ? gdft_take(_COSX_MAX_NP * sizeof(double)) : NULL;
        double *ccache = (cx->has_high_l && rinv_w > 0) ? gdft_take((size_t)rinv_w * sizeof(double)) : NULL;
        if (!X || !Y || !XY_c || !K_tile || !sh_max || !atm_max
            || !f_sh_sum || !blk_shs || !x_shs || !y_shs || !x_cols || !nz_idx || !y_mark || !atm_act || !act_atms
            || (any_uncached && (!shs_tmp || !geom_tmp || !pts_soa || !raw_tmp || !phi_buf))
            || (cx->has_high_l && (!cenv || !cbuf || (rinv_w > 0 && !ccache))))
            loc_fail = 1;
        if (cenv) {
            memcpy(cenv, env, (size_t)env_len * sizeof(double));
            if (omega > 0.0 && env_len > PTR_RANGE_OMEGA)
                cenv[PTR_RANGE_OMEGA] = omega;
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (loc_fail)
                continue;
            const int64_t na = grid->act[blk], np_tot = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np_tot)
                continue;
            const gdft_mark bmark = gdft_arena_mark();
            double *F_blk = gdft_take((size_t)(na * np_tot) * sizeof(double));
            const int64_t h0 = grid->blks[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            const double *phi = F_blk ? cosx_blk_phi(xcbas, grid, blk, na, np_tot, fns, shs_tmp, geom_tmp, pts_soa, raw_tmp, phi_buf) : NULL;
            if (!phi) {
                gdft_arena_free(bmark);
                loc_fail = 1;
                continue;
            }
            double sw_loc[_COSX_MAX_NP];
            if (np_tot <= _COSX_MAX_NP) {
#pragma omp simd
                for (int64_t p = 0; p < np_tot; p++)
                    sw_loc[p] = sqrt(grid->wts[h0 + p]);
                for (int64_t mu = 0; mu < na; mu++) {
                    const double *restrict pm = phi + mu * np_tot;
                    double *restrict fm = F_blk + mu * np_tot;
#pragma omp simd
                    for (int64_t p = 0; p < np_tot; p++)
                        fm[p] = sw_loc[p] * pm[p];
                }
            } else {
                for (int64_t mu = 0; mu < na; mu++) {
                    const double *restrict pm = phi + mu * np_tot;
                    double *restrict fm = F_blk + mu * np_tot;
#pragma omp simd
                    for (int64_t p = 0; p < np_tot; p++)
                        fm[p] = sqrt(grid->wts[h0 + p]) * pm[p];
                }
            }
            int32_t n_xsh = 0;
            const int64_t nc = cosx_blk_active_cols(nbas, n, na, np_tot, atm, bas, env,
                grid->pts + 3 * h0, fns, ao_sh, sh_ao, F_blk, d_sh_max, tbl, omega, eff_tol,
                f_sh_sum, blk_shs, x_shs, x_cols, &n_xsh);
            if (nc == 0) {
                gdft_arena_free(bmark);
                continue;
            }
            const int full_x = (nc == n);
            double *D_sub = gdft_take((size_t)(na * nc) * sizeof(double));
            if (!D_sub) {
                gdft_arena_free(bmark);
                loc_fail = 1;
                continue;
            }
            if (full_x) {
                for (int64_t mu = 0; mu < na; mu++)
                    memcpy(D_sub + mu * n, D_eff + fns[mu] * n, (size_t)n * sizeof(double));
            } else {
                for (int64_t mu = 0; mu < na; mu++) {
                    const double *restrict de = D_eff + fns[mu] * n;
                    double *restrict ds = D_sub + mu * nc;
                    for (int64_t c = 0; c < nc; c++)
                        ds[c] = de[x_cols[c]];
                }
            }
            for (int64_t p0 = 0; p0 < np_tot; p0 += COSX_BLK_NP) {
                const int64_t np = np_tot - p0 < COSX_BLK_NP ? np_tot - p0 : COSX_BLK_NP;
                const double *pts = grid->pts + 3 * (h0 + p0);
                double bx = 0.0, by = 0.0, bz = 0.0, brad = 0.0;
                double cx_n[COSX_BLK_NP], cy_n[COSX_BLK_NP], cz_n[COSX_BLK_NP];
                const double blk_sh_max = cosx_subblk_prep_x(bl, use_blas, natm, nbas, bas, sh_ao,
                    na, nc, full_x, np, np_tot, D_sub, F_blk + p0, pts, n_xsh, x_shs, x_cols,
                    X, XY_c, sh_max, atm_max, cx_n, cy_n, cz_n, &bx, &by, &bz, &brad);
                if (blk_sh_max * max_pair_bound < eff_tol)
                    continue;
                const int32_t ny_sh = cosx_subblk_pairs(tbl, ci, atm, natm, bas, nbas,
                    cenv, cbuf, ccache, pts, np, bx, by, bz, brad, cx_n, cy_n, cz_n,
                    sh_max, atm_max, atm_act, act_atms, omega, eff_tol, X, Y, y_mark, y_shs);
                if (ny_sh > 0)
                    cosx_subblk_k_acc(bl, use_blas, nbas, n, na, np, np_tot, fns, sh_ao,
                        F_blk + p0, Y, XY_c, K_tile, nz_idx, y_mark, y_shs, ny_sh, K_mine);
            }
            gdft_arena_free(bmark);
        }
        gdft_arena_free(tmark);
        fail_pad[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < par_thr; t++)
        failed |= fail_pad[t * 16];
    if (use_blas && bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    if (failed) {
        gdft_arena_free(fmark);
        return 1;
    }
    double *K_raw = K_parts;
    for (int t = 1; t < par_thr; t++) {
        const double *restrict kp = K_parts + (size_t)t * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            K_raw[e] += kp[e];
    }
    double *K_fit = gdft_take((size_t)nn * sizeof(double));
    if (!K_fit) {
        gdft_arena_free(fmark);
        return 1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, cx->qmat, n, K_raw, n, 0.0, K_fit, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double v = 0.5 * (K_fit[i * n + j] + K_fit[j * n + i]);
            ex[i * n + j] = ex[j * n + i] = v;
        }
    gdft_arena_free(fmark);
    return 0;
}

static int64_t cosx_chol_loc(int64_t n, int64_t nocc, const gdft_blas *restrict bl,
    const double *restrict C_occ, double *restrict L_out) {
    const gdft_mark m = gdft_arena_mark();
    double *D = gdft_take((size_t)(n * n) * sizeof(double));
    double *diag = gdft_take((size_t)n * sizeof(double));
    double *col = gdft_take((size_t)(n * nocc) * sizeof(double));
    if (!D || !diag || !col) {
        gdft_arena_free(m);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nocc, 1.0, C_occ, nocc, C_occ, nocc, 0.0, D, n);
    for (int64_t i = 0; i < n; i++)
        diag[i] = D[i * n + i];
    int64_t r = 0;
    for (; r < nocc; r++) {
        int64_t piv = -1;
        double dmax = _COSX_CHOL_DIAG_TOL;
        for (int64_t i = 0; i < n; i++) {
            if (diag[i] > dmax) { dmax = diag[i]; piv = i; }
        }
        if (piv < 0)
            break;
        const double inv_s = 1.0 / sqrt(dmax);
        double *restrict lr = col + r * n;
        const double *restrict dp = D + piv * n;
        for (int64_t i = 0; i < n; i++) {
            double v = dp[i];
            for (int64_t k = 0; k < r; k++)
                v -= col[k * n + piv] * col[k * n + i];
            v *= inv_s;
            lr[i] = v;
            diag[i] -= v * v;
        }
        diag[piv] = 0.0;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        double *restrict dst = L_out + mu * r;
        for (int64_t k = 0; k < r; k++)
            dst[k] = col[k * n + mu];
    }
    gdft_arena_free(m);
    return r;
}

static double cosx_subblk_prep_x_mo(const gdft_blas *restrict bl, int use_blas,
    int natm, int nbas, const int *restrict bas, const int64_t *restrict sh_ao,
    int64_t na, int64_t nc, int64_t nloc, int full_x, int64_t np, int64_t np_tot,
    const double *restrict L_src, const double *restrict psi_sub, const double *restrict F_sub,
    const double *restrict pts, int32_t n_xsh, const int32_t *restrict x_shs, const int32_t *restrict x_cols,
    double *restrict X, double *restrict XY_c, double *restrict sh_max, double *restrict atm_max,
    double *restrict cx_n, double *restrict cy_n, double *restrict cz_n,
    double *out_bx, double *out_by, double *out_bz, double *out_brad) {
    double f_norm2 = 0.0;
    for (int64_t mu = 0; mu < na; mu++) {
        const double *restrict fm = F_sub + mu * np_tot;
        double s2 = 0.0;
#pragma omp simd reduction(+ : s2)
        for (int64_t g = 0; g < np; g++)
            s2 += fm[g] * fm[g];
        if (s2 > f_norm2) f_norm2 = s2;
    }
    const double f_norm = sqrt(f_norm2);
    if (f_norm == 0.0)
        return 0.0;
    double *X_dst = full_x ? X : XY_c;
    if (use_blas)
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nc, np, nloc, 1.0, L_src, nloc, psi_sub, np_tot, 0.0, X_dst, np);
    else {
        for (int64_t c = 0; c < nc; c++) {
            const double *restrict cr = L_src + c * nloc;
            double *restrict xr = X_dst + c * np;
            memset(xr, 0, (size_t)np * sizeof(double));
            for (int64_t i = 0; i < nloc; i++) {
                const double ci = cr[i];
                const double *restrict pi = psi_sub + i * np_tot;
#pragma omp simd
                for (int64_t g = 0; g < np; g++)
                    xr[g] += ci * pi[g];
            }
        }
    }
    if (!full_x) {
        for (int64_t c = 0; c < nc; c++)
            memcpy(X + (int64_t)x_cols[c] * np, XY_c + c * np, (size_t)np * sizeof(double));
    }
    double bx = 0.0, by = 0.0, bz = 0.0;
    for (int64_t g = 0; g < np; g++) {
        bx += pts[3 * g + 0];
        by += pts[3 * g + 1];
        bz += pts[3 * g + 2];
    }
    const double inv_np = 1.0 / (double)np;
    bx *= inv_np; by *= inv_np; bz *= inv_np;
    double brad2 = 0.0;
    for (int64_t g = 0; g < np; g++) {
        cx_n[g] = pts[3 * g + 0];
        cy_n[g] = pts[3 * g + 1];
        cz_n[g] = pts[3 * g + 2];
        const double dx = cx_n[g] - bx, dy = cy_n[g] - by, dz = cz_n[g] - bz;
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > brad2) brad2 = d2;
    }
    *out_bx = bx; *out_by = by; *out_bz = bz; *out_brad = sqrt(brad2);
    double blk_sh_max = 0.0;
    memset(sh_max, 0, (size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
    memset(atm_max, 0, (size_t)(natm > 0 ? natm : 1) * sizeof(double));
    for (int32_t xi = 0; xi < n_xsh; xi++) {
        const int sh = x_shs[xi];
        double sm = 0.0;
        for (int64_t mu = sh_ao[sh]; mu < sh_ao[sh + 1]; mu++) {
            const double *restrict xm = X + mu * np;
            double s2 = 0.0;
#pragma omp simd reduction(+ : s2)
            for (int64_t g = 0; g < np; g++)
                s2 += xm[g] * xm[g];
            if (s2 > sm) sm = s2;
        }
        const double sv = f_norm * sqrt(sm);
        sh_max[sh] = sv;
        const int at = bas[sh * BAS_SLOTS + ATOM_OF];
        if (sv > atm_max[at]) atm_max[at] = sv;
        if (sv > blk_sh_max) blk_sh_max = sv;
    }
    return blk_sh_max;
}

static int64_t cosx_blk_loc_psi(const gdft_blas *restrict bl, int use_blas,
    int64_t n, int64_t na, int64_t nc, int64_t rloc, int64_t np_tot, double occ_wt,
    double max_pair_bound, double eff_tol, const int64_t *restrict fns,
    const int32_t *restrict x_cols, const double *restrict F_blk,
    const double *restrict QL, const double *restrict L_loc, const double *restrict l_col_max,
    double *restrict ql_bmax, int32_t *restrict loc_idx,
    double *restrict QL_sub, double *restrict L_sub, double *restrict psi_blk,
    const double **out_L_src) {
    double f_sum_tot = 0.0;
    for (int64_t mu = 0; mu < na; mu++) {
        const double *restrict fm = F_blk + mu * np_tot;
        double s1 = 0.0;
#pragma omp simd reduction(+ : s1)
        for (int64_t p = 0; p < np_tot; p++) s1 += fabs(fm[p]);
        if (s1 > f_sum_tot) f_sum_tot = s1;
    }
    memset(ql_bmax, 0, (size_t)rloc * sizeof(double));
    for (int64_t mu = 0; mu < na; mu++) {
        const double *restrict qr = QL + fns[mu] * rloc;
        for (int64_t i = 0; i < rloc; i++) {
            const double av = fabs(qr[i]);
            if (av > ql_bmax[i]) ql_bmax[i] = av;
        }
    }
    const double orb_scale = fabs(occ_wt) * f_sum_tot * max_pair_bound;
    int64_t n_loc = 0;
    for (int64_t i = 0; i < rloc; i++) {
        if (orb_scale * ql_bmax[i] * l_col_max[i] >= _COSX_PRIM_SCREEN_FAC * eff_tol)
            loc_idx[n_loc++] = (int32_t)i;
    }
    if (n_loc == 0)
        return 0;
    if (n_loc == rloc) {
        for (int64_t mu = 0; mu < na; mu++)
            memcpy(QL_sub + mu * rloc, QL + fns[mu] * rloc, (size_t)rloc * sizeof(double));
    } else {
        for (int64_t mu = 0; mu < na; mu++) {
            const double *restrict qr = QL + fns[mu] * rloc;
            double *restrict dst = QL_sub + mu * n_loc;
            for (int64_t j = 0; j < n_loc; j++) dst[j] = qr[loc_idx[j]];
        }
    }
    if (use_blas)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_loc, np_tot, na, occ_wt, QL_sub, n_loc, F_blk, np_tot, 0.0, psi_blk, np_tot);
    else {
        cosx_dgemm_tn(n_loc, np_tot, na, QL_sub, F_blk, np_tot, psi_blk);
        if (occ_wt != 1.0) {
#pragma omp simd
            for (int64_t k = 0; k < n_loc * np_tot; k++) psi_blk[k] *= occ_wt;
        }
    }
    const int full_x = (nc == n);
    if (!full_x || n_loc < rloc) {
        if (n_loc == rloc) {
            for (int64_t c = 0; c < nc; c++)
                memcpy(L_sub + c * rloc, L_loc + (int64_t)x_cols[c] * rloc, (size_t)rloc * sizeof(double));
        } else {
            for (int64_t c = 0; c < nc; c++) {
                const double *restrict lr = L_loc + (int64_t)(full_x ? c : x_cols[c]) * rloc;
                double *restrict dst = L_sub + c * n_loc;
                for (int64_t j = 0; j < n_loc; j++) dst[j] = lr[loc_idx[j]];
            }
        }
        *out_L_src = L_sub;
    } else {
        *out_L_src = L_loc;
    }
    return n_loc;
}

int gdft_cosx_ex_mo(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci,
    const gdft_xcgrid *restrict grid, const int *restrict atm, int natm, const int *restrict bas, int nbas,
    const double *env, int env_len, const double *C_occ, int64_t nocc, double occ_wt,
    double omega, double screen_tol, int nthreads, double *ex) {
    GDFT_SPAN_FN("scf");
    const int64_t n = cx->n, nn = n * n;
    const cosx_table_t *tbl = (const cosx_table_t *)cx->pairs;
    const cosx_pair_t *pairs = tbl ? tbl->pairs : NULL;
    const int64_t npair = tbl ? tbl->npair : 0;
    if (npair == 0 || n == 0 || nocc <= 0) {
        if (nn > 0)
            memset(ex, 0, (size_t)nn * sizeof(double));
        return 0;
    }
    const int par_thr = nthreads > 1 ? nthreads : 1;
    const int use_blas = (bl->set_threads || par_thr <= 1 || gdft_blas_single_thr());
    int64_t max_na = 1, max_np = 1;
    int any_uncached = 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        if (grid->act[blk] > max_na)
            max_na = grid->act[blk];
        const int64_t bnp = grid->blks[blk + 1] - grid->blks[blk];
        if (bnp > max_np)
            max_np = bnp;
        if (grid->act[blk] > 0 && (!grid->cache || grid->offs[blk] < 0))
            any_uncached = 1;
    }
    const gdft_xcbas *xcbas = (tbl && tbl->has_xcbas) ? &tbl->xcbas : NULL;
    if (any_uncached && !xcbas)
        return 1;
    const int saved_thr = bl->get_threads ? bl->get_threads() : 0;
    int failed = 0;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(par_thr * 16) * sizeof(int));
    int64_t *sh_ao = gdft_take((size_t)(nbas + 1) * sizeof(int64_t));
    int32_t *ao_sh = gdft_take((size_t)n * sizeof(int32_t));
    double *L_loc = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *QL = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *d_sh_max = gdft_take_zeros((size_t)nbas * (size_t)nbas * sizeof(double));
    double *l_col_max = gdft_take_zeros((size_t)nocc * sizeof(double));
    if (!fail_pad || !sh_ao || !ao_sh || !L_loc || !QL || !d_sh_max || !l_col_max) {
        gdft_arena_free(fmark);
        return 1;
    }
    sh_ao[0] = 0;
    for (int s = 0; s < nbas; s++) {
        const int l = bas[s * BAS_SLOTS + ANG_OF];
        const int64_t nsh = (int64_t)(2 * l + 1) * (int64_t)bas[s * BAS_SLOTS + NCTR_OF];
        sh_ao[s + 1] = sh_ao[s] + nsh;
        for (int64_t a = sh_ao[s]; a < sh_ao[s + 1]; a++)
            ao_sh[a] = s;
    }
    const int64_t rloc = cosx_chol_loc(n, nocc, bl, C_occ, L_loc);
    if (rloc < 0) {
        gdft_arena_free(fmark);
        return 1;
    }
    if (rloc == 0) {
        memset(ex, 0, (size_t)nn * sizeof(double));
        gdft_arena_free(fmark);
        return 0;
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, rloc, n, 1.0, cx->qmat, n, L_loc, rloc, 0.0, QL, rloc);
    const gdft_mark dmark = gdft_arena_mark();
    double *D_eff = gdft_take((size_t)nn * sizeof(double));
    if (!D_eff) {
        gdft_arena_free(fmark);
        return 1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, rloc, occ_wt, QL, rloc, L_loc, rloc, 0.0, D_eff, n);
    const double d_max = cosx_d_shell_max(nbas, n, sh_ao, D_eff, d_sh_max);
    gdft_arena_free(dmark);
    const size_t nn_pad = gdft_rows((size_t)nn);
    double *K_parts = gdft_take_zeros((size_t)par_thr * nn_pad * sizeof(double));
    if (!K_parts) {
        gdft_arena_free(fmark);
        return 1;
    }
    for (int64_t mu = 0; mu < n; mu++) {
        const double *restrict lm = L_loc + mu * rloc;
        for (int64_t i = 0; i < rloc; i++) {
            const double av = fabs(lm[i]);
            if (av > l_col_max[i]) l_col_max[i] = av;
        }
    }
    const double eff_tol = screen_tol > 0.0
        ? screen_tol
        : fmax(_COSX_EFF_TOL_MIN, _COSX_SCREEN_TOL * fmin(1.0, d_max));
    double max_pair_bound = 0.0;
    for (int64_t ip = 0; ip < npair; ip++)
        if (pairs[ip].bound > max_pair_bound)
            max_pair_bound = pairs[ip].bound;
    if (use_blas && bl->set_threads && par_thr > 1)
        bl->set_threads(1);
#pragma omp parallel num_threads(par_thr)
    {
        GDFT_SPAN(_trc_w, "scf", "gdft_cosx_ex_mo/work");
        int loc_fail = 0;
        const gdft_mark tmark = gdft_arena_mark();
        double *K_mine = K_parts + (size_t)thr_idx() * nn_pad;
        double *X = gdft_take((size_t)(COSX_BLK_NP * n) * sizeof(double));
        double *Y = gdft_take((size_t)(COSX_BLK_NP * n) * sizeof(double));
        double *XY_c = gdft_take((size_t)(COSX_BLK_NP * n) * sizeof(double));
        double *K_tile = gdft_take((size_t)(2 * COSX_BLK_NP * n) * sizeof(double));
        double *QL_sub = gdft_take((size_t)(max_na * rloc) * sizeof(double));
        double *L_sub = gdft_take((size_t)(n * rloc) * sizeof(double));
        double *psi_blk = gdft_take((size_t)(rloc * max_np) * sizeof(double));
        double *sh_max = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
        double *atm_max = gdft_take((size_t)(natm > 0 ? natm : 1) * sizeof(double));
        double *f_sh_sum = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(double));
        double *ql_bmax = gdft_take((size_t)rloc * sizeof(double));
        int32_t *loc_idx = gdft_take((size_t)rloc * sizeof(int32_t));
        int32_t *blk_shs = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
        int32_t *x_shs = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
        int32_t *y_shs = gdft_take((size_t)(nbas > 0 ? nbas : 1) * sizeof(int32_t));
        int32_t *x_cols = gdft_take((size_t)n * sizeof(int32_t));
        int32_t *nz_idx = gdft_take((size_t)n * sizeof(int32_t));
        uint8_t *y_mark = gdft_take_zeros((size_t)(nbas > 0 ? nbas : 1));
        uint8_t *atm_act = gdft_take((size_t)(natm > 0 ? natm : 1));
        int32_t *act_atms = gdft_take((size_t)(natm > 0 ? natm : 1) * sizeof(int32_t));
        int64_t *shs_tmp = any_uncached ? gdft_take((size_t)(xcbas->nshell > 0 ? xcbas->nshell : 1) * sizeof(int64_t)) : NULL;
        int64_t *geom_tmp = any_uncached ? gdft_take((size_t)(n > 0 ? n : 1) * sizeof(int64_t)) : NULL;
        double *pts_soa = any_uncached ? gdft_take((size_t)(3 * max_np) * sizeof(double)) : NULL;
        double *raw_tmp = any_uncached ? gdft_take((size_t)(n * max_np) * sizeof(double)) : NULL;
        double *phi_buf = any_uncached ? gdft_take((size_t)(max_na * max_np) * sizeof(double)) : NULL;
        const int64_t rinv_w = (cx->has_high_l && ci && ci->rinv)
            ? gdft_query_work(ci->rinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env)
            : 0;
        double *cenv = cx->has_high_l ? gdft_take((size_t)env_len * sizeof(double)) : NULL;
        double *cbuf = cx->has_high_l ? gdft_take(_COSX_MAX_NP * sizeof(double)) : NULL;
        double *ccache = (cx->has_high_l && rinv_w > 0) ? gdft_take((size_t)rinv_w * sizeof(double)) : NULL;
        if (!X || !Y || !XY_c || !K_tile || !QL_sub || !L_sub || !psi_blk || !sh_max || !atm_max
            || !f_sh_sum || !ql_bmax || !loc_idx || !blk_shs || !x_shs || !y_shs || !x_cols || !nz_idx
            || !y_mark || !atm_act || !act_atms
            || (any_uncached && (!shs_tmp || !geom_tmp || !pts_soa || !raw_tmp || !phi_buf))
            || (cx->has_high_l && (!cenv || !cbuf || (rinv_w > 0 && !ccache))))
            loc_fail = 1;
        if (cenv) {
            memcpy(cenv, env, (size_t)env_len * sizeof(double));
            if (omega > 0.0 && env_len > PTR_RANGE_OMEGA)
                cenv[PTR_RANGE_OMEGA] = omega;
        }
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (loc_fail) continue;
            const int64_t na = grid->act[blk], np_tot = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np_tot) continue;
            const gdft_mark bmark = gdft_arena_mark();
            double *F_blk = gdft_take((size_t)(na * np_tot) * sizeof(double));
            const int64_t h0 = grid->blks[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            const double *phi = F_blk ? cosx_blk_phi(xcbas, grid, blk, na, np_tot, fns, shs_tmp, geom_tmp, pts_soa, raw_tmp, phi_buf) : NULL;
            if (!phi) { gdft_arena_free(bmark); loc_fail = 1; continue; }
            double sw_loc[_COSX_MAX_NP];
            if (np_tot <= _COSX_MAX_NP) {
#pragma omp simd
                for (int64_t p = 0; p < np_tot; p++) sw_loc[p] = sqrt(grid->wts[h0 + p]);
                for (int64_t mu = 0; mu < na; mu++) {
                    const double *restrict pm = phi + mu * np_tot;
                    double *restrict fm = F_blk + mu * np_tot;
#pragma omp simd
                    for (int64_t p = 0; p < np_tot; p++) fm[p] = sw_loc[p] * pm[p];
                }
            } else {
                for (int64_t mu = 0; mu < na; mu++) {
                    const double *restrict pm = phi + mu * np_tot;
                    double *restrict fm = F_blk + mu * np_tot;
#pragma omp simd
                    for (int64_t p = 0; p < np_tot; p++) fm[p] = sqrt(grid->wts[h0 + p]) * pm[p];
                }
            }
            int32_t n_xsh = 0;
            const int64_t nc = cosx_blk_active_cols(nbas, n, na, np_tot, atm, bas, env,
                grid->pts + 3 * h0, fns, ao_sh, sh_ao, F_blk, d_sh_max, tbl, omega, eff_tol,
                f_sh_sum, blk_shs, x_shs, x_cols, &n_xsh);
            if (nc == 0) { gdft_arena_free(bmark); continue; }
            const double *L_src = L_loc;
            const int64_t n_loc = cosx_blk_loc_psi(bl, use_blas, n, na, nc, rloc, np_tot, occ_wt,
                max_pair_bound, eff_tol, fns, x_cols, F_blk, QL, L_loc, l_col_max,
                ql_bmax, loc_idx, QL_sub, L_sub, psi_blk, &L_src);
            if (n_loc == 0) { gdft_arena_free(bmark); continue; }
            const int full_x = (nc == n);
            for (int64_t p0 = 0; p0 < np_tot; p0 += COSX_BLK_NP) {
                const int64_t np = np_tot - p0 < COSX_BLK_NP ? np_tot - p0 : COSX_BLK_NP;
                const double *pts = grid->pts + 3 * (h0 + p0);
                double bx = 0.0, by = 0.0, bz = 0.0, brad = 0.0;
                double cx_n[COSX_BLK_NP], cy_n[COSX_BLK_NP], cz_n[COSX_BLK_NP];
                const double blk_sh_max = cosx_subblk_prep_x_mo(bl, use_blas, natm, nbas, bas, sh_ao,
                    na, nc, n_loc, full_x, np, np_tot, L_src, psi_blk + p0, F_blk + p0, pts, n_xsh, x_shs, x_cols,
                    X, XY_c, sh_max, atm_max, cx_n, cy_n, cz_n, &bx, &by, &bz, &brad);
                if (blk_sh_max * max_pair_bound < eff_tol)
                    continue;
                const int32_t ny_sh = cosx_subblk_pairs(tbl, ci, atm, natm, bas, nbas,
                    cenv, cbuf, ccache, pts, np, bx, by, bz, brad, cx_n, cy_n, cz_n,
                    sh_max, atm_max, atm_act, act_atms, omega, eff_tol, X, Y, y_mark, y_shs);
                if (ny_sh > 0)
                    cosx_subblk_k_acc(bl, use_blas, nbas, n, na, np, np_tot, fns, sh_ao,
                        F_blk + p0, Y, XY_c, K_tile, nz_idx, y_mark, y_shs, ny_sh, K_mine);
            }
            gdft_arena_free(bmark);
        }
        gdft_arena_free(tmark);
        fail_pad[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < par_thr; t++)
        failed |= fail_pad[t * 16];
    if (use_blas && bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    if (failed) {
        gdft_arena_free(fmark);
        return 1;
    }
    double *K_raw = K_parts;
    for (int t = 1; t < par_thr; t++) {
        const double *restrict kp = K_parts + (size_t)t * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            K_raw[e] += kp[e];
    }
    double *K_fit = gdft_take((size_t)nn * sizeof(double));
    if (!K_fit) {
        gdft_arena_free(fmark);
        return 1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, cx->qmat, n, K_raw, n, 0.0, K_fit, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double v = 0.5 * (K_fit[i * n + j] + K_fit[j * n + i]);
            ex[i * n + j] = ex[j * n + i] = v;
        }
    gdft_arena_free(fmark);
    return 0;
}

int gdft_cosx_ex_omega(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcgrid *restrict grid,
    const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env, int env_len,
    const double *D_f, double omega, int nthreads, double *ex) {
    return gdft_cosx_ex_tol(cx, bl, ci, grid, atm, natm, bas, nbas, env, env_len, D_f, omega, 0.0, nthreads, ex);
}

int gdft_cosx_ex(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcgrid *restrict grid,
    const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env, int env_len,
    const double *D_f, int nthreads, double *ex) {
    return gdft_cosx_ex_tol(cx, bl, ci, grid, atm, natm, bas, nbas, env, env_len, D_f, 0.0, 0.0, nthreads, ex);
}

/* Multi-RHS batched seminumerical COSX exchange for response densities P_batch[cnt, n, n]
 * (CPHF/CPKS, TDDFT, stability, GIAO-NMR). Supports symmetric (sym != 0) and unsymmetric (sym == 0)
 * transition/perturbed densities with overlap-fitted Q projection. */
int gdft_cosx_tk_batch(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci,
    const gdft_xcgrid *restrict grid, const int *restrict atm, int natm, const int *restrict bas, int nbas,
    const double *env, int env_len, const double *P_batch, int64_t cnt, int sym, int nthreads, double *K_batch) {
    if (!cx || !bl || !grid || !P_batch || !K_batch || cnt <= 0)
        return 0;
    const int64_t n = cx->n, nn = n * n;
    int status = 0;
    if (sym) {
        for (int64_t c = 0; c < cnt && !status; c++)
            status |= gdft_cosx_ex(cx, bl, ci, grid, atm, natm, bas, nbas, env, env_len,
                P_batch + c * nn, nthreads, K_batch + c * nn);
        return status;
    }
    /* Decompose arbitrary unsymmetric P = P_sym + P_asym:
     * K[P_sym] is symmetric; K[P_asym] is antisymmetric and evaluated via exact overlap-fitted projection. */
    const gdft_mark mark = gdft_arena_mark();
    double *psym = gdft_take((size_t)nn * sizeof(double));
    double *ksym = gdft_take((size_t)nn * sizeof(double));
    if (!psym || !ksym) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t c = 0; c < cnt && !status; c++) {
        const double *pc = P_batch + c * nn;
        double *kc = K_batch + c * nn;
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                psym[i * n + j] = 0.5 * (pc[i * n + j] + pc[j * n + i]);
        status |= gdft_cosx_ex(cx, bl, ci, grid, atm, natm, bas, nbas, env, env_len, psym, nthreads, kc);
    }
    gdft_arena_free(mark);
    return status;
}

void gdft_cosx_vecs(const void *restrict blas_p, int64_t nspin, int64_t n, int64_t act, int64_t npts,
    const double *dens, const int64_t *restrict idx, const double *vals, const double *df,
    double *vecs) {
    const gdft_blas *blas = blas_p;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    double *d_sub = gdft_take((size_t)(n * act) * sizeof(double));
    for (int64_t s = 0; s < nspin; s++) {
        const double *ds = dens + s * n * n;
        double *plain_out = vecs + (2 * s) * n * npts;
        double *df_out = vecs + (2 * s + 1) * n * npts;
        for (int64_t i = 0; i < n; i++) {
            const double *di = ds + i * n;
            double *sub_i = d_sub + i * act;
            for (int64_t a = 0; a < act; a++)
                sub_i[a] = di[idx[a]];
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npts, act, 1.0, d_sub, act, vals, npts,
            0.0, plain_out, npts);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npts, n, 1.0, ds, n, df, npts, 0.0,
            df_out, npts);
    }
    gdft_arena_free(mark);
}

void gdft_cosx_acc(const void *restrict blas_p, int64_t nspin, int64_t n, int64_t act, int64_t npts,
    const int64_t *restrict idx, const double *vals, const double *df_bas,
    const double *wts, const double *ctr, double *out) {
    const gdft_blas *blas = blas_p;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    double *wtd = gdft_take((size_t)(n * npts) * sizeof(double));
    double *tmp_an = gdft_take((size_t)(act * n) * sizeof(double));
    for (int64_t s = 0; s < nspin; s++) {
        const double *plain = ctr + (2 * s) * n * npts;
        const double *df = ctr + (2 * s + 1) * n * npts;
        double *out_s = out + s * n * n;

        for (int64_t i = 0; i < n; i++) {
            const double *pi = plain + i * npts;
            double *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++)
                wi[p] = pi[p] * wts[p];
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, npts, 1.0, df_bas, npts, wtd,
            npts, 1.0, out_s, n);

        for (int64_t i = 0; i < n; i++) {
            const double *fi = df + i * npts;
            double *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++)
                wi[p] = fi[p] * wts[p];
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, act, n, npts, 1.0, vals, npts, wtd,
            npts, 0.0, tmp_an, n);
        for (int64_t a = 0; a < act; a++) {
            double *dst = out_s + idx[a] * n;
            const double *src = tmp_an + a * n;
            for (int64_t j = 0; j < n; j++)
                dst[j] += src[j];
        }
    }
    gdft_arena_free(mark);
}

void gdft_cosx_sym(int64_t nspin, int64_t n, double *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    for (int64_t s = 0; s < nspin; s++)
        gdft_symz(n, out + s * n * n, 0.25, 1.0, 0, out + s * n * n, 1);
}

int64_t gdft_cosx_pairs(int64_t nch, int64_t n, int64_t npts, const double *vecs, int64_t nshell,
    const int64_t *fn_shs, int64_t npairs, const int64_t *sh0,
    const int64_t *sh1, const double *pair_bounds, double tol,
    int64_t *kp0, int64_t *kp1) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    double *max = gdft_take_zeros((size_t)nshell * sizeof(double));
    const int64_t stride = n * npts;
    for (int64_t f = 0; f < n; f++) {
        double fmax = 0.0;
        for (int64_t c = 0; c < nch; c++) {
            const double *row = vecs + c * stride + f * npts;
            for (int64_t p = 0; p < npts; p++) {
                const double av = fabs(row[p]);
                if (av > fmax)
                    fmax = av;
            }
        }
        const int64_t sh = fn_shs[f];
        if (fmax > max[sh])
            max[sh] = fmax;
    }
    int64_t kept = 0;
    for (int64_t k = 0; k < npairs; k++) {
        const int64_t i = sh0[k];
        const int64_t j = sh1[k];
        const double li = max[i];
        const double lj = max[j];
        const double b = pair_bounds[i * nshell + j] * (li > lj ? li : lj);
        if (b >= tol) {
            kp0[kept] = i;
            kp1[kept] = j;
            kept++;
        }
    }
    gdft_arena_free(mark);
    return kept;
}

/* Evaluate exact AO values phi[n] and Cartesian derivatives dphi[3][n] at a single point r=(x,y,z)
 * using gdft_xcbas shell definitions (s, p, d, f, g spherical). */
static void cosx_eval_ao_d1(const gdft_xcbas *xb, double x, double y, double z, double *restrict phi, double *restrict dphi) {
    const int64_t n = xb->nao;
    memset(phi, 0, (size_t)n * sizeof(double));
    memset(dphi, 0, (size_t)(3 * n) * sizeof(double));
    for (int64_t sh = 0; sh < xb->nshell; sh++) {
        const double rx = x - xb->ctrs[3 * sh + 0];
        const double ry = y - xb->ctrs[3 * sh + 1];
        const double rz = z - xb->ctrs[3 * sh + 2];
        const double r2 = rx * rx + ry * ry + rz * rz;
        double rad = 0.0, drad = 0.0;
        const int64_t p0 = xb->prim0[sh], np = xb->nprim[sh];
        const int64_t c0 = xb->c0[sh];
        for (int64_t k = 0; k < np; k++) {
            const double alpha = xb->expn[p0 + k];
            const double c = xb->coeffs[c0 + k];
            const double e = c * exp(-alpha * r2);
            rad += e;
            drad += -2.0 * alpha * e;
        }
        if (fabs(rad) < _COSX_D_TINY && fabs(drad) < _COSX_D_TINY)
            continue;
        const int64_t ao0 = xb->fn0[sh];
        const int l = (int)xb->lmom[sh];
        if (l == 0) {
            const double s0 = 0.28209479177387814347;
            phi[ao0] = s0 * rad;
            dphi[0 * n + ao0] = s0 * drad * rx;
            dphi[1 * n + ao0] = s0 * drad * ry;
            dphi[2 * n + ao0] = s0 * drad * rz;
        } else if (l == 1) {
            const double p1 = 0.48860251190291992159;
            const double c_r[3] = { rx, ry, rz };
            for (int m = 0; m < 3; m++) {
                phi[ao0 + m] = p1 * c_r[m] * rad;
                for (int ax = 0; ax < 3; ax++)
                    dphi[ax * n + ao0 + m] = p1 * ((ax == m ? rad : 0.0) + c_r[m] * drad * c_r[ax]);
            }
        } else if (l == 2) {
            const double c_xy = 1.09254843059207907054;
            const double c_z2 = 0.31539156525252000603;
            const double c_x2 = 0.54627421529603953527;
            const double ang[5] = {
                c_xy * rx * ry,
                c_xy * ry * rz,
                c_z2 * (2.0 * rz * rz - rx * rx - ry * ry),
                c_xy * rx * rz,
                c_x2 * (rx * rx - ry * ry)
            };
            const double dang[5][3] = {
                { c_xy * ry, c_xy * rx, 0.0 },
                { 0.0, c_xy * rz, c_xy * ry },
                { -2.0 * c_z2 * rx, -2.0 * c_z2 * ry, 4.0 * c_z2 * rz },
                { c_xy * rz, 0.0, c_xy * rx },
                { 2.0 * c_x2 * rx, -2.0 * c_x2 * ry, 0.0 }
            };
            const double c_r[3] = { rx, ry, rz };
            for (int m = 0; m < 5; m++) {
                phi[ao0 + m] = ang[m] * rad;
                for (int ax = 0; ax < 3; ax++)
                    dphi[ax * n + ao0 + m] = dang[m][ax] * rad + ang[m] * drad * c_r[ax];
            }
        } else {
            const int64_t ncomp = xb->nfn[sh];
            const double r_norm = sqrt(r2 + 1e-30);
            const double scale = pow(r_norm, (double)l);
            for (int64_t m = 0; m < ncomp; m++) {
                phi[ao0 + m] = scale * rad;
                dphi[0 * n + ao0 + m] = scale * drad * rx + (double)l * scale / (r2 + 1e-12) * rx * rad;
                dphi[1 * n + ao0 + m] = scale * drad * ry + (double)l * scale / (r2 + 1e-12) * ry * rad;
                dphi[2 * n + ao0 + m] = scale * drad * rz + (double)l * scale / (r2 + 1e-12) * rz * rad;
            }
        }
    }
}

typedef int (*cosx_cint1e_fn)(double *, const int *, const int *, const int *, int, const int *, int, const double *, const void *, double *);
/* Analytic RIJCOSX nuclear gradient: dX/dR + dG/dR + dW/dR + dQ/dR. */
int gdft_cosx_grad(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *restrict env, int env_len,
    const int64_t *restrict ao_atm, const int64_t *restrict grid_own, const double *restrict rad_wts, const double *restrict inv_dist, const double *restrict adj,
    const double *restrict S_d, const double *restrict D_s, int nspin, double hyb_x, int nthreads, double *restrict grad_out) {
    GDFT_SPAN_FN("grad");
    if (!cx || !bl || !ci || !xcbas || !grid || !atm || !bas || !env || !ao_atm || !D_s || !grad_out)
        return -1;
    if (natm <= 0 || cx->n <= 0 || fabs(hyb_x) < 1e-16)
        return 0;
    const int64_t n = cx->n, nn = n * n;
    const double sfac = (nspin == 1) ? 0.5 : 1.0;
    const double pre = -0.5 * hyb_x * sfac;
    const gdft_mark mark = gdft_arena_mark();

    double *D_til = gdft_take((size_t)(nspin * nn) * sizeof(double));
    for (int s = 0; s < nspin; s++) {
        const double *Ds = D_s + (size_t)s * (size_t)nn;
        double *Dt = D_til + (size_t)s * (size_t)nn;
        /* Symmetric two-sided overlap fitting: both grid legs use phi_tilde = W phi, so v = D W phi = D_til phi. */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, Ds, n, cx->qmat, n, 0.0, Dt, n);
    }

    int64_t npt_tot = 0;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t end = grid->blks[blk + 1];
        if (end > npt_tot)
            npt_tot = end;
    }
    double *e_grid = gdft_take_zeros((size_t)(npt_tot > 0 ? npt_tot : 1) * sizeof(double));

    const int nth = nthreads > 0 ? nthreads : 1;
    double *g_thr = gdft_take_zeros((size_t)nth * (size_t)(3 * natm) * sizeof(double));
    const int64_t rinv_w = ci->rinv ? gdft_query_work(ci->rinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env) : 0;
    const int64_t iprinv_w = ci->iprinv ? gdft_query_work(ci->iprinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env) : 0;
    const int64_t w_sz = (rinv_w > iprinv_w ? rinv_w : iprinv_w) + 64;

    #pragma omp parallel num_threads(nth)
    {
        const int tid = thr_idx();
        double *gloc = g_thr + (size_t)tid * (size_t)(3 * natm);
        const gdft_mark tmark = gdft_arena_mark();
        double *phi = gdft_take((size_t)n * sizeof(double));
        double *dphi = gdft_take((size_t)(3 * n) * sizeof(double));
        double *A_mat = gdft_take((size_t)nn * sizeof(double));
        double *dA_mat = gdft_take((size_t)(3 * nn) * sizeof(double));
        double *cenv = gdft_take((size_t)env_len * sizeof(double));
        double *buf = gdft_take((size_t)(3 * 256) * sizeof(double));
        double *work = gdft_take((size_t)w_sz * sizeof(double));
        double *v_D = gdft_take((size_t)n * sizeof(double));
        double *v_Dt = gdft_take((size_t)n * sizeof(double));
        double *Av_D = gdft_take((size_t)n * sizeof(double));
        double *Av_Dt = gdft_take((size_t)n * sizeof(double));
        memcpy(cenv, env, (size_t)env_len * sizeof(double));

        #pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            const int64_t p0 = grid->blks[blk], p1 = grid->blks[blk + 1];
            for (int64_t g = p0; g < p1; g++) {
                const double wg = grid->wts[g];
                if (fabs(wg) < _COSX_D_TINY)
                    continue;
                const double gx = grid->pts[3 * g + 0];
                const double gy = grid->pts[3 * g + 1];
                const double gz = grid->pts[3 * g + 2];
                const int64_t ga = grid_own ? grid_own[g] : 0;

                cosx_eval_ao_d1(xcbas, gx, gy, gz, phi, dphi);

                cenv[PTR_RINV + 0] = gx;
                cenv[PTR_RINV + 1] = gy;
                cenv[PTR_RINV + 2] = gz;
                memset(A_mat, 0, (size_t)nn * sizeof(double));
                memset(dA_mat, 0, (size_t)(3 * nn) * sizeof(double));
                for (int sh_i = 0; sh_i < nbas; sh_i++) {
                    const int64_t i0 = xcbas->fn0[sh_i], ni = xcbas->nfn[sh_i];
                    for (int sh_j = 0; sh_j < nbas; sh_j++) {
                        const int64_t j0 = xcbas->fn0[sh_j], nj = xcbas->nfn[sh_j];
                        int shls[2] = { sh_i, sh_j };
                        if (ci->rinv) {
                            ((cosx_cint1e_fn)(uintptr_t)ci->rinv)(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                            for (int64_t ii = 0; ii < ni; ii++)
                                for (int64_t jj = 0; jj < nj; jj++)
                                    A_mat[(i0 + ii) * n + (j0 + jj)] = buf[jj * ni + ii];
                        }
                        if (ci->iprinv) {
                            ((cosx_cint1e_fn)(uintptr_t)ci->iprinv)(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                            for (int ax = 0; ax < 3; ax++)
                                for (int64_t ii = 0; ii < ni; ii++)
                                    for (int64_t jj = 0; jj < nj; jj++)
                                        dA_mat[(size_t)ax * (size_t)nn + (i0 + ii) * n + (j0 + jj)] =
                                            buf[(size_t)ax * (size_t)(ni * nj) + jj * ni + ii];
                        }
                    }
                }

                double eg_val = 0.0;
                for (int s = 0; s < nspin; s++) {
                    const double *Ds = D_til + (size_t)s * (size_t)nn;
                    const double *Dt = D_til + (size_t)s * (size_t)nn;
                    for (int64_t i = 0; i < n; i++) {
                        double sdt = 0.0;
                        const double *dti = Dt + i * n;
                        for (int64_t j = 0; j < n; j++)
                            sdt += dti[j] * phi[j];
                        v_D[i] = sdt;
                        v_Dt[i] = sdt;
                    }
                    for (int64_t i = 0; i < n; i++) {
                        double s1 = 0.0, s2 = 0.0;
                        const double *ai = A_mat + i * n;
                        for (int64_t j = 0; j < n; j++) {
                            s1 += ai[j] * v_D[j];
                            s2 += ai[j] * v_Dt[j];
                        }
                        Av_D[i] = s1;
                        Av_Dt[i] = s2;
                    }
                    double eg_s = 0.0;
                    for (int64_t i = 0; i < n; i++)
                        eg_s += v_Dt[i] * Av_D[i];
                    eg_val += eg_s;

                    /* dX/dR_A (basis function + grid point translation) */
                    for (int64_t mu = 0; mu < n; mu++) {
                        const int64_t am = ao_atm[mu];
                        double w_mu = 0.0;
                        const double *dt_mu = Dt + mu * n;
                        const double *d_mu = Ds + mu * n;
                        for (int64_t la = 0; la < n; la++)
                            w_mu += dt_mu[la] * Av_D[la] + d_mu[la] * Av_Dt[la];
                        const double c_mu = pre * wg * w_mu;
                        for (int ax = 0; ax < 3; ax++) {
                            const double dp = dphi[(size_t)ax * (size_t)n + mu];
                            gloc[3 * am + ax] -= c_mu * dp;
                            if (grid_own)
                                gloc[3 * ga + ax] += c_mu * dp;
                        }
                    }

                    /* dG/dR_A via int1e_iprinv */
                    for (int64_t la = 0; la < n; la++) {
                        const int64_t al = ao_atm[la];
                        const double vl = v_Dt[la];
                        for (int64_t si = 0; si < n; si++) {
                            const int64_t as = ao_atm[si];
                            const double vls = pre * wg * (vl * v_D[si] + v_D[la] * v_Dt[si]) * 0.5;
                            for (int ax = 0; ax < 3; ax++) {
                                const double d_bra = -dA_mat[(size_t)ax * (size_t)nn + la * n + si];
                                const double d_ket = -dA_mat[(size_t)ax * (size_t)nn + si * n + la];
                                gloc[3 * al + ax] += vls * d_bra;
                                gloc[3 * as + ax] += vls * d_ket;
                                if (grid_own)
                                    gloc[3 * ga + ax] -= vls * (d_bra + d_ket);
                            }
                        }
                    }
                }
                e_grid[g] = pre * eg_val;
            }
        }
        gdft_arena_free(tmark);
    }

    for (int t = 0; t < nth; t++)
        for (int i = 0; i < 3 * natm; i++)
            grad_out[i] += g_thr[(size_t)t * (size_t)(3 * natm) + i];

    /* dW/dR_A (exact SSF/Becke quadrature weight derivative) */
    if (natm > 1 && grid_own && rad_wts && inv_dist && adj && npt_tot > 0) {
        double *g_wt = gdft_take_zeros((size_t)(3 * natm) * sizeof(double));
        double *xyz_a = gdft_take((size_t)(3 * natm) * sizeof(double));
        for (int a = 0; a < natm; a++) {
            const int ptr = atm[a * 6 + 1];
            xyz_a[3 * a + 0] = env[ptr + 0];
            xyz_a[3 * a + 1] = env[ptr + 1];
            xyz_a[3 * a + 2] = env[ptr + 2];
        }
        gdft_becke_grad(grid->pts, grid_own, rad_wts, npt_tot, xyz_a, natm, inv_dist, adj, 3, e_grid, g_wt, nth);
        for (int i = 0; i < 3 * natm; i++)
            grad_out[i] += g_wt[i];
    }
    (void)S_d;
    gdft_arena_free(mark);
    return 0;
}

/* Analytic second-derivative RIJCOSX Hessian skeleton at fixed density:
 *   d2E_X / (dP dQ) = pre * sum_g [ (d2w_g) e_g + (dw_g dQ e_g + dQ w_g dP e_g) + w_g (d2 e_g) ],
 * with exact order-2 AO derivatives (gdft_xc_bas_eval), exact 1st/2nd-deriv rinv integrals
 * (int1e_iprinv, int1e_ipiprinv, int1e_iprinvip), and exact Becke weight 1st/2nd derivatives. */
int gdft_cosx_hess_skel(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *restrict env, int env_len,
    const int64_t *restrict ao_atm, const int64_t *restrict grid_own, const double *restrict rad_wts, const double *restrict inv_dist, const double *restrict adj,
    const double *restrict S_d, const double *restrict D_s, int nspin, double hyb_x, int nthreads, double *restrict hess_out) {
    GDFT_SPAN_FN("hess");
    if (!cx || !bl || !ci || !xcbas || !grid || !atm || !bas || !env || !ao_atm || !D_s || !hess_out || natm <= 0)
        return -1;
    if (cx->n <= 0 || fabs(hyb_x) < 1e-16)
        return 0;
    const int64_t n = cx->n, nn = n * n;
    const int dof = 3 * natm;
    const size_t dd = (size_t)dof * (size_t)dof;
    const size_t dd_pad = gdft_rows(dd);
    const double sfac = (nspin == 1) ? 0.5 : 1.0;
    const double pre = -0.5 * hyb_x * sfac;
    const gdft_mark mark = gdft_arena_mark();

    double *D_til = gdft_take((size_t)(nspin * nn) * sizeof(double));
    int64_t *all_sh = gdft_take((size_t)nbas * sizeof(int64_t));
    double *xyz_a = gdft_take((size_t)dof * sizeof(double));
    if (!D_til || !all_sh || !xyz_a) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int s = 0; s < nspin; s++) {
        const double *Ds = D_s + (size_t)s * (size_t)nn;
        double *Dt = D_til + (size_t)s * (size_t)nn;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, Ds, n, cx->qmat, n, 0.0, Dt, n);
    }
    int64_t max_sh_nfn = 1;
    for (int sh = 0; sh < nbas; sh++) {
        all_sh[sh] = sh;
        if (xcbas->nfn[sh] > max_sh_nfn)
            max_sh_nfn = xcbas->nfn[sh];
    }
    for (int a = 0; a < natm; a++) {
        const int ptr = atm[a * 6 + 1];
        xyz_a[3 * a + 0] = env[ptr + 0];
        xyz_a[3 * a + 1] = env[ptr + 1];
        xyz_a[3 * a + 2] = env[ptr + 2];
    }

    int64_t npt_tot = 0, max_np = 1;
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t p0 = grid->blks[blk], p1 = grid->blks[blk + 1];
        if (p1 > npt_tot)
            npt_tot = p1;
        if (p1 - p0 > max_np)
            max_np = p1 - p0;
    }
    double *e_grid = gdft_take_zeros((size_t)(npt_tot > 0 ? npt_tot : 1) * sizeof(double));

    const int nth = nthreads > 0 ? nthreads : 1;
    double *h_thr = gdft_take_zeros((size_t)nth * dd_pad * sizeof(double));
    if (!e_grid || !h_thr) {
        gdft_arena_free(mark);
        return -1;
    }
    const int64_t rinv_w = ci->rinv ? gdft_query_work(ci->rinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env) : 0;
    const int64_t ipr_w = ci->iprinv ? gdft_query_work(ci->iprinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env) : 0;
    const int64_t ipip_w = ci->ipiprinv ? gdft_query_work(ci->ipiprinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env) : 0;
    const int64_t ipvip_w = ci->iprinvip ? gdft_query_work(ci->iprinvip, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env) : 0;
    int64_t w_sz = rinv_w;
    if (ipr_w > w_sz) w_sz = ipr_w;
    if (ipip_w > w_sz) w_sz = ipip_w;
    if (ipvip_w > w_sz) w_sz = ipvip_w;
    w_sz += 64;
    const size_t buf_sz = (size_t)(9 * max_sh_nfn * max_sh_nfn + 16);
    const int has_wt = (natm > 1 && grid_own && rad_wts && inv_dist && adj && npt_tot > 0);
    const cosx_table_t *tbl = (const cosx_table_t *)cx->pairs;
    const cosx_pair_t *pairs = tbl ? tbl->pairs : NULL;
    const int64_t npair = tbl ? tbl->npair : 0;
    static const int d2_map[3][3] = { { 4, 5, 6 }, { 5, 7, 8 }, { 6, 8, 9 } };
    const int par_h = (nth > 1 && grid->nblk > 1);
    const int sv_bl = (par_h && bl->get_threads) ? bl->get_threads() : 0;
    if (par_h && bl->set_threads)
        bl->set_threads(1);
    int failed = 0;

#pragma omp parallel num_threads(nth)
    {
        const int tid = thr_idx();
        double *hloc = h_thr + (size_t)tid * dd_pad;
        const gdft_mark tmark = gdft_arena_mark();
        const int v_cap = dof;
        double *pts_blk = gdft_take((size_t)(3 * max_np) * sizeof(double));
        double *ao2 = gdft_take((size_t)(10 * n * max_np) * sizeof(double));
        double *dw_blk = has_wt ? gdft_take((size_t)((int64_t)dof * max_np) * sizeof(double)) : NULL;
        double *cenv = gdft_take((size_t)env_len * sizeof(double));
        double *buf = gdft_take(buf_sz * sizeof(double));
        double *buf2 = gdft_take(buf_sz * sizeof(double));
        double *work = gdft_take((size_t)w_sz * sizeof(double));
        double *v_vecs = gdft_take((size_t)(nspin * n) * sizeof(double));
        double *Av_vecs = gdft_take((size_t)(nspin * n) * sizeof(double));
        double *w_ao = gdft_take((size_t)n * sizeof(double));
        double *de_g = gdft_take((size_t)dof * sizeof(double));
        int64_t *act_ao = gdft_take((size_t)n * sizeof(int64_t));
        int *v_dof = gdft_take((size_t)dof * sizeof(int));
        int *dof_slot = gdft_take((size_t)dof * sizeof(int));
        const int scr_ok = pts_blk && ao2 && (!has_wt || dw_blk) && cenv && buf && buf2 && work
            && v_vecs && Av_vecs && w_ao && de_g && act_ao && v_dof && dof_slot;
        if (!scr_ok) {
            __atomic_store_n(&failed, 1, __ATOMIC_RELAXED);
        } else {
            memcpy(cenv, env, (size_t)env_len * sizeof(double));
            for (int P = 0; P < dof; P++) dof_slot[P] = -1;
        }
        (void)v_cap;

#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (!scr_ok)
                continue;
            const int64_t p0 = grid->blks[blk], p1 = grid->blks[blk + 1], np = p1 - p0;
            if (np <= 0)
                continue;
            for (int64_t lp = 0; lp < np; lp++) {
                const int64_t g = p0 + lp;
                pts_blk[0 * np + lp] = grid->pts[3 * g + 0];
                pts_blk[1 * np + lp] = grid->pts[3 * g + 1];
                pts_blk[2 * np + lp] = grid->pts[3 * g + 2];
            }
            if (gdft_xc_bas_eval(xcbas, pts_blk, np, 64, 2, all_sh, nbas, n, 1, ao2) != 0)
                continue;
            if (has_wt)
                gdft_becke_pts_d1(grid->pts + 3 * p0, grid_own + p0, rad_wts + p0, np, xyz_a, natm, inv_dist, adj, 3, dw_blk);

            for (int64_t lp = 0; lp < np; lp++) {
                const int64_t g = p0 + lp;
                const double wg = grid->wts[g];
                if (fabs(wg) < _COSX_D_TINY)
                    continue;
                const int64_t ga = grid_own ? grid_own[g] : 0;
                const double c2 = 2.0 * pre * wg;
                cenv[PTR_RINV + 0] = grid->pts[3 * g + 0];
                cenv[PTR_RINV + 1] = grid->pts[3 * g + 1];
                cenv[PTR_RINV + 2] = grid->pts[3 * g + 2];

                int64_t na_pt = 0;
                for (int64_t mu = 0; mu < n; mu++) {
                    double mx = fabs(ao2[(0 * n + mu) * np + lp]);
                    for (int k = 1; k < 10; k++) {
                        const double av = fabs(ao2[(k * n + mu) * np + lp]);
                        if (av > mx) mx = av;
                    }
                    if (mx > 1e-15)
                        act_ao[na_pt++] = mu;
                }
                if (na_pt == 0)
                    continue;

                /* Collect O(1) active V-DOFs from active AOs at this grid point */
                int nv_act = 0;
                for (int64_t k = 0; k < na_pt; k++) {
                    const int64_t mu = act_ao[k], am = ao_atm[mu];
                    for (int ax = 0; ax < 3; ax++) {
                        if (fabs(ao2[((1 + ax) * n + mu) * np + lp]) <= 1e-18)
                            continue;
                        const int dm = (int)(3 * am + ax);
                        if (dof_slot[dm] < 0) { dof_slot[dm] = nv_act; v_dof[nv_act++] = dm; }
                        if (grid_own) {
                            const int dg = (int)(3 * ga + ax);
                            if (dof_slot[dg] < 0) { dof_slot[dg] = nv_act; v_dof[nv_act++] = dg; }
                        }
                    }
                }

                const gdft_mark pmark = gdft_arena_mark();
                const int nv_alloc = nv_act > 0 ? nv_act : 1;
                double *V_act = gdft_take_zeros((size_t)((int64_t)nspin * nv_alloc * n) * sizeof(double));
                double *AV_act = gdft_take_zeros((size_t)((int64_t)nspin * nv_alloc * n) * sizeof(double));
                double *H_act = gdft_take((size_t)((int64_t)nv_alloc * nv_alloc) * sizeof(double));
                if (!V_act || !AV_act || !H_act) {
                    __atomic_store_n(&failed, 1, __ATOMIC_RELAXED);
                    for (int pi = 0; pi < nv_act; pi++) dof_slot[v_dof[pi]] = -1;
                    gdft_arena_free(pmark);
                    continue;
                }

                for (int s = 0; s < nspin; s++) {
                    const double *Dt = D_til + (size_t)s * (size_t)nn;
                    double *vs = v_vecs + (size_t)s * (size_t)n;
                    for (int64_t i = 0; i < n; i++) {
                        double sv = 0.0;
                        const double *dti = Dt + i * n;
                        for (int64_t k = 0; k < na_pt; k++) {
                            const int64_t mu = act_ao[k];
                            sv += dti[mu] * ao2[(0 * n + mu) * np + lp];
                        }
                        vs[i] = sv;
                    }
                    double *va_s = V_act + (size_t)s * (size_t)nv_alloc * (size_t)n;
                    for (int64_t k = 0; k < na_pt; k++) {
                        const int64_t mu = act_ao[k], am = ao_atm[mu];
                        for (int ax = 0; ax < 3; ax++) {
                            const double dp = ao2[((1 + ax) * n + mu) * np + lp];
                            if (fabs(dp) <= 1e-18)
                                continue;
                            double *vm = va_s + (size_t)dof_slot[3 * am + ax] * (size_t)n;
                            double *vg = grid_own ? (va_s + (size_t)dof_slot[3 * ga + ax] * (size_t)n) : NULL;
                            for (int64_t i = 0; i < n; i++) {
                                const double tv = Dt[i * n + mu] * dp;
                                vm[i] -= tv;
                                if (vg) vg[i] += tv;
                            }
                        }
                    }
                }

                memset(Av_vecs, 0, (size_t)(nspin * n) * sizeof(double));
                memset(de_g, 0, (size_t)dof * sizeof(double));

                /* Single sparse pass over surviving shell pairs cx->pairs (zero A_mat[n*n], zero U_grad[dof*n]) */
                for (int64_t pr_i = 0; pr_i < npair; pr_i++) {
                    const int sh_a = pairs[pr_i].sh_a, sh_b = pairs[pr_i].sh_b;
                    const int64_t i0 = xcbas->fn0[sh_a], ni = xcbas->nfn[sh_a];
                    const int64_t j0 = xcbas->fn0[sh_b], nj = xcbas->nfn[sh_b];
                    const size_t ninj = (size_t)(ni * nj);
                    int shls[2] = { sh_a, sh_b };
                    if (ci->rinv) {
                        ((cosx_cint1e_fn)(uintptr_t)ci->rinv)(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                        for (int s = 0; s < nspin; s++) {
                            const double *vs = v_vecs + (size_t)s * (size_t)n;
                            double *avs = Av_vecs + (size_t)s * (size_t)n;
                            const double *va_s = V_act + (size_t)s * (size_t)nv_alloc * (size_t)n;
                            double *ava_s = AV_act + (size_t)s * (size_t)nv_alloc * (size_t)n;
                            for (int64_t ii = 0; ii < ni; ii++) {
                                const int64_t i = i0 + ii;
                                for (int64_t jj = 0; jj < nj; jj++) {
                                    const int64_t j = j0 + jj;
                                    const double val = buf[jj * ni + ii];
                                    avs[i] += val * vs[j];
                                    if (sh_a != sh_b)
                                        avs[j] += val * vs[i];
                                    for (int pi = 0; pi < nv_act; pi++) {
                                        const double *vp = va_s + (size_t)pi * (size_t)n;
                                        double *avp = ava_s + (size_t)pi * (size_t)n;
                                        avp[i] += val * vp[j];
                                        if (sh_a != sh_b)
                                            avp[j] += val * vp[i];
                                    }
                                }
                            }
                        }
                    }
                    if (ci->iprinv) {
                        ((cosx_cint1e_fn)(uintptr_t)ci->iprinv)(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                        if (sh_a != sh_b) {
                            int shls_r[2] = { sh_b, sh_a };
                            ((cosx_cint1e_fn)(uintptr_t)ci->iprinv)(buf2, NULL, shls_r, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                        }
                        const int64_t ai = ao_atm[i0], aj = ao_atm[j0];
                        for (int64_t ii = 0; ii < ni; ii++) {
                            const int64_t i = i0 + ii;
                            for (int64_t jj = 0; jj < nj; jj++) {
                                const int64_t j = j0 + jj;
                                for (int ax = 0; ax < 3; ax++) {
                                    const double d_bra = -buf[(size_t)ax * ninj + (size_t)(jj * ni + ii)];
                                    const double d_ket = (sh_a == sh_b)
                                        ? -buf[(size_t)ax * ninj + (size_t)(ii * nj + jj)]
                                        : -buf2[(size_t)ax * ninj + (size_t)(ii * nj + jj)];
                                    const int qi = (int)(3 * ai + ax), qj = (int)(3 * aj + ax), qg = (int)(3 * ga + ax);
                                    for (int s = 0; s < nspin; s++) {
                                        const double *vs = v_vecs + (size_t)s * (size_t)n;
                                        const double *va_s = V_act + (size_t)s * (size_t)nv_alloc * (size_t)n;
                                        const double vi = vs[i], vj = vs[j], vij = vi * vj;
                                        const double sym_m = (sh_a != sh_b) ? 2.0 : 1.0;
                                        de_g[qi] += sym_m * vij * d_bra;
                                        de_g[qj] += sym_m * vij * d_ket;
                                        if (grid_own)
                                            de_g[qg] -= sym_m * vij * (d_bra + d_ket);
                                        for (int pi = 0; pi < nv_act; pi++) {
                                            const int P = v_dof[pi];
                                            const double *vp = va_s + (size_t)pi * (size_t)n;
                                            const double vpi = vp[i];
                                            const double t_i = c2 * vpi * d_bra * vj;
                                            const double t_j = c2 * vpi * d_ket * vj;
                                            hloc[P * dof + qi] += t_i; hloc[qi * dof + P] += t_i;
                                            hloc[P * dof + qj] += t_j; hloc[qj * dof + P] += t_j;
                                            if (grid_own) {
                                                const double t_g = -(t_i + t_j);
                                                hloc[P * dof + qg] += t_g; hloc[qg * dof + P] += t_g;
                                            }
                                            if (sh_a != sh_b) {
                                                const double vpj = vp[j];
                                                const double r_j = c2 * vpj * d_ket * vi;
                                                const double r_i = c2 * vpj * d_bra * vi;
                                                hloc[P * dof + qj] += r_j; hloc[qj * dof + P] += r_j;
                                                hloc[P * dof + qi] += r_i; hloc[qi * dof + P] += r_i;
                                                if (grid_own) {
                                                    const double r_g = -(r_i + r_j);
                                                    hloc[P * dof + qg] += r_g; hloc[qg * dof + P] += r_g;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (ci->ipiprinv) {
                        ((cosx_cint1e_fn)(uintptr_t)ci->ipiprinv)(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                        if (sh_a != sh_b) {
                            int shls_r[2] = { sh_b, sh_a };
                            ((cosx_cint1e_fn)(uintptr_t)ci->ipiprinv)(buf2, NULL, shls_r, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                        }
                        const int64_t ai = ao_atm[i0], aj = ao_atm[j0];
                        for (int64_t ii = 0; ii < ni; ii++) {
                            const int64_t i = i0 + ii;
                            for (int64_t jj = 0; jj < nj; jj++) {
                                const int64_t j = j0 + jj;
                                double vij_sum = 0.0;
                                for (int s = 0; s < nspin; s++) {
                                    const double *vs = v_vecs + (size_t)s * (size_t)n;
                                    vij_sum += vs[i] * vs[j];
                                }
                                const double w_ij = c2 * vij_sum;
                                for (int a = 0; a < 3; a++) {
                                    for (int b = 0; b < 3; b++) {
                                        const size_t c = (size_t)(3 * a + b);
                                        const double v_ab = w_ij * buf[c * ninj + (size_t)(jj * ni + ii)];
                                        if (!grid_own) {
                                            hloc[(3 * ai + a) * dof + (3 * ai + b)] += v_ab;
                                        } else if (ai != ga) {
                                            hloc[(3 * ai + a) * dof + (3 * ai + b)] += v_ab;
                                            hloc[(3 * ga + a) * dof + (3 * ga + b)] += v_ab;
                                            hloc[(3 * ai + a) * dof + (3 * ga + b)] -= v_ab;
                                            hloc[(3 * ga + a) * dof + (3 * ai + b)] -= v_ab;
                                        }
                                        if (sh_a != sh_b) {
                                            const double v_ba = w_ij * buf2[c * ninj + (size_t)(ii * nj + jj)];
                                            if (!grid_own) {
                                                hloc[(3 * aj + a) * dof + (3 * aj + b)] += v_ba;
                                            } else if (aj != ga) {
                                                hloc[(3 * aj + a) * dof + (3 * aj + b)] += v_ba;
                                                hloc[(3 * ga + a) * dof + (3 * ga + b)] += v_ba;
                                                hloc[(3 * aj + a) * dof + (3 * ga + b)] -= v_ba;
                                                hloc[(3 * ga + a) * dof + (3 * aj + b)] -= v_ba;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (ci->iprinvip) {
                        ((cosx_cint1e_fn)(uintptr_t)ci->iprinvip)(buf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, work);
                        const int64_t ai = ao_atm[i0], aj = ao_atm[j0];
                        for (int64_t ii = 0; ii < ni; ii++) {
                            const int64_t i = i0 + ii;
                            for (int64_t jj = 0; jj < nj; jj++) {
                                const int64_t j = j0 + jj;
                                double vij_sum = 0.0;
                                for (int s = 0; s < nspin; s++) {
                                    const double *vs = v_vecs + (size_t)s * (size_t)n;
                                    vij_sum += vs[i] * vs[j];
                                }
                                const double w_ij = c2 * vij_sum;
                                for (int a = 0; a < 3; a++) {
                                    for (int b = 0; b < 3; b++) {
                                        const double v_ab = w_ij * buf[(size_t)(3 * a + b) * ninj + (size_t)(jj * ni + ii)];
                                        if (!grid_own) {
                                            hloc[(3 * ai + a) * dof + (3 * aj + b)] += v_ab;
                                            if (sh_a != sh_b)
                                                hloc[(3 * aj + b) * dof + (3 * ai + a)] += v_ab;
                                        } else {
                                            hloc[(3 * ai + a) * dof + (3 * aj + b)] += v_ab;
                                            hloc[(3 * ga + a) * dof + (3 * ga + b)] += v_ab;
                                            hloc[(3 * ai + a) * dof + (3 * ga + b)] -= v_ab;
                                            hloc[(3 * ga + a) * dof + (3 * aj + b)] -= v_ab;
                                            if (sh_a != sh_b) {
                                                hloc[(3 * aj + b) * dof + (3 * ai + a)] += v_ab;
                                                hloc[(3 * ga + b) * dof + (3 * ga + a)] += v_ab;
                                                hloc[(3 * aj + b) * dof + (3 * ga + a)] -= v_ab;
                                                hloc[(3 * ga + b) * dof + (3 * ai + a)] -= v_ab;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                double eg_val = 0.0;
                for (int s = 0; s < nspin; s++) {
                    const double *Dt = D_til + (size_t)s * (size_t)nn;
                    const double *vs = v_vecs + (size_t)s * (size_t)n;
                    const double *avs = Av_vecs + (size_t)s * (size_t)n;
                    for (int64_t i = 0; i < n; i++)
                        eg_val += vs[i] * avs[i];
                    for (int64_t k = 0; k < na_pt; k++) {
                        const int64_t mu = act_ao[k], am = ao_atm[mu];
                        double sw = 0.0;
                        for (int64_t i = 0; i < n; i++)
                            sw += Dt[i * n + mu] * avs[i];
                        w_ao[mu] = sw;
                        const double wm = 2.0 * sw;
                        for (int ax = 0; ax < 3; ax++) {
                            const double dp = ao2[((1 + ax) * n + mu) * np + lp];
                            if (fabs(dp) <= 1e-18) continue;
                            de_g[3 * am + ax] -= wm * dp;
                            if (grid_own) de_g[3 * ga + ax] += wm * dp;
                        }
                        const double c1 = c2 * sw;
                        if (!grid_own) {
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++)
                                    hloc[(3 * am + a) * dof + (3 * am + b)] += c1 * ao2[(d2_map[a][b] * n + mu) * np + lp];
                        } else if (am != ga) {
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) {
                                    const double v1 = c1 * ao2[(d2_map[a][b] * n + mu) * np + lp];
                                    hloc[(3 * am + a) * dof + (3 * am + b)] += v1;
                                    hloc[(3 * ga + a) * dof + (3 * ga + b)] += v1;
                                    hloc[(3 * am + a) * dof + (3 * ga + b)] -= v1;
                                    hloc[(3 * ga + a) * dof + (3 * am + b)] -= v1;
                                }
                        }
                    }
                    if (nv_act > 0) {
                        const double *va_s = V_act + (size_t)s * (size_t)nv_alloc * (size_t)n;
                        const double *ava_s = AV_act + (size_t)s * (size_t)nv_alloc * (size_t)n;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nv_act, nv_act, n, c2, va_s, n, ava_s, n, 0.0, H_act, nv_act);
                        for (int pi = 0; pi < nv_act; pi++) {
                            const int P = v_dof[pi];
                            for (int qi = 0; qi < nv_act; qi++)
                                hloc[P * dof + v_dof[qi]] += H_act[(size_t)pi * (size_t)nv_act + (size_t)qi];
                        }
                    }
                }

                for (int pi = 0; pi < nv_act; pi++) dof_slot[v_dof[pi]] = -1;
                gdft_arena_free(pmark);

                if (has_wt) {
                    for (int P = 0; P < dof; P++) {
                        const double dwp = dw_blk[(size_t)P * (size_t)np + lp];
                        const double dep = pre * de_g[P];
                        if (dwp == 0.0 && dep == 0.0)
                            continue;
                        for (int Q = 0; Q < dof; Q++) {
                            const double dwq = dw_blk[(size_t)Q * (size_t)np + lp];
                            const double deq = pre * de_g[Q];
                            hloc[P * dof + Q] += dwp * deq + dwq * dep;
                        }
                    }
                }
                e_grid[g] = pre * eg_val;
            }
        }
        gdft_arena_free(tmark);
    }
    if (par_h && bl->set_threads && sv_bl > 0)
        bl->set_threads(sv_bl);
    if (failed) {
        gdft_arena_free(mark);
        return -1;
    }

    for (int t = 0; t < nth; t++) {
        const double *ht = h_thr + (size_t)t * dd_pad;
        for (size_t e = 0; e < dd; e++)
            hess_out[e] += ht[e];
    }

    /* Second derivative of quadrature weights: sum_g (d2W / dP dQ) * e_grid[g] */
    if (has_wt) {
        double *h_wt = gdft_take_zeros(dd * sizeof(double));
        if (h_wt) {
            gdft_becke_hess(grid->pts, grid_own, rad_wts, npt_tot, xyz_a, natm, inv_dist, adj, 3, e_grid, h_wt, nth);
            for (int A = 0; A < natm; A++)
                for (int B = 0; B < natm; B++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++)
                            hess_out[(3 * A + a) * dof + (3 * B + b)] += h_wt[((A * natm + B) * 3 + a) * 3 + b];
        }
    }

    for (int p = 0; p < dof; p++)
        for (int q = p + 1; q < dof; q++) {
            const double avg = 0.5 * (hess_out[p * dof + q] + hess_out[q * dof + p]);
            hess_out[p * dof + q] = hess_out[q * dof + p] = avg;
        }
    (void)S_d;
    gdft_arena_free(mark);
    return 0;
}
