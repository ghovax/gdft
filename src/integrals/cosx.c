/* Seminumeric Chain-of-Spheres Exchange (COSX) in float32 with overlap-fitting Q matrix, far-field multipoles, and SIMD-batched OS near-field. */
#include "gdft/gdft_align.h"
#include "gdft_hint.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../drv/priv.h"
#include "../gdft/gdft_arena.h"
#include "../gdft/gdft_scratch.h"
#include "../include/gdft/gdft_parallel.h"
#include "../include/gdft/gdft_trc.h"
#include "cint3c_tbl.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum { PTR_RINV = 4,
    COSX_BLK_NP = 64 };
static inline int thr_idx(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
static const int _COSX_CART[3][6][3] = {
    { { 0, 0, 0 } },
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 2, 0, 0 }, { 1, 1, 0 }, { 1, 0, 1 }, { 0, 2, 0 }, { 0, 1, 1 }, { 0, 0, 2 } },
};

/* Flat index for (ax, ay, az) with ax+ay+az <= 4: 0..34 */
static const int _OS_OFF[5] = { 0, 1, 4, 10, 20 };
static const int _OS_IDX[5][5][5] = {
    { { 0, 3, 9, 19, 34 }, { 2, 8, 18, 33, 0 }, { 7, 17, 32, 0, 0 }, { 16, 31, 0, 0, 0 }, { 30, 0, 0, 0, 0 } },
    { { 1, 6, 15, 29, 0 }, { 5, 14, 28, 0, 0 }, { 13, 27, 0, 0, 0 }, { 26, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 } },
    { { 4, 12, 25, 0, 0 }, { 11, 24, 0, 0, 0 }, { 23, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 } },
    { { 10, 22, 0, 0, 0 }, { 21, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 } },
    { { 20, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 }, { 0, 0, 0, 0, 0 } }
};

typedef struct {
    float p, inv_p, Px, Py, Pz, PAx, PAy, PAz, fac;
} cosx_prim_t;

typedef struct {
    int32_t sh_a, sh_b, la, lb, nsa, nsb, nca, ncb;
    int64_t ao_a, ao_b;
    float Px, Py, Pz, ABx, ABy, ABz, rcut2, bound;
    float qmax, dmax, m2max;
    int32_t nprim;
    cosx_prim_t *prims;
    float *mp; /* 10 * nsa * nsb: q, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz */
} cosx_pair_t;

static inline void boys_f32(int mmax, float T, float *restrict F) {
    if (T < 1e-6f) {
        const float t2 = 0.5f * T * T;
        for (int m = 0; m <= mmax; m++)
            F[m] = 1.0f / (float)(2 * m + 1) - T / (float)(2 * m + 3) + t2 / (float)(2 * m + 5);
        return;
    }
    if (T >= 40.0f) {
        const float inv2t = 0.5f / T;
        F[0] = 0.8862269254527580f / sqrtf(T);
        for (int m = 0; m < mmax; m++)
            F[m + 1] = (float)(2 * m + 1) * inv2t * F[m];
        return;
    }
    int idx = (int)(T * (float)_BOYS_INV_DT);
    if (idx >= _BOYS_NBINS)
        idx = _BOYS_NBINS - 1;
    const float nh = ((float)idx + 0.5f) * (float)_BOYS_DT - T;
    const double *restrict row = _BOYS_TBL[idx];
    float fm = (float)row[mmax + 6] * (1.0f / 720.0f);
    fm = fm * nh + (float)row[mmax + 5] * (1.0f / 120.0f);
    fm = fm * nh + (float)row[mmax + 4] * (1.0f / 24.0f);
    fm = fm * nh + (float)row[mmax + 3] * (1.0f / 6.0f);
    fm = fm * nh + (float)row[mmax + 2] * 0.5f;
    fm = fm * nh + (float)row[mmax + 1];
    fm = fm * nh + (float)row[mmax];
    F[mmax] = fm;
    if (mmax > 0) {
        const float ex = expf(-T), twoT = 2.0f * T;
        for (int m = mmax - 1; m >= 0; m--)
            F[m] = (twoT * F[m + 1] + ex) / (float)(2 * m + 1);
    }
}

/* 1D Gaussian moment int (x - A)^a (x - B)^b (x - P0)^k exp(-p (x - P)^2) dx for a,b<=2, k<=2 */
static void moment_1d(int a, int b, float p, float P, float A, float B, float P0, float *out_k) {
    const float PA = P - A, PB = P - B, PP0 = P - P0;
    float ab[5] = { 0 };
    float pa[3] = { 0 }, pb[3] = { 0 };
    if (a == 0)
        pa[0] = 1.0f;
    else if (a == 1) {
        pa[0] = PA;
        pa[1] = 1.0f;
    } else {
        pa[0] = PA * PA;
        pa[1] = 2.0f * PA;
        pa[2] = 1.0f;
    }
    if (b == 0)
        pb[0] = 1.0f;
    else if (b == 1) {
        pb[0] = PB;
        pb[1] = 1.0f;
    } else {
        pb[0] = PB * PB;
        pb[1] = 2.0f * PB;
        pb[2] = 1.0f;
    }
    for (int i = 0; i <= a; i++)
        for (int j = 0; j <= b; j++)
            ab[i + j] += pa[i] * pb[j];
    const float s = sqrtf((float)M_PI / p), i2p = 0.5f / p;
    const float g[7] = { s, 0.0f, s * i2p, 0.0f, s * 3.0f * i2p * i2p, 0.0f, s * 15.0f * i2p * i2p * i2p };
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
    for (int d = 0; d <= a + b; d++) {
        m0 += ab[d] * g[d];
        m1 += ab[d] * (g[d + 1] + PP0 * g[d]);
        m2 += ab[d] * (g[d + 2] + 2.0f * PP0 * g[d + 1] + PP0 * PP0 * g[d]);
    }
    out_k[0] = m0;
    out_k[1] = m1;
    out_k[2] = m2;
}

_Static_assert(GDFT_CACHE_LINE == 64 && GDFT_FLINE == 16, "cache-line alignment ABI");

static inline void c2s_apply_1d(int l, const float *restrict in, float *restrict out, int stride) {
    if (l == 0) {
        out[0] = (float)_C2S_0[0][0] * in[0];
        return;
    }
    if (l == 1) {
        out[0] = (float)_C2S_1[0][0] * in[0];
        out[stride] = (float)_C2S_1[1][1] * in[1];
        out[2 * stride] = (float)_C2S_1[2][2] * in[2];
        return;
    }
    for (int s = 0; s < 5; s++) {
        float v = 0.0f;
        for (int c = 0; c < 6; c++)
            v += (float)_C2S_2[c][s] * in[c];
        out[s * stride] = v;
    }
}

static void c2s_2d_f32(int la, int lb, const float *restrict cart, float *restrict sph) {
    const int nca = (la + 1) * (la + 2) / 2, ncb = (lb + 1) * (lb + 2) / 2;
    const int nsb = 2 * lb + 1;
    float tmp[6 * 5];
    GDFT_ANALYZER_ZERO(tmp, sizeof(tmp));
    for (int ia = 0; ia < nca; ia++)
        c2s_apply_1d(lb, cart + ia * ncb, tmp + ia * nsb, 1);
    for (int jb = 0; jb < nsb; jb++) {
        float col[6];
        GDFT_ANALYZER_ZERO(col, sizeof(col));
        for (int ia = 0; ia < nca; ia++)
            col[ia] = tmp[ia * nsb + jb];
        c2s_apply_1d(la, col, sph + jb, nsb);
    }
}

/* SIMD-batched c2s_2d across ng <= COSX_BLK_NP points: cart[nca*ncb][COSX_BLK_NP] -> sph[nsa*nsb][COSX_BLK_NP] */
static void c2s_2d_blk(int la, int lb, int ng, const float cart[][COSX_BLK_NP], float sph[][COSX_BLK_NP]) {
    const int nca = (la + 1) * (la + 2) / 2;
    const int nsb = 2 * lb + 1;
    if (la == 0 && lb == 0) {
        const float c = (float)(_C2S_0[0][0] * _C2S_0[0][0]);
#pragma omp simd
        for (int k = 0; k < ng; k++)
            sph[0][k] = c * cart[0][k];
        return;
    }
    float tmp[6 * 5][COSX_BLK_NP];
    GDFT_ANALYZER_ZERO(tmp, sizeof(tmp));
    for (int ia = 0; ia < nca; ia++) {
        if (lb == 0) {
            const float c = (float)_C2S_0[0][0];
#pragma omp simd
            for (int k = 0; k < ng; k++)
                tmp[ia * nsb][k] = c * cart[ia][k];
        } else if (lb == 1) {
            const float c0 = (float)_C2S_1[0][0], c1 = (float)_C2S_1[1][1], c2 = (float)_C2S_1[2][2];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                tmp[ia * nsb + 0][k] = c0 * cart[ia * 3 + 0][k];
                tmp[ia * nsb + 1][k] = c1 * cart[ia * 3 + 1][k];
                tmp[ia * nsb + 2][k] = c2 * cart[ia * 3 + 2][k];
            }
        } else {
            for (int s = 0; s < 5; s++) {
                const float c0 = (float)_C2S_2[0][s], c1 = (float)_C2S_2[1][s], c2 = (float)_C2S_2[2][s];
                const float c3 = (float)_C2S_2[3][s], c4 = (float)_C2S_2[4][s], c5 = (float)_C2S_2[5][s];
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
            const float c = (float)_C2S_0[0][0];
#pragma omp simd
            for (int k = 0; k < ng; k++)
                sph[jb][k] = c * tmp[jb][k];
        } else if (la == 1) {
            const float c0 = (float)_C2S_1[0][0], c1 = (float)_C2S_1[1][1], c2 = (float)_C2S_1[2][2];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                sph[0 * nsb + jb][k] = c0 * tmp[0 * nsb + jb][k];
                sph[1 * nsb + jb][k] = c1 * tmp[1 * nsb + jb][k];
                sph[2 * nsb + jb][k] = c2 * tmp[2 * nsb + jb][k];
            }
        } else {
            for (int s = 0; s < 5; s++) {
                const float c0 = (float)_C2S_2[0][s], c1 = (float)_C2S_2[1][s], c2 = (float)_C2S_2[2][s];
                const float c3 = (float)_C2S_2[3][s], c4 = (float)_C2S_2[4][s], c5 = (float)_C2S_2[5][s];
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    sph[s * nsb + jb][k] = c0 * tmp[0 * nsb + jb][k] + c1 * tmp[1 * nsb + jb][k] + c2 * tmp[2 * nsb + jb][k]
                        + c3 * tmp[3 * nsb + jb][k] + c4 * tmp[4 * nsb + jb][k] + c5 * tmp[5 * nsb + jb][k];
                }
            }
        }
    }
}

/* SIMD-batched Obara-Saika near-field rinv for la, lb <= 2 over ng <= COSX_BLK_NP points */
static void eval_rinv_os_blk(const cosx_pair_t *pr, int ng, const float *restrict Cx, const float *restrict Cy,
    const float *restrict Cz, float sph_out[][COSX_BLK_NP]) {
    const int la = pr->la, lb = pr->lb, mmax = la + lb;
    if (mmax == 0) {
        float acc[COSX_BLK_NP];
        memset(acc, 0, (size_t)ng * sizeof(float));
        for (int ip = 0; ip < pr->nprim; ip++) {
            const cosx_prim_t *pm = &pr->prims[ip];
            const float px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
            for (int k = 0; k < ng; k++) {
                const float dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
                float f0;
                boys_f32(0, p * (dx * dx + dy * dy + dz * dz), &f0);
                acc[k] += fac * f0;
            }
        }
        const float c = (float)(_C2S_0[0][0] * _C2S_0[0][0]);
#pragma omp simd
        for (int k = 0; k < ng; k++)
            sph_out[0][k] = c * acc[k];
        return;
    }
    if (mmax == 1) {
        float s0[COSX_BLK_NP], sx[COSX_BLK_NP], sy[COSX_BLK_NP], sz[COSX_BLK_NP];
        memset(s0, 0, (size_t)ng * sizeof(float));
        memset(sx, 0, (size_t)ng * sizeof(float));
        memset(sy, 0, (size_t)ng * sizeof(float));
        memset(sz, 0, (size_t)ng * sizeof(float));
        for (int ip = 0; ip < pr->nprim; ip++) {
            const cosx_prim_t *pm = &pr->prims[ip];
            const float px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
            const float pax = pm->PAx, pay = pm->PAy, paz = pm->PAz;
            for (int k = 0; k < ng; k++) {
                const float PCx = px - Cx[k], PCy = py - Cy[k], PCz = pz - Cz[k];
                float F[2];
                boys_f32(1, p * (PCx * PCx + PCy * PCy + PCz * PCz), F);
                const float v0 = fac * F[0], v1 = fac * F[1];
                s0[k] += v0;
                sx[k] += pax * v0 - PCx * v1;
                sy[k] += pay * v0 - PCy * v1;
                sz[k] += paz * v0 - PCz * v1;
            }
        }
        if (la == 1) {
            const float c = (float)(_C2S_1[0][0] * _C2S_0[0][0]);
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                sph_out[0][k] = c * sx[k];
                sph_out[1][k] = c * sy[k];
                sph_out[2][k] = c * sz[k];
            }
        } else {
            const float c = (float)(_C2S_0[0][0] * _C2S_1[0][0]);
            const float abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                sph_out[0][k] = c * (sx[k] + abx * s0[k]);
                sph_out[1][k] = c * (sy[k] + aby * s0[k]);
                sph_out[2][k] = c * (sz[k] + abz * s0[k]);
            }
        }
        return;
    }
    const int n_os = (mmax == 2) ? 10 : ((mmax == 3) ? 20 : 35);
    float acc[35][COSX_BLK_NP];
    for (int i = 0; i < n_os; i++)
        memset(acc[i], 0, (size_t)ng * sizeof(float));
    float V[5][35][COSX_BLK_NP];
    for (int ip = 0; ip < pr->nprim; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        const float px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const float pax = pm->PAx, pay = pm->PAy, paz = pm->PAz, inv2p = 0.5f * pm->inv_p;
        float PCx[COSX_BLK_NP], PCy[COSX_BLK_NP], PCz[COSX_BLK_NP];
        for (int k = 0; k < ng; k++) {
            const float dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
            PCx[k] = dx;
            PCy[k] = dy;
            PCz[k] = dz;
            float F[5];
            boys_f32(mmax, p * (dx * dx + dy * dy + dz * dz), F);
            for (int m = 0; m <= mmax; m++)
                V[m][0][k] = fac * F[m];
        }
        for (int atot = 1; atot <= mmax; atot++) {
            const int mlim = mmax - atot;
            for (int ax = atot; ax >= 0; ax--) {
                for (int ay = atot - ax; ay >= 0; ay--) {
                    const int az = atot - ax - ay;
                    const int dst = _OS_IDX[ax][ay][az];
                    if (ax > 0) {
                        const int src1 = _OS_IDX[ax - 1][ay][az];
                        if (ax > 1) {
                            const int src2 = _OS_IDX[ax - 2][ay][az];
                            const float c2 = (float)(ax - 1) * inv2p;
                            for (int m = 0; m <= mlim; m++) {
#pragma omp simd
                                for (int k = 0; k < ng; k++)
                                    V[m][dst][k] = pax * V[m][src1][k] - PCx[k] * V[m + 1][src1][k]
                                        + c2 * (V[m][src2][k] - V[m + 1][src2][k]);
                            }
                        } else {
                            for (int m = 0; m <= mlim; m++) {
#pragma omp simd
                                for (int k = 0; k < ng; k++)
                                    V[m][dst][k] = pax * V[m][src1][k] - PCx[k] * V[m + 1][src1][k];
                            }
                        }
                    } else if (ay > 0) {
                        const int src1 = _OS_IDX[0][ay - 1][az];
                        if (ay > 1) {
                            const int src2 = _OS_IDX[0][ay - 2][az];
                            const float c2 = (float)(ay - 1) * inv2p;
                            for (int m = 0; m <= mlim; m++) {
#pragma omp simd
                                for (int k = 0; k < ng; k++)
                                    V[m][dst][k] = pay * V[m][src1][k] - PCy[k] * V[m + 1][src1][k]
                                        + c2 * (V[m][src2][k] - V[m + 1][src2][k]);
                            }
                        } else {
                            for (int m = 0; m <= mlim; m++) {
#pragma omp simd
                                for (int k = 0; k < ng; k++)
                                    V[m][dst][k] = pay * V[m][src1][k] - PCy[k] * V[m + 1][src1][k];
                            }
                        }
                    } else {
                        const int src1 = _OS_IDX[0][0][az - 1];
                        if (az > 1) {
                            const int src2 = _OS_IDX[0][0][az - 2];
                            const float c2 = (float)(az - 1) * inv2p;
                            for (int m = 0; m <= mlim; m++) {
#pragma omp simd
                                for (int k = 0; k < ng; k++)
                                    V[m][dst][k] = paz * V[m][src1][k] - PCz[k] * V[m + 1][src1][k]
                                        + c2 * (V[m][src2][k] - V[m + 1][src2][k]);
                            }
                        } else {
                            for (int m = 0; m <= mlim; m++) {
#pragma omp simd
                                for (int k = 0; k < ng; k++)
                                    V[m][dst][k] = paz * V[m][src1][k] - PCz[k] * V[m + 1][src1][k];
                            }
                        }
                    }
                }
            }
        }
        for (int idx = 0; idx < n_os; idx++) {
#pragma omp simd
            for (int k = 0; k < ng; k++)
                acc[idx][k] += V[0][idx][k];
        }
    }
    /* HRR into cart[nca*ncb][COSX_BLK_NP] */
    float cart[36][COSX_BLK_NP];
    const int nca = pr->nca, ncb = pr->ncb;
    const float abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
    if (lb == 0) {
        const int aoff = _OS_OFF[la];
        for (int ia = 0; ia < nca; ia++) {
            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
            const int idx = _OS_IDX[ax][ay][az];
            memcpy(cart[ia], acc[idx], (size_t)ng * sizeof(float));
        }
        (void)aoff;
    } else if (lb == 1) {
        for (int ia = 0; ia < nca; ia++) {
            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
            const int i0 = _OS_IDX[ax][ay][az];
            const int ix = _OS_IDX[ax + 1][ay][az], iy = _OS_IDX[ax][ay + 1][az], iz = _OS_IDX[ax][ay][az + 1];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                cart[ia * 3 + 0][k] = acc[ix][k] + abx * acc[i0][k];
                cart[ia * 3 + 1][k] = acc[iy][k] + aby * acc[i0][k];
                cart[ia * 3 + 2][k] = acc[iz][k] + abz * acc[i0][k];
            }
        }
    } else {
        /* lb == 2: first build H1[3][20][COSX_BLK_NP] for btot=1 (atot <= la+1 <= 3), then cart[nca*6] for btot=2 */
        float H1[3][20][COSX_BLK_NP];
        const int n_a1 = (la == 0) ? 1 : ((la == 1) ? 4 : ((la == 2) ? 10 : 20));
        const int alim1 = la + 1;
        for (int atot = 0; atot <= alim1; atot++) {
            for (int ax = atot; ax >= 0; ax--) {
                for (int ay = atot - ax; ay >= 0; ay--) {
                    const int az = atot - ax - ay;
                    const int i0 = _OS_IDX[ax][ay][az];
                    const int ix = _OS_IDX[ax + 1][ay][az], iy = _OS_IDX[ax][ay + 1][az], iz = _OS_IDX[ax][ay][az + 1];
#pragma omp simd
                    for (int k = 0; k < ng; k++) {
                        H1[0][i0][k] = acc[ix][k] + abx * acc[i0][k];
                        H1[1][i0][k] = acc[iy][k] + aby * acc[i0][k];
                        H1[2][i0][k] = acc[iz][k] + abz * acc[i0][k];
                    }
                }
            }
        }
        (void)n_a1;
        for (int ia = 0; ia < nca; ia++) {
            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
            const int i0 = _OS_IDX[ax][ay][az];
            const int ix = _OS_IDX[ax + 1][ay][az], iy = _OS_IDX[ax][ay + 1][az], iz = _OS_IDX[ax][ay][az + 1];
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                cart[ia * 6 + 0][k] = H1[0][ix][k] + abx * H1[0][i0][k]; /* (2,0,0) */
                cart[ia * 6 + 1][k] = H1[0][iy][k] + aby * H1[0][i0][k]; /* (1,1,0) */
                cart[ia * 6 + 2][k] = H1[0][iz][k] + abz * H1[0][i0][k]; /* (1,0,1) */
                cart[ia * 6 + 3][k] = H1[1][iy][k] + aby * H1[1][i0][k]; /* (0,2,0) */
                cart[ia * 6 + 4][k] = H1[1][iz][k] + abz * H1[1][i0][k]; /* (0,1,1) */
                cart[ia * 6 + 5][k] = H1[2][iz][k] + abz * H1[2][i0][k]; /* (0,0,2) */
            }
        }
    }
    (void)ncb;
    c2s_2d_blk(la, lb, ng, cart, sph_out);
}

/* Default shell-pair Schwarz cutoff for the COSX exchange build (route Integral Acc2E leg). */
static const double _COSX_PAIR_TOL = 1e-7;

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

int gdft_cosx_init(gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcbas *restrict xcbas,
    const gdft_xcgrid *restrict grid, const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env,
    const int64_t *restrict ao_offs, const double *schwarz, const double *S_d, int nthreads, double pair_tol) {
    GDFT_SPAN_FN("ints");
    memset(cx, 0, sizeof(*cx));
    const int64_t n = xcbas->nao, nn = n * n;
    cx->n = n;
    /* 1. Build overlap-fitting matrix Q = (M + 1e-7 I)^-1 S */
    const gdft_mark mark = gdft_arena_mark();
    const int par_thr = (bl->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    const size_t nn_pad = gdft_rows((size_t)nn);
    float *M = gdft_take_zeros((size_t)nn * sizeof(float));
    float *Q = cosx_alloc64((size_t)nn * sizeof(float));
    int64_t *ipiv = gdft_take((size_t)n * sizeof(int64_t));
    float *M_parts = gdft_take_zeros((size_t)par_thr * nn_pad * sizeof(float));
    if (!M || !Q || !ipiv || !M_parts) {
        free(Q);
        gdft_arena_free(mark);
        return 1;
    }
    const int saved_thr = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && par_thr > 1)
        bl->set_threads(1);
#pragma omp parallel num_threads(par_thr)
    {
        const int thr = thr_idx();
        float *mine = M_parts + (size_t)thr * nn_pad;
        float *F = gdft_scr(0, (size_t)(n * 256) * sizeof(float));
        float *loc = gdft_scr(1, (size_t)nn * sizeof(float));
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            const int64_t na = grid->act[blk], np = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np || !F || !loc)
                continue;
            const int64_t h0 = grid->blks[blk];
            const float *phi = grid->cache + grid->offs[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            for (int64_t mu = 0; mu < na; mu++) {
                const float *restrict pm = phi + mu * np;
                float *restrict fm = F + mu * np;
#pragma omp simd
                for (int64_t p = 0; p < np; p++)
                    fm[p] = sqrtf(grid->wts[h0 + p]) * pm[p];
            }
            bl->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, na, np, 1.0f, F, np, 0.0f, loc, na);
            for (int64_t i = 0; i < na; i++) {
                const int64_t gi = fns[i];
                for (int64_t j = 0; j <= i; j++) {
                    const int64_t gj = fns[j];
                    const float v = loc[i * na + j];
                    if (gi >= gj)
                        mine[gi * n + gj] += v;
                    else
                        mine[gj * n + gi] += v;
                }
            }
        }
    }
    if (bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    for (int t = 0; t < par_thr; t++) {
        const float *restrict mp_t = M_parts + (size_t)t * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            M[e] += mp_t[e];
    }
    for (int64_t i = 0; i < n; i++) {
        M[i * n + i] += 1e-7f;
        for (int64_t j = 0; j < i; j++)
            M[j * n + i] = M[i * n + j];
    }
    for (int64_t e = 0; e < nn; e++)
        Q[e] = (float)S_d[e];
    int64_t info = 0;
    bl->sgetrf(&n, &n, M, &n, ipiv, &info);
    if (!info)
        bl->sgetrs("N", &n, &n, M, &n, ipiv, Q, &n, &info, 1);
    gdft_arena_free(mark);
    if (info) {
        free(Q);
        return 1;
    }
    cx->qmat = Q;

    /* 2. Pack surviving shell pairs (sh_a <= sh_b) with Schwarz above the Acc2E cutoff */
    const double ptol = pair_tol > 0.0 ? pair_tol : _COSX_PAIR_TOL;
    int64_t cap = 0;
    for (int a = 0; a < nbas; a++)
        for (int b = a; b < nbas; b++)
            if (schwarz[a * nbas + b] > ptol)
                cap++;
    cosx_pair_t *pairs = cosx_zalloc64((size_t)(cap ? cap : 1) * sizeof(cosx_pair_t));
    if (!pairs)
        return 1;
    int64_t npair = 0;
    for (int a = 0; a < nbas; a++) {
        const int *ba = bas + a * BAS_SLOTS;
        const int la = ba[ANG_OF], npa = ba[NPRIM_OF], nca = (la + 1) * (la + 2) / 2, nsa = 2 * la + 1;
        const double *A = env + atm[ba[ATOM_OF] * ATM_SLOTS + PTR_COORD];
        const double *ea = env + ba[PTR_EXP], *ca = env + ba[PTR_COEFF];
        for (int b = a; b < nbas; b++) {
            if (schwarz[a * nbas + b] <= ptol)
                continue;
            const int *bb = bas + b * BAS_SLOTS;
            const int lb = bb[ANG_OF], npb = bb[NPRIM_OF], ncb = (lb + 1) * (lb + 2) / 2, nsb = 2 * lb + 1;
            const double *B = env + atm[bb[ATOM_OF] * ATM_SLOTS + PTR_COORD];
            const double *eb = env + bb[PTR_EXP], *cb = env + bb[PTR_COEFF];
            if (la > 2 || lb > 2 || ba[NCTR_OF] > 1 || bb[NCTR_OF] > 1)
                cx->has_high_l = 1;
            cosx_pair_t *pr = &pairs[npair++];
            pr->sh_a = a;
            pr->sh_b = b;
            pr->la = la;
            pr->lb = lb;
            pr->nsa = nsa;
            pr->nsb = nsb;
            pr->nca = nca;
            pr->ncb = ncb;
            pr->ao_a = ao_offs[a];
            pr->ao_b = ao_offs[b];
            pr->ABx = (float)(A[0] - B[0]);
            pr->ABy = (float)(A[1] - B[1]);
            pr->ABz = (float)(A[2] - B[2]);
            const double ab2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) + (A[2] - B[2]) * (A[2] - B[2]);
            cosx_prim_t *pbuf = cosx_alloc64((size_t)(npa * npb) * sizeof(cosx_prim_t));
            float *mp = cosx_zalloc64((size_t)(10 * nsa * nsb) * sizeof(float));
            if (!pbuf || !mp) {
                free(pbuf);
                free(mp);
                free(pairs);
                return 1;
            }
            int cnt = 0;
            double pmin = 1e30, wsum = 0.0, px = 0.0, py = 0.0, pz = 0.0;
            for (int ip = 0; ip < npa; ip++) {
                const double aa = ea[ip], wa = ca[ip];
                for (int jp = 0; jp < npb; jp++) {
                    const double bbv = eb[jp], p = aa + bbv, inv_p = 1.0 / p;
                    const double Kab = (a == b) ? 1.0 : exp(-aa * bbv * inv_p * ab2);
                    if (Kab < 1e-16)
                        continue;
                    const double Px = (a == b) ? A[0] : (aa * A[0] + bbv * B[0]) * inv_p;
                    const double Py = (a == b) ? A[1] : (aa * A[1] + bbv * B[1]) * inv_p;
                    const double Pz = (a == b) ? A[2] : (aa * A[2] + bbv * B[2]) * inv_p;
                    const double w = Kab * fabs(wa * cb[jp]);
                    if (p < pmin)
                        pmin = p;
                    wsum += w;
                    px += w * Px;
                    py += w * Py;
                    pz += w * Pz;
                    pbuf[cnt++] = (cosx_prim_t) {
                        .p = (float)p,
                        .inv_p = (float)inv_p,
                        .Px = (float)Px,
                        .Py = (float)Py,
                        .Pz = (float)Pz,
                        .PAx = (float)(Px - A[0]),
                        .PAy = (float)(Py - A[1]),
                        .PAz = (float)(Pz - A[2]),
                        .fac = (float)(2.0 * M_PI * inv_p * Kab * wa * cb[jp]),
                    };
                }
            }
            pr->nprim = cnt;
            pr->prims = pbuf;
            pr->mp = mp;
            if (wsum > 0.0) {
                pr->Px = (float)(px / wsum);
                pr->Py = (float)(py / wsum);
                pr->Pz = (float)(pz / wsum);
            } else {
                pr->Px = (float)(0.5 * (A[0] + B[0]));
                pr->Py = (float)(0.5 * (A[1] + B[1]));
                pr->Pz = (float)(0.5 * (A[2] + B[2]));
            }
            pr->rcut2 = (la <= 2 && lb <= 2 && cnt > 0) ? (float)(16.0 / pmin) : 1e30f;
            pr->bound = (float)schwarz[a * nbas + b];

            /* Precompute contracted spherical multipole moments (q, d, Theta) for la, lb <= 2 */
            if (la <= 2 && lb <= 2 && cnt > 0) {
                float cm[10 * 36];
                memset(cm, 0, sizeof(cm));
                for (int ip = 0; ip < npa; ip++) {
                    const double aa = ea[ip], wa = ca[ip];
                    for (int jp = 0; jp < npb; jp++) {
                        const double bbv = eb[jp], p = aa + bbv, inv_p = 1.0 / p;
                        const double Kab = (a == b) ? 1.0 : exp(-aa * bbv * inv_p * ab2);
                        if (Kab < 1e-16)
                            continue;
                        const float Px = (float)((a == b) ? A[0] : (aa * A[0] + bbv * B[0]) * inv_p);
                        const float Py = (float)((a == b) ? A[1] : (aa * A[1] + bbv * B[1]) * inv_p);
                        const float Pz = (float)((a == b) ? A[2] : (aa * A[2] + bbv * B[2]) * inv_p);
                        const float kw = (float)(Kab * wa * cb[jp]);
                        float mx[3][3][3], my[3][3][3], mz[3][3][3];
                        for (int ax = 0; ax <= la; ax++)
                            for (int bx = 0; bx <= lb; bx++) {
                                moment_1d(ax, bx, (float)p, Px, (float)A[0], (float)B[0], pr->Px, mx[ax][bx]);
                                moment_1d(ax, bx, (float)p, Py, (float)A[1], (float)B[1], pr->Py, my[ax][bx]);
                                moment_1d(ax, bx, (float)p, Pz, (float)A[2], (float)B[2], pr->Pz, mz[ax][bx]);
                            }
                        for (int ia = 0; ia < nca; ia++) {
                            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
                            for (int jb = 0; jb < ncb; jb++) {
                                const int bx = _COSX_CART[lb][jb][0], by = _COSX_CART[lb][jb][1], bz = _COSX_CART[lb][jb][2];
                                const float *vx = mx[ax][bx], *vy = my[ay][by], *vz = mz[az][bz];
                                const int ij = ia * ncb + jb;
                                cm[0 * 36 + ij] += kw * vx[0] * vy[0] * vz[0];
                                cm[1 * 36 + ij] += kw * vx[1] * vy[0] * vz[0];
                                cm[2 * 36 + ij] += kw * vx[0] * vy[1] * vz[0];
                                cm[3 * 36 + ij] += kw * vx[0] * vy[0] * vz[1];
                                cm[4 * 36 + ij] += kw * vx[2] * vy[0] * vz[0];
                                cm[5 * 36 + ij] += kw * vx[1] * vy[1] * vz[0];
                                cm[6 * 36 + ij] += kw * vx[1] * vy[0] * vz[1];
                                cm[7 * 36 + ij] += kw * vx[0] * vy[2] * vz[0];
                                cm[8 * 36 + ij] += kw * vx[0] * vy[1] * vz[1];
                                cm[9 * 36 + ij] += kw * vx[0] * vy[0] * vz[2];
                            }
                        }
                    }
                }
                const int nij = nsa * nsb;
                float qm = 0.0f, dm = 0.0f, m2m = 0.0f;
                for (int comp = 0; comp < 10; comp++)
                    c2s_2d_f32(la, lb, cm + comp * 36, mp + comp * nij);
                for (int ij = 0; ij < nij; ij++) {
                    const float aq = fabsf(mp[0 * nij + ij]);
                    const float ad = fabsf(mp[1 * nij + ij]) + fabsf(mp[2 * nij + ij]) + fabsf(mp[3 * nij + ij]);
                    const float am2 = fabsf(mp[4 * nij + ij]) + fabsf(mp[5 * nij + ij]) + fabsf(mp[6 * nij + ij])
                        + fabsf(mp[7 * nij + ij]) + fabsf(mp[8 * nij + ij]) + fabsf(mp[9 * nij + ij]);
                    if (aq > qm)
                        qm = aq;
                    if (ad > dm)
                        dm = ad;
                    if (am2 > m2m)
                        m2m = am2;
                }
                pr->qmax = qm;
                pr->dmax = dm;
                pr->m2max = m2m;
            }
        }
    }
    cx->npair = npair;
    cx->pairs = pairs;
    (void)ci;
    (void)natm;
    return 0;
}

void gdft_cosx_free(gdft_cosx *cx) {
    if (!cx)
        return;
    cosx_pair_t *pairs = (cosx_pair_t *)cx->pairs;
    if (pairs) {
        for (int64_t i = 0; i < cx->npair; i++) {
            free(pairs[i].prims);
            free(pairs[i].mp);
        }
        free(pairs);
    }
    free(cx->qmat);
    memset(cx, 0, sizeof(*cx));
}

#if defined(__GNUC__) || defined(__clang__)
#define COSX_INLINE static inline __attribute__((always_inline))
#else
#define COSX_INLINE static inline
#endif

COSX_INLINE void accum_mp_blk(const float *restrict mp, int nsa, int nsb, int same, int ng,
    const float *restrict v0, const float *restrict v1, const float *restrict v2,
    const float *restrict v3, const float *restrict v4, const float *restrict v5,
    const float *restrict v6, const float *restrict v7, const float *restrict v8,
    const float *restrict v9, const float *restrict Xa, const float *restrict Xb,
    float *restrict Ya, float *restrict Yb) {
    const int nij = nsa * nsb;
    for (int i = 0; i < nsa; i++) {
        const float *restrict xai = Xa + (int64_t)i * ng;
        float *restrict yai = Ya + (int64_t)i * ng;
        for (int j = 0; j < nsb; j++) {
            const float *restrict xbj = Xb + (int64_t)j * ng;
            float *restrict ybj = Yb + (int64_t)j * ng;
            const int ij = i * nsb + j;
            const float m0 = mp[0 * nij + ij], m1 = mp[1 * nij + ij], m2 = mp[2 * nij + ij], m3 = mp[3 * nij + ij];
            const float m4 = mp[4 * nij + ij], m5 = mp[5 * nij + ij], m6 = mp[6 * nij + ij], m7 = mp[7 * nij + ij];
            const float m8 = mp[8 * nij + ij], m9 = mp[9 * nij + ij];
            if (!same) {
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    const float aij = m0 * v0[k] + m1 * v1[k] + m2 * v2[k] + m3 * v3[k]
                        + m4 * v4[k] + m5 * v5[k] + m6 * v6[k] + m7 * v7[k]
                        + m8 * v8[k] + m9 * v9[k];
                    ybj[k] += xai[k] * aij;
                    yai[k] += xbj[k] * aij;
                }
            } else {
#pragma omp simd
                for (int k = 0; k < ng; k++) {
                    const float aij = m0 * v0[k] + m1 * v1[k] + m2 * v2[k] + m3 * v3[k]
                        + m4 * v4[k] + m5 * v5[k] + m6 * v6[k] + m7 * v7[k]
                        + m8 * v8[k] + m9 * v9[k];
                    ybj[k] += xai[k] * aij;
                }
            }
        }
    }
}

int gdft_cosx_ex(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcgrid *restrict grid,
    const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env, int env_len,
    const float *D_f, int nthreads, double *ex) {
    GDFT_SPAN_FN("scf");
    const int64_t n = cx->n, nn = n * n;
    const cosx_pair_t *pairs = (const cosx_pair_t *)cx->pairs;
    const int64_t npair = cx->npair;
    const int par_thr = (bl->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    const size_t nn_pad = gdft_rows((size_t)nn);
    float *K_parts = gdft_scr(3, (size_t)par_thr * nn_pad * sizeof(float));
    if (!K_parts)
        return 1;
    memset(K_parts, 0, (size_t)par_thr * nn_pad * sizeof(float));
    const int saved_thr = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && par_thr > 1)
        bl->set_threads(1);
    int failed = 0;
    const int nth_f = par_thr > 1 ? par_thr : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
        const gdft_mark tmark = gdft_arena_mark();
        const int thr = thr_idx();
        float *K_mine = K_parts + (size_t)thr * nn_pad;
        float *F_blk = gdft_scr(0, (size_t)(256 * n) * sizeof(float));
        float *D_sub = gdft_scr(1, (size_t)(2 * n * n) * sizeof(float));
        float *XY = gdft_scr(2, (size_t)(2 * COSX_BLK_NP * n) * sizeof(float));
        float *col_max = gdft_take((size_t)(n > 0 ? n : 1) * sizeof(float));
        const int64_t rinv_w = (cx->has_high_l && ci && ci->rinv)
            ? gdft_query_work(ci->rinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env)
            : 0;
        double *cenv = cx->has_high_l ? gdft_take((size_t)env_len * sizeof(double)) : NULL;
        double *cbuf = cx->has_high_l ? gdft_take(256 * sizeof(double)) : NULL;
        double *ccache = (cx->has_high_l && rinv_w > 0) ? gdft_take((size_t)rinv_w * sizeof(double)) : NULL;
        if (!F_blk || !D_sub || !XY || !col_max || (cx->has_high_l && (!cenv || !cbuf || (rinv_w > 0 && !ccache))))
            loc_fail = 1;
        if (cenv)
            memcpy(cenv, env, (size_t)env_len * sizeof(double));
        float *K_sub = D_sub + n * n, *X = XY, *Y = XY + COSX_BLK_NP * n;
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (loc_fail)
                continue;
            const int64_t na = grid->act[blk], np_tot = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np_tot)
                continue;
            const int64_t h0 = grid->blks[blk];
            const float *phi = grid->cache + grid->offs[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            for (int64_t mu = 0; mu < na; mu++) {
                const float *restrict pm = phi + mu * np_tot;
                float *restrict fm = F_blk + mu * np_tot;
#pragma omp simd
                for (int64_t p = 0; p < np_tot; p++)
                    fm[p] = sqrtf(grid->wts[h0 + p]) * pm[p];
            }
            for (int64_t mu = 0; mu < na; mu++)
                memcpy(D_sub + mu * n, D_f + fns[mu] * n, (size_t)n * sizeof(float));
            for (int64_t p0 = 0; p0 < np_tot; p0 += COSX_BLK_NP) {
                const int64_t np = np_tot - p0 < COSX_BLK_NP ? np_tot - p0 : COSX_BLK_NP;
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, n, np, na, 1.0f, D_sub, n, F_blk + p0, np_tot, 0.0f, X, np);
                memset(Y, 0, (size_t)(n * np) * sizeof(float));
                const float *pts = grid->pts + 3 * (h0 + p0);
                float bx = 0.0f, by = 0.0f, bz = 0.0f;
                for (int64_t g = 0; g < np; g++) {
                    bx += pts[3 * g + 0];
                    by += pts[3 * g + 1];
                    bz += pts[3 * g + 2];
                }
                const float inv_np = 1.0f / (float)np;
                bx *= inv_np;
                by *= inv_np;
                bz *= inv_np;
                float brad2 = 0.0f;
                for (int64_t g = 0; g < np; g++) {
                    const float dx = pts[3 * g + 0] - bx, dy = pts[3 * g + 1] - by, dz = pts[3 * g + 2] - bz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > brad2)
                        brad2 = d2;
                }
                const float brad = sqrtf(brad2);
                for (int64_t mu = 0; mu < n; mu++) {
                    const float *restrict xm = X + mu * np;
                    float mx = 0.0f;
#pragma omp simd reduction(max : mx)
                    for (int64_t g = 0; g < np; g++)
                        mx = fmaxf(mx, fabsf(xm[g]));
                    col_max[mu] = mx;
                }
                for (int64_t ip = 0; ip < npair; ip++) {
                    const cosx_pair_t *pr = &pairs[ip];
                    const int nsa = pr->nsa, nsb = pr->nsb, nij = nsa * nsb;
                    const int64_t a0 = pr->ao_a, b0 = pr->ao_b;
                    float xab = 0.0f;
                    for (int i = 0; i < nsa; i++)
                        if (col_max[a0 + i] > xab)
                            xab = col_max[a0 + i];
                    for (int j = 0; j < nsb; j++)
                        if (col_max[b0 + j] > xab)
                            xab = col_max[b0 + j];
                    if (xab * pr->bound < 1e-6f)
                        continue;
                    const float bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
                    const float bdist = sqrtf(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
                    if (bdist > 0.0f) {
                        const float invr_b = 1.0f / bdist, invr2_b = invr_b * invr_b;
                        if (xab * (pr->qmax * invr_b + pr->dmax * invr2_b + pr->m2max * invr2_b * invr_b) < 1e-6f)
                            continue;
                    }
                    const int same = (pr->sh_a == pr->sh_b);
                    float rx[COSX_BLK_NP], ry[COSX_BLK_NP], rz[COSX_BLK_NP], r2[COSX_BLK_NP];
                    const float ppx = pr->Px, ppy = pr->Py, ppz = pr->Pz;
                    float min_d2 = 1e30f;
#pragma omp simd reduction(min : min_d2)
                    for (int64_t g = 0; g < np; g++) {
                        const float dx = pts[3 * g + 0] - ppx;
                        const float dy = pts[3 * g + 1] - ppy;
                        const float dz = pts[3 * g + 2] - ppz;
                        const float d2 = dx * dx + dy * dy + dz * dz;
                        rx[g] = dx;
                        ry[g] = dy;
                        rz[g] = dz;
                        r2[g] = d2;
                        min_d2 = fminf(min_d2, d2);
                    }
                    const int all_far = (pr->rcut2 < 1e20f) && (min_d2 > pr->rcut2);
                    if (all_far) {
                        const float invr_max = 1.0f / sqrtf(min_d2), invr2_max = invr_max * invr_max;
                        const float est = xab * (pr->qmax * invr_max + pr->dmax * invr2_max + pr->m2max * invr2_max * invr_max);
                        if (est < 1e-6f)
                            continue;
                        float v0[COSX_BLK_NP], v1[COSX_BLK_NP], v2[COSX_BLK_NP], v3[COSX_BLK_NP];
                        float v4[COSX_BLK_NP], v5[COSX_BLK_NP], v6[COSX_BLK_NP], v7[COSX_BLK_NP], v8[COSX_BLK_NP], v9[COSX_BLK_NP];
#pragma omp simd
                        for (int64_t g = 0; g < np; g++) {
                            const float d2 = r2[g], invr = 1.0f / sqrtf(d2), invr2 = invr * invr, invr3 = invr * invr2, invr5 = 0.5f * invr3 * invr2;
                            const float dx = rx[g], dy = ry[g], dz = rz[g];
                            v0[g] = invr;
                            v1[g] = dx * invr3;
                            v2[g] = dy * invr3;
                            v3[g] = dz * invr3;
                            v4[g] = (3.0f * dx * dx - d2) * invr5;
                            v5[g] = (6.0f * dx * dy) * invr5;
                            v6[g] = (6.0f * dx * dz) * invr5;
                            v7[g] = (3.0f * dy * dy - d2) * invr5;
                            v8[g] = (6.0f * dy * dz) * invr5;
                            v9[g] = (3.0f * dz * dz - d2) * invr5;
                        }
                        accum_mp_blk(pr->mp, nsa, nsb, same, (int)np, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                            X + a0 * np, X + b0 * np, Y + a0 * np, Y + b0 * np);
                    } else if (pr->la <= 2 && pr->lb <= 2 && pr->nprim > 0) {
                        int near_idx[COSX_BLK_NP], far_idx[COSX_BLK_NP], nnear = 0, nfar = 0;
                        float cx_n[COSX_BLK_NP], cy_n[COSX_BLK_NP], cz_n[COSX_BLK_NP];
                        for (int64_t g = 0; g < np; g++) {
                            if (r2[g] > pr->rcut2)
                                far_idx[nfar++] = (int)g;
                            else {
                                near_idx[nnear] = (int)g;
                                cx_n[nnear] = pts[3 * g + 0];
                                cy_n[nnear] = pts[3 * g + 1];
                                cz_n[nnear] = pts[3 * g + 2];
                                nnear++;
                            }
                        }
                        if (nfar > 0) {
                            float v0[COSX_BLK_NP], v1[COSX_BLK_NP], v2[COSX_BLK_NP], v3[COSX_BLK_NP];
                            float v4[COSX_BLK_NP], v5[COSX_BLK_NP], v6[COSX_BLK_NP], v7[COSX_BLK_NP], v8[COSX_BLK_NP], v9[COSX_BLK_NP];
                            float Xa[5 * COSX_BLK_NP], Xb[5 * COSX_BLK_NP], Ya[5 * COSX_BLK_NP], Yb[5 * COSX_BLK_NP];
                            for (int k = 0; k < nfar; k++) {
                                const int g = far_idx[k];
                                const float d2 = r2[g], invr = 1.0f / sqrtf(d2), invr2 = invr * invr, invr3 = invr * invr2, invr5 = 0.5f * invr3 * invr2;
                                const float dx = rx[g], dy = ry[g], dz = rz[g];
                                v0[k] = invr;
                                v1[k] = dx * invr3;
                                v2[k] = dy * invr3;
                                v3[k] = dz * invr3;
                                v4[k] = (3.0f * dx * dx - d2) * invr5;
                                v5[k] = (6.0f * dx * dy) * invr5;
                                v6[k] = (6.0f * dx * dz) * invr5;
                                v7[k] = (3.0f * dy * dy - d2) * invr5;
                                v8[k] = (6.0f * dy * dz) * invr5;
                                v9[k] = (3.0f * dz * dz - d2) * invr5;
                            }
                            for (int i = 0; i < nsa; i++) {
                                memset(Ya + i * nfar, 0, (size_t)nfar * sizeof(float));
                                const float *restrict xi = X + (a0 + i) * np;
                                float *restrict xai = Xa + i * nfar;
                                for (int k = 0; k < nfar; k++)
                                    xai[k] = xi[far_idx[k]];
                            }
                            for (int j = 0; j < nsb; j++) {
                                memset(Yb + j * nfar, 0, (size_t)nfar * sizeof(float));
                                const float *restrict xj = X + (b0 + j) * np;
                                float *restrict xbj = Xb + j * nfar;
                                for (int k = 0; k < nfar; k++)
                                    xbj[k] = xj[far_idx[k]];
                            }
                            accum_mp_blk(pr->mp, nsa, nsb, same, nfar, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, Xa, Xb, Ya, Yb);
                            for (int j = 0; j < nsb; j++) {
                                float *restrict yj = Y + (b0 + j) * np;
                                const float *restrict ybj = Yb + j * nfar;
                                for (int k = 0; k < nfar; k++)
                                    yj[far_idx[k]] += ybj[k];
                            }
                            if (!same) {
                                for (int i = 0; i < nsa; i++) {
                                    float *restrict yi = Y + (a0 + i) * np;
                                    const float *restrict yai = Ya + i * nfar;
                                    for (int k = 0; k < nfar; k++)
                                        yi[far_idx[k]] += yai[k];
                                }
                            }
                        }
                        if (nnear > 0) {
                            float sph[25][COSX_BLK_NP];
                            eval_rinv_os_blk(pr, nnear, cx_n, cy_n, cz_n, sph);
                            float Xa[5][COSX_BLK_NP], Xb[5][COSX_BLK_NP], Ya[5][COSX_BLK_NP], Yb[5][COSX_BLK_NP];
                            for (int i = 0; i < nsa; i++) {
                                memset(Ya[i], 0, (size_t)nnear * sizeof(float));
                                const float *restrict xi = X + (a0 + i) * np;
                                for (int k = 0; k < nnear; k++)
                                    Xa[i][k] = xi[near_idx[k]];
                            }
                            for (int j = 0; j < nsb; j++) {
                                memset(Yb[j], 0, (size_t)nnear * sizeof(float));
                                const float *restrict xj = X + (b0 + j) * np;
                                for (int k = 0; k < nnear; k++)
                                    Xb[j][k] = xj[near_idx[k]];
                            }
                            for (int i = 0; i < nsa; i++) {
                                for (int j = 0; j < nsb; j++) {
                                    const float *restrict aij = sph[i * nsb + j];
                                    if (!same) {
#pragma omp simd
                                        for (int k = 0; k < nnear; k++) {
                                            Yb[j][k] += Xa[i][k] * aij[k];
                                            Ya[i][k] += Xb[j][k] * aij[k];
                                        }
                                    } else {
#pragma omp simd
                                        for (int k = 0; k < nnear; k++)
                                            Yb[j][k] += Xa[i][k] * aij[k];
                                    }
                                }
                            }
                            for (int j = 0; j < nsb; j++) {
                                float *restrict yj = Y + (b0 + j) * np;
                                for (int k = 0; k < nnear; k++)
                                    yj[near_idx[k]] += Yb[j][k];
                            }
                            if (!same) {
                                for (int i = 0; i < nsa; i++) {
                                    float *restrict yi = Y + (a0 + i) * np;
                                    for (int k = 0; k < nnear; k++)
                                        yi[near_idx[k]] += Ya[i][k];
                                }
                            }
                        }
                    } else if (ci && ci->rinv) {
                        typedef int (*cint1e_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
                        GDFT_ASSUME(cenv && cbuf);
                        for (int64_t g = 0; g < np; g++) {
                            cenv[PTR_RINV + 0] = (double)pts[3 * g + 0];
                            cenv[PTR_RINV + 1] = (double)pts[3 * g + 1];
                            cenv[PTR_RINV + 2] = (double)pts[3 * g + 2];
                            int shls[2] = { pr->sh_a, pr->sh_b };
                            if (!((cint1e_fn)ci->rinv)(cbuf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, ccache))
                                memset(cbuf, 0, (size_t)nij * sizeof(double));
                            for (int i = 0; i < nsa; i++) {
                                const float xi = X[(a0 + i) * np + g];
                                float yi = 0.0f;
                                for (int j = 0; j < nsb; j++) {
                                    const float aij = (float)cbuf[j * nsa + i];
                                    Y[(b0 + j) * np + g] += xi * aij;
                                    if (!same)
                                        yi += X[(b0 + j) * np + g] * aij;
                                }
                                if (!same)
                                    Y[(a0 + i) * np + g] += yi;
                            }
                        }
                    }
                }
                bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, na, n, np, 1.0f, F_blk + p0, np_tot, Y, np, p0 == 0 ? 0.0f : 1.0f, K_sub, n);
            }
            /* Accumulate K_mine[fns[mu], :] += K_sub */
            for (int64_t mu = 0; mu < na; mu++) {
                float *restrict km = K_mine + fns[mu] * n;
                const float *restrict ks = K_sub + mu * n;
#pragma omp simd
                for (int64_t nu = 0; nu < n; nu++)
                    km[nu] += ks[nu];
            }
        }
        gdft_arena_free(tmark);
        fail_pad[thr_idx() * 16] = loc_fail;
    }
    for (int t = 0; t < nth_f; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(fmark);
    if (bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    if (failed)
        return 1;
    float *K_raw = gdft_scr(0, (size_t)nn * sizeof(float));
    float *K_fit = gdft_scr(1, (size_t)nn * sizeof(float));
    if (!K_raw || !K_fit)
        return 1;
    memset(K_raw, 0, (size_t)nn * sizeof(float));
    for (int t = 0; t < par_thr; t++) {
        const float *restrict kp = K_parts + (size_t)t * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            K_raw[e] += kp[e];
    }
    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0f, cx->qmat, n, K_raw, n, 0.0f, K_fit, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double v = 0.5 * ((double)K_fit[i * n + j] + (double)K_fit[j * n + i]);
            ex[i * n + j] = ex[j * n + i] = v;
        }
    return 0;
}

void gdft_cosx_vecs(const void *restrict blas_p, int64_t nspin, int64_t n, int64_t act, int64_t npts,
    const float *dens, const int64_t *restrict idx, const float *vals, const float *df,
    float *vecs) {
    const gdft_blas *blas = blas_p;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    float *d_sub = gdft_take((size_t)(n * act) * sizeof(float));
    for (int64_t s = 0; s < nspin; s++) {
        const float *ds = dens + s * n * n;
        float *plain_out = vecs + (2 * s) * n * npts;
        float *df_out = vecs + (2 * s + 1) * n * npts;
        for (int64_t i = 0; i < n; i++) {
            const float *di = ds + i * n;
            float *sub_i = d_sub + i * act;
            for (int64_t a = 0; a < act; a++)
                sub_i[a] = di[idx[a]];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npts, act, 1.0f, d_sub, act, vals, npts,
            0.0f, plain_out, npts);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, npts, n, 1.0f, ds, n, df, npts, 0.0f,
            df_out, npts);
    }
    gdft_arena_free(mark);
}

void gdft_cosx_acc(const void *restrict blas_p, int64_t nspin, int64_t n, int64_t act, int64_t npts,
    const int64_t *restrict idx, const float *vals, const float *df_bas,
    const float *wts, const float *ctr, float *out) {
    const gdft_blas *blas = blas_p;
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    float *wtd = gdft_take((size_t)(n * npts) * sizeof(float));
    float *tmp_an = gdft_take((size_t)(act * n) * sizeof(float));
    for (int64_t s = 0; s < nspin; s++) {
        const float *plain = ctr + (2 * s) * n * npts;
        const float *df = ctr + (2 * s + 1) * n * npts;
        float *out_s = out + s * n * n;

        for (int64_t i = 0; i < n; i++) {
            const float *pi = plain + i * npts;
            float *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++)
                wi[p] = pi[p] * wts[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, npts, 1.0f, df_bas, npts, wtd,
            npts, 1.0f, out_s, n);

        for (int64_t i = 0; i < n; i++) {
            const float *fi = df + i * npts;
            float *wi = wtd + i * npts;
            for (int64_t p = 0; p < npts; p++)
                wi[p] = fi[p] * wts[p];
        }
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, act, n, npts, 1.0f, vals, npts, wtd,
            npts, 0.0f, tmp_an, n);
        for (int64_t a = 0; a < act; a++) {
            float *dst = out_s + idx[a] * n;
            const float *src = tmp_an + a * n;
            for (int64_t j = 0; j < n; j++)
                dst[j] += src[j];
        }
    }
    gdft_arena_free(mark);
}

void gdft_cosx_sym(int64_t nspin, int64_t n, float *out) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    for (int64_t s = 0; s < nspin; s++)
        gdft_symz(n, out + s * n * n, 0.25f, 1.0f, 0, out + s * n * n, 1);
}

int64_t gdft_cosx_pairs(int64_t nch, int64_t n, int64_t npts, const float *vecs, int64_t nshell,
    const int64_t *fn_shs, int64_t npairs, const int64_t *sh0,
    const int64_t *sh1, const float *pair_bounds, float tol,
    int64_t *kp0, int64_t *kp1) {
    GDFT_SPAN_FN("scf");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("npts", npts);
    const gdft_mark mark = gdft_arena_mark();
    float *max = gdft_take_zeros((size_t)nshell * sizeof(float));
    const int64_t stride = n * npts;
    for (int64_t f = 0; f < n; f++) {
        float fmax = 0.0f;
        for (int64_t c = 0; c < nch; c++) {
            const float *row = vecs + c * stride + f * npts;
            for (int64_t p = 0; p < npts; p++) {
                const float av = fabsf(row[p]);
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
        const float li = max[i];
        const float lj = max[j];
        const float b = pair_bounds[i * nshell + j] * (li > lj ? li : lj);
        if (b >= tol) {
            kp0[kept] = i;
            kp1[kept] = j;
            kept++;
        }
    }
    gdft_arena_free(mark);
    return kept;
}
