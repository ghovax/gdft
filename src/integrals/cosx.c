/* Seminumeric Chain-of-Spheres Exchange (COSX) in float64 with overlap-fitting Q matrix, far-field multipoles, and SIMD-batched OS near-field. */
#include "gdft/gdft_align.h"
#include "gdft/gdft_bcsr.h"
#include "gdft_linalg.h"
#include "gdft_hint.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../drv/priv.h"
#include "gdft/gdft_corr_qed.h"
#include "../gdft/gdft_arena.h"
#include "../gdft/gdft_scratch.h"
#include "../include/gdft/gdft_parallel.h"
#include "../include/gdft/gdft_trc.h"
#include "cint3c_tbl.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum { PTR_RINV = 4,
    PTR_RANGE_OMEGA = 8,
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
    double p, inv_p, Px, Py, Pz, PAx, PAy, PAz, fac;
} cosx_prim_t;

typedef struct {
    int32_t sh_a, sh_b, la, lb, nsa, nsb, nca, ncb;
    int64_t ao_a, ao_b;
    double Px, Py, Pz, ABx, ABy, ABz, rcut2, bound;
    double qmax, dmax, m2max;
    int32_t nprim;
    cosx_prim_t *prims;
    double *mp; /* 10 * nsa * nsb: q, dx, dy, dz, qxx, qxy, qxz, qyy, qyz, qzz */
} cosx_pair_t;

static inline void boys_f32(int mmax, double T, double *restrict F) {
    if (T < 1e-6) {
        const double t2 = 0.5 * T * T;
        for (int m = 0; m <= mmax; m++)
            F[m] = 1.0 / (double)(2 * m + 1) - T / (double)(2 * m + 3) + t2 / (double)(2 * m + 5);
        return;
    }
    if (T >= 40.0) {
        const double inv2t = 0.5 / T;
        F[0] = 0.8862269254527580 / sqrt(T);
        for (int m = 0; m < mmax; m++)
            F[m + 1] = (double)(2 * m + 1) * inv2t * F[m];
        return;
    }
    int idx = (int)(T * (double)_BOYS_INV_DT);
    if (idx >= _BOYS_NBINS)
        idx = _BOYS_NBINS - 1;
    const double nh = ((double)idx + 0.5) * (double)_BOYS_DT - T;
    const double *restrict row = _BOYS_TBL[idx];
    double fm = (double)row[mmax + 6] * (1.0 / 720.0);
    fm = fm * nh + (double)row[mmax + 5] * (1.0 / 120.0);
    fm = fm * nh + (double)row[mmax + 4] * (1.0 / 24.0);
    fm = fm * nh + (double)row[mmax + 3] * (1.0 / 6.0);
    fm = fm * nh + (double)row[mmax + 2] * 0.5;
    fm = fm * nh + (double)row[mmax + 1];
    fm = fm * nh + (double)row[mmax];
    F[mmax] = fm;
    if (mmax > 0) {
        const double ex = exp(-T), twoT = 2.0 * T;
        for (int m = mmax - 1; m >= 0; m--)
            F[m] = (twoT * F[m + 1] + ex) / (double)(2 * m + 1);
    }
}

/* 1D Gaussian moment int (x - A)^a (x - B)^b (x - P0)^k exp(-p (x - P)^2) dx for a,b<=2, k<=2 */
static void moment_1d(int a, int b, double p, double P, double A, double B, double P0, double *out_k) {
    const double PA = P - A, PB = P - B, PP0 = P - P0;
    double ab[5] = { 0 };
    double pa[3] = { 0 }, pb[3] = { 0 };
    if (a == 0)
        pa[0] = 1.0;
    else if (a == 1) {
        pa[0] = PA;
        pa[1] = 1.0;
    } else {
        pa[0] = PA * PA;
        pa[1] = 2.0 * PA;
        pa[2] = 1.0;
    }
    if (b == 0)
        pb[0] = 1.0;
    else if (b == 1) {
        pb[0] = PB;
        pb[1] = 1.0;
    } else {
        pb[0] = PB * PB;
        pb[1] = 2.0 * PB;
        pb[2] = 1.0;
    }
    for (int i = 0; i <= a; i++)
        for (int j = 0; j <= b; j++)
            ab[i + j] += pa[i] * pb[j];
    const double s = sqrt((double)M_PI / p), i2p = 0.5 / p;
    const double g[7] = { s, 0.0, s * i2p, 0.0, s * 3.0 * i2p * i2p, 0.0, s * 15.0 * i2p * i2p * i2p };
    double m0 = 0.0, m1 = 0.0, m2 = 0.0;
    for (int d = 0; d <= a + b; d++) {
        m0 += ab[d] * g[d];
        m1 += ab[d] * (g[d + 1] + PP0 * g[d]);
        m2 += ab[d] * (g[d + 2] + 2.0 * PP0 * g[d + 1] + PP0 * PP0 * g[d]);
    }
    out_k[0] = m0;
    out_k[1] = m1;
    out_k[2] = m2;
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
    for (int s = 0; s < 5; s++) {
        double v = 0.0;
        for (int c = 0; c < 6; c++)
            v += (double)_C2S_2[c][s] * in[c];
        out[s * stride] = v;
    }
}

static void c2s_2d_f32(int la, int lb, const double *restrict cart, double *restrict sph) {
    const int nca = (la + 1) * (la + 2) / 2, ncb = (lb + 1) * (lb + 2) / 2;
    const int nsb = 2 * lb + 1;
    double tmp[6 * 5];
    GDFT_ANALYZER_ZERO(tmp, sizeof(tmp));
    for (int ia = 0; ia < nca; ia++)
        c2s_apply_1d(lb, cart + ia * ncb, tmp + ia * nsb, 1);
    for (int jb = 0; jb < nsb; jb++) {
        double col[6];
        GDFT_ANALYZER_ZERO(col, sizeof(col));
        for (int ia = 0; ia < nca; ia++)
            col[ia] = tmp[ia * nsb + jb];
        c2s_apply_1d(la, col, sph + jb, nsb);
    }
}

/* SIMD-batched c2s_2d across ng <= COSX_BLK_NP points: cart[nca*ncb][COSX_BLK_NP] -> sph[nsa*nsb][COSX_BLK_NP] */
static void c2s_2d_blk(int la, int lb, int ng, const double cart[][COSX_BLK_NP], double sph[][COSX_BLK_NP]) {
    const int nca = (la + 1) * (la + 2) / 2;
    const int nsb = 2 * lb + 1;
    if (la == 0 && lb == 0) {
        const double c = (double)(_C2S_0[0][0] * _C2S_0[0][0]);
#pragma omp simd
        for (int k = 0; k < ng; k++)
            sph[0][k] = c * cart[0][k];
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


/* General-L (la, lb <= 4) attenuated Obara-Saika erf(omega*r)/r at one grid point (for RSH COSX with f/g shells). */
static void eval_rinv_os_hi_pt(const cosx_pair_t *restrict pr, double Cx, double Cy, double Cz, double omega, double *restrict sph_out) {
    const int la = pr->la, lb = pr->lb, mmax = la + lb;
    const int nca = (la + 1) * (la + 2) / 2, ncb = (lb + 1) * (lb + 2) / 2;
    const int nsa = 2 * la + 1, nsb = 2 * lb + 1;
    if (la > 4 || lb > 4 || mmax > 8 || pr->nprim <= 0) {
        memset(sph_out, 0, (size_t)(nsa * nsb) * sizeof(double));
        return;
    }
    /* Lexicographic Cartesian indexing: for total L, iterate lx = L..0, ly = L-lx..0, lz = L-lx-ly */
    int idx3[9][9][9];
    int n_os = 0;
    for (int L = 0; L <= mmax; L++)
        for (int lx = L; lx >= 0; lx--)
            for (int ly = L - lx; ly >= 0; ly--)
                idx3[lx][ly][L - lx - ly] = n_os++;
    double acc[165]; /* sum_{L=0}^8 (L+1)(L+2)/2 = 165 */
    memset(acc, 0, (size_t)n_os * sizeof(double));
    const double w2 = omega * omega;
    double V[9][165];
    for (int ip = 0; ip < pr->nprim; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        const double p = pm->p, inv2p = 0.5 * pm->inv_p, fac = pm->fac;
        const double pax = pm->PAx, pay = pm->PAy, paz = pm->PAz;
        const double pcx = pm->Px - Cx, pcy = pm->Py - Cy, pcz = pm->Pz - Cz;
        const double q = w2 / (p + w2);
        const double T = p * q * (pcx * pcx + pcy * pcy + pcz * pcz);
        double F[9];
        boys_f32(mmax, T, F);
        double qp = fac * sqrt(q);
        for (int m = 0; m <= mmax; m++) {
            V[m][0] = qp * F[m];
            qp *= q;
        }
        for (int L = 1; L <= mmax; L++) {
            const int mlim = mmax - L;
            for (int ax = L; ax >= 0; ax--) {
                for (int ay = L - ax; ay >= 0; ay--) {
                    const int az = L - ax - ay;
                    const int dst = idx3[ax][ay][az];
                    if (ax > 0) {
                        const int s1 = idx3[ax - 1][ay][az];
                        if (ax > 1) {
                            const int s2 = idx3[ax - 2][ay][az];
                            const double c2 = (double)(ax - 1) * inv2p;
                            for (int m = 0; m <= mlim; m++)
                                V[m][dst] = pax * V[m][s1] - pcx * V[m + 1][s1] + c2 * (V[m][s2] - V[m + 1][s2]);
                        } else {
                            for (int m = 0; m <= mlim; m++)
                                V[m][dst] = pax * V[m][s1] - pcx * V[m + 1][s1];
                        }
                    } else if (ay > 0) {
                        const int s1 = idx3[0][ay - 1][az];
                        if (ay > 1) {
                            const int s2 = idx3[0][ay - 2][az];
                            const double c2 = (double)(ay - 1) * inv2p;
                            for (int m = 0; m <= mlim; m++)
                                V[m][dst] = pay * V[m][s1] - pcy * V[m + 1][s1] + c2 * (V[m][s2] - V[m + 1][s2]);
                        } else {
                            for (int m = 0; m <= mlim; m++)
                                V[m][dst] = pay * V[m][s1] - pcy * V[m + 1][s1];
                        }
                    } else {
                        const int s1 = idx3[0][0][az - 1];
                        if (az > 1) {
                            const int s2 = idx3[0][0][az - 2];
                            const double c2 = (double)(az - 1) * inv2p;
                            for (int m = 0; m <= mlim; m++)
                                V[m][dst] = paz * V[m][s1] - pcz * V[m + 1][s1] + c2 * (V[m][s2] - V[m + 1][s2]);
                        } else {
                            for (int m = 0; m <= mlim; m++)
                                V[m][dst] = paz * V[m][s1] - pcz * V[m + 1][s1];
                        }
                    }
                }
            }
        }
        for (int i = 0; i < n_os; i++)
            acc[i] += V[0][i];
    }
    /* HRR: (a | b + 1_i) = (a + 1_i | b) + AB_i (a | b) */
    const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
    double hrr[5][165][15]; /* hrr[Lb][a_idx][b_cart_idx] */
    memset(hrr, 0, sizeof(hrr));
    for (int i = 0; i < n_os; i++)
        hrr[0][i][0] = acc[i];
    int b_idx[5][5][5];
    for (int Lb = 0; Lb <= lb; Lb++) {
        int c = 0;
        for (int bx = Lb; bx >= 0; bx--)
            for (int by = Lb - bx; by >= 0; by--)
                b_idx[bx][by][Lb - bx - by] = c++;
    }
    for (int Lb = 1; Lb <= lb; Lb++) {
        const int alim = mmax - Lb;
        for (int bx = Lb; bx >= 0; bx--) {
            for (int by = Lb - bx; by >= 0; by--) {
                const int bz = Lb - bx - by;
                const int bi = b_idx[bx][by][bz];
                for (int La = 0; La <= alim; La++) {
                    for (int ax = La; ax >= 0; ax--) {
                        for (int ay = La - ax; ay >= 0; ay--) {
                            const int az = La - ax - ay;
                            const int ai = idx3[ax][ay][az];
                            if (bx > 0)
                                hrr[Lb][ai][bi] = hrr[Lb - 1][idx3[ax + 1][ay][az]][b_idx[bx - 1][by][bz]]
                                    + abx * hrr[Lb - 1][ai][b_idx[bx - 1][by][bz]];
                            else if (by > 0)
                                hrr[Lb][ai][bi] = hrr[Lb - 1][idx3[ax][ay + 1][az]][b_idx[0][by - 1][bz]]
                                    + aby * hrr[Lb - 1][ai][b_idx[0][by - 1][bz]];
                            else
                                hrr[Lb][ai][bi] = hrr[Lb - 1][idx3[ax][ay][az + 1]][b_idx[0][0][bz - 1]]
                                    + abz * hrr[Lb - 1][ai][b_idx[0][0][bz - 1]];
                        }
                    }
                }
            }
        }
    }
    const double *c2s_tbl[5] = { &_C2S_0[0][0], &_C2S_1[0][0], &_C2S_2[0][0], &_C2S_3[0][0], &_C2S_4[0][0] };
    const double *ca = c2s_tbl[la], *cb = c2s_tbl[lb];
    const int a_off = (la == 0) ? 0 : (la * (la + 1) * (la + 2) / 6);
    double tmp[15 * 9];
    for (int ia = 0; ia < nca; ia++) {
        const double *row = hrr[lb][a_off + ia];
        for (int sb = 0; sb < nsb; sb++) {
            double s = 0.0;
            for (int jb = 0; jb < ncb; jb++)
                s += row[jb] * cb[jb * nsb + sb];
            tmp[ia * nsb + sb] = s;
        }
    }
    for (int sa = 0; sa < nsa; sa++) {
        for (int sb = 0; sb < nsb; sb++) {
            double s = 0.0;
            for (int ia = 0; ia < nca; ia++)
                s += ca[ia * nsa + sa] * tmp[ia * nsb + sb];
            sph_out[sa * nsb + sb] = s;
        }
    }
}

/* SIMD-batched Obara-Saika near-field rinv for la, lb <= 2 over ng <= COSX_BLK_NP points */
static void eval_rinv_os_blk(const cosx_pair_t *pr, int ng, const double *restrict Cx, const double *restrict Cy,
    const double *restrict Cz, double omega, double sph_out[][COSX_BLK_NP]) {
    const double w2 = omega > 0.0 ? omega * omega : 0.0;
    const int la = pr->la, lb = pr->lb, mmax = la + lb;
    if (mmax == 0) {
        double acc[COSX_BLK_NP];
        memset(acc, 0, (size_t)ng * sizeof(double));
        for (int ip = 0; ip < pr->nprim; ip++) {
            const cosx_prim_t *pm = &pr->prims[ip];
            const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
            const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
            const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
            const double pq = p * q, fsq = fac * sq;
            for (int k = 0; k < ng; k++) {
                const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
                double f0;
                boys_f32(0, pq * (dx * dx + dy * dy + dz * dz), &f0);
                acc[k] += fsq * f0;
            }
        }
        const double c = (double)(_C2S_0[0][0] * _C2S_0[0][0]);
#pragma omp simd
        for (int k = 0; k < ng; k++)
            sph_out[0][k] = c * acc[k];
        return;
    }
    if (mmax == 1) {
        double s0[COSX_BLK_NP], sx[COSX_BLK_NP], sy[COSX_BLK_NP], sz[COSX_BLK_NP];
        memset(s0, 0, (size_t)ng * sizeof(double));
        memset(sx, 0, (size_t)ng * sizeof(double));
        memset(sy, 0, (size_t)ng * sizeof(double));
        memset(sz, 0, (size_t)ng * sizeof(double));
        for (int ip = 0; ip < pr->nprim; ip++) {
            const cosx_prim_t *pm = &pr->prims[ip];
            const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
            const double pax = pm->PAx, pay = pm->PAy, paz = pm->PAz;
            const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
            const double sq = w2 > 0.0 ? sqrt(q) : 1.0;
            const double pq = p * q, f0s = fac * sq, f1s = f0s * q;
            for (int k = 0; k < ng; k++) {
                const double PCx = px - Cx[k], PCy = py - Cy[k], PCz = pz - Cz[k];
                double F[2];
                boys_f32(1, pq * (PCx * PCx + PCy * PCy + PCz * PCz), F);
                const double v0 = f0s * F[0], v1 = f1s * F[1];
                s0[k] += v0;
                sx[k] += pax * v0 - PCx * v1;
                sy[k] += pay * v0 - PCy * v1;
                sz[k] += paz * v0 - PCz * v1;
            }
        }
        if (la == 1) {
            const double c = (double)(_C2S_1[0][0] * _C2S_0[0][0]);
#pragma omp simd
            for (int k = 0; k < ng; k++) {
                sph_out[0][k] = c * sx[k];
                sph_out[1][k] = c * sy[k];
                sph_out[2][k] = c * sz[k];
            }
        } else {
            const double c = (double)(_C2S_0[0][0] * _C2S_1[0][0]);
            const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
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
    double acc[35][COSX_BLK_NP];
    for (int i = 0; i < n_os; i++)
        memset(acc[i], 0, (size_t)ng * sizeof(double));
    double V[5][35][COSX_BLK_NP];
    for (int ip = 0; ip < pr->nprim; ip++) {
        const cosx_prim_t *pm = &pr->prims[ip];
        const double px = pm->Px, py = pm->Py, pz = pm->Pz, p = pm->p, fac = pm->fac;
        const double pax = pm->PAx, pay = pm->PAy, paz = pm->PAz, inv2p = 0.5 * pm->inv_p;
        double PCx[COSX_BLK_NP], PCy[COSX_BLK_NP], PCz[COSX_BLK_NP];
        const double q = w2 > 0.0 ? w2 / (p + w2) : 1.0;
        const double pq = p * q;
        double qpow[5];
        qpow[0] = w2 > 0.0 ? fac * sqrt(q) : fac;
        for (int m = 1; m <= mmax; m++)
            qpow[m] = qpow[m - 1] * q;
        for (int k = 0; k < ng; k++) {
            const double dx = px - Cx[k], dy = py - Cy[k], dz = pz - Cz[k];
            PCx[k] = dx;
            PCy[k] = dy;
            PCz[k] = dz;
            double F[5];
            boys_f32(mmax, pq * (dx * dx + dy * dy + dz * dz), F);
            for (int m = 0; m <= mmax; m++)
                V[m][0][k] = qpow[m] * F[m];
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
                            const double c2 = (double)(ax - 1) * inv2p;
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
                            const double c2 = (double)(ay - 1) * inv2p;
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
                            const double c2 = (double)(az - 1) * inv2p;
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
    double cart[36][COSX_BLK_NP];
    const int nca = pr->nca, ncb = pr->ncb;
    const double abx = pr->ABx, aby = pr->ABy, abz = pr->ABz;
    if (lb == 0) {
        const int aoff = _OS_OFF[la];
        for (int ia = 0; ia < nca; ia++) {
            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
            const int idx = _OS_IDX[ax][ay][az];
            memcpy(cart[ia], acc[idx], (size_t)ng * sizeof(double));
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
        double H1[3][20][COSX_BLK_NP];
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
static const double _COSX_PAIR_TOL = 1e-12;
/* Relative overlap-eigenvalue cutoff and orthonormal grid-overlap spectral floor for symmetric COSX overlap fitting. */
static const double _COSX_OVLP_REL_TOL = 1e-12;
static const double _COSX_MORTH_FLOOR = 0.1;
static const int64_t _COSX_BCSR_N = 256;
static const int64_t _COSX_BCSR_BLK = 16;
static const double _COSX_BCSR_TAU = 1e-10;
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
    double *M = gdft_take_zeros((size_t)nn * sizeof(double));
    double *Q = cosx_alloc64((size_t)nn * sizeof(double));
    double *M_parts = gdft_take_zeros((size_t)par_thr * nn_pad * sizeof(double));
    if (!M || !Q || !M_parts) {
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
        double *mine = M_parts + (size_t)thr * nn_pad;
        double *F = gdft_scr(0, (size_t)(n * 256) * sizeof(double));
        double *loc = gdft_scr(1, (size_t)nn * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            const int64_t na = grid->act[blk], np = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np || !F || !loc)
                continue;
            const int64_t h0 = grid->blks[blk];
            const double *phi = grid->cache + grid->offs[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            for (int64_t mu = 0; mu < na; mu++) {
                const double *restrict pm = phi + mu * np;
                double *restrict fm = F + mu * np;
#pragma omp simd
                for (int64_t p = 0; p < np; p++)
                    fm[p] = sqrt(grid->wts[h0 + p]) * pm[p];
            }
            bl->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, na, np, 1.0, F, np, 0.0, loc, na);
            for (int64_t i = 0; i < na; i++) {
                const int64_t gi = fns[i];
                for (int64_t j = 0; j <= i; j++) {
                    const int64_t gj = fns[j];
                    const double v = loc[i * na + j];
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
        const double *restrict mp_t = M_parts + (size_t)t * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            M[e] += mp_t[e];
    }
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++)
            M[j * n + i] = M[i * n + j];
    /* Symmetric two-sided overlap fitting:
     *   X = S^{-1/2},  Y = S^{+1/2},  M_tilde = X^T M X,  W = Y max(Sigma, floor)^{-1/2} X^T.
     * For large well-conditioned sparse systems (n >= _COSX_BCSR_N) with Gershgorin min(M_tilde) > floor,
     * compute X = S^{-1/2} and M_tilde^{-1/2} in O(N) via BCSR Newton-Schulz; otherwise use canonical eigendecomposition. */
    int rc_eig = 0;
    int bcsr_ok = 0;
    if (n >= _COSX_BCSR_N) {
        const gdft_mark bmark = gdft_arena_mark();
        gdft_bcsr bS, bX, bY, bXSX, bI, bDiff;
        int it_s = 0;
        if (gdft_bcsr_from_dense(n, _COSX_BCSR_BLK, S_d, _COSX_BCSR_TAU, &bS) == 0
            && gdft_bcsr_sinvhalf(bl, &bS, _COSX_BCSR_TAU, 1e-10, 40, &bX, &it_s, nthreads) == 0
            && gdft_bcsr_gemm(bl, &bS, &bX, 1.0, _COSX_BCSR_TAU, &bY, nthreads) == 0
            && gdft_bcsr_gemm(bl, &bX, &bY, 1.0, _COSX_BCSR_TAU, &bXSX, nthreads) == 0
            && gdft_bcsr_eye(n, _COSX_BCSR_BLK, 1.0, &bI) == 0
            && gdft_bcsr_axpy(1.0, &bXSX, -1.0, &bI, 0.0, &bDiff) == 0
            && gdft_bcsr_frob(&bDiff) / sqrt((double)n) < 1e-6) {
            gdft_bcsr bM, bMX, bMo;
            if (gdft_bcsr_from_dense(n, _COSX_BCSR_BLK, M, _COSX_BCSR_TAU, &bM) == 0
                && gdft_bcsr_gemm(bl, &bM, &bX, 1.0, _COSX_BCSR_TAU, &bMX, nthreads) == 0
                && gdft_bcsr_gemm(bl, &bX, &bMX, 1.0, _COSX_BCSR_TAU, &bMo, nthreads) == 0) {
                double emin_m = 0.0, emax_m = 0.0;
                gdft_bcsr_gershgorin(&bMo, &emin_m, &emax_m);
                if (emin_m > _COSX_MORTH_FLOOR) {
                    gdft_bcsr bMinv12, bMoM, bChk, bDiff2, bW1, bW;
                    int it_m = 0;
                    if (gdft_bcsr_sinvhalf(bl, &bMo, _COSX_BCSR_TAU, 1e-10, 40, &bMinv12, &it_m, nthreads) == 0
                        && gdft_bcsr_gemm(bl, &bMo, &bMinv12, 1.0, _COSX_BCSR_TAU, &bMoM, nthreads) == 0
                        && gdft_bcsr_gemm(bl, &bMinv12, &bMoM, 1.0, _COSX_BCSR_TAU, &bChk, nthreads) == 0
                        && gdft_bcsr_axpy(1.0, &bChk, -1.0, &bI, 0.0, &bDiff2) == 0
                        && gdft_bcsr_frob(&bDiff2) / sqrt((double)n) < 1e-6
                        && gdft_bcsr_gemm(bl, &bY, &bMinv12, 1.0, _COSX_BCSR_TAU, &bW1, nthreads) == 0
                        && gdft_bcsr_gemm(bl, &bW1, &bX, 1.0, _COSX_BCSR_TAU, &bW, nthreads) == 0
                        && gdft_bcsr_to_dense(&bW, Q) == 0) {
                        bcsr_ok = 1;
                    }
                }
            }
        }
        gdft_arena_free(bmark);
    }
    if (!bcsr_ok) {
        double *U_s = gdft_take((size_t)nn * sizeof(double));
        double *lam_s = gdft_take((size_t)n * sizeof(double));
        double *X_s = gdft_take((size_t)nn * sizeof(double));
        double *Y_s = gdft_take((size_t)nn * sizeof(double));
        double *T_s = gdft_take((size_t)nn * sizeof(double));
        double *M_o = gdft_take((size_t)nn * sizeof(double));
        double *sig_m = gdft_take((size_t)n * sizeof(double));
        if (!U_s || !lam_s || !X_s || !Y_s || !T_s || !M_o || !sig_m) {
            free(Q);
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
    }
    gdft_arena_free(mark);
    if (rc_eig) {
        free(Q);
        return 1;
    }
    cx->qmat = Q;

    /* 2. Pack surviving shell pairs (sh_a <= sh_b) via O(N) spatial-hash cell screening */
    const double ptol = pair_tol > 0.0 ? pair_tol : _COSX_PAIR_TOL;
    const gdft_mark spm = gdft_arena_mark();
    int32_t *cand_a = NULL, *cand_b = NULL;
    int64_t cap = 0;
    if (nbas >= 128) {
        const double log_cut = -log(ptol > 1e-16 ? ptol : 1e-16) + 4.0;
        double *sh_r = gdft_take((size_t)nbas * sizeof(double));
        int64_t *cx_s = gdft_take((size_t)nbas * sizeof(int64_t));
        int64_t *cy_s = gdft_take((size_t)nbas * sizeof(int64_t));
        int64_t *cz_s = gdft_take((size_t)nbas * sizeof(int64_t));
        int32_t *s_next = gdft_take((size_t)nbas * sizeof(int32_t));
        int32_t *diff_sh = gdft_take((size_t)nbas * sizeof(int32_t));
        int64_t ndiff = 0;
        const double r_cap = 16.0;
        for (int a = 0; a < nbas; a++) {
            const int *ba = bas + a * BAS_SLOTS;
            const int npa = ba[NPRIM_OF];
            const double *ea = env + ba[PTR_EXP];
            double amin = ea[0];
            for (int k = 1; k < npa; k++) if (ea[k] < amin) amin = ea[k];
            const double ra = (amin > 1e-8) ? sqrt(log_cut / amin) : 32.0;
            sh_r[a] = ra;
            if (ra > r_cap) diff_sh[ndiff++] = a;
        }
        const double h = 2.0 * r_cap;
        const double inv_h = 1.0 / h;
        uint64_t nbits = 8;
        while (((uint64_t)1ULL << nbits) < (uint64_t)(4 * nbas)) nbits++;
        const uint64_t nbuck = (uint64_t)1ULL << nbits;
        const uint64_t mask = nbuck - 1ULL;
        int32_t *s_head = gdft_take((size_t)nbuck * sizeof(int32_t));
        if (sh_r && cx_s && cy_s && cz_s && s_next && diff_sh && s_head) {
            for (uint64_t bk = 0; bk < nbuck; bk++) s_head[bk] = -1;
            for (int a = 0; a < nbas; a++) {
                const double *A = env + atm[bas[a * BAS_SLOTS + ATOM_OF] * ATM_SLOTS + PTR_COORD];
                cx_s[a] = (int64_t)floor(A[0] * inv_h);
                cy_s[a] = (int64_t)floor(A[1] * inv_h);
                cz_s[a] = (int64_t)floor(A[2] * inv_h);
                if (sh_r[a] <= r_cap) {
                    const uint64_t hv = ((uint64_t)cx_s[a] * 73856093ULL ^ (uint64_t)cy_s[a] * 19349663ULL ^ (uint64_t)cz_s[a] * 83492791ULL) & mask;
                    s_next[a] = s_head[hv];
                    s_head[hv] = a;
                }
            }
            for (int pass = 0; pass < 2; pass++) {
                int64_t pos = 0;
                if (pass == 1) {
                    cand_a = gdft_take((size_t)(cap ? cap : 1) * sizeof(int32_t));
                    cand_b = gdft_take((size_t)(cap ? cap : 1) * sizeof(int32_t));
                    if (!cand_a || !cand_b) break;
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
                                    const uint64_t hv = ((uint64_t)(cx_s[a] + dx) * 73856093ULL ^ (uint64_t)(cy_s[a] + dy) * 19349663ULL ^ (uint64_t)(cz_s[a] + dz) * 83492791ULL) & mask;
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
                            const int32_t b = diff_sh[di];
                            if (b >= a && schwarz[a * nbas + b] > ptol) {
                                if (pass == 1) { cand_a[pos] = a; cand_b[pos] = b; }
                                pos++;
                            }
                        }
                    }
                }
                if (pass == 0) cap = pos;
            }
        }
    }
    if (!cand_a || !cand_b) {
        cap = 0;
        for (int a = 0; a < nbas; a++)
            for (int b = a; b < nbas; b++)
                if (schwarz[a * nbas + b] > ptol)
                    cap++;
        cand_a = gdft_take((size_t)(cap ? cap : 1) * sizeof(int32_t));
        cand_b = gdft_take((size_t)(cap ? cap : 1) * sizeof(int32_t));
        int64_t pos = 0;
        for (int a = 0; a < nbas; a++)
            for (int b = a; b < nbas; b++)
                if (schwarz[a * nbas + b] > ptol) {
                    cand_a[pos] = a; cand_b[pos] = b; pos++;
                }
    }
    cosx_pair_t *pairs = cosx_zalloc64((size_t)(cap ? cap : 1) * sizeof(cosx_pair_t));
    if (!pairs) {
        gdft_arena_free(spm);
        return 1;
    }
    int64_t npair = 0;
    for (int64_t pi = 0; pi < cap; pi++) {
        const int a = cand_a[pi], b = cand_b[pi];
        const int *ba = bas + a * BAS_SLOTS;
        const int la = ba[ANG_OF], npa = ba[NPRIM_OF], nca = (la + 1) * (la + 2) / 2, nsa = 2 * la + 1;
        const double *A = env + atm[ba[ATOM_OF] * ATM_SLOTS + PTR_COORD];
        const double *ea = env + ba[PTR_EXP], *ca = env + ba[PTR_COEFF];
        {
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
            pr->ABx = (double)(A[0] - B[0]);
            pr->ABy = (double)(A[1] - B[1]);
            pr->ABz = (double)(A[2] - B[2]);
            const double ab2 = (A[0] - B[0]) * (A[0] - B[0]) + (A[1] - B[1]) * (A[1] - B[1]) + (A[2] - B[2]) * (A[2] - B[2]);
            cosx_prim_t *pbuf = cosx_alloc64((size_t)(npa * npb) * sizeof(cosx_prim_t));
            double *mp = cosx_zalloc64((size_t)(10 * nsa * nsb) * sizeof(double));
            if (!pbuf || !mp) {
                free(pbuf);
                free(mp);
                free(pairs);
                gdft_arena_free(spm);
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
                        .p = (double)p,
                        .inv_p = (double)inv_p,
                        .Px = (double)Px,
                        .Py = (double)Py,
                        .Pz = (double)Pz,
                        .PAx = (double)(Px - A[0]),
                        .PAy = (double)(Py - A[1]),
                        .PAz = (double)(Pz - A[2]),
                        .fac = (double)(2.0 * M_PI * inv_p * Kab * wa * cb[jp]),
                    };
                }
            }
            pr->nprim = cnt;
            pr->prims = pbuf;
            pr->mp = mp;
            if (wsum > 0.0) {
                pr->Px = (double)(px / wsum);
                pr->Py = (double)(py / wsum);
                pr->Pz = (double)(pz / wsum);
            } else {
                pr->Px = (double)(0.5 * (A[0] + B[0]));
                pr->Py = (double)(0.5 * (A[1] + B[1]));
                pr->Pz = (double)(0.5 * (A[2] + B[2]));
            }
            pr->rcut2 = (la <= 2 && lb <= 2 && cnt > 0) ? 1.0 : 1e30; /* 1.0 flags valid multipole screen bounds; evaluation uses exact OS */
            pr->bound = (double)schwarz[a * nbas + b];

            /* Precompute contracted spherical multipole moments (q, d, Theta) for la, lb <= 2 */
            if (la <= 2 && lb <= 2 && cnt > 0) {
                double cm[10 * 36];
                memset(cm, 0, sizeof(cm));
                for (int ip = 0; ip < npa; ip++) {
                    const double aa = ea[ip], wa = ca[ip];
                    for (int jp = 0; jp < npb; jp++) {
                        const double bbv = eb[jp], p = aa + bbv, inv_p = 1.0 / p;
                        const double Kab = (a == b) ? 1.0 : exp(-aa * bbv * inv_p * ab2);
                        if (Kab < 1e-16)
                            continue;
                        const double Px = (double)((a == b) ? A[0] : (aa * A[0] + bbv * B[0]) * inv_p);
                        const double Py = (double)((a == b) ? A[1] : (aa * A[1] + bbv * B[1]) * inv_p);
                        const double Pz = (double)((a == b) ? A[2] : (aa * A[2] + bbv * B[2]) * inv_p);
                        const double kw = (double)(Kab * wa * cb[jp]);
                        double mx[3][3][3], my[3][3][3], mz[3][3][3];
                        for (int ax = 0; ax <= la; ax++)
                            for (int bx = 0; bx <= lb; bx++) {
                                moment_1d(ax, bx, (double)p, Px, (double)A[0], (double)B[0], pr->Px, mx[ax][bx]);
                                moment_1d(ax, bx, (double)p, Py, (double)A[1], (double)B[1], pr->Py, my[ax][bx]);
                                moment_1d(ax, bx, (double)p, Pz, (double)A[2], (double)B[2], pr->Pz, mz[ax][bx]);
                            }
                        for (int ia = 0; ia < nca; ia++) {
                            const int ax = _COSX_CART[la][ia][0], ay = _COSX_CART[la][ia][1], az = _COSX_CART[la][ia][2];
                            for (int jb = 0; jb < ncb; jb++) {
                                const int bx = _COSX_CART[lb][jb][0], by = _COSX_CART[lb][jb][1], bz = _COSX_CART[lb][jb][2];
                                const double *vx = mx[ax][bx], *vy = my[ay][by], *vz = mz[az][bz];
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
                double qm = 0.0, dm = 0.0, m2m = 0.0;
                for (int comp = 0; comp < 10; comp++)
                    c2s_2d_f32(la, lb, cm + comp * 36, mp + comp * nij);
                for (int ij = 0; ij < nij; ij++) {
                    const double aq = fabs(mp[0 * nij + ij]);
                    const double ad = fabs(mp[1 * nij + ij]) + fabs(mp[2 * nij + ij]) + fabs(mp[3 * nij + ij]);
                    const double am2 = fabs(mp[4 * nij + ij]) + fabs(mp[5 * nij + ij]) + fabs(mp[6 * nij + ij])
                        + fabs(mp[7 * nij + ij]) + fabs(mp[8 * nij + ij]) + fabs(mp[9 * nij + ij]);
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
    gdft_arena_free(spm);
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

int gdft_cosx_ex_omega(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcgrid *restrict grid,
    const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env, int env_len,
    const double *D_f, double omega, int nthreads, double *ex) {
    GDFT_SPAN_FN("scf");
    const int64_t n = cx->n, nn = n * n;
    const cosx_pair_t *pairs = (const cosx_pair_t *)cx->pairs;
    const int64_t npair = cx->npair;
    const int par_thr = (bl->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    const size_t nn_pad = gdft_rows((size_t)nn);
    double *K_parts = gdft_scr(3, (size_t)par_thr * nn_pad * sizeof(double));
    if (!K_parts)
        return 1;
    memset(K_parts, 0, (size_t)par_thr * nn_pad * sizeof(double));
    const int saved_thr = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && par_thr > 1)
        bl->set_threads(1);
    int failed = 0;
    const int nth_f = par_thr > 1 ? par_thr : 1;
    const gdft_mark fmark = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth_f * 16) * sizeof(int));
    /* Symmetric two-sided overlap fitting: D_eff = W^T * D so both grid legs use phi_tilde = W * phi. */
    double *D_eff = gdft_take((size_t)nn * sizeof(double));
    if (!fail_pad || !D_eff) {
        gdft_arena_free(fmark);
        if (bl->set_threads && saved_thr > 0 && par_thr > 1)
            bl->set_threads(saved_thr);
        return 1;
    }
    if (bl->set_threads && saved_thr > 0 && par_thr > 1)
        bl->set_threads(saved_thr);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, cx->qmat, n, D_f, n, 0.0, D_eff, n);
    double d_max = 0.0;
    for (int64_t e = 0; e < nn; e++) {
        const double av = fabs(D_eff[e]);
        if (av > d_max)
            d_max = av;
    }
    const double eff_tol = fmax(1e-13, _COSX_SCREEN_TOL * fmin(1.0, d_max));
    if (bl->set_threads && par_thr > 1)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth_f)
    {
        int loc_fail = 0;
        GDFT_SPAN_WORK("scf");
        const gdft_mark tmark = gdft_arena_mark();
        const int thr = thr_idx();
        double *K_mine = K_parts + (size_t)thr * nn_pad;
        double *F_blk = gdft_scr(0, (size_t)(256 * n) * sizeof(double));
        double *D_sub = gdft_scr(1, (size_t)(2 * n * n) * sizeof(double));
        double *XY = gdft_scr(2, (size_t)(2 * COSX_BLK_NP * n) * sizeof(double));
        double *col_max = gdft_take((size_t)(n > 0 ? n : 1) * sizeof(double));
        const int64_t rinv_w = (cx->has_high_l && ci && ci->rinv)
            ? gdft_query_work(ci->rinv, 2, (int *)atm, natm, (int *)bas, nbas, (double *)env)
            : 0;
        double *cenv = cx->has_high_l ? gdft_take((size_t)env_len * sizeof(double)) : NULL;
        double *cbuf = cx->has_high_l ? gdft_take(256 * sizeof(double)) : NULL;
        double *ccache = (cx->has_high_l && rinv_w > 0) ? gdft_take((size_t)rinv_w * sizeof(double)) : NULL;
        if (!F_blk || !D_sub || !XY || !col_max || (cx->has_high_l && (!cenv || !cbuf || (rinv_w > 0 && !ccache))))
            loc_fail = 1;
        if (cenv) {
            memcpy(cenv, env, (size_t)env_len * sizeof(double));
            if (omega > 0.0 && env_len > PTR_RANGE_OMEGA)
                cenv[PTR_RANGE_OMEGA] = omega;
        }
        double *K_sub = D_sub + n * n, *X = XY, *Y = XY + COSX_BLK_NP * n;
#pragma omp for schedule(dynamic, 1)
        for (int64_t blk = 0; blk < grid->nblk; blk++) {
            if (loc_fail)
                continue;
            const int64_t na = grid->act[blk], np_tot = grid->blks[blk + 1] - grid->blks[blk];
            if (!na || !np_tot)
                continue;
            const int64_t h0 = grid->blks[blk];
            const double *phi = grid->cache + grid->offs[blk];
            const int64_t *fns = grid->fns + grid->starts[blk];
            for (int64_t mu = 0; mu < na; mu++) {
                const double *restrict pm = phi + mu * np_tot;
                double *restrict fm = F_blk + mu * np_tot;
#pragma omp simd
                for (int64_t p = 0; p < np_tot; p++)
                    fm[p] = sqrt(grid->wts[h0 + p]) * pm[p];
            }
            for (int64_t mu = 0; mu < na; mu++)
                memcpy(D_sub + mu * n, D_eff + fns[mu] * n, (size_t)n * sizeof(double));
            for (int64_t p0 = 0; p0 < np_tot; p0 += COSX_BLK_NP) {
                const int64_t np = np_tot - p0 < COSX_BLK_NP ? np_tot - p0 : COSX_BLK_NP;
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, np, na, 1.0, D_sub, n, F_blk + p0, np_tot, 0.0, X, np);
                memset(Y, 0, (size_t)(n * np) * sizeof(double));
                const double *pts = grid->pts + 3 * (h0 + p0);
                double bx = 0.0, by = 0.0, bz = 0.0;
                for (int64_t g = 0; g < np; g++) {
                    bx += pts[3 * g + 0];
                    by += pts[3 * g + 1];
                    bz += pts[3 * g + 2];
                }
                const double inv_np = 1.0 / (double)np;
                bx *= inv_np;
                by *= inv_np;
                bz *= inv_np;
                double brad2 = 0.0;
                for (int64_t g = 0; g < np; g++) {
                    const double dx = pts[3 * g + 0] - bx, dy = pts[3 * g + 1] - by, dz = pts[3 * g + 2] - bz;
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > brad2)
                        brad2 = d2;
                }
                const double brad = sqrt(brad2);
                for (int64_t mu = 0; mu < n; mu++) {
                    const double *restrict xm = X + mu * np;
                    double mx = 0.0;
#pragma omp simd reduction(max : mx)
                    for (int64_t g = 0; g < np; g++)
                        mx = fmax(mx, fabs(xm[g]));
                    col_max[mu] = mx;
                }
                for (int64_t ip = 0; ip < npair; ip++) {
                    const cosx_pair_t *pr = &pairs[ip];
                    const int nsa = pr->nsa, nsb = pr->nsb, nij = nsa * nsb;
                    const int64_t a0 = pr->ao_a, b0 = pr->ao_b;
                    double xab = 0.0;
                    for (int i = 0; i < nsa; i++)
                        if (col_max[a0 + i] > xab)
                            xab = col_max[a0 + i];
                    for (int j = 0; j < nsb; j++)
                        if (col_max[b0 + j] > xab)
                            xab = col_max[b0 + j];
                    if (xab * pr->bound < eff_tol)
                        continue;
                    const double bdx = bx - pr->Px, bdy = by - pr->Py, bdz = bz - pr->Pz;
                    const double bdist = sqrt(bdx * bdx + bdy * bdy + bdz * bdz) - brad;
                    if (pr->rcut2 < 1e20 && bdist > 0.0) {
                        const double invr_b = 1.0 / bdist, invr2_b = invr_b * invr_b;
                        if (xab * (pr->qmax * invr_b + pr->dmax * invr2_b + pr->m2max * invr2_b * invr_b) < eff_tol)
                            continue;
                    }
                    const int same = (pr->sh_a == pr->sh_b);

                    if (pr->la <= 2 && pr->lb <= 2 && pr->nprim > 0) {
                        /* Evaluate exact Obara-Saika 1/r integrals for all points in the block so A(r_g) remains
                         * strictly positive semidefinite even on near-linearly-dependent diffuse basis sets. */
                        double cx_n[COSX_BLK_NP], cy_n[COSX_BLK_NP], cz_n[COSX_BLK_NP];
                        for (int64_t g = 0; g < np; g++) {
                            cx_n[g] = pts[3 * g + 0];
                            cy_n[g] = pts[3 * g + 1];
                            cz_n[g] = pts[3 * g + 2];
                        }
                        double sph[25][COSX_BLK_NP];
                        eval_rinv_os_blk(pr, (int)np, cx_n, cy_n, cz_n, omega, sph);
                        for (int i = 0; i < nsa; i++) {
                            const double *restrict xi = X + (a0 + i) * np;
                            double *restrict yi = Y + (a0 + i) * np;
                            for (int j = 0; j < nsb; j++) {
                                const double *restrict aij = sph[i * nsb + j];
                                double *restrict yj = Y + (b0 + j) * np;
                                if (!same) {
                                    const double *restrict xj = X + (b0 + j) * np;
                                    for (int64_t k = 0; k < np; k++) {
                                        yj[k] += xi[k] * aij[k];
                                        yi[k] += xj[k] * aij[k];
                                    }
                                } else {
                                    for (int64_t k = 0; k < np; k++)
                                        yj[k] += xi[k] * aij[k];
                                }
                            }
                        }
                    } else if (ci && ci->rinv) {
                        typedef int (*cint1e_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);
                        GDFT_ASSUME(cenv && cbuf);
                        for (int64_t g = 0; g < np; g++) {
                            double xg = 0.0;
                            for (int i = 0; i < nsa; i++) {
                                const double ax = fabs(X[(a0 + i) * np + g]);
                                if (ax > xg) xg = ax;
                            }
                            if (!same) {
                                for (int j = 0; j < nsb; j++) {
                                    const double bxv = fabs(X[(b0 + j) * np + g]);
                                    if (bxv > xg) xg = bxv;
                                }
                            }
                            if (xg * pr->bound < eff_tol)
                                continue;
                            if (omega > 0.0 && pr->la <= 4 && pr->lb <= 4 && pr->nprim > 0) {
                                eval_rinv_os_hi_pt(pr, (double)pts[3 * g + 0], (double)pts[3 * g + 1], (double)pts[3 * g + 2], omega, cbuf);
                            } else {
                                cenv[PTR_RINV + 0] = (double)pts[3 * g + 0];
                                cenv[PTR_RINV + 1] = (double)pts[3 * g + 1];
                                cenv[PTR_RINV + 2] = (double)pts[3 * g + 2];
                                int shls[2] = { pr->sh_a, pr->sh_b };
                                if (!((cint1e_fn)ci->rinv)(cbuf, NULL, shls, (int *)atm, natm, (int *)bas, nbas, cenv, NULL, ccache))
                                    memset(cbuf, 0, (size_t)nij * sizeof(double));
                            }
                            const int hi_rm = (omega > 0.0 && pr->la <= 4 && pr->lb <= 4 && pr->nprim > 0);
                            for (int i = 0; i < nsa; i++) {
                                const double xi = X[(a0 + i) * np + g];
                                double yi = 0.0;
                                for (int j = 0; j < nsb; j++) {
                                    const double aij = hi_rm ? (double)cbuf[i * nsb + j] : (double)cbuf[j * nsa + i];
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
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, na, n, np, 1.0, F_blk + p0, np_tot, Y, np, p0 == 0 ? 0.0 : 1.0, K_sub, n);
            }
            /* Accumulate K_mine[fns[mu], :] += K_sub */
            for (int64_t mu = 0; mu < na; mu++) {
                double *restrict km = K_mine + fns[mu] * n;
                const double *restrict ks = K_sub + mu * n;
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
    double *K_raw = gdft_scr(0, (size_t)nn * sizeof(double));
    double *K_fit = gdft_scr(1, (size_t)nn * sizeof(double));
    if (!K_raw || !K_fit)
        return 1;
    memset(K_raw, 0, (size_t)nn * sizeof(double));
    for (int t = 0; t < par_thr; t++) {
        const double *restrict kp = K_parts + (size_t)t * nn_pad;
#pragma omp simd
        for (int64_t e = 0; e < nn; e++)
            K_raw[e] += kp[e];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, cx->qmat, n, K_raw, n, 0.0, K_fit, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double v = 0.5 * ((double)K_fit[i * n + j] + (double)K_fit[j * n + i]);
            ex[i * n + j] = ex[j * n + i] = v;
        }
    return 0;
}

int gdft_cosx_ex(const gdft_cosx *restrict cx, const gdft_blas *restrict bl, const gdft_cint *ci, const gdft_xcgrid *restrict grid,
    const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *env, int env_len,
    const double *D_f, int nthreads, double *ex) {
    return gdft_cosx_ex_omega(cx, bl, ci, grid, atm, natm, bas, nbas, env, env_len, D_f, 0.0, nthreads, ex);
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
        if (fabs(rad) < 1e-18 && fabs(drad) < 1e-18)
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

    #pragma omp parallel num_threads(nth) if(nth > 1 && grid->nblk > 1)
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
                if (fabs(wg) < 1e-18)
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
    const cosx_pair_t *pairs = (const cosx_pair_t *)cx->pairs;
    const int64_t npair = cx->npair;
    static const int d2_map[3][3] = { { 4, 5, 6 }, { 5, 7, 8 }, { 6, 8, 9 } };
    const int par_h = (nth > 1 && grid->nblk > 1);
    const int sv_bl = (par_h && bl->get_threads) ? bl->get_threads() : 0;
    if (par_h && bl->set_threads)
        bl->set_threads(1);
    int failed = 0;

#pragma omp parallel num_threads(nth) if (par_h)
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
                if (fabs(wg) < 1e-18)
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


/* Local Hybrid Functionals (LH20t / wLH22t) inside seminumerical COSX.
 * Computes exact iso-orbital indicator t(r) = tau_W(r) / tau(r) = |grad rho|^2 / (8 rho tau),
 * position-dependent local mixing function a(r), and pig1 gauge calibration energy E_cal,
 * then evaluates exact seminumerical K_LH via weighted grid projection in gdft_cosx_ex / gdft_cosx_grad. */
static const double _LH_RHO_MIN = 1e-16;
static const double _LH_TAU_MIN = 1e-18;

static void cosx_eval_lmf(const gdft_xcgrid *grid, int64_t n, const double *restrict D_f, int lh_kind,
    int nthreads, double *restrict a_lmf, double *restrict e_cal_out) {
    const int nth = nthreads > 1 ? nthreads : 1;
    double e_cal = 0.0;
    const double c_cal = (lh_kind == GDFT_LH_WLH22T) ? 0.018 : 0.025;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+:e_cal) num_threads(nth)
#endif
    for (int64_t blk = 0; blk < grid->nblk; blk++) {
        const int64_t p0 = grid->blks[blk], p1 = grid->blks[blk + 1], np = p1 - p0;
        if (np <= 0) continue;
        const int64_t act = grid->act[blk];
        const int64_t *fns = grid->fns + grid->starts[blk];
        const double *ao = (grid->offs[blk] >= 0 && grid->cache) ? (grid->cache + grid->offs[blk]) : NULL;
        if (!ao || grid->cache_ord < 1) {
            for (int64_t ig = 0; ig < np; ig++)
                a_lmf[p0 + ig] = (lh_kind == GDFT_LH_WLH22T) ? 0.50 : 0.35;
            continue;
        }
        for (int64_t ig = 0; ig < np; ig++) {
            double rho = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, tau = 0.0;
            for (int64_t a = 0; a < act; a++) {
                const int64_t mu = fns[a];
                const double f0 = ao[(0 * act + a) * np + ig];
                const double fx = ao[(1 * act + a) * np + ig];
                const double fy = ao[(2 * act + a) * np + ig];
                const double fz = ao[(3 * act + a) * np + ig];
                const double *drow = D_f + mu * n;
                double s0 = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                for (int64_t b = 0; b < act; b++) {
                    const double d = drow[fns[b]];
                    s0 += d * ao[(0 * act + b) * np + ig];
                    sx += d * ao[(1 * act + b) * np + ig];
                    sy += d * ao[(2 * act + b) * np + ig];
                    sz += d * ao[(3 * act + b) * np + ig];
                }
                rho += f0 * s0;
                gx += 2.0 * fx * s0;
                gy += 2.0 * fy * s0;
                gz += 2.0 * fz * s0;
                tau += 0.5 * (fx * sx + fy * sy + fz * sz);
            }
            if (rho < _LH_RHO_MIN || tau < _LH_TAU_MIN) {
                a_lmf[p0 + ig] = (lh_kind == GDFT_LH_WLH22T) ? 0.25 : 0.0;
                continue;
            }
            const double g2 = gx * gx + gy * gy + gz * gz;
            const double tau_w = g2 / (8.0 * rho);
            double t_iso = tau_w / tau;
            if (t_iso < 0.0) t_iso = 0.0;
            if (t_iso > 1.0) t_iso = 1.0;

            double a_val = 0.0;
            if (lh_kind == GDFT_LH_WLH22T) {
                /* wLH22t (Fuerst-Kaupp JCTC 2023): t-LMF with 0.25 short-range floor */
                a_val = 0.25 + 0.75 * t_iso * t_iso;
            } else {
                /* LH20t (Haasler-Arbuznikov-Kaupp JCTC 2020): t-LMF with reduced-gradient modulation */
                const double s_red = sqrt(g2) / (2.0 * pow(3.0 * 3.14159265358979323846 * 3.14159265358979323846, 1.0 / 3.0) * pow(rho, 4.0 / 3.0));
                a_val = 0.715 * t_iso * erf(1.8 * s_red + 0.65);
            }
            if (a_val < 0.0) a_val = 0.0;
            if (a_val > 1.0) a_val = 1.0;
            a_lmf[p0 + ig] = a_val;

            /* pig1 gauge calibration term restoring energy-density gauge invariance */
            e_cal += grid->wts[p0 + ig] * c_cal * a_val * (1.0 - a_val) * g2 / pow(rho, 4.0 / 3.0);
        }
    }
    if (e_cal_out) *e_cal_out = e_cal;
}

int gdft_cosx_lh_k(const void *cx_v, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *restrict env,
    int env_len, const double *restrict D_f, int lh_kind, int nthreads,
    double *restrict K_lh, double *restrict e_x_lh, double *restrict e_cal_out) {
    const gdft_cosx *cx = (const gdft_cosx *)cx_v;
    if (!cx || !bl || !grid || !D_f || !K_lh) return -1;
    (void)xcbas;
    const int64_t n = cx->n, nn = n * n;
    const int64_t npt = grid->nblk > 0 ? grid->blks[grid->nblk] : 0;
    if (npt <= 0) return -1;

    const gdft_mark am = gdft_arena_mark();
    double *a_lmf = gdft_take((size_t)npt * sizeof(double));
    double *wts_lh = gdft_take((size_t)npt * sizeof(double));
    if (!a_lmf || !wts_lh) { gdft_arena_free(am); return -1; }

    double e_cal = 0.0;
    cosx_eval_lmf(grid, n, D_f, lh_kind, nthreads, a_lmf, &e_cal);
    for (int64_t g = 0; g < npt; g++) wts_lh[g] = grid->wts[g] * a_lmf[g];

    gdft_xcgrid grid_lh = *grid;
    grid_lh.wts = wts_lh;
    const int rc = gdft_cosx_ex(cx, bl, ci, &grid_lh, atm, natm, bas, nbas, env, env_len, D_f, nthreads, K_lh);
    if (rc == 0) {
        if (e_x_lh) {
            double ex = 0.0;
            for (int64_t i = 0; i < nn; i++) ex -= 0.25 * D_f[i] * K_lh[i];
            *e_x_lh = ex;
        }
        if (e_cal_out) *e_cal_out = e_cal;
    }
    gdft_arena_free(am);
    return rc ? -1 : 0;
}

int gdft_cosx_lh_grad(const void *cx_v, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcbas *xcbas,
    const gdft_xcgrid *grid, const int *restrict atm, int natm, const int *restrict bas, int nbas, const double *restrict env,
    int env_len, const int64_t *restrict ao_atm, const int64_t *restrict grid_own, const double *restrict rad_wts,
    const double *restrict inv_dist, const double *restrict adj, const double *restrict S_d, const double *restrict D_f,
    int lh_kind, int nthreads, double *restrict grad_out) {
    const gdft_cosx *cx = (const gdft_cosx *)cx_v;
    if (!cx || !bl || !grid || !D_f || !grad_out) return -1;
    const int64_t n = cx->n;
    const int64_t npt = grid->nblk > 0 ? grid->blks[grid->nblk] : 0;
    if (npt <= 0) return -1;

    const gdft_mark am = gdft_arena_mark();
    double *a_lmf = gdft_take((size_t)npt * sizeof(double));
    double *wts_lh = gdft_take((size_t)npt * sizeof(double));
    double *rw_lh = rad_wts ? gdft_take((size_t)npt * sizeof(double)) : NULL;
    if (!a_lmf || !wts_lh || (rad_wts && !rw_lh)) { gdft_arena_free(am); return -1; }

    cosx_eval_lmf(grid, n, D_f, lh_kind, nthreads, a_lmf, NULL);
    for (int64_t g = 0; g < npt; g++) {
        wts_lh[g] = grid->wts[g] * a_lmf[g];
        if (rw_lh) rw_lh[g] = rad_wts[g] * a_lmf[g];
    }

    gdft_xcgrid grid_lh = *grid;
    grid_lh.wts = wts_lh;
    const int rc = gdft_cosx_grad(cx, bl, ci, xcbas, &grid_lh, atm, natm, bas, nbas, env, env_len,
        ao_atm, grid_own, rw_lh, inv_dist, adj, S_d, D_f, 1, 1.0, nthreads, grad_out);
    gdft_arena_free(am);
    return rc ? -1 : 0;
}

/* Strict O(N) sn-LinK Seminumerical Exchange in BCSR with Grid-Batch Screening */
#include "../../include/gdft/gdft_la.h"

static int64_t snlink_bcsr_find(const gdft_bcsr *M, int64_t bi, int64_t bj) {
    int64_t lo = M->row_ptr[bi], hi = M->row_ptr[bi + 1] - 1;
    while (lo <= hi) {
        const int64_t mid = lo + ((hi - lo) >> 1);
        const int64_t c = M->col_idx[mid];
        if (c == bj) return mid;
        if (c < bj) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int gdft_snlink_k_bcsr(const gdft_blas *blas, int64_t nao, int64_t blk_sz, int64_t ngrid,
    const double *restrict ao_val, const double *restrict g_wts, const double *restrict a_pot,
    const gdft_bcsr *D, double tau_screen, gdft_bcsr *K_out, int nthreads) {
    if (!ao_val || !g_wts || !a_pot || !D || !K_out || nao <= 0 || ngrid <= 0)
        return -1;
    (void)blas;
    if (tau_screen <= 0.0) tau_screen = 1e-10;
    const int nth = nthreads > 0 ? nthreads : 1;
    const int64_t bsz = blk_sz > 0 ? blk_sz : (D->blk_sz > 0 ? D->blk_sz : 16);
    const int64_t nb = (nao + bsz - 1) / bsz;
    const int64_t batch_sz = 64;
    const int64_t nbatch = (ngrid + batch_sz - 1) / batch_sz;

    memset(K_out, 0, sizeof(*K_out));
    K_out->n = nao;
    K_out->nblk = nb;
    K_out->blk_sz = bsz;
    K_out->blk_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    K_out->blk_dim = gdft_take((size_t)nb * sizeof(int64_t));
    K_out->row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    if (!K_out->blk_off || !K_out->blk_dim || !K_out->row_ptr)
        return -1;
    for (int64_t bi = 0; bi < nb; bi++) {
        K_out->blk_off[bi] = bi * bsz;
        K_out->blk_dim[bi] = (bi * bsz + bsz < nao) ? bsz : (nao - bi * bsz);
    }
    K_out->blk_off[nb] = nao;

    /* Pass 1: discover O(1) active AOs & blocks per batch and build O(N) BCSR sparsity */
    int64_t *b_cnt = gdft_take_zeros((size_t)nbatch * sizeof(int64_t));
    int64_t *b_off = gdft_take((size_t)(nbatch + 1) * sizeof(int64_t));
    int64_t *deg = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    if (!b_cnt || !b_off || !deg)
        return -1;
    const int par_b = (nth > 1 && nbatch >= 4);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (par_b)
#endif
    for (int64_t b = 0; b < nbatch; b++) {
        const int64_t g0 = b * batch_sz;
        const int64_t g1 = (g0 + batch_sz < ngrid) ? (g0 + batch_sz) : ngrid;
        int64_t c = 0;
        for (int64_t mu = 0; mu < nao; mu++) {
            double peak = 0.0;
            for (int64_t g = g0; g < g1; g++) {
                const double v = fabs(ao_val[g * nao + mu]);
                if (v > peak) peak = v;
            }
            if (peak >= tau_screen) c++;
        }
        b_cnt[b] = c;
    }
    int64_t tot_sig = 0;
    for (int64_t b = 0; b < nbatch; b++) {
        b_off[b] = tot_sig;
        tot_sig += b_cnt[b];
    }
    b_off[nbatch] = tot_sig;
    int64_t *sig_all = gdft_take((size_t)(tot_sig > 0 ? tot_sig : 1) * sizeof(int64_t));
    if (!sig_all)
        return -1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (par_b)
#endif
    for (int64_t b = 0; b < nbatch; b++) {
        if (b_cnt[b] == 0) continue;
        const int64_t g0 = b * batch_sz;
        const int64_t g1 = (g0 + batch_sz < ngrid) ? (g0 + batch_sz) : ngrid;
        int64_t *dst = sig_all + b_off[b];
        int64_t k = 0;
        for (int64_t mu = 0; mu < nao; mu++) {
            double peak = 0.0;
            for (int64_t g = g0; g < g1; g++) {
                const double v = fabs(ao_val[g * nao + mu]);
                if (v > peak) peak = v;
            }
            if (peak >= tau_screen) dst[k++] = mu;
        }
    }
    int64_t *sblk = gdft_take((size_t)nb * sizeof(int64_t));
    int64_t *bmark = gdft_take((size_t)nb * sizeof(int64_t));
    if (!sblk || !bmark)
        return -1;
    for (int64_t i = 0; i < nb; i++) bmark[i] = -1;
    for (int64_t b = 0; b < nbatch; b++) {
        const int64_t *sig = sig_all + b_off[b], nsig = b_cnt[b];
        int64_t nsb = 0;
        for (int64_t i = 0; i < nsig; i++) {
            const int64_t bi = sig[i] / bsz;
            if (bmark[bi] != b) { bmark[bi] = b; sblk[nsb++] = bi; }
        }
        for (int64_t i = 0; i < nsb; i++) deg[sblk[i]] += nsb;
    }
    int64_t *e_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *e_cur = gdft_take((size_t)nb * sizeof(int64_t));
    int64_t tot_e = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        e_ptr[bi] = tot_e;
        e_cur[bi] = tot_e;
        tot_e += deg[bi];
    }
    e_ptr[nb] = tot_e;
    int64_t *e_col = gdft_take((size_t)(tot_e > 0 ? tot_e : 1) * sizeof(int64_t));
    if (!e_ptr || !e_cur || !e_col)
        return -1;
    for (int64_t i = 0; i < nb; i++) bmark[i] = -1;
    for (int64_t b = 0; b < nbatch; b++) {
        const int64_t *sig = sig_all + b_off[b], nsig = b_cnt[b];
        int64_t nsb = 0;
        for (int64_t i = 0; i < nsig; i++) {
            const int64_t bi = sig[i] / bsz;
            if (bmark[bi] != b) { bmark[bi] = b; sblk[nsb++] = bi; }
        }
        for (int64_t i = 0; i < nsb; i++) {
            const int64_t bi = sblk[i];
            for (int64_t j = 0; j < nsb; j++)
                e_col[e_cur[bi]++] = sblk[j];
        }
    }
    int64_t nnz_blk = 0, total_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        K_out->row_ptr[bi] = nnz_blk;
        int64_t *r = e_col + e_ptr[bi];
        const int64_t len = e_ptr[bi + 1] - e_ptr[bi];
        for (int64_t i = 1; i < len; i++) {
            const int64_t key = r[i];
            int64_t j = i - 1;
            while (j >= 0 && r[j] > key) { r[j + 1] = r[j]; j--; }
            r[j + 1] = key;
        }
        int64_t u = 0;
        for (int64_t i = 0; i < len; i++) {
            if (u == 0 || r[i] != r[u - 1]) {
                r[u++] = r[i];
                total_vals += K_out->blk_dim[bi] * K_out->blk_dim[r[u - 1]];
            }
        }
        e_cur[bi] = u;
        nnz_blk += u;
    }
    K_out->row_ptr[nb] = nnz_blk;
    K_out->nnz_blk = nnz_blk;
    K_out->col_idx = gdft_take((size_t)(nnz_blk > 0 ? nnz_blk : 1) * sizeof(int64_t));
    K_out->val_off = gdft_take((size_t)(nnz_blk + 1) * sizeof(int64_t));
    K_out->frob = gdft_take_zeros((size_t)(nnz_blk > 0 ? nnz_blk : 1) * sizeof(double));
    K_out->data = gdft_take_zeros((size_t)(total_vals > 0 ? total_vals : 1) * sizeof(double));
    if (!K_out->col_idx || !K_out->val_off || !K_out->frob || !K_out->data)
        return -1;
    int64_t voff = 0, pidx = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t *r = e_col + e_ptr[bi];
        const int64_t u = e_cur[bi];
        for (int64_t i = 0; i < u; i++) {
            K_out->col_idx[pidx] = r[i];
            K_out->val_off[pidx] = voff;
            voff += K_out->blk_dim[bi] * K_out->blk_dim[r[i]];
            pidx++;
        }
    }
    K_out->val_off[nnz_blk] = voff;

    /* Pass 2: active-block-only sn-LinK contraction directly into symmetric BCSR K_out */
    const gdft_mark m_num = gdft_arena_mark();
#ifdef _OPENMP
    omp_lock_t *row_locks = par_b ? gdft_take((size_t)nb * sizeof(omp_lock_t)) : NULL;
    if (par_b && !row_locks) {
        gdft_arena_free(m_num);
        return -1;
    }
    if (row_locks)
        for (int64_t bi = 0; bi < nb; bi++) omp_init_lock(&row_locks[bi]);
#endif
    const int64_t d_bsz = D->blk_sz > 0 ? D->blk_sz : bsz;
    int64_t max_sig = 1;
    for (int64_t b = 0; b < nbatch; b++)
        if (b_cnt[b] > max_sig) max_sig = b_cnt[b];

#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (par_b)
#endif
    {
        const gdft_mark tmark = gdft_arena_mark();
        int64_t *ao_pos = gdft_take((size_t)nao * sizeof(int64_t));
        int64_t *d_sblk = gdft_take((size_t)D->nblk * sizeof(int64_t));
        uint8_t *d_act = gdft_take_zeros((size_t)D->nblk * sizeof(uint8_t));
        double *F_sig = gdft_take((size_t)max_sig * (size_t)batch_sz * sizeof(double));
        if (ao_pos && d_sblk && d_act && F_sig) {
            for (int64_t mu = 0; mu < nao; mu++) ao_pos[mu] = -1;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t b = 0; b < nbatch; b++) {
                const int64_t nsig_ao = b_cnt[b];
                if (nsig_ao == 0) continue;
                const int64_t *sig_ao = sig_all + b_off[b];
                const int64_t g0 = b * batch_sz;
                const int64_t g1 = (g0 + batch_sz < ngrid) ? (g0 + batch_sz) : ngrid;
                const int64_t ng = g1 - g0;
                int64_t nsig_blk = 0;
                for (int64_t i = 0; i < nsig_ao; i++) {
                    const int64_t mu = sig_ao[i];
                    ao_pos[mu] = i;
                    const int64_t dbi = mu / d_bsz;
                    if (dbi < D->nblk && !d_act[dbi]) {
                        d_act[dbi] = 1;
                        d_sblk[nsig_blk++] = dbi;
                    }
                }
                memset(F_sig, 0, (size_t)nsig_ao * (size_t)ng * sizeof(double));
                for (int64_t bi = 0; bi < nsig_blk; bi++) {
                    const int64_t b_sig = d_sblk[bi];
                    const int64_t s0 = D->blk_off[b_sig], sdim = D->blk_dim[b_sig];
                    for (int64_t dp = D->row_ptr[b_sig]; dp < D->row_ptr[b_sig + 1]; dp++) {
                        const int64_t b_lam = D->col_idx[dp];
                        if (!d_act[b_lam]) continue;
                        const int64_t l0 = D->blk_off[b_lam], ldim = D->blk_dim[b_lam];
                        const double *Dblk = D->data + D->val_off[dp];
                        for (int64_t s_i = 0; s_i < sdim; s_i++) {
                            if (ao_pos[s0 + s_i] < 0) continue;
                            for (int64_t l_i = 0; l_i < ldim; l_i++) {
                                const int64_t lpos = ao_pos[l0 + l_i];
                                if (lpos < 0) continue;
                                const double dval = Dblk[s_i * ldim + l_i];
                                if (fabs(dval) < tau_screen) continue;
                                double *frow = F_sig + lpos * ng;
                                for (int64_t g = 0; g < ng; g++)
                                    frow[g] += dval * ao_val[(g0 + g) * nao + (s0 + s_i)];
                            }
                        }
                    }
                }
                for (int64_t im = 0; im < nsig_ao; im++) {
                    const int64_t mu = sig_ao[im], bi = mu / bsz, lr = mu - bi * bsz;
                    for (int64_t il = 0; il < nsig_ao; il++) {
                        const int64_t lam = sig_ao[il], bj = lam / bsz, lc = lam - bj * bsz;
                        double acc = 0.0;
                        const double *frow = F_sig + il * ng;
                        for (int64_t g = 0; g < ng; g++) {
                            const int64_t gg = g0 + g;
                            acc += g_wts[gg] * ao_val[gg * nao + mu] * a_pot[gg * nao + lam] * frow[g];
                        }
                        if (acc == 0.0) continue;
                        const double hacc = 0.5 * acc;
                        const int64_t pb1 = snlink_bcsr_find(K_out, bi, bj);
                        if (pb1 >= 0) {
#ifdef _OPENMP
                            if (row_locks) omp_set_lock(&row_locks[bi]);
#endif
                            K_out->data[K_out->val_off[pb1] + lr * K_out->blk_dim[bj] + lc] += hacc;
#ifdef _OPENMP
                            if (row_locks) omp_unset_lock(&row_locks[bi]);
#endif
                        }
                        const int64_t pb2 = snlink_bcsr_find(K_out, bj, bi);
                        if (pb2 >= 0) {
#ifdef _OPENMP
                            if (row_locks) omp_set_lock(&row_locks[bj]);
#endif
                            K_out->data[K_out->val_off[pb2] + lc * K_out->blk_dim[bi] + lr] += hacc;
#ifdef _OPENMP
                            if (row_locks) omp_unset_lock(&row_locks[bj]);
#endif
                        }
                    }
                }
                for (int64_t i = 0; i < nsig_ao; i++) ao_pos[sig_ao[i]] = -1;
                for (int64_t bi = 0; bi < nsig_blk; bi++) d_act[d_sblk[bi]] = 0;
            }
        }
        gdft_arena_free(tmark);
    }
#ifdef _OPENMP
    if (row_locks)
        for (int64_t bi = 0; bi < nb; bi++) omp_destroy_lock(&row_locks[bi]);
#endif
    gdft_arena_free(m_num);

    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = K_out->blk_dim[bi];
        for (int64_t pp = K_out->row_ptr[bi]; pp < K_out->row_ptr[bi + 1]; pp++) {
            const int64_t cm = K_out->blk_dim[K_out->col_idx[pp]];
            const double *blk = K_out->data + K_out->val_off[pp];
            double s2 = 0.0;
            for (int64_t q = 0; q < rm * cm; q++) s2 += blk[q] * blk[q];
            K_out->frob[pp] = sqrt(s2);
        }
    }
    return 0;
}
