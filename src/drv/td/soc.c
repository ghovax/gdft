/* Singlet-triplet Spin-Orbit Coupling (SOC) matrix elements for TDA, RPA/TDDFT, and ADC(2). */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_blas.h"
#include "gdft/gdft_excited.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _SOC_HA2CM = 219474.63136320;
static const double _SOC_INV_SQRT2 = 0.70710678118654752440;

static void _soc_ao2mo(const gdft_blas *bl, int64_t n, int64_t m1, int64_t m2,
    const double *c1, const double *c2, const double *ao, double *tmp, double *mo) {
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m2, n, 1.0, ao, n, c2, m2, 0.0, tmp, m2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m1, m2, n, 1.0, c1, m1, tmp, m2, 0.0, mo, m2);
}

/* Convert Cartesian pure-imaginary spin-orbit vector V = i * (vx, vy, vz) into spherical m_s = (-1, 0, +1):
 *   m_s = -1: +(1/sqrt(2)) * (V_x + i V_y) = (-vy + i vx) / sqrt(2)
 *   m_s =  0: V_z                          = (0   + i vz)
 *   m_s = +1: -(1/sqrt(2)) * (V_x - i V_y) = (-vy - i vx) / sqrt(2)
 */
static inline void _soc_cart_sph(double vx, double vy, double vz, double *re3, double *im3, double *rms_cm) {
    re3[0] = -_SOC_INV_SQRT2 * vy;
    im3[0] = _SOC_INV_SQRT2 * vx;
    re3[1] = 0.0;
    im3[1] = vz;
    re3[2] = -_SOC_INV_SQRT2 * vy;
    im3[2] = -_SOC_INV_SQRT2 * vx;
    *rms_cm = sqrt(vx * vx + vy * vy + vz * vz) * _SOC_HA2CM;
}

int gdft_soc_st(const void *blas, int64_t n, int64_t nocc, int64_t nvirt,
    int64_t n_sing, int64_t n_trip, int include_s0, int nthreads,
    const double *c_occ, const double *c_virt, const double *h_so_xyz,
    const double *x_sing, const double *y_sing,
    const double *x_trip, const double *y_trip,
    double *soc_re, double *soc_im, double *soc_rms_cm) {
    GDFT_SPAN_STAGE(sp, "excited", "soc_st");
    if (!blas || !c_occ || !c_virt || !h_so_xyz || !x_trip || !soc_re || !soc_im || !soc_rms_cm)
        return -1;
    if (n <= 0 || nocc <= 0 || nvirt <= 0 || n_trip <= 0 || n_sing < 0)
        return -1;
    if (n_sing > 0 && !x_sing)
        return -1;

    const gdft_blas *bl = (const gdft_blas *)blas;
    const int64_t o = nocc, v = nvirt, dim = o * v, nn = n * n;
    const int64_t n_rows = n_sing + (include_s0 ? 1 : 0);
    if (n_rows <= 0)
        return -1;

    const gdft_mark am = gdft_arena_mark();
    double *w_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *w_ov = gdft_take((size_t)(3 * dim) * sizeof(double));
    double *w_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
    const int64_t max_m = o > v ? o : v;
    double *tmp = gdft_take((size_t)(n * max_m) * sizeof(double));
    double *scr_ov = gdft_take((size_t)dim * sizeof(double));
    if (!w_oo || !w_ov || !w_vv || !tmp || !scr_ov) {
        gdft_arena_free(am);
        return -1;
    }

    for (int c = 0; c < 3; c++) {
        const double *ao_c = h_so_xyz + c * nn;
        _soc_ao2mo(bl, n, o, o, c_occ, c_occ, ao_c, tmp, w_oo + c * o * o);
        _soc_ao2mo(bl, n, o, v, c_occ, c_virt, ao_c, tmp, w_ov + c * dim);
        _soc_ao2mo(bl, n, v, v, c_virt, c_virt, ao_c, tmp, w_vv + c * v * v);
    }

    int64_t row_off = 0;
    if (include_s0) {
        /* <S_0 | H_SO | T_J>: V_c = (1 / sqrt(2)) * sum_{ia} (X^T_{ia} - Y^T_{ia}) * W_{c, ia} */
        for (int64_t j = 0; j < n_trip; j++) {
            const double *xt = x_trip + j * dim;
            const double *yt = y_trip ? (y_trip + j * dim) : NULL;
            double vc[3] = { 0.0, 0.0, 0.0 };
            for (int c = 0; c < 3; c++) {
                const double *wc = w_ov + c * dim;
                double dot = 0.0;
                if (yt) {
                    for (int64_t e = 0; e < dim; e++)
                        dot += (xt[e] - yt[e]) * wc[e];
                } else {
                    for (int64_t e = 0; e < dim; e++)
                        dot += xt[e] * wc[e];
                }
                vc[c] = _SOC_INV_SQRT2 * dot;
            }
            const int64_t idx = j;
            _soc_cart_sph(vc[0], vc[1], vc[2], soc_re + 3 * idx, soc_im + 3 * idx, soc_rms_cm + idx);
        }
        row_off = 1;
    }

    /* <S_I | H_SO | T_J>: V_c = 0.5 * [sum_{iab} (X^S_{ia} X^T_{ib} - Y^S_{ia} Y^T_{ib}) W_{c, ab}
     *                                - sum_{ija} (X^S_{ia} X^T_{ja} - Y^S_{ia} Y^T_{ja}) W_{c, ji}] */
    (void)nthreads;
    for (int64_t i = 0; i < n_sing; i++) {
        const double *xs = x_sing + i * dim;
        const double *ys = y_sing ? (y_sing + i * dim) : NULL;
        for (int64_t j = 0; j < n_trip; j++) {
            const double *xt = x_trip + j * dim;
            const double *yt = y_trip ? (y_trip + j * dim) : NULL;
            double vc[3] = { 0.0, 0.0, 0.0 };
            for (int c = 0; c < 3; c++) {
                const double *wo = w_oo + c * o * o;
                const double *wv = w_vv + c * v * v;
                /* scr_ov = X^T * W_vv^T - W_oo^T * X^T (since W_{ab} * X^T_{ib} = (X^T * W_vv^T)_{ia},
                 * and -W_{ji} * X^T_{ja} = -(W_oo^T * X^T)_{ia}). */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0, xt, v, wv, v, 0.0, scr_ov, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, -1.0, wo, o, xt, v, 1.0, scr_ov, v);
                double dot = 0.0;
                for (int64_t e = 0; e < dim; e++)
                    dot += xs[e] * scr_ov[e];
                if (ys && yt) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0, yt, v, wv, v, 0.0, scr_ov, v);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, -1.0, wo, o, yt, v, 1.0, scr_ov, v);
                    for (int64_t e = 0; e < dim; e++)
                        dot -= ys[e] * scr_ov[e];
                }
                vc[c] = 0.5 * dot;
            }
            const int64_t idx = (row_off + i) * n_trip + j;
            _soc_cart_sph(vc[0], vc[1], vc[2], soc_re + 3 * idx, soc_im + 3 * idx, soc_rms_cm + idx);
        }
    }

    gdft_arena_free(am);
    return 0;
}
