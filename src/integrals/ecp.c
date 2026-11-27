#include <math.h>
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_arena.h"
#include "../../include/gdft/gdft_trc.h"

/* Shared declarations of the scalar ECP quadrature kernels: harmonics, radial channels, sparse-to-dense grid
 * layout, and the center matrix, gradient, and Hessian contractions. */

/* c (m, n) = beta c + op(a) op(b), row-major */
static inline void gdft_ecp_gemm(const gdft_blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
                                 const float *a, int64_t lda, const float *b, int64_t ldb, float beta, float *c,
                                 int64_t ldc) {
    blas->sgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0f, a, lda, b, ldb,
                beta, c, ldc);
}

/* Semantics of every kernel below (n = basis functions, G = angular points per radial shell, S = active radial
 * shells, C = projected channels):
 *   values[order][i][point]      basis functions and their derivatives on the flattened (shell, angular) grid
 *   product center + radii[shell] * directions[point]     the grid itself
 *   weighted_harmonics[channel][point] = angular_weights * Y_lm
 */

/* output (count, 2 l + 1) real spherical harmonics of unit directions. */
void gdft_ecp_harm(int64_t ang_mom, const float *dirs, int64_t count, const float *ang_wt,
                        float *output, int64_t nthreads);

/* output (shell_count * angular_count, 3) quadrature points of every active radial shell. */
void gdft_ecp_pts(const float *ctr, const float *radii, const float *dirs, int64_t nsh,
                     int64_t nang, float *output, int64_t nthreads);

/* Compact the radial shells whose local or projected strength exceeds the screening threshold; returns the count. */
int64_t gdft_ecp_act(const float *radii, const float *rad_wt, int64_t npts,
                               const float *local, const float *proj, int64_t nch, float screen,
                               float *sh_radii, float *sh_wts, float *loc_str, int8_t *act,
                               float *str, int64_t nthreads);

/* local (points,) and projected (channels, points): radial ECP channels on the quadrature grid. */
void gdft_ecp_radial(const int64_t *ang, const int64_t *powers, const float *expn, const float *coeff,
                     int64_t term_count, const float *radii, int64_t npts, int64_t local_ang,
                     const int64_t *chans, int64_t nch, float *local, float *proj, int64_t nthreads);

/* output[order][index[row]][point] = values[order][row][point]; rows not listed stay zero. */
void gdft_ecp_scatter(const float *vals, const int64_t *idxs, int64_t order_count, int64_t sel, int64_t n,
                      int64_t pts, float *output, int64_t nthreads);

/* matrix (n, n) += the quadrature ECP matrix of one center. */
void gdft_ecp_cmat(const gdft_blas *blas, const float *vals, const float *ang_wt,
                            const float *loc_str, const int8_t *act, const float *rad_wt,
                            const float *str, const float *ylm, const int64_t *harm_off,
                            int64_t harm_ld, int64_t nsh, int64_t nang,
                            int64_t nch, int64_t n, float *mat, int64_t nthreads);

/* matrix (n, n) = its symmetric part. */
void gdft_ecp_sym(float *mat, int64_t n, int64_t nthreads);

/* rows (n, 3) -= the bra derivative rows of one center; density (n, n) and weighted harmonics as above. */
void gdft_ecp_cgrad(const gdft_blas *blas, const float *vals, const float *ang_wt,
                              const float *loc_str, const int8_t *act, const float *rad_wt,
                              const float *str, const float *ylm, const int64_t *harm_off,
                              int64_t harm_ld, const float *dens, int64_t nsh,
                              int64_t nang, int64_t nch, int64_t n, float *rows, int64_t nthreads);

/* bra_i0 (3, n, n), bra_ket (3, 3, n, n), bra_bra (n, 9) of one center, with second derivatives. */
void gdft_ecp_chess(const gdft_blas *blas, const float *vals, const float *ang_wt,
                             const float *loc_str, const int8_t *act, const float *rad_wt,
                             const float *str, const float *ylm, const int64_t *harm_off,
                             int64_t harm_ld, const float *dens, int64_t nsh,
                             int64_t nang, int64_t nch, int64_t n, float *bra_i0,
                             float *bra_ket, float *bra_bra, int64_t nthreads);

/* gradient (atoms, 3) += the atom rows of one center, with the center force from translational invariance. */
void gdft_ecp_agrad(const float *rows, const int64_t *ao_atm, int64_t n, int64_t natom,
                            int64_t ctr_atom, float *grad, int64_t nthreads);

/* hessian (atoms, atoms, 3, 3) and derivatives (atoms, 3, n, n) += one center's explicit Hessian and AO derivatives. */
void gdft_ecp_hprep(const gdft_blas *blas, const float *bra_i0, const float *bra_ket, const float *bra_bra,
                             const float *dens, const int64_t *ao_atm, int64_t n, int64_t natom,
                             int64_t ctr_atom, float *hess, float *derivs, int64_t nthreads);

/* Quadrature ECP gradient of one center: bra derivative rows and their atom compression. */

/* rows (n, 3) -= 2 sum_g d[axis][i][g] * (density D / d orbitals)[g][i] for the local and projected terms. */
void gdft_ecp_cgrad(const gdft_blas *blas, const float *vals, const float *ang_wt,
                              const float *loc_str, const int8_t *act, const float *rad_wt,
                              const float *str, const float *ylm, const int64_t *harm_off,
                              int64_t harm_ld, const float *dens, int64_t nsh,
                              int64_t nang, int64_t nch, int64_t n, float *rows, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("nsh", nsh);
    (void)nthreads;
    const int64_t pts = nsh * nang, widths = harm_off[nch];
    float *ctr = fscr(0, nang * n), *proj = fscr(1, n * widths);
    float *wtd = fscr(2, n * widths), *deriv = fscr(3, n * widths);
    for (int64_t sh = 0; sh < nsh; sh++) {
        const int64_t base = sh * nang;
        const float *orbs = vals + base;
        /* contracted (angular_count, n) = orbitals^T density */
        gdft_ecp_gemm(blas, 1, 0, nang, n, n, orbs, pts, dens, n, 0.0f, ctr, n);
        const float scl = loc_str[sh] * rad_wt[sh];
        if (act[sh])
            for (int64_t i = 0; i < n; i++)
                for (int64_t g = 0; g < nang; g++) {
                    const float wtd_dens_fn = scl * ang_wt[g] * ctr[g * n + i];
                    for (int64_t axis = 0; axis < 3; axis++)
                        rows[3 * i + axis] -=
                            2.0f * vals[((1 + axis) * n + i) * pts + base + g] * wtd_dens_fn;
                }
        for (int64_t ch = 0; ch < nch; ch++) {
            const float stren = str[sh * nch + ch] * rad_wt[sh];
            if (stren == 0.0f) continue;
            const int64_t wid = harm_off[ch + 1] - harm_off[ch];
            const float *harm = ylm + harm_off[ch];
            gdft_ecp_gemm(blas, 0, 0, n, wid, nang, orbs, pts, harm, harm_ld, 0.0f,
                          proj, wid);
            gdft_ecp_gemm(blas, 0, 0, n, wid, n, dens, n, proj, wid, 0.0f, wtd, wid);
            for (int64_t i = 0; i < n * wid; i++) wtd[i] *= stren;
            for (int64_t axis = 0; axis < 3; axis++) {
                const float *h0 = vals + (1 + axis) * n * pts + base;
                gdft_ecp_gemm(blas, 0, 0, n, wid, nang, h0, pts, harm, harm_ld, 0.0f,
                              deriv, wid);
                for (int64_t i = 0; i < n; i++) {
                    float tot = 0.0f;
                    for (int64_t m = 0; m < wid; m++) tot += deriv[i * wid + m] * wtd[i * wid + m];
                    rows[3 * i + axis] -= 2.0f * tot;
                }
            }
        }
    }
}

/* gradient (atoms, 3) += the rows of the functions off the center, with the center force from translational
 * invariance. */
void gdft_ecp_agrad(const float *rows, const int64_t *ao_atm, int64_t n, int64_t natom,
                            int64_t ctr_atom, float *grad, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    (void)nthreads;
    float tot[3] = {0.0f, 0.0f, 0.0f};
    for (int64_t i = 0; i < n; i++) {
        if (ao_atm[i] == ctr_atom) continue;
        for (int64_t axis = 0; axis < 3; axis++) {
            grad[3 * ao_atm[i] + axis] += rows[3 * i + axis];
            tot[axis] += rows[3 * i + axis];
        }
    }
    for (int64_t axis = 0; axis < 3; axis++) grad[3 * ctr_atom + axis] -= tot[axis];
}

/* Real spherical harmonics of the ECP angular quadrature, without the Condon-Shortley phase. */


enum { MAX_HARM_L = 20 };

/* output (count, 2 l + 1) with m = -l, ..., +l, scaled by angular_weights when it is not NULL. */
void gdft_ecp_harm(int64_t l, const float *dirs, int64_t cnt, const float *ang_wt,
                        float *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    if (l < 0 || l > MAX_HARM_L) abort();
    float norms[MAX_HARM_L + 1];
    const int64_t cols = 2 * l + 1;
    if (l == 0) {
        const float val = 0.5f / sqrtf((float)M_PI);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t pt = 0; pt < cnt; pt++)
                out[pt] = ang_wt ? val * ang_wt[pt] : val;
}
        return;
    }
    const float pref = sqrtf((float)(2 * l + 1) / (4.0f * (float)M_PI));
    for (int64_t ord = 1; ord <= l; ord++) {
        /* (l - order)! / (l + order)! = 1 / ((l - order + 1) ... (l + order)) */
        float rat = (float)(2 * l + 1) / (2.0f * (float)M_PI);
        for (int64_t k = l - ord + 1; k <= l + ord; k++) rat /= (float)k;
        norms[ord] = sqrtf(rat);
    }
    norms[0] = pref;
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t pt = 0; pt < cnt; pt++) {
            float z = dirs[3 * pt + 2];
            if (z > 1.0f) z = 1.0f;
            if (z < -1.0f) z = -1.0f;
            const float xy = 1.0f - z * z;
            const float sine = sqrtf(xy > 0.0f ? xy : 0.0f);
            const float azimuth = atan2f(dirs[3 * pt + 1], dirs[3 * pt]);
            float tbl[MAX_HARM_L + 1][MAX_HARM_L + 1];
            tbl[0][0] = 1.0f;
            for (int64_t ord = 1; ord <= l; ord++) {
                const float diag = (float)(2 * ord - 1) * sine * tbl[ord - 1][ord - 1];
                tbl[ord][ord] = diag;
                tbl[ord][ord - 1] = (float)(2 * ord - 1) * z * tbl[ord - 1][ord - 1];
                for (int64_t degree = ord + 1; degree <= l; degree++)
                    tbl[degree][ord - 1] = ((float)(2 * degree - 1) * z * tbl[degree - 1][ord - 1] -
                                                (float)(degree + ord - 2) * tbl[degree - 2][ord - 1]) /
                                               (float)(degree - ord + 1);
            }
            float *row = out + pt * cols;
            const float wt = ang_wt ? ang_wt[pt] : 1.0f;
            row[l] = wt * norms[0] * tbl[l][0];
            for (int64_t ord = 1; ord <= l; ord++) {
                const float scl = wt * norms[ord] * tbl[l][ord];
                const float ang = (float)ord * azimuth;
                row[l + ord] = scl * cosf(ang);
                row[l - ord] = scl * sinf(ang);
            }
        }
}
}

/* Quadrature ECP second derivatives of one center and their assembly into atom Hessians and AO derivatives. */

enum { DERIV1 = 4, DERIV2 = 10 };
/* Second-derivative component of every symmetric (axis, axis) pair: xx, xy, xz, yy, yz, zz. */
static const int64_t SECOND_PAIRS[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};

/* bra_i0 (3, n, n), bra_ket (3, 3, n, n), bra_bra (n, 9) of one center; values holds 10 derivative components. */
void gdft_ecp_chess(const gdft_blas *blas, const float *vals, const float *ang_wt,
                             const float *loc_str, const int8_t *act, const float *rad_wt,
                             const float *str, const float *ylm, const int64_t *harm_off,
                             int64_t harm_ld, const float *dens, int64_t nsh,
                             int64_t nang, int64_t nch, int64_t n, float *bra_i0,
                             float *bra_ket, float *bra_bra, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("nsh", nsh);
    (void)nthreads;
    (void)DERIV1;
    const int64_t pts = nsh * nang, widths = harm_off[nch];
    memset(bra_i0, 0, (size_t)(3 * n * n) * sizeof(float));
    memset(bra_ket, 0, (size_t)(9 * n * n) * sizeof(float));
    memset(bra_bra, 0, (size_t)(9 * n) * sizeof(float));
    float *ctr = fscr(0, nang * n), *wtd = fscr(1, n * nang);
    float *proj = fscr(2, n * widths), *wdp = fscr(3, n * widths);
    float *pj0 = fscr(4, 3 * n * widths), *pj1 = fscr(5, n * widths);
    float *deriv = fscr(6, 3 * n * widths);
    for (int64_t sh = 0; sh < nsh; sh++) {
        const int64_t base = sh * nang;
        const float *orbs = vals + base; /* (n, angular_count), leading dimension points */
        if (act[sh]) {
            const float stren = loc_str[sh] * rad_wt[sh];
            gdft_ecp_gemm(blas, 1, 0, nang, n, n, orbs, pts, dens, n, 0.0f, ctr, n);
            for (int64_t axis = 0; axis < 3; axis++) {
                for (int64_t i = 0; i < n; i++)
                    for (int64_t g = 0; g < nang; g++)
                        wtd[i * nang + g] =
                            stren * ang_wt[g] * vals[((1 + axis) * n + i) * pts + base + g];
                gdft_ecp_gemm(blas, 0, 1, n, n, nang, wtd, nang, orbs, pts, 1.0f,
                              bra_i0 + axis * n * n, n);
                for (int64_t h1 = 0; h1 < 3; h1++)
                    gdft_ecp_gemm(blas, 0, 1, n, n, nang, wtd, nang,
                                  vals + (1 + h1) * n * pts + base, pts, 1.0f,
                                  bra_ket + (axis * 3 + h1) * n * n, n);
            }
            for (int64_t axis = 0; axis < 3; axis++)
                for (int64_t h1 = 0; h1 < 3; h1++) {
                    const float *twice = vals + SECOND_PAIRS[axis][h1] * n * pts + base;
                    float *rows = bra_bra + (axis * 3 + h1);
                    for (int64_t i = 0; i < n; i++) {
                        float tot = 0.0f;
                        for (int64_t g = 0; g < nang; g++)
                            tot += twice[i * pts + g] * stren * ang_wt[g] * ctr[g * n + i];
                        rows[9 * i] += 2.0f * tot;
                    }
                }
        }
        for (int64_t ch = 0; ch < nch; ch++) {
            const float scl = str[sh * nch + ch] * rad_wt[sh];
            if (scl == 0.0f) continue;
            const int64_t wid = harm_off[ch + 1] - harm_off[ch];
            const float *harm = ylm + harm_off[ch];
            gdft_ecp_gemm(blas, 0, 0, n, wid, nang, orbs, pts, harm, harm_ld, 0.0f,
                          proj, wid);
            gdft_ecp_gemm(blas, 0, 0, n, wid, n, dens, n, proj, wid, 0.0f, wdp, wid);
            for (int64_t i = 0; i < n * wid; i++) wdp[i] *= scl;
            for (int64_t axis = 0; axis < 3; axis++)
                gdft_ecp_gemm(blas, 0, 0, n, wid, nang, vals + (1 + axis) * n * pts + base, pts,
                              harm, harm_ld, 0.0f, pj0 + axis * n * wid, wid);
            memcpy(deriv, pj0, (size_t)(3 * n * wid) * sizeof(float));
            for (int64_t idx = 0; idx < 3 * n * wid; idx++) pj0[idx] *= scl;
            for (int64_t axis = 0; axis < 3; axis++) {
                gdft_ecp_gemm(blas, 0, 1, n, n, wid, pj0 + axis * n * wid, wid, proj, wid,
                              1.0f, bra_i0 + axis * n * n, n);
                for (int64_t h1 = 0; h1 < 3; h1++)
                    gdft_ecp_gemm(blas, 0, 1, n, n, wid, pj0 + axis * n * wid, wid,
                                  deriv + h1 * n * wid, wid, 1.0f, bra_ket + (axis * 3 + h1) * n * n,
                                  n);
            }
            for (int64_t axis = 0; axis < 3; axis++)
                for (int64_t h1 = 0; h1 < 3; h1++) {
                    gdft_ecp_gemm(blas, 0, 0, n, wid, nang,
                                  vals + SECOND_PAIRS[axis][h1] * n * pts + base, pts, harm,
                                  harm_ld, 0.0f, pj1, wid);
                    float *rows = bra_bra + (axis * 3 + h1);
                    for (int64_t i = 0; i < n; i++) {
                        float tot = 0.0f;
                        for (int64_t m = 0; m < wid; m++)
                            tot += pj1[i * wid + m] * wdp[i * wid + m];
                        rows[9 * i] += 2.0f * tot;
                    }
                }
            (void)deriv;
        }
    }
}

/* hessian (atoms, atoms, 3, 3) and derivatives (atoms, 3, n, n) += one center's contribution. */
void gdft_ecp_hprep(const gdft_blas *blas, const float *bra_i0, const float *bra_ket, const float *bra_bra,
                             const float *dens, const int64_t *ao_atm, int64_t n, int64_t natom,
                             int64_t ctr_atom, float *hess, float *derivs, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("natom", natom);
    (void)blas;
    (void)nthreads;
    const gdft_mark mark = gdft_arena_mark();
    float *ctr_hess = gdft_take_zeros((size_t)(natom * natom) * 9 * sizeof(float));
    float *cbeg0 = gdft_take_zeros((size_t)(natom * 3 * n * n) * sizeof(float));
    for (int64_t i = 0; i < n; i++) {
        if (ao_atm[i] == ctr_atom) continue;
        const int64_t iat0 = ao_atm[i];
        /* bra_bra diagonal-atom rows: hessian[a][a][x][y] += bra_bra[i][x][y] */
        for (int64_t k = 0; k < 9; k++)
            ctr_hess[(iat0 * natom + iat0) * 9 + k] += bra_bra[9 * i + k];
        for (int64_t j = 0; j < n; j++) {
            if (ao_atm[j] == ctr_atom) continue;
            const int64_t iat1 = ao_atm[j];
            const float wt = 2.0f * dens[i * n + j];
            if (wt == 0.0f) continue;
            for (int64_t k = 0; k < 9; k++)
                ctr_hess[(iat0 * natom + iat1) * 9 + k] += wt * bra_ket[k * n * n + i * n + j];
        }
    }
    /* The center moves rigidly: row and column of the center from translational invariance. */
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t k = 0; k < 9; k++) {
            float tot = 0.0f;
            for (int64_t other = 0; other < natom; other++)
                tot += ctr_hess[(other * natom + atom) * 9 + k];
            ctr_hess[(ctr_atom * natom + atom) * 9 + k] = -tot;
        }
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t k = 0; k < 9; k++) {
            float tot = 0.0f;
            for (int64_t other = 0; other < natom; other++)
                tot += ctr_hess[(atom * natom + other) * 9 + k];
            ctr_hess[(atom * natom + ctr_atom) * 9 + k] = -tot;
        }
    for (int64_t atom = 0; atom < natom * natom * 9; atom++) hess[atom] += ctr_hess[atom];
    /* First derivatives: the bra rows of every off-center atom, made symmetric, then the center by invariance. */
    for (int64_t i = 0; i < n; i++)
        if (ao_atm[i] != ctr_atom)
            for (int64_t axis = 0; axis < 3; axis++)
                for (int64_t j = 0; j < n; j++)
                    cbeg0[((ao_atm[i] * 3 + axis) * n + i) * n + j] = -bra_i0[axis * n * n + i * n + j];
    for (int64_t atom = 0; atom < natom; atom++) {
        if (atom == ctr_atom) continue;
        for (int64_t axis = 0; axis < 3; axis++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i; j < n; j++) {
                    float *blk = cbeg0 + (atom * 3 + axis) * n * n;
                    const float val = blk[i * n + j] + blk[j * n + i];
                    blk[i * n + j] = val;
                    blk[j * n + i] = val;
                }
    }
    for (int64_t axis = 0; axis < 3; axis++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                float tot = 0.0f;
                for (int64_t atom = 0; atom < natom; atom++)
                    tot += cbeg0[((atom * 3 + axis) * n + i) * n + j];
                cbeg0[((ctr_atom * 3 + axis) * n + i) * n + j] = -tot;
            }
    for (int64_t idx = 0; idx < natom * 3 * n * n; idx++) derivs[idx] += cbeg0[idx];
    gdft_arena_free(mark);
}

/* Quadrature ECP matrix of one center. */

/* matrix (n, n) += sum over active radial shells of the local potential and the projected channels. */
void gdft_ecp_cmat(const gdft_blas *blas, const float *vals, const float *ang_wt,
                            const float *loc_str, const int8_t *act, const float *rad_wt,
                            const float *str, const float *ylm, const int64_t *harm_off,
                            int64_t harm_ld, int64_t nsh, int64_t nang,
                            int64_t nch, int64_t n, float *mat, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("nsh", nsh);
    (void)nthreads;
    const int64_t pts = nsh * nang;
    const int64_t widths = harm_off[nch];
    float *wtd = fscr(0, n * nang), *proj = fscr(1, n * widths);
    float *scl = fscr(2, n * widths);
    for (int64_t sh = 0; sh < nsh; sh++) {
        const int64_t base = sh * nang;
        const float *orbs = vals + base; /* (n, angular_count) with leading dimension points */
        if (act[sh]) {
            const float stren = loc_str[sh] * rad_wt[sh];
            for (int64_t i = 0; i < n; i++)
                for (int64_t g = 0; g < nang; g++)
                    wtd[i * nang + g] =
                        stren * ang_wt[g] * orbs[i * pts + g];
            gdft_ecp_gemm(blas, 0, 1, n, n, nang, wtd, nang, orbs, pts, 1.0f, mat, n);
        }
        for (int64_t ch = 0; ch < nch; ch++) {
            const float stren = str[sh * nch + ch] * rad_wt[sh];
            if (stren == 0.0f) continue;
            const int64_t wid = harm_off[ch + 1] - harm_off[ch];
            const float *harm = ylm + harm_off[ch];
            /* projection (n, width) = orbitals @ harmonics^T */
            gdft_ecp_gemm(blas, 0, 0, n, wid, nang, orbs, pts, harm, harm_ld, 0.0f,
                          proj, wid); /* fmt: skip */
            for (int64_t i = 0; i < n; i++)
                for (int64_t m = 0; m < wid; m++) scl[i * wid + m] = stren * proj[i * wid + m];
            gdft_ecp_gemm(blas, 0, 1, n, n, wid, scl, wid, proj, wid, 1.0f, mat, n);
        }
    }
}

/* matrix (n, n) = its symmetric part. */
void gdft_ecp_sym(float *mat, int64_t n, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i + 1; j < n; j++) {
                const float val = 0.5f * (mat[i * n + j] + mat[j * n + i]);
                mat[i * n + j] = val;
                mat[j * n + i] = val;
            }
}
}

/* Radial ECP channels on the quadrature grid, the active-shell compaction, and the sparse-to-dense grid fill. */


/* local (points,) and projected (channels, points) of the Gaussian channels sum_k d_k r^(n_k - 2) exp(-z_k r^2). */
void gdft_ecp_radial(const int64_t *ang, const int64_t *powers, const float *expn, const float *coeff,
                     int64_t nterm, const float *rad, int64_t npts, int64_t loc_ang,
                     const int64_t *chs, int64_t nch, float *loc, float *proj, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("npts", npts);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t pt = 0; pt < npts; pt++) loc[pt] = 0.0f;
}
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t idx = 0; idx < nch * npts; idx++) proj[idx] = 0.0f;
}
    for (int64_t term = 0; term < nterm; term++) {
        const int64_t ord = powers[term] - 2, chan = ang[term];
        float *tgt = NULL;
        if (chan == loc_ang) {
            tgt = loc;
        } else {
            for (int64_t idx = 0; idx < nch; idx++)
                if (chs[idx] == chan) {
                    tgt = proj + idx * npts;
                    break;
                }
            if (!tgt) continue; /* a channel at or above the local angular momentum contributes nothing */
        }
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
            for (int64_t pt = 0; pt < npts; pt++) {
                const float dist = rad[pt], squared = dist * dist;
                tgt[pt] += coeff[term] * powf(dist, (float)ord) * expf(-expn[term] * squared);
            }
}
    }
}

/* Compact the radial shells with any strength above the threshold; returns their count. */
int64_t gdft_ecp_act(const float *rad, const float *rad_wt, int64_t npts,
                               const float *loc, const float *proj, int64_t nch, float scr,
                               float *sh_rad, float *sh_wts, float *loc_str, int8_t *act,
                               float *str, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("npts", npts);
    (void)nthreads;
    int64_t cnt = 0;
    for (int64_t pt = 0; pt < npts; pt++) {
        const float stren = loc[pt];
        int keep = fabsf(stren) > scr ? 1 : 0;
        for (int64_t ch = 0; ch < nch; ch++)
            if (fabsf(proj[ch * npts + pt]) > scr) keep = 1;
        if (!keep) continue;
        sh_rad[cnt] = rad[pt];
        sh_wts[cnt] = rad_wt[pt];
        loc_str[cnt] = stren;
        act[cnt] = fabsf(stren) > scr ? 1 : 0;
        for (int64_t ch = 0; ch < nch; ch++)
            str[cnt * nch + ch] = proj[ch * npts + pt];
        cnt++;
    }
    return cnt;
}

/* output (shell_count * angular_count, 3) = center + radii[shell] * directions[point]. */
void gdft_ecp_pts(const float *ctr, const float *rad, const float *dirs, int64_t nsh,
                     int64_t nang, float *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("nsh", nsh);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t sh = 0; sh < nsh; sh++)
            for (int64_t pt = 0; pt < nang; pt++)
                for (int64_t axis = 0; axis < 3; axis++)
                    out[(sh * nang + pt) * 3 + axis] =
                        ctr[axis] + rad[sh] * dirs[3 * pt + axis];
}
}

/* output[order][index[row]][point] = values[order][row][point] */
void gdft_ecp_scatter(const float *vals, const int64_t *idx, int64_t ord_cnt, int64_t sel, int64_t n,
                      int64_t pts, float *out, int64_t nthreads) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t ord = 0; ord < ord_cnt; ord++)
            for (int64_t row = 0; row < sel; row++)
                memcpy(out + (ord * n + idx[row]) * pts, vals + (ord * sel + row) * pts,
                       (size_t)pts * sizeof(float));
}
}
