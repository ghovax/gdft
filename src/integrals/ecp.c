#include <math.h>
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_arena.h"

/* Shared declarations of the scalar ECP quadrature kernels: harmonics, radial channels, sparse-to-dense grid
 * layout, and the center matrix, gradient, and Hessian contractions. */

/* c (m, n) = op(a) op(b), row-major, alpha = 1 and beta = 0. */
static inline void gdft_ecp_gemm(const Blas *blas, int trans_a, int trans_b, int64_t m, int64_t n, int64_t k,
                                 const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c,
                                 int64_t ldc) {
    blas->dgemm(ROW_MAJOR, trans_a ? TRANS : NO_TRANS, trans_b ? TRANS : NO_TRANS, m, n, k, 1.0, a, lda, b, ldb,
                beta, c, ldc);
}

/* Semantics of every kernel below (n = basis functions, G = angular points per radial shell, S = active radial
 * shells, C = projected channels):
 *   values[order][i][point]      basis functions and their derivatives on the flattened (shell, angular) grid
 *   product center + radii[shell] * directions[point]     the grid itself
 *   weighted_harmonics[channel][point] = angular_weights * Y_lm
 */

/* output (count, 2 l + 1) real spherical harmonics of unit directions. */
void gdft_ecp_harm(int64_t angular_momentum, const double *dirs, int64_t count, const double *ang_wt,
                        double *output, int64_t nthreads);

/* output (shell_count * angular_count, 3) quadrature points of every active radial shell. */
void gdft_ecp_points(const double *center, const double *radii, const double *dirs, int64_t nsh,
                     int64_t nang, double *output, int64_t nthreads);

/* Compact the radial shells whose local or projected strength exceeds the screening threshold; returns the count. */
int64_t gdft_ecp_act_shells(const double *radii, const double *rad_wt, int64_t npts,
                               const double *local, const double *proj, int64_t nch, double screening,
                               double *shell_radii, double *shell_weights, double *loc_str, int8_t *active,
                               double *str, int64_t nthreads);

/* local (points,) and projected (channels, points): radial ECP channels on the quadrature grid. */
void gdft_ecp_radial(const int64_t *angular, const int64_t *powers, const double *expn, const double *coeff,
                     int64_t term_count, const double *radii, int64_t npts, int64_t local_angular,
                     const int64_t *channels, int64_t nch, double *local, double *proj, int64_t nthreads);

/* output[order][index[row]][point] = values[order][row][point]; rows not listed stay zero. */
void gdft_ecp_scatter(const double *values, const int64_t *indices, int64_t order_count, int64_t selected, int64_t n,
                      int64_t points, double *output, int64_t nthreads);

/* matrix (n, n) += the quadrature ECP matrix of one center. */
void gdft_ecp_ctr_mat(const Blas *blas, const double *values, const double *ang_wt,
                            const double *loc_str, const int8_t *active, const double *rad_wt,
                            const double *str, const double *ylm, const int64_t *harm_off,
                            int64_t harm_ld, int64_t nsh, int64_t nang,
                            int64_t nch, int64_t n, double *matrix, int64_t nthreads);

/* matrix (n, n) = its symmetric part. */
void gdft_ecp_sym(double *matrix, int64_t n, int64_t nthreads);

/* rows (n, 3) -= the bra derivative rows of one center; density (n, n) and weighted harmonics as above. */
void gdft_ecp_ctr_grad(const Blas *blas, const double *values, const double *ang_wt,
                              const double *loc_str, const int8_t *active, const double *rad_wt,
                              const double *str, const double *ylm, const int64_t *harm_off,
                              int64_t harm_ld, const double *density, int64_t nsh,
                              int64_t nang, int64_t nch, int64_t n, double *rows, int64_t nthreads);

/* first_bra (3, n, n), bra_ket (3, 3, n, n), bra_bra (n, 9) of one center, with second derivatives. */
void gdft_ecp_ctr_hess(const Blas *blas, const double *values, const double *ang_wt,
                             const double *loc_str, const int8_t *active, const double *rad_wt,
                             const double *str, const double *ylm, const int64_t *harm_off,
                             int64_t harm_ld, const double *density, int64_t nsh,
                             int64_t nang, int64_t nch, int64_t n, double *first_bra,
                             double *bra_ket, double *bra_bra, int64_t nthreads);

/* gradient (atoms, 3) += the atom rows of one center, with the center force from translational invariance. */
void gdft_ecp_atom_grad(const double *rows, const int64_t *ao_atm, int64_t n, int64_t natom,
                            int64_t center_atom, double *grad, int64_t nthreads);

/* hessian (atoms, atoms, 3, 3) and derivatives (atoms, 3, n, n) += one center's explicit Hessian and AO derivatives. */
void gdft_ecp_hess_assets(const Blas *blas, const double *first_bra, const double *bra_ket, const double *bra_bra,
                             const double *density, const int64_t *ao_atm, int64_t n, int64_t natom,
                             int64_t center_atom, double *hessian, double *derivatives, int64_t nthreads);

/* Quadrature ECP gradient of one center: bra derivative rows and their atom compression. */

/* rows (n, 3) -= 2 sum_g d[axis][i][g] * (density D / d orbitals)[g][i] for the local and projected terms. */
void gdft_ecp_ctr_grad(const Blas *blas, const double *vals, const double *ang_wt,
                              const double *loc_str, const int8_t *act, const double *rad_wt,
                              const double *str, const double *ylm, const int64_t *harm_off,
                              int64_t harm_ld, const double *dens, int64_t nsh,
                              int64_t nang, int64_t nch, int64_t n, double *rows, int64_t nthreads) {
    (void)nthreads;
    const int64_t points = nsh * nang, widths = harm_off[nch];
    double *ctr = scr(0, nang * n), *proj = scr(1, n * widths);
    double *weighted = scr(2, n * widths), *deriv = scr(3, n * widths);
    for (int64_t shell = 0; shell < nsh; shell++) {
        const int64_t base = shell * nang;
        const double *orbs = vals + base;
        /* contracted (angular_count, n) = orbitals^T density */
        gdft_ecp_gemm(blas, 1, 0, nang, n, n, orbs, points, dens, n, 0.0, ctr, n);
        const double scl = loc_str[shell] * rad_wt[shell];
        if (act[shell])
            for (int64_t i = 0; i < n; i++)
                for (int64_t g = 0; g < nang; g++) {
                    const double weighted_dens = scl * ang_wt[g] * ctr[g * n + i];
                    for (int64_t axis = 0; axis < 3; axis++)
                        rows[3 * i + axis] -=
                            2.0 * vals[((1 + axis) * n + i) * points + base + g] * weighted_dens;
                }
        for (int64_t ch = 0; ch < nch; ch++) {
            const double strength = str[shell * nch + ch] * rad_wt[shell];
            if (strength == 0.0) continue;
            const int64_t wid = harm_off[ch + 1] - harm_off[ch];
            const double *harmonic = ylm + harm_off[ch];
            gdft_ecp_gemm(blas, 0, 0, n, wid, nang, orbs, points, harmonic, harm_ld, 0.0,
                          proj, wid);
            gdft_ecp_gemm(blas, 0, 0, n, wid, n, dens, n, proj, wid, 0.0, weighted, wid);
            for (int64_t i = 0; i < n * wid; i++) weighted[i] *= strength;
            for (int64_t axis = 0; axis < 3; axis++) {
                const double *first = vals + (1 + axis) * n * points + base;
                gdft_ecp_gemm(blas, 0, 0, n, wid, nang, first, points, harmonic, harm_ld, 0.0,
                              deriv, wid);
                for (int64_t i = 0; i < n; i++) {
                    double tot = 0.0;
                    for (int64_t m = 0; m < wid; m++) tot += deriv[i * wid + m] * weighted[i * wid + m];
                    rows[3 * i + axis] -= 2.0 * tot;
                }
            }
        }
    }
}

/* gradient (atoms, 3) += the rows of the functions off the center, with the center force from translational
 * invariance. */
void gdft_ecp_atom_grad(const double *rows, const int64_t *ao_atm, int64_t n, int64_t natom,
                            int64_t ctr_atom, double *grad, int64_t nthreads) {
    (void)nthreads;
    double tot[3] = {0.0, 0.0, 0.0};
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
void gdft_ecp_harm(int64_t l, const double *dirs, int64_t cnt, const double *ang_wt,
                        double *out, int64_t nthreads) {
    if (l < 0 || l > MAX_HARM_L) abort();
    double norms[MAX_HARM_L + 1];
    const int64_t cols = 2 * l + 1;
    if (l == 0) {
        const double val = 0.5 / sqrt(M_PI);
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t point = 0; point < cnt; point++)
            out[point] = ang_wt ? val * ang_wt[point] : val;
        return;
    }
    const double prefactor = sqrt((double)(2 * l + 1) / (4.0 * M_PI));
    for (int64_t ord = 1; ord <= l; ord++) {
        /* (l - order)! / (l + order)! = 1 / ((l - order + 1) ... (l + order)) */
        double rat = (double)(2 * l + 1) / (2.0 * M_PI);
        for (int64_t k = l - ord + 1; k <= l + ord; k++) rat /= (double)k;
        norms[ord] = sqrt(rat);
    }
    norms[0] = prefactor;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t point = 0; point < cnt; point++) {
        double z = dirs[3 * point + 2];
        if (z > 1.0) z = 1.0;
        if (z < -1.0) z = -1.0;
        const double xy = 1.0 - z * z;
        const double sine = sqrt(xy > 0.0 ? xy : 0.0);
        const double azimuth = atan2(dirs[3 * point + 1], dirs[3 * point]);
        double tbl[MAX_HARM_L + 1][MAX_HARM_L + 1];
        tbl[0][0] = 1.0;
        for (int64_t ord = 1; ord <= l; ord++) {
            const double diag = (double)(2 * ord - 1) * sine * tbl[ord - 1][ord - 1];
            tbl[ord][ord] = diag;
            tbl[ord][ord - 1] = (double)(2 * ord - 1) * z * tbl[ord - 1][ord - 1];
            for (int64_t degree = ord + 1; degree <= l; degree++)
                tbl[degree][ord - 1] = ((double)(2 * degree - 1) * z * tbl[degree - 1][ord - 1] -
                                            (double)(degree + ord - 2) * tbl[degree - 2][ord - 1]) /
                                           (double)(degree - ord + 1);
        }
        double *row = out + point * cols;
        const double wt = ang_wt ? ang_wt[point] : 1.0;
        row[l] = wt * norms[0] * tbl[l][0];
        for (int64_t ord = 1; ord <= l; ord++) {
            const double scl = wt * norms[ord] * tbl[l][ord];
            const double ang = (double)ord * azimuth;
            row[l + ord] = scl * cos(ang);
            row[l - ord] = scl * sin(ang);
        }
    }
}

/* Quadrature ECP second derivatives of one center and their assembly into atom Hessians and AO derivatives. */

enum { DERIV1 = 4, DERIV2 = 10 };
/* Second-derivative component of every symmetric (axis, axis) pair: xx, xy, xz, yy, yz, zz. */
static const int64_t SECOND_PAIRS[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};

/* first_bra (3, n, n), bra_ket (3, 3, n, n), bra_bra (n, 9) of one center; values holds 10 derivative components. */
void gdft_ecp_ctr_hess(const Blas *blas, const double *vals, const double *ang_wt,
                             const double *loc_str, const int8_t *act, const double *rad_wt,
                             const double *str, const double *ylm, const int64_t *harm_off,
                             int64_t harm_ld, const double *dens, int64_t nsh,
                             int64_t nang, int64_t nch, int64_t n, double *first_bra,
                             double *bra_ket, double *bra_bra, int64_t nthreads) {
    (void)nthreads;
    (void)DERIV1;
    const int64_t points = nsh * nang, widths = harm_off[nch];
    memset(first_bra, 0, (size_t)(3 * n * n) * sizeof(double));
    memset(bra_ket, 0, (size_t)(9 * n * n) * sizeof(double));
    memset(bra_bra, 0, (size_t)(9 * n) * sizeof(double));
    double *ctr = scr(0, nang * n), *weighted = scr(1, n * nang);
    double *proj = scr(2, n * widths), *wdp = scr(3, n * widths);
    double *first_proj = scr(4, 3 * n * widths), *second_proj = scr(5, n * widths);
    double *deriv = scr(6, n * widths);
    for (int64_t shell = 0; shell < nsh; shell++) {
        const int64_t base = shell * nang;
        const double *orbs = vals + base; /* (n, angular_count), leading dimension points */
        if (act[shell]) {
            const double strength = loc_str[shell] * rad_wt[shell];
            gdft_ecp_gemm(blas, 1, 0, nang, n, n, orbs, points, dens, n, 0.0, ctr, n);
            for (int64_t axis = 0; axis < 3; axis++) {
                for (int64_t i = 0; i < n; i++)
                    for (int64_t g = 0; g < nang; g++)
                        weighted[i * nang + g] =
                            strength * ang_wt[g] * vals[((1 + axis) * n + i) * points + base + g];
                gdft_ecp_gemm(blas, 0, 1, n, n, nang, weighted, nang, orbs, points, 1.0,
                              first_bra + axis * n * n, n);
                for (int64_t second = 0; second < 3; second++)
                    gdft_ecp_gemm(blas, 0, 1, n, n, nang, weighted, nang,
                                  vals + (1 + second) * n * points + base, points, 1.0,
                                  bra_ket + (axis * 3 + second) * n * n, n);
            }
            for (int64_t axis = 0; axis < 3; axis++)
                for (int64_t second = 0; second < 3; second++) {
                    const double *twice = vals + SECOND_PAIRS[axis][second] * n * points + base;
                    double *rows = bra_bra + (axis * 3 + second);
                    for (int64_t i = 0; i < n; i++) {
                        double tot = 0.0;
                        for (int64_t g = 0; g < nang; g++)
                            tot += twice[i * points + g] * strength * ang_wt[g] * ctr[g * n + i];
                        rows[9 * i] += 2.0 * tot;
                    }
                }
        }
        for (int64_t ch = 0; ch < nch; ch++) {
            const double scl = str[shell * nch + ch] * rad_wt[shell];
            if (scl == 0.0) continue;
            const int64_t wid = harm_off[ch + 1] - harm_off[ch];
            const double *harmonic = ylm + harm_off[ch];
            gdft_ecp_gemm(blas, 0, 0, n, wid, nang, orbs, points, harmonic, harm_ld, 0.0,
                          proj, wid);
            gdft_ecp_gemm(blas, 0, 0, n, wid, n, dens, n, proj, wid, 0.0, wdp, wid);
            for (int64_t i = 0; i < n * wid; i++) wdp[i] *= scl;
            for (int64_t axis = 0; axis < 3; axis++)
                gdft_ecp_gemm(blas, 0, 0, n, wid, nang, vals + (1 + axis) * n * points + base, points,
                              harmonic, harm_ld, 0.0, first_proj + axis * n * wid, wid);
            memcpy(deriv, first_proj, (size_t)(3 * n * wid) * sizeof(double));
            for (int64_t idx = 0; idx < 3 * n * wid; idx++) first_proj[idx] *= scl;
            for (int64_t axis = 0; axis < 3; axis++) {
                gdft_ecp_gemm(blas, 0, 1, n, n, wid, first_proj + axis * n * wid, wid, proj, wid,
                              1.0, first_bra + axis * n * n, n);
                for (int64_t second = 0; second < 3; second++)
                    gdft_ecp_gemm(blas, 0, 1, n, n, wid, first_proj + axis * n * wid, wid,
                                  deriv + second * n * wid, wid, 1.0, bra_ket + (axis * 3 + second) * n * n,
                                  n);
            }
            for (int64_t axis = 0; axis < 3; axis++)
                for (int64_t second = 0; second < 3; second++) {
                    gdft_ecp_gemm(blas, 0, 0, n, wid, nang,
                                  vals + SECOND_PAIRS[axis][second] * n * points + base, points, harmonic,
                                  harm_ld, 0.0, second_proj, wid);
                    double *rows = bra_bra + (axis * 3 + second);
                    for (int64_t i = 0; i < n; i++) {
                        double tot = 0.0;
                        for (int64_t m = 0; m < wid; m++)
                            tot += second_proj[i * wid + m] * wdp[i * wid + m];
                        rows[9 * i] += 2.0 * tot;
                    }
                }
            (void)deriv;
        }
    }
}

/* hessian (atoms, atoms, 3, 3) and derivatives (atoms, 3, n, n) += one center's contribution. */
void gdft_ecp_hess_assets(const Blas *blas, const double *first_bra, const double *bra_ket, const double *bra_bra,
                             const double *dens, const int64_t *ao_atm, int64_t n, int64_t natom,
                             int64_t ctr_atom, double *hess, double *derivs, int64_t nthreads) {
    (void)blas;
    (void)nthreads;
    const gdft_mark mark = gdft_arena_mark();
    double *ctr_hess = gdft_take_zeros((size_t)(natom * natom) * 9 * sizeof(double));
    double *ctr_first = gdft_take_zeros((size_t)(natom * 3 * n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        if (ao_atm[i] == ctr_atom) continue;
        const int64_t first_atom = ao_atm[i];
        /* bra_bra diagonal-atom rows: hessian[a][a][x][y] += bra_bra[i][x][y] */
        for (int64_t k = 0; k < 9; k++)
            ctr_hess[(first_atom * natom + first_atom) * 9 + k] += bra_bra[9 * i + k];
        for (int64_t j = 0; j < n; j++) {
            if (ao_atm[j] == ctr_atom) continue;
            const int64_t second_atom = ao_atm[j];
            const double wt = 2.0 * dens[i * n + j];
            if (wt == 0.0) continue;
            for (int64_t k = 0; k < 9; k++)
                ctr_hess[(first_atom * natom + second_atom) * 9 + k] += wt * bra_ket[k * n * n + i * n + j];
        }
    }
    /* The center moves rigidly: row and column of the center from translational invariance. */
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t k = 0; k < 9; k++) {
            double tot = 0.0;
            for (int64_t other = 0; other < natom; other++)
                tot += ctr_hess[(other * natom + atom) * 9 + k];
            ctr_hess[(ctr_atom * natom + atom) * 9 + k] = -tot;
        }
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t k = 0; k < 9; k++) {
            double tot = 0.0;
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
                    ctr_first[((ao_atm[i] * 3 + axis) * n + i) * n + j] = -first_bra[axis * n * n + i * n + j];
    for (int64_t atom = 0; atom < natom; atom++) {
        if (atom == ctr_atom) continue;
        for (int64_t axis = 0; axis < 3; axis++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = i; j < n; j++) {
                    double *blk = ctr_first + (atom * 3 + axis) * n * n;
                    const double val = blk[i * n + j] + blk[j * n + i];
                    blk[i * n + j] = val;
                    blk[j * n + i] = val;
                }
    }
    for (int64_t axis = 0; axis < 3; axis++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                double tot = 0.0;
                for (int64_t atom = 0; atom < natom; atom++)
                    tot += ctr_first[((atom * 3 + axis) * n + i) * n + j];
                ctr_first[((ctr_atom * 3 + axis) * n + i) * n + j] = -tot;
            }
    for (int64_t idx = 0; idx < natom * 3 * n * n; idx++) derivs[idx] += ctr_first[idx];
    gdft_arena_release(mark);
}

/* Quadrature ECP matrix of one center. */

/* matrix (n, n) += sum over active radial shells of the local potential and the projected channels. */
void gdft_ecp_ctr_mat(const Blas *blas, const double *vals, const double *ang_wt,
                            const double *loc_str, const int8_t *act, const double *rad_wt,
                            const double *str, const double *ylm, const int64_t *harm_off,
                            int64_t harm_ld, int64_t nsh, int64_t nang,
                            int64_t nch, int64_t n, double *mat, int64_t nthreads) {
    (void)nthreads;
    const int64_t points = nsh * nang;
    const int64_t widths = harm_off[nch];
    double *weighted = scr(0, n * nang), *proj = scr(1, n * widths);
    double *scl = scr(2, n * widths);
    for (int64_t shell = 0; shell < nsh; shell++) {
        const int64_t base = shell * nang;
        const double *orbs = vals + base; /* (n, angular_count) with leading dimension points */
        if (act[shell]) {
            const double strength = loc_str[shell] * rad_wt[shell];
            for (int64_t i = 0; i < n; i++)
                for (int64_t g = 0; g < nang; g++)
                    weighted[i * nang + g] =
                        strength * ang_wt[g] * orbs[i * points + g];
            gdft_ecp_gemm(blas, 0, 1, n, n, nang, weighted, nang, orbs, points, 1.0, mat, n);
        }
        for (int64_t ch = 0; ch < nch; ch++) {
            const double strength = str[shell * nch + ch] * rad_wt[shell];
            if (strength == 0.0) continue;
            const int64_t wid = harm_off[ch + 1] - harm_off[ch];
            const double *harmonic = ylm + harm_off[ch];
            /* projection (n, width) = orbitals @ harmonics^T */
            gdft_ecp_gemm(blas, 0, 0, n, wid, nang, orbs, points, harmonic, harm_ld, 0.0,
                          proj, wid); /* fmt: skip */
            for (int64_t i = 0; i < n; i++)
                for (int64_t m = 0; m < wid; m++) scl[i * wid + m] = strength * proj[i * wid + m];
            gdft_ecp_gemm(blas, 0, 1, n, n, wid, scl, wid, proj, wid, 1.0, mat, n);
        }
    }
}

/* matrix (n, n) = its symmetric part. */
void gdft_ecp_sym(double *mat, int64_t n, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) {
            const double val = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            mat[i * n + j] = val;
            mat[j * n + i] = val;
        }
}

/* Radial ECP channels on the quadrature grid, the active-shell compaction, and the sparse-to-dense grid fill. */


/* local (points,) and projected (channels, points) of the Gaussian channels sum_k d_k r^(n_k - 2) exp(-z_k r^2). */
void gdft_ecp_radial(const int64_t *angular, const int64_t *powers, const double *expn, const double *coeff,
                     int64_t nterm, const double *rad, int64_t npts, int64_t loc_angular,
                     const int64_t *chs, int64_t nch, double *loc, double *proj, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t point = 0; point < npts; point++) loc[point] = 0.0;
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t idx = 0; idx < nch * npts; idx++) proj[idx] = 0.0;
    for (int64_t term = 0; term < nterm; term++) {
        const int64_t ord = powers[term] - 2, channel = angular[term];
        double *tgt = NULL;
        if (channel == loc_angular) {
            tgt = loc;
        } else {
            for (int64_t idx = 0; idx < nch; idx++)
                if (chs[idx] == channel) {
                    tgt = proj + idx * npts;
                    break;
                }
            if (!tgt) continue; /* a channel at or above the local angular momentum contributes nothing */
        }
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t point = 0; point < npts; point++) {
            const double radius = rad[point], squared = radius * radius;
            tgt[point] += coeff[term] * pow(radius, (double)ord) * exp(-expn[term] * squared);
        }
    }
}

/* Compact the radial shells with any strength above the threshold; returns their count. */
int64_t gdft_ecp_act_shells(const double *rad, const double *rad_wt, int64_t npts,
                               const double *loc, const double *proj, int64_t nch, double scr,
                               double *shell_rad, double *shell_wts, double *loc_str, int8_t *act,
                               double *str, int64_t nthreads) {
    (void)nthreads;
    int64_t cnt = 0;
    for (int64_t point = 0; point < npts; point++) {
        const double strength = loc[point];
        int keep = fabs(strength) > scr ? 1 : 0;
        for (int64_t ch = 0; ch < nch; ch++)
            if (fabs(proj[ch * npts + point]) > scr) keep = 1;
        if (!keep) continue;
        shell_rad[cnt] = rad[point];
        shell_wts[cnt] = rad_wt[point];
        loc_str[cnt] = strength;
        act[cnt] = fabs(strength) > scr ? 1 : 0;
        for (int64_t ch = 0; ch < nch; ch++)
            str[cnt * nch + ch] = proj[ch * npts + point];
        cnt++;
    }
    return cnt;
}

/* output (shell_count * angular_count, 3) = center + radii[shell] * directions[point]. */
void gdft_ecp_points(const double *ctr, const double *rad, const double *dirs, int64_t nsh,
                     int64_t nang, double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t shell = 0; shell < nsh; shell++)
        for (int64_t point = 0; point < nang; point++)
            for (int64_t axis = 0; axis < 3; axis++)
                out[(shell * nang + point) * 3 + axis] =
                    ctr[axis] + rad[shell] * dirs[3 * point + axis];
}

/* output[order][index[row]][point] = values[order][row][point] */
void gdft_ecp_scatter(const double *vals, const int64_t *idx, int64_t ord_cnt, int64_t sel, int64_t n,
                      int64_t points, double *out, int64_t nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t ord = 0; ord < ord_cnt; ord++)
        for (int64_t row = 0; row < sel; row++)
            memcpy(out + (ord * n + idx[row]) * points, vals + (ord * sel + row) * points,
                   (size_t)points * sizeof(double));
}
