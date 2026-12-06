#include "../../include/gdft/gdft_trc.h"
#include "gdft/gdft_align.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_parallel.h"
#include "gdft_scratch.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Block contractions and derivative assembly for density-fitted Hessian Coulomb and exchange channels.
 * All hot contractions run in single precision through BLAS using gdft_arena/gdft_scratch without per-call malloc. */

static int64_t run_end(const int64_t *atoms, int64_t begin, int64_t cnt) {
    int64_t end = begin + 1;
    while (end < cnt && atoms[end] == atoms[begin])
        end++;
    return end;
}

/* Transpose src (rows, cols) into dst (cols, rows) in parallel over columns in 16x16 cache tiles. */
static void trans_blk(const double *restrict src, double *restrict dst, int64_t rows, int64_t cols, int nthreads) {
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t j0 = 0; j0 < cols; j0 += 16) {
            const int64_t j1 = j0 + 16 < cols ? j0 + 16 : cols;
            for (int64_t i0 = 0; i0 < rows; i0 += 16) {
                const int64_t i1 = i0 + 16 < rows ? i0 + 16 : rows;
                for (int64_t i = i0; i < i1; i++)
                    for (int64_t j = j0; j < j1; j++)
                        dst[j * rows + i] = src[i * cols + j];
            }
        }
    }
}

/* Contract first-derivative Coulomb terms for one auxiliary block [b0, b0 + nb), using translational invariance
 * second[axis, mu, nu, p] = -(first[axis, mu, nu, p] + first[axis, nu, mu, p]) without an int3c2e_ip2 pass. */
int gdft_df_jblk(const gdft_blas *restrict blas, int64_t n, int64_t nb, int64_t naux, int64_t natom, int64_t b0,
    int nthreads, const double *h0, const double *unused1, const double *dens,
    const double *coeff, const int64_t *restrict own, double *proj, double *df_orb,
    double *df_aux, double *aux_coul) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("natom", natom);
    (void)unused1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn_tile = 1024;
    const int64_t nn_nblk = (nn + nn_tile - 1) / nn_tile;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1)
    for (int64_t axis = 0; axis < 3; axis++) {
        for (int64_t bi = 0; bi < nn_nblk; bi++) {
            const int64_t r0 = bi * nn_tile;
            const int64_t nr = nn - r0 < nn_tile ? nn - r0 : nn_tile;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nr, 1, nb, 1.0, h0 + axis * nn * nb + r0 * nb, nb, coeff, 1,
                1.0, proj + axis * nn + r0, 1);
        }
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) collapse(2) nowait
        for (int64_t axis = 0; axis < 3; axis++)
            for (int64_t mu = 0; mu < n; mu++)
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, nb, n, 1.0, dens + mu * n, n,
                    h0 + (axis * nn + mu * n) * nb, nb, 0.0, df_orb + (axis * n + mu) * naux + b0,
                    naux);
    }
    /* Since density is symmetric, sum_{mu, nu} density[mu, nu] * second[mu, nu, p] = -2 * sum_mu fitted_orbital[mu, p]. */
    for (int64_t axis = 0; axis < 3; axis++) {
        double *fa = df_aux + axis * naux + b0;
        for (int64_t p = 0; p < nb; p++) {
            double sum = 0.0;
            for (int64_t mu = 0; mu < n; mu++)
                sum += df_orb[(axis * n + mu) * naux + b0 + p];
            fa[p] = -2.0 * sum;
        }
    }
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
        for (int64_t atom = 0; atom < natom; atom++) {
            for (int64_t begin = 0, end; begin < nb; begin = end) {
                end = run_end(own, begin, nb);
                if (own[begin] != atom)
                    continue;
                for (int64_t axis = 0; axis < 3; axis++) {
                    double *dst = aux_coul + (atom * 3 + axis) * nn;
                    const double *f_ax = h0 + axis * nn * nb + begin;
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = 0; nu < n; nu++) {
                            const double *restrict s1 = f_ax + (mu * n + nu) * nb;
                            const double *restrict s2 = f_ax + (nu * n + mu) * nb;
                            double sum = 0.0;
                            const double *restrict cp = coeff + begin;
#pragma omp simd reduction(- : sum)
                            for (int64_t p = 0; p < end - begin; p++)
                                sum -= (s1[p] + s2[p]) * cp[p];
                            dst[mu * n + nu] -= sum;
                        }
                }
            }
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Contract one block [b0, b0 + nb) of first-derivative integrals into one spin channel's exchange accumulators.
 * first, second: (3, n, n, nb); occupied: (n, o); fitted_block: (nb, n, o);
 * owners: (nb,); fn_atm: (n,);
 * half: (3, naux, n, o); aux_pairs: (3, naux, o, o); orbital_part: (3, n, n); atom_part: (natom, 3, n, n). */
int gdft_df_chacc(const gdft_blas *restrict blas, int64_t n, int64_t o, int64_t nb, int64_t naux, int64_t natom,
    int64_t b0, int nthreads, const double *h0, const double *unused1,
    const double *occ, const double *df_blk, const int64_t *restrict own,
    const int64_t *restrict fn_atm, double *half, double *aux_pairs, double *orb_part,
    double *atom_part) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("natom", natom);
    (void)unused1;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n, no = n * o, oo = o * o;
    double *expd = gdft_take((size_t)(nb * nn) * sizeof(double));
    double *trn0 = gdft_take((size_t)(nb * nn) * sizeof(double));
    double *trn1 = gdft_take((size_t)(nb * nn) * sizeof(double));
    double *proj = gdft_take((size_t)(nb * no) * sizeof(double));
    double *df_pack = gdft_take((size_t)(nb * no) * sizeof(double));
    double *half_pack = gdft_take((size_t)(nb * no) * sizeof(double));

    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < nb; p++) {
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, occ, o, df_blk + p * no, o, 0.0,
                expd + p * nn, n);
        }
        /* Pack fitted_block (nb, n, o) -> fitted_pack (n, nb * o) once across all three axes. */
#pragma omp for schedule(static) nowait
        for (int64_t mu = 0; mu < n; mu++) {
            double *restrict dst = df_pack + mu * nb * o;
            for (int64_t p = 0; p < nb; p++)
                memcpy(dst + p * o, df_blk + p * no + mu * o, (size_t)o * sizeof(double));
        }
    }

    for (int64_t axis = 0; axis < 3; axis++) {
        trans_blk(h0 + axis * nn * nb, trn0, nn, nb, nthreads);
        double *half_axis = half + (axis * naux + b0) * no;
        double *pairs_axis = aux_pairs + (axis * naux + b0) * oo;
        const int64_t mu_tile = 16;
        const int64_t mu_nblk = (n + mu_tile - 1) / mu_tile;
        if (blas->set_threads)
            blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nb; p++) {
                const double *restrict src = trn0 + p * nn;
                double *restrict dst = trn1 + p * nn;
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++)
                        dst[mu * n + nu] = -(src[mu * n + nu] + src[nu * n + mu]);
                double *hp = half_axis + p * no;
                double *pp = proj + p * no;
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, src, n, occ, o, 0.0, hp,
                    o);
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, dst, n, occ, o, 0.0, pp,
                    o);
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, pp, o, 0.0, pairs_axis + p * oo, o);
            }
#pragma omp for schedule(static)
            for (int64_t mu = 0; mu < n; mu++) {
                double *restrict dst = half_pack + mu * nb * o;
                for (int64_t p = 0; p < nb; p++)
                    memcpy(dst + p * o, half_axis + p * no + mu * o, (size_t)o * sizeof(double));
            }
#pragma omp for schedule(guided) nowait
            for (int64_t bm = 0; bm < mu_nblk; bm++) {
                const int64_t mu0 = bm * mu_tile;
                const int64_t nm = n - mu0 < mu_tile ? n - mu0 : mu_tile;
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nm, n, nb * o, 1.0, half_pack + mu0 * nb * o, nb * o, df_pack,
                    nb * o, 1.0, orb_part + axis * nn + mu0 * n, n);
            }
#pragma omp for schedule(guided) nowait
            for (int64_t atom = 0; atom < natom; atom++) {
                const gdft_mark amark = gdft_arena_mark();
                double *dst = atom_part + (atom * 3 + axis) * nn;
                for (int64_t begin = 0, end; begin < n; begin = end) {
                    end = run_end(fn_atm, begin, n);
                    if (fn_atm[begin] != atom)
                        continue;
                    const int64_t cnt = end - begin;
                    double *apack = gdft_take((size_t)(nb * cnt * n) * sizeof(double));
                    double *bpack = gdft_take((size_t)(nb * cnt * n) * sizeof(double));
                    for (int64_t p = 0; p < nb; p++) {
                        memcpy(apack + p * cnt * n, trn0 + p * nn + begin * n,
                            (size_t)(cnt * n) * sizeof(double));
                        memcpy(bpack + p * cnt * n, expd + p * nn + begin * n,
                            (size_t)(cnt * n) * sizeof(double));
                    }
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, nb * cnt, -1.0, apack, n, bpack, n, 1.0, dst, n);
                }
                for (int64_t begin = 0, end; begin < nb; begin = end) {
                    end = run_end(own, begin, nb);
                    if (own[begin] != atom)
                        continue;
                    const int64_t cnt = end - begin;
                    double *ppack = gdft_take((size_t)(n * cnt * o) * sizeof(double));
                    double *fpack = gdft_take((size_t)(n * cnt * o) * sizeof(double));
                    for (int64_t mu = 0; mu < n; mu++) {
                        double *pd = ppack + mu * cnt * o;
                        double *fd = fpack + mu * cnt * o;
                        for (int64_t p = 0; p < cnt; p++) {
                            memcpy(pd + p * o, proj + (begin + p) * no + mu * o, (size_t)o * sizeof(double));
                            memcpy(fd + p * o, df_blk + (begin + p) * no + mu * o, (size_t)o * sizeof(double));
                        }
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, cnt * o, -1.0, ppack, cnt * o, fpack, cnt * o,
                        1.0, dst, n);
                }
                gdft_arena_free(amark);
            }
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Assemble dK/dR_x for one spin channel from atom_part, orbital_part, metric, and fitted. */
int gdft_df_chd(const gdft_blas *restrict blas, int64_t naux, int64_t n, int64_t o, int64_t natom, int nthreads,
    const double *metric, const double *df, const double *atom_part,
    const double *orb_part, const int64_t *restrict fn_atm,
    const int64_t *restrict aux_atm, double *out) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("natom", natom);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n, no = n * o;
    double *ctr = gdft_take((size_t)(naux * no) * sizeof(double));
    memcpy(out, atom_part, (size_t)(natom * 3 * nn) * sizeof(double));

#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) collapse(2) nowait
        for (int64_t atom = 0; atom < natom; atom++)
            for (int64_t axis = 0; axis < 3; axis++) {
                double *dst = out + (atom * 3 + axis) * nn;
                const double *orb = orb_part + axis * nn;
                for (int64_t mu = 0; mu < n; mu++) {
                    if (fn_atm[mu] != atom)
                        continue;
                    for (int64_t nu = 0; nu < n; nu++)
                        dst[mu * n + nu] -= orb[mu * n + nu];
                }
            }
    }

    const int64_t p_tile = 32;
    const int64_t p_nblk = (naux + p_tile - 1) / p_tile;
    for (int64_t axis = 0; axis < 3; axis++) {
#pragma omp parallel for num_threads(nthreads) schedule(guided) if (nthreads > 1)
        for (int64_t bp = 0; bp < p_nblk; bp++) {
            const int64_t p0 = bp * p_tile;
            const int64_t np_blk = naux - p0 < p_tile ? naux - p0 : p_tile;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_blk, no, naux, 1.0,
                metric + axis * naux * naux + p0 * naux, naux, df, no, 0.0, ctr + p0 * no, no);
        }
#pragma omp parallel num_threads(nthreads)
        {
            GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) nowait
            for (int64_t atom = 0; atom < natom; atom++) {
                double *dst = out + (atom * 3 + axis) * nn;
                for (int64_t begin = 0, end; begin < naux; begin = end) {
                    end = run_end(aux_atm, begin, naux);
                    if (aux_atm[begin] != atom)
                        continue;
                    for (int64_t p = begin; p < end; p++) {
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, df + p * no, o, ctr + p * no, o,
                            1.0, dst, n);
                    }
                }
                for (int64_t i = 0; i < n; i++) {
                    dst[i * n + i] *= 2.0;
                    for (int64_t j = 0; j < i; j++) {
                        const double sym = dst[i * n + j] + dst[j * n + i];
                        dst[i * n + j] = sym;
                        dst[j * n + i] = sym;
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Accumulate -1/2 sum_{PQ} V^{xy}_{PQ} M_{PQ} into double hessian (natom, natom, 3, 3). */
int gdft_df_mhess(int64_t naux, int64_t natom, int nthreads, const int64_t *restrict aux_atm,
    const double *same, const double *mixed, const double *wts, double *hess) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("natom", natom);
    const int64_t wid = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    double *parts = gdft_take_zeros((size_t)nthreads * (size_t)wid * sizeof(double));
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
        const int tid = THREAD_ID();
        double *mine = parts + (int64_t)tid * wid;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            const int64_t ap = aux_atm[p];
            const double *restrict wp = wts + p * naux;
            for (int64_t c = 0; c < 9; c++) {
                const double *restrict sp = same + (c * naux + p) * naux;
                double dsum = 0.0;
#pragma omp simd reduction(+ : dsum)
                for (int64_t q = 0; q < naux; q++)
                    dsum += (double)sp[q] * (double)wp[q];
                mine[(ap * natom + ap) * 9 + c] -= dsum;

                const double *restrict mp = mixed + (c * naux + p) * naux;
                for (int64_t begin = 0, end; begin < naux; begin = end) {
                    end = run_end(aux_atm, begin, naux);
                    double psum = 0.0;
#pragma omp simd reduction(+ : psum)
                    for (int64_t q = begin; q < end; q++)
                        psum += (double)mp[q] * (double)wp[q];
                    mine[(ap * natom + aux_atm[begin]) * 9 + c] -= psum;
                }
            }
        }
    }
    for (int t = 0; t < nthreads; t++) {
        const double *src = parts + (int64_t)t * wid;
        for (int64_t i = 0; i < wid; i++)
            hess[i] += src[i];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Assemble dJ/dR_x (3*natom, n, n) and the Coulomb fitting-response Gram matrix (natom, natom, 3, 3). */
int gdft_df_jd(const gdft_blas *restrict blas, int64_t naux, int64_t nfit, int64_t n, int64_t natom, int nthreads,
    const double *rm12, const double *facs, const double *metric_deriv,
    const double *coeff, const double *df_orb,
    const double *df_aux, const double *projected,
    const double *aux_coul, const int64_t *restrict fn_atm,
    const int64_t *restrict aux_atm, double *coul_out, double *gram_out) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nx = 3 * natom, nn = n * n;
    double *resp = gdft_take_zeros((size_t)(nx * naux) * sizeof(double));
    double *applied = gdft_take((size_t)naux * sizeof(double));
    double *df = gdft_take((size_t)(nx * nfit) * sizeof(double));
    double *gram_f = gdft_take((size_t)(nx * nx) * sizeof(double));

    /* Orbital and auxiliary contributions to responses (natom, 3, naux). */
    for (int64_t axis = 0; axis < 3; axis++) {
        for (int64_t mu = 0; mu < n; mu++) {
            const int64_t atom = fn_atm[mu];
            double *dst = resp + (atom * 3 + axis) * naux;
            const double *src = df_orb + (axis * n + mu) * naux;
#pragma omp simd
            for (int64_t p = 0; p < naux; p++)
                dst[p] -= 2.0 * src[p];
        }
        for (int64_t p = 0; p < naux; p++) {
            const int64_t atom = aux_atm[p];
            resp[(atom * 3 + axis) * naux + p] -= df_aux[axis * naux + p];
        }
        /* Metric response: -(V^x c)_P = +d(P in A)(D_a c)_P + sum_{Q in A} D_a[Q,P] c_Q. */
        const double *deriv = metric_deriv + axis * naux * naux;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, naux, 1.0, deriv, naux, coeff, 1, 0.0, applied, 1);
        for (int64_t begin = 0, end; begin < naux; begin = end) {
            end = run_end(aux_atm, begin, naux);
            double *tgt = resp + (aux_atm[begin] * 3 + axis) * naux;
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, 1, end - begin, 1.0, deriv + begin * naux, naux,
                coeff + begin, 1, 1.0, tgt, 1);
            for (int64_t p = begin; p < end; p++)
                tgt[p] += applied[p];
        }
    }

    /* fitted (nx, nfit) = responses (nx, naux) @ inverse_root (naux, nfit). */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nfit, naux, 1.0, resp, naux, rm12, nfit, 0.0, df,
        nfit);
    /* coulomb_out (nx, nn) = auxiliary_coulomb + fitted (nx, nfit) @ factors (nfit, nn). */
    memcpy(coul_out, aux_coul, (size_t)(nx * nn) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nn, nfit, 1.0, df, nfit, facs, nn, 1.0, coul_out, nn);

    /* Subtract symmetrized atom-row projections of `projected` (3, n, n). */
#pragma omp parallel num_threads(nthreads)
    {
        GDFT_SPAN_WORK("ints");
#pragma omp for schedule(guided) collapse(2) nowait
        for (int64_t atom = 0; atom < natom; atom++)
            for (int64_t axis = 0; axis < 3; axis++) {
                double *dst = coul_out + (atom * 3 + axis) * nn;
                const double *proj = projected + axis * nn;
                for (int64_t mu = 0; mu < n; mu++) {
                    if (fn_atm[mu] != atom)
                        continue;
                    for (int64_t nu = 0; nu < n; nu++) {
                        const double val = proj[mu * n + nu];
                        dst[mu * n + nu] -= val;
                        dst[nu * n + mu] -= val;
                    }
                }
            }
    }

    /* gram_out (natom, natom, 3, 3) from fitted @ fitted^T. */
    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, nx, nfit, 1.0, df, nfit, 0.0, gram_f, nx);
    for (int64_t i = 0; i < nx; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double val = (double)gram_f[i * nx + j];
            const int64_t ai = i / 3, xi = i % 3, aj = j / 3, xj = j % 3;
            gram_out[((ai * natom + aj) * 3 + xi) * 3 + xj] = val;
            gram_out[((aj * natom + ai) * 3 + xj) * 3 + xi] = val;
        }

    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Fitting responses of the density-fitted Hessian, with D_a = (grad_a P|Q), R R^T = V^-1 and c the fitted vectors.
 *
 * The metric response of atom A is (V^x v)_P = -d(P in A) (D_a v)_P - sum_{Q in A} D_a[Q,P] v_Q. The exchange Gram
 * kernel never forms it per atom over all auxiliary functions: with W_a = D_a c - Y_a and M_a = R^T D_a^T precomputed,
 *     F_x = R^T[:,A] W_a[A,:] + M_a[:,A] c[A,:] - (orbital response of the rows of A)
 * costs two products over the functions of A only. Atoms run in parallel with one-threaded BLAS and write disjoint
 * rows; the rank-k update that closes each occupied block uses the BLAS pool. All single precision. */

/* End of the run of equal atoms that starts at `begin`. */
/* run_end from channel.c */

/* metric (3, naux, naux), vectors (naux, k), output (3 natom, naux, k) overwritten with V^x v. */
int gdft_df_mresp(const gdft_blas *restrict blas, int64_t naux, int64_t k, int64_t natom, int nthreads,
    const double *metric, const double *vecs, const int64_t *restrict atoms, double *out) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("natom", natom);
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads)
        blas->set_threads(1);
    const gdft_mark mark = gdft_arena_mark();
    double *applied = gdft_take((size_t)(3 * naux * k) * sizeof(double));
    memset(out, 0, (size_t)(3 * natom * naux * k) * sizeof(double));
    const int64_t p_tile = 32;
    const int64_t p_nblk = (naux + p_tile - 1) / p_tile;
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(guided) if (nthreads > 1)
    for (int64_t axis = 0; axis < 3; axis++) {
        for (int64_t bp = 0; bp < p_nblk; bp++) {
            const int64_t p0 = bp * p_tile;
            const int64_t np_blk = naux - p0 < p_tile ? naux - p0 : p_tile;
            const double *deriv = metric + axis * naux * naux;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_blk, k, naux, 1.0, deriv + p0 * naux, naux, vecs, k, 0.0,
                applied + (axis * naux + p0) * k, k);
        }
    }
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(guided) if (nthreads > 1)
    for (int64_t axis = 0; axis < 3; axis++) {
        for (int64_t atom = 0; atom < natom; atom++) {
            const double *deriv = metric + axis * naux * naux;
            const double *app = applied + axis * naux * k;
            double *tgt = out + (3 * atom + axis) * naux * k;
            for (int64_t begin = 0, end; begin < naux; begin = end) {
                end = run_end(atoms, begin, naux);
                if (atoms[begin] != atom)
                    continue;
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, k, end - begin, -1.0, deriv + begin * naux, naux,
                    vecs + begin * k, k, 1.0, tgt, k);
                for (int64_t i = begin * k; i < end * k; i++)
                    tgt[i] -= app[i];
            }
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* metric (3, naux, naux), half (3, naux, n, o), pairs (3, naux, o, o), fitpair (nfit, o, o), occupied (n, o),
 * gram (3 natom, 3 natom) overwritten with sum_ij f^x_ij . f^y_ij, f^x = R^T u^x. The auxiliary-space response u^x is
 * assembled in double and solved once in double against the metric factor, an exception to the float32 rule: u^x is a
 * difference of large terms that the inverse of the ill-conditioned metric amplifies, and float32 products of R left
 * the exchange Hessian of anthracene wrong by 2e-2 and different from run to run. */
int gdft_df_gram(const gdft_blas *restrict blas, int64_t naux, int64_t nfit, int64_t n, int64_t o, int64_t natom,
    int64_t blk, int nthreads, const gdft_metfac *restrict mf, const double *metric, const double *half,
    const double *pairs, const double *fitpair, const double *occ,
    const int64_t *restrict aux_atm, const int64_t *restrict fn_atm, double *gram) {
    GDFT_SPAN_FN("ints");
    GDFT_SPAN_N("n", n);
    GDFT_SPAN_N("naux", naux);
    GDFT_SPAN_N("nfit", nfit);
    const int64_t nx = 3 * natom, oo = o * o, widest = (blk < o ? blk : o) * o;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const int par_blas_thr = (blas->set_threads || nthreads <= 1 || gdft_blas_single_thr()) ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();
    double *pwide = gdft_take((size_t)(nfit * oo) * sizeof(double));
    double *coeff = gdft_take((size_t)(naux * oo) * sizeof(double));
    double *wts = gdft_take((size_t)(3 * naux * widest) * sizeof(double));
    double *u = gdft_take((size_t)(naux * nx * widest) * sizeof(double));
    double *f = gdft_take((size_t)(nfit * nx * widest) * sizeof(double));
    double *df = gdft_take((size_t)(nx * nfit * widest) * sizeof(double));
    int failed = !pwide || !coeff || !wts || !u || !f || !df;
    if (!failed) {
        for (int64_t e = 0; e < nfit * oo; e++)
            pwide[e] = (double)fitpair[e];
        failed = gdft_metfac_rx_d(blas, mf, oo, pwide, coeff);
    }
    if (!failed) {
        memset(gram, 0, (size_t)(nx * nx) * sizeof(double));
        for (int64_t start = 0; start < o && !failed; start += blk) {
            const int64_t nb = o - start < blk ? o - start : blk, np = nb * o, wide = nx * np;
            for (int axis = 0; axis < 3; axis++) {
                double *w = wts + axis * naux * np;
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, np, naux, 1.0, metric + axis * naux * naux, naux,
                    coeff + start * o, oo, 0.0, w, np);
                const double *y = pairs + axis * naux * oo + start * o;
                for (int64_t p = 0; p < naux; p++)
                    for (int64_t q = 0; q < np; q++)
                        w[p * np + q] -= (double)y[p * oo + q];
            }
            if (blas->set_threads)
                blas->set_threads(1);
#pragma omp parallel num_threads(par_blas_thr)
            {
                GDFT_SPAN_WORK("ints");
                double *part = gdft_scr(0, (size_t)np * sizeof(double));
                const int local_fail = !part;
                if (local_fail)
                    __atomic_store_n(&failed, 1, __ATOMIC_RELAXED);
#pragma omp for schedule(guided)
                for (int64_t x = 0; x < nx; x++) {
                    if (local_fail)
                        continue;
                    const int64_t atom = x / 3, axis = x % 3;
                    double *ux = u + x * np;
                    for (int64_t p = 0; p < naux; p++)
                        memset(ux + p * wide, 0, (size_t)np * sizeof(double));
                    for (int64_t begin = 0, end; begin < naux; begin = end) {
                        end = run_end(aux_atm, begin, naux);
                        if (aux_atm[begin] != atom)
                            continue;
                        for (int64_t p = begin; p < end; p++)
                            memcpy(ux + p * wide, wts + axis * naux * np + p * np, (size_t)np * sizeof(double));
                    }
                    for (int64_t begin = 0, end; begin < naux; begin = end) {
                        end = run_end(aux_atm, begin, naux);
                        if (aux_atm[begin] != atom)
                            continue;
                        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, np, end - begin, 1.0,
                            metric + axis * naux * naux + begin * naux, naux, coeff + begin * oo + start * o, oo, 1.0,
                            ux, wide);
                    }
                    for (int64_t begin = 0, end; begin < n; begin = end) {
                        end = run_end(fn_atm, begin, n);
                        if (fn_atm[begin] != atom)
                            continue;
                        for (int64_t p = 0; p < naux; p++) {
                            const double *h = half + (axis * naux + p) * n * o + begin * o;
                            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, o, end - begin, 1.0,
                                occ + begin * o + start, o, h, o, 0.0, part, o);
                            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, o, end - begin, 1.0, h + start, o,
                                occ + begin * o, o, 1.0, part, o);
                            for (int64_t q = 0; q < np; q++)
                                ux[p * wide + q] -= (double)part[q];
                        }
                    }
                }
            }
            if (blas->set_threads)
                blas->set_threads(saved);
            if (failed || gdft_metfac_rtx_d(blas, mf, wide, u, f, nthreads)) {
                failed = 1;
                break;
            }
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1)
            for (int64_t x = 0; x < nx; x++) {
                for (int64_t q = 0; q < nfit; q++)
                    for (int64_t k = 0; k < np; k++)
                        df[(x * nfit + q) * np + k] = (double)f[q * wide + x * np + k];
            }
            if (blas->set_threads)
                blas->set_threads(1);
            const int64_t k_tot = nfit * np;
            const int n_chunks = par_blas_thr > 1 ? par_blas_thr : 1;
            const size_t g_stride = gdft_rows((size_t)(nx * nx));
            const gdft_mark gmark = gdft_arena_mark();
            double *g_loc = gdft_take_zeros((size_t)n_chunks * g_stride * sizeof(double));
            failed = !g_loc;
#pragma omp parallel for num_threads(par_blas_thr) schedule(static) if (par_blas_thr > 1)
            for (int t = 0; t < n_chunks; t++) {
                const int64_t k0 = (k_tot * t) / n_chunks;
                const int64_t k1 = (k_tot * (t + 1)) / n_chunks;
                if (g_loc && k1 > k0)
                    blas->dsyrk(ROW_MAJOR, LOWER, NO_TRANS, nx, k1 - k0, 1.0, df + k0, k_tot, 0.0,
                        g_loc + (size_t)t * g_stride, nx);
            }
            for (int t = 0; g_loc && t < n_chunks; t++) {
                const double *gl = g_loc + (size_t)t * g_stride;
                for (int64_t i = 0; i < nx; i++)
                    for (int64_t j = 0; j <= i; j++)
                        gram[i * nx + j] += gl[i * nx + j];
            }
            gdft_arena_free(gmark);
            if (blas->set_threads)
                blas->set_threads(saved);
        }
        for (int64_t i = 0; i < nx; i++)
            for (int64_t j = 0; j < i; j++)
                gram[j * nx + i] = gram[i * nx + j];
    }
    gdft_arena_free(mark);
    return failed;
}

/* Nine-component second-derivative three-center contractions of one auxiliary block into the fitted Hessian.
 *
 * A block supplies four derivative integral tensors with layout (9, mu, nu, P) and the weight matrix W[mu, nu, P],
 * all single precision, and the routine adds, with component c = 3a + b of every (3, 3) atom block,
 *     2 sum A[c,mu,nu,P] W[mu,nu,P]   into the (mu atom, nu atom) block  (diagonal and pair tensors),
 *     2 sum C[c,mu,nu,P] W[mu,nu,P]   into the (mu atom, P atom) block and its transpose,
 *       sum D[c,mu,nu,P] W[mu,nu,P]   into the (P atom, P atom) block.
 * The functions of one atom are contiguous inside a block (the environment packs shells by atom), so every atom pair
 * selects one contiguous (nu, P) run of a component plane and the kernel streams each plane once.
 *
 * Dot products run in float over chunks of at most DOT_CHUNK elements, and the chunk sums accumulate in double, so a
 * reduction over a whole plane keeps single-precision rounding (about sqrt(n) * 2^-24) instead of drifting.
 */

/* Second-derivative components: 3 first-derivative axes times 3 second. */
#define COMPS 9
/* Elements per float accumulation segment; the segment sums are chained in double. */
#define DOT_CHUNK 1024

typedef struct {
    int64_t size, blk, atom_cnt, range_cnt, nthreads;
    const int64_t *fn_atoms;
    const int64_t *range_atoms, *range_starts, *range_stops;
    const double *wts, *same, *pair, *mixed, *aux;
    double *parts;
} ctx_t;

/* Add scale * value into component c of the (3, 3) block of two atoms of one thread's accumulator. */
_Static_assert(GDFT_CACHE_LINE == 64 && GDFT_FLINE == 8, "cache-line alignment ABI");

static void add_val(const ctx_t *restrict ctx, double *restrict tgt, int64_t h0, int64_t h1, int64_t c, double scl,
    double val) {
    if (val == 0.0)
        return;
    tgt[(h0 * ctx->atom_cnt + h1) * COMPS + c] += scl * val;
}

/* Sum a * b over count elements: float segments chained in double. */
static double chained_dot(const double *restrict a, const double *restrict b, int64_t cnt) {
    double tot = 0.0;
    for (int64_t begin = 0; begin < cnt; begin += DOT_CHUNK) {
        const int64_t end = begin + DOT_CHUNK < cnt ? begin + DOT_CHUNK : cnt;
        /* Independent accumulators instead of one reduction: the compiler vectorizes and keeps them in registers. */
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
        int64_t i = begin;
        for (; i + 8 <= end; i += 8) {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            s4 += a[i + 4] * b[i + 4];
            s5 += a[i + 5] * b[i + 5];
            s6 += a[i + 6] * b[i + 6];
            s7 += a[i + 7] * b[i + 7];
        }
        for (; i < end; i++)
            s0 += a[i] * b[i];
        tot += (double)(((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)));
    }
    return tot;
}

/* Sum a[nu*block + p] * b[nu*block + p] over every nu and every element p in [lo, hi) of its row. */
static double col_dot(const double *restrict a, const double *restrict b, int64_t size, int64_t blk, int64_t lo,
    int64_t hi) {
    double tot = 0.0;
    for (int64_t nu = 0; nu < size; nu++)
        tot += chained_dot(a + nu * blk + lo, b + nu * blk + lo, hi - lo);
    return tot;
}

/* One work item: component c of the rows of one atom mu. */
static void item(ctx_t *restrict ctx, double *restrict mine, int64_t c, int64_t mu) {
    const int64_t size = ctx->size, blk = ctx->blk;
    const int64_t plane = size * size * blk;
    const double *wt = ctx->wts + mu * size * blk; /* (nu, P) */
    const double *same = ctx->same ? ctx->same + c * plane + mu * size * blk : NULL;
    const double *pair = ctx->pair ? ctx->pair + c * plane + mu * size * blk : NULL;
    const double *mixed = ctx->mixed ? ctx->mixed + c * plane + mu * size * blk : NULL;
    const double *aux_one = ctx->aux ? ctx->aux + c * plane + mu * size * blk : NULL;
    const int64_t atom_mu = ctx->fn_atoms[mu];
    const int64_t a = c / 3, b = c % 3, ct = 3 * b + a;
    if (same && pair && !mixed && !aux_one) {
        /* Single cache-friendly pass over (nu, range) accumulating same, pair, and translational-invariance terms */
        double same_tot = 0.0;
        const int64_t nr = ctx->range_cnt;
        for (int64_t nu = 0; nu < size; nu++) {
            const double *restrict snu = same + nu * blk;
            const double *restrict pnu = pair + nu * blk;
            const double *restrict wnu = wt + nu * blk;
            double pair_nu = 0.0;
            for (int64_t range = 0; range < nr; range++) {
                const int64_t atom_p = ctx->range_atoms[range];
                const int64_t lo = ctx->range_starts[range], hi = ctx->range_stops[range];
                const int64_t len = hi - lo;
                const double s_val = chained_dot(snu + lo, wnu + lo, len);
                const double p_val = chained_dot(pnu + lo, wnu + lo, len);
                same_tot += s_val;
                pair_nu += p_val;
                const double m_val = -(s_val + p_val);
                add_val(ctx, mine, atom_mu, atom_p, c, 2.0, m_val);
                add_val(ctx, mine, atom_p, atom_mu, ct, 2.0, m_val);
                add_val(ctx, mine, atom_p, atom_p, c, 1.0, 2.0 * s_val + p_val);
                add_val(ctx, mine, atom_p, atom_p, ct, 1.0, p_val);
            }
            add_val(ctx, mine, atom_mu, ctx->fn_atoms[nu], c, 2.0, pair_nu);
        }
        add_val(ctx, mine, atom_mu, atom_mu, c, 2.0, same_tot);
        return;
    }
    if (same)
        add_val(ctx, mine, atom_mu, atom_mu, c, 2.0, chained_dot(same, wt, size * blk));
    if (pair)
        for (int64_t nu = 0; nu < size; nu++)
            add_val(ctx, mine, atom_mu, ctx->fn_atoms[nu], c, 2.0,
                chained_dot(pair + nu * blk, wt + nu * blk, blk));
    for (int64_t range = 0; range < ctx->range_cnt; range++) {
        const int64_t atom_p = ctx->range_atoms[range];
        const int64_t lo = ctx->range_starts[range], hi = ctx->range_stops[range];
        {
            if (mixed) {
                const double val = col_dot(mixed, wt, size, blk, lo, hi);
                add_val(ctx, mine, atom_mu, atom_p, c, 2.0, val);
                add_val(ctx, mine, atom_p, atom_mu, ct, 2.0, val);
            }
            if (aux_one)
                add_val(ctx, mine, atom_p, atom_p, c, 1.0, col_dot(aux_one, wt, size, blk, lo, hi));
        }
    }
}

static void wrk(void *arg, int thr) {
    ctx_t *ctx = arg;
    const int64_t wid = ctx->atom_cnt * ctx->atom_cnt * COMPS;
    double *mine = ctx->parts + (int64_t)thr * wid;
    memset(mine, 0, (size_t)wid * sizeof(double));
    const int64_t tot = COMPS * ctx->size; /* (component, row) work items */
    const int64_t begin = tot * thr / ctx->nthreads, end = tot * (thr + 1) / ctx->nthreads;
    for (int64_t work = begin; work < end; work++)
        item(ctx, mine, work / ctx->size, work % ctx->size);
}

int gdft_df_hess2(int64_t size, int64_t blk, int64_t atom_count, int64_t range_count, int nthreads,
    const int64_t *restrict fn_atm, const int64_t *restrict range_atoms, const int64_t *restrict range_starts,
    const int64_t *restrict range_stops, const double *wts, const double *same, const double *pair,
    const double *mixed, const double *aux, double *hess) {
    GDFT_SPAN_FN("ints");
    const int64_t wid = atom_count * atom_count * COMPS;
    /* Per-thread accumulators and the reduction output come from the persistent per-thread scratch: the kernel runs
     * once per auxiliary block, so a malloc/free pair per call would be pure overhead. */
    int tuse = nthreads > 1 ? nthreads : 1;
    const int64_t work_items = COMPS * size;
    if (work_items * blk < 65536)
        tuse = 1;
    else if (tuse > (int)(work_items / 8))
        tuse = (int)(work_items / 8) > 1 ? (int)(work_items / 8) : 1;
    double *parts = scr(1, (size_t)tuse * (size_t)wid);
    double *tot = scr(0, wid);
    if (!parts || !tot)
        return 1;
    ctx_t ctx = { size, blk, atom_count, range_count, tuse, fn_atm,
        range_atoms, range_starts, range_stops, wts, same, pair,
        mixed, aux, parts };
    parallel_run(tuse, wrk, &ctx);
    reduce(tot, parts, wid, tuse);
    for (int64_t e = 0; e < wid; e++)
        hess[e] += tot[e];
    return 0;
}
