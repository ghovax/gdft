#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_parallel.h"


/* Block contractions and derivative assembly for density-fitted Hessian Coulomb and exchange channels.
 * All hot contractions run in single precision through BLAS using gdft_arena/gdft_scratch without per-call malloc. */


static int64_t run_end(const int64_t *atoms, int64_t begin, int64_t cnt) {
    int64_t end = begin + 1;
    while (end < cnt && atoms[end] == atoms[begin]) end++;
    return end;
}

/* Transpose src (rows, cols) into dst (cols, rows) in parallel over columns in 16x16 cache tiles. */
static void trans_blk(const float *restrict src, float *restrict dst, int64_t rows, int64_t cols, int nthreads) {
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t j0 = 0; j0 < cols; j0 += 16) {
        const int64_t j1 = j0 + 16 < cols ? j0 + 16 : cols;
        for (int64_t i0 = 0; i0 < rows; i0 += 16) {
            const int64_t i1 = i0 + 16 < rows ? i0 + 16 : rows;
            for (int64_t i = i0; i < i1; i++)
                for (int64_t j = j0; j < j1; j++) dst[j * rows + i] = src[i * cols + j];
        }
    }
}

/* Contract first-derivative Coulomb terms for one auxiliary block [b0, b0 + nb), using translational invariance
 * second[axis, mu, nu, p] = -(first[axis, mu, nu, p] + first[axis, nu, mu, p]) without an int3c2e_ip2 pass. */
int gdft_df_coul_blk(const Blas *blas, int64_t n, int64_t nb, int64_t naux, int64_t natom, int64_t b0,
                              int nthreads, const float *first, const float *second_unused, const float *dens,
                              const float *coeff, const int64_t *owners, float *proj, float *df_orb,
                              float *df_aux, float *aux_coul) {
    (void)second_unused;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const int64_t nn = n * n;
    const gdft_mark mark = gdft_arena_mark();
    float *c_blk = gdft_take((size_t)(3 * nn) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 3 * nn, 1, nb, 1.0F, first, nb, coeff, 1, 0.0F, c_blk, 1);
    for (int64_t i = 0; i < 3 * nn; i++) proj[i] += c_blk[i];
    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t axis = 0; axis < 3; axis++)
        for (int64_t mu = 0; mu < n; mu++)
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, nb, n, 1.0F, dens + mu * n, n,
                        first + (axis * nn + mu * n) * nb, nb, 0.0F, df_orb + (axis * n + mu) * naux + b0,
                        naux);
    /* Since density is symmetric, sum_{mu, nu} density[mu, nu] * second[mu, nu, p] = -2 * sum_mu fitted_orbital[mu, p]. */
    for (int64_t axis = 0; axis < 3; axis++) {
        float *fa = df_aux + axis * naux + b0;
        for (int64_t p = 0; p < nb; p++) {
            float sum = 0.0F;
            for (int64_t mu = 0; mu < n; mu++) sum += df_orb[(axis * n + mu) * naux + b0 + p];
            fa[p] = -2.0F * sum;
        }
    }
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
    for (int64_t atom = 0; atom < natom; atom++) {
        for (int64_t begin = 0, end; begin < nb; begin = end) {
            end = run_end(owners, begin, nb);
            if (owners[begin] != atom) continue;
            for (int64_t axis = 0; axis < 3; axis++) {
                float *dst = aux_coul + (atom * 3 + axis) * nn;
                const float *f_ax = first + axis * nn * nb + begin;
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++) {
                        const float *restrict s1 = f_ax + (mu * n + nu) * nb;
                        const float *restrict s2 = f_ax + (nu * n + mu) * nb;
                        float sum = 0.0F;
                        for (int64_t p = 0; p < end - begin; p++) sum -= (s1[p] + s2[p]) * coeff[begin + p];
                        dst[mu * n + nu] -= sum;
                    }
            }
        }
    }
    gdft_arena_release(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Contract one block [b0, b0 + nb) of first-derivative integrals into one spin channel's exchange accumulators.
 * first, second: (3, n, n, nb); occupied: (n, o); fitted_block: (nb, n, o);
 * owners: (nb,); function_atoms: (n,);
 * half: (3, naux, n, o); aux_pairs: (3, naux, o, o); orbital_part: (3, n, n); atom_part: (natom, 3, n, n). */
int gdft_df_ch_acc(const Blas *blas, int64_t n, int64_t o, int64_t nb, int64_t naux, int64_t natom,
                                   int64_t b0, int nthreads, const float *first, const float *second_unused,
                                   const float *occ, const float *df_blk, const int64_t *owners,
                                   const int64_t *function_atoms, float *half, float *aux_pairs, float *orb_part,
                                   float *atom_part) {
    (void)second_unused;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n, no = n * o, oo = o * o;
    float *expanded = gdft_take((size_t)(nb * nn) * sizeof(float));
    float *trans_first = gdft_take((size_t)(nb * nn) * sizeof(float));
    float *trans_second = gdft_take((size_t)(nb * nn) * sizeof(float));
    float *proj = gdft_take((size_t)(nb * no) * sizeof(float));
    float *df_pack = gdft_take((size_t)(nb * no) * sizeof(float));
    float *half_pack = gdft_take((size_t)(nb * no) * sizeof(float));

    if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t p = 0; p < nb; p++) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0F, occ, o, df_blk + p * no, o, 0.0F,
                    expanded + p * nn, n);
    }
    /* Pack fitted_block (nb, n, o) -> fitted_pack (n, nb * o) once across all three axes. */
#pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t mu = 0; mu < n; mu++) {
        float *restrict dst = df_pack + mu * nb * o;
        for (int64_t p = 0; p < nb; p++)
            memcpy(dst + p * o, df_blk + p * no + mu * o, (size_t)o * sizeof(float));
    }

    for (int64_t axis = 0; axis < 3; axis++) {
        trans_blk(first + axis * nn * nb, trans_first, nn, nb, nthreads);
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t p = 0; p < nb; p++) {
            const float *restrict src = trans_first + p * nn;
            float *restrict dst = trans_second + p * nn;
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++) dst[mu * n + nu] = -(src[mu * n + nu] + src[nu * n + mu]);
        }
        float *half_axis = half + (axis * naux + b0) * no;
        float *pairs_axis = aux_pairs + (axis * naux + b0) * oo;
        if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t p = 0; p < nb; p++) {
            float *hp = half_axis + p * no;
            float *pp = proj + p * no;
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, trans_first + p * nn, n, occ, o, 0.0F, hp,
                        o);
            blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0F, trans_second + p * nn, n, occ, o, 0.0F, pp,
                        o);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0F, occ, o, pp, o, 0.0F, pairs_axis + p * oo, o);
        }
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t mu = 0; mu < n; mu++) {
            float *restrict dst = half_pack + mu * nb * o;
            for (int64_t p = 0; p < nb; p++) memcpy(dst + p * o, half_axis + p * no + mu * o, (size_t)o * sizeof(float));
        }
        if (blas->set_threads) blas->set_threads(nthreads);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nb * o, 1.0F, half_pack, nb * o, df_pack, nb * o, 1.0F,
                    orb_part + axis * nn, n);
        if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (int64_t atom = 0; atom < natom; atom++) {
            const gdft_mark amark = gdft_arena_mark();
            float *dst = atom_part + (atom * 3 + axis) * nn;
            for (int64_t begin = 0, end; begin < n; begin = end) {
                end = run_end(function_atoms, begin, n);
                if (function_atoms[begin] != atom) continue;
                const int64_t cnt = end - begin;
                float *apack = gdft_take((size_t)(nb * cnt * n) * sizeof(float));
                float *bpack = gdft_take((size_t)(nb * cnt * n) * sizeof(float));
                for (int64_t p = 0; p < nb; p++) {
                    memcpy(apack + p * cnt * n, trans_first + p * nn + begin * n,
                           (size_t)(cnt * n) * sizeof(float));
                    memcpy(bpack + p * cnt * n, expanded + p * nn + begin * n,
                           (size_t)(cnt * n) * sizeof(float));
                }
                blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, nb * cnt, -1.0F, apack, n, bpack, n, 1.0F, dst, n);
            }
            for (int64_t begin = 0, end; begin < nb; begin = end) {
                end = run_end(owners, begin, nb);
                if (owners[begin] != atom) continue;
                const int64_t cnt = end - begin;
                float *ppack = gdft_take((size_t)(n * cnt * o) * sizeof(float));
                float *fpack = gdft_take((size_t)(n * cnt * o) * sizeof(float));
                for (int64_t mu = 0; mu < n; mu++) {
                    float *pd = ppack + mu * cnt * o;
                    float *fd = fpack + mu * cnt * o;
                    for (int64_t p = 0; p < cnt; p++) {
                        memcpy(pd + p * o, proj + (begin + p) * no + mu * o, (size_t)o * sizeof(float));
                        memcpy(fd + p * o, df_blk + (begin + p) * no + mu * o, (size_t)o * sizeof(float));
                    }
                }
                blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, cnt * o, -1.0F, ppack, cnt * o, fpack, cnt * o,
                            1.0F, dst, n);
            }
            gdft_arena_release(amark);
        }
    }
    gdft_arena_release(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Assemble dK/dR_x for one spin channel from atom_part, orbital_part, metric, and fitted. */
int gdft_df_ch_deriv(const Blas *blas, int64_t naux, int64_t n, int64_t o, int64_t natom, int nthreads,
                                    const float *metric, const float *df, const float *atom_part,
                                    const float *orb_part, const int64_t *function_atoms,
                                    const int64_t *aux_atm, float *out) {
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n, no = n * o;
    float *ctr = gdft_take((size_t)(naux * no) * sizeof(float));
    memcpy(out, atom_part, (size_t)(natom * 3 * nn) * sizeof(float));

#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t axis = 0; axis < 3; axis++) {
            float *dst = out + (atom * 3 + axis) * nn;
            const float *orb = orb_part + axis * nn;
            for (int64_t mu = 0; mu < n; mu++) {
                if (function_atoms[mu] != atom) continue;
                for (int64_t nu = 0; nu < n; nu++) dst[mu * n + nu] -= orb[mu * n + nu];
            }
        }

    for (int64_t axis = 0; axis < 3; axis++) {
        if (blas->set_threads) blas->set_threads(nthreads);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, no, naux, 1.0F, metric + axis * naux * naux, naux, df, no,
                    0.0F, ctr, no);
        if (blas->set_threads) blas->set_threads(1);
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1)
        for (int64_t atom = 0; atom < natom; atom++) {
            float *dst = out + (atom * 3 + axis) * nn;
            for (int64_t begin = 0, end; begin < naux; begin = end) {
                end = run_end(aux_atm, begin, naux);
                if (aux_atm[begin] != atom) continue;
                for (int64_t p = begin; p < end; p++) {
                    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0F, df + p * no, o, ctr + p * no, o,
                                1.0F, dst, n);
                }
            }
            for (int64_t i = 0; i < n; i++) {
                dst[i * n + i] *= 2.0F;
                for (int64_t j = 0; j < i; j++) {
                    const float sym = dst[i * n + j] + dst[j * n + i];
                    dst[i * n + j] = sym;
                    dst[j * n + i] = sym;
                }
            }
        }
    }
    gdft_arena_release(mark);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* Accumulate -1/2 sum_{PQ} V^{xy}_{PQ} M_{PQ} into double hessian (natom, natom, 3, 3). */
int gdft_df_metric_hess(int64_t naux, int64_t natom, int nthreads, const int64_t *aux_atm,
                               const float *same, const float *mixed, const float *weights, double *hess) {
    const int64_t wid = natom * natom * 9;
    const gdft_mark mark = gdft_arena_mark();
    double *parts = gdft_take_zeros((size_t)nthreads * (size_t)wid * sizeof(double));
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = THREAD_ID();
        double *mine = parts + (int64_t)tid * wid;
#pragma omp for schedule(static)
        for (int64_t p = 0; p < naux; p++) {
            const int64_t ap = aux_atm[p];
            const float *restrict wp = weights + p * naux;
            for (int64_t c = 0; c < 9; c++) {
                const float *restrict sp = same + (c * naux + p) * naux;
                double dsum = 0.0;
#pragma omp simd reduction(+ : dsum)
                for (int64_t q = 0; q < naux; q++) dsum += (double)sp[q] * (double)wp[q];
                mine[(ap * natom + ap) * 9 + c] -= dsum;

                const float *restrict mp = mixed + (c * naux + p) * naux;
                for (int64_t begin = 0, end; begin < naux; begin = end) {
                    end = run_end(aux_atm, begin, naux);
                    double psum = 0.0;
#pragma omp simd reduction(+ : psum)
                    for (int64_t q = begin; q < end; q++) psum += (double)mp[q] * (double)wp[q];
                    mine[(ap * natom + aux_atm[begin]) * 9 + c] -= psum;
                }
            }
        }
    }
    for (int t = 0; t < nthreads; t++) {
        const double *src = parts + (int64_t)t * wid;
        for (int64_t i = 0; i < wid; i++) hess[i] += src[i];
    }
    gdft_arena_release(mark);
    return 0;
}

/* Assemble dJ/dR_x (3*natom, n, n) and the Coulomb fitting-response Gram matrix (natom, natom, 3, 3). */
int gdft_df_j_deriv(const Blas *blas, int64_t naux, int64_t nfit, int64_t n, int64_t natom, int nthreads,
                                    const float *rm12, const float *facs, const float *metric_deriv,
                                    const float *coeff, const float *df_orb,
                                    const float *df_aux, const float *projected,
                                    const float *aux_coul, const int64_t *function_atoms,
                                    const int64_t *aux_atm, float *coul_out, double *gram_out) {
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nx = 3 * natom, nn = n * n;
    float *resp = gdft_take_zeros((size_t)(nx * naux) * sizeof(float));
    float *applied = gdft_take((size_t)naux * sizeof(float));
    float *df = gdft_take((size_t)(nx * nfit) * sizeof(float));
    float *gram_f = gdft_take((size_t)(nx * nx) * sizeof(float));

    /* Orbital and auxiliary contributions to responses (natom, 3, naux). */
    for (int64_t axis = 0; axis < 3; axis++) {
        for (int64_t mu = 0; mu < n; mu++) {
            const int64_t atom = function_atoms[mu];
            float *dst = resp + (atom * 3 + axis) * naux;
            const float *src = df_orb + (axis * n + mu) * naux;
#pragma omp simd
            for (int64_t p = 0; p < naux; p++) dst[p] -= 2.0F * src[p];
        }
        for (int64_t p = 0; p < naux; p++) {
            const int64_t atom = aux_atm[p];
            resp[(atom * 3 + axis) * naux + p] -= df_aux[axis * naux + p];
        }
        /* Metric response: -(V^x c)_P = +d(P in A)(D_a c)_P + sum_{Q in A} D_a[Q,P] c_Q. */
        const float *deriv = metric_deriv + axis * naux * naux;
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, naux, 1.0F, deriv, naux, coeff, 1, 0.0F, applied, 1);
        for (int64_t begin = 0, end; begin < naux; begin = end) {
            end = run_end(aux_atm, begin, naux);
            float *tgt = resp + (aux_atm[begin] * 3 + axis) * naux;
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, 1, end - begin, 1.0F, deriv + begin * naux, naux,
                        coeff + begin, 1, 1.0F, tgt, 1);
            for (int64_t p = begin; p < end; p++) tgt[p] += applied[p];
        }
    }

    /* fitted (nx, nfit) = responses (nx, naux) @ inverse_root (naux, nfit). */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nfit, naux, 1.0F, resp, naux, rm12, nfit, 0.0F, df,
                nfit);
    /* coulomb_out (nx, nn) = auxiliary_coulomb + fitted (nx, nfit) @ factors (nfit, nn). */
    memcpy(coul_out, aux_coul, (size_t)(nx * nn) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nx, nn, nfit, 1.0F, df, nfit, facs, nn, 1.0F, coul_out, nn);

    /* Subtract symmetrized atom-row projections of `projected` (3, n, n). */
#pragma omp parallel for num_threads(nthreads) schedule(static) collapse(2)
    for (int64_t atom = 0; atom < natom; atom++)
        for (int64_t axis = 0; axis < 3; axis++) {
            float *dst = coul_out + (atom * 3 + axis) * nn;
            const float *proj = projected + axis * nn;
            for (int64_t mu = 0; mu < n; mu++) {
                if (function_atoms[mu] != atom) continue;
                for (int64_t nu = 0; nu < n; nu++) {
                    const float val = proj[mu * n + nu];
                    dst[mu * n + nu] -= val;
                    dst[nu * n + mu] -= val;
                }
            }
        }

    /* gram_out (natom, natom, 3, 3) from fitted @ fitted^T. */
    blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, nx, nfit, 1.0F, df, nfit, 0.0F, gram_f, nx);
    for (int64_t i = 0; i < nx; i++)
        for (int64_t j = 0; j <= i; j++) {
            const double val = (double)gram_f[i * nx + j];
            const int64_t ai = i / 3, xi = i % 3, aj = j / 3, xj = j % 3;
            gram_out[((ai * natom + aj) * 3 + xi) * 3 + xj] = val;
            gram_out[((aj * natom + ai) * 3 + xj) * 3 + xi] = val;
        }

    gdft_arena_release(mark);
    if (blas->set_threads) blas->set_threads(saved);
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
int gdft_df_metric_resp(const Blas *blas, int64_t naux, int64_t k, int64_t natom, int nthreads,
                                const float *metric, const float *vecs, const int64_t *atoms, float *out) {
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    if (blas->set_threads) blas->set_threads(nthreads);
    float *applied = malloc((size_t)(naux * k) * sizeof(float));
    if (!applied) return 1;
    memset(out, 0, (size_t)(3 * natom * naux * k) * sizeof(float));
    for (int64_t axis = 0; axis < 3; axis++) {
        const float *deriv = metric + axis * naux * naux;
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, k, naux, 1.0F, deriv, naux, vecs, k, 0.0F, applied, k);
        for (int64_t begin = 0, end; begin < naux; begin = end) {
            end = run_end(atoms, begin, naux);
            float *tgt = out + (3 * atoms[begin] + axis) * naux * k;
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, naux, k, end - begin, -1.0F, deriv + begin * naux, naux,
                        vecs + begin * k, k, 1.0F, tgt, k);
            for (int64_t i = begin * k; i < end * k; i++) tgt[i] -= applied[i];
        }
    }
    free(applied);
    if (blas->set_threads) blas->set_threads(saved);
    return 0;
}

/* root (naux, nfit), metric (3, naux, naux), half (3, naux, n, o), pairs (3, naux, o, o), coefficients (naux, o, o),
 * occupied (n, o), gram (3 natom, 3 natom) overwritten with sum_ij f^x_ij . f^y_ij. */
int gdft_df_ex_gram(const Blas *blas, int64_t naux, int64_t nfit, int64_t n, int64_t o, int64_t natom,
                              int64_t block, int nthreads, const float *root, const float *metric, const float *half,
                              const float *pairs, const float *coeff, const float *occ,
                              const int64_t *aux_atm, const int64_t *function_atoms, float *gram) {
    const int64_t nx = 3 * natom, widest = (block < o ? block : o) * o;
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    float *rotated_metric = malloc((size_t)(3 * nfit * naux) * sizeof(float));
    float *rotated_half = malloc((size_t)(3 * nfit * n * o) * sizeof(float));
    float *weights = malloc((size_t)(3 * naux * widest) * sizeof(float));
    float *df = malloc((size_t)(nx * nfit * widest) * sizeof(float));
    const int failed = !rotated_metric || !rotated_half || !weights || !df;
    if (!failed) {
        if (blas->set_threads) blas->set_threads(nthreads);
        for (int64_t axis = 0; axis < 3; axis++) {
            blas->sgemm(ROW_MAJOR, TRANS, TRANS, nfit, naux, naux, 1.0F, root, nfit, metric + axis * naux * naux, naux,
                        0.0F, rotated_metric + axis * nfit * naux, naux);
            blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, n * o, naux, 1.0F, root, nfit, half + axis * naux * n * o,
                        n * o, 0.0F, rotated_half + axis * nfit * n * o, n * o);
        }
        memset(gram, 0, (size_t)(nx * nx) * sizeof(float));
        for (int64_t start = 0; start < o; start += block) {
            const int64_t nb = o - start < block ? o - start : block, np = nb * o;
            if (blas->set_threads) blas->set_threads(nthreads);
            for (int64_t axis = 0; axis < 3; axis++) {
                float *w = weights + axis * naux * np;
                blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, np, naux, 1.0F, metric + axis * naux * naux, naux,
                            coeff + start * o, o * o, 0.0F, w, np);
                const float *y = pairs + axis * naux * o * o + start * o;
                for (int64_t p = 0; p < naux; p++)
                    for (int64_t q = 0; q < np; q++) w[p * np + q] -= y[p * o * o + q];
            }
            if (blas->set_threads) blas->set_threads(1);
            _Pragma("omp parallel for num_threads(nthreads) schedule(dynamic, 1)")
            for (int64_t x = 0; x < nx; x++) {
                const int64_t atom = x / 3, axis = x % 3;
                float *f = df + x * nfit * np;
                memset(f, 0, (size_t)(nfit * np) * sizeof(float));
                for (int64_t begin = 0, end; begin < naux; begin = end) {
                    end = run_end(aux_atm, begin, naux);
                    if (aux_atm[begin] != atom) continue;
                    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, np, end - begin, 1.0F, root + begin * nfit, nfit,
                                weights + axis * naux * np + begin * np, np, 1.0F, f, np);
                    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, np, end - begin, 1.0F,
                                rotated_metric + axis * nfit * naux + begin, naux,
                                coeff + begin * o * o + start * o, o * o, 1.0F, f, np);
                }
                for (int64_t begin = 0, end; begin < n; begin = end) {
                    end = run_end(function_atoms, begin, n);
                    if (function_atoms[begin] != atom) continue;
                    for (int64_t q = 0; q < nfit; q++) {
                        const float *h = rotated_half + axis * nfit * n * o + q * n * o + begin * o;
                        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, o, end - begin, -1.0F,
                                    occ + begin * o + start, o, h, o, 1.0F, f + q * np, o);
                        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nb, o, end - begin, -1.0F, h + start, o,
                                    occ + begin * o, o, 1.0F, f + q * np, o);
                    }
                }
            }
            if (blas->set_threads) blas->set_threads(nthreads);
            blas->ssyrk(ROW_MAJOR, LOWER, NO_TRANS, nx, nfit * np, 1.0F, df, nfit * np, 1.0F, gram, nx);
        }
        for (int64_t i = 0; i < nx; i++)
            for (int64_t j = 0; j < i; j++) gram[j * nx + i] = gram[i * nx + j];
        if (blas->set_threads) blas->set_threads(saved);
    }
    free(rotated_metric);
    free(rotated_half);
    free(weights);
    free(df);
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
#define COMPONENTS 9
/* Elements per float accumulation segment; the segment sums are chained in double. */
#define DOT_CHUNK 1024

typedef struct {
    int64_t size, blk, atom_cnt, range_cnt, nthreads;
    const int64_t *fn_atoms;
    const int64_t *range_atoms, *range_starts, *range_stops;
    const float *wts, *same, *pair, *mixed, *aux;
    double *parts;
} Context;

/* Add scale * value into component c of the (3, 3) block of two atoms of one thread's accumulator. */
static void add_val(const Context *context, double *tgt, int64_t first, int64_t second, int64_t c, double scl,
                      double val) {
    if (val == 0.0) return;
    tgt[(first * context->atom_cnt + second) * COMPONENTS + c] += scl * val;
}

/* Sum a * b over count elements: float segments chained in double. */
static double chained_dot(const float *restrict a, const float *restrict b, int64_t cnt) {
    double tot = 0.0;
    for (int64_t begin = 0; begin < cnt; begin += DOT_CHUNK) {
        const int64_t end = begin + DOT_CHUNK < cnt ? begin + DOT_CHUNK : cnt;
        /* Independent accumulators instead of one reduction: the compiler vectorizes and keeps them in registers. */
        float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F, s4 = 0.0F, s5 = 0.0F, s6 = 0.0F, s7 = 0.0F;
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
        for (; i < end; i++) s0 += a[i] * b[i];
        tot += (double)(((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)));
    }
    return tot;
}

/* Sum a[nu*block + p] * b[nu*block + p] over every nu and every element p in [lo, hi) of its row. */
static double col_dot(const float *restrict a, const float *restrict b, int64_t size, int64_t block, int64_t lo,
                         int64_t hi) {
    double tot = 0.0;
    for (int64_t nu = 0; nu < size; nu++) tot += chained_dot(a + nu * block + lo, b + nu * block + lo, hi - lo);
    return tot;
}

/* One work item: component c of the rows of one atom mu. */
static void item(Context *context, double *mine, int64_t c, int64_t mu) {
    const int64_t size = context->size, block = context->blk;
    const int64_t plane = size * size * block;
    const float *wt = context->wts + mu * size * block; /* (nu, P) */
    const float *same = context->same ? context->same + c * plane + mu * size * block : NULL;
    const float *pair = context->pair ? context->pair + c * plane + mu * size * block : NULL;
    const float *mixed = context->mixed ? context->mixed + c * plane + mu * size * block : NULL;
    const float *auxiliary = context->aux ? context->aux + c * plane + mu * size * block : NULL;
    const int64_t atom_mu = context->fn_atoms[mu];
    if (same) add_val(context, mine, atom_mu, atom_mu, c, 2.0, chained_dot(same, wt, size * block));
    if (pair) /* every column, kept apart by the atom of that orbital function */
        for (int64_t nu = 0; nu < size; nu++)
            add_val(context, mine, atom_mu, context->fn_atoms[nu], c, 2.0,
                      chained_dot(pair + nu * block, wt + nu * block, block));
    const int64_t a = c / 3, b = c % 3, ct = 3 * b + a;
    for (int64_t range = 0; range < context->range_cnt; range++) {
        const int64_t atom_p = context->range_atoms[range];
        const int64_t lo = context->range_starts[range], hi = context->range_stops[range];
        if (same && pair && !mixed && !auxiliary) {
            /* Translational invariance on symmetric weights: ip1ip2 = -(ipip1 + ipvip1),
             * ipip2 = ipip1 + ipip1^T + ipvip1 + ipvip1_T, so one pass over (same, pair) gives all four terms. */
            const double s_val = col_dot(same, wt, size, block, lo, hi);
            const double p_val = col_dot(pair, wt, size, block, lo, hi);
            const double m_val = -(s_val + p_val);
            add_val(context, mine, atom_mu, atom_p, c, 2.0, m_val);
            add_val(context, mine, atom_p, atom_mu, ct, 2.0, m_val);
            add_val(context, mine, atom_p, atom_p, c, 1.0, 2.0 * s_val + p_val);
            add_val(context, mine, atom_p, atom_p, ct, 1.0, p_val);
        } else {
            if (mixed) {
                const double val = col_dot(mixed, wt, size, block, lo, hi);
                add_val(context, mine, atom_mu, atom_p, c, 2.0, val);
                add_val(context, mine, atom_p, atom_mu, ct, 2.0, val);
            }
            if (auxiliary)
                add_val(context, mine, atom_p, atom_p, c, 1.0, col_dot(auxiliary, wt, size, block, lo, hi));
        }
    }
}

static void worker(void *argument, int thr) {
    Context *context = argument;
    const int64_t wid = context->atom_cnt * context->atom_cnt * COMPONENTS;
    double *mine = context->parts + (int64_t)thr * wid;
    const int64_t tot = COMPONENTS * context->size; /* (component, row) work items */
    const int64_t begin = tot * thr / context->nthreads, end = tot * (thr + 1) / context->nthreads;
    for (int64_t work = begin; work < end; work++) item(context, mine, work / context->size, work % context->size);
}

int gdft_df_hess2(int64_t size, int64_t block, int64_t atom_count, int64_t range_count, int nthreads,
                               const int64_t *function_atoms, const int64_t *range_atoms, const int64_t *range_starts,
                               const int64_t *range_stops, const float *weights, const float *same, const float *pair,
                               const float *mixed, const float *auxiliary, double *hess) {
    const int64_t wid = atom_count * atom_count * COMPONENTS;
    /* Per-thread accumulators and the reduction output come from the persistent per-thread scratch: the kernel runs
     * once per auxiliary block, so a malloc/free pair per call would be pure overhead. */
    double *parts = scr(1, (size_t)nthreads * (size_t)wid);
    double *tot = scr(0, wid);
    if (!parts || !tot) return 1;
    memset(parts, 0, (size_t)nthreads * (size_t)wid * sizeof(double));
    Context context = {size,         block,       atom_count,  range_count, nthreads,     function_atoms,
                       range_atoms,  range_starts, range_stops, weights,     same,         pair,
                       mixed,        auxiliary,    parts};
    parallel_run(nthreads, worker, &context);
    reduce(tot, parts, wid, nthreads);
    for (int64_t e = 0; e < wid; e++) hess[e] += tot[e];
    return 0;
}
