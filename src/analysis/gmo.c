/* Generalized Molecular Orbitals (GMO) fragment group-localized SCF kernels. */
#include "../../include/gdft/gdft_gmo.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <string.h>

int gdft_gmo_overlap(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict gmo,
    const double *restrict ovlp, double *restrict s_gmo) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !gmo || !ovlp || !s_gmo || nao <= 0 || norb <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *sc = gdft_take((size_t)(nao * norb) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0, ovlp, nao, gmo, norb, 0.0, sc, norb);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, norb, norb, nao, 1.0, gmo, norb, sc, norb, 0.0, s_gmo, norb);
    gdft_arena_free(mark);
    return 0;
}

int gdft_gmo_orthonorm(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict gmo,
    const double *restrict ovlp, int lowdin, double *restrict gmo_orth) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !gmo || !ovlp || !gmo_orth || nao <= 0 || norb <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const size_t mm = (size_t)(norb * norb);
    double *s_gmo = gdft_take(mm * sizeof(double));
    if (gdft_gmo_overlap(blas, nao, norb, gmo, ovlp, s_gmo) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double *sd = gdft_take(mm * sizeof(double)); /* double eigh for overlap metric */
    double *wd = gdft_take((size_t)norb * sizeof(double)); /* double eigh for overlap metric */
    for (size_t i = 0; i < mm; i++)
        sd[i] = (double)s_gmo[i]; /* double eigh for overlap metric */
    if (gdft_eigh(blas, norb, sd, wd) != 0) {
        gdft_arena_free(mark);
        return -2;
    }
    double *u = gdft_take(mm * sizeof(double));
    if (lowdin) {
        double *v = gdft_take(mm * sizeof(double));
        double *vs = gdft_take(mm * sizeof(double));
        for (int64_t k = 0; k < norb; k++) {
            if (wd[k] <= 1.0e-10) {
                gdft_arena_free(mark);
                return -3;
            }
            const double inv_sq = (double)(1.0 / sqrt(wd[k]));
            for (int64_t j = 0; j < norb; j++) {
                const double vj = (double)sd[k * norb + j];
                v[k * norb + j] = vj;
                vs[k * norb + j] = vj * inv_sq;
            }
        }
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, norb, norb, norb, 1.0, v, norb, vs, norb, 0.0, u, norb);
    } else {
        /* Canonical: U[:, k] = v_k / sqrt(w_k) */
        for (int64_t k = 0; k < norb; k++) {
            if (wd[k] <= 1.0e-10) {
                gdft_arena_free(mark);
                return -3;
            }
            const double inv_sq = (double)(1.0 / sqrt(wd[k]));
            for (int64_t j = 0; j < norb; j++)
                u[j * norb + k] = (double)sd[k * norb + j] * inv_sq;
        }
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, norb, 1.0, gmo, norb, u, norb, 0.0, gmo_orth, norb);
    gdft_arena_free(mark);
    return 0;
}

int gdft_gmo_proj_add(const gdft_blas *blas, int64_t nao_g, int64_t nao_j, const int64_t *restrict map_idx,
    const double *restrict s_j, const double *restrict d_j, const double *restrict f_j, double alpha,
    double *restrict p_g) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !map_idx || !s_j || !d_j || !f_j || !p_g || nao_g <= 0 || nao_j <= 0)
        return -1;
    const double a = alpha > 0.0 ? alpha : 2.0;
    const double alp = -0.25 * a;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nj2 = (size_t)(nao_j * nao_j);
    double *fd = gdft_take(nj2 * sizeof(double));
    double *fds = gdft_take(nj2 * sizeof(double));
    /* FDS = F_j * D_j * S_j; since F, D, S are symmetric, S_j * D_j * F_j = (FDS)^T */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_j, nao_j, nao_j, 1.0, f_j, nao_j, d_j, nao_j, 0.0, fd, nao_j);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_j, nao_j, nao_j, 1.0, fd, nao_j, s_j, nao_j, 0.0, fds, nao_j);

    for (int64_t ib = 0; ib < nao_j; ib++) {
        const int64_t gi = map_idx[ib];
        if (gi < 0 || gi >= nao_g)
            continue;
        for (int64_t jb = 0; jb < nao_j; jb++) {
            const int64_t gj = map_idx[jb];
            if (gj < 0 || gj >= nao_g)
                continue;
            p_g[gi * nao_g + gj] += alp * (fds[ib * nao_j + jb] + fds[jb * nao_j + ib]);
        }
    }
    gdft_arena_free(mark);
    return 0;
}

int64_t gdft_gmo_find_group_lmos(const double *restrict pop, int64_t norb, int natm,
    const int8_t *restrict grp_mask, const int8_t *restrict bd_mask, const int8_t *restrict ba_mask,
    double thre_pop, double thre_b1, double thre_b2, int8_t *restrict is_grp) {
    if (!pop || !grp_mask || !is_grp || norb <= 0 || natm <= 0)
        return -1;
    const double tp = thre_pop > 0.0 ? thre_pop : 0.9;
    const double tb1 = thre_b1 > 0.0 ? thre_b1 : 0.4;
    const double tb2 = thre_b2 > 0.0 ? thre_b2 : 0.1;
    int64_t count = 0;
    for (int64_t i = 0; i < norb; i++) {
        const double *row = pop + i * natm;
        double grp_sum = 0.0, bd_sum = 0.0, ba_sum = 0.0;
        for (int a = 0; a < natm; a++) {
            const double pa = row[a];
            if (grp_mask[a] && (!ba_mask || !ba_mask[a]))
                grp_sum += pa;
            if (bd_mask && bd_mask[a])
                bd_sum += pa;
            if (ba_mask && ba_mask[a])
                ba_sum += pa;
        }
        int8_t ok = (grp_sum >= tp) ? 1 : 0;
        if (!ok && bd_mask && ba_mask && bd_sum >= tb1 && ba_sum >= tb2)
            ok = 1;
        is_grp[i] = ok;
        count += ok;
    }
    return count;
}

double gdft_gmo_nn_intra(int natm, const double *restrict z, const double *restrict xyz) { /* api double */
    if (!z || !xyz || natm <= 1)
        return 0.0;
    double e = 0.0; /* api double accumulator */
    for (int a = 0; a < natm; a++) {
        for (int b = a + 1; b < natm; b++) {
            const double dx = (double)xyz[a * 3 + 0] - (double)xyz[b * 3 + 0]; /* bohr double */
            const double dy = (double)xyz[a * 3 + 1] - (double)xyz[b * 3 + 1]; /* bohr double */
            const double dz = (double)xyz[a * 3 + 2] - (double)xyz[b * 3 + 2]; /* bohr double */
            const double r = sqrt(dx * dx + dy * dy + dz * dz); /* bohr double */
            if (r > 1.0e-12)
                e += ((double)z[a] * (double)z[b]) / r;
        }
    }
    return e;
}

double gdft_gmo_nn_inter(int natm_a, const double *restrict z_a, const double *restrict xyz_a, int natm_b,
    const double *restrict z_b, const double *restrict xyz_b) { /* api double */
    if (!z_a || !xyz_a || !z_b || !xyz_b || natm_a <= 0 || natm_b <= 0)
        return 0.0;
    double e = 0.0; /* api double accumulator */
    for (int a = 0; a < natm_a; a++) {
        for (int b = 0; b < natm_b; b++) {
            const double dx = (double)xyz_a[a * 3 + 0] - (double)xyz_b[b * 3 + 0]; /* bohr double */
            const double dy = (double)xyz_a[a * 3 + 1] - (double)xyz_b[b * 3 + 1]; /* bohr double */
            const double dz = (double)xyz_a[a * 3 + 2] - (double)xyz_b[b * 3 + 2]; /* bohr double */
            const double r = sqrt(dx * dx + dy * dy + dz * dz); /* bohr double */
            if (r > 1.0e-12)
                e += ((double)z_a[a] * (double)z_b[b]) / r;
        }
    }
    return e;
}
