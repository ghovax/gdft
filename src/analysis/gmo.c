/* Generalized Molecular Orbitals (GMO) fragment group-localized SCF kernels. */
#include "../../include/gdft/gdft_gmo.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <string.h>

int gdft_gmo_overlap(const gdft_blas *blas, int64_t nao, int64_t norb, const float *restrict gmo,
    const float *restrict ovlp, float *restrict s_gmo) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !gmo || !ovlp || !s_gmo || nao <= 0 || norb <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    float *sc = gdft_take((size_t)(nao * norb) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0f, ovlp, nao, gmo, norb, 0.0f, sc, norb);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, norb, norb, nao, 1.0f, gmo, norb, sc, norb, 0.0f, s_gmo, norb);
    gdft_arena_free(mark);
    return 0;
}

int gdft_gmo_orthonorm(const gdft_blas *blas, int64_t nao, int64_t norb, const float *restrict gmo,
    const float *restrict ovlp, int lowdin, float *restrict gmo_orth) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !gmo || !ovlp || !gmo_orth || nao <= 0 || norb <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const size_t mm = (size_t)(norb * norb);
    float *s_gmo = gdft_take(mm * sizeof(float));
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
    float *u = gdft_take(mm * sizeof(float));
    if (lowdin) {
        float *v = gdft_take(mm * sizeof(float));
        float *vs = gdft_take(mm * sizeof(float));
        for (int64_t k = 0; k < norb; k++) {
            if (wd[k] <= 1.0e-10) {
                gdft_arena_free(mark);
                return -3;
            }
            const float inv_sq = (float)(1.0 / sqrt(wd[k]));
            for (int64_t j = 0; j < norb; j++) {
                const float vj = (float)sd[k * norb + j];
                v[k * norb + j] = vj;
                vs[k * norb + j] = vj * inv_sq;
            }
        }
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, norb, norb, norb, 1.0f, v, norb, vs, norb, 0.0f, u, norb);
    } else {
        /* Canonical: U[:, k] = v_k / sqrt(w_k) */
        for (int64_t k = 0; k < norb; k++) {
            if (wd[k] <= 1.0e-10) {
                gdft_arena_free(mark);
                return -3;
            }
            const float inv_sq = (float)(1.0 / sqrt(wd[k]));
            for (int64_t j = 0; j < norb; j++)
                u[j * norb + k] = (float)sd[k * norb + j] * inv_sq;
        }
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, norb, 1.0f, gmo, norb, u, norb, 0.0f, gmo_orth, norb);
    gdft_arena_free(mark);
    return 0;
}

int gdft_gmo_proj_add(const gdft_blas *blas, int64_t nao_g, int64_t nao_j, const int64_t *restrict map_idx,
    const float *restrict s_j, const float *restrict d_j, const float *restrict f_j, float alpha,
    float *restrict p_g) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !map_idx || !s_j || !d_j || !f_j || !p_g || nao_g <= 0 || nao_j <= 0)
        return -1;
    const float a = alpha > 0.0f ? alpha : 2.0f;
    const float alp = -0.25f * a;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nj2 = (size_t)(nao_j * nao_j);
    float *fd = gdft_take(nj2 * sizeof(float));
    float *fds = gdft_take(nj2 * sizeof(float));
    /* FDS = F_j * D_j * S_j; since F, D, S are symmetric, S_j * D_j * F_j = (FDS)^T */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_j, nao_j, nao_j, 1.0f, f_j, nao_j, d_j, nao_j, 0.0f, fd, nao_j);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao_j, nao_j, nao_j, 1.0f, fd, nao_j, s_j, nao_j, 0.0f, fds, nao_j);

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

int64_t gdft_gmo_find_group_lmos(const float *restrict pop, int64_t norb, int natm,
    const int8_t *restrict grp_mask, const int8_t *restrict bd_mask, const int8_t *restrict ba_mask,
    float thre_pop, float thre_b1, float thre_b2, int8_t *restrict is_grp) {
    if (!pop || !grp_mask || !is_grp || norb <= 0 || natm <= 0)
        return -1;
    const float tp = thre_pop > 0.0f ? thre_pop : 0.9f;
    const float tb1 = thre_b1 > 0.0f ? thre_b1 : 0.4f;
    const float tb2 = thre_b2 > 0.0f ? thre_b2 : 0.1f;
    int64_t count = 0;
    for (int64_t i = 0; i < norb; i++) {
        const float *row = pop + i * natm;
        float grp_sum = 0.0f, bd_sum = 0.0f, ba_sum = 0.0f;
        for (int a = 0; a < natm; a++) {
            const float pa = row[a];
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

double gdft_gmo_nn_intra(int natm, const float *restrict z, const float *restrict xyz) { /* api double */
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

double gdft_gmo_nn_inter(int natm_a, const float *restrict z_a, const float *restrict xyz_a, int natm_b,
    const float *restrict z_b, const float *restrict xyz_b) { /* api double */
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
