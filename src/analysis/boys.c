/* Foster-Boys orbital localization and Mulliken bond assignment. */
#include "../../include/gdft/gdft_boys.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include <math.h>
#include <string.h>

int gdft_boys_localize(const gdft_blas *blas, int64_t nao, int64_t norb, const float *restrict cmo_in,
    const float *restrict dip_ao, int maxiter, float tol, float *restrict lmo_out, float *restrict u_out,
    float *restrict spread_out, int *restrict iters_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("norb", norb);
    if (!blas || !cmo_in || !dip_ao || !lmo_out || nao <= 0 || norb <= 0)
        return -1;
    const int lim = maxiter > 0 ? maxiter : 100;
    const float eps = tol > 0.0f ? tol : 1.0e-6f;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(nao * nao);
    const size_t mm = (size_t)(norb * norb);

    float *tmp = gdft_take((size_t)(nao * norb) * sizeof(float));
    float *dmo[3];
    for (int ax = 0; ax < 3; ax++) {
        dmo[ax] = gdft_take(mm * sizeof(float));
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0f, dip_ao + (size_t)ax * nn, nao, cmo_in, norb,
            0.0f, tmp, norb);
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, norb, norb, nao, 1.0f, cmo_in, norb, tmp, norb, 0.0f, dmo[ax], norb);
    }

    float *u = gdft_take_zeros(mm * sizeof(float));
    for (int64_t i = 0; i < norb; i++)
        u[i * norb + i] = 1.0f;

    int converged = (norb <= 1);
    int it = 0;
    for (it = 0; it < lim && !converged; it++) {
        float max_s = 0.0f;
        for (int64_t i = 0; i < norb; i++) {
            for (int64_t j = i + 1; j < norb; j++) {
                float a_ij = 0.0f, b_ij = 0.0f;
                for (int ax = 0; ax < 3; ax++) {
                    const float *dm = dmo[ax];
                    const float dii = dm[i * norb + i];
                    const float djj = dm[j * norb + j];
                    const float dij = dm[i * norb + j];
                    const float diff = dii - djj;
                    a_ij += dij * dij - 0.25f * diff * diff;
                    b_ij += dij * diff;
                }
                if (fabsf(b_ij) < 1.0e-12f && a_ij <= 0.0f)
                    continue;
                const float theta = 0.25f * atan2f(b_ij, -a_ij);
                const float s = sinf(theta);
                const float c = cosf(theta);
                if (fabsf(s) > max_s)
                    max_s = fabsf(s);
                if (fabsf(s) < 1.0e-10f)
                    continue;
                /* Update MO dipole matrices: D' = R^T D R */
                for (int ax = 0; ax < 3; ax++) {
                    float *dm = dmo[ax];
                    const float dii = dm[i * norb + i];
                    const float djj = dm[j * norb + j];
                    const float dij = dm[i * norb + j];
                    const float c2 = c * c, s2 = s * s, cs2 = 2.0f * c * s;
                    for (int64_t k = 0; k < norb; k++) {
                        if (k == i || k == j)
                            continue;
                        const float dki = dm[k * norb + i];
                        const float dkj = dm[k * norb + j];
                        const float ni = c * dki + s * dkj;
                        const float nj = -s * dki + c * dkj;
                        dm[k * norb + i] = dm[i * norb + k] = ni;
                        dm[k * norb + j] = dm[j * norb + k] = nj;
                    }
                    dm[i * norb + i] = c2 * dii + s2 * djj + cs2 * dij;
                    dm[j * norb + j] = s2 * dii + c2 * djj - cs2 * dij;
                    dm[i * norb + j] = dm[j * norb + i] = (c2 - s2) * dij + c * s * (djj - dii);
                }
                /* Accumulate rotation matrix U' = U R */
                for (int64_t k = 0; k < norb; k++) {
                    const float uki = u[k * norb + i];
                    const float ukj = u[k * norb + j];
                    u[k * norb + i] = c * uki + s * ukj;
                    u[k * norb + j] = -s * uki + c * ukj;
                }
            }
        }
        if (max_s < eps) {
            converged = 1;
            it++;
            break;
        }
    }

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, norb, 1.0f, cmo_in, norb, u, norb, 0.0f, lmo_out, norb);
    if (u_out)
        memcpy(u_out, u, mm * sizeof(float));
    if (spread_out) {
        float lval = 0.0f;
        for (int64_t i = 0; i < norb; i++) {
            for (int ax = 0; ax < 3; ax++) {
                const float d = dmo[ax][i * norb + i];
                lval += d * d;
            }
        }
        *spread_out = lval;
    }
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return converged ? 0 : 1;
}

int gdft_boys_mulliken_pop(const gdft_blas *blas, int64_t nao, int64_t norb, int natm,
    const int64_t *restrict ao_atm, const float *restrict mo, const float *restrict ovlp,
    float *restrict pop_out) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !ao_atm || !mo || !ovlp || !pop_out || nao <= 0 || norb <= 0 || natm <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    float *sc = gdft_take((size_t)(nao * norb) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0f, ovlp, nao, mo, norb, 0.0f, sc, norb);
    memset(pop_out, 0, (size_t)(norb * natm) * sizeof(float));
    for (int64_t mu = 0; mu < nao; mu++) {
        const int64_t a = ao_atm[mu];
        if (a < 0 || a >= natm)
            continue;
        const float *cm = mo + mu * norb;
        const float *sm = sc + mu * norb;
        for (int64_t i = 0; i < norb; i++)
            pop_out[i * natm + a] += cm[i] * sm[i];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_boys_assign_bonds(const float *restrict pop, int64_t norb, int natm, float thresh, int max_centers,
    int *restrict ncenters, int *restrict centers) {
    if (!pop || !ncenters || !centers || norb <= 0 || natm <= 0 || max_centers <= 0)
        return -1;
    const float cut = thresh > 0.0f ? thresh : 0.2f;
    for (int64_t i = 0; i < norb; i++) {
        const float *row = pop + i * natm;
        int *dst = centers + i * max_centers;
        int n = 0;
        for (int a = 0; a < natm; a++) {
            const float pa = row[a];
            if (pa < cut)
                continue;
            /* Insert sorted by descending population */
            int pos = n < max_centers ? n : max_centers - 1;
            if (n == max_centers && pa <= row[dst[pos]])
                continue;
            if (n < max_centers)
                n++;
            while (pos > 0 && pa > row[dst[pos - 1]]) {
                dst[pos] = dst[pos - 1];
                pos--;
            }
            dst[pos] = a;
        }
        ncenters[i] = n;
        for (int k = n; k < max_centers; k++)
            dst[k] = -1;
    }
    return 0;
}
