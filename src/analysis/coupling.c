/* Fragment electronic coupling and charge-transfer integrals (DIPRO / Valeev-Bredas / Shimazaki). */
#include "../../include/gdft/gdft_coupling.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <string.h>

static void _strip_and_norm(const gdft_blas *blas, int64_t n, int64_t m, const float *restrict c_in,
    const float *restrict s_mon, const int8_t *restrict cap_mask, float *restrict c_out) {
    memcpy(c_out, c_in, (size_t)(n * m) * sizeof(float));
    if (!cap_mask)
        return;
    for (int64_t i = 0; i < n; i++) {
        if (cap_mask[i])
            memset(c_out + i * m, 0, (size_t)m * sizeof(float));
    }
    if (!s_mon)
        return;
    const gdft_mark mark = gdft_arena_mark();
    float *sc = gdft_take((size_t)(n * m) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0f, s_mon, n, c_out, m, 0.0f, sc, m);
    for (int64_t j = 0; j < m; j++) {
        float norm2 = 0.0f;
        for (int64_t i = 0; i < n; i++)
            norm2 += c_out[i * m + j] * sc[i * m + j];
        if (norm2 > 1.0e-12f) {
            const float inv = 1.0f / sqrtf(norm2);
            for (int64_t i = 0; i < n; i++)
                c_out[i * m + j] *= inv;
        }
    }
    gdft_arena_free(mark);
}

int gdft_coupling_dipro(const gdft_blas *blas, int64_t na, int64_t ma, const float *restrict ca,
    const float *restrict ea, const float *restrict sa, const int8_t *restrict cap_mask_a, int64_t nb, int64_t mb,
    const float *restrict cb, const float *restrict eb, const float *restrict sb, const int8_t *restrict cap_mask_b,
    int64_t nab, const float *restrict f_ab, const float *restrict s_ab, float *restrict h_out,
    float *restrict s_out, float *restrict jeff_out, float *restrict heff_out) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !ca || !cb || !f_ab || !s_ab || !h_out || !s_out || !jeff_out || na <= 0 || ma <= 0 || nb <= 0
        || mb <= 0 || nab <= 0)
        return -1;
    int64_t keep_a = 0, keep_b = 0;
    for (int64_t i = 0; i < na; i++)
        keep_a += (!cap_mask_a || !cap_mask_a[i]) ? 1 : 0;
    for (int64_t i = 0; i < nb; i++)
        keep_b += (!cap_mask_b || !cap_mask_b[i]) ? 1 : 0;
    if (keep_a + keep_b != nab)
        return -2;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t ntot = na + nb;
    const int64_t mtot = ma + mb;

    float *ca_w = gdft_take((size_t)(na * ma) * sizeof(float));
    float *cb_w = gdft_take((size_t)(nb * mb) * sizeof(float));
    _strip_and_norm(blas, na, ma, ca, sa, cap_mask_a, ca_w);
    _strip_and_norm(blas, nb, mb, cb, sb, cap_mask_b, cb_w);

    /* Build compact block-diagonal C_blk of shape (nab x mtot) skipping cap rows directly */
    float *c_blk = gdft_take_zeros((size_t)(nab * mtot) * sizeof(float));
    int64_t row = 0;
    for (int64_t i = 0; i < na; i++) {
        if (cap_mask_a && cap_mask_a[i])
            continue;
        memcpy(c_blk + row * mtot, ca_w + i * ma, (size_t)ma * sizeof(float));
        row++;
    }
    for (int64_t i = 0; i < nb; i++) {
        if (cap_mask_b && cap_mask_b[i])
            continue;
        memcpy(c_blk + row * mtot + ma, cb_w + i * mb, (size_t)mb * sizeof(float));
        row++;
    }
    (void)ntot;

    float *tmp = gdft_take((size_t)(nab * mtot) * sizeof(float));
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nab, mtot, nab, 1.0f, f_ab, nab, c_blk, mtot, 0.0f, tmp, mtot);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, mtot, mtot, nab, 1.0f, c_blk, mtot, tmp, mtot, 0.0f, h_out, mtot);

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nab, mtot, nab, 1.0f, s_ab, nab, c_blk, mtot, 0.0f, tmp, mtot);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, mtot, mtot, nab, 1.0f, c_blk, mtot, tmp, mtot, 0.0f, s_out, mtot);

    /* If monomer orbital energies are provided, enforce exact monomer diagonal blocks (matching lotus) */
    if (ea) {
        for (int64_t i = 0; i < ma; i++) {
            for (int64_t j = 0; j < ma; j++) {
                h_out[i * mtot + j] = (i == j) ? ea[i] : 0.0f;
                s_out[i * mtot + j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }
    if (eb) {
        for (int64_t i = 0; i < mb; i++) {
            for (int64_t j = 0; j < mb; j++) {
                h_out[(ma + i) * mtot + (ma + j)] = (i == j) ? eb[i] : 0.0f;
                s_out[(ma + i) * mtot + (ma + j)] = (i == j) ? 1.0f : 0.0f;
            }
        }
    }

    /* Pairwise Valeev-Bredas effective transfer integrals J_eff[i, j] */
    for (int64_t i = 0; i < ma; i++) {
        const float ei = h_out[i * mtot + i];
        for (int64_t j = 0; j < mb; j++) {
            const float ej = h_out[(ma + j) * mtot + (ma + j)];
            const float hij = h_out[i * mtot + (ma + j)];
            const float sij = s_out[i * mtot + (ma + j)];
            const float denom = 1.0f - sij * sij;
            jeff_out[i * mb + j] = fabsf(denom) > 1.0e-12f ? (hij - 0.5f * (ei + ej) * sij) / denom : 0.0f;
        }
    }

    /* Optional full multi-orbital Lowdin effective Hamiltonian H_eff = S^(-1/2) H S^(-1/2) */
    if (heff_out) {
        const size_t mm = (size_t)(mtot * mtot);
        double *sd = gdft_take(mm * sizeof(double)); /* double eigh for Lowdin S^(-1/2) */
        double *wd = gdft_take((size_t)mtot * sizeof(double)); /* double eigh for Lowdin S^(-1/2) */
        for (size_t idx = 0; idx < mm; idx++)
            sd[idx] = (double)s_out[idx]; /* double eigh for Lowdin S^(-1/2) */
        if (gdft_eigh(blas, mtot, sd, wd) != 0) {
            gdft_arena_free(mark);
            return -3;
        }
        float *v = gdft_take(mm * sizeof(float));
        float *vs = gdft_take(mm * sizeof(float));
        float *smh = gdft_take(mm * sizeof(float));
        float *t2 = gdft_take(mm * sizeof(float));
        for (int64_t k = 0; k < mtot; k++) {
            if (wd[k] <= 1.0e-10) {
                gdft_arena_free(mark);
                return -4;
            }
            const float inv_sq = (float)(1.0 / sqrt(wd[k]));
            for (int64_t j = 0; j < mtot; j++) {
                const float vj = (float)sd[k * mtot + j];
                v[k * mtot + j] = vj;
                vs[k * mtot + j] = vj * inv_sq;
            }
        }
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, mtot, mtot, mtot, 1.0f, v, mtot, vs, mtot, 0.0f, smh, mtot);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mtot, mtot, mtot, 1.0f, smh, mtot, h_out, mtot, 0.0f, t2, mtot);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mtot, mtot, mtot, 1.0f, t2, mtot, smh, mtot, 0.0f, heff_out, mtot);
    }

    gdft_arena_free(mark);
    return 0;
}

int64_t gdft_coupling_prune(int nfrag, const int64_t *restrict frag_nmo, const float *restrict h_in,
    const float *restrict s_in, float thresh, int8_t *restrict keep_mask, float *restrict h_out,
    float *restrict s_out) {
    if (!frag_nmo || !h_in || !s_in || !keep_mask || !h_out || !s_out || nfrag <= 0)
        return -1;
    const float cut = thresh > 0.0f ? thresh : 0.15f;
    int64_t ntot = 0;
    for (int f = 0; f < nfrag; f++) {
        if (frag_nmo[f] < 0)
            return -1;
        ntot += frag_nmo[f];
    }
    if (ntot <= 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    int *orb_frag = gdft_take((size_t)ntot * sizeof(int));
    int64_t pos = 0;
    for (int f = 0; f < nfrag; f++) {
        for (int64_t k = 0; k < frag_nmo[f]; k++)
            orb_frag[pos++] = f;
    }

    for (int64_t i = 0; i < ntot; i++)
        keep_mask[i] = 1;

    for (int64_t i = 0; i < ntot; i++) {
        for (int64_t j = i + 1; j < ntot; j++) {
            if (orb_frag[i] == orb_frag[j])
                continue;
            if (fabsf(s_in[i * ntot + j]) > cut) {
                keep_mask[i] = 0;
                keep_mask[j] = 0;
            }
        }
    }

    int64_t nkept = 0;
    for (int64_t i = 0; i < ntot; i++)
        nkept += keep_mask[i] ? 1 : 0;

    int64_t r = 0;
    for (int64_t i = 0; i < ntot; i++) {
        if (!keep_mask[i])
            continue;
        int64_t c = 0;
        for (int64_t j = 0; j < ntot; j++) {
            if (!keep_mask[j])
                continue;
            h_out[r * nkept + c] = h_in[i * ntot + j];
            s_out[r * nkept + c] = s_in[i * ntot + j];
            c++;
        }
        r++;
    }
    gdft_arena_free(mark);
    return nkept;
}
