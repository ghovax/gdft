/* Fragment electronic coupling and charge-transfer integrals (DIPRO / Valeev-Bredas / Shimazaki). */
#include "../../include/gdft/gdft_coupling.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <string.h>

static void _strip_and_norm(const gdft_blas *blas, int64_t n, int64_t m, const double *restrict c_in,
    const double *restrict s_mon, const int8_t *restrict cap_mask, double *restrict c_out) {
    memcpy(c_out, c_in, (size_t)(n * m) * sizeof(double));
    if (!cap_mask)
        return;
    for (int64_t i = 0; i < n; i++) {
        if (cap_mask[i])
            memset(c_out + i * m, 0, (size_t)m * sizeof(double));
    }
    if (!s_mon)
        return;
    const gdft_mark mark = gdft_arena_mark();
    double *sc = gdft_take((size_t)(n * m) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, s_mon, n, c_out, m, 0.0, sc, m);
    for (int64_t j = 0; j < m; j++) {
        double norm2 = 0.0;
        for (int64_t i = 0; i < n; i++)
            norm2 += c_out[i * m + j] * sc[i * m + j];
        if (norm2 > 1.0e-12) {
            const double inv = 1.0 / sqrt(norm2);
            for (int64_t i = 0; i < n; i++)
                c_out[i * m + j] *= inv;
        }
    }
    gdft_arena_free(mark);
}

int gdft_coupling_dipro(const gdft_blas *blas, int64_t na, int64_t ma, const double *restrict ca,
    const double *restrict ea, const double *restrict sa, const int8_t *restrict cap_mask_a, int64_t nb, int64_t mb,
    const double *restrict cb, const double *restrict eb, const double *restrict sb, const int8_t *restrict cap_mask_b,
    int64_t nab, const double *restrict f_ab, const double *restrict s_ab, double *restrict h_out,
    double *restrict s_out, double *restrict jeff_out, double *restrict heff_out) {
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

    double *ca_w = gdft_take((size_t)(na * ma) * sizeof(double));
    double *cb_w = gdft_take((size_t)(nb * mb) * sizeof(double));
    _strip_and_norm(blas, na, ma, ca, sa, cap_mask_a, ca_w);
    _strip_and_norm(blas, nb, mb, cb, sb, cap_mask_b, cb_w);

    /* Build compact block-diagonal C_blk of shape (nab x mtot) skipping cap rows directly */
    double *c_blk = gdft_take_zeros((size_t)(nab * mtot) * sizeof(double));
    int64_t row = 0;
    for (int64_t i = 0; i < na; i++) {
        if (cap_mask_a && cap_mask_a[i])
            continue;
        memcpy(c_blk + row * mtot, ca_w + i * ma, (size_t)ma * sizeof(double));
        row++;
    }
    for (int64_t i = 0; i < nb; i++) {
        if (cap_mask_b && cap_mask_b[i])
            continue;
        memcpy(c_blk + row * mtot + ma, cb_w + i * mb, (size_t)mb * sizeof(double));
        row++;
    }
    (void)ntot;

    double *tmp = gdft_take((size_t)(nab * mtot) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nab, mtot, nab, 1.0, f_ab, nab, c_blk, mtot, 0.0, tmp, mtot);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mtot, mtot, nab, 1.0, c_blk, mtot, tmp, mtot, 0.0, h_out, mtot);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nab, mtot, nab, 1.0, s_ab, nab, c_blk, mtot, 0.0, tmp, mtot);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mtot, mtot, nab, 1.0, c_blk, mtot, tmp, mtot, 0.0, s_out, mtot);

    /* If monomer orbital energies are provided, enforce exact monomer diagonal blocks (matching lotus) */
    if (ea) {
        for (int64_t i = 0; i < ma; i++) {
            for (int64_t j = 0; j < ma; j++) {
                h_out[i * mtot + j] = (i == j) ? ea[i] : 0.0;
                s_out[i * mtot + j] = (i == j) ? 1.0 : 0.0;
            }
        }
    }
    if (eb) {
        for (int64_t i = 0; i < mb; i++) {
            for (int64_t j = 0; j < mb; j++) {
                h_out[(ma + i) * mtot + (ma + j)] = (i == j) ? eb[i] : 0.0;
                s_out[(ma + i) * mtot + (ma + j)] = (i == j) ? 1.0 : 0.0;
            }
        }
    }

    /* Pairwise Valeev-Bredas effective transfer integrals J_eff[i, j] */
    for (int64_t i = 0; i < ma; i++) {
        const double ei = h_out[i * mtot + i];
        for (int64_t j = 0; j < mb; j++) {
            const double ej = h_out[(ma + j) * mtot + (ma + j)];
            const double hij = h_out[i * mtot + (ma + j)];
            const double sij = s_out[i * mtot + (ma + j)];
            const double denom = 1.0 - sij * sij;
            jeff_out[i * mb + j] = fabs(denom) > 1.0e-12 ? (hij - 0.5 * (ei + ej) * sij) / denom : 0.0;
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
        double *v = gdft_take(mm * sizeof(double));
        double *vs = gdft_take(mm * sizeof(double));
        double *smh = gdft_take(mm * sizeof(double));
        double *t2 = gdft_take(mm * sizeof(double));
        for (int64_t k = 0; k < mtot; k++) {
            if (wd[k] <= 1.0e-10) {
                gdft_arena_free(mark);
                return -4;
            }
            const double inv_sq = (double)(1.0 / sqrt(wd[k]));
            for (int64_t j = 0; j < mtot; j++) {
                const double vj = (double)sd[k * mtot + j];
                v[k * mtot + j] = vj;
                vs[k * mtot + j] = vj * inv_sq;
            }
        }
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, mtot, mtot, mtot, 1.0, v, mtot, vs, mtot, 0.0, smh, mtot);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mtot, mtot, mtot, 1.0, smh, mtot, h_out, mtot, 0.0, t2, mtot);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mtot, mtot, mtot, 1.0, t2, mtot, smh, mtot, 0.0, heff_out, mtot);
    }

    gdft_arena_free(mark);
    return 0;
}

int64_t gdft_coupling_prune(int nfrag, const int64_t *restrict frag_nmo, const double *restrict h_in,
    const double *restrict s_in, double thresh, int8_t *restrict keep_mask, double *restrict h_out,
    double *restrict s_out) {
    if (!frag_nmo || !h_in || !s_in || !keep_mask || !h_out || !s_out || nfrag <= 0)
        return -1;
    const double cut = thresh > 0.0 ? thresh : 0.15;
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
            if (fabs(s_in[i * ntot + j]) > cut) {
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
