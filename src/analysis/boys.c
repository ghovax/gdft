/* Foster-Boys orbital localization and Mulliken bond assignment. */
#include "../../include/gdft/gdft_boys.h"
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include <math.h>
#include <string.h>

int gdft_boys_localize(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict cmo_in,
    const double *restrict dip_ao, int maxiter, double tol, double *restrict lmo_out, double *restrict u_out,
    double *restrict spread_out, int *restrict iters_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("norb", norb);
    if (!blas || !cmo_in || !dip_ao || !lmo_out || nao <= 0 || norb <= 0)
        return -1;
    const int lim = maxiter > 0 ? maxiter : 400;
    const double eps = tol > 0.0 ? tol : 1.0e-7;
    const double skip_s = eps * 1.0e-3 < 1.0e-12 ? eps * 1.0e-3 : 1.0e-12;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(nao * nao);
    const size_t mm = (size_t)(norb * norb);

    double *tmp = gdft_take((size_t)(nao * norb) * sizeof(double));
    double *dmo[3];
    for (int ax = 0; ax < 3; ax++) {
        dmo[ax] = gdft_take(mm * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0, dip_ao + (size_t)ax * nn, nao, cmo_in, norb,
            0.0, tmp, norb);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, norb, norb, nao, 1.0, cmo_in, norb, tmp, norb, 0.0, dmo[ax], norb);
    }

    double *u = gdft_take_zeros(mm * sizeof(double));
    for (int64_t i = 0; i < norb; i++)
        u[i * norb + i] = 1.0;

    int converged = (norb <= 1);
    int it = 0;
    double prev_l = 0.0;
    for (int64_t i = 0; i < norb; i++)
        for (int ax = 0; ax < 3; ax++) {
            const double d = dmo[ax][i * norb + i];
            prev_l += d * d;
        }
    for (it = 0; it < lim && !converged; it++) {
        double max_s = 0.0;
        for (int64_t i = 0; i < norb; i++) {
            for (int64_t j = i + 1; j < norb; j++) {
                double a_ij = 0.0, b_ij = 0.0;
                for (int ax = 0; ax < 3; ax++) {
                    const double *dm = dmo[ax];
                    const double dii = dm[i * norb + i];
                    const double djj = dm[j * norb + j];
                    const double dij = dm[i * norb + j];
                    const double diff = dii - djj;
                    a_ij += dij * dij - 0.25 * diff * diff;
                    b_ij += dij * diff;
                }
                if (fabs(b_ij) < 1.0e-14 && a_ij <= 0.0)
                    continue;
                const double theta = 0.25 * atan2(b_ij, -a_ij);
                const double s = sin(theta);
                const double c = cos(theta);
                if (fabs(s) > max_s)
                    max_s = fabs(s);
                if (fabs(s) < skip_s)
                    continue;
                /* Update MO dipole matrices: D' = R^T D R */
                for (int ax = 0; ax < 3; ax++) {
                    double *dm = dmo[ax];
                    const double dii = dm[i * norb + i];
                    const double djj = dm[j * norb + j];
                    const double dij = dm[i * norb + j];
                    const double c2 = c * c, s2 = s * s, cs2 = 2.0 * c * s;
                    for (int64_t k = 0; k < norb; k++) {
                        if (k == i || k == j)
                            continue;
                        const double dki = dm[k * norb + i];
                        const double dkj = dm[k * norb + j];
                        const double ni = c * dki + s * dkj;
                        const double nj = -s * dki + c * dkj;
                        dm[k * norb + i] = dm[i * norb + k] = ni;
                        dm[k * norb + j] = dm[j * norb + k] = nj;
                    }
                    dm[i * norb + i] = c2 * dii + s2 * djj + cs2 * dij;
                    dm[j * norb + j] = s2 * dii + c2 * djj - cs2 * dij;
                    dm[i * norb + j] = dm[j * norb + i] = (c2 - s2) * dij + c * s * (djj - dii);
                }
                /* Accumulate rotation matrix U' = U R */
                for (int64_t k = 0; k < norb; k++) {
                    const double uki = u[k * norb + i];
                    const double ukj = u[k * norb + j];
                    u[k * norb + i] = c * uki + s * ukj;
                    u[k * norb + j] = -s * uki + c * ukj;
                }
            }
        }
        double cur_l = 0.0;
        for (int64_t i = 0; i < norb; i++)
            for (int ax = 0; ax < 3; ax++) {
                const double d = dmo[ax][i * norb + i];
                cur_l += d * d;
            }
        const double dl = fabs(cur_l - prev_l);
        prev_l = cur_l;
        if (max_s < eps || (max_s < 1.0e-4 && dl <= 1.0e-13 * (1.0 + cur_l))) {
            converged = 1;
            it++;
            break;
        }
    }

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, norb, 1.0, cmo_in, norb, u, norb, 0.0, lmo_out, norb);
    if (u_out)
        memcpy(u_out, u, mm * sizeof(double));
    if (spread_out) {
        double lval = 0.0;
        for (int64_t i = 0; i < norb; i++) {
            for (int ax = 0; ax < 3; ax++) {
                const double d = dmo[ax][i * norb + i];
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
    const int64_t *restrict ao_atm, const double *restrict mo, const double *restrict ovlp,
    double *restrict pop_out) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !ao_atm || !mo || !ovlp || !pop_out || nao <= 0 || norb <= 0 || natm <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *sc = gdft_take((size_t)(nao * norb) * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0, ovlp, nao, mo, norb, 0.0, sc, norb);
    memset(pop_out, 0, (size_t)(norb * natm) * sizeof(double));
    for (int64_t mu = 0; mu < nao; mu++) {
        const int64_t a = ao_atm[mu];
        if (a < 0 || a >= natm)
            continue;
        const double *cm = mo + mu * norb;
        const double *sm = sc + mu * norb;
        for (int64_t i = 0; i < norb; i++)
            pop_out[i * natm + a] += cm[i] * sm[i];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_boys_assign_bonds(const double *restrict pop, int64_t norb, int natm, double thresh, int max_centers,
    int *restrict ncenters, int *restrict centers) {
    if (!pop || !ncenters || !centers || norb <= 0 || natm <= 0 || max_centers <= 0)
        return -1;
    const double cut = thresh > 0.0 ? thresh : 0.2;
    for (int64_t i = 0; i < norb; i++) {
        const double *row = pop + i * natm;
        int *dst = centers + i * max_centers;
        int n = 0;
        for (int a = 0; a < natm; a++) {
            const double pa = row[a];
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

int gdft_boys_centers(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict mo,
    const double *restrict dip_ao, double *restrict centers_out) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !mo || !dip_ao || !centers_out || nao <= 0 || norb <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(nao * nao);
    double *tmp = gdft_take((size_t)(nao * norb) * sizeof(double));
    memset(centers_out, 0, (size_t)(norb * 3) * sizeof(double));
    for (int ax = 0; ax < 3; ax++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0, dip_ao + (size_t)ax * nn, nao, mo, norb,
            0.0, tmp, norb);
        for (int64_t mu = 0; mu < nao; mu++) {
            const double *cm = mo + mu * norb;
            const double *tm = tmp + mu * norb;
            for (int64_t i = 0; i < norb; i++)
                centers_out[i * 3 + ax] += cm[i] * tm[i];
        }
    }
    gdft_arena_free(mark);
    return 0;
}
