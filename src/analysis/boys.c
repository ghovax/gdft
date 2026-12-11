#ifdef _OPENMP
#include <omp.h>
#endif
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
    const int lim = maxiter > 0 ? maxiter : 512;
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
    int it = 0, flat_cnt = 0;
    double prev_l = 0.0;
    for (int64_t i = 0; i < norb; i++)
        for (int ax = 0; ax < 3; ax++) {
            const double d = dmo[ax][i * norb + i];
            prev_l += d * d;
        }
    const int64_t m_even = (norb + 1) & ~(int64_t)1;
    const int64_t half_m = m_even / 2;
    int64_t *rr_idx = gdft_take((size_t)m_even * sizeof(int64_t));
    int64_t *rr_pi = gdft_take((size_t)half_m * sizeof(int64_t));
    int64_t *rr_pj = gdft_take((size_t)half_m * sizeof(int64_t));
    double *rr_c = gdft_take((size_t)half_m * sizeof(double));
    double *rr_s = gdft_take((size_t)half_m * sizeof(double));
    for (it = 0; it < lim && !converged; it++) {
        double max_s = 0.0;
        for (int64_t q = 0; q < m_even; q++)
            rr_idx[q] = q;
        for (int64_t rd = 0; rd < m_even - 1; rd++) {
            int64_t npairs = 0;
            for (int64_t k = 0; k < half_m; k++) {
                int64_t i = rr_idx[k], j = rr_idx[m_even - 1 - k];
                if (i < norb && j < norb) {
                    if (i > j) { int64_t sw = i; i = j; j = sw; }
                    rr_pi[npairs] = i; rr_pj[npairs] = j;
                    npairs++;
                }
            }
            double rd_max_s = 0.0;
            for (int64_t p_id = 0; p_id < npairs; p_id++) {
                const int64_t i = rr_pi[p_id], j = rr_pj[p_id];
                double a_ij = 0.0, b_ij = 0.0;
                for (int ax = 0; ax < 3; ax++) {
                    const double *dm = dmo[ax];
                    const double diff = dm[i * norb + i] - dm[j * norb + j];
                    const double dij = dm[i * norb + j];
                    a_ij += dij * dij - 0.25 * diff * diff;
                    b_ij += dij * diff;
                }
                if ((fabs(b_ij) < 1.0e-14 && a_ij <= 0.0) || (fabs(b_ij) < 1.0e-13 && fabs(a_ij) < 1.0e-13)) {
                    rr_c[p_id] = 1.0; rr_s[p_id] = 0.0;
                } else {
                    const double theta = 0.25 * atan2(b_ij, -a_ij);
                    const double sv = sin(theta);
                    if (fabs(sv) > rd_max_s) rd_max_s = fabs(sv);
                    if (fabs(sv) < skip_s) {
                        rr_c[p_id] = 1.0; rr_s[p_id] = 0.0;
                    } else {
                        rr_c[p_id] = cos(theta); rr_s[p_id] = sv;
                    }
                }
            }
            if (rd_max_s > max_s) max_s = rd_max_s;
            /* Apply column rotations D = D R and U = U R across disjoint pairs */
            for (int64_t p_id = 0; p_id < npairs; p_id++) {
                const double s_v = rr_s[p_id];
                if (s_v == 0.0) continue;
                const double c_v = rr_c[p_id];
                const int64_t i = rr_pi[p_id], j = rr_pj[p_id];
                for (int ax = 0; ax < 3; ax++) {
                    double *dm = dmo[ax];
                    for (int64_t k = 0; k < norb; k++) {
                        const double dki = dm[k * norb + i], dkj = dm[k * norb + j];
                        dm[k * norb + i] = c_v * dki + s_v * dkj;
                        dm[k * norb + j] = -s_v * dki + c_v * dkj;
                    }
                }
                for (int64_t k = 0; k < norb; k++) {
                    const double uki = u[k * norb + i], ukj = u[k * norb + j];
                    u[k * norb + i] = c_v * uki + s_v * ukj;
                    u[k * norb + j] = -s_v * uki + c_v * ukj;
                }
            }
            /* Apply row rotations D = R^T D across disjoint pairs */
            for (int64_t p_id = 0; p_id < npairs; p_id++) {
                const double s_v = rr_s[p_id];
                if (s_v == 0.0) continue;
                const double c_v = rr_c[p_id];
                const int64_t i = rr_pi[p_id], j = rr_pj[p_id];
                for (int ax = 0; ax < 3; ax++) {
                    double *dm = dmo[ax];
                    for (int64_t k = 0; k < norb; k++) {
                        const double dik = dm[i * norb + k], djk = dm[j * norb + k];
                        dm[i * norb + k] = c_v * dik + s_v * djk;
                        dm[j * norb + k] = -s_v * dik + c_v * djk;
                    }
                }
            }
            const int64_t last = rr_idx[m_even - 1];
            for (int64_t q = m_even - 1; q >= 2; q--) rr_idx[q] = rr_idx[q - 1];
            rr_idx[1] = last;
        }
        double cur_l = 0.0;
        for (int64_t i = 0; i < norb; i++)
            for (int ax = 0; ax < 3; ax++) {
                const double d = dmo[ax][i * norb + i];
                cur_l += d * d;
            }
        const double dl = fabs(cur_l - prev_l);
        prev_l = cur_l;
        if (dl <= 1.0e-11 * (1.0 + cur_l))
            flat_cnt++;
        else
            flat_cnt = 0;
        if (max_s < eps || (max_s < 1.0e-4 && dl <= 1.0e-13 * (1.0 + cur_l)) || flat_cnt >= 3) {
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

/* Pair-screened sparse O(N) Foster-Boys localization with exact full off-diagonal dmo[ax][k, i/j] updates. */
int gdft_boys_localize_sparse(const gdft_blas *blas, int64_t nao, int64_t norb, const double *restrict cmo_in,
    const double *restrict dip_ao, double pair_tol, int maxiter, double tol, double *restrict lmo_out,
    double *restrict u_out, double *restrict spread_out, int *restrict iters_out) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !cmo_in || !dip_ao || !lmo_out || nao <= 0 || norb <= 0)
        return -1;
    const int lim = maxiter > 0 ? maxiter : 512;
    const double eps = tol > 0.0 ? tol : 1.0e-7;
    const double ptol = pair_tol > 0.0 ? pair_tol : 1.0e-10;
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
    int it = 0, flat_cnt = 0;
    double prev_l = 0.0;
    for (int64_t i = 0; i < norb; i++)
        for (int ax = 0; ax < 3; ax++) {
            const double d = dmo[ax][i * norb + i];
            prev_l += d * d;
        }

    /* O(N) spatial hash cell list over orbital centers (zero O(N^2) pair allocation). */
    int64_t nbuck = 128;
    while (nbuck < 2 * norb && nbuck < (1LL << 26))
        nbuck <<= 1;
    const int64_t mask = nbuck - 1;
    const double inv_cw = 1.0 / 8.0; /* 8 bohr cell width; 27 neighbor cells cover <= 16 bohr */
    int64_t *head = gdft_take((size_t)nbuck * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)norb * sizeof(int64_t));
    int64_t *cx = gdft_take((size_t)norb * sizeof(int64_t));
    int64_t *cy = gdft_take((size_t)norb * sizeof(int64_t));
    int64_t *cz = gdft_take((size_t)norb * sizeof(int64_t));
    if (!head || !next || !cx || !cy || !cz) {
        gdft_arena_free(mark);
        return -1;
    }

    for (it = 0; it < lim && !converged; it++) {
        double max_s = 0.0;
        {
            for (int64_t b = 0; b < nbuck; b++)
                head[b] = -1;
            for (int64_t i = 0; i < norb; i++) {
                const int64_t gx = (int64_t)floor(dmo[0][i * norb + i] * inv_cw);
                const int64_t gy = (int64_t)floor(dmo[1][i * norb + i] * inv_cw);
                const int64_t gz = (int64_t)floor(dmo[2][i * norb + i] * inv_cw);
                cx[i] = gx;
                cy[i] = gy;
                cz[i] = gz;
                const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)mask;
                next[i] = head[h];
                head[h] = i;
            }
            for (int64_t i = 0; i < norb; i++) {
                const int64_t gx = cx[i], gy = cy[i], gz = cz[i];
                for (int64_t dx = -1; dx <= 1; dx++) {
                    const int64_t nx = gx + dx;
                    for (int64_t dy = -1; dy <= 1; dy++) {
                        const int64_t ny = gy + dy;
                        for (int64_t dz = -1; dz <= 1; dz++) {
                            const int64_t nz = gz + dz;
                            const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)mask;
                            for (int64_t j = head[h]; j >= 0; j = next[j]) {
                                if (j <= i || cx[j] != nx || cy[j] != ny || cz[j] != nz)
                                    continue;
                                double d2 = 0.0;
                                for (int ax = 0; ax < 3; ax++) {
                                    const double dij = dmo[ax][i * norb + j];
                                    d2 += dij * dij;
                                }
                                if (d2 < ptol * ptol)
                                    continue;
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
                                const double s = sin(theta), c = cos(theta);
                                if (fabs(s) > max_s)
                                    max_s = fabs(s);
                                if (fabs(s) < skip_s)
                                    continue;
                                for (int ax = 0; ax < 3; ax++) {
                                    double *dm = dmo[ax];
                                    const double dii = dm[i * norb + i], djj = dm[j * norb + j], dij = dm[i * norb + j];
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
                                for (int64_t k = 0; k < norb; k++) {
                                    const double uki = u[k * norb + i];
                                    const double ukj = u[k * norb + j];
                                    u[k * norb + i] = c * uki + s * ukj;
                                    u[k * norb + j] = -s * uki + c * ukj;
                                }
                            }
                        }
                    }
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
        if (dl <= 1.0e-11 * (1.0 + cur_l))
            flat_cnt++;
        else
            flat_cnt = 0;
        if (max_s < eps || (max_s < 1.0e-4 && dl <= 1.0e-13 * (1.0 + cur_l)) || flat_cnt >= 3) {
            converged = 1;
            it++;
            break;
        }
    }

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, norb, 1.0, cmo_in, norb, u, norb, 0.0, lmo_out, norb);
    if (u_out)
        memcpy(u_out, u, mm * sizeof(double));
    if (spread_out)
        *spread_out = prev_l;
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return converged ? 0 : 1;
}

/* Pipek-Mezey / IBO orbital localization maximizing sum_i sum_A (Q_ii^A)^2. */
static inline int ibo_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    while ((x & 1ULL) == 0ULL) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static void ibo_rot_pair(int64_t nao, int natm, int nwords, const int64_t *atm_off,
    double c, double s, double *ci, double *sci, double *cj, double *scj,
    double *qi, double *qj, double *sum_i2, double *sum_j2, uint64_t *mi, uint64_t *mj) {
    const double sup_cut = 1e-28;
    const double q_cut = 1e-14;
    for (int w = 0; w < nwords; w++) {
        uint64_t u = mi[w] | mj[w];
        while (u) {
            const int bit = ibo_ctz64(u);
            u &= u - 1ULL;
            const int a = (w << 6) + bit;
            if (a >= natm)
                break;
            const int64_t p0 = atm_off[a], p1 = atm_off[a + 1];
            double qii = 0.0, qjj = 0.0, ni = 0.0, nj = 0.0;
            for (int64_t p = p0; p < p1; p++) {
                const double cip = ci[p], cjp = cj[p];
                const double sip = sci[p], sjp = scj[p];
                const double nci = c * cip + s * cjp;
                const double ncj = -s * cip + c * cjp;
                const double nsi = c * sip + s * sjp;
                const double nsj = -s * sip + c * sjp;
                ci[p] = nci;
                cj[p] = ncj;
                sci[p] = nsi;
                scj[p] = nsj;
                qii += nci * nsi;
                qjj += ncj * nsj;
                ni += nci * nci + nsi * nsi;
                nj += ncj * ncj + nsj * nsj;
            }
            const double old_i = qi[a], old_j = qj[a];
            qi[a] = qii;
            qj[a] = qjj;
            *sum_i2 += qii * qii - old_i * old_i;
            *sum_j2 += qjj * qjj - old_j * old_j;
            const uint64_t mask = 1ULL << bit;
            if (ni > sup_cut || fabs(qii) > q_cut)
                mi[w] |= mask;
            else
                mi[w] &= ~mask;
            if (nj > sup_cut || fabs(qjj) > q_cut)
                mj[w] |= mask;
            else
                mj[w] &= ~mask;
        }
    }
    (void)nao;
}

int gdft_ibo_localize(const gdft_blas *blas, int64_t nao, int64_t norb, int natm, const int64_t *restrict ao_atm,
    const double *restrict cmo_in, const double *restrict ovlp, int maxiter, double tol, double *restrict lmo_out,
    double *restrict u_out, double *restrict spread_out, int *restrict iters_out) {
    GDFT_SPAN_FN("analysis");
    if (!blas || !ao_atm || !cmo_in || !ovlp || !lmo_out || nao <= 0 || norb <= 0 || natm <= 0)
        return -1;
    const int lim = maxiter > 0 ? maxiter : 512;
    const double eps = tol > 0.0 ? tol : 1.0e-7;
    const gdft_mark mark = gdft_arena_mark();
    const size_t mm = (size_t)(norb * norb);
    const int nwords = (natm + 63) / 64;

    double *sc = gdft_take((size_t)(nao * norb) * sizeof(double));
    int64_t *atm_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int64_t));
    int64_t *atm_cur = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *atm_ao = gdft_take((size_t)nao * sizeof(int64_t));
    double *c_loc = gdft_take_zeros((size_t)(norb * nao) * sizeof(double));
    double *sc_loc = gdft_take_zeros((size_t)(norb * nao) * sizeof(double));
    double *qii_a = gdft_take_zeros((size_t)(norb * natm) * sizeof(double));
    double *sum_q2 = gdft_take_zeros((size_t)norb * sizeof(double));
    uint64_t *masks = gdft_take_zeros((size_t)(norb * nwords) * sizeof(uint64_t));
    double *u = u_out ? gdft_take_zeros(mm * sizeof(double)) : NULL;
    if (!sc || !atm_off || !atm_cur || !atm_ao || !c_loc || !sc_loc || !qii_a || !sum_q2 || !masks || (u_out && !u)) {
        gdft_arena_free(mark);
        return -1;
    }

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, norb, nao, 1.0, ovlp, nao, cmo_in, norb, 0.0, sc, norb);

    for (int64_t mu = 0; mu < nao; mu++) {
        const int64_t a = ao_atm[mu];
        if (a >= 0 && a < natm)
            atm_off[a + 1]++;
    }
    for (int a = 0; a < natm; a++)
        atm_off[a + 1] += atm_off[a];
    for (int64_t mu = 0; mu < nao; mu++) {
        const int64_t a = ao_atm[mu];
        if (a >= 0 && a < natm)
            atm_ao[atm_off[a] + atm_cur[a]++] = mu;
    }

    for (int64_t i = 0; i < norb; i++) {
        double *ci = c_loc + i * nao;
        double *sci = sc_loc + i * nao;
        double *qi = qii_a + i * natm;
        uint64_t *mi = masks + i * nwords;
        double s2 = 0.0;
        for (int a = 0; a < natm; a++) {
            const int64_t p0 = atm_off[a], p1 = atm_off[a + 1];
            double q = 0.0, nrm = 0.0;
            for (int64_t p = p0; p < p1; p++) {
                const int64_t mu = atm_ao[p];
                const double cv = cmo_in[mu * norb + i];
                const double sv = sc[mu * norb + i];
                ci[p] = cv;
                sci[p] = sv;
                q += cv * sv;
                nrm += cv * cv + sv * sv;
            }
            qi[a] = q;
            s2 += q * q;
            if (nrm > 1e-28 || fabs(q) > 1e-14)
                mi[a >> 6] |= 1ULL << (a & 63);
        }
        sum_q2[i] = s2;
        if (u)
            u[i * norb + i] = 1.0;
    }

    int converged = (norb <= 1);
    int it = 0;
    for (it = 0; it < lim && !converged; it++) {
        double max_s = 0.0;
        for (int64_t i = 0; i < norb; i++) {
            double *ci = c_loc + i * nao;
            double *sci = sc_loc + i * nao;
            double *qi = qii_a + i * natm;
            uint64_t *mi = masks + i * nwords;
            for (int64_t j = i + 1; j < norb; j++) {
                uint64_t *mj = masks + j * nwords;
                double sum_qij2 = 0.0, sum_qq = 0.0, b_ij = 0.0;
                int has_ovlp = 0;
                const double *cj = c_loc + j * nao;
                const double *scj = sc_loc + j * nao;
                const double *qj = qii_a + j * natm;
                for (int w = 0; w < nwords; w++) {
                    uint64_t ov = mi[w] & mj[w];
                    while (ov) {
                        const int bit = ibo_ctz64(ov);
                        ov &= ov - 1ULL;
                        const int a = (w << 6) + bit;
                        if (a >= natm)
                            break;
                        has_ovlp = 1;
                        const int64_t p0 = atm_off[a], p1 = atm_off[a + 1];
                        double qij = 0.0;
                        for (int64_t p = p0; p < p1; p++)
                            qij += ci[p] * scj[p] + sci[p] * cj[p];
                        qij *= 0.5;
                        const double qia = qi[a], qja = qj[a];
                        sum_qij2 += qij * qij;
                        sum_qq += qia * qja;
                        b_ij += qij * (qia - qja);
                    }
                }
                if (!has_ovlp)
                    continue;
                const double a_ij = sum_qij2 - 0.25 * (sum_q2[i] + sum_q2[j] - 2.0 * sum_qq);
                if (fabs(b_ij) < 1e-14 && a_ij <= 0.0)
                    continue;
                const double theta = 0.25 * atan2(b_ij, -a_ij);
                const double s = sin(theta), c = cos(theta);
                if (fabs(s) > max_s)
                    max_s = fabs(s);
                if (fabs(s) < 1e-12)
                    continue;
                ibo_rot_pair(nao, natm, nwords, atm_off, c, s, ci, sci,
                    c_loc + j * nao, sc_loc + j * nao, qi, qii_a + j * natm,
                    &sum_q2[i], &sum_q2[j], mi, mj);
                if (u) {
                    for (int64_t k = 0; k < norb; k++) {
                        const double uki = u[k * norb + i], ukj = u[k * norb + j];
                        u[k * norb + i] = c * uki + s * ukj;
                        u[k * norb + j] = -s * uki + c * ukj;
                    }
                }
            }
        }
        if (max_s < eps) {
            converged = 1;
            it++;
            break;
        }
    }

    double cur_l = 0.0;
    for (int64_t i = 0; i < norb; i++)
        for (int a = 0; a < natm; a++) {
            const double q = qii_a[i * natm + a];
            cur_l += q * q;
        }
    memset(lmo_out, 0, (size_t)(nao * norb) * sizeof(double));
    const int64_t n_mapped = atm_off[natm];
    for (int64_t i = 0; i < norb; i++) {
        const double *ci = c_loc + i * nao;
        for (int64_t p = 0; p < n_mapped; p++)
            lmo_out[atm_ao[p] * norb + i] = ci[p];
    }
    if (u_out)
        memcpy(u_out, u, mm * sizeof(double));
    if (spread_out)
        *spread_out = cur_l;
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return converged ? 0 : 1;
}
