/* Dipole moments and atomic charges. */
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_bcsr.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

void gdft_dip(int64_t natom, int64_t nao, const double *zeff, const double *xyz,
    const double *pos, const double *dens, double *out_dip) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("natom", natom);
    for (int x = 0; x < 3; x++) {
        double nuc = 0.0;
        for (int64_t a = 0; a < natom; a++) {
            nuc += (double)zeff[a] * (double)xyz[a * 3 + x];
        }
        const double *pos_x = pos + (size_t)x * (size_t)(nao * nao);
        double elec = 0.0;
        for (int64_t idx = 0; idx < nao * nao; idx++) {
            elec += (double)pos_x[idx] * (double)dens[idx];
        }
        out_dip[x] = (double)(nuc - elec);
    }
}

void gdft_mull_q(int64_t natom, int64_t nao, const int64_t *ao_atm, const double *zeff,
    const double *dens, const double *ovlp, double *q_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("natom", natom);
    const gdft_mark mark = gdft_arena_mark();
    double *atom_pop = gdft_take_zeros((size_t)natom * sizeof(double));
    for (int64_t i = 0; i < nao; i++) {
        double pop = 0.0;
        const double *d_row = dens + i * nao;
        for (int64_t j = 0; j < nao; j++) {
            pop += (double)d_row[j] * (double)ovlp[j * nao + i];
        }
        const int64_t atom = ao_atm[i];
        if (atom >= 0 && atom < natom)
            atom_pop[atom] += pop;
    }
    for (int64_t a = 0; a < natom; a++) {
        q_out[a] = zeff[a] - (double)atom_pop[a];
    }
    gdft_arena_free(mark);
}

int gdft_lowdin_q(const gdft_blas *blas, int64_t natom, int64_t nao, const int64_t *ao_atm,
    const double *zeff, const double *dens, const double *ovlp,
    double *q_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("natom", natom);
    if (nao <= 0)
        return 0;
    const gdft_mark mark = gdft_arena_mark();
    double *atom_pop = gdft_take_zeros((size_t)natom * sizeof(double));
    int bcsr_ok = 0;
    if (nao >= 256) {
        const gdft_mark bmark = gdft_arena_mark();
        gdft_bcsr bS, bX, bShalf, bXSX, bI, bDiff, bD, bSD, bP;
        int it_s = 0;
        if (gdft_bcsr_from_dense(nao, 16, ovlp, 1e-10, &bS) == 0
            && gdft_bcsr_sinvhalf(blas, &bS, 1e-10, 1e-10, 40, &bX, &it_s, 1) == 0
            && gdft_bcsr_gemm(blas, &bS, &bX, 1.0, 1e-10, &bShalf, 1) == 0
            && gdft_bcsr_gemm(blas, &bX, &bShalf, 1.0, 1e-10, &bXSX, 1) == 0
            && gdft_bcsr_eye(nao, 16, 1.0, &bI) == 0
            && gdft_bcsr_axpy(1.0, &bXSX, -1.0, &bI, 0.0, &bDiff) == 0
            && gdft_bcsr_frob(&bDiff) / sqrt((double)nao) < 1e-6
            && gdft_bcsr_from_dense(nao, 16, dens, 1e-10, &bD) == 0
            && gdft_bcsr_gemm(blas, &bShalf, &bD, 1.0, 1e-10, &bSD, 1) == 0
            && gdft_bcsr_gemm(blas, &bSD, &bShalf, 1.0, 1e-10, &bP, 1) == 0) {
            for (int64_t bi = 0; bi < bP.nblk; bi++) {
                const int64_t r0 = bP.blk_off[bi], dim = bP.blk_dim[bi];
                for (int64_t idx = bP.row_ptr[bi]; idx < bP.row_ptr[bi + 1]; idx++) {
                    if (bP.col_idx[idx] == bi) {
                        const double *blk = bP.data + bP.val_off[idx];
                        for (int64_t k = 0; k < dim; k++) {
                            const int64_t atom = ao_atm[r0 + k];
                            if (atom >= 0 && atom < natom)
                                atom_pop[atom] += blk[k * dim + k];
                        }
                        break;
                    }
                }
            }
            bcsr_ok = 1;
        }
        gdft_arena_free(bmark);
    }
    if (!bcsr_ok) {
        const size_t nn = (size_t)(nao * nao);
        double *s_d = gdft_take(nn * sizeof(double));
        double *evals_d = gdft_take((size_t)nao * sizeof(double));
        double *v = gdft_take(nn * sizeof(double));
        double *v_scl = gdft_take(nn * sizeof(double));
        double *s_half = gdft_take(nn * sizeof(double));
        double *sd = gdft_take(nn * sizeof(double));

        for (size_t idx = 0; idx < nn; idx++)
            s_d[idx] = (double)ovlp[idx];
        if (gdft_eigh(blas, nao, s_d, evals_d)) {
            gdft_arena_free(mark);
            return 1;
        }
        for (int64_t k = 0; k < nao; k++) {
            const double root = sqrt(evals_d[k] > 0.0 ? evals_d[k] : 0.0);
            for (int64_t i = 0; i < nao; i++) {
                const double vec = s_d[k * nao + i];
                v[i * nao + k] = vec;
                v_scl[i * nao + k] = vec * root;
            }
        }
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nao, 1.0, v_scl, nao, v, nao, 0.0, s_half, nao);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, s_half, nao, dens, nao, 0.0, sd, nao);

        for (int64_t i = 0; i < nao; i++) {
            double pop = 0.0;
            const double *sd_row = sd + i * nao;
            const double *sh_row = s_half + i * nao;
            for (int64_t j = 0; j < nao; j++)
                pop += sd_row[j] * sh_row[j];
            const int64_t atom = ao_atm[i];
            if (atom >= 0 && atom < natom)
                atom_pop[atom] += pop;
        }
    }
    for (int64_t a = 0; a < natom; a++) {
        q_out[a] = zeff[a] - (double)atom_pop[a];
    }
    gdft_arena_free(mark);
    return 0;
}

void gdft_stock_q(const gdft_blas *blas, int64_t natom, int64_t ngrid, int64_t nidx, int64_t nao,
    const int64_t *idx, const double *vals, const double *grid_pts,
    const double *grid_wts, const double *dens, const double *xyz,
    const double *zeff, const double *decays, double wt_flr,
    double elec_tgt, double *q_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("ngrid", ngrid);
    GDFT_SPAN_N("natom", natom);
    const gdft_mark mark = gdft_arena_mark();
    double *d_sub = gdft_take((size_t)(nidx * nidx) * sizeof(double));
    double *d_val = gdft_take((size_t)(nidx * ngrid) * sizeof(double));
    double *rho = gdft_take((size_t)ngrid * sizeof(double));
    double *pops = gdft_take_zeros((size_t)natom * sizeof(double));

    for (int64_t i = 0; i < nidx; i++) {
        const int64_t ii = idx[i];
        for (int64_t j = 0; j < nidx; j++) {
            d_sub[i * nidx + j] = dens[ii * nao + idx[j]];
        }
    }
    if (nidx > 0 && ngrid > 0) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nidx, ngrid, nidx, 1.0, d_sub, nidx, vals, ngrid, 0.0, d_val,
            ngrid);
    }
    for (int64_t p = 0; p < ngrid; p++) {
        double val = 0.0;
        for (int64_t i = 0; i < nidx; i++) {
            val += (double)vals[i * ngrid + p] * (double)d_val[i * ngrid + p];
        }
        rho[p] = (double)val * grid_wts[p];
    }

    /* Spatial cell-list radial cutoff for promolecular stockholder weights: O(G * A) -> O(G). */
    const double inv_8pi = 1.0 / (8.0 * M_PI);
    double *pref_a = gdft_take((size_t)natom * sizeof(double));
    double *rcut2_a = gdft_take((size_t)natom * sizeof(double));
    double max_rcut = 2.0;
    for (int64_t a = 0; a < natom; a++) {
        const double decay = decays[a] > 1e-6 ? decays[a] : 1e-6;
        const double pref = zeff[a] * (decay * decay * decay) * inv_8pi;
        pref_a[a] = pref;
        const double ratio = fabs(pref) > 1e-14 ? (fabs(pref) / 1e-14) : 1.0;
        const double rcut = fmax(2.0, log(ratio) / decay);
        rcut2_a[a] = rcut * rcut;
        if (rcut > max_rcut)
            max_rcut = rcut;
    }
    int64_t nbuck = 16;
    while (nbuck < 4 * natom)
        nbuck <<= 1;
    const int64_t bmask = nbuck - 1;
    const double inv_cw = 1.0 / max_rcut;
    int64_t *head = gdft_take((size_t)nbuck * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *acx = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *acy = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *acz = gdft_take((size_t)natom * sizeof(int64_t));
    int64_t *near_a = gdft_take((size_t)natom * sizeof(int64_t));
    double *near_ad = gdft_take((size_t)natom * sizeof(double));
    for (int64_t b = 0; b < nbuck; b++)
        head[b] = -1;
    for (int64_t a = 0; a < natom; a++) {
        const int64_t cx = (int64_t)floor(xyz[a * 3 + 0] * inv_cw);
        const int64_t cy = (int64_t)floor(xyz[a * 3 + 1] * inv_cw);
        const int64_t cz = (int64_t)floor(xyz[a * 3 + 2] * inv_cw);
        acx[a] = cx;
        acy[a] = cy;
        acz[a] = cz;
        const uint64_t h = ((uint64_t)cx * 73856093ULL ^ (uint64_t)cy * 19349663ULL ^ (uint64_t)cz * 83492791ULL) & (uint64_t)bmask;
        next[a] = head[h];
        head[h] = a;
    }
    for (int64_t p = 0; p < ngrid; p++) {
        const double px = grid_pts[p * 3 + 0];
        const double py = grid_pts[p * 3 + 1];
        const double pz = grid_pts[p * 3 + 2];
        const int64_t gx = (int64_t)floor(px * inv_cw);
        const int64_t gy = (int64_t)floor(py * inv_cw);
        const int64_t gz = (int64_t)floor(pz * inv_cw);
        int64_t nnear = 0;
        double ref = 0.0;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t nx = gx + dx;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t ny = gy + dy;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t nz = gz + dz;
                    const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)bmask;
                    for (int64_t a = head[h]; a >= 0; a = next[a]) {
                        if (acx[a] != nx || acy[a] != ny || acz[a] != nz)
                            continue;
                        const double rx = px - xyz[a * 3 + 0];
                        const double ry = py - xyz[a * 3 + 1];
                        const double rz = pz - xyz[a * 3 + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 > rcut2_a[a])
                            continue;
                        const double ad = pref_a[a] * exp(-decays[a] * sqrt(r2));
                        near_a[nnear] = a;
                        near_ad[nnear] = ad;
                        nnear++;
                        ref += ad;
                    }
                }
            }
        }
        if (ref < wt_flr)
            ref = wt_flr;
        const double rhop = rho[p] / ref;
        for (int64_t k = 0; k < nnear; k++)
            pops[near_a[k]] += near_ad[k] * rhop;
    }
    double tot_pop = 0.0;
    for (int64_t a = 0; a < natom; a++)
        tot_pop += pops[a];
    const double scl = tot_pop > (double)wt_flr ? ((double)elec_tgt / tot_pop) : 1.0;
    for (int64_t a = 0; a < natom; a++) {
        q_out[a] = zeff[a] - (double)(pops[a] * scl);
    }
    gdft_arena_free(mark);
}

int gdft_chelpg(const gdft_blas *blas, int64_t natom, int64_t npts, const double *inv_dist,
    const double *tgt_vpot, double tot_chg, double *q_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("npts", npts);
    GDFT_SPAN_N("natom", natom);
    const int64_t m = natom + 1;
    const gdft_mark mark = gdft_arena_mark();
    double *normal_f = gdft_take((size_t)(natom * natom) * sizeof(double));
    double *sys = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)m * sizeof(double));

    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, natom, natom, npts, 2.0, inv_dist, natom, inv_dist, natom, 0.0, normal_f,
        natom);
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = 0; j < natom; j++) {
            sys[i * m + j] = (double)normal_f[i * natom + j];
        }
        sys[i * m + natom] = 1.0;
        sys[natom * m + i] = 1.0;
    }
    for (int64_t i = 0; i < natom; i++) {
        double sum = 0.0;
        for (int64_t p = 0; p < npts; p++) {
            sum += (double)inv_dist[p * natom + i] * (double)tgt_vpot[p];
        }
        rhs[i] = 2.0 * sum;
    }
    rhs[natom] = (double)tot_chg;

    if (gdft_solve(blas, m, 1, sys, rhs)) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t i = 0; i < natom; i++)
        q_out[i] = (double)rhs[i];
    gdft_arena_free(mark);
    return 0;
}
