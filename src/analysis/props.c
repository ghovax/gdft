/* Dipole moments and atomic charges. */
#ifdef _OPENMP
#include <omp.h>
#endif
#include "../../include/gdft/gdft_trc.h"
#include "../../include/gdft_drv.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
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
    if (!atom_pop) {
        gdft_arena_free(mark);
        return;
    }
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

int gdft_ovlp_sqrt(const void *blas, int64_t nao, const double *ovlp, double *s_half_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    if (nao < 0 || (nao > 0 && (!ovlp || !s_half_out)))
        return 1;
    if (nao == 0)
        return 0;
    const gdft_blas *b = blas ? (const gdft_blas *)blas : gdft_default_blas();
    if (!b || !b->dgemm || !b->dsyevd)
        return 1;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nao * (size_t)nao;
    double *s_d = gdft_take(nn * sizeof(double));
    double *evals_d = gdft_take((size_t)nao * sizeof(double));
    double *v_scl = gdft_take(nn * sizeof(double));
    if (!s_d || !evals_d || !v_scl) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t i = 0; i < nao; i++) {
        for (int64_t j = 0; j < nao; j++) {
            s_d[i * nao + j] = 0.5 * (ovlp[i * nao + j] + ovlp[j * nao + i]);
        }
    }
    if (gdft_eigh(b, nao, s_d, evals_d)) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t k = 0; k < nao; k++) {
        const double root = sqrt(evals_d[k] > 0.0 ? evals_d[k] : 0.0);
        const double *row = s_d + k * nao;
        double *dst = v_scl + k * nao;
        for (int64_t i = 0; i < nao; i++)
            dst[i] = row[i] * root;
    }
    b->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nao, nao, nao, 1.0, v_scl, nao, s_d, nao, 0.0, s_half_out, nao);
    gdft_arena_free(mark);
    return 0;
}

int gdft_lowdin_pop(const void *blas, int64_t nspin, int64_t natom, int64_t nao,
    const int64_t *ao_atm, const double *zeff, const double *dens, const double *ovlp,
    double *orb_pop_out, double *q_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    GDFT_SPAN_N("natom", natom);
    if (nspin <= 0 || natom < 0 || nao < 0)
        return 1;
    if (nao == 0) {
        if (q_out && zeff) {
            for (int64_t a = 0; a < natom; a++)
                q_out[a] = zeff[a];
        }
        return 0;
    }
    if (!dens || !ovlp || (q_out && (!ao_atm || !zeff)))
        return 1;
    const gdft_blas *b = blas ? (const gdft_blas *)blas : gdft_default_blas();
    if (!b || !b->dgemm || !b->dsyevd)
        return 1;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)nao * (size_t)nao;
    double *s_half = gdft_take(nn * sizeof(double));
    double *sd = gdft_take(nn * sizeof(double));
    double *atom_pop = q_out ? gdft_take_zeros((size_t)natom * sizeof(double)) : NULL;
    if (!s_half || !sd || (q_out && !atom_pop)) {
        gdft_arena_free(mark);
        return 1;
    }
    if (gdft_ovlp_sqrt(b, nao, ovlp, s_half) != 0) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t s = 0; s < nspin; s++) {
        const double *ds = dens + (size_t)s * nn;
        b->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0, s_half, nao, ds, nao, 0.0, sd, nao);
        double *op = orb_pop_out ? orb_pop_out + s * nao : NULL;
        for (int64_t i = 0; i < nao; i++) {
            double pop = 0.0;
            const double *sd_row = sd + i * nao;
            const double *sh_row = s_half + i * nao;
            for (int64_t j = 0; j < nao; j++)
                pop += sd_row[j] * sh_row[j];
            if (op)
                op[i] = pop;
            if (atom_pop) {
                const int64_t atom = ao_atm[i];
                if (atom >= 0 && atom < natom)
                    atom_pop[atom] += pop;
            }
        }
    }
    if (q_out) {
        for (int64_t a = 0; a < natom; a++)
            q_out[a] = zeff[a] - atom_pop[a];
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_lowdin_q(const gdft_blas *blas, int64_t natom, int64_t nao, const int64_t *ao_atm,
    const double *zeff, const double *dens, const double *ovlp,
    double *q_out) {
    return gdft_lowdin_pop(blas, 1, natom, nao, ao_atm, zeff, dens, ovlp, NULL, q_out);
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
    const int64_t blk = 256;
    const int64_t bcap = ngrid < blk ? (ngrid > 0 ? ngrid : 1) : blk;
    double *d_sub = gdft_take((size_t)(nidx * nidx > 0 ? nidx * nidx : 1) * sizeof(double));
    double *d_val = gdft_take((size_t)(nidx > 0 ? nidx * bcap : 1) * sizeof(double));
    double *rho = gdft_take((size_t)(ngrid > 0 ? ngrid : 1) * sizeof(double));
    double *pops = gdft_take_zeros((size_t)(natom > 0 ? natom : 1) * sizeof(double));
    if (!d_sub || !d_val || !rho || !pops) {
        gdft_arena_free(mark);
        return;
    }

    for (int64_t i = 0; i < nidx; i++) {
        const int64_t ii = idx[i];
        for (int64_t j = 0; j < nidx; j++) {
            d_sub[i * nidx + j] = dens[ii * nao + idx[j]];
        }
    }
    if (nidx > 0 && ngrid > 0) {
        for (int64_t p0 = 0; p0 < ngrid; p0 += bcap) {
            const int64_t np = (p0 + bcap <= ngrid) ? bcap : (ngrid - p0);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nidx, np, nidx, 1.0, d_sub, nidx,
                vals + p0, ngrid, 0.0, d_val, np);
            for (int64_t p = 0; p < np; p++) {
                double val = 0.0;
                for (int64_t i = 0; i < nidx; i++) {
                    val += vals[i * ngrid + p0 + p] * d_val[i * np + p];
                }
                rho[p0 + p] = val * grid_wts[p0 + p];
            }
        }
    } else {
        for (int64_t p = 0; p < ngrid; p++)
            rho[p] = 0.0;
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
    if (!pref_a || !rcut2_a || !head || !next || !acx || !acy || !acz || !near_a || !near_ad) {
        gdft_arena_free(mark);
        return;
    }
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
    if (!normal_f || !sys || !rhs) {
        gdft_arena_free(mark);
        return 1;
    }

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

int gdft_quad_moment_shift(int natm, int nao, const int *z, const double *xyz_bohr,
    const double *origin, const double *rr_ao, const double *r_ao, const double *s_ao,
    const double *dm_tot, double quad_out[9]) {
    GDFT_SPAN_FN("analysis");
    if (natm < 0 || nao < 0 || !quad_out)
        return -1;
    if (natm > 0 && (!z || !xyz_bohr))
        return -1;
    if (nao > 0 && (!rr_ao || !dm_tot))
        return -1;
    const double ovec[3] = {
        origin ? origin[0] : 0.0,
        origin ? origin[1] : 0.0,
        origin ? origin[2] : 0.0,
    };
    const int has_shift = (ovec[0] != 0.0 || ovec[1] != 0.0 || ovec[2] != 0.0) && r_ao && s_ao;
    const size_t nn = (size_t)nao * (size_t)nao;
    double r_el[3] = { 0.0, 0.0, 0.0 };
    double s_el = 0.0;
    if (has_shift && nn > 0) {
        for (int a = 0; a < 3; a++) {
            const double *ra = r_ao + (size_t)a * nn;
            double acc = 0.0;
            for (size_t idx = 0; idx < nn; idx++)
                acc += ra[idx] * dm_tot[idx];
            r_el[a] = acc;
        }
        for (size_t idx = 0; idx < nn; idx++)
            s_el += s_ao[idx] * dm_tot[idx];
    }
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            double nuc = 0.0;
            for (int g = 0; g < natm; g++) {
                const double ra = xyz_bohr[(size_t)g * 3 + (size_t)a] - ovec[a];
                const double rb = xyz_bohr[(size_t)g * 3 + (size_t)b] - ovec[b];
                nuc += (double)z[g] * ra * rb;
            }
            const double *rr_ab = rr_ao + (size_t)(a * 3 + b) * nn;
            double elec = 0.0;
            for (size_t idx = 0; idx < nn; idx++) {
                elec += rr_ab[idx] * dm_tot[idx];
            }
            if (has_shift)
                elec += -ovec[a] * r_el[b] - ovec[b] * r_el[a] + ovec[a] * ovec[b] * s_el;
            quad_out[a * 3 + b] = nuc - elec;
        }
    }
    return 0;
}

int gdft_quad_moment(int natm, int nao, const int *z, const double *xyz_bohr,
    const double *origin, const double *rr_ao, const double *dm_tot, double quad_out[9]) {
    return gdft_quad_moment_shift(natm, nao, z, xyz_bohr, origin, rr_ao, NULL, NULL, dm_tot, quad_out);
}

int gdft_dip_origin(int natm, int nao, const int *z, const double *xyz_bohr,
    const double *origin, const double *r_ao, const double *dm_tot, double dip_out[3]) {
    GDFT_SPAN_FN("analysis");
    if (natm < 0 || nao < 0 || !dip_out)
        return -1;
    if (natm > 0 && (!z || !xyz_bohr))
        return -1;
    if (nao > 0 && (!r_ao || !dm_tot))
        return -1;
    const double ox = origin ? origin[0] : 0.0;
    const double oy = origin ? origin[1] : 0.0;
    const double oz = origin ? origin[2] : 0.0;
    const double ovec[3] = { ox, oy, oz };
    const size_t n = (size_t)nao;
    const size_t nn = n * n;
    for (int a = 0; a < 3; a++) {
        double nuc = 0.0;
        for (int g = 0; g < natm; g++) {
            nuc += (double)z[g] * (xyz_bohr[(size_t)g * 3 + (size_t)a] - ovec[a]);
        }
        const double *r_a = r_ao + (size_t)a * nn;
        double elec = 0.0;
        for (int p = 0; p < nao; p++) {
            const double *rp = r_a + (size_t)p * n;
            for (int q = 0; q < nao; q++) {
                elec += rp[q] * dm_tot[(size_t)q * n + (size_t)p];
            }
        }
        dip_out[a] = nuc - elec;
    }
    return 0;
}

int gdft_eri_ao2mo_4q(const void *blas, int64_t nao, int64_t nmo, const double *eri_ao, const double *mo_c,
    double *eri_mo) {
    GDFT_SPAN_FN("analysis");
    if (!blas || nao < 0 || nmo < 0)
        return -1;
    if (nao == 0 || nmo == 0)
        return 0;
    if (!eri_ao || !mo_c || !eri_mo)
        return -1;
    const gdft_blas *bl = (const gdft_blas *)blas;
    if (!bl->dgemm)
        return -1;
    const int64_t n2 = nao * nao;
    const int64_t n3 = n2 * nao;
    const int64_t m2 = nmo * nmo;
    const int64_t m3 = m2 * nmo;
    const gdft_mark mk = gdft_arena_mark();
    double *t1 = gdft_take((size_t)n3 * (size_t)nmo * sizeof(double));
    double *t2 = gdft_take((size_t)n2 * (size_t)m2 * sizeof(double));
    double *t3 = gdft_take((size_t)nmo * (size_t)nao * (size_t)m2 * sizeof(double));
    if (!t1 || !t2 || !t3) {
        gdft_arena_free(mk);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n3, nmo, nao, 1.0, eri_ao, nao, mo_c, nmo, 0.0, t1, nmo);
    for (int64_t pq = 0; pq < n2; pq++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nao, 1.0, mo_c, nmo,
            t1 + (size_t)pq * (size_t)nao * (size_t)nmo, nmo, 0.0, t2 + (size_t)pq * (size_t)m2, nmo);
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nao * m2, nao, 1.0, mo_c, nmo, t2, nao * m2, 0.0, t3, nao * m2);
    for (int64_t i = 0; i < nmo; i++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, m2, nao, 1.0, mo_c, nmo,
            t3 + (size_t)i * (size_t)nao * (size_t)m2, m2, 0.0, eri_mo + (size_t)i * (size_t)m3, m2);
    }
    gdft_arena_free(mk);
    return 0;
}


enum { _CUBE_BLK = 256 };
static const double _NTO_SV_TOL = 1.0e-12;
static const double _MEP_DIST_CUT = 1.0e-12;

static void _nto_phase_cols(int64_t nr, int64_t nc, double *mat) {
    for (int64_t j = 0; j < nc; j++) {
        int64_t best = 0;
        double best_abs = -1.0;
        for (int64_t i = 0; i < nr; i++) {
            const double a = fabs(mat[i * nc + j]);
            if (a > best_abs) {
                best_abs = a;
                best = i;
            }
        }
        if (best_abs > 0.0 && mat[best * nc + j] < 0.0) {
            for (int64_t i = 0; i < nr; i++)
                mat[i * nc + j] = -mat[i * nc + j];
        }
    }
}

static int _nto_orth_complete(int64_t n, int64_t rank, double *q) {
    if (rank >= n)
        return 0;
    const gdft_mark mk = gdft_arena_mark();
    double *col = gdft_take((size_t)n * sizeof(double));
    double *proj_sq = gdft_take_zeros((size_t)n * sizeof(double));
    if (!col || !proj_sq) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        double s = 0.0;
        for (int64_t c = 0; c < rank; c++) {
            const double v = q[i * n + c];
            s += v * v;
        }
        proj_sq[i] = s;
    }
    for (int64_t c = rank; c < n; c++) {
        int64_t best = 0;
        double best_res = -1.0;
        for (int64_t i = 0; i < n; i++) {
            const double r = 1.0 - proj_sq[i];
            if (r > best_res) {
                best_res = r;
                best = i;
            }
        }
        memset(col, 0, (size_t)n * sizeof(double));
        col[best] = 1.0;
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t prev = 0; prev < c; prev++) {
                double dot = 0.0;
                for (int64_t i = 0; i < n; i++)
                    dot += q[i * n + prev] * col[i];
                for (int64_t i = 0; i < n; i++)
                    col[i] -= dot * q[i * n + prev];
            }
        }
        double nrm2 = 0.0;
        for (int64_t i = 0; i < n; i++)
            nrm2 += col[i] * col[i];
        const double inv_nrm = nrm2 > 0.0 ? 1.0 / sqrt(nrm2) : 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double v = col[i] * inv_nrm;
            q[i * n + c] = v;
            proj_sq[i] += v * v;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

static int _nto_svd_rect(const gdft_blas *bl, int64_t m, int64_t n, const double *a, int trans_a,
    double *w_out, double *u_out, double *v_out) {
    const gdft_mark mk = gdft_arena_mark();
    double *gram = gdft_take((size_t)(m * m) * sizeof(double));
    double *evals = gdft_take((size_t)m * sizeof(double));
    double *u_asc = gdft_take((size_t)(m * m) * sizeof(double));
    double *v_raw = gdft_take((size_t)(n * m) * sizeof(double));
    if (!gram || !evals || !u_asc || !v_raw) {
        gdft_arena_free(mk);
        return -1;
    }
    if (!trans_a)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m, m, n, 1.0, a, n, a, n, 0.0, gram, m);
    else
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, a, m, a, m, 0.0, gram, m);
    if (gdft_eigh_cols(bl, m, gram, evals, u_asc) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t p = 0; p < m; p++) {
        const double ev = evals[m - 1 - p];
        w_out[p] = ev > 0.0 ? ev : 0.0;
        for (int64_t i = 0; i < m; i++)
            u_out[i * m + p] = u_asc[i * m + (m - 1 - p)];
    }
    if (!trans_a)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, m, m, 1.0, a, n, u_out, m, 0.0, v_raw, m);
    else
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, m, 1.0, a, m, u_out, m, 0.0, v_raw, m);
    memset(v_out, 0, (size_t)(n * n) * sizeof(double));
    int64_t rank = 0;
    for (int64_t p = 0; p < m; p++) {
        const double sv = sqrt(w_out[p]);
        if (sv <= _NTO_SV_TOL)
            break;
        const double inv_sv = 1.0 / sv;
        for (int64_t i = 0; i < n; i++)
            v_out[i * n + rank] = v_raw[i * m + p] * inv_sv;
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t prev = 0; prev < rank; prev++) {
                double dot = 0.0;
                for (int64_t i = 0; i < n; i++)
                    dot += v_out[i * n + prev] * v_out[i * n + rank];
                for (int64_t i = 0; i < n; i++)
                    v_out[i * n + rank] -= dot * v_out[i * n + prev];
            }
        }
        double nrm2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double val = v_out[i * n + rank];
            nrm2 += val * val;
        }
        if (nrm2 > _NTO_SV_TOL * _NTO_SV_TOL) {
            const double inv_nrm = 1.0 / sqrt(nrm2);
            for (int64_t i = 0; i < n; i++)
                v_out[i * n + rank] *= inv_nrm;
            rank++;
        }
    }
    const int rc = _nto_orth_complete(n, rank, v_out);
    gdft_arena_free(mk);
    return rc;
}

int gdft_td_nto(const void *blas, int64_t nao, int64_t nmo, int64_t occ0, int64_t nocc,
    int64_t vir0, int64_t nvir, double scale, const double *t1, const double *mo_c,
    double *weights_out, double *nto_out) {
    GDFT_SPAN_FN("analysis");
    const gdft_blas *bl = blas ? (const gdft_blas *)blas : gdft_default_blas();
    if (!bl || !bl->dgemm || nao < 0 || nmo < 0 || occ0 < 0 || nocc < 0 || vir0 < 0 || nvir < 0)
        return -1;
    if (occ0 + nocc > nmo || vir0 + nvir > nmo)
        return -1;
    if (nao == 0 || (nocc == 0 && nvir == 0))
        return 0;
    if (!mo_c || !nto_out)
        return -1;
    const int64_t ntot = nocc + nvir;
    if (nocc == 0 || nvir == 0) {
        for (int64_t i = 0; i < nao; i++) {
            if (nocc > 0)
                memcpy(nto_out + i * ntot, mo_c + i * nmo + occ0, (size_t)nocc * sizeof(double));
            if (nvir > 0)
                memcpy(nto_out + i * ntot + nocc, mo_c + i * nmo + vir0, (size_t)nvir * sizeof(double));
        }
        return 0;
    }
    if (!t1 || !weights_out)
        return -1;
    const gdft_mark mk = gdft_arena_mark();
    double *t_norm = gdft_take((size_t)(nocc * nvir) * sizeof(double));
    double *u_mat = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    double *v_mat = gdft_take((size_t)(nvir * nvir) * sizeof(double));
    if (!t_norm || !u_mat || !v_mat) {
        gdft_arena_free(mk);
        return -1;
    }
    double scl = scale;
    if (scl <= 0.0) {
        double norm2 = 0.0;
        for (int64_t i = 0; i < nocc * nvir; i++)
            norm2 += t1[i] * t1[i];
        scl = norm2 > 0.0 ? 1.0 / sqrt(norm2) : 0.0;
    }
    for (int64_t i = 0; i < nocc * nvir; i++)
        t_norm[i] = t1[i] * scl;
    int rc = 0;
    if (nocc <= nvir)
        rc = _nto_svd_rect(bl, nocc, nvir, t_norm, 0, weights_out, u_mat, v_mat);
    else
        rc = _nto_svd_rect(bl, nvir, nocc, t_norm, 1, weights_out, v_mat, u_mat);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    _nto_phase_cols(nocc, nocc, u_mat);
    _nto_phase_cols(nvir, nvir, v_mat);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nocc, nocc, 1.0, mo_c + occ0, nmo, u_mat, nocc, 0.0,
        nto_out, ntot);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nvir, nvir, 1.0, mo_c + vir0, nmo, v_mat, nvir, 0.0,
        nto_out + nocc, ntot);
    gdft_arena_free(mk);
    return 0;
}

int gdft_cube_eval(int64_t ngrid, int64_t nao, const double *restrict ao, const double *restrict coeff,
    int nthreads, double *restrict out) {
    GDFT_SPAN_FN("analysis");
    if (ngrid < 0 || nao < 0)
        return -1;
    if (ngrid == 0)
        return 0;
    if (!out || (nao > 0 && (!ao || !coeff)))
        return -1;
    if (nao == 0) {
        memset(out, 0, (size_t)ngrid * sizeof(double));
        return 0;
    }
#ifdef _OPENMP
    const int nth = nthreads > 0 ? nthreads : omp_get_max_threads();
#else
    (void)nthreads;
    const int nth = 1;
#endif
    (void)nth;
    const int64_t nblk = (ngrid + _CUBE_BLK - 1) / _CUBE_BLK;
#pragma omp parallel num_threads(nth)
    {
#pragma omp for schedule(static)
        for (int64_t b = 0; b < nblk; b++) {
            const int64_t g0 = b * _CUBE_BLK;
            const int64_t g1 = g0 + _CUBE_BLK < ngrid ? g0 + _CUBE_BLK : ngrid;
            for (int64_t g = g0; g < g1; g++) {
                const double *row = ao + g * nao;
                double acc = 0.0;
                for (int64_t mu = 0; mu < nao; mu++)
                    acc += row[mu] * coeff[mu];
                out[g] = acc;
            }
        }
    }
    return 0;
}

int gdft_cube_mep(int64_t ngrid, int64_t natm, int64_t nao, const double *restrict pts,
    const double *restrict coords, const double *restrict charges, const double *restrict v_grids,
    const double *restrict dm_tot, int nthreads, double *restrict mep_out) {
    GDFT_SPAN_FN("analysis");
    if (ngrid < 0 || natm < 0 || nao < 0)
        return -1;
    if (ngrid == 0)
        return 0;
    if (!pts || !mep_out)
        return -1;
    if (natm > 0 && (!coords || !charges))
        return -1;
    if (nao > 0 && (!v_grids || !dm_tot))
        return -1;
    const int64_t nn = nao * nao;
#ifdef _OPENMP
    const int nth = nthreads > 0 ? nthreads : omp_get_max_threads();
#else
    (void)nthreads;
    const int nth = 1;
#endif
    (void)nth;
    const int64_t nblk = (ngrid + _CUBE_BLK - 1) / _CUBE_BLK;
#pragma omp parallel num_threads(nth)
    {
#pragma omp for schedule(static)
        for (int64_t b = 0; b < nblk; b++) {
            const int64_t g0 = b * _CUBE_BLK;
            const int64_t g1 = g0 + _CUBE_BLK < ngrid ? g0 + _CUBE_BLK : ngrid;
            for (int64_t g = g0; g < g1; g++) {
                const double px = pts[g * 3 + 0];
                const double py = pts[g * 3 + 1];
                const double pz = pts[g * 3 + 2];
                double vnuc = 0.0;
                for (int64_t a = 0; a < natm; a++) {
                    const double dx = px - coords[a * 3 + 0];
                    const double dy = py - coords[a * 3 + 1];
                    const double dz = pz - coords[a * 3 + 2];
                    const double dist = sqrt(dx * dx + dy * dy + dz * dz);
                    if (dist > _MEP_DIST_CUT)
                        vnuc += charges[a] / dist;
                }
                double velec = 0.0;
                if (nn > 0) {
                    const double *vg = v_grids + g * nn;
                    for (int64_t p = 0; p < nn; p++)
                        velec += vg[p] * dm_tot[p];
                }
                mep_out[g] = vnuc - velec;
            }
        }
    }
    return 0;
}

int gdft_h1_ao2mo(const void *blas, int64_t nao, int64_t nmo, const double *h1_ao,
    const double *mo_c, double *h1_mo) {
    GDFT_SPAN_FN("analysis");
    const gdft_blas *bl = blas ? (const gdft_blas *)blas : gdft_default_blas();
    if (!bl || !bl->dgemm || nao < 0 || nmo < 0)
        return -1;
    if (nao == 0 || nmo == 0)
        return 0;
    if (!h1_ao || !mo_c || !h1_mo)
        return -1;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(nao * nmo) * sizeof(double));
    if (!tmp) {
        gdft_arena_free(mk);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nmo, nao, 1.0, h1_ao, nao, mo_c, nmo, 0.0, tmp, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, nao, 1.0, mo_c, nmo, tmp, nmo, 0.0, h1_mo, nmo);
    gdft_arena_free(mk);
    return 0;
}

int gdft_zgemm_batch(const void *blas, int64_t nbatch, int64_t m, int64_t n, int64_t k,
    const double *a_z, const double *b_z, double *c_z) {
    GDFT_SPAN_FN("analysis");
    if (nbatch < 0 || m < 0 || n < 0 || k < 0)
        return -1;
    if (nbatch == 0 || m == 0 || n == 0)
        return 0;
    if (!c_z || (k > 0 && (!a_z || !b_z)))
        return -1;
    const size_t mn = (size_t)m * (size_t)n;
    if (k == 0) {
        memset(c_z, 0, (size_t)nbatch * mn * 2 * sizeof(double));
        return 0;
    }
    const gdft_blas *bl = blas ? (const gdft_blas *)blas : gdft_default_blas();
    if (!bl || !bl->dgemm)
        return -1;
    const size_t mk = (size_t)m * (size_t)k;
    const size_t kn = (size_t)k * (size_t)n;
    const gdft_mark mark = gdft_arena_mark();
    double *ar = gdft_take(mk * sizeof(double));
    double *ai = gdft_take(mk * sizeof(double));
    double *br = gdft_take(kn * sizeof(double));
    double *bi = gdft_take(kn * sizeof(double));
    double *cr = gdft_take(mn * sizeof(double));
    double *ci = gdft_take(mn * sizeof(double));
    if (!ar || !ai || !br || !bi || !cr || !ci) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t b = 0; b < nbatch; b++) {
        const double *ab = a_z + (size_t)b * mk * 2;
        const double *bb = b_z + (size_t)b * kn * 2;
        double *cb = c_z + (size_t)b * mn * 2;
        for (size_t idx = 0; idx < mk; idx++) {
            ar[idx] = ab[2 * idx];
            ai[idx] = ab[2 * idx + 1];
        }
        for (size_t idx = 0; idx < kn; idx++) {
            br[idx] = bb[2 * idx];
            bi[idx] = bb[2 * idx + 1];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ar, k, br, n, 0.0, cr, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, -1.0, ai, k, bi, n, 1.0, cr, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ar, k, bi, n, 0.0, ci, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ai, k, br, n, 1.0, ci, n);
        for (size_t idx = 0; idx < mn; idx++) {
            cb[2 * idx] = cr[idx];
            cb[2 * idx + 1] = ci[idx];
        }
    }
    gdft_arena_free(mark);
    return 0;
}
