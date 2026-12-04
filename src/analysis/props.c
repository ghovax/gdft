/* Dipole moments and atomic charges. */
#include "../../include/gdft/gdft_trc.h"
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
    const size_t nn = (size_t)(nao * nao);
    double *s_d = gdft_take(nn * sizeof(double));
    double *evals_d = gdft_take((size_t)nao * sizeof(double));
    double *v = gdft_take(nn * sizeof(double));
    double *v_scl = gdft_take(nn * sizeof(double));
    double *s_half = gdft_take(nn * sizeof(double));
    double *sd = gdft_take(nn * sizeof(double));
    double *atom_pop = gdft_take_zeros((size_t)natom * sizeof(double));

    for (size_t idx = 0; idx < nn; idx++)
        s_d[idx] = (double)ovlp[idx];
    if (gdft_eigh(blas, nao, s_d, evals_d)) {
        gdft_arena_free(mark);
        return 1;
    }
    /* s_d rows are eigenvectors; build v (cols) and v_scaled (cols * sqrt(eval)) */
    for (int64_t k = 0; k < nao; k++) {
        const double root = (double)sqrt(evals_d[k] > 0.0 ? evals_d[k] : 0.0);
        for (int64_t i = 0; i < nao; i++) {
            const double vec = (double)s_d[k * nao + i];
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
        for (int64_t j = 0; j < nao; j++) {
            pop += (double)sd_row[j] * (double)sh_row[j];
        }
        const int64_t atom = ao_atm[i];
        if (atom >= 0 && atom < natom)
            atom_pop[atom] += pop;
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
    double *atomic_dens = gdft_take((size_t)(natom * ngrid) * sizeof(double));
    double *ref_dens = gdft_take_zeros((size_t)ngrid * sizeof(double));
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

    const double inv_8pi = 1.0 / (8.0 * M_PI);
    for (int64_t a = 0; a < natom; a++) {
        const double decay = (double)decays[a];
        const double pref = (double)zeff[a] * (decay * decay * decay) * inv_8pi;
        const double cx = (double)xyz[a * 3 + 0];
        const double cy = (double)xyz[a * 3 + 1];
        const double cz = (double)xyz[a * 3 + 2];
        double *ad_row = atomic_dens + a * ngrid;
        for (int64_t p = 0; p < ngrid; p++) {
            const double dx = (double)grid_pts[p * 3 + 0] - cx;
            const double dy = (double)grid_pts[p * 3 + 1] - cy;
            const double dz = (double)grid_pts[p * 3 + 2] - cz;
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double ad = (double)(pref * exp(-decay * r));
            ad_row[p] = ad;
            ref_dens[p] += ad;
        }
    }
    for (int64_t p = 0; p < ngrid; p++) {
        if (ref_dens[p] < wt_flr)
            ref_dens[p] = wt_flr;
    }
    for (int64_t a = 0; a < natom; a++) {
        const double *ad_row = atomic_dens + a * ngrid;
        double pop = 0.0;
        for (int64_t p = 0; p < ngrid; p++) {
            pop += ((double)ad_row[p] / (double)ref_dens[p]) * (double)rho[p];
        }
        pops[a] = pop;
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
