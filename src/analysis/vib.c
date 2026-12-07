/* Vibrations, thermochemistry, polarizability and magnetic shielding. */
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static const double _GRIMME_B_AV = 1.0e-44;
static const double _VIB_WN_CUT = 1.0;
static const double _VIB_EXP_CUT = 500.0;

int gdft_rigid_modes(const gdft_blas *blas, int64_t natom, const double *masses, const double *xyz,
    double rank_tol, double *out_bas, int64_t *out_rank) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("natom", natom);
    const int64_t ncoord = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    double *motions = gdft_take_zeros((size_t)(6 * ncoord) * sizeof(double));
    double *gram = gdft_take((size_t)36 * sizeof(double));
    double *evals = gdft_take((size_t)6 * sizeof(double));
    double *right = gdft_take((size_t)ncoord * sizeof(double));

    double tot_mass = 0.0;
    double com[3] = { 0.0, 0.0, 0.0 };
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        if (m <= 0.0) {
            gdft_arena_free(mark);
            return 1;
        }
        tot_mass += m;
        com[0] += m * (double)xyz[a * 3 + 0];
        com[1] += m * (double)xyz[a * 3 + 1];
        com[2] += m * (double)xyz[a * 3 + 2];
    }
    if (tot_mass <= 0.0) {
        gdft_arena_free(mark);
        return 1;
    }
    com[0] /= tot_mass;
    com[1] /= tot_mass;
    com[2] /= tot_mass;

    for (int64_t a = 0; a < natom; a++) {
        const double r = sqrt((double)masses[a]);
        const double x = (double)xyz[a * 3 + 0] - com[0];
        const double y = (double)xyz[a * 3 + 1] - com[1];
        const double z = (double)xyz[a * 3 + 2] - com[2];
        /* Translations: rows 0, 2, 4 */
        motions[0 * ncoord + a * 3 + 0] = r;
        motions[2 * ncoord + a * 3 + 1] = r;
        motions[4 * ncoord + a * 3 + 2] = r;
        /* Rotations: e_x x r_a, e_y x r_a, e_z x r_a -> rows 1, 3, 5 */
        motions[1 * ncoord + a * 3 + 1] = -r * z;
        motions[1 * ncoord + a * 3 + 2] = r * y;
        motions[3 * ncoord + a * 3 + 0] = r * z;
        motions[3 * ncoord + a * 3 + 2] = -r * x;
        motions[5 * ncoord + a * 3 + 0] = -r * y;
        motions[5 * ncoord + a * 3 + 1] = r * x;
    }

    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 6, 6, ncoord, 1.0, motions, ncoord, motions, ncoord, 0.0, gram, 6);
    if (gdft_eigh(blas, 6, gram, evals)) {
        gdft_arena_free(mark);
        return 1;
    }

    const double max_sv = sqrt(evals[5] > 0.0 ? evals[5] : 0.0);
    const double cut = (double)rank_tol * max_sv;
    int64_t rank = 0;
    for (int idx = 5; idx >= 0; idx--) {
        const double sv = sqrt(evals[idx] > 0.0 ? evals[idx] : 0.0);
        if (sv <= cut)
            continue;
        const double inv_sv = 1.0 / sv;
        const double *u_row = gram + idx * 6;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, ncoord, 6, inv_sv, u_row, 6, motions, ncoord, 0.0, right, ncoord);
        double *dst = out_bas + rank * ncoord;
        for (int64_t c = 0; c < ncoord; c++)
            dst[c] = (double)right[c];
        rank++;
    }
    *out_rank = rank;
    gdft_arena_free(mark);
    return 0;
}

int gdft_harm(const gdft_blas *blas, int64_t natom, const double *masses, const double *hess,
    const double *rigid, int64_t rigid_rank, const double *dip_derivs,
    double wnum_fac, double wnum_e_val, double ir_fac,
    double *out_wnums, double *out_modes, double *out_zpe, double *out_ir) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("natom", natom);
    const int64_t ncoord = 3 * natom;
    const int64_t nmodes = ncoord - rigid_rank;
    if (nmodes <= 0) {
        *out_zpe = 0.0;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *qr_w = gdft_take((size_t)(rigid_rank * ncoord + 1) * sizeof(double));
    double *qr_tau = gdft_take((size_t)(rigid_rank + 1) * sizeof(double));
    double *root = gdft_take((size_t)ncoord * sizeof(double));
    double *wtd = gdft_take((size_t)(ncoord * ncoord) * sizeof(double));
    double *internal = gdft_take((size_t)(nmodes * ncoord) * sizeof(double));
    double *half = gdft_take((size_t)(nmodes * ncoord) * sizeof(double));
    double *h_int_d = gdft_take((size_t)(nmodes * nmodes) * sizeof(double));
    double *evals_d = gdft_take((size_t)nmodes * sizeof(double));
    double *evecs_d = gdft_take((size_t)(nmodes * nmodes) * sizeof(double));
    double *mwc_d = gdft_take((size_t)(ncoord * nmodes) * sizeof(double));
    double *mwc = gdft_take((size_t)(ncoord * nmodes) * sizeof(double));

    for (int64_t a = 0; a < natom; a++) {
        if (masses[a] <= 0.0) {
            gdft_arena_free(mark);
            return 1;
        }
        const double r = sqrt((double)masses[a]);
        root[a * 3 + 0] = r;
        root[a * 3 + 1] = r;
        root[a * 3 + 2] = r;
    }
    for (int64_t i = 0; i < ncoord; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double sym = 0.5 * ((double)hess[i * ncoord + j] + (double)hess[j * ncoord + i]) / (root[i] * root[j]);
            wtd[i * ncoord + j] = sym;
            wtd[j * ncoord + i] = sym;
        }
    }

    /* Build orthonormal basis of orthogonal complement of rigid modes via Householder LQ. */
    if (rigid_rank > 0)
        memcpy(qr_w, rigid, (size_t)(rigid_rank * ncoord) * sizeof(double));
    for (int64_t k = 0; k < rigid_rank; k++) {
        double *vk = qr_w + k * ncoord;
        double norm2 = 0.0;
        for (int64_t c = k; c < ncoord; c++)
            norm2 += vk[c] * vk[c];
        const double norm = sqrt(norm2);
        if (norm > 1.0e-14) {
            const double alpha = vk[k] >= 0.0 ? -norm : norm;
            vk[k] -= alpha;
            double vnorm2 = 0.0;
            for (int64_t c = k; c < ncoord; c++)
                vnorm2 += vk[c] * vk[c];
            const double tau = 2.0 / vnorm2;
            qr_tau[k] = tau;
            for (int64_t j = k + 1; j < rigid_rank; j++) {
                double *wj = qr_w + j * ncoord;
                double dot = 0.0;
                for (int64_t c = k; c < ncoord; c++)
                    dot += wj[c] * vk[c];
                const double sc = tau * dot;
                for (int64_t c = k; c < ncoord; c++)
                    wj[c] -= sc * vk[c];
            }
        } else {
            qr_tau[k] = 0.0;
        }
    }
    memset(internal, 0, (size_t)(nmodes * ncoord) * sizeof(double));
    for (int64_t i = 0; i < nmodes; i++)
        internal[i * ncoord + (rigid_rank + i)] = 1.0;
    for (int64_t k = rigid_rank - 1; k >= 0; k--) {
        const double tau = qr_tau[k];
        if (tau == 0.0)
            continue;
        const double *vk = qr_w + k * ncoord;
        for (int64_t i = 0; i < nmodes; i++) {
            double *row = internal + i * ncoord;
            double dot = 0.0;
            for (int64_t c = k; c < ncoord; c++)
                dot += row[c] * vk[c];
            const double sc = tau * dot;
            for (int64_t c = k; c < ncoord; c++)
                row[c] -= sc * vk[c];
        }
    }

    /* h_int_d = internal @ weighted @ internal^T */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmodes, ncoord, ncoord, 1.0, internal, ncoord, wtd, ncoord, 0.0,
        half, ncoord);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmodes, nmodes, ncoord, 1.0, half, ncoord, internal, ncoord, 0.0, h_int_d,
        nmodes);
    for (int64_t i = 0; i < nmodes; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * (h_int_d[i * nmodes + j] + h_int_d[j * nmodes + i]);
            h_int_d[i * nmodes + j] = val;
            h_int_d[j * nmodes + i] = val;
        }
    }
    if (gdft_eigh(blas, nmodes, h_int_d, evals_d)) {
        gdft_arena_free(mark);
        return 1;
    }

    double zpe_sum = 0.0;
    for (int64_t m = 0; m < nmodes; m++) {
        const double ev = evals_d[m];
        const double wn = (ev < 0.0 ? -1.0 : 1.0) * sqrt(fabs(ev)) * (double)wnum_fac;
        out_wnums[m] = (double)wn;
        if (wn > 0.0)
            zpe_sum += wn;
    }
    *out_zpe = (double)(0.5 * zpe_sum * (double)wnum_e_val);

    /* evecs_d has eigenvectors as columns (transpose of h_int_d) */
    for (int64_t m = 0; m < nmodes; m++) {
        for (int64_t j = 0; j < nmodes; j++) {
            evecs_d[j * nmodes + m] = h_int_d[m * nmodes + j];
        }
    }
    /* mwc_d (ncoord, nmodes) = internal^T @ evecs_d */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncoord, nmodes, nmodes, 1.0, internal, ncoord, evecs_d, nmodes, 0.0, mwc_d,
        nmodes);
    for (int64_t i = 0; i < ncoord; i++) {
        const double inv_r = 1.0 / root[i];
        for (int64_t m = 0; m < nmodes; m++) {
            mwc[i * nmodes + m] = (double)(mwc_d[i * nmodes + m] * inv_r);
        }
    }

    if (dip_derivs != NULL && out_ir != NULL) {
        double *mode_dip = gdft_take((size_t)(nmodes * 3) * sizeof(double));
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmodes, 3, ncoord, 1.0, mwc, nmodes, dip_derivs, 3, 0.0, mode_dip,
            3);
        for (int64_t m = 0; m < nmodes; m++) {
            const double dx = mode_dip[m * 3 + 0];
            const double dy = mode_dip[m * 3 + 1];
            const double dz = mode_dip[m * 3 + 2];
            out_ir[m] = ir_fac * (dx * dx + dy * dy + dz * dz);
        }
    }

    if (out_modes != NULL) {
        for (int64_t m = 0; m < nmodes; m++) {
            double norm_sq = 0.0;
            for (int64_t i = 0; i < ncoord; i++) {
                const double val = mwc[i * nmodes + m];
                norm_sq += (double)val * (double)val;
            }
            const double inv_norm = norm_sq > 0.0 ? (double)(1.0 / sqrt(norm_sq)) : 0.0;
            double *dst = out_modes + m * ncoord;
            for (int64_t i = 0; i < ncoord; i++) {
                dst[i] = mwc[i * nmodes + m] * inv_norm;
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}

int gdft_inertia(const gdft_blas *blas, int64_t natom, const double *masses, const double *xyz, double *moments,
    double *axes) {
    GDFT_SPAN_FN("analysis");
    double tot_mass = 0.0;
    double com[3] = { 0.0, 0.0, 0.0 };
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        if (m < 0.0)
            return 1;
        tot_mass += m;
        for (int k = 0; k < 3; k++)
            com[k] += m * (double)xyz[a * 3 + k];
    }
    if (tot_mass <= 0.0)
        return 1;
    for (int k = 0; k < 3; k++)
        com[k] /= tot_mass;
    double inert[9] = { 0.0 };
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        double r[3], r2 = 0.0;
        for (int k = 0; k < 3; k++)
            r[k] = (double)xyz[a * 3 + k] - com[k], r2 += r[k] * r[k];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                inert[i * 3 + j] += m * ((i == j ? r2 : 0.0) - r[i] * r[j]);
    }
    if (gdft_eigh(blas, 3, inert, moments))
        return 1;
    for (int i = 0; i < 3; i++)
        if (moments[i] < 0.0)
            moments[i] = 0.0;
    memcpy(axes, inert, sizeof(inert));
    return 0;
}

int gdft_rot_terms(const gdft_blas *blas, int64_t natom, const double *masses, const double *xyz,
    double temp, int64_t sym_num, double lin_tol, double *out_e,
    double *out_ent) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 1 || temp <= 0.0 || sym_num <= 0) {
        *out_e = 0.0;
        *out_ent = 0.0;
        return 0;
    }
    const double kb_eh = GDFT_BOLTZMANN_JK / GDFT_HARTREE_J;

    double prin[3], axes[9];
    if (gdft_inertia(blas, natom, masses, xyz, prin, axes))
        return 1;

    const double inert_scl = GDFT_DALTON_KG * (GDFT_BOHR_M * GDFT_BOHR_M);
    const double fac = 8.0 * M_PI * M_PI * GDFT_BOLTZMANN_JK * temp / (GDFT_PLANCK_JS * GDFT_PLANCK_JS);
    if (prin[0] < lin_tol) {
        const double q_rot = fac * (prin[2] * inert_scl) / (double)sym_num;
        *out_e = kb_eh * temp;
        *out_ent = q_rot > 0.0 ? kb_eh * (log(q_rot) + 1.0) : 0.0;
    } else {
        const double q_rot = sqrt(M_PI) * sqrt((fac * prin[0] * inert_scl) * (fac * prin[1] * inert_scl) * (fac * prin[2] * inert_scl)) / (double)sym_num;
        *out_e = 1.5 * kb_eh * temp;
        *out_ent = q_rot > 0.0 ? kb_eh * (log(q_rot) + 1.5) : 0.0;
    }
    return 0;
}

void gdft_vib_terms(int64_t nmodes, const double *wnums, double temp,
    double quasi_rrho_cut, double wnum_e_val, double hz_per_eh,
    double *out_e, double *out_ent) {
    GDFT_SPAN_FN("analysis");
    if (temp <= 0.0) {
        *out_e = 0.0;
        *out_ent = 0.0;
        return;
    }
    const double kb_eh = GDFT_BOLTZMANN_JK / GDFT_HARTREE_J;
    const double boltzmann_e = kb_eh * temp;

    double e_tot = 0.0;
    double ent_tot = 0.0;
    for (int64_t i = 0; i < nmodes; i++) {
        const double wn = (double)wnums[i];
        if (wn <= _VIB_WN_CUT)
            continue;
        const double quantum = wn * wnum_e_val;
        const double rat = quantum / boltzmann_e;
        double harm_ent = 0.0;
        if (rat > _VIB_EXP_CUT) {
            e_tot += 0.5 * quantum;
        } else {
            const double exp_rat = exp(rat);
            e_tot += quantum * (0.5 + 1.0 / (exp_rat - 1.0));
            harm_ent = kb_eh * (rat / (exp_rat - 1.0) - log1p(-exp(-rat)));
        }
        if (quasi_rrho_cut > 0.0) {
            const double freq_hz = quantum * hz_per_eh;
            const double ref_mom = GDFT_PLANCK_JS / (8.0 * M_PI * M_PI * freq_hz);
            const double eff_mom = (ref_mom * _GRIMME_B_AV) / (ref_mom + _GRIMME_B_AV);
            const double rotor_ent = kb_eh * (0.5 + log(sqrt(8.0 * M_PI * M_PI * M_PI * eff_mom * GDFT_BOLTZMANN_JK * temp / (GDFT_PLANCK_JS * GDFT_PLANCK_JS))));
            const double rat_cut = quasi_rrho_cut / wn;
            const double wt = 1.0 / (1.0 + rat_cut * rat_cut * rat_cut * rat_cut);
            ent_tot += wt * harm_ent + (1.0 - wt) * rotor_ent;
        } else {
            ent_tot += harm_ent;
        }
    }
    *out_e = e_tot;
    *out_ent = ent_tot;
}

/* Compute (3, nocc * nvirt) occupied-virtual projections for 3 Cartesian components of a (3, nao, nao) operator. */
