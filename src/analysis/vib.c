/* Vibrations, thermochemistry, polarizability and magnetic shielding. */
#include "../../include/gdft/gdft_trc.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

int gdft_rigid_modes(const gdft_blas *blas, int64_t natom, const float *masses, const float *xyz,
    float rank_tol, float *out_bas, int64_t *out_rank) {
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
        tot_mass += m;
        com[0] += m * (double)xyz[a * 3 + 0];
        com[1] += m * (double)xyz[a * 3 + 1];
        com[2] += m * (double)xyz[a * 3 + 2];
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
        float *dst = out_bas + rank * ncoord;
        for (int64_t c = 0; c < ncoord; c++)
            dst[c] = (float)right[c];
        rank++;
    }
    *out_rank = rank;
    gdft_arena_free(mark);
    return 0;
}

int gdft_harm(const gdft_blas *blas, int64_t natom, const float *masses, const float *hess,
    const float *rigid, int64_t rigid_rank, const float *dip_derivs,
    float wnum_fac, float wnum_e_val, float ir_fac,
    float *out_wnums, float *out_modes, float *out_zpe, float *out_ir) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("natom", natom);
    const int64_t ncoord = 3 * natom;
    const int64_t nmodes = ncoord - rigid_rank;
    if (nmodes <= 0) {
        *out_zpe = 0.0F;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *proj = gdft_take((size_t)(ncoord * ncoord) * sizeof(double));
    double *p_evals = gdft_take((size_t)ncoord * sizeof(double));
    float *root = gdft_take((size_t)ncoord * sizeof(float));
    float *wtd = gdft_take((size_t)(ncoord * ncoord) * sizeof(float));
    float *internal = gdft_take((size_t)(nmodes * ncoord) * sizeof(float));
    float *half = gdft_take((size_t)(nmodes * ncoord) * sizeof(float));
    float *h_int = gdft_take((size_t)(nmodes * nmodes) * sizeof(float));
    double *h_int_d = gdft_take((size_t)(nmodes * nmodes) * sizeof(double));
    double *evals_d = gdft_take((size_t)nmodes * sizeof(double));
    float *evecs = gdft_take((size_t)(nmodes * nmodes) * sizeof(float));
    float *mwc = gdft_take((size_t)(ncoord * nmodes) * sizeof(float));

    for (int64_t a = 0; a < natom; a++) {
        const float r = sqrtf(masses[a]);
        root[a * 3 + 0] = r;
        root[a * 3 + 1] = r;
        root[a * 3 + 2] = r;
    }
    for (int64_t i = 0; i < ncoord; i++) {
        for (int64_t j = 0; j < ncoord; j++) {
            wtd[i * ncoord + j] = hess[i * ncoord + j] / (root[i] * root[j]);
        }
    }

    /* Projector P = I - rigid^T @ rigid; eigenvectors with eigenvalue ~1 span the internal space */
    for (int64_t i = 0; i < ncoord; i++) {
        for (int64_t j = 0; j < ncoord; j++) {
            double dot_r = 0.0;
            for (int64_t r = 0; r < rigid_rank; r++) {
                dot_r += (double)rigid[r * ncoord + i] * (double)rigid[r * ncoord + j];
            }
            proj[i * ncoord + j] = (i == j ? 1.0 : 0.0) - dot_r;
        }
    }
    if (gdft_eigh(blas, ncoord, proj, p_evals)) {
        gdft_arena_free(mark);
        return 1;
    }
    for (int64_t m = 0; m < nmodes; m++) {
        const double *src = proj + (rigid_rank + m) * ncoord;
        float *dst = internal + m * ncoord;
        for (int64_t c = 0; c < ncoord; c++)
            dst[c] = (float)src[c];
    }

    /* h_int = internal @ weighted @ internal^T */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmodes, ncoord, ncoord, 1.0F, internal, ncoord, wtd, ncoord, 0.0F,
        half, ncoord);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nmodes, nmodes, ncoord, 1.0F, half, ncoord, internal, ncoord, 0.0F, h_int,
        nmodes);
    for (int64_t i = 0; i < nmodes; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * ((double)h_int[i * nmodes + j] + (double)h_int[j * nmodes + i]);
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
        out_wnums[m] = (float)wn;
        if (wn > 0.0)
            zpe_sum += wn;
    }
    *out_zpe = (float)(0.5 * zpe_sum * (double)wnum_e_val);

    /* evecs has eigenvectors as columns (transpose of h_int_d) */
    for (int64_t m = 0; m < nmodes; m++) {
        for (int64_t j = 0; j < nmodes; j++) {
            evecs[j * nmodes + m] = (float)h_int_d[m * nmodes + j];
        }
    }
    /* mwc (ncoord, nmodes) = internal^T @ evecs */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, ncoord, nmodes, nmodes, 1.0F, internal, ncoord, evecs, nmodes, 0.0F, mwc,
        nmodes);
    for (int64_t i = 0; i < ncoord; i++) {
        const float inv_r = 1.0F / root[i];
        for (int64_t m = 0; m < nmodes; m++) {
            mwc[i * nmodes + m] *= inv_r;
        }
    }

    if (dip_derivs != NULL && out_ir != NULL) {
        float *mode_dip = gdft_take((size_t)(nmodes * 3) * sizeof(float));
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmodes, 3, ncoord, 1.0F, mwc, nmodes, dip_derivs, 3, 0.0F, mode_dip,
            3);
        for (int64_t m = 0; m < nmodes; m++) {
            const float dx = mode_dip[m * 3 + 0];
            const float dy = mode_dip[m * 3 + 1];
            const float dz = mode_dip[m * 3 + 2];
            out_ir[m] = ir_fac * (dx * dx + dy * dy + dz * dz);
        }
    }

    if (out_modes != NULL) {
        for (int64_t m = 0; m < nmodes; m++) {
            double norm_sq = 0.0;
            for (int64_t i = 0; i < ncoord; i++) {
                const float val = mwc[i * nmodes + m];
                norm_sq += (double)val * (double)val;
            }
            const float inv_norm = norm_sq > 0.0 ? (float)(1.0 / sqrt(norm_sq)) : 0.0F;
            float *dst = out_modes + m * ncoord;
            for (int64_t i = 0; i < ncoord; i++) {
                dst[i] = mwc[i * nmodes + m] * inv_norm;
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}

int gdft_inertia(const gdft_blas *blas, int64_t natom, const float *masses, const float *xyz, double *moments,
    double *axes) {
    GDFT_SPAN_FN("analysis");
    double tot_mass = 0.0;
    double com[3] = { 0.0, 0.0, 0.0 };
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        tot_mass += m;
        for (int k = 0; k < 3; k++)
            com[k] += m * (double)xyz[a * 3 + k];
    }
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

int gdft_rot_terms(const gdft_blas *blas, int64_t natom, const float *masses, const float *xyz,
    double temp, int64_t sym_num, double lin_tol, double *out_e,
    double *out_ent) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("natom", natom);
    if (natom <= 1) {
        *out_e = 0.0;
        *out_ent = 0.0;
        return 0;
    }
    const double kb_j = 1.380649e-23;
    const double h_js = 6.62607015e-34;
    const double j_per_eh = 4.3597447222071e-18;
    const double kb_eh = kb_j / j_per_eh;
    const double kg_per_da = 1.66053906660e-27;
    const double m_per_bohr = 5.29177210903e-11;

    double prin[3], axes[9];
    if (gdft_inertia(blas, natom, masses, xyz, prin, axes))
        return 1;

    const double inert_scl = kg_per_da * (m_per_bohr * m_per_bohr);
    const double fac = 8.0 * M_PI * M_PI * kb_j * temp / (h_js * h_js);
    if (prin[0] < lin_tol) {
        const double q_rot = fac * (prin[2] * inert_scl) / (double)sym_num;
        *out_e = kb_eh * temp;
        *out_ent = kb_eh * (log(q_rot > 1.0 ? q_rot : 1.0) + 1.0);
    } else {
        const double q_rot = sqrt(M_PI) * sqrt((fac * prin[0] * inert_scl) * (fac * prin[1] * inert_scl) * (fac * prin[2] * inert_scl)) / (double)sym_num;
        *out_e = 1.5 * kb_eh * temp;
        *out_ent = kb_eh * (log(q_rot > 1.0 ? q_rot : 1.0) + 1.5);
    }
    return 0;
}

void gdft_vib_terms(int64_t nmodes, const float *wnums, double temp,
    double quasi_rrho_cut, double wnum_e_val, double hz_per_eh,
    double *out_e, double *out_ent) {
    GDFT_SPAN_FN("analysis");
    const double kb_j = 1.380649e-23;
    const double h_js = 6.62607015e-34;
    const double j_per_eh = 4.3597447222071e-18;
    const double kb_eh = kb_j / j_per_eh;
    const double b_av = 1.0e-44;
    const double boltzmann_e = kb_eh * temp;

    double e_tot = 0.0;
    double ent_tot = 0.0;
    for (int64_t i = 0; i < nmodes; i++) {
        const double wn = (double)wnums[i];
        if (wn <= 1.0)
            continue;
        const double quantum = wn * wnum_e_val;
        const double rat = quantum / boltzmann_e;
        double harm_ent = 0.0;
        if (rat > 500.0) {
            e_tot += 0.5 * quantum;
        } else {
            const double exp_rat = exp(rat);
            e_tot += quantum * (0.5 + 1.0 / (exp_rat - 1.0));
            harm_ent = kb_eh * (rat / (exp_rat - 1.0) - log1p(-exp(-rat)));
        }
        if (quasi_rrho_cut > 0.0) {
            const double freq_hz = quantum * hz_per_eh;
            const double ref_mom = h_js / (8.0 * M_PI * M_PI * freq_hz);
            const double eff_mom = (ref_mom * b_av) / (ref_mom + b_av);
            const double rotor_ent = kb_eh * (0.5 + log(sqrt(8.0 * M_PI * M_PI * M_PI * eff_mom * kb_j * temp / (h_js * h_js))));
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
