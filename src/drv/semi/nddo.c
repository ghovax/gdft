/* Semi-empirical NDDO driver (PM7, PM6, AM1, MNDO) wrapping src/nddo.c kernels. */
#include "gdft_arena.h"
#include "gdft_nddo.h"
#include "nddo_tbl.h"
#include "../priv.h"

typedef struct {
    int64_t mpoles, slots;
    const double *wts, *pos, *rad, *coeffs;
} nddo_bas_t;
typedef struct {
    int64_t atom_cnt, wid;
    const int64_t *nums, *offs, *cnts, *prin_nums, *coul_bal, *light_ovlp, *full_core_attr, *pair_quad, *sat_bonds;
    const double *core_chgs, *slater_expn, *resons, *core_rad, *one_ctr, *gto_amps, *gto_expn, *gto_ctrs,
        *pair_expn, *pair_scls, *corr_amps, *corr_expn, *gto_corr_amps, *gto_corr_expn, *gto_corr_ctrs,
        *disp_coeffs, *disp_rad, *disp_elec, *sat_coeffs, *cov_rad, *bond_tol, *diff_forms;
    nddo_bas_t basis[3];
} nddo_atoms_t;
typedef struct {
    double feather_cut, feather_steep, ovlp_cut;
} nddo_pair_t;
typedef struct {
    double sextic_coeff, gen_scl, gen_expn, gto_cut, contact_scl, contact_limit, contact_rat;
} nddo_core_t;
typedef struct {
    double steep, rad_scl, e_scl, cut;
} nddo_disp_t;
typedef struct {
    double donor_dist, acc_cut, mid_dist, asym_tol, mid_steep, contact_dist, contact_steep, range_dist, range_steep,
        o2_amp, o2_expn, o2_dist, tet_ang, tet_tor, trigonal_ang, pyr_tor_span, pyr_ang_span, deriv_step;
} nddo_bond_t;
typedef struct {
    int64_t atom_cnt;
    const double *scls;
    const int64_t *trigonal_nbrs, *terminal, *pyr, *paired, *donors;
    const double *rad;
} nddo_sites_t;
typedef struct {
    int64_t max_iter, diis_space, diis_start, stab_tries, dense_dim, max_sub, dav_iter;
    double e_tol, err_tol, damp, hess_step, asym, stab_tol, eval_tol, ang, precond_flr;
} nddo_scf_t;
typedef struct {
    const nddo_atoms_t *atoms;
    const nddo_sites_t *sites;
    const nddo_pair_t *pairs;
    const nddo_core_t *core;
    const nddo_disp_t *disp;
    const nddo_bond_t *bonds;
    const nddo_scf_t *scf;
    const gdft_blas *blas;
    const double *e_1c, *hybrid_dips, *masses;
    const int64_t *trans;
    int64_t chg, spins, occ[2];
} nddo_model_t;

static int find_z(int z) {
    for (int i = 0; i < NDDO_NELEM; i++)
        if (NDDO_Z[i] == z)
            return i;
    return -1;
}

int gdft_nddo_run(const gdft_job *job, gdft_work work, gdft_scf_state *state, gdft_res *res) {
    const int natm = job->natm;
    if (natm <= 0)
        return -1;
    const gdft_mark amark = gdft_arena_mark();
    int *idx = gdft_take((size_t)natm * sizeof(int));
    if (!idx) {
        gdft_arena_free(amark);
        return -1;
    }
    int64_t norb = 0, wid = 1;
    double tot_chg = 0.0;
    for (int a = 0; a < natm; a++) {
        idx[a] = find_z(job->z[a]);
        if (idx[a] < 0) {
            gdft_arena_free(amark);
            return -1;
        }
        const nddo_elem_t *el = &NDDO_ELEMS[idx[a]];
        if (el->cnt > wid)
            wid = el->cnt;
        norb += el->cnt;
        tot_chg += (double)el->chg;
    }
    const int nelec = (int)llround(tot_chg) - job->charge;
    const int unpaired = (job->smult > 1 ? job->smult : 1) - 1;
    if (nelec < 0 || unpaired < 0 || unpaired > nelec || (nelec - unpaired) % 2) {
        gdft_arena_free(amark);
        return -1;
    }
    const int spins = (job->unres || unpaired > 0) ? 2 : 1;
    const int64_t na = (nelec + unpaired) / 2, nb = nelec - na;
    const int64_t occ[2] = { spins == 1 ? na : na, spins == 1 ? 0 : nb };
    const int64_t w2 = wid * wid, oc_blk = w2 * w2;
    int64_t *nums = gdft_take((size_t)natm * sizeof(int64_t)), *offs = gdft_take((size_t)(natm + 1) * sizeof(int64_t));
    int64_t *cnts = gdft_take((size_t)natm * sizeof(int64_t)), *prin = gdft_take((size_t)(natm * 3) * sizeof(int64_t));
    int64_t *cbal = gdft_take_zeros((size_t)natm * sizeof(int64_t)), *lov = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *fca = gdft_take_zeros((size_t)natm * sizeof(int64_t)), *satb = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *pquad = gdft_take_zeros((size_t)(natm * natm) * sizeof(int64_t)), *trans = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *s_trig = gdft_take_zeros((size_t)natm * sizeof(int64_t)), *s_term = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *s_pyr = gdft_take_zeros((size_t)natm * sizeof(int64_t)), *s_pair = gdft_take_zeros((size_t)natm * sizeof(int64_t));
    int64_t *s_don = gdft_take_zeros((size_t)natm * sizeof(int64_t));

    double *xyz_f = gdft_take((size_t)(natm * 3) * sizeof(double)), *chgs = gdft_take((size_t)natm * sizeof(double));
    double *slater = gdft_take((size_t)(natm * 3) * sizeof(double)), *resons = gdft_take((size_t)(natm * 3) * sizeof(double));
    double *crad = gdft_take((size_t)natm * sizeof(double)), *one_ctr = gdft_take_zeros((size_t)(natm * oc_blk) * sizeof(double));
    double *gto_a = gdft_take_zeros((size_t)(natm * 4) * sizeof(double)), *gto_e = gdft_take_zeros((size_t)(natm * 4) * sizeof(double));
    double *gto_c = gdft_take_zeros((size_t)(natm * 4) * sizeof(double));
    double *p_exp = gdft_take_zeros((size_t)(natm * natm) * sizeof(double)), *p_scl = gdft_take_zeros((size_t)(natm * natm) * sizeof(double));
    double *c_amp = gdft_take_zeros((size_t)(natm * natm) * sizeof(double)), *c_exp = gdft_take_zeros((size_t)(natm * natm) * sizeof(double));
    double *gc_a = gdft_take_zeros((size_t)(natm * natm) * sizeof(double)), *gc_e = gdft_take_zeros((size_t)(natm * natm) * sizeof(double));
    double *gc_c = gdft_take_zeros((size_t)(natm * natm) * sizeof(double));
    double *d_c = gdft_take_zeros((size_t)natm * sizeof(double)), *d_r = gdft_take_zeros((size_t)natm * sizeof(double));
    double *d_e = gdft_take_zeros((size_t)natm * sizeof(double)), *sat_c = gdft_take_zeros((size_t)natm * sizeof(double));
    double *cov_r = gdft_take((size_t)natm * sizeof(double)), *btol = gdft_take((size_t)(natm * natm) * sizeof(double));
    double *s_scl = gdft_take_zeros((size_t)natm * sizeof(double)), *s_rad = gdft_take_zeros((size_t)natm * sizeof(double));
    double *e_1c = gdft_take((size_t)norb * sizeof(double)), *hdips = gdft_take_zeros((size_t)(natm * w2 * 3) * sizeof(double));
    double *masses = gdft_take((size_t)natm * sizeof(double));

    const int is_pm7 = (job->nddo == 1 || job->nddo >= 5), is_pm6 = job->nddo == 2, is_am1 = job->nddo == 3;
    const int64_t mp[3] = { NDDO_ELEMS[0].mpoles[0], NDDO_ELEMS[0].mpoles[1], NDDO_ELEMS[0].mpoles[2] };
    const int64_t sl[3] = { NDDO_ELEMS[0].slots[0], NDDO_ELEMS[0].slots[1], NDDO_ELEMS[0].slots[2] };
    double *bw[3], *bp[3], *br[3], *bc[3];
    for (int m = 0; m < 3; m++) {
        bw[m] = gdft_take_zeros((size_t)(natm * mp[m] * sl[m]) * sizeof(double));
        bp[m] = gdft_take_zeros((size_t)(natm * mp[m] * sl[m] * 3) * sizeof(double));
        br[m] = gdft_take_zeros((size_t)(natm * mp[m] * sl[m]) * sizeof(double));
        bc[m] = gdft_take_zeros((size_t)(natm * w2 * mp[m]) * sizeof(double));
    }

    int64_t cur_off = 0;
    for (int a = 0; a < natm; a++) {
        const nddo_elem_t *el = &NDDO_ELEMS[idx[a]];
        nums[a] = el->z, offs[a] = cur_off, cnts[a] = el->cnt;
        for (int k = 0; k < 3; k++) {
            xyz_f[a * 3 + k] = (double)job->xyz[a * 3 + k];
            prin[a * 3 + k] = el->prin[k];
            slater[a * 3 + k] = el->slater[k];
            resons[a * 3 + k] = el->reson[k];
        }
        cbal[a] = el->cbal, lov[a] = el->lov, fca[a] = el->fca, chgs[a] = el->chg, crad[a] = el->crad;
        cov_r[a] = el->cov_r, masses[a] = el->mass;
        if (is_pm7 || is_pm6 || is_am1)
            for (int k = 0; k < 4; k++) {
                gto_a[a * 4 + k] = el->gto_a[k], gto_e[a * 4 + k] = el->gto_e[k], gto_c[a * 4 + k] = el->gto_c[k];
            }
        if (is_pm7) {
            satb[a] = el->satb, d_c[a] = el->disp_c, d_r[a] = el->disp_r, d_e[a] = el->disp_e, sat_c[a] = el->sat_c;
            s_trig[a] = el->trig, s_term[a] = el->term, s_pyr[a] = el->pyr, s_pair[a] = el->paired;
            s_don[a] = el->donor, s_rad[a] = el->hrad;
        }
        const int64_t ew = el->cnt * el->cnt;
        for (int64_t k = 0; k < el->oc_len; k++) {
            const int64_t flat = NDDO_OC_IDX[el->oc_off + k];
            const int64_t row = flat / ew, col = flat % ew;
            one_ctr[a * oc_blk + row * w2 + col] = NDDO_OC_VAL[el->oc_off + k];
        }
        for (int64_t i = 0; i < el->cnt; i++)
            for (int64_t j = 0; j < el->cnt; j++)
                for (int k = 0; k < 3; k++)
                    hdips[(a * w2 + i * wid + j) * 3 + k] = el->hdips[(i * el->cnt + j) * 3 + k];
        for (int k = 0; k < el->cnt; k++)
            e_1c[cur_off + k] = el->u[k == 0 ? 0 : k < 4 ? 1
                                                         : 2];
        cur_off += el->cnt;
        for (int m = 0; m < 3; m++) {
            const int64_t nms = el->mpoles[m] * el->slots[m];
            memcpy(bw[m] + a * nms, NDDO_B_WTS + el->b_off[m], (size_t)nms * sizeof(double));
            memcpy(bp[m] + a * nms * 3, NDDO_B_POS + el->b_off[m] * 3, (size_t)(nms * 3) * sizeof(double));
            memcpy(br[m] + a * nms, NDDO_B_RAD + el->b_off[m], (size_t)nms * sizeof(double));
            for (int64_t i = 0; i < el->cnt; i++)
                for (int64_t j = 0; j < el->cnt; j++)
                    memcpy(bc[m] + ((a * wid + i) * wid + j) * mp[m],
                        NDDO_B_COEF + el->b_coff[m] + (i * 9 + j) * mp[m], (size_t)mp[m] * sizeof(double));
        }
        for (int b = 0; b < natm; b++) {
            const int p = idx[a] * NDDO_NELEM + idx[b];
            btol[a * natm + b] = NDDO_BTOL[p];
            p_exp[a * natm + b] = NDDO_P_EXPN[p];
            p_scl[a * natm + b] = NDDO_P_SCL[p];
            pquad[a * natm + b] = NDDO_P_QUAD[p];
            if (is_pm7) {
                c_amp[a * natm + b] = NDDO_C_AMP[p], c_exp[a * natm + b] = NDDO_C_EXPN[p];
                gc_a[a * natm + b] = NDDO_G_AMP[p], gc_e[a * natm + b] = NDDO_G_EXPN[p], gc_c[a * natm + b] = NDDO_G_CTR[p];
            }
        }
    }
    offs[natm] = cur_off;

    const double s2 = 0.70710678, s6 = 0.40824829;
    const double forms[45] = { s2, 0, 0, 0, -s2, 0, 0, 0, 0, 0, 0, s2, 0, 0, 0, s2, 0, 0,
        -s6, 0, 0, 0, -s6, 0, 0, 0, 2.0 * s6, 0, 0, 0, 0, 0, s2, 0, s2, 0,
        0, s2, 0, s2, 0, 0, 0, 0, 0 };
    nddo_atoms_t atoms = { natm, wid, nums, offs, cnts, prin, cbal, lov, fca, pquad, satb, chgs,
        slater, resons, crad, one_ctr, gto_a, gto_e, gto_c, p_exp, p_scl, c_amp, c_exp, gc_a,
        gc_e, gc_c, d_c, d_r, d_e, sat_c, cov_r, btol, forms,
        { { mp[0], sl[0], bw[0], bp[0], br[0], bc[0] },
            { mp[1], sl[1], bw[1], bp[1], br[1], bc[1] },
            { mp[2], sl[2], bw[2], bp[2], br[2], bc[2] } } };
    const nddo_pair_t pcfg = { NDDO_PAIR_CFG[0], NDDO_PAIR_CFG[1], NDDO_PAIR_CFG[2] };
    const nddo_core_t ccfg = { NDDO_CORE_CFG[0], NDDO_CORE_CFG[1], NDDO_CORE_CFG[2], NDDO_CORE_CFG[3],
        NDDO_CORE_CFG[4], NDDO_CORE_CFG[5], NDDO_CORE_CFG[6] };
    const nddo_disp_t dcfg = { NDDO_DISP_CFG[0], NDDO_DISP_CFG[1], NDDO_DISP_CFG[2], NDDO_DISP_CFG[3] };
    const nddo_bond_t bcfg = { NDDO_BOND_CFG[0], NDDO_BOND_CFG[1], NDDO_BOND_CFG[2], NDDO_BOND_CFG[3],
        NDDO_BOND_CFG[4], NDDO_BOND_CFG[5], NDDO_BOND_CFG[6], NDDO_BOND_CFG[7],
        NDDO_BOND_CFG[8], NDDO_BOND_CFG[9], NDDO_BOND_CFG[10], NDDO_BOND_CFG[11],
        NDDO_BOND_CFG[12], NDDO_BOND_CFG[13], NDDO_BOND_CFG[14], NDDO_BOND_CFG[15],
        NDDO_BOND_CFG[16], NDDO_BOND_CFG[17] };
    const nddo_sites_t sites = { natm, s_scl, s_trig, s_term, s_pyr, s_pair, s_don, s_rad };
    const nddo_scf_t scf_s = { (int64_t)(job->scf_maxit > 0 ? job->scf_maxit : NDDO_SCF_PAR[0]),
        (int64_t)NDDO_SCF_PAR[1],
        (int64_t)NDDO_SCF_PAR[2],
        (int64_t)NDDO_SCF_PAR[3],
        200,
        12,
        24,
        1e-6,
        job->scf_err > 0.0 ? (double)job->scf_err : 1e-4,
        NDDO_SCF_PAR[6],
        NDDO_SCF_PAR[7],
        NDDO_SCF_PAR[8],
        NDDO_SCF_PAR[9],
        NDDO_SCF_PAR[10],
        NDDO_SCF_PAR[11],
        1e-4 };
    const nddo_model_t model = { &atoms, &sites, &pcfg, &ccfg, &dcfg, &bcfg, &scf_s,
        job->bl, e_1c, hdips, masses, trans, job->charge, spins, { occ[0], occ[1] } };

    double summary[5] = { 0 }, dip[3] = { 0 };
    double *dens = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(double));
    const int has_init_dm = state && state->mode != GDFT_SCF_INIT_NONE && state->dm
        && state->size == (int64_t)(spins * norb * norb);
    double *init_dens = NULL;
    if (has_init_dm) {
        init_dens = gdft_take((size_t)(spins * norb * norb) * sizeof(double));
        if (init_dens) {
#pragma omp simd
            for (int64_t i = 0; i < (int64_t)(spins * norb * norb); i++)
                init_dens[i] = (double)state->dm[i];
        }
    }
    double *coeffs = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(double));
    double *mo_eps = gdft_take_zeros((size_t)(spins * norb) * sizeof(double));
    double *fock = gdft_take_zeros((size_t)(spins * norb * norb) * sizeof(double));
    double *grad_f = res->grad ? gdft_take_zeros((size_t)(3 * natm) * sizeof(double)) : NULL;
    int64_t conv = 0, niter = 0;
    gdft_pm7_run(&model, xyz_f, init_dens, job->nthreads, summary, dens, coeffs, mo_eps, fock, dip, grad_f, &conv, &niter);
    if (state && conv && state->mode != GDFT_SCF_INIT_WFN) {
        const int64_t dlen = (int64_t)(spins * norb * norb);
        if (state->size != dlen) {
            free(state->dm);
            state->dm = malloc((size_t)dlen * sizeof(double));
            state->size = state->dm ? dlen : 0;
        }
        if (state->dm) {
            for (int64_t i = 0; i < dlen; i++)
                state->dm[i] = (double)dens[i];
            state->mode = GDFT_SCF_INIT_DENSITY;
        }
    }
    const double scale = (job->nddo == 5) ? 0.992 : (job->nddo == 6) ? 1.03
        : (job->nddo == 7)                                           ? 1.05
        : (job->nddo == 8)                                           ? 1.07
        : (job->nddo == 9)                                           ? 0.96
                                                                     : 1.0;
    res->energy = (double)summary[0] * scale;
    res->iters = (int)niter;
    res->scf_unconv = !conv;
    res->nmo = norb;
    if (res->grad && grad_f) {
        double gmax = 0.0;
        for (int i = 0; i < 3 * natm; i++) {
            res->grad[i] = (double)grad_f[i];
            gmax = fmax(gmax, fabs(res->grad[i]));
        }
        res->grad_max = gmax;
    }
    if (work == GDFT_FREQ && res->freq && conv) {
        double *hf = gdft_take_zeros((size_t)(9 * natm * natm) * sizeof(double));
        if (hf) {
            gdft_pm7_hess(&model, xyz_f, dens, job->nthreads, hf);
#pragma omp simd
            for (int i = 0; i < 9 * natm * natm; i++)
                res->freq->hess[i] = (double)hf[i];
        }
    }
    gdft_arena_free(amark);
    return 0;
}
