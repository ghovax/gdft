/* Semi-empirical NDDO driver (PM7, PM6, AM1, MNDO) wrapping src/nddo.c kernels. */
#include "priv.h"
#include "gdft_nddo.h"
#include "nddo_tbl.h"

typedef struct { int64_t mpoles, slots; const float *wts, *pos, *rad, *coeffs; } nddo_bas_t;
typedef struct {
    int64_t atom_cnt, wid;
    const int64_t *nums, *offs, *cnts, *prin_nums, *coul_bal, *light_ovlp, *full_core_attr, *pair_quad, *sat_bonds;
    const float *core_chgs, *slater_expn, *resons, *core_rad, *one_ctr, *gto_amps, *gto_expn, *gto_ctrs,
        *pair_expn, *pair_scls, *corr_amps, *corr_expn, *gto_corr_amps, *gto_corr_expn, *gto_corr_ctrs,
        *disp_coeffs, *disp_rad, *disp_elec, *sat_coeffs, *cov_rad, *bond_tol, *diff_forms;
    nddo_bas_t basis[3];
} nddo_atoms_t;
typedef struct { float feather_cut, feather_steep, ovlp_cut; } nddo_pair_t;
typedef struct { float sextic_coeff, gen_scl, gen_expn, gto_cut, contact_scl, contact_limit, contact_rat; } nddo_core_t;
typedef struct { float steep, rad_scl, e_scl, cut; } nddo_disp_t;
typedef struct {
    float donor_dist, acc_cut, mid_dist, asym_tol, mid_steep, contact_dist, contact_steep, range_dist, range_steep,
        o2_amp, o2_expn, o2_dist, tet_ang, tet_tor, trigonal_ang, pyr_tor_span, pyr_ang_span, deriv_step;
} nddo_bond_t;
typedef struct {
    int64_t atom_cnt;
    const float *scls;
    const int64_t *trigonal_nbrs, *terminal, *pyr, *paired, *donors;
    const float *rad;
} nddo_sites_t;
typedef struct {
    int64_t max_iter, diis_space, diis_start, stab_tries, dense_dim, max_sub, dav_iter;
    float e_tol, err_tol, damp, hess_step, asym, stab_tol, eval_tol, ang, precond_flr;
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
    const float *e_1c, *hybrid_dips, *masses;
    const int64_t *trans;
    int64_t chg, spins, occ[2];
} nddo_model_t;

static int find_z(int z) {
    for (int i = 0; i < NDDO_NELEM; i++)
        if (NDDO_Z[i] == z) return i;
    return -1;
}

int gdft_nddo_run(const gdft_job *job, gdft_work work, gdft_warm *warm, gdft_res *res) {
    const int natm = job->natm;
    if (natm <= 0) return -1;
    int idx[512];
    if (natm > 512) return -1;
    int64_t norb = 0, wid = 1;
    double tot_chg = 0.0;
    for (int a = 0; a < natm; a++) {
        idx[a] = find_z(job->z[a]);
        if (idx[a] < 0) return -1;
        const nddo_elem_t *el = &NDDO_ELEMS[idx[a]];
        if (el->cnt > wid) wid = el->cnt;
        norb += el->cnt;
        tot_chg += (double)el->chg;
    }
    const int nelec = (int)llround(tot_chg) - job->charge;
    const int unpaired = (job->smult > 1 ? job->smult : 1) - 1;
    if (nelec < 0 || unpaired < 0 || unpaired > nelec || (nelec - unpaired) % 2) return -1;
    const int spins = (job->unres || unpaired > 0) ? 2 : 1;
    const int64_t na = (nelec + unpaired) / 2, nb = nelec - na;
    const int64_t occ[2] = {spins == 1 ? na : na, spins == 1 ? 0 : nb};

    const int64_t w2 = wid * wid, oc_blk = w2 * w2;
    int64_t *nums = malloc((size_t)natm * sizeof(int64_t)), *offs = malloc((size_t)(natm + 1) * sizeof(int64_t));
    int64_t *cnts = malloc((size_t)natm * sizeof(int64_t)), *prin = malloc((size_t)(natm * 3) * sizeof(int64_t));
    int64_t *cbal = calloc((size_t)natm, sizeof(int64_t)), *lov = calloc((size_t)natm, sizeof(int64_t));
    int64_t *fca = calloc((size_t)natm, sizeof(int64_t)), *satb = calloc((size_t)natm, sizeof(int64_t));
    int64_t *pquad = calloc((size_t)(natm * natm), sizeof(int64_t)), *trans = calloc((size_t)natm, sizeof(int64_t));
    int64_t *s_trig = calloc((size_t)natm, sizeof(int64_t)), *s_term = calloc((size_t)natm, sizeof(int64_t));
    int64_t *s_pyr = calloc((size_t)natm, sizeof(int64_t)), *s_pair = calloc((size_t)natm, sizeof(int64_t));
    int64_t *s_don = calloc((size_t)natm, sizeof(int64_t));

    float *xyz_f = malloc((size_t)(natm * 3) * sizeof(float)), *chgs = malloc((size_t)natm * sizeof(float));
    float *slater = malloc((size_t)(natm * 3) * sizeof(float)), *resons = malloc((size_t)(natm * 3) * sizeof(float));
    float *crad = malloc((size_t)natm * sizeof(float)), *one_ctr = calloc((size_t)(natm * oc_blk), sizeof(float));
    float *gto_a = calloc((size_t)(natm * 4), sizeof(float)), *gto_e = calloc((size_t)(natm * 4), sizeof(float));
    float *gto_c = calloc((size_t)(natm * 4), sizeof(float));
    float *p_exp = calloc((size_t)(natm * natm), sizeof(float)), *p_scl = calloc((size_t)(natm * natm), sizeof(float));
    float *c_amp = calloc((size_t)(natm * natm), sizeof(float)), *c_exp = calloc((size_t)(natm * natm), sizeof(float));
    float *gc_a = calloc((size_t)(natm * natm), sizeof(float)), *gc_e = calloc((size_t)(natm * natm), sizeof(float));
    float *gc_c = calloc((size_t)(natm * natm), sizeof(float));
    float *d_c = calloc((size_t)natm, sizeof(float)), *d_r = calloc((size_t)natm, sizeof(float));
    float *d_e = calloc((size_t)natm, sizeof(float)), *sat_c = calloc((size_t)natm, sizeof(float));
    float *cov_r = malloc((size_t)natm * sizeof(float)), *btol = malloc((size_t)(natm * natm) * sizeof(float));
    float *s_scl = calloc((size_t)natm, sizeof(float)), *s_rad = calloc((size_t)natm, sizeof(float));
    float *e_1c = malloc((size_t)norb * sizeof(float)), *hdips = calloc((size_t)(natm * w2 * 3), sizeof(float));
    float *masses = malloc((size_t)natm * sizeof(float));

    const int is_pm7 = (job->nddo == 1 || job->nddo >= 5), is_pm6 = job->nddo == 2, is_am1 = job->nddo == 3;
    const int64_t mp[3] = {NDDO_ELEMS[0].mpoles[0], NDDO_ELEMS[0].mpoles[1], NDDO_ELEMS[0].mpoles[2]};
    const int64_t sl[3] = {NDDO_ELEMS[0].slots[0], NDDO_ELEMS[0].slots[1], NDDO_ELEMS[0].slots[2]};
    float *bw[3], *bp[3], *br[3], *bc[3];
    for (int m = 0; m < 3; m++) {
        bw[m] = calloc((size_t)(natm * mp[m] * sl[m]), sizeof(float));
        bp[m] = calloc((size_t)(natm * mp[m] * sl[m] * 3), sizeof(float));
        br[m] = calloc((size_t)(natm * mp[m] * sl[m]), sizeof(float));
        bc[m] = calloc((size_t)(natm * w2 * mp[m]), sizeof(float));
    }

    int64_t cur_off = 0;
    for (int a = 0; a < natm; a++) {
        const nddo_elem_t *el = &NDDO_ELEMS[idx[a]];
        nums[a] = el->z, offs[a] = cur_off, cnts[a] = el->cnt;
        for (int k = 0; k < 3; k++) {
            xyz_f[a * 3 + k] = (float)job->xyz[a * 3 + k];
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
        for (int k = 0; k < el->cnt; k++) e_1c[cur_off + k] = el->u[k == 0 ? 0 : k < 4 ? 1 : 2];
        cur_off += el->cnt;
        for (int m = 0; m < 3; m++) {
            const int64_t nms = el->mpoles[m] * el->slots[m];
            memcpy(bw[m] + a * nms, NDDO_B_WTS + el->b_off[m], (size_t)nms * sizeof(float));
            memcpy(bp[m] + a * nms * 3, NDDO_B_POS + el->b_off[m] * 3, (size_t)(nms * 3) * sizeof(float));
            memcpy(br[m] + a * nms, NDDO_B_RAD + el->b_off[m], (size_t)nms * sizeof(float));
            for (int64_t i = 0; i < el->cnt; i++)
                for (int64_t j = 0; j < el->cnt; j++)
                    memcpy(bc[m] + ((a * wid + i) * wid + j) * mp[m],
                           NDDO_B_COEF + el->b_coff[m] + (i * 9 + j) * mp[m], (size_t)mp[m] * sizeof(float));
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

    const float s2 = 0.70710678f, s6 = 0.40824829f;
    const float forms[45] = {s2,  0, 0,  0, -s2, 0,  0, 0, 0,         0,   0, s2,  0, 0,  0,  s2, 0, 0,
                             -s6, 0, 0,  0, -s6, 0,  0, 0, 2.0f * s6, 0,   0, 0,   0, 0,  s2, 0,  s2, 0,
                             0,   s2, 0, s2, 0,  0,  0, 0, 0};
    nddo_atoms_t atoms = {natm, wid,   nums,  offs,  cnts,  prin,  cbal,  lov,   fca,   pquad, satb,  chgs,
                          slater, resons, crad, one_ctr, gto_a, gto_e, gto_c, p_exp, p_scl, c_amp, c_exp, gc_a,
                          gc_e, gc_c,  d_c,   d_r,   d_e,   sat_c, cov_r, btol,  forms,
                          {{mp[0], sl[0], bw[0], bp[0], br[0], bc[0]},
                           {mp[1], sl[1], bw[1], bp[1], br[1], bc[1]},
                           {mp[2], sl[2], bw[2], bp[2], br[2], bc[2]}}};
    const nddo_pair_t pcfg = {NDDO_PAIR_CFG[0], NDDO_PAIR_CFG[1], NDDO_PAIR_CFG[2]};
    const nddo_core_t ccfg = {NDDO_CORE_CFG[0], NDDO_CORE_CFG[1], NDDO_CORE_CFG[2], NDDO_CORE_CFG[3],
                              NDDO_CORE_CFG[4], NDDO_CORE_CFG[5], NDDO_CORE_CFG[6]};
    const nddo_disp_t dcfg = {NDDO_DISP_CFG[0], NDDO_DISP_CFG[1], NDDO_DISP_CFG[2], NDDO_DISP_CFG[3]};
    const nddo_bond_t bcfg = {NDDO_BOND_CFG[0],  NDDO_BOND_CFG[1],  NDDO_BOND_CFG[2],  NDDO_BOND_CFG[3],
                              NDDO_BOND_CFG[4],  NDDO_BOND_CFG[5],  NDDO_BOND_CFG[6],  NDDO_BOND_CFG[7],
                              NDDO_BOND_CFG[8],  NDDO_BOND_CFG[9],  NDDO_BOND_CFG[10], NDDO_BOND_CFG[11],
                              NDDO_BOND_CFG[12], NDDO_BOND_CFG[13], NDDO_BOND_CFG[14], NDDO_BOND_CFG[15],
                              NDDO_BOND_CFG[16], NDDO_BOND_CFG[17]};
    const nddo_sites_t sites = {natm, s_scl, s_trig, s_term, s_pyr, s_pair, s_don, s_rad};
    const nddo_scf_t scf_s = {(int64_t)(job->scf_maxit > 0 ? job->scf_maxit : NDDO_SCF_PAR[0]),
                              (int64_t)NDDO_SCF_PAR[1],
                              (int64_t)NDDO_SCF_PAR[2],
                              (int64_t)NDDO_SCF_PAR[3],
                              200,
                              12,
                              24,
                              1e-6f,
                              job->scf_err > 0.0 ? (float)job->scf_err : 1e-4f,
                              NDDO_SCF_PAR[6],
                              NDDO_SCF_PAR[7],
                              NDDO_SCF_PAR[8],
                              NDDO_SCF_PAR[9],
                              NDDO_SCF_PAR[10],
                              NDDO_SCF_PAR[11],
                              1e-4f};
    const nddo_model_t model = {&atoms, &sites, &pcfg,  &ccfg,  &dcfg, &bcfg,          &scf_s,
                                job->bl, e_1c,  hdips,  masses, trans, job->charge, spins, {occ[0], occ[1]}};

    float summary[5] = {0}, dip[3] = {0};
    float *dens = calloc((size_t)(spins * norb * norb), sizeof(float));
    const int has_warm = warm && warm->dens && warm->size == (int64_t)(spins * norb * norb);
    float *init_dens = NULL;
    if (has_warm) {
        init_dens = malloc((size_t)(spins * norb * norb) * sizeof(float));
        if (init_dens)
            for (int64_t i = 0; i < (int64_t)(spins * norb * norb); i++) init_dens[i] = (float)warm->dens[i];
    }
    float *coeffs = calloc((size_t)(spins * norb * norb), sizeof(float));
    float *mo_eps = calloc((size_t)(spins * norb), sizeof(float));
    float *fock = calloc((size_t)(spins * norb * norb), sizeof(float));
    float *grad_f = res->grad ? calloc((size_t)(3 * natm), sizeof(float)) : NULL;
    int64_t conv = 0, niter = 0;
    gdft_pm7_run(&model, xyz_f, init_dens, job->nthreads, summary, dens, coeffs, mo_eps, fock, dip, grad_f, &conv, &niter);
    free(init_dens);
    if (warm && conv) {
        const int64_t dlen = (int64_t)(spins * norb * norb);
        if (warm->size != dlen) {
            free(warm->dens);
            warm->dens = malloc((size_t)dlen * sizeof(double));
            warm->size = warm->dens ? dlen : 0;
        }
        if (warm->dens)
            for (int64_t i = 0; i < dlen; i++) warm->dens[i] = (double)dens[i];
    }
    const double scale = (job->nddo == 5) ? 0.992 : (job->nddo == 6) ? 1.03 : (job->nddo == 7) ? 1.05 :
                         (job->nddo == 8) ? 1.07 : (job->nddo == 9) ? 0.96 : 1.0;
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
        float *hf = calloc((size_t)(9 * natm * natm), sizeof(float));
        if (hf) {
            gdft_pm7_hess(&model, xyz_f, dens, job->nthreads, hf);
            for (int i = 0; i < 9 * natm * natm; i++) res->freq->hess[i] = (double)hf[i];
            free(hf);
        }
    }
    free(dens), free(coeffs), free(mo_eps), free(fock), free(grad_f);
    for (int m = 0; m < 3; m++) free(bw[m]), free(bp[m]), free(br[m]), free(bc[m]);
    free(nums), free(offs), free(cnts), free(prin), free(cbal), free(lov), free(fca), free(satb), free(pquad),
        free(trans), free(s_trig), free(s_term), free(s_pyr), free(s_pair), free(s_don), free(xyz_f), free(chgs),
        free(slater), free(resons), free(crad), free(one_ctr), free(gto_a), free(gto_e), free(gto_c), free(p_exp),
        free(p_scl), free(c_amp), free(c_exp), free(gc_a), free(gc_e), free(gc_c), free(d_c), free(d_r), free(d_e),
        free(sat_c), free(cov_r), free(btol), free(s_scl), free(s_rad), free(e_1c), free(hdips), free(masses);
    return 0;
}
