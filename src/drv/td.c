/* Davidson TDA and RPA roots of a converged restricted wave function (no XC kernel term). */
#include "priv.h"

void gdft_td_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, int is_rpa, gdft_res *res) {
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, w2 = w->w2, nfit = w->df.nfit;
    double *eps_d = w->eps, *schwarz = w->schwarz;
    float *C_f = w->C_f, *C_occ = w->C_occ, *dfb = w->dfb;
    void *opt2e = w->opt2e;
    int64_t nvirt = nmo - m.nocc;
    int64_t dim = m.nocc * nvirt;
    int64_t nstates = dim < GDFT_NROOT ? dim : GDFT_NROOT;
    int64_t max_sub = nstates * 6;
    if (max_sub > dim) max_sub = dim;

    float *gaps = malloc((size_t)dim * sizeof(float));
    for (int64_t i = 0; i < m.nocc; i++)
        for (int64_t a = 0; a < nvirt; a++)
            gaps[i * nvirt + a] = (float)(eps_d[m.nocc + a] - eps_d[i]);

    /* Build initial guess from smallest orbital energy gaps */
    float *basis = calloc((size_t)((max_sub + 2 * nstates) * dim), sizeof(float));
    float *img_p = calloc((size_t)((max_sub + 2 * nstates) * dim), sizeof(float));
    float *img_m = calloc((size_t)((max_sub + 2 * nstates) * dim), sizeof(float));
    int64_t *used = calloc((size_t)dim, sizeof(int64_t));
    for (int64_t s = 0; s < nstates; s++) {
        int64_t best = -1;
        float best_g = 1e30f;
        for (int64_t k = 0; k < dim; k++) {
            if (!used[k] && gaps[k] < best_g) { best_g = gaps[k]; best = k; }
        }
        if (best >= 0) { used[best] = 1; basis[s * dim + best] = 1.0f; }
    }
    free(used);

    float *C_virt = malloc((size_t)(n * nvirt) * sizeof(float));
    for (int64_t r = 0; r < n; r++) {
        for (int64_t col = 0; col < m.nocc; col++) C_occ[r * m.nocc + col] = C_f[r * nmo + col];
        for (int64_t col = 0; col < nvirt; col++) C_virt[r * nvirt + col] = C_f[r * nmo + m.nocc + col];
    }


    int64_t max_batch = 2 * nstates;
    float *df_right = dfb ? malloc((size_t)(max_batch * n * m.nocc) * sizeof(float)) : NULL;
    double *tr_d = calloc((size_t)(max_batch * nn), sizeof(double));
    double *tr_dt = calloc((size_t)(max_batch * nn), sizeof(double));
    double *tr_sym = calloc((size_t)(max_batch * nn), sizeof(double));
    double *tr_half = calloc((size_t)(3 * max_batch * nn), sizeof(double));
    double *tr_jk = calloc((size_t)(3 * max_batch * nn), sizeof(double));
    float *ao_tmp = malloc((size_t)nn * sizeof(float));
    float *tr_f = calloc((size_t)nn, sizeof(float));
    float *tmp_nv = calloc((size_t)(n * nvirt), sizeof(float));
    float *tmp_on = calloc((size_t)(m.nocc * n), sizeof(float));
    float *mo_coul = calloc((size_t)dim, sizeof(float));
    float *mo_dir = calloc((size_t)dim, sizeof(float));
    float *mo_tr = calloc((size_t)dim, sizeof(float));
    float *mo_xc = calloc((size_t)dim, sizeof(float));
    float *energies = calloc((size_t)nstates, sizeof(float));
    float *coeff_s = calloc((size_t)(max_sub * nstates), sizeof(float));
    float *coeff_m = calloc((size_t)(max_sub * nstates), sizeof(float));
    float *vecs_s = calloc((size_t)(nstates * dim), sizeof(float));
    float *vecs_m = calloc((size_t)(nstates * dim), sizeof(float));
    float *res0 = calloc((size_t)(nstates * dim), sizeof(float));
    float *res1 = calloc((size_t)(nstates * dim), sizeof(float));
    float *corr = calloc((size_t)(2 * nstates * dim), sizeof(float));
    int8_t *pending = malloc((size_t)nstates);

    int64_t cur_sub = nstates, done_eval = 0;
    for (int dav_it = 0; dav_it < 25; dav_it++) {
        int64_t nv = cur_sub - done_eval;
        if (nv > 0) {
            for (int64_t b = 0; b < nv; b++) {
                const float *vec = basis + (done_eval + b) * dim;
                bl.sgemm(101, 111, 112, m.nocc, n, nvirt, 1.0f, vec, nvirt, C_virt, nvirt, 0.0f, tmp_on, n);
                bl.sgemm(101, 111, 111, n, n, m.nocc, 1.0f, C_occ, m.nocc, tmp_on, n, 0.0f, tr_f, n);
                double *td = tr_d + b * nn, *tdt = tr_dt + b * nn, *ts = tr_sym + b * nn;
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++) {
                        double val = (double)tr_f[mu * n + nu];
                        td[mu * n + nu] = val;
                        tdt[nu * n + mu] = val;
                    }
                for (int64_t ii = 0; ii < nn; ii++) ts[ii] = 0.5 * (td[ii] + tdt[ii]);
            }
            int64_t td_nk = fs.hyb_x != 0.0 ? nv : 0;
            if (dfb) {
                gdft_df_coul(&bl, dfb, nfit, n, 0, NULL, 0, nfit, tr_sym, nv, NULL, tr_jk, nthreads);
                memset(tr_jk + nv * nn, 0, (size_t)(2 * nv * nn) * sizeof(double));
                if (td_nk) {
                    /* T_b = C_occ (X_b C_virt^T), so the right factor is (n, nocc) */
                    for (int64_t b = 0; b < nv; b++)
                        bl.sgemm(101, 111, 112, n, m.nocc, nvirt, 1.0f, C_virt, nvirt, basis + (done_eval + b) * dim, nvirt, 0.0f, df_right + b * n * m.nocc, m.nocc);
                    gdft_df_tk(&bl, dfb, nfit, n, C_occ, m.nocc, df_right, nv, 32, tr_jk + nv * nn, nthreads);
                }
            } else {
                double td_tol = fs.is_dft ? 1e-8 : 1e-9;
                memset(tr_half, 0, (size_t)((nv + 2 * td_nk) * nn) * sizeof(double));
                gdft_direct_jk(ci->eri, (int64_t)opt2e, w2, tr_sym, nv, td_nk ? tr_d : NULL, td_nk ? tr_dt : NULL, td_nk, 1, n, m.ao_offs, schwarz, m.nbas, td_tol, m.atm, m.natm, m.bas, m.nbas, m.env, tr_half, nthreads);
                gdft_sym_halves(tr_half, nv, n, tr_jk, nthreads);
                if (td_nk) gdft_trans_comb(tr_half + nv * nn, nv, n, tr_jk + nv * nn, nthreads);
                else memset(tr_jk + nv * nn, 0, (size_t)(2 * nv * nn) * sizeof(double));
            }
            for (int64_t b = 0; b < nv; b++) {
                int64_t v = done_eval + b;
                const float *vec = basis + v * dim;
                /* J(T_b) at tr_jk + b * nn */
                for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)tr_jk[b * nn + ii];
                bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_coul, nvirt);
                /* K(T_b) at tr_jk + (nv + b) * nn; K(T_b^T) = K(T_b)^T */
                for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)tr_jk[(nv + b) * nn + ii];
                bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_dir, nvirt);
                float cx = (float)fs.hyb_x;
                if (!is_rpa) {
                    gdft_mo_comb(1, dim, nthreads, gaps, vec, 2.0f, mo_coul, -cx, mo_dir, 0.0f, NULL, 0.0f, NULL, img_p + v * dim);
                } else {
                    bl.sgemm(101, 112, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                    bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_tr, nvirt);
                    gdft_mo_comb(1, dim, nthreads, gaps, vec, 4.0f, mo_coul, -cx, mo_dir, -cx, mo_tr, 0.0f, NULL, img_p + v * dim);
                    gdft_mo_comb(1, dim, nthreads, gaps, vec, 0.0f, mo_coul, -cx, mo_dir, +cx, mo_tr, 0.0f, NULL, img_m + v * dim);
                }
            }
        }
        done_eval = cur_sub;

        if (!is_rpa) {
            gdft_dav_tda(&bl, cur_sub, dim, nstates, nthreads, basis, img_p, energies, coeff_s, vecs_s, res0);
        } else {
            gdft_dav_rpa(&bl, cur_sub, dim, nstates, nthreads, basis, img_p, img_m, energies, coeff_s, coeff_m, vecs_s, vecs_m, res0, res1);
        }
        int all_conv = 1;
        for (int64_t s = 0; s < nstates; s++) {
            float rn = gdft_scf_max_f(dim, res0 + s * dim);
            pending[s] = rn > 1e-4f ? 1 : 0;
            if (pending[s]) all_conv = 0;
        }
        if (all_conv || cur_sub >= max_sub) break;
        int64_t corr_cnt = 0;
        gdft_dav_corr(nstates, dim, is_rpa, nthreads, 0.1f, energies, pending, gaps, res0, is_rpa ? res1 : NULL, corr, &corr_cnt);
        if (corr_cnt == 0) break;
        int64_t add_cnt = 0;
        gdft_dav_orth(&bl, corr_cnt, cur_sub, dim, nthreads, 1e-5f, corr, basis, basis + cur_sub * dim, &add_cnt);
        if (add_cnt == 0) break;
        if (cur_sub + add_cnt > max_sub) add_cnt = max_sub - cur_sub;
        cur_sub += add_cnt;
    }
    res->n_ex = (int)nstates;
    for (int s = 0; s < res->n_ex; s++) res->ex_ha[s] = (double)energies[s];

    free(gaps); free(basis); free(img_p); free(img_m); free(C_virt);
    free(tr_d); free(tr_dt); free(tr_sym); free(tr_half); free(tr_jk); free(tr_f); free(tmp_nv); free(tmp_on); free(ao_tmp);
    free(mo_coul); free(mo_dir); free(mo_tr); free(mo_xc); free(df_right);
    free(energies); free(coeff_s); free(coeff_m); free(vecs_s); free(vecs_m);
    free(res0); free(res1); free(corr); free(pending);
}
