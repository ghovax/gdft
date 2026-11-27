/* Davidson TDA and RPA roots of a converged restricted wave function (no XC kernel term), their transition
 * moments, oscillator strengths and leading orbital pairs. */
#include "priv.h"
#include "../../include/gdft/gdft_trc.h"

/* Davidson limits: subspace vectors per root, iterations and largest residual element at convergence. Strengths need
 * tighter roots than energies, which are second order in the residual. */
enum { TD_SUBSPACE = 16, TD_MAXIT = 40 };
static const float TD_RESID = 2e-5f;

/* AO integrals of a vector operator in float32 for the moment kernel; the libcint buffer is double */
static float *vector_ints(int64_t fn, const gdft_mol *m, int nthreads) {
    const int64_t n = m->nao, len = 3 * n * n;
    const int64_t shs[2] = {0, m->nbas};
    const int64_t wsize = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    double *wide = calloc((size_t)len, sizeof(double));
    float *out = malloc((size_t)len * sizeof(float));
    if (wide && out) {
        gdft_int_mat(fn, 0, wsize, wide, m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas,
                     m->env, nthreads);
        for (int64_t i = 0; i < len; i++) out[i] = (float)wide[i];
    } else {
        free(out);
        out = NULL;
    }
    free(wide);
    return out;
}

/* orbital pairs above the cut, X first and Y second, in orbital order */
static void list_pairs(int64_t o, int64_t v, const float *sum, const float *diff, gdft_excont *out, int *count) {
    *count = 0;
    for (int deexc = 0; deexc < (diff ? 2 : 1); deexc++)
        for (int64_t k = 0; k < o * v && *count < GDFT_NCONT; k++) {
            /* X = (plus + minus) / 2 and Y = (plus - minus) / 2; TDA has X only */
            const float amp = !diff ? sum[k] : 0.5f * (deexc ? sum[k] - diff[k] : sum[k] + diff[k]);
            const float c = amp * (float)M_SQRT1_2;
            if (fabsf(c) > GDFT_EXC_CUT)
                out[(*count)++] = (gdft_excont){(int32_t)(k / v), (int32_t)(o + k % v), deexc, c};
        }
}

/* plus = X + Y and minus = X - Y of every state; minus is null for TDA */
static void state_properties(const gdft_job *job, const gdft_mol *m, const float *occ, const float *virt, int64_t nvir,
                             const float *plus, const float *minus, gdft_res *res) {
    const int64_t n = m->nao, o = m->nocc, dim = o * nvir, cnt = res->n_ex;
    for (int64_t s = 0; s < cnt; s++)
        list_pairs(o, nvir, plus + s * dim, minus ? minus + s * dim : NULL, res->ex_cont[s], &res->ex_ncont[s]);
    if (!job->ci->r || !cnt) return;
    float *dip = vector_ints(job->ci->r, m, job->nthreads);
    float *nabla = vector_ints(job->ci->ipovlp, m, job->nthreads);
    const float scl = (float)M_SQRT2;
    if (dip && nabla &&
        !gdft_exg_tmom(job->bl, n, o, nvir, cnt, job->nthreads, occ, virt, dip, 0, plus, scl, res->ex_dip[0]) &&
        /* <i|nabla a> is the transpose of the bra derivative <nabla i|a> */
        !gdft_exg_tmom(job->bl, n, o, nvir, cnt, job->nthreads, occ, virt, nabla, 1, minus ? minus : plus, scl,
                       res->ex_vel[0])) {
        res->has_osc = 1;
        for (int64_t s = 0; s < cnt; s++) {
            float len2 = 0.0f, vel2 = 0.0f;
            for (int k = 0; k < 3; k++) {
                len2 += res->ex_dip[s][k] * res->ex_dip[s][k];
                vel2 += res->ex_vel[s][k] * res->ex_vel[s][k];
            }
            const float omega = (float)res->ex_ha[s];
            res->ex_osc[s] = (2.0f / 3.0f) * omega * len2;
            res->ex_oscv[s] = omega > 0.0f ? (2.0f / 3.0f) * vel2 / omega : 0.0f;
        }
    }
    free(dip), free(nabla);
}

void gdft_td_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, int is_rpa, gdft_res *res) {
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    double *eps_d = w->eps, *schwarz = w->schwarz;
    float *C_f = w->C_f, *C_occ = w->C_occ, *dfb = w->dfb;
    int64_t nvirt = nmo - m.nocc;
    int64_t dim = m.nocc * nvirt;
    int64_t nstates = dim < GDFT_NROOT ? dim : GDFT_NROOT;
    int64_t max_sub = nstates * TD_SUBSPACE;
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
    for (int dav_it = 0; dav_it < TD_MAXIT; dav_it++) {
        int64_t nv = cur_sub - done_eval;
        if (nv > 0) {
            for (int64_t b = 0; b < nv; b++) {
                const float *vec = basis + (done_eval + b) * dim;
                bl.sgemm(101, 111, 112, m.nocc, n, nvirt, 1.0f, vec, nvirt, C_virt, nvirt, 0.0f, tmp_on, n);
                bl.sgemm(101, 111, 111, n, n, m.nocc, 1.0f, C_occ, m.nocc, tmp_on, n, 0.0f, tr_f, n);
                double *td = tr_d + b * nn, *tdt = tr_dt + b * nn, *ts = tr_sym + b * nn;
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN(gdft_wk, "omp", __func__);
#pragma omp for schedule(static) nowait
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = 0; nu < n; nu++) {
                            double val = (double)tr_f[mu * n + nu];
                            td[mu * n + nu] = val;
                            tdt[nu * n + mu] = val;
                        }
}
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN(gdft_wk, "omp", __func__);
#pragma omp for simd schedule(static) nowait
                    for (int64_t ii = 0; ii < nn; ii++) ts[ii] = 0.5 * (td[ii] + tdt[ii]);
}
            }
            int64_t td_nk = fs.hyb_x != 0.0 ? nv : 0;
            if (dfb) {
                gdft_df_coul(&bl, dfb, &w->df.mf, n, w->df.pack, tr_sym, nv, NULL, tr_jk, nthreads);
                if (td_nk) {
                    /* T_b = C_occ (X_b C_virt^T), so the right factor is (n, nocc) */
                    for (int64_t b = 0; b < nv; b++)
                        bl.sgemm(101, 111, 112, n, m.nocc, nvirt, 1.0f, C_virt, nvirt, basis + (done_eval + b) * dim, nvirt, 0.0f, df_right + b * n * m.nocc, m.nocc);
                    gdft_df_tk(&bl, dfb, nfit, n, C_occ, m.nocc, df_right, nv, 32, tr_jk + nv * nn, nthreads);
                }
            } else {
                job->ref->resp(w->ref, tr_sym, tr_d, tr_dt, nv, td_nk != 0, tr_jk);
            }
            for (int64_t b = 0; b < nv; b++) {
                int64_t v = done_eval + b;
                const float *vec = basis + v * dim;
                /* J(T_b) at tr_jk + b * nn */
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN(gdft_wk, "omp", __func__);
#pragma omp for simd schedule(static) nowait
                    for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)tr_jk[b * nn + ii];
}
                bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_coul, nvirt);
                float cx = (float)fs.hyb_x;
                if (td_nk) {
                    /* K(T_b) at tr_jk + (nv + b) * nn; K(T_b^T) = K(T_b)^T */
#pragma omp parallel num_threads(nthreads)
{
    GDFT_SPAN(gdft_wk, "omp", __func__);
#pragma omp for simd schedule(static) nowait
                        for (int64_t ii = 0; ii < nn; ii++) tr_f[ii] = (float)tr_jk[(nv + b) * nn + ii];
}
                    bl.sgemm(101, 111, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                    bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_dir, nvirt);
                    if (is_rpa) {
                        bl.sgemm(101, 112, 111, n, nvirt, n, 1.0f, tr_f, n, C_virt, nvirt, 0.0f, tmp_nv, nvirt);
                        bl.sgemm(101, 112, 111, m.nocc, nvirt, n, 1.0f, C_occ, m.nocc, tmp_nv, nvirt, 0.0f, mo_tr, nvirt);
                    }
                }
                if (!is_rpa) {
                    gdft_mo_comb(1, dim, nthreads, gaps, vec, 2.0f, mo_coul, td_nk ? -cx : 0.0f, td_nk ? mo_dir : NULL, 0.0f, NULL, 0.0f, NULL, img_p + v * dim);
                } else {
                    gdft_mo_comb(1, dim, nthreads, gaps, vec, 4.0f, mo_coul, td_nk ? -cx : 0.0f, td_nk ? mo_dir : NULL, td_nk ? -cx : 0.0f, td_nk ? mo_tr : NULL, 0.0f, NULL, img_p + v * dim);
                    gdft_mo_comb(1, dim, nthreads, gaps, vec, 0.0f, mo_coul, td_nk ? -cx : 0.0f, td_nk ? mo_dir : NULL, td_nk ? +cx : 0.0f, td_nk ? mo_tr : NULL, 0.0f, NULL, img_m + v * dim);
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
            pending[s] = rn > TD_RESID ? 1 : 0;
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
    state_properties(job, &m, C_occ, C_virt, nvirt, vecs_s, is_rpa ? vecs_m : NULL, res);

    free(gaps); free(basis); free(img_p); free(img_m); free(C_virt);
    free(tr_d); free(tr_dt); free(tr_sym); free(tr_jk); free(tr_f); free(tmp_nv); free(tmp_on); free(ao_tmp);
    free(mo_coul); free(mo_dir); free(mo_tr); free(mo_xc); free(df_right);
    free(energies); free(coeff_s); free(coeff_m); free(vecs_s); free(vecs_m);
    free(res0); free(res1); free(corr); free(pending);
}
