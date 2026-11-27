/* Restricted SCF with incremental or fitted J and K, DIIS and an optional XC term. */
#include "priv.h"

int gdft_scf_run(gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_warm *warm,
                 gdft_res *res, double *mark) {
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    gdft_grid grid = {0};
    if (gp) grid = *gp;
    int status = 0;
    int64_t n = m.nao, nn = n * n;
    int64_t w1 = gdft_query_work(ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wkin = gdft_query_work(ci->kin,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wnuc = gdft_query_work(ci->nuc,  2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t w2 = gdft_query_work(ci->eri, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t bra_sh[2] = {0, m.nbas};

    double *S_d = calloc((size_t)nn, sizeof(double));
    double *T_d = calloc((size_t)nn, sizeof(double));
    double *V_d = calloc((size_t)nn, sizeof(double));
    double *H_d = calloc((size_t)nn, sizeof(double));
    gdft_int_mat(ci->ovlp, 0, w1, S_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->kin,  0, wkin, T_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->nuc,  0, wnuc, V_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    for (int64_t i = 0; i < nn; i++) H_d[i] = T_d[i] + V_d[i];

    double enuc = 0.0;
    for (int a = 0; a < m.natm; a++) {
        for (int b = a + 1; b < m.natm; b++) {
            double dx = m.coords_d[3 * a + 0] - m.coords_d[3 * b + 0];
            double dy = m.coords_d[3 * a + 1] - m.coords_d[3 * b + 1];
            double dz = m.coords_d[3 * a + 2] - m.coords_d[3 * b + 2];
            enuc += (double)(m.z[a] * m.z[b]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    int64_t npairs = (int64_t)m.nbas * (m.nbas + 1) / 2;
    int64_t *sh0 = malloc((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = malloc((size_t)npairs * sizeof(int64_t));
    gdft_shell_pairs(0, m.nbas, sh0, sh1);
    double *schwarz = calloc((size_t)m.nbas * m.nbas, sizeof(double));
    gdft_schwarz(ci->eri, 0, w2, schwarz, m.ao_offs, sh0, sh1, npairs, m.nbas, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    free(sh0); free(sh1);

    double *X_d = calloc((size_t)nn, sizeof(double));
    double *C_d = calloc((size_t)nn, sizeof(double));
    double *eps_d = calloc((size_t)n, sizeof(double));
    double *F_d = calloc((size_t)nn, sizeof(double));
    int64_t nmo = gdft_scf_orth_d(&bl, n, S_d, 1e-7, X_d);

    float *S_f = malloc((size_t)nn * sizeof(float));
    float *X_f = malloc((size_t)(n * nmo) * sizeof(float));
    float *H_f = malloc((size_t)nn * sizeof(float));
    float *C_f = calloc((size_t)(n * nmo), sizeof(float));
    float *D_f = calloc((size_t)nn, sizeof(float));
    float *vxc_f = calloc((size_t)nn, sizeof(float));
    for (int64_t i = 0; i < nn; i++) { S_f[i] = (float)S_d[i]; H_f[i] = (float)H_d[i]; }
    for (int64_t i = 0; i < n * nmo; i++) X_f[i] = (float)X_d[i];

    int64_t *occ_idx = malloc((size_t)m.nocc * sizeof(int64_t));
    double *occ_wt_d = malloc((size_t)m.nocc * sizeof(double));
    double *fac_d = malloc((size_t)(n * m.nocc) * sizeof(double));
    float *C_occ = malloc((size_t)(n * m.nocc) * sizeof(float));
    for (int64_t i = 0; i < m.nocc; i++) { occ_idx[i] = i; occ_wt_d[i] = sqrt(2.0); }

    double *D_d = calloc((size_t)nn, sizeof(double));
    double *jk_d = calloc((size_t)(2 * nn), sizeof(double));

    /* SAD initial guess, or the converged density of the previous geometry */
    const int cold = !(warm && warm->dens && warm->size == nn);
    if (!cold)
        memcpy(D_d, warm->dens, (size_t)nn * sizeof(double));
    else if (gdft_sad_guess(&m, job, D_d))
        status = -1;

    enum { DIIS_MAX = 8 };
    float *diis_f[DIIS_MAX], *diis_e[DIIS_MAX];
    for (int i = 0; i < DIIS_MAX; i++) {
        diis_f[i] = malloc((size_t)nn * sizeof(float));
        diis_e[i] = malloc((size_t)nn * sizeof(float));
    }
    /* The Fock matrix, the DIIS error and history are float32. The wide ones left are forced by measurement against a
     * tightly converged reference: H, J, K and D enter the energy (float32 H shifts it by 2e-5 Eh, a float32 density
     * by 2e-5 Eh with 12% more iterations, float32 trace accumulation by 2e-4 Eh), J and K also arrive wide from their
     * kernels, and a float32 diagonalization near convergence triples the iteration count. */
    float *err_f = calloc((size_t)nn, sizeof(float));
    int diis_cnt = 0;

    double e_prev = 0.0, e_tot = 0.0;
    int max_it = 60, it = 0;
    gdft_dfit dctx = {0};
    float *dfb = !job->ref ? gdft_dfit_init(&dctx, job, &m, schwarz) : NULL;
    const gdft_tabs tabs = {m.natm, m.nbas, n, m.atm, m.bas, m.env, m.ao_offs, m.sh_atm};
    void *ref = job->ref ? job->ref->open(&tabs, ci, schwarz, fs.is_dft, nthreads) : NULL;
    if (!dfb && !ref) status = -1;
    const int64_t nfit = dctx.nfit;
    float *df_occ = NULL;
    int64_t df_no = m.nocc;
    if (dfb) {
        /* occupied factor of the guess density: D = L L^T */
        double *vec = malloc((size_t)nn * sizeof(double)), *val = malloc((size_t)n * sizeof(double));
        double *eye = calloc((size_t)nn, sizeof(double));
        for (int64_t i = 0; i < n; i++) eye[i * n + i] = 1.0;
        gdft_scf_diag_d(&bl, 1, n, n, D_d, eye, vec, val);
        df_no = 0;
        for (int64_t k = 0; k < n; k++)
            if (val[k] > 1e-8) df_no++;
        df_occ = malloc((size_t)(n * (df_no > m.nocc ? df_no : m.nocc)) * sizeof(float));
        for (int64_t k = 0, c1 = 0; k < n; k++) {
            if (!(val[k] > 1e-8)) continue;
            for (int64_t r = 0; r < n; r++) df_occ[r * df_no + c1] = (float)(vec[r * n + k] * sqrt(val[k]));
            c1++;
        }
        free(vec); free(val); free(eye);
    }
    lap_stage(res->stage_ms, GDFT_ST_SETUP, mark);
    /* A cold start integrates XC on the coarse quadrature until the DIIS error falls below cerr, then stays on the
     * full one; convergence is only ever accepted there, so the result is that of the full quadrature. */
    const double cerr = 1e-2, dtol = job->scf_err > 0.0 ? job->scf_err : 2e-4;
    gdft_grid cg = {0};
    int crs = fs.is_dft && cold;
    if (crs) gdft_grid_cinit(&cg, &m, fs.level > 0, nthreads);
    lap_stage(res->stage_ms, GDFT_ST_GRID, mark);
    float *F_f = malloc((size_t)nn * sizeof(float)), *eps_f = malloc((size_t)n * sizeof(float));
    int fdiag = 0; /* the current orbitals come from a float32 diagonalization */
    for (it = 0; !status && it < max_it; it++) {
        int64_t nk_need = fs.hyb_x != 0.0 ? 1 : 0;
        if (dfb) {
            if (it > 0) {
                df_no = m.nocc;
                for (int64_t r = 0; r < n; r++)
                    for (int64_t k = 0; k < df_no; k++) df_occ[r * df_no + k] = (float)(sqrt(2.0) * C_d[r * nmo + k]);
            }
            gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, D_d, 1, NULL, jk_d, nthreads);
            if (nk_need) gdft_df_ex_f(&bl, nfit, n, df_no, dfb, df_occ, 32, nthreads, jk_d + nn);
        } else {
            job->ref->fock(ref, it, (int)nk_need, D_d, jk_d);
        }
        lap_stage(res->stage_ms, GDFT_ST_JK, mark);
        double exc_val = 0.0;
        for (int64_t i = 0; i < nn; i++) D_f[i] = (float)D_d[i];
        if (fs.is_dft) {
            for (int64_t r = 0; r < n; r++)
                for (int64_t col = 0; col < m.nocc; col++)
                    C_occ[r * m.nocc + col] = (float)(sqrt(2.0) * C_d[r * nmo + col]);
            const float *occ_ptrs[1] = {C_occ};
            int64_t nocc64[1] = {m.nocc};
            float tot[2] = {0, 0};
            memset(vxc_f, 0, (size_t)nn * sizeof(float));
            gdft_xc_vpot(&m.xc_basis, crs ? &cg.xc_grid : &grid.xc_grid, &fs.xc, &bl, 1, fs.level, D_f, it > 0 ? occ_ptrs : NULL, nocc64, nthreads, vxc_f, tot);
            exc_val = (double)tot[0];
        } else {
            memset(vxc_f, 0, (size_t)nn * sizeof(float));
        }

        lap_stage(res->stage_ms, GDFT_ST_XC, mark);
        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            double jv = jk_d[i], kv = jk_d[nn + i];
            F_f[i] = H_f[i] + (float)jv - 0.5f * (float)fs.hyb_x * (float)kv + vxc_f[i];
            tr_h += D_d[i] * H_d[i];
            tr_j += D_d[i] * jv;
            tr_k += D_d[i] * kv;
        }
        e_tot = tr_h + 0.5 * tr_j - 0.25 * fs.hyb_x * tr_k + exc_val + enuc;

        gdft_scf_grad_f(&bl, 1, n, nmo, F_f, D_f, S_f, X_f, err_f);
        double max_err = 0.0;
        for (int64_t i = 0; i < nmo * nmo; i++) {
            double v = fabsf(err_f[i]);
            if (v > max_err) max_err = v;
        }
        double e_tol = 1e-6 * (fabs(e_tot) > 100.0 ? fabs(e_tot) / 100.0 : 1.0);
        if (it >= 2 && !crs && !fdiag && fabs(e_tot - e_prev) < e_tol && max_err < dtol) { it++; break; }
        /* energies of the two quadratures are not comparable */
        e_prev = crs ? 0.0 : e_tot;
        const int swc = crs && (max_err <= cerr || it >= max_it / 2);

        if (diis_cnt == DIIS_MAX) {
            float *tf = diis_f[0], *te = diis_e[0];
            for (int s = 0; s < DIIS_MAX - 1; s++) { diis_f[s] = diis_f[s + 1]; diis_e[s] = diis_e[s + 1]; }
            diis_f[DIIS_MAX - 1] = tf; diis_e[DIIS_MAX - 1] = te;
        } else {
            diis_cnt++;
        }
        const int slot = diis_cnt - 1;
        memcpy(diis_f[slot], F_f, (size_t)nn * sizeof(float));
        memcpy(diis_e[slot], err_f, (size_t)(nmo * nmo) * sizeof(float));
        gdft_scf_diis_f(&bl, diis_cnt, nn, nmo * nmo, (const float *const *)diis_f, (const float *const *)diis_e, F_f);

        if (swc) {
            /* the extrapolation above still uses the history; no later one mixes the two quadratures */
            crs = 0;
            diis_cnt = 0;
        }

        /* early float32 diagonalization raised iteration counts without consistent gain; keep double */
        fdiag = 0;
        if (fdiag) {
            gdft_scf_diag_f(&bl, 1, n, nmo, F_f, X_f, C_f, eps_f);
            for (int64_t i = 0; i < n * nmo; i++) C_d[i] = (double)C_f[i];
            for (int64_t i = 0; i < nmo; i++) eps_d[i] = (double)eps_f[i];
        } else {
            for (int64_t i = 0; i < nn; i++) F_d[i] = F_f[i];
            gdft_scf_diag_d(&bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
        }
        gdft_scf_dens_d(&bl, n, nmo, m.nocc, C_d, occ_idx, occ_wt_d, fac_d, D_d);
        lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
    }
    lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
    for (int64_t i = 0; i < nn; i++) D_f[i] = (float)D_d[i];
    for (int64_t i = 0; i < n * nmo; i++) C_f[i] = (float)C_d[i];
    res->energy = e_tot;
    res->iters = it;
    if (warm) {
        if (warm->size != nn) {
            free(warm->dens);
            warm->dens = malloc((size_t)nn * sizeof(double));
            warm->size = nn;
        }
        memcpy(warm->dens, D_d, (size_t)nn * sizeof(double));
    }

    for (int i = 0; i < DIIS_MAX; i++) {
        free(diis_f[i]);
        free(diis_e[i]);
    }
    free(err_f); free(F_f); free(eps_f);
    if (cg.points) gdft_grid_free(&cg);
    free(S_d); free(T_d); free(V_d); free(H_d);
    free(X_d); free(F_d);
    free(S_f); free(X_f); free(H_f); free(vxc_f);
    free(occ_idx); free(occ_wt_d); free(fac_d);
    free(jk_d); free(df_occ);
    *w = (gdft_wfn){n, nmo, C_d, eps_d, D_d, schwarz, C_f, D_f, C_occ, dfb, ref, tabs, dctx};
    return status;
}

void gdft_wfn_free(gdft_wfn *w, const gdft_job *job) {
    free(w->C); free(w->eps); free(w->D); free(w->schwarz);
    free(w->C_f); free(w->D_f); free(w->C_occ);
    gdft_dfit_free(&w->df);
    if (w->ref) job->ref->close(w->ref);
}
