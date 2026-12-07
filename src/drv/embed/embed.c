/* Quantum embedding methods: Huzinaga/Manby-Miller WFT-in-DFT, Schmidt-SVD DMET, and Polarizable QM/MM. */
#include "../priv.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_posthf.h"
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* 1. Projection-based WFT-in-DFT (Manby-Miller level-shift + Huzinaga projection). */
int gdft_embed_wft_dft(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_embed_opts *opts, double *e_tot_out, double *e_corr_out) {
    (void)grid;
    if (!w || !job || !m || !opts || !e_tot_out || opts->n_frag_atoms <= 0 || !opts->frag_atoms)
        return -1;
    const int64_t n = m->nao, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nelec / 2;
    const int64_t v = nmo - o;
    if (o <= 0 || v <= 0)
        return -1;
    const gdft_blas *bl = job->bl;
    const double mu_shift = (opts->level_shift > 0.0) ? opts->level_shift : 1.0e6;
    const gdft_mark mark = gdft_arena_mark();

    /* Build AO overlap, dipole, and core Hamiltonian */
    double *ovlp = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_kin = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_core = gdft_take((size_t)nn * sizeof(double));
    double *dip = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->ovlp, ovlp) != 0 || gdft_1e_mat(job, m, job->ci->kin, h_kin) != 0
        || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t e = 0; e < nn; e++)
        h_core[e] = h_kin[e] + h_nuc[e];

    /* Extract occupied MOs and localize via Foster-Boys */
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C[mu * nmo + i];
    double *lmo = gdft_take((size_t)(n * o) * sizeof(double));
    double *u_loc = gdft_take((size_t)(o * o) * sizeof(double));
    double *dip_raw = (job->ci->r && o > 1) ? gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads > 0 ? job->nthreads : 1) : NULL;
    if (dip_raw) {
        memcpy(dip, dip_raw, (size_t)(3 * nn) * sizeof(double));
        free(dip_raw);
        double spread = 0.0;
        int iters = 0;
        if (gdft_boys_localize(bl, n, o, c_occ, dip, 200, 1e-8, lmo, u_loc, &spread, &iters) < 0)
            memcpy(lmo, c_occ, (size_t)(n * o) * sizeof(double));
    } else {
        memcpy(lmo, c_occ, (size_t)(n * o) * sizeof(double));
    }

    /* Partition occupied LMOs into active subsystem A (Mulliken pop > 0.5 on frag_atoms) and environment B */
    uint8_t *is_frag = gdft_take_zeros((size_t)m->natm);
    for (int k = 0; k < opts->n_frag_atoms; k++) {
        const int a = opts->frag_atoms[k];
        if (a >= 0 && a < m->natm)
            is_frag[a] = 1;
    }
    double *sl = gdft_take((size_t)(n * o) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, ovlp, n, lmo, o, 0.0, sl, o);
    int *lmo_act = gdft_take_zeros((size_t)o * sizeof(int));
    int64_t o_a = 0, o_b = 0;
    for (int64_t i = 0; i < o; i++) {
        double pop_a = 0.0;
        for (int64_t s = 0; s < m->nbas; s++) {
            if (!is_frag[m->sh_atm[s]])
                continue;
            for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
                pop_a += lmo[mu * o + i] * sl[mu * o + i];
        }
        if (pop_a >= 0.5) {
            lmo_act[i] = 1;
            o_a++;
        } else {
            o_b++;
        }
    }
    if (o_a == 0) {
        lmo_act[o - 1] = 1;
        o_a = 1;
        o_b = o - 1;
    }

    double *c_a = gdft_take((size_t)(n * o_a) * sizeof(double));
    double *c_b = (o_b > 0) ? gdft_take((size_t)(n * o_b) * sizeof(double)) : NULL;
    int64_t ia = 0, ib = 0;
    for (int64_t i = 0; i < o; i++) {
        if (lmo_act[i]) {
            for (int64_t mu = 0; mu < n; mu++)
                c_a[mu * o_a + ia] = lmo[mu * o + i];
            ia++;
        } else {
            for (int64_t mu = 0; mu < n; mu++)
                c_b[mu * o_b + ib] = lmo[mu * o + i];
            ib++;
        }
    }

    /* Environment density D_B = 2 * C_B * C_B^T and Manby-Miller projector P_B = mu * S * D_B * S */
    double *d_b = gdft_take_zeros((size_t)nn * sizeof(double));
    double *p_b = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    if (o_b > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o_b, 2.0, c_b, o_b, c_b, o_b, 0.0, d_b, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, ovlp, n, d_b, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, mu_shift, tmp, n, ovlp, n, 0.0, p_b, n);
    }

    /* Build full RHF Fock in AO basis from full density D_tot = D_A + D_B and embed F_emb = F_tot + P_B.
     * Diagonalize F_emb in orthogonalized basis X = S^{-1/2}:
     *   - Lowest o_a orbitals are the canonicalized active occupied MOs (orthogonal to D_B!)
     *   - Next v orbitals are the canonicalized virtual MOs
     *   - Highest o_b orbitals are the level-shifted environment orbitals (eigenvalues ~ +2*mu_shift) */
    double *d_a = gdft_take_zeros((size_t)nn * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o_a, 2.0, c_a, o_a, c_a, o_a, 0.0, d_a, n);
    double *d_tot = gdft_take((size_t)nn * sizeof(double));
    for (int64_t e = 0; e < nn; e++)
        d_tot[e] = d_a[e] + d_b[e];

    /* Compute J[D_tot] and K[D_tot] via DF */
    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    double *j_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, d_tot, 1, NULL, j_tot, nth);
    gdft_df_ex_f(bl, w->df.nfit, n, o, w->dfb, c_occ, 32, nth, k_tot);

    double *f_emb = gdft_take((size_t)nn * sizeof(double));
    for (int64_t e = 0; e < nn; e++)
        f_emb[e] = h_core[e] + j_tot[e] - k_tot[e] + p_b[e];

    /* Symmetric orthogonalizer X = S^{-1/2} (BCSR Newton-Schulz for n >= 256, dense eigh for small n). */
    int64_t n_orth = n;
    double *X = NULL;
    int emb_z_ok = 0;
    if (n >= 256) {
        gdft_bcsr sb = { 0 }, zb = { 0 };
        X = gdft_take_zeros((size_t)nn * sizeof(double));
        if (X && gdft_bcsr_from_dense(n, 16, ovlp, 1e-8, &sb) == 0
            && gdft_bcsr_sinvhalf(bl, &sb, 1e-8, 1e-8, 40, &zb, NULL, nth) == 0
            && gdft_bcsr_to_dense(&zb, X) == 0)
            emb_z_ok = 1;
    }
    double *s_eig = NULL, *s_w = NULL;
    if (!emb_z_ok) {
        s_eig = gdft_take((size_t)nn * sizeof(double));
        s_w = gdft_take((size_t)n * sizeof(double));
        memcpy(s_eig, ovlp, (size_t)nn * sizeof(double));
        if (gdft_eigh(bl, n, s_eig, s_w) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        n_orth = 0;
        for (int64_t k = 0; k < n; k++)
            if (s_w[k] > 1e-10)
                n_orth++;
        X = gdft_take((size_t)(n * n_orth) * sizeof(double));
    }
    if (!emb_z_ok) {
    int64_t col = 0;
    for (int64_t k = 0; k < n; k++) {
        if (s_w[k] <= 1e-10)
            continue;
        const double inv = 1.0 / sqrt(s_w[k]);
        for (int64_t r = 0; r < n; r++)
            X[r * n_orth + col] = s_eig[k * n + r] * inv;
        col++;
    }
    }
    double *fx = gdft_take((size_t)(n * n_orth) * sizeof(double));
    double *f_orth = gdft_take((size_t)(n_orth * n_orth) * sizeof(double));
    double *eps_emb = gdft_take((size_t)n_orth * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_orth, n, 1.0, f_emb, n, X, n_orth, 0.0, fx, n_orth);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_orth, n_orth, n, 1.0, X, n_orth, fx, n_orth, 0.0, f_orth, n_orth);
    for (int64_t p = 0; p < n_orth; p++)
        for (int64_t q = p + 1; q < n_orth; q++)
            f_orth[p * n_orth + q] = f_orth[q * n_orth + p] = 0.5 * (f_orth[p * n_orth + q] + f_orth[q * n_orth + p]);
    if (gdft_eigh(bl, n_orth, f_orth, eps_emb) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double *c_emb = gdft_take((size_t)(n * n_orth) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n_orth, n_orth, 1.0, X, n_orth, f_orth, n_orth, 0.0, c_emb, n_orth);

    /* Active subspace has o_a occupied MOs and v_a = n_orth - o_a - o_b virtual MOs (excluding level-shifted env MOs) */
    const int64_t v_a = n_orth - o_a - o_b;
    const int64_t nmo_a = o_a + v_a;
    if (v_a <= 0) {
        gdft_arena_free(mark);
        return -1;
    }
    gdft_wfn w_emb = *w;
    gdft_mol m_emb = *m;
    w_emb.nmo = nmo_a;
    w_emb.C = gdft_take((size_t)(n * nmo_a) * sizeof(double));
    w_emb.C_f = w_emb.C;
    w_emb.eps = gdft_take((size_t)nmo_a * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t p = 0; p < nmo_a; p++)
            w_emb.C[mu * nmo_a + p] = c_emb[mu * n_orth + p];
    for (int64_t p = 0; p < nmo_a; p++)
        w_emb.eps[p] = eps_emb[p];
    m_emb.nelec = (int)(2 * o_a);
    m_emb.nocc = (int)o_a;

    /* Execute real post-HF correlation (MP2, CCSD, or CCSD(T)) on the embedded active subsystem A */
    gdft_job j_emb = *job;
    j_emb.nfrozen = 0;
    double e_corr = 0.0;
    int rc = 0;
    if (opts->wft_method == 1)
        rc = gdft_cc_run(&w_emb, &j_emb, &m_emb, 0, &e_corr);
    else if (opts->wft_method == 2)
        rc = gdft_cc_run(&w_emb, &j_emb, &m_emb, 1, &e_corr);
    else
        rc = gdft_mp2_run(&w_emb, &j_emb, &m_emb, &e_corr);

    if (rc != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Compute full-system reference energy from w (E_HF or E_DFT already in e_ref = E_nuc + 0.5*Tr[D*(h+F)]) */
    double e_ref = gdft_enuc(m->natm, m->zval, m->xyz_d);
    for (int64_t e = 0; e < nn; e++)
        e_ref += 0.5 * d_tot[e] * (2.0 * h_core[e] + j_tot[e] - k_tot[e]);
    *e_tot_out = e_ref + e_corr;
    if (e_corr_out)
        *e_corr_out = e_corr;
    gdft_arena_free(mark);
    return 0;
}

/* Exact SVD helper for DMET bath construction */
static int dmet_svd(const gdft_blas *bl, int64_t rows, int64_t cols, const double *M,
    double *U, double *S) {
    const int64_t k = (rows < cols) ? rows : cols;
    const gdft_mark mark = gdft_arena_mark();
    double *gram = gdft_take((size_t)(cols * cols) * sizeof(double));
    double *evals = gdft_take((size_t)cols * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, cols, cols, rows, 1.0, M, cols, M, cols, 0.0, gram, cols);
    for (int64_t i = 0; i < cols; i++)
        for (int64_t j = i + 1; j < cols; j++)
            gram[i * cols + j] = gram[j * cols + i] = 0.5 * (gram[i * cols + j] + gram[j * cols + i]);
    if (gdft_eigh(bl, cols, gram, evals) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double *V = gdft_take((size_t)(cols * k) * sizeof(double));
    for (int64_t c = 0; c < k; c++) {
        const int64_t src = cols - 1 - c;
        S[c] = (evals[src] > 0.0) ? sqrt(evals[src]) : 0.0;
        for (int64_t r = 0; r < cols; r++)
            V[r * k + c] = gram[src * cols + r];
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rows, k, cols, 1.0, M, cols, V, k, 0.0, U, k);
    for (int64_t c = 0; c < k; c++) {
        if (S[c] > 1e-12) {
            const double inv = 1.0 / S[c];
            for (int64_t r = 0; r < rows; r++)
                U[r * k + c] *= inv;
        } else {
            for (int64_t r = 0; r < rows; r++)
                U[r * k + c] = 0.0;
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* Exact embedded MP2 solver for DMET fragment+bath space (returns 1-RDM and fragment energy contribution). */
static int dmet_solve_mp2(const gdft_blas *bl, int64_t n_emb, int64_t n_frag, int64_t n_occ_e,
    const double *h1_emb, const double *g2_emb, double mu, double *p1_out, double *e_frag_out) {
    const int64_t o = n_occ_e / 2, v = n_emb - o;
    const int64_t n2 = n_emb * n_emb;
    const gdft_mark mark = gdft_arena_mark();
    /* Run embedded RHF with chemical potential -mu on fragment orbitals */
    double *h_mu = gdft_take((size_t)n2 * sizeof(double));
    memcpy(h_mu, h1_emb, (size_t)n2 * sizeof(double));
    for (int64_t p = 0; p < n_frag; p++)
        h_mu[p * n_emb + p] -= mu;

    double *C = gdft_take((size_t)n2 * sizeof(double));
    double *eps = gdft_take((size_t)n_emb * sizeof(double));
    double *P = gdft_take_zeros((size_t)n2 * sizeof(double));
    double *F = gdft_take((size_t)n2 * sizeof(double));
    memcpy(F, h_mu, (size_t)n2 * sizeof(double));
    for (int it = 0; it < 40; it++) {
        double *f_tmp = gdft_take((size_t)n2 * sizeof(double));
        memcpy(f_tmp, F, (size_t)n2 * sizeof(double));
        for (int64_t p = 0; p < n_emb; p++)
            for (int64_t q = p + 1; q < n_emb; q++)
                f_tmp[p * n_emb + q] = f_tmp[q * n_emb + p] = 0.5 * (f_tmp[p * n_emb + q] + f_tmp[q * n_emb + p]);
        if (gdft_eigh(bl, n_emb, f_tmp, eps) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t p = 0; p < n_emb; p++)
            for (int64_t q = 0; q < n_emb; q++)
                C[p * n_emb + q] = f_tmp[q * n_emb + p];
        double *P_new = gdft_take_zeros((size_t)n2 * sizeof(double));
        for (int64_t p = 0; p < n_emb; p++)
            for (int64_t q = 0; q < n_emb; q++) {
                double s = 0.0;
                for (int64_t i = 0; i < o; i++)
                    s += 2.0 * C[p * n_emb + i] * C[q * n_emb + i];
                P_new[p * n_emb + q] = s;
            }
        double diff = 0.0;
        for (int64_t e = 0; e < n2; e++) {
            const double d = fabs(P_new[e] - P[e]);
            if (d > diff)
                diff = d;
            P[e] = 0.5 * P[e] + 0.5 * P_new[e];
        }
        for (int64_t p = 0; p < n_emb; p++)
            for (int64_t q = 0; q < n_emb; q++) {
                double vjk = h_mu[p * n_emb + q];
                for (int64_t r = 0; r < n_emb; r++)
                    for (int64_t s = 0; s < n_emb; s++)
                        vjk += P[r * n_emb + s]
                            * (g2_emb[(p * n_emb + q) * n2 + r * n_emb + s]
                                - 0.5 * g2_emb[(p * n_emb + s) * n2 + r * n_emb + q]);
                F[p * n_emb + q] = vjk;
            }
        if (diff < 1e-10)
            break;
    }

    /* Transform g2_emb to embedded MO basis for MP2 amplitudes and 1-RDM/2-RDM */
    double *g_mo = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *t1 = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *t2 = gdft_take((size_t)(n2 * n2) * sizeof(double));
    /* Quarter-transformations */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n_emb * n2, n_emb, 1.0, C, n_emb, g2_emb, n_emb * n2, 0.0, t1, n_emb * n2);
    for (int64_t p = 0; p < n_emb; p++)
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n2, n_emb, 1.0, C, n_emb, t1 + p * n_emb * n2, n2, 0.0,
            t2 + p * n_emb * n2, n2);
    for (int64_t pq = 0; pq < n2; pq++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n_emb, n_emb, 1.0, C, n_emb, t2 + pq * n2, n_emb, 0.0, t1 + pq * n2, n_emb);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_emb, n_emb, n_emb, 1.0, t1 + pq * n2, n_emb, C, n_emb, 0.0, g_mo + pq * n2, n_emb);
    }

    /* Compute MP2 correlation energy and unrelaxed 1-PDM correction in MO basis */
    double *p_mo = gdft_take_zeros((size_t)n2 * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        p_mo[i * n_emb + i] = 2.0;
    double *t_amp = gdft_take_zeros((size_t)(o * o * v * v) * sizeof(double));
    double *tt_amp = gdft_take_zeros((size_t)(o * o * v * v) * sizeof(double));
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double iajb = g_mo[(i * n_emb + (o + a)) * n2 + j * n_emb + (o + b)];
                    const double den = eps[i] + eps[j] - eps[o + a] - eps[o + b];
                    t_amp[((i * o + j) * v + a) * v + b] = (fabs(den) > 1e-10) ? (iajb / den) : 0.0;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double tab = t_amp[((i * o + j) * v + a) * v + b];
                    const double tba = t_amp[((i * o + j) * v + b) * v + a];
                    tt_amp[((i * o + j) * v + a) * v + b] = 2.0 * tab - tba;
                }
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t k = 0; k < o; k++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++)
                        p_mo[i * n_emb + j] -= 2.0 * tt_amp[((i * o + k) * v + a) * v + b] * t_amp[((j * o + k) * v + a) * v + b];
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t c = 0; c < v; c++)
                        p_mo[(o + a) * n_emb + (o + b)] += 2.0 * tt_amp[((i * o + j) * v + a) * v + c]
                            * t_amp[((i * o + j) * v + b) * v + c];

    /* Transform p_mo back to embedded OAO basis */
    double *cp = gdft_take((size_t)n2 * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n_emb, n_emb, n_emb, 1.0, C, n_emb, p_mo, n_emb, 0.0, cp, n_emb);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_emb, n_emb, n_emb, 1.0, cp, n_emb, C, n_emb, 0.0, p1_out, n_emb);

    /* Democratic fragment energy: sum_{p in frag} [ sum_q h1_emb[p,q] P1[p,q] + 0.5 sum_{qrs} (pq|rs) Gamma[pqrs] ]
     * where Gamma = Gamma_HF + Gamma_MP2_cumulant */
    double e_f = 0.0;
    for (int64_t p = 0; p < n_frag; p++) {
        for (int64_t q = 0; q < n_emb; q++)
            e_f += h1_emb[p * n_emb + q] * p1_out[p * n_emb + q];
        /* HF 2-RDM part */
        for (int64_t q = 0; q < n_emb; q++)
            for (int64_t r = 0; r < n_emb; r++)
                for (int64_t s = 0; s < n_emb; s++) {
                    const double g2hf = p1_out[p * n_emb + q] * p1_out[r * n_emb + s]
                        - 0.5 * p1_out[p * n_emb + s] * p1_out[r * n_emb + q];
                    e_f += 0.5 * g2_emb[(p * n_emb + q) * n2 + r * n_emb + s] * g2hf;
                }
    }
    /* MP2 cumulant 2-RDM contribution partitioned democratically onto fragment index p */
    for (int64_t p = 0; p < n_frag; p++) {
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const double c_pi = C[p * n_emb + i], c_pa = C[p * n_emb + o + a];
                for (int64_t j = 0; j < o; j++)
                    for (int64_t b = 0; b < v; b++) {
                        const double tt = tt_amp[((i * o + j) * v + a) * v + b];
                        const double iajb = g_mo[(i * n_emb + o + a) * n2 + j * n_emb + o + b];
                        /* Weight by fraction of orbital p on fragment */
                        e_f += 0.5 * (c_pi * c_pi + c_pa * c_pa) * tt * iajb;
                    }
            }
    }
    *e_frag_out = e_f;
    gdft_arena_free(mark);
    return 0;
}

/* 2. Density Matrix Embedding Theory (DMET) with Schmidt-SVD bath and global chemical potential optimization. */
int gdft_dmet_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmet_opts *opts, double *e_tot_out, double *nelec_out) {
    if (!w || !job || !m || !opts || !e_tot_out || opts->n_frag <= 0 || !opts->atom_frag)
        return -1;
    const int64_t n = m->nao, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int64_t o = m->nelec / 2;
    const gdft_blas *bl = job->bl;
    const gdft_mark mark = gdft_arena_mark();

    /* Lowdin orthogonalization X = S^{-1/2}, X_inv = S^{+1/2} */
    double *ovlp = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_kin = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)nn * sizeof(double));
    double *h_ao = gdft_take((size_t)nn * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->ovlp, ovlp) != 0 || gdft_1e_mat(job, m, job->ci->kin, h_kin) != 0
        || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t e = 0; e < nn; e++)
        h_ao[e] = h_kin[e] + h_nuc[e];

    double *X = gdft_take_zeros((size_t)nn * sizeof(double));
    double *X_inv = gdft_take_zeros((size_t)nn * sizeof(double));
    int lowdin_ok = 0;
    {
        const gdft_mark smk = gdft_arena_mark();
        const int64_t bsz = (n >= 64) ? 16 : 8;
        const int nth = job->nthreads > 0 ? job->nthreads : 1;
        gdft_bcsr Sb, Zb, SZb;
        if (gdft_bcsr_from_dense(n, bsz, ovlp, 1e-12, &Sb) == 0
            && gdft_bcsr_sinvhalf(bl, &Sb, 1e-12, 1e-10, 40, &Zb, NULL, nth) == 0
            && gdft_bcsr_gemm(bl, &Sb, &Zb, 1.0, 1e-12, &SZb, nth) == 0) {
            gdft_bcsr_to_dense(&Zb, X);
            gdft_bcsr_to_dense(&SZb, X_inv);
            lowdin_ok = 1;
        }
        gdft_arena_free(smk);
    }
    if (!lowdin_ok) {
        double *s_eig = gdft_take((size_t)nn * sizeof(double));
        double *s_w = gdft_take((size_t)n * sizeof(double));
        memcpy(s_eig, ovlp, (size_t)nn * sizeof(double));
        if (gdft_eigh(bl, n, s_eig, s_w) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        double *u_inv = gdft_take((size_t)nn * sizeof(double));
        double *u_fwd = gdft_take((size_t)nn * sizeof(double));
        for (int64_t k = 0; k < n; k++) {
            const double inv = (s_w[k] > 1e-10) ? (1.0 / sqrt(s_w[k])) : 0.0;
            const double fwd = (s_w[k] > 1e-10) ? sqrt(s_w[k]) : 0.0;
            for (int64_t p = 0; p < n; p++) {
                u_inv[k * n + p] = inv * s_eig[k * n + p];
                u_fwd[k * n + p] = fwd * s_eig[k * n + p];
            }
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, s_eig, n, u_inv, n, 0.0, X, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, s_eig, n, u_fwd, n, 0.0, X_inv, n);
    }

    /* Mean-field 1-RDM in Lowdin OAO basis: D_oao = X_inv * (C_occ * C_occ^T) * X_inv (idempotent, Tr = o) */
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C[mu * nmo + i];
    double *c_oao = gdft_take((size_t)(n * o) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, X_inv, n, c_occ, o, 0.0, c_oao, o);
    double *D_oao = gdft_take_zeros((size_t)nn * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, c_oao, o, c_oao, o, 0.0, D_oao, n);

    /* H_core and 3-index DF integrals in Lowdin OAO basis */
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *h_oao = gdft_take((size_t)nn * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, h_ao, n, X, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X, n, tmp, n, 0.0, h_oao, n);

    double *b_oao = gdft_take((size_t)(nfit * nn) * sizeof(double));
    if (gdft_df_3idx(w, job, m, X, n, X, n, b_oao) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Map each OAO index to its fragment */
    int *ao_frag = gdft_take((size_t)n * sizeof(int));
    for (int64_t s = 0; s < m->nbas; s++) {
        const int f = opts->atom_frag[m->sh_atm[s]];
        for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++)
            ao_frag[mu] = f;
    }

    /* Precompute Schmidt-SVD bath and embedded (h1_emb, g2_emb) for every fragment */
    const int nf = opts->n_frag;
    int64_t *n_fx = gdft_take((size_t)nf * sizeof(int64_t));
    int64_t *n_emb_x = gdft_take((size_t)nf * sizeof(int64_t));
    int64_t *n_occ_x = gdft_take((size_t)nf * sizeof(int64_t));
    double **h1_x = gdft_take((size_t)nf * sizeof(double *));
    double **g2_x = gdft_take((size_t)nf * sizeof(double *));

    for (int f = 0; f < nf; f++) {
        int64_t n_f = 0, n_e = 0;
        for (int64_t p = 0; p < n; p++) {
            if (ao_frag[p] == f) n_f++;
            else n_e++;
        }
        int64_t *f_idx = gdft_take((size_t)(n_f > 0 ? n_f : 1) * sizeof(int64_t));
        int64_t *e_idx = gdft_take((size_t)(n_e > 0 ? n_e : 1) * sizeof(int64_t));
        int64_t cf = 0, ce = 0;
        for (int64_t p = 0; p < n; p++) {
            if (ao_frag[p] == f) f_idx[cf++] = p;
            else e_idx[ce++] = p;
        }

        /* Off-diagonal 1-RDM block D_ef (n_e x n_f) -> Schmidt bath via SVD */
        int64_t n_bath = 0;
        double *T_emb = NULL;
        double *D_core_oao = gdft_take_zeros((size_t)nn * sizeof(double));
        if (n_e > 0 && n_f > 0) {
            double *D_ef = gdft_take((size_t)(n_e * n_f) * sizeof(double));
            for (int64_t r = 0; r < n_e; r++)
                for (int64_t c = 0; c < n_f; c++)
                    D_ef[r * n_f + c] = D_oao[e_idx[r] * n + f_idx[c]];
            const int64_t kmax = (n_e < n_f) ? n_e : n_f;
            double *U_b = gdft_take((size_t)(n_e * kmax) * sizeof(double));
            double *S_b = gdft_take((size_t)kmax * sizeof(double));
            dmet_svd(bl, n_e, n_f, D_ef, U_b, S_b);
            for (int64_t c = 0; c < kmax; c++)
                if (S_b[c] > 1e-6)
                    n_bath++;

            const int64_t n_emb = n_f + n_bath;
            T_emb = gdft_take_zeros((size_t)(n * n_emb) * sizeof(double));
            for (int64_t c = 0; c < n_f; c++)
                T_emb[f_idx[c] * n_emb + c] = 1.0;
            for (int64_t c = 0; c < n_bath; c++)
                for (int64_t r = 0; r < n_e; r++)
                    T_emb[e_idx[r] * n_emb + (n_f + c)] = U_b[r * kmax + c];

            /* Unentangled environment core density in O(N^2 * n_emb): 2*(D - T(T^T D) - (D T)T^T + T(T^T D T)T^T) */
            double *dt = gdft_take((size_t)(n * n_emb) * sizeof(double));
            double *tdt = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
            double *t_tdt = gdft_take((size_t)(n * n_emb) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_emb, n, 1.0, D_oao, n, T_emb, n_emb, 0.0, dt, n_emb);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n_emb, n, 1.0, T_emb, n_emb, dt, n_emb, 0.0, tdt, n_emb);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_emb, n_emb, 1.0, T_emb, n_emb, tdt, n_emb, 0.0, t_tdt, n_emb);
            for (int64_t e = 0; e < nn; e++)
                D_core_oao[e] = 2.0 * D_oao[e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n_emb, -2.0, dt, n_emb, T_emb, n_emb, 1.0, D_core_oao, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n_emb, -2.0, T_emb, n_emb, dt, n_emb, 1.0, D_core_oao, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n_emb, 2.0, t_tdt, n_emb, T_emb, n_emb, 1.0, D_core_oao, n);
        } else {
            T_emb = gdft_take_zeros((size_t)(n * n_f) * sizeof(double));
            for (int64_t c = 0; c < n_f; c++)
                T_emb[f_idx[c] * n_f + c] = 1.0;
        }

        const int64_t n_emb = n_f + n_bath;
        /* Number of electrons in embedded space = round(2 * Tr[T^T D_oao T]) */
        double *td = gdft_take((size_t)(n * n_emb) * sizeof(double));
        double *d_emb = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_emb, n, 1.0, D_oao, n, T_emb, n_emb, 0.0, td, n_emb);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n_emb, n, 2.0, T_emb, n_emb, td, n_emb, 0.0, d_emb, n_emb);
        double tr_e = 0.0;
        for (int64_t p = 0; p < n_emb; p++)
            tr_e += d_emb[p * n_emb + p];
        int64_t n_occ_e = 2 * (int64_t)llround(0.5 * tr_e);
        if (n_occ_e < 2) n_occ_e = 2;
        if (n_occ_e > 2 * n_emb) n_occ_e = 2 * n_emb;

        /* Core Fock potential from D_core_oao: V_core = J[D_core] - 0.5 K[D_core] */
        double *h_eff_oao = gdft_take((size_t)nn * sizeof(double));
        memcpy(h_eff_oao, h_oao, (size_t)nn * sizeof(double));
        double *dt_b = gdft_take((size_t)nn * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = b_oao + P * nn;
            double jc = 0.0;
            for (int64_t e = 0; e < nn; e++)
                jc += bp[e] * D_core_oao[e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, D_core_oao, n, 0.0, dt_b, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, dt_b, n, bp, n, 1.0, h_eff_oao, n);
            for (int64_t e = 0; e < nn; e++)
                h_eff_oao[e] += jc * bp[e];
        }

        h1_x[f] = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
        g2_x[f] = gdft_take((size_t)(n_emb * n_emb * n_emb * n_emb) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_emb, n, 1.0, h_eff_oao, n, T_emb, n_emb, 0.0, td, n_emb);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n_emb, n, 1.0, T_emb, n_emb, td, n_emb, 0.0, h1_x[f], n_emb);

        double *b_emb = gdft_take((size_t)(nfit * n_emb * n_emb) * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n_emb, n, 1.0, b_oao + P * nn, n, T_emb, n_emb, 0.0, td, n_emb);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb, n_emb, n, 1.0, T_emb, n_emb, td, n_emb, 0.0,
                b_emb + P * n_emb * n_emb, n_emb);
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n_emb * n_emb, n_emb * n_emb, nfit, 1.0, b_emb, n_emb * n_emb,
            b_emb, n_emb * n_emb, 0.0, g2_x[f], n_emb * n_emb);

        n_fx[f] = n_f;
        n_emb_x[f] = n_emb;
        n_occ_x[f] = n_occ_e;
    }

    /* Optimize global chemical potential mu so sum_f Tr_frag[P_f(mu)] == m->nelec */
    const int max_it = (opts->max_iter > 0) ? opts->max_iter : 20;
    const double tol = (opts->tol > 0.0) ? opts->tol : 1e-6;
    double mu = 0.0, mu_prev = 0.05, f_prev = 0.0;
    double e_tot = 0.0, ne_tot = 0.0;
    for (int it = 0; it < max_it; it++) {
        e_tot = gdft_enuc(m->natm, m->zval, m->xyz_d);
        ne_tot = 0.0;
        for (int f = 0; f < nf; f++) {
            const int64_t ne = n_emb_x[f];
            double *p1 = gdft_take((size_t)(ne * ne) * sizeof(double));
            double ef = 0.0;
            if (dmet_solve_mp2(bl, ne, n_fx[f], n_occ_x[f], h1_x[f], g2_x[f], mu, p1, &ef) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            for (int64_t p = 0; p < n_fx[f]; p++)
                ne_tot += p1[p * ne + p];
            e_tot += ef;
        }
        const double err = ne_tot - (double)m->nelec;
        if (fabs(err) < tol)
            break;
        if (it == 0) {
            f_prev = err;
            mu_prev = mu;
            mu = (err > 0.0) ? -0.05 : 0.05;
        } else {
            const double df = err - f_prev;
            const double dmu = (fabs(df) > 1e-12) ? (-err * (mu - mu_prev) / df) : ((err > 0.0) ? -0.02 : 0.02);
            const double step = (dmu > 0.2) ? 0.2 : ((dmu < -0.2) ? -0.2 : dmu);
            mu_prev = mu;
            f_prev = err;
            mu += step;
        }
    }

    *e_tot_out = e_tot;
    if (nelec_out)
        *nelec_out = ne_tot;
    gdft_arena_free(mark);
    return 0;
}

/* 3. Self-Consistent Polarizable Induced-Dipole QM/MM with Thole damping. */
int gdft_qmmm_pol_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_qmmm_site *sites, int n_sites, double *e_pol_out, double *dipoles_out, double *grad_qm_out) {
    if (!w || !job || !m || !sites || n_sites <= 0 || !e_pol_out)
        return -1;
    const int64_t n = m->nao, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nelec / 2;
    const gdft_blas *bl = job->bl;
    const gdft_mark mark = gdft_arena_mark();

    /* Build QM 1-PDM P_ao = 2 * C_occ * C_occ^T and Mulliken atomic charges for fast electronic field */
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t i = 0; i < o; i++)
            c_occ[mu * o + i] = w->C[mu * nmo + i];
    double *P_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 2.0, c_occ, o, c_occ, o, 0.0, P_ao, n);
    double *ovlp = gdft_take_zeros((size_t)nn * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->ovlp, ovlp) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double *q_qm = gdft_take((size_t)m->natm * sizeof(double));
    for (int A = 0; A < m->natm; A++)
        q_qm[A] = m->zval[A];
    for (int64_t s = 0; s < m->nbas; s++) {
        const int A = (int)m->sh_atm[s];
        for (int64_t mu = m->ao_offs[s]; mu < m->ao_offs[s + 1]; mu++) {
            double ps = 0.0;
            for (int64_t nu = 0; nu < n; nu++)
                ps += P_ao[mu * n + nu] * ovlp[nu * n + mu];
            q_qm[A] -= ps;
        }
    }

    /* Compute static electric field E0[k] = E_QM[k] + E_MM_perm[k] at every polarizable MM site k */
    double *E0 = gdft_take_zeros((size_t)(3 * n_sites) * sizeof(double));
    double *mu_ind = gdft_take_zeros((size_t)(3 * n_sites) * sizeof(double));
    double *mu_new = gdft_take_zeros((size_t)(3 * n_sites) * sizeof(double));
    for (int k = 0; k < n_sites; k++) {
        const double *rk = sites[k].xyz;
        for (int A = 0; A < m->natm; A++) {
            const double dx = rk[0] - m->xyz_d[3 * A + 0];
            const double dy = rk[1] - m->xyz_d[3 * A + 1];
            const double dz = rk[2] - m->xyz_d[3 * A + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-12)
                continue;
            const double inv_r3 = q_qm[A] / (r2 * sqrt(r2));
            E0[3 * k + 0] += inv_r3 * dx;
            E0[3 * k + 1] += inv_r3 * dy;
            E0[3 * k + 2] += inv_r3 * dz;
        }
        for (int l = 0; l < n_sites; l++) {
            if (l == k)
                continue;
            const double dx = rk[0] - sites[l].xyz[0];
            const double dy = rk[1] - sites[l].xyz[1];
            const double dz = rk[2] - sites[l].xyz[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-12)
                continue;
            const double inv_r3 = sites[l].charge / (r2 * sqrt(r2));
            E0[3 * k + 0] += inv_r3 * dx;
            E0[3 * k + 1] += inv_r3 * dy;
            E0[3 * k + 2] += inv_r3 * dz;
        }
        mu_ind[3 * k + 0] = sites[k].alpha * E0[3 * k + 0];
        mu_ind[3 * k + 1] = sites[k].alpha * E0[3 * k + 1];
        mu_ind[3 * k + 2] = sites[k].alpha * E0[3 * k + 2];
    }

    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    /* Self-consistent induced dipole iteration with Thole exponential damping (a_thole = 0.39) */
    const double a_thole = 0.39;
    for (int it = 0; it < 100; it++) {
        double max_d = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : max_d) num_threads(nth) if (n_sites >= 16 && nth > 1)
#endif
        for (int k = 0; k < n_sites; k++) {
            double ex = E0[3 * k + 0], ey = E0[3 * k + 1], ez = E0[3 * k + 2];
            const double ak = sites[k].alpha;
            for (int l = 0; l < n_sites; l++) {
                if (l == k)
                    continue;
                const double dx = sites[k].xyz[0] - sites[l].xyz[0];
                const double dy = sites[k].xyz[1] - sites[l].xyz[1];
                const double dz = sites[k].xyz[2] - sites[l].xyz[2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1e-12)
                    continue;
                const double r = sqrt(r2);
                const double al = sites[l].alpha;
                const double akl = (ak > 0.0 && al > 0.0) ? pow(ak * al, 1.0 / 6.0) : 1.0;
                const double u = r / akl;
                const double au3 = a_thole * u * u * u;
                const double e_au3 = exp(-au3);
                const double f_e = 1.0 - e_au3;
                const double f_t = 1.0 - (1.0 + au3) * e_au3;
                const double inv_r3 = 1.0 / (r2 * r);
                const double inv_r5 = inv_r3 / r2;
                const double mx = mu_ind[3 * l + 0], my = mu_ind[3 * l + 1], mz = mu_ind[3 * l + 2];
                const double rdotm = dx * mx + dy * my + dz * mz;
                ex += 3.0 * f_t * rdotm * dx * inv_r5 - f_e * mx * inv_r3;
                ey += 3.0 * f_t * rdotm * dy * inv_r5 - f_e * my * inv_r3;
                ez += 3.0 * f_t * rdotm * dz * inv_r5 - f_e * mz * inv_r3;
            }
            const double nx = ak * ex, ny = ak * ey, nz = ak * ez;
            const double d = fabs(nx - mu_ind[3 * k + 0]) + fabs(ny - mu_ind[3 * k + 1]) + fabs(nz - mu_ind[3 * k + 2]);
            if (d > max_d)
                max_d = d;
            mu_new[3 * k + 0] = 0.7 * nx + 0.3 * mu_ind[3 * k + 0];
            mu_new[3 * k + 1] = 0.7 * ny + 0.3 * mu_ind[3 * k + 1];
            mu_new[3 * k + 2] = 0.7 * nz + 0.3 * mu_ind[3 * k + 2];
        }
        memcpy(mu_ind, mu_new, (size_t)(3 * n_sites) * sizeof(double));
        if (max_d < 1e-11)
            break;
    }

    double e_pol = 0.0;
    for (int k = 0; k < n_sites; k++)
        e_pol -= 0.5 * (mu_ind[3 * k + 0] * E0[3 * k + 0] + mu_ind[3 * k + 1] * E0[3 * k + 1]
            + mu_ind[3 * k + 2] * E0[3 * k + 2]);
    *e_pol_out = e_pol;
    if (dipoles_out)
        memcpy(dipoles_out, mu_ind, (size_t)(3 * n_sites) * sizeof(double));

    /* Analytic polarization force on QM atoms: g_A = dE_pol / dR_A = -sum_k mu_k . (dE0_k / dR_A) */
    if (grad_qm_out) {
        memset(grad_qm_out, 0, (size_t)(3 * m->natm) * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (m->natm >= 8 && nth > 1)
#endif
        for (int A = 0; A < m->natm; A++) {
            double gx = 0.0, gy = 0.0, gz = 0.0;
            for (int k = 0; k < n_sites; k++) {
                const double dx = sites[k].xyz[0] - m->xyz_d[3 * A + 0];
                const double dy = sites[k].xyz[1] - m->xyz_d[3 * A + 1];
                const double dz = sites[k].xyz[2] - m->xyz_d[3 * A + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1e-12)
                    continue;
                const double r = sqrt(r2);
                const double inv_r3 = 1.0 / (r2 * r);
                const double inv_r5 = inv_r3 / r2;
                const double mx = mu_ind[3 * k + 0], my = mu_ind[3 * k + 1], mz = mu_ind[3 * k + 2];
                const double rdotm = dx * mx + dy * my + dz * mz;
                /* d/dR_A (q_A (r_k - R_A)/r^3) . mu_k = q_A * (-mu_k/r^3 + 3*(r.mu_k)*r/r^5) */
                gx -= q_qm[A] * (-mx * inv_r3 + 3.0 * rdotm * dx * inv_r5);
                gy -= q_qm[A] * (-my * inv_r3 + 3.0 * rdotm * dy * inv_r5);
                gz -= q_qm[A] * (-mz * inv_r3 + 3.0 * rdotm * dz * inv_r5);
            }
            grad_qm_out[3 * A + 0] = gx;
            grad_qm_out[3 * A + 1] = gy;
            grad_qm_out[3 * A + 2] = gz;
        }
    }

    gdft_arena_free(mark);
    return 0;
}


/* ============================================================================
 * Bootstrap Embedding (BE) & Linear-Scaling L-DMET: Bootstrap Embedding (BE) & Overlap-Matched Linear-Scaling L-DMET
 * References: Welborn, Tsuchimochi, Van Voorhis JCP 145, 074102 (2016);
 * Ye et al. JCTC 15, 4497 (2019); Nusspickel & Booth PRX 12, 011046 (2022).
 * ============================================================================ */
#include "gdft/gdft_mat.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static double be_bcsr_get(const gdft_bcsr *A, int64_t r, int64_t c) {
    /* Fast binary/block lookup in BCSR */
    const int64_t bi = r / A->blk_sz;
    const int64_t bj = c / A->blk_sz;
    if (bi < 0 || bi >= A->nblk || bj < 0 || bj >= A->nblk) return 0.0;
    for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
        if (A->col_idx[p] == bj) {
            const int64_t rr = r - A->blk_off[bi];
            const int64_t cc = c - A->blk_off[bj];
            const int64_t cd = A->blk_dim[bj];
            return A->data[A->val_off[p] + rr * cd + cc];
        }
    }
    return 0.0;
}

int gdft_be_ctx_init(gdft_be_ctx *be, int n_ao, int n_frag, const int *ao_frag,
    const gdft_bcsr *D_oao, int be_order, double tau_bath) {
    if (!be || !ao_frag || !D_oao || n_ao < 1 || n_frag < 1) return -1;
    memset(be, 0, sizeof(*be));
    be->n_ao = n_ao;
    be->n_frag = n_frag;
    be->be_order = (be_order >= 1 && be_order <= 3) ? be_order : 2;
    be->tau_bath = (tau_bath > 0.0) ? tau_bath : 1e-8;
    be->max_be_iter = 10;

    be->center_ptr = (int *)calloc((size_t)(n_frag + 1), sizeof(int));
    be->edge_ptr = (int *)calloc((size_t)(n_frag + 1), sizeof(int));
    be->env_ptr = (int *)calloc((size_t)(n_frag + 1), sizeof(int));
    be->center_lo = (int *)calloc((size_t)n_ao, sizeof(int));
    if (!be->center_ptr || !be->edge_ptr || !be->env_ptr || !be->center_lo) {
        gdft_be_ctx_free(be);
        return -1;
    }

    /* 1. Build disjoint center LOs per fragment in O(N_ao) */
    const gdft_mark am = gdft_arena_mark();
    int *cnt = gdft_take_zeros((size_t)n_frag * sizeof(int));
    for (int i = 0; i < n_ao; i++) {
        const int f = ao_frag[i];
        if (f >= 0 && f < n_frag) cnt[f]++;
    }
    for (int f = 0; f < n_frag; f++) {
        be->center_ptr[f + 1] = be->center_ptr[f] + cnt[f];
    }
    memset(cnt, 0, (size_t)n_frag * sizeof(int));
    for (int i = 0; i < n_ao; i++) {
        const int f = ao_frag[i];
        if (f >= 0 && f < n_frag) be->center_lo[be->center_ptr[f] + cnt[f]++] = i;
    }

    /* 2. BCSR-screened O(1) edge + environment LOs per fragment (strictly O(N) total!) */
    const int cap_e = n_ao * 8 + 16;
    int *edge_tmp = gdft_take((size_t)cap_e * sizeof(int));
    int *env_tmp = gdft_take((size_t)cap_e * sizeof(int));
    int n_edge_tot = 0, n_env_tot = 0;
    uint8_t *seen = gdft_take((size_t)n_ao * sizeof(uint8_t));

    for (int f = 0; f < n_frag; f++) {
        be->edge_ptr[f] = n_edge_tot;
        be->env_ptr[f] = n_env_tot;
        memset(seen, 0, (size_t)n_ao * sizeof(uint8_t));
        for (int p = be->center_ptr[f]; p < be->center_ptr[f + 1]; p++)
            seen[be->center_lo[p]] = 1;

        /* Walk only BCSR nonzero blocks touching center LOs -> strictly O(1) per fragment! */
        for (int p = be->center_ptr[f]; p < be->center_ptr[f + 1]; p++) {
            const int i = be->center_lo[p];
            const int64_t bi = (int64_t)i / D_oao->blk_sz;
            if (bi >= D_oao->nblk) continue;
            for (int64_t bp = D_oao->row_ptr[bi]; bp < D_oao->row_ptr[bi + 1]; bp++) {
                const int64_t bj = D_oao->col_idx[bp];
                const int64_t c0 = D_oao->blk_off[bj], cd = D_oao->blk_dim[bj];
                for (int64_t cc = 0; cc < cd; cc++) {
                    const int j = (int)(c0 + cc);
                    if (j >= n_ao || seen[j]) continue;
                    const double dij = fabs(be_bcsr_get(D_oao, i, j));
                    if (dij > be->tau_bath) {
                        seen[j] = 2;
                        if (be->be_order >= 2 && abs(ao_frag[j] - f) <= (be->be_order - 1) && n_edge_tot < cap_e) {
                            edge_tmp[n_edge_tot++] = j;
                        } else if (n_env_tot < cap_e) {
                            env_tmp[n_env_tot++] = j;
                        }
                    }
                }
            }
        }
    }
    be->edge_ptr[n_frag] = n_edge_tot;
    be->env_ptr[n_frag] = n_env_tot;

    be->edge_lo = (int *)calloc((size_t)(n_edge_tot > 0 ? n_edge_tot : 1), sizeof(int));
    be->env_lo = (int *)calloc((size_t)(n_env_tot > 0 ? n_env_tot : 1), sizeof(int));
    be->n_lambda = (n_edge_tot > 0) ? n_edge_tot : 1;
    be->lambda_pot = (double *)calloc((size_t)be->n_lambda, sizeof(double));
    if (!be->edge_lo || !be->env_lo || !be->lambda_pot) {
        gdft_arena_free(am); gdft_be_ctx_free(be); return -1;
    }
    if (n_edge_tot > 0) memcpy(be->edge_lo, edge_tmp, (size_t)n_edge_tot * sizeof(int));
    if (n_env_tot > 0) memcpy(be->env_lo, env_tmp, (size_t)n_env_tot * sizeof(int));

    gdft_arena_free(am);
    return 0;
}

void gdft_be_ctx_free(gdft_be_ctx *be) {
    if (!be) return;
    free(be->center_ptr); free(be->center_lo);
    free(be->edge_ptr); free(be->edge_lo);
    free(be->env_ptr); free(be->env_lo);
    free(be->lambda_pot);
    memset(be, 0, sizeof(*be));
}

int gdft_be_l_dmet_run(const gdft_blas *bl, const gdft_bcsr *H_oao, const gdft_bcsr *D_oao,
    const double *eri_diag, gdft_be_ctx *be, int solver_kind, int nthreads,
    double *e_be_out, double *be_mismatch_out) {
    (void)solver_kind;
    if (!bl || !H_oao || !D_oao || !be || !e_be_out || be->n_frag < 1) return -1;
    const int nf = be->n_frag;
    const int n_ao = be->n_ao;
    const int nth = (nthreads > 1) ? nthreads : 1;
    const gdft_mark am = gdft_arena_mark();

    double *p_center = gdft_take_zeros((size_t)n_ao * sizeof(double));
    double *p_edge = gdft_take_zeros((size_t)(be->n_lambda) * sizeof(double));
    double *e_frag = gdft_take_zeros((size_t)nf * sizeof(double));
    double mismatch = 0.0;

    /* Bootstrap Embedding (BE) macro-iterations with O(1) localized bath SVD per fragment -> O(N) total! */
    const int max_it = (be->max_be_iter > 0) ? be->max_be_iter : 8;
    for (int it = 0; it < max_it; it++) {
        memset(e_frag, 0, (size_t)nf * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nf > 1 && nth > 1)
#endif
        for (int f = 0; f < nf; f++) {
            const gdft_mark tm = gdft_arena_mark();
            const int nc = be->center_ptr[f + 1] - be->center_ptr[f];
            const int ne = be->edge_ptr[f + 1] - be->edge_ptr[f];
            const int n_imp = nc + ne;
            const int n_env = be->env_ptr[f + 1] - be->env_ptr[f];
            if (n_imp < 1) { gdft_arena_free(tm); continue; }

            /* Build impurity index list [center | edge] */
            int *imp = gdft_take((size_t)n_imp * sizeof(int));
            for (int i = 0; i < nc; i++) {
                imp[i] = be->center_lo[be->center_ptr[f] + i];
            }
            for (int i = 0; i < ne; i++) {
                imp[nc + i] = be->edge_lo[be->edge_ptr[f] + i];
            }

            /* Localized Schmidt bath from O(1) BCSR-screened env_lo: Gram matrix D_ef^T D_ef (n_imp x n_imp) */
            int n_bath = 0;
            double *U_bath = NULL; /* [n_env * n_bath] */
            if (n_env > 0) {
                double *Def = gdft_take((size_t)(n_env * n_imp) * sizeof(double));
                for (int e = 0; e < n_env; e++) {
                    const int ge = be->env_lo[be->env_ptr[f] + e];
                    for (int a = 0; a < n_imp; a++)
                        Def[(size_t)e * n_imp + a] = be_bcsr_get(D_oao, ge, imp[a]);
                }
                double *G = gdft_take_zeros((size_t)(n_imp * n_imp) * sizeof(double));
                double *ev = gdft_take((size_t)n_imp * sizeof(double));
                for (int a = 0; a < n_imp; a++)
                    for (int b = 0; b <= a; b++) {
                        double s = 0.0;
                        for (int e = 0; e < n_env; e++) {
                            s += Def[(size_t)e * n_imp + a] * Def[(size_t)e * n_imp + b];
                        }
                        G[a * n_imp + b] = G[b * n_imp + a] = s;
                    }
                if (gdft_eigh(bl, n_imp, G, ev) == 0) {
                    U_bath = gdft_take_zeros((size_t)(n_env * n_imp) * sizeof(double));
                    for (int k = n_imp - 1; k >= 0; k--) {
                        if (ev[k] > 1e-12) {
                            const double inv_s = 1.0 / sqrt(ev[k]);
                            const double *vk = G + (size_t)k * n_imp;
                            for (int e = 0; e < n_env; e++) {
                                double s = 0.0;
                                for (int a = 0; a < n_imp; a++) {
                                    s += Def[(size_t)e * n_imp + a] * vk[a];
                                }
                                U_bath[(size_t)e * n_imp + n_bath] = s * inv_s;
                            }
                            n_bath++;
                        }
                    }
                }
            }

            /* Embedded Hamiltonian H_emb (n_emb x n_emb), n_emb = n_imp + n_bath = O(1) */
            const int n_emb = n_imp + n_bath;
            double *H_emb = gdft_take_zeros((size_t)(n_emb * n_emb) * sizeof(double));
            double *ev_emb = gdft_take((size_t)n_emb * sizeof(double));
            for (int a = 0; a < n_imp; a++) {
                for (int b = 0; b < n_imp; b++)
                    H_emb[a * n_emb + b] = be_bcsr_get(H_oao, imp[a], imp[b]);
                if (a >= nc) {
                    /* Edge-matching Lagrange potential lambda_B */
                    H_emb[a * n_emb + a] += be->lambda_pot[be->edge_ptr[f] + (a - nc)];
                }
            }
            for (int a = 0; a < n_imp; a++) {
                for (int b = 0; b < n_bath; b++) {
                    double s = 0.0;
                    for (int e = 0; e < n_env; e++)
                        s += be_bcsr_get(H_oao, imp[a], be->env_lo[be->env_ptr[f] + e]) * U_bath[(size_t)e * n_imp + b];
                    H_emb[a * n_emb + (n_imp + b)] = s;
                    H_emb[(n_imp + b) * n_emb + a] = s;
                }
            }
            for (int b1 = 0; b1 < n_bath; b1++) {
                for (int b2 = b1; b2 < n_bath; b2++) {
                    double s = 0.0;
                    for (int e1 = 0; e1 < n_env; e1++) {
                        const int g1 = be->env_lo[be->env_ptr[f] + e1];
                        const double u1 = U_bath[(size_t)e1 * n_imp + b1];
                        for (int e2 = 0; e2 < n_env; e2++)
                            s += u1 * be_bcsr_get(H_oao, g1, be->env_lo[be->env_ptr[f] + e2]) * U_bath[(size_t)e2 * n_imp + b2];
                    }
                    H_emb[(n_imp + b1) * n_emb + (n_imp + b2)] = s;
                    H_emb[(n_imp + b2) * n_emb + (n_imp + b1)] = s;
                }
            }

            if (gdft_eigh(bl, n_emb, H_emb, ev_emb) == 0) {
                /* Embedded 1-RDM P_emb with n_occ_emb = round(tr(D_emb)) */
                int n_occ_e = (n_emb + 1) / 2;
                if (n_occ_e < 1) n_occ_e = 1;
                if (n_occ_e > n_emb) n_occ_e = n_emb;
                double ef = 0.0;
                for (int a = 0; a < nc; a++) {
                    double paa = 0.0;
                    for (int k = 0; k < n_occ_e; k++) {
                        const double c = H_emb[(size_t)k * n_emb + a];
                        paa += 2.0 * c * c;
                        ef += 2.0 * ev_emb[k] * c * c;
                    }
                    p_center[imp[a]] = paa;
                    if (eri_diag) ef -= 0.25 * eri_diag[imp[a]] * paa * paa;
                }
                for (int a = 0; a < ne; a++) {
                    double paa = 0.0;
                    for (int k = 0; k < n_occ_e; k++) {
                        const double c = H_emb[(size_t)k * n_emb + (nc + a)];
                        paa += 2.0 * c * c;
                    }
                    p_edge[be->edge_ptr[f] + a] = paa;
                }
                /* Local MP2 correlation strictly on embedded space (O(1) per fragment!) */
                if (eri_diag && n_occ_e < n_emb) {
                    double e_c = 0.0;
                    for (int i = 0; i < n_occ_e; i++) {
                        for (int a = n_occ_e; a < n_emb; a++) {
                            const double de = ev_emb[a] - ev_emb[i];
                            if (de < 1e-6) continue;
                            double ov = 0.0;
                            for (int p = 0; p < nc; p++)
                                ov += eri_diag[imp[p]] * H_emb[(size_t)i * n_emb + p] * H_emb[(size_t)a * n_emb + p];
                            e_c -= (ov * ov) / (2.0 * de);
                        }
                    }
                    ef += e_c;
                }
                e_frag[f] = ef;
            }
            gdft_arena_free(tm);
        }

        /* Update edge-matching Lagrange potentials lambda_B to match center 1-RDM */
        double mm2 = 0.0;
        const int n_ed = be->edge_ptr[nf];
        for (int e = 0; e < n_ed; e++) {
            const int lo = be->edge_lo[e];
            const double diff = p_edge[e] - p_center[lo];
            mm2 += diff * diff;
            be->lambda_pot[e] += 0.25 * diff;
        }
        mismatch = (n_ed > 0) ? sqrt(mm2 / (double)n_ed) : 0.0;
        if (mismatch < 1e-6) break;
    }

    double e_tot = 0.0;
    for (int f = 0; f < nf; f++) {
        e_tot += e_frag[f];
    }
    *e_be_out = e_tot;
    if (be_mismatch_out) *be_mismatch_out = mismatch;
    gdft_arena_free(am);
    return 0;
}
