#include "gdft_bcsr.h"
#include "gdft_linalg.h"
/* Natural Atomic Orbitals (NAO), Natural Bond Orbitals (NBO), and E(2) perturbation analysis in float64. */
#include "../priv.h"
#include "gdft_arena.h"

enum { _NBO_MAXBOND = 512 };
static const double _NBO_S_CUT = 1e-10;
static const double _NBO_CORE_OCC = 1.90;
static const double _NBO_BOND_OCC = 1.50;
static const double _NBO_POL_CUT = 0.1;
static const double _NBO_DON_OCC = 0.8;
static const double _NBO_ACC_OCC = 0.5;
static const double _NBO_E2_GAP = 0.05;
static const double _NBO_H2KCAL = 627.5095;

int gdft_nbo_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const gdft_mark amark = gdft_arena_mark();

    /* Build S^{1/2} and S^{-1/2} via eigendecomposition of overlap S */
    double *s_vec = gdft_take((size_t)nn * sizeof(double));
    double *s_val = gdft_take((size_t)n * sizeof(double));
    double *s_half = gdft_take((size_t)nn * sizeof(double));
    double *s_minv = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *p_nao = gdft_take((size_t)nn * sizeof(double));
    double *f_ao = gdft_take((size_t)nn * sizeof(double));
    double *f_nao = gdft_take((size_t)nn * sizeof(double));

    double *s_ao = gdft_take((size_t)nn * sizeof(double));
    {
        const int64_t sh[2] = { 0, m->nbas };
        double *sd = gdft_take((size_t)nn * sizeof(double));
        memset(sd, 0, (size_t)nn * sizeof(double));
        gdft_int_mat(job->ci->ovlp, 0, gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env),
            sd, m->ao_offs, sh, sh, 0, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
        for (int64_t i = 0; i < nn; i++)
            s_ao[i] = (double)sd[i], s_vec[i] = (double)sd[i];
    }
    int bcsr_ok = 0;
    if (n >= 256) {
        const gdft_mark bmark = gdft_arena_mark();
        gdft_bcsr bS, bX, bShalf, bXSX, bI, bDiff;
        int it_s = 0;
        if (gdft_bcsr_from_dense(n, 16, s_ao, 1e-10, &bS) == 0
            && gdft_bcsr_sinvhalf(bl, &bS, 1e-10, 1e-10, 40, &bX, &it_s, job->nthreads) == 0
            && gdft_bcsr_gemm(bl, &bS, &bX, 1.0, 1e-10, &bShalf, job->nthreads) == 0
            && gdft_bcsr_gemm(bl, &bX, &bShalf, 1.0, 1e-10, &bXSX, job->nthreads) == 0
            && gdft_bcsr_eye(n, 16, 1.0, &bI) == 0
            && gdft_bcsr_axpy(1.0, &bXSX, -1.0, &bI, 0.0, &bDiff) == 0
            && gdft_bcsr_frob(&bDiff) / sqrt((double)n) < 1e-6
            && gdft_bcsr_to_dense(&bShalf, s_half) == 0
            && gdft_bcsr_to_dense(&bX, s_minv) == 0) {
            bcsr_ok = 1;
        }
        gdft_arena_free(bmark);
    }
    if (!bcsr_ok) {
        if (gdft_eigh(bl, n, s_vec, s_val)) {
            gdft_arena_free(amark);
            return -1;
        }
        double *v_sh = gdft_take((size_t)nn * sizeof(double));
        double *v_si = gdft_take((size_t)nn * sizeof(double));
        for (int64_t k = 0; k < n; k++) {
            const double sh = s_val[k] > _NBO_S_CUT ? sqrt(s_val[k]) : 0.0;
            const double si = s_val[k] > _NBO_S_CUT ? 1.0 / sh : 0.0;
            const double *vk = s_vec + k * n;
            double *r_sh = v_sh + k * n;
            double *r_si = v_si + k * n;
            for (int64_t i = 0; i < n; i++) {
                r_sh[i] = sh * vk[i];
                r_si[i] = si * vk[i];
            }
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, s_vec, n, v_sh, n, 0.0, s_half, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, s_vec, n, v_si, n, 0.0, s_minv, n);
    }
    /* P_NAO = S^{1/2} D S^{1/2} */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, w->D_f, n, s_half, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, s_half, n, tmp, n, 0.0, p_nao, n);

    /* Diagonalize each atomic block of P_NAO to obtain NAO occupancies and atomic charges */
    double *u_nao = gdft_take((size_t)nn * sizeof(double));
    memset(u_nao, 0, (size_t)nn * sizeof(double));
    for (int a = 0; a < m->natm; a++) {
        int64_t i0 = n, i1 = 0;
        for (int64_t mu = 0; mu < n; mu++)
            if (m->sh_atm[m->ao_sh[mu]] == a) {
                if (mu < i0)
                    i0 = mu;
                if (mu + 1 > i1)
                    i1 = mu + 1;
            }
        const int64_t na = i1 - i0;
        if (na <= 0) {
            spec->nbo_chg[a] = (double)m->zval[a];
            continue;
        }
        double *blk = gdft_take((size_t)(na * na) * sizeof(double));
        double *occ = gdft_take((size_t)na * sizeof(double));
        for (int64_t r = 0; r < na; r++)
            for (int64_t c = 0; c < na; c++)
                blk[r * na + c] = p_nao[(i0 + r) * n + (i0 + c)];
        gdft_eigh(bl, na, blk, occ);
        double q = 0.0;
        for (int64_t r = 0; r < na; r++) {
            q += (double)occ[r];
            for (int64_t c = 0; c < na; c++)
                u_nao[(i0 + c) * n + (i0 + r)] = blk[r * na + c];
        }
        spec->nbo_chg[a] = (double)m->zval[a] - q;
    }

    /* Transform P_NAO and Fock matrix into NAO basis: P' = U^T P_NAO U, F' = U^T S^{1/2} (S C eps C^T S) S^{1/2} U */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p_nao, n, u_nao, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, u_nao, n, tmp, n, 0.0, p_nao, n);
    /* Deflate 1-center core/lone-pair NAOs (occ >= 1.90) before 2-center Lewis bond search */
    double *p_bond = gdft_take((size_t)nn * sizeof(double));
    memcpy(p_bond, p_nao, (size_t)nn * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        if (p_nao[i * n + i] >= _NBO_CORE_OCC) {
            for (int64_t j = 0; j < n; j++)
                p_bond[i * n + j] = p_bond[j * n + i] = 0.0;
        }
    }

    double *sc = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *sce = gdft_take((size_t)(n * nmo) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, s_ao, n, w->C_f, nmo, 0.0, sc, nmo);
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t k = 0; k < nmo; k++)
            sce[mu * nmo + k] = sc[mu * nmo + k] * (double)w->eps[k];
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, sce, nmo, sc, nmo, 0.0, f_ao, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, f_ao, n, s_minv, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, s_minv, n, tmp, n, 0.0, f_nao, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, f_nao, n, u_nao, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, u_nao, n, tmp, n, 0.0, f_nao, n);

    /* Search 2-center atom pairs (a < b) for bonding NBOs (max eigenvalue of 2-atom P_NAO block >= 1.5) */
    spec->nbo_nbond = 0;
    for (int a = 0; a < m->natm; a++) {
        int64_t a0 = n, a1 = 0;
        for (int64_t mu = 0; mu < n; mu++)
            if (m->sh_atm[m->ao_sh[mu]] == a) {
                if (mu < a0)
                    a0 = mu;
                if (mu + 1 > a1)
                    a1 = mu + 1;
            }
        for (int b = a + 1; b < m->natm && spec->nbo_nbond < _NBO_MAXBOND; b++) {
            int64_t b0 = n, b1 = 0;
            for (int64_t mu = 0; mu < n; mu++)
                if (m->sh_atm[m->ao_sh[mu]] == b) {
                    if (mu < b0)
                        b0 = mu;
                    if (mu + 1 > b1)
                        b1 = mu + 1;
                }
            const int64_t na = a1 - a0, nb = b1 - b0, nab = na + nb;
            if (nab <= 0)
                continue;
            double *blk = gdft_take((size_t)(nab * nab) * sizeof(double));
            double *occ = gdft_take((size_t)nab * sizeof(double));
            for (int64_t r = 0; r < nab; r++) {
                const int64_t ir = r < na ? a0 + r : b0 + (r - na);
                for (int64_t c = 0; c < nab; c++) {
                    const int64_t ic = c < na ? a0 + c : b0 + (c - na);
                    blk[r * nab + c] = p_bond[ir * n + ic];
                }
            }
            gdft_eigh(bl, nab, blk, occ);
            for (int64_t k = 0; k < nab && spec->nbo_nbond < _NBO_MAXBOND; k++) {
                /* Require non-trivial weight on both atoms a and b (delocalized bond) */
                if (occ[k] < _NBO_BOND_OCC)
                    continue;
                double wa = 0.0, wb = 0.0;
                for (int64_t r = 0; r < na; r++)
                    wa += blk[k * nab + r] * blk[k * nab + r];
                for (int64_t r = na; r < nab; r++)
                    wb += blk[k * nab + r] * blk[k * nab + r];
                if (wa > _NBO_POL_CUT && wb > _NBO_POL_CUT) {
                    const int idx = spec->nbo_nbond++;
                    spec->nbo_b_atm[2 * idx + 0] = a;
                    spec->nbo_b_atm[2 * idx + 1] = b;
                    spec->nbo_b_occ[idx] = (double)occ[k];
                }
            }
        }
    }

    /* Second-order perturbation E(2) = q_i |F_ij|^2 / (eps_j - eps_i) in kcal/mol between occupied & empty NAOs */
    double e2_max = 0.0;
    for (int64_t i = 0; i < n; i++) {
        if (p_nao[i * n + i] < _NBO_DON_OCC)
            continue;
        for (int64_t j = 0; j < n; j++) {
            if (p_nao[j * n + j] > _NBO_ACC_OCC || m->sh_atm[m->ao_sh[i]] == m->sh_atm[m->ao_sh[j]])
                continue;
            const double de = (double)(f_nao[j * n + j] - f_nao[i * n + i]);
            if (de > _NBO_E2_GAP) {
                const double fij = (double)f_nao[i * n + j];
                const double e2 = (double)p_nao[i * n + i] * (fij * fij) / de * _NBO_H2KCAL;
                if (e2 > e2_max)
                    e2_max = e2;
            }
        }
    }
    spec->nbo_e2_max = e2_max;
    gdft_arena_free(amark);
    return 0;
}
