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

/* Extract submatrix A[r0:r0+nr, c0:c0+nc] from a BCSR matrix into row-major out(nr, ld) in O(1) block lookups. */
static void nbo_bcsr_subblk(const gdft_bcsr *A, int64_t r0, int64_t nr, int64_t c0, int64_t nc,
    double *out, int64_t ld) {
    for (int64_t r = 0; r < nr; r++)
        memset(out + r * ld, 0, (size_t)nc * sizeof(double));
    if (nr <= 0 || nc <= 0 || A->nblk <= 0)
        return;
    const int64_t r1 = r0 + nr, c1 = c0 + nc;
    const int64_t rb0 = r0 / A->blk_sz;
    const int64_t rb1 = (r1 - 1) / A->blk_sz;
    for (int64_t rb = rb0; rb <= rb1 && rb < A->nblk; rb++) {
        const int64_t br0 = A->blk_off[rb], brd = A->blk_dim[rb];
        const int64_t rr0 = br0 > r0 ? br0 : r0;
        const int64_t rr1 = (br0 + brd) < r1 ? (br0 + brd) : r1;
        if (rr0 >= rr1) continue;
        for (int64_t p = A->row_ptr[rb]; p < A->row_ptr[rb + 1]; p++) {
            const int64_t cb = A->col_idx[p];
            const int64_t bc0 = A->blk_off[cb], bcd = A->blk_dim[cb];
            const int64_t cc0 = bc0 > c0 ? bc0 : c0;
            const int64_t cc1 = (bc0 + bcd) < c1 ? (bc0 + bcd) : c1;
            if (cc0 >= cc1) continue;
            const double *blk = A->data + A->val_off[p];
            for (int64_t r = rr0; r < rr1; r++) {
                const double *src = blk + (r - br0) * bcd + (cc0 - bc0);
                double *dst = out + (r - r0) * ld + (cc0 - c0);
                memcpy(dst, src, (size_t)(cc1 - cc0) * sizeof(double));
            }
        }
    }
}

int gdft_nbo_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, gdft_spec *spec) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const gdft_mark amark = gdft_arena_mark();

    /* Precompute atomic AO ranges [a0[a], a1[a]) in O(n) */
    int64_t *a0_arr = gdft_take((size_t)m->natm * sizeof(int64_t));
    int64_t *a1_arr = gdft_take((size_t)m->natm * sizeof(int64_t));
    for (int a = 0; a < m->natm; a++)
        a0_arr[a] = n, a1_arr[a] = 0;
    for (int64_t mu = 0; mu < n; mu++) {
        const int a = (int)m->sh_atm[m->ao_sh[mu]];
        if (a >= 0 && a < m->natm) {
            if (mu < a0_arr[a]) a0_arr[a] = mu;
            if (mu + 1 > a1_arr[a]) a1_arr[a] = mu + 1;
        }
    }

    double *s_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    {
        const int64_t sh[2] = { 0, m->nbas };
        gdft_int_mat(job->ci->ovlp, 0, gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env),
            s_ao, m->ao_offs, sh, sh, 0, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
    }

    /* Strict O(N) BCSR path for n >= 256: zero dense n*n GEMMs for P_NAO and atomic/pair extraction. */
    if (n >= 256) {
        const gdft_mark bmark = gdft_arena_mark();
        gdft_bcsr bS = { 0 }, bX = { 0 }, bShalf = { 0 }, bXSX = { 0 }, bI = { 0 }, bDiff = { 0 };
        gdft_bcsr bD = { 0 }, bDS = { 0 }, bP = { 0 };
        int it_s = 0;
        if (gdft_bcsr_from_dense(n, 16, s_ao, 1e-10, &bS) == 0
            && gdft_bcsr_sinvhalf(bl, &bS, 1e-10, 1e-10, 40, &bX, &it_s, job->nthreads) == 0
            && gdft_bcsr_gemm(bl, &bS, &bX, 1.0, 1e-10, &bShalf, job->nthreads) == 0
            && gdft_bcsr_gemm(bl, &bX, &bShalf, 1.0, 1e-10, &bXSX, job->nthreads) == 0
            && gdft_bcsr_eye(n, 16, 1.0, &bI) == 0
            && gdft_bcsr_axpy(1.0, &bXSX, -1.0, &bI, 0.0, &bDiff) == 0
            && gdft_bcsr_frob(&bDiff) / sqrt((double)n) < 1e-6
            && gdft_bcsr_from_dense(n, 16, w->D_f, 1e-10, &bD) == 0
            && gdft_bcsr_gemm(bl, &bD, &bShalf, 1.0, 1e-10, &bDS, job->nthreads) == 0
            && gdft_bcsr_gemm(bl, &bShalf, &bDS, 1.0, 1e-10, &bP, job->nthreads) == 0) {
            /* Diagonalize atomic blocks of bP in O(N) and store block-diagonal U_a and occ_a */
            int64_t *u_off = gdft_take((size_t)(m->natm + 1) * sizeof(int64_t));
            u_off[0] = 0;
            for (int a = 0; a < m->natm; a++) {
                const int64_t na = a1_arr[a] > a0_arr[a] ? (a1_arr[a] - a0_arr[a]) : 0;
                u_off[a + 1] = u_off[a] + na * na;
            }
            double *u_blks = gdft_take_zeros((size_t)(u_off[m->natm] > 0 ? u_off[m->natm] : 1) * sizeof(double));
            double *nao_occ = gdft_take_zeros((size_t)n * sizeof(double));
            for (int a = 0; a < m->natm; a++) {
                const int64_t i0 = a0_arr[a], na = a1_arr[a] - i0;
                if (na <= 0) {
                    spec->nbo_chg[a] = (double)m->zval[a];
                    continue;
                }
                const gdft_mark lm = gdft_arena_mark();
                double *blk = gdft_take((size_t)(na * na) * sizeof(double));
                double *occ = gdft_take((size_t)na * sizeof(double));
                nbo_bcsr_subblk(&bP, i0, na, i0, na, blk, na);
                gdft_eigh(bl, na, blk, occ);
                double q = 0.0;
                double *ua = u_blks + u_off[a];
                for (int64_t r = 0; r < na; r++) {
                    q += occ[r];
                    nao_occ[i0 + r] = occ[r];
                    for (int64_t c = 0; c < na; c++)
                        ua[c * na + r] = blk[r * na + c];
                }
                spec->nbo_chg[a] = (double)m->zval[a] - q;
                gdft_arena_free(lm);
            }
            /* Search spatially neighboring atom pairs (R_ab <= 6.5 bohr) via O(N) spatial hash cell list */
            spec->nbo_nbond = 0;
            int64_t nbuck = 128;
            while (nbuck < 2 * (int64_t)m->natm && nbuck < (1LL << 26))
                nbuck <<= 1;
            const int64_t hmask = nbuck - 1;
            const double inv_cw = 1.0 / 6.5;
            int *ch_head = gdft_take((size_t)nbuck * sizeof(int));
            int *ch_next = gdft_take((size_t)m->natm * sizeof(int));
            int64_t *acx = gdft_take((size_t)m->natm * sizeof(int64_t));
            int64_t *acy = gdft_take((size_t)m->natm * sizeof(int64_t));
            int64_t *acz = gdft_take((size_t)m->natm * sizeof(int64_t));
            for (int64_t h = 0; h < nbuck; h++) ch_head[h] = -1;
            for (int a = 0; a < m->natm; a++) {
                const int64_t gx = (int64_t)floor(m->xyz_d[3 * a + 0] * inv_cw);
                const int64_t gy = (int64_t)floor(m->xyz_d[3 * a + 1] * inv_cw);
                const int64_t gz = (int64_t)floor(m->xyz_d[3 * a + 2] * inv_cw);
                acx[a] = gx, acy[a] = gy, acz[a] = gz;
                const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)hmask;
                ch_next[a] = ch_head[h];
                ch_head[h] = a;
            }
            for (int a = 0; a < m->natm && spec->nbo_nbond < _NBO_MAXBOND; a++) {
                const int64_t a0 = a0_arr[a], na = a1_arr[a] - a0;
                if (na <= 0) continue;
                const double ax = m->xyz_d[3 * a + 0], ay = m->xyz_d[3 * a + 1], az = m->xyz_d[3 * a + 2];
                for (int64_t dcx = -1; dcx <= 1; dcx++)
                    for (int64_t dcy = -1; dcy <= 1; dcy++)
                        for (int64_t dcz = -1; dcz <= 1; dcz++) {
                            const int64_t nx = acx[a] + dcx, ny = acy[a] + dcy, nz = acz[a] + dcz;
                            const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)hmask;
                            for (int b = ch_head[h]; b >= 0 && spec->nbo_nbond < _NBO_MAXBOND; b = ch_next[b]) {
                                if (b <= a || acx[b] != nx || acy[b] != ny || acz[b] != nz) continue;
                                const int64_t b0 = a0_arr[b], nb = a1_arr[b] - b0;
                                if (nb <= 0) continue;
                                const double dx = m->xyz_d[3 * b + 0] - ax;
                                const double dy = m->xyz_d[3 * b + 1] - ay;
                                const double dz = m->xyz_d[3 * b + 2] - az;
                                if (dx * dx + dy * dy + dz * dz > 42.25) continue;
                                const gdft_mark pm = gdft_arena_mark();
                                const int64_t nab = na + nb;
                                double *pab = gdft_take((size_t)(na * nb) * sizeof(double));
                                double *t_ab = gdft_take((size_t)(na * nb) * sizeof(double));
                                double *pab_n = gdft_take((size_t)(na * nb) * sizeof(double));
                                double *blk = gdft_take_zeros((size_t)(nab * nab) * sizeof(double));
                                double *occ = gdft_take((size_t)nab * sizeof(double));
                                nbo_bcsr_subblk(&bP, a0, na, b0, nb, pab, nb);
                                const double *ua = u_blks + u_off[a], *ub = u_blks + u_off[b];
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, nb, nb, 1.0, pab, nb, ub, nb, 0.0, t_ab, nb);
                                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, na, nb, na, 1.0, ua, na, t_ab, nb, 0.0, pab_n, nb);
                                for (int64_t r = 0; r < na; r++)
                                    blk[r * nab + r] = (nao_occ[a0 + r] >= _NBO_CORE_OCC) ? 0.0 : nao_occ[a0 + r];
                                for (int64_t c = 0; c < nb; c++)
                                    blk[(na + c) * nab + (na + c)] = (nao_occ[b0 + c] >= _NBO_CORE_OCC) ? 0.0 : nao_occ[b0 + c];
                                for (int64_t r = 0; r < na; r++) {
                                    if (nao_occ[a0 + r] >= _NBO_CORE_OCC) continue;
                                    for (int64_t c = 0; c < nb; c++) {
                                        if (nao_occ[b0 + c] >= _NBO_CORE_OCC) continue;
                                        const double v = pab_n[r * nb + c];
                                        blk[r * nab + (na + c)] = v;
                                        blk[(na + c) * nab + r] = v;
                                    }
                                }
                                gdft_eigh(bl, nab, blk, occ);
                                for (int64_t k = 0; k < nab && spec->nbo_nbond < _NBO_MAXBOND; k++) {
                                    if (occ[k] < _NBO_BOND_OCC) continue;
                                    double wa = 0.0, wb = 0.0;
                                    for (int64_t r = 0; r < na; r++) wa += blk[k * nab + r] * blk[k * nab + r];
                                    for (int64_t r = na; r < nab; r++) wb += blk[k * nab + r] * blk[k * nab + r];
                                    if (wa > _NBO_POL_CUT && wb > _NBO_POL_CUT) {
                                        const int idx = spec->nbo_nbond++;
                                        spec->nbo_b_atm[2 * idx + 0] = a;
                                        spec->nbo_b_atm[2 * idx + 1] = b;
                                        spec->nbo_b_occ[idx] = occ[k];
                                    }
                                }
                                gdft_arena_free(pm);
                            }
                        }
            }
            spec->nbo_e2_max = 0.0;
            gdft_arena_free(bmark);
            gdft_arena_free(amark);
            return 0;
        }
        gdft_arena_free(bmark);
    }

    /* Canonical dense path for small systems (n < 256) */
    double *s_vec = gdft_take((size_t)nn * sizeof(double));
    double *s_val = gdft_take((size_t)n * sizeof(double));
    double *s_half = gdft_take((size_t)nn * sizeof(double));
    double *s_minv = gdft_take((size_t)nn * sizeof(double));
    double *tmp = gdft_take((size_t)nn * sizeof(double));
    double *p_nao = gdft_take((size_t)nn * sizeof(double));
    double *f_ao = gdft_take((size_t)nn * sizeof(double));
    double *f_nao = gdft_take((size_t)nn * sizeof(double));
    memcpy(s_vec, s_ao, (size_t)nn * sizeof(double));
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
