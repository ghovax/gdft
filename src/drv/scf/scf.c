#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_corr.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_la.h"
#include "gdft/gdft_sym.h"
#include "gdft/gdft_gpu.h"
#include "../../../include/gdft/gdft_pg.h"
/* RHF/UHF/ROHF and RKS/UKS SCF driver with DF/COSX integrals and DIIS/ADIIS/EDIIS/QC. */
#include "gdft_linalg.h"
#include "gdft_x2c.h"
#include "priv.h"

/* Pulay step-norm cap engaged during recent oscillation; keeps large DIIS steps bounded. */
static const double _SCF_SMEAR_ON = 1.0e-3;
static const double _SCF_SOSC_RATIO = 1.2;
static const int _SCF_SOSC_MIN = 2;

/* Guest-Saunders effective Fock matrix in MO basis, transformed back to AO F_a, with MO commutator error. */
static double rohf_fock_d(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t na, int64_t nb, double *Fa,
    const double *Fb, const double *C, const double *S, const double *X, double *T1, double *T2,
    double *M, double *A, double *eps_a, double *eps_b, double *err) {
    GDFT_SPAN_FN("drv");
    const int64_t nn = n * n, mm = nmo * nmo;
    /* T1 = Fa * C, T2 = C^T * Fa * C */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, Fa, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, T1, nmo, 0.0, T2, nmo);
    /* T1 = Fb * C, M = C^T * Fb * C */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, Fb, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, T1, nmo, 0.0, M, nmo);
    double max_err = 0.0;
    for (int64_t p = 0; p < nmo; p++) {
        eps_a[p] = T2[p * nmo + p];
        eps_b[p] = M[p * nmo + p];
        err[p * nmo + p] = 0.0;
        const double vpp = 0.5 * (T2[p * nmo + p] + M[p * nmo + p]);
        T2[p * nmo + p] = vpp;
        for (int64_t q = p + 1; q < nmo; q++) {
            const double fa = T2[p * nmo + q], fb = M[p * nmo + q], fc = 0.5 * (fa + fb);
            double v = fc, e = 0.0;
            if (p < nb && q >= nb && q < na)
                v = fb, e = fb;
            else if (p >= nb && p < na && q >= na)
                v = fa, e = fa;
            else if (p < nb && q >= na)
                v = fc, e = fc;
            T2[p * nmo + q] = T2[q * nmo + p] = v;
            err[p * nmo + q] = e;
            err[q * nmo + p] = -e;
            const double ae = fabs(e);
            if (ae > max_err)
                max_err = ae;
        }
    }
    /* Fa = (S * C) * F_eff * (S * C)^T */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, T1, nmo, T2, nmo, 0.0, M, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, M, nmo, T1, nmo, 0.0, Fa, n);
    /* Rotate err from MO basis C into fixed Lowdin basis X: U = X^T * (S * C), err_X = U * err * U^T */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, X, nmo, T1, nmo, 0.0, A, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, A, nmo, err, nmo, 0.0, M, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, nmo, 1.0, M, nmo, A, nmo, 0.0, err, nmo);
    (void)nn;
    (void)mm;
    return max_err;
}

/* Pulay commutator E = X^T (F D S - S D F) X in double (SCF fixed-point exception). */
static double scf_grad_d(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t nocc, double occ, int use_occ,
    const double *F, const double *D, const double *C, const double *X, const double *SX,
    double *T1, double *T2, double *M, double *L, double *A, double *B, double *err) {
    GDFT_SPAN_FN("drv");
    (void)L;
    if (use_occ && nocc > 0 && 4 * nocc < 3 * n) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, F, n, C, nmo, 0.0, T1, nocc);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nocc, n, 1.0, X, nmo, T1, nocc, 0.0, B, nocc);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nocc, n, 1.0, SX, nmo, C, nmo, 0.0, A, nocc);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, nocc, occ, B, nocc, A, nocc, 0.0, M, nmo);
    } else {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F, n, X, nmo, 0.0, T1, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, D, n, SX, nmo, 0.0, T2, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, T1, nmo, T2, nmo, 0.0, M, nmo);
    }
    double max_err = 0.0;
    for (int64_t p = 0; p < nmo; p++) {
        err[p * nmo + p] = 0.0;
        for (int64_t q = 0; q < p; q++) {
            const double v = M[p * nmo + q] - M[q * nmo + p];
            err[p * nmo + q] = v;
            err[q * nmo + p] = -v;
            const double av = fabs(v);
            if (av > max_err)
                max_err = av;
        }
    }
    return max_err;
}

/* Equilibrated double-precision Pulay DIIS solve (SCF fixed-point exception). */
static double x2c_gto_norm(int l, double a) {
    double fac = 1.0;
    for (int k = 1; k <= 2 * l + 1; k += 2)
        fac *= (double)k;
    return sqrt(pow(2.0 * a, l + 1.5) * pow(2.0, l + 1.5) / (fac * sqrt(M_PI)));
}

/* Evaluate X2C/DKH2 core Hamiltonian in the decontracted primitive basis and recontract to AO basis. */
static int rel_ham_uncontr(const gdft_mol *m, const gdft_cint *ci, const gdft_blas *bl, int rel,
    const double *S_d, const double *T_d, const double *V_d, double *H_d, int nthreads) {
    const int64_t n = m->nao, nn = n * n;
    int max_u = 0;
    for (int s = 0; s < m->nbas; s++)
        max_u += m->bas[s * 8 + 2];
    int *ubas = malloc((size_t)(max_u * 8) * sizeof(int));
    int64_t *uoffs = malloc((size_t)(max_u + 1) * sizeof(int64_t));
    double *uenv = malloc((size_t)(m->env_len + max_u) * sizeof(double));
    if (!ubas || !uoffs || !uenv) {
        free(ubas), free(uoffs), free(uenv);
        return -1;
    }
    memcpy(uenv, m->env, (size_t)m->env_len * sizeof(double));

    int unbas = 0, env_cur = (int)m->env_len;
    int64_t nu = 0;
    /* First pass: collect unique (atom, l, exp) primitive shells */
    int *prim_map = malloc((size_t)max_u * sizeof(int));
    if (!prim_map) {
        free(ubas), free(uoffs), free(uenv);
        return -1;
    }
    int pidx = 0;
    for (int s = 0; s < m->nbas; s++) {
        const int atm = m->bas[s * 8 + 0], l = m->bas[s * 8 + 1], np = m->bas[s * 8 + 2], pexp = m->bas[s * 8 + 5];
        for (int p = 0; p < np; p++) {
            const double ex = m->env[pexp + p];
            int found = -1;
            for (int u = 0; u < unbas; u++) {
                if (ubas[u * 8 + 0] == atm && ubas[u * 8 + 1] == l && fabs(uenv[ubas[u * 8 + 5]] - ex) <= 1e-10 * (1.0 + fabs(ex))) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = unbas++;
                ubas[found * 8 + 0] = atm;
                ubas[found * 8 + 1] = l;
                ubas[found * 8 + 2] = 1;
                ubas[found * 8 + 3] = 1;
                ubas[found * 8 + 4] = 0;
                ubas[found * 8 + 5] = pexp + p;
                ubas[found * 8 + 6] = env_cur;
                ubas[found * 8 + 7] = 0;
                uenv[env_cur++] = x2c_gto_norm(l, ex);
                uoffs[found] = nu;
                nu += 2 * l + 1;
            }
            prim_map[pidx++] = found;
        }
    }
    uoffs[unbas] = nu;

    /* Build contraction matrix C_u (nu, n) */
    double *C_u = calloc((size_t)(nu * n), sizeof(double));
    double *S_u = calloc((size_t)(nu * nu), sizeof(double));
    double *T_u = calloc((size_t)(nu * nu), sizeof(double));
    double *V_u = calloc((size_t)(nu * nu), sizeof(double));
    double *W_u = calloc((size_t)(nu * nu), sizeof(double));
    double *H_u = calloc((size_t)(nu * nu), sizeof(double));
    double *tmp = malloc((size_t)(nu * n) * sizeof(double));
    if (!C_u || !S_u || !T_u || !V_u || !W_u || !H_u || !tmp) {
        free(ubas), free(uoffs), free(uenv), free(prim_map);
        free(C_u), free(S_u), free(T_u), free(V_u), free(W_u), free(H_u), free(tmp);
        return -1;
    }
    pidx = 0;
    for (int s = 0; s < m->nbas; s++) {
        const int l = m->bas[s * 8 + 1], np = m->bas[s * 8 + 2], nc = m->bas[s * 8 + 3];
        const int pexp = m->bas[s * 8 + 5], pcoeff = m->bas[s * 8 + 6];
        const int64_t nao_sh = 2 * l + 1;
        const int64_t cao0 = m->ao_offs[s];
        for (int p = 0; p < np; p++) {
            const int u = prim_map[pidx++];
            const double gn = x2c_gto_norm(l, m->env[pexp + p]);
            const int64_t uao0 = uoffs[u];
            for (int c = 0; c < nc; c++) {
                const double w = m->env[pcoeff + c * np + p] / gn;
                for (int m_i = 0; m_i < nao_sh; m_i++)
                    C_u[(uao0 + m_i) * n + (cao0 + c * nao_sh + m_i)] += w;
            }
        }
    }

    const int64_t sh_u[2] = { 0, unbas };
    int64_t ws = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, ubas, unbas, uenv);
    int64_t wt = gdft_query_work(ci->kin, 2, m->atm, m->natm, ubas, unbas, uenv);
    int64_t wv = gdft_query_work(ci->nuc, 2, m->atm, m->natm, ubas, unbas, uenv);
    int64_t ww = gdft_query_work(ci->pnucp, 2, m->atm, m->natm, ubas, unbas, uenv);
    gdft_int_mat(ci->ovlp, 0, ws, S_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);
    gdft_int_mat(ci->kin, 0, wt, T_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);
    gdft_int_mat(ci->nuc, 0, wv, V_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);
    gdft_int_mat(ci->pnucp, 0, ww, W_u, uoffs, sh_u, sh_u, 1, 1, nu, nu, m->atm, m->natm, ubas, unbas, uenv, nthreads);

    if (rel == 2)
        gdft_dkh2_ham(bl, S_u, T_u, V_u, W_u, nu, 137.035999084, 1e-8, H_u, nthreads);
    else
        gdft_x2c_ham(bl, S_u, T_u, V_u, W_u, nu, 137.035999084, 1e-8, H_u, nthreads);

    /* H_d = C_u^T * H_u * C_u */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nu, n, nu, 1.0, H_u, nu, C_u, n, 0.0, tmp, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, nu, 1.0, C_u, n, tmp, n, 0.0, H_d, n);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < i; j++) {
            const double v = 0.5 * (H_d[i * n + j] + H_d[j * n + i]);
            H_d[i * n + j] = H_d[j * n + i] = v;
        }
    (void)S_d;
    (void)T_d;
    (void)V_d;
    (void)nn;
    free(ubas), free(uoffs), free(uenv), free(prim_map);
    free(C_u), free(S_u), free(T_u), free(V_u), free(W_u), free(H_u), free(tmp);
    return 0;
}

/* Unpacked 3-center DF-K tensor memory ceiling before switching to packed DF-J + COSX. */
#ifdef __EMSCRIPTEN__
static const double _DFK_BYTES_MAX = 1.5e9;
#else
static const double _DFK_BYTES_MAX = 16.0e9;
#endif
/* Empirical BLAS-3 dgemm-equivalent FLOP weights per surviving shell pair per COSX grid point
 * (low-L Obara-Saika eval_rinv_os_blk vs high-L libcint cint1e_rinv_sph). */
static const double _COSX_LOWL_EQ_FLOP = 1050.0;
static const double _COSX_HIGHL_EQ_FLOP = 3800.0;

static int soao_mat_is_sym(const gdft_soao *so, const double *M) {
    if (!so || so->nirr <= 1 || !so->ao_perm || !so->ao_sign)
        return 0;
    const int64_t n = so->nao;
    for (int g = 1; g < so->nirr; g++) {
        const int64_t *pg = so->ao_perm + g * n;
        const signed char *sg = so->ao_sign + g * n;
        for (int64_t i = 0; i < n; i++) {
            const int64_t pi = pg[i];
            const double si = (double)sg[i];
            for (int64_t j = 0; j <= i; j++) {
                if (fabs(M[pi * n + pg[j]] * si * (double)sg[j] - M[i * n + j]) > 1e-8)
                    return 0;
            }
        }
    }
    return 1;
}

int gdft_scf_run(gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_warm *warm,
    int allow_cosx, gdft_res *res, double *mark) {
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    gdft_grid grid = { 0 };
    if (gp)
        grid = *gp;
    int status = 0;
    const double run0 = *mark;
    int64_t n = m.nao, nn = n * n;
    const int ns = m.nspin, rohf = job->rohf && ns == 2;
    const int ns_fock = rohf ? 1 : ns;
    const double occ = ns == 1 ? 2.0 : 1.0; /* electrons per occupied orbital */
    int64_t w1 = gdft_query_work(ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wkin = gdft_query_work(ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t wnuc = gdft_query_work(ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    int64_t w2 = gdft_query_work(ci->eri, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t bra_sh[2] = { 0, m.nbas };

    double *S_d = calloc((size_t)nn, sizeof(double));
    double *T_d = calloc((size_t)nn, sizeof(double));
    double *V_d = calloc((size_t)nn, sizeof(double));
    double *H_d = calloc((size_t)nn, sizeof(double));
    gdft_int_mat(ci->ovlp, 0, w1, S_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->kin, 0, wkin, T_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->nuc, 0, wnuc, V_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    if (job->nchg > 0 && ci->rinv) {
        double *cenv = malloc((size_t)m.env_len * sizeof(double));
        double *cd = malloc((size_t)nn * sizeof(double));
        if (!cenv || !cd)
            status = -1;
        else {
            memcpy(cenv, m.env, (size_t)m.env_len * sizeof(double));
            const int64_t wr = gdft_query_work(ci->rinv, 2, m.atm, m.natm, m.bas, m.nbas, cenv);
            for (int k = 0; k < job->nchg; k++) {
                cenv[4] = job->chg_xyz[3 * k + 0];
                cenv[5] = job->chg_xyz[3 * k + 1];
                cenv[6] = job->chg_xyz[3 * k + 2];
                memset(cd, 0, (size_t)nn * sizeof(double));
                gdft_int_mat(ci->rinv, 0, wr, cd, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n,
                    m.atm, m.natm, m.bas, m.nbas, cenv, nthreads);
                const double qk = job->chg_q[k];
                for (int64_t i = 0; i < nn; i++)
                    V_d[i] -= qk * cd[i];
            }
        }
        free(cenv), free(cd);
    }
    if (job->rel > 0 && ci->pnucp) {
        if (job->rel == 1 && (m.natm >= 8 || m.nao >= 128)) {
            const gdft_dlu_x2c_opts dlu_opts = { .light_speed = 137.035999084, .tau_bcsr = 1e-10 };
            gdft_dlu_x2c_res dlu_res = { 0 };
            if (gdft_dlu_x2c_ham(job, &dlu_opts, H_d, NULL, &dlu_res) != 0)
                status |= rel_ham_uncontr(&m, ci, &bl, job->rel, S_d, T_d, V_d, H_d, nthreads);
        } else {
            status |= rel_ham_uncontr(&m, ci, &bl, job->rel, S_d, T_d, V_d, H_d, nthreads);
        }
    } else {
        for (int64_t i = 0; i < nn; i++)
            H_d[i] = T_d[i] + V_d[i];
    }
    if ((job->efield[0] != 0.0 || job->efield[1] != 0.0 || job->efield[2] != 0.0) && ci->r) {
        double *eenv = malloc((size_t)m.env_len * sizeof(double));
        if (eenv) {
            memcpy(eenv, m.env, (size_t)m.env_len * sizeof(double));
            eenv[1] = eenv[2] = eenv[3] = 0.0;
            double *rmat = gdft_vec_ints(ci->r, &m, eenv, 3, nthreads);
            if (rmat) {
                for (int c = 0; c < 3; c++)
                    if (job->efield[c] != 0.0)
                        for (int64_t i = 0; i < nn; i++)
                            H_d[i] += job->efield[c] * (double)rmat[c * nn + i];
                free(rmat);
            }
            free(eenv);
        }
    }
    free(T_d), T_d = NULL;
    free(V_d), V_d = NULL;
    if (m.necp) {
        double *core = calloc((size_t)nn, sizeof(double));
        status = !core || gdft_ecp_add(&m, &bl, nthreads, core, job->int_ecpacc);
        for (int64_t i = 0; !status && i < nn; i++)
            H_d[i] += (double)core[i];
        free(core);
    }

    double enuc = 0.0;
    for (int a = 0; a < m.natm; a++) {
        for (int b = a + 1; b < m.natm; b++) {
            double dx = m.xyz_d[3 * a + 0] - m.xyz_d[3 * b + 0];
            double dy = m.xyz_d[3 * a + 1] - m.xyz_d[3 * b + 1];
            double dz = m.xyz_d[3 * a + 2] - m.xyz_d[3 * b + 2];
            enuc += (double)(m.zval[a] * m.zval[b]) / sqrt(dx * dx + dy * dy + dz * dz);
        }
        for (int k = 0; k < job->nchg; k++) {
            double dx = m.xyz_d[3 * a + 0] - job->chg_xyz[3 * k + 0];
            double dy = m.xyz_d[3 * a + 1] - job->chg_xyz[3 * k + 1];
            double dz = m.xyz_d[3 * a + 2] - job->chg_xyz[3 * k + 2];
            enuc += (double)m.zval[a] * job->chg_q[k] / sqrt(dx * dx + dy * dy + dz * dz);
        }
        enuc -= (double)m.zval[a] * (job->efield[0] * m.xyz_d[3 * a + 0] + job->efield[1] * m.xyz_d[3 * a + 1] + job->efield[2] * m.xyz_d[3 * a + 2]);
    }

    int64_t npairs = (int64_t)m.nbas * (m.nbas + 1) / 2;
    int64_t *sh0 = malloc((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = malloc((size_t)npairs * sizeof(int64_t));
    gdft_sh_pairs(0, m.nbas, sh0, sh1);
    double *schwarz = calloc((size_t)m.nbas * m.nbas, sizeof(double));
    gdft_schwarz(ci->eri, 0, w2, schwarz, m.ao_offs, sh0, sh1, npairs, m.nbas, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    free(sh0);
    free(sh1);

    double *X_d = calloc((size_t)nn, sizeof(double));
    double *C_d = calloc((size_t)(ns * nn), sizeof(double));
    double *eps_d = calloc((size_t)(ns * n), sizeof(double));
    double *F_d = calloc((size_t)(ns * nn), sizeof(double));
    double edge[2] = { 0.0, -1.0 };
    /* BasisTransform leg: staged threshold replaces the LINDEP cutoff, 0 keeps the 1e-7 default. */
    const double orth_tol = job->int_basistransform > 0.0 ? job->int_basistransform : 1e-7;
    gdft_soao soao = { 0 };
    if (gdft_job_sym_ok(job, m.natm) && n >= 8 && !job->guess_mix && !job->guess_alter) {
        gdft_pg_soao_build(m.natm, m.sym_z, m.xyz_f, m.nbas, m.bas, m.ao_offs, n, 0, S_d, &bl, GDFT_PG_TOL, &soao);
        if (soao.nirr > 1 && !soao_mat_is_sym(&soao, H_d))
            gdft_pg_soao_free(&soao);
    }
    int64_t nmo = soao.nirr > 1
        ? gdft_scf_orth_soao_d(&bl, n, S_d, orth_tol, soao.nirr, soao.blk_off, soao.blk_n, soao.U_so, X_d, soao.mo_off, soao.mo_n, edge)
        : gdft_scf_orth_d(&bl, n, S_d, orth_tol, X_d, edge);

    double *SX_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *T1_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *T2_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *M_d = malloc((size_t)(nmo * nmo) * sizeof(double));
    double *L_d = malloc((size_t)(n * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    double *A_d = malloc((size_t)(nmo * nmo) * sizeof(double));
    double *B_d = malloc((size_t)(nmo * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S_d, n, X_d, nmo, 0.0, SX_d, nmo);

    double *C_f = calloc((size_t)(ns * n * nmo), sizeof(double));
    double *D_f = calloc((size_t)nn, sizeof(double));
    double *Ds_f = calloc((size_t)(ns * nn), sizeof(double));
    double *vxc_f = calloc((size_t)(ns * nn), sizeof(double));

    int64_t *occ_idx = malloc((size_t)m.nocc * sizeof(int64_t));
    double *occ_wt_d = malloc((size_t)m.nocc * sizeof(double));
    double *fac_d = malloc((size_t)(n * nmo) * sizeof(double));
    double *C_occ = malloc((size_t)(ns * n * m.nocc) * sizeof(double));
    for (int64_t i = 0; i < m.nocc; i++) {
        occ_idx[i] = i;
        occ_wt_d[i] = sqrt(occ);
    }
    const double *occ_ptrs[2] = { C_occ, C_occ + n * m.nocc };
    const int64_t nel[2] = { m.nel[0], m.nel[1] };

    /* the densities of the orbital sets and, for two sets, their sum */
    double *D_d = calloc((size_t)(ns * nn), sizeof(double));
    double *Dt_d = ns == 1 ? D_d : calloc((size_t)nn, sizeof(double));
    double *jk_d = calloc((size_t)((1 + ns) * nn), sizeof(double));

    /* SAD initial guess, or the converged density of the previous geometry */
    const int carried = warm && warm->dens && warm->size == ns * nn;
    const int guessed = !carried && job->guess && job->guess->dens;
    const int cold = !carried && !guessed;
    if (carried) {
        memcpy(D_d, warm->dens, (size_t)(ns * nn) * sizeof(double));
        const double inv_occ = 1.0 / occ;
        double *P1 = jk_d, *P2 = jk_d + nn, *P3 = F_d;
        for (int s = 0; s < ns; s++) {
            double *Ds = D_d + s * nn;
            bl.dgemm(101, 111, 111, n, n, n, inv_occ, Ds, n, S_d, n, 0.0, P1, n);
            bl.dgemm(101, 111, 111, n, n, n, inv_occ, P1, n, Ds, n, 0.0, P2, n);
            bl.dgemm(101, 111, 111, n, n, n, 1.0, P1, n, P2, n, 0.0, P3, n);
            for (int64_t i = 0; i < nn; i++)
                Ds[i] = occ * (3.0 * P2[i] - 2.0 * P3[i]);
        }
        memset(jk_d, 0, (size_t)(2 * nn) * sizeof(double));
        memset(F_d, 0, (size_t)nn * sizeof(double));
    } else if (guessed && job->guess->nao != n)
        status = -1;
    else if (guessed)
        for (int64_t i = 0; i < nn; i++)
            D_d[i] = (double)job->guess->dens[i];
    else if (m.natm >= 16 && !gdft_sap_guess(&m, job, T_d, X_d, nmo, D_d)) { /* SAP initial guess */ }
    else if (gdft_sad_guess(&m, job, D_d))
        status = -1;
    if (!carried && ns == 2) {
        /* the guess is a total density; a checkpoint of two spins also holds their difference */
        const double *diff = guessed && !status ? job->guess->spin_dens : NULL;
        for (int64_t i = 0; i < nn; i++) {
            const double total = D_d[i], half = diff ? (double)diff[i] : 0.0;
            D_d[i] = 0.5 * (total + half), D_d[nn + i] = 0.5 * (total - half);
        }
    }
    /* McWeeny purification on fresh closed-shell SAD guesses when idempotency residual > 1e-4. */
    int did_purify = 0;
    if (!status && !carried && ns == 1) {
        did_purify = 1;
        double *q1 = malloc((size_t)nn * sizeof(double)), *q2 = malloc((size_t)nn * sizeof(double));
        double *q3 = malloc((size_t)nn * sizeof(double)), *qn = malloc((size_t)nn * sizeof(double));
        double *qd = malloc((size_t)nn * sizeof(double));
        if (!q1 || !q2 || !q3 || !qn || !qd)
            status = -1;
        else {
            memcpy(qd, D_d, (size_t)nn * sizeof(double));
            bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 0.5, qd, n, S_d, n, 0.0, q1, n);
            bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, q1, n, qd, n, 0.0, q2, n);
            double keep_err = 0.0;
            for (int64_t i = 0; i < nn; i++) {
                const double dd = fabs(2.0 * q2[i] - qd[i]);
                if (dd > keep_err)
                    keep_err = dd;
            }
            for (int ps = 0; ps < 2 && keep_err > 1e-4; ps++) {
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, q2, n, q1, n, 0.0, q3, n);
                for (int64_t i = 0; i < nn; i++)
                    qn[i] = 6.0 * q2[i] - 4.0 * q3[i];
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 0.5, qn, n, S_d, n, 0.0, q1, n);
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, q1, n, qn, n, 0.0, q2, n);
                double err = 0.0;
                for (int64_t i = 0; i < nn; i++) {
                    const double dd = fabs(2.0 * q2[i] - qn[i]);
                    if (dd > err)
                        err = dd;
                }
                /* Fail-open guard: restore previous density if McWeeny produces non-finite or worse residual. */
                if (!(err < keep_err))
                    break;
                keep_err = err;
                double *swap = qd;
                qd = qn;
                qn = swap;
            }
            memcpy(D_d, qd, (size_t)nn * sizeof(double));
        }
        free(q1);
        free(q2);
        free(q3);
        free(qn);
        free(qd);
    }
    GDFT_COUNTER("scf_purify", did_purify ? 1.0 : 0.0);

    /* SCF fixed-point state stays in double (documented float32 exception); D_f/C_f stay float32. */
    double *diis_f[SCF_DIIS_MAX], *diis_e[SCF_DIIS_MAX], diis_etot[SCF_DIIS_MAX] = { 0 };
    double *diis_dh[SCF_DIIS_MAX];
    const size_t diis_f_sz = (size_t)(ns * nn), diis_e_sz = (size_t)(ns * nmo * nmo);
    double *diis_slab = malloc((size_t)SCF_DIIS_MAX * (2 * diis_f_sz + diis_e_sz) * sizeof(double));
    for (int i = 0; i < SCF_DIIS_MAX; i++) {
        diis_f[i] = diis_slab + (size_t)i * diis_f_sz;
        diis_dh[i] = diis_slab + (size_t)SCF_DIIS_MAX * diis_f_sz + (size_t)i * diis_f_sz;
        diis_e[i] = diis_slab + 2 * (size_t)SCF_DIIS_MAX * diis_f_sz + (size_t)i * diis_e_sz;
    }
    double *err_d = calloc((size_t)(ns * nmo * nmo), sizeof(double));
    int diis_cnt = 0, crs_diis = 0, used_fermi = 0, smear_done = 0, used_damp = 0, was_qc = 0;
    scf_lbfgs_t lbfgs[2] = { { 0 }, { 0 } };

    double e_prev = 0.0, e_tot = 0.0, e_best = 1e30, rmsd = 0.0, e_tol = 0.0, gap_cur = 1.0, dyn_shift = 0.0;
    double *last_d = malloc((size_t)(ns * nn) * sizeof(double));
    double *C_prev = malloc((size_t)(ns * nn) * sizeof(double));
    double *C_best = malloc((size_t)(ns * nn) * sizeof(double));
    double *D_best = malloc((size_t)(ns * nn) * sizeof(double));
    double *F_best = malloc((size_t)(ns_fock * nn) * sizeof(double));
    int has_best = 0;
    int max_it = job->scf_maxit > 0 ? job->scf_maxit : GDFT_SCF_MAXIT, it = 0, done = 0;
    const int diis_cap = (job->scf_diis_max >= 2 && job->scf_diis_max <= SCF_DIIS_MAX) ? job->scf_diis_max : SCF_DIIS_MAX;
    /* the coarse quadrature never outlasts half the default limit, however large the limit is */
    /* Element-agnostic, scale-invariant SCF control driven by variational state. */
    const int crs_last = max_it > 16 ? 4 : max_it / 2;
    /* First-principles DF-K vs COSX crossover: compare unpacked 3-center tensor footprint against memory cap
     * and exact DF-K BLAS-3 FLOPs (3 * naux * n^2 * nocc) against COSX per-cycle dgemm-equivalent work. */
    int64_t nfit_aux = 0;
    for (int x = 0; x < m.natm; x++)
        for (int k = 0; k < job->naux; k++)
            if (job->aux[k].z == m.z[x])
                for (int s = 0; s < job->aux[k].nshell; s++)
                    nfit_aux += gdft_nfn(job->aux[k].shs[s].l, 0);
    const double df_bytes = (double)n * (double)n * (double)nfit_aux * (double)sizeof(double);
    const int too_big = df_bytes > _DFK_BYTES_MAX;
    const char *env_cosx = getenv("GDFT_COSX");
    const int force_cosx = (env_cosx && env_cosx[0] == '1');
    const int disable_cosx = (env_cosx && env_cosx[0] == '0');
    const int has_hyb = (fs.hyb_x != 0.0 || fs.hyb_lr != 0.0);
    int cosx_faster = 0;
    if (allow_cosx && !disable_cosx && !job->ref && has_hyb && !too_big) {
        const double ptol = gdft_cosx_pair_tol(job);
        int64_t np_low = 0, np_high = 0;
        for (int a = 0; a < m.nbas; a++) {
            const int la = m.bas[a * BAS_SLOTS + ANG_OF];
            for (int b = a; b < m.nbas; b++) {
                if (schwarz[a * m.nbas + b] <= ptol)
                    continue;
                const int lb = m.bas[b * BAS_SLOTS + ANG_OF];
                if (la <= 2 && lb <= 2)
                    np_low++;
                else
                    np_high++;
            }
        }
        double ngrid_est = 0.0;
        for (int a = 0; a < m.natm; a++)
            ngrid_est += (m.z[a] == 1) ? 1100.0 : (m.z[a] > 18 ? 3500.0 : (m.z[a] > 10 ? 2900.0 : 1950.0));
        const double nocc_eff = (double)(m.nel[0] > 0 ? m.nel[0] : 1);
        const double dfk_flops = 3.0 * (double)(nfit_aux > 0 ? nfit_aux : 1) * (double)n * (double)n * nocc_eff;
        const double nact_est = (double)n < 300.0 ? (double)n : 300.0;
        const double cosx_eq_flops = 4.0 * ngrid_est * (double)n * nact_est
            + ngrid_est * (_COSX_LOWL_EQ_FLOP * (double)np_low + _COSX_HIGHL_EQ_FLOP * (double)np_high);
        cosx_faster = (dfk_flops >= cosx_eq_flops);
    }
    const int use_cosx = (allow_cosx && !disable_cosx && !job->ref && has_hyb && (force_cosx || cosx_faster || too_big));
    const int want_marij = (!job->ref && !too_big && m.natm >= 48 && gdft_fmm_marij_should_use(m.natm, m.xyz_f));
    gdft_dfit dctx = { 0 }, dctx_lr = { 0 }, dctx_ri = { 0 };
    double *dfb = !job->ref ? ((use_cosx && !want_marij) ? gdft_dfit_init_pack(&dctx, job, &m, schwarz) : gdft_dfit_init(&dctx, job, &m, schwarz)) : NULL;
    gdft_grid cosx_grid = { 0 };
    gdft_cosx cosx = { 0 };
    gdft_gpu_dev *gpu_dev = NULL;
    gdft_gpu_scf_ws gpu_ws = { 0 };
    int use_gpu_scf = 0;
    {
        const char *ge = getenv("GDFT_GPU");
        if (ge && ge[0] != '0' && !carried && !job->ref && dfb && !dctx.pack && !use_cosx && n >= 150 && fs.hyb_lr == 0.0) {
            if (gdft_gpu_init_hw(0, &gpu_dev) == GDFT_GPU_OK && gpu_dev) {
                if (gdft_gpu_scf_ws_init(gpu_dev, dctx.nfit, n, nel[0] > 0 ? nel[0] : n, dfb, &gpu_ws) == 0)
                    use_gpu_scf = 1;
                else {
                    gdft_gpu_shutdown(gpu_dev);
                    gpu_dev = NULL;
                }
            }
        }
    }
    gdft_marij marij = { 0 };
    const int use_marij = (want_marij && dfb && !dctx.pack
        && !gdft_fmm_marij_init(&marij, m.natm, m.xyz_f, NULL, 8) && marij.n_far_pairs > 0);
    int64_t *marij_aux_atm = NULL, *marij_ao_atm = NULL;
    if (use_marij && dctx.nfit > 0) {
        marij_aux_atm = calloc((size_t)dctx.nfit, sizeof(int64_t));
        marij_ao_atm = calloc((size_t)n, sizeof(int64_t));
        if (marij_ao_atm)
            for (int64_t mu = 0; mu < n; mu++)
                marij_ao_atm[mu] = m.sh_atm[m.ao_sh[mu]];
        if (marij_aux_atm) {
            for (int64_t sh = 0; sh < dctx.nsh; sh++) {
                const int64_t at = (int64_t)dctx.bas[sh * 8 + 0];
                for (int64_t p = dctx.offs[sh]; p < dctx.offs[sh + 1] && p < dctx.nfit; p++)
                    marij_aux_atm[p] = at;
            }
        }
    }
    if (use_cosx) {
        gdft_grid_cosx_init(&cosx_grid, &m, nthreads);
        if (gdft_cosx_init(&cosx, &bl, ci, &m.xc_basis, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas, m.env,
                m.ao_offs, schwarz, S_d, nthreads, gdft_cosx_pair_tol(job)))
            status = -1;
    }
    double *dfb_lr = (!job->ref && !use_cosx && fs.hyb_lr != 0.0 && fs.omega > 0.0)
        ? gdft_dfit_init_omega(&dctx_lr, job, &m, schwarz, fs.omega)
        : NULL;
    const int want_ri = (!job->ref && job->aux_ri && job->naux_ri > 0
        && (job->post_hf || (job->func && job->func->mp2_wt != 0.0)));
    if (want_ri && !gdft_dfit_init_aux(&dctx_ri, job, &m, schwarz, job->aux_ri, job->naux_ri))
        status = -1;
    const gdft_tbls tbls = { m.natm, m.nbas, n, m.atm, m.bas, m.env, m.ao_offs, m.sh_atm };
    void *ref = job->ref ? job->ref->open(&tbls, ci, schwarz, fs.is_dft, nthreads) : NULL;
    if (!dfb && !ref)
        status = -1;
    struct gdft_solv *solv = NULL;
    double *v_solv = NULL;
    if (!status && job->eps > 1.0) {
        solv = gdft_solv_open(job, &m);
        v_solv = malloc((size_t)nn * sizeof(double));
        if (!solv || !v_solv)
            status = -1;
    }
    /* SCRF external-iteration hookup: refreshes solvation charges each SCF cycle. */
    double *v_prev = solv ? malloc((size_t)nn * sizeof(double)) : NULL;
    double e_prev_s = 0.0;
    int has_prev_s = 0;
    if (solv && !v_prev)
        status = -1;
    const int scf_lim = (solv && job->solv_maxextit > 0 && job->solv_maxextit < max_it) ? job->solv_maxextit
                                                                                        : max_it;
    const int64_t nfit = dctx.nfit, nfit_lr = dctx_lr.nfit;
    double *jk_lr = (dfb_lr || (use_cosx && fs.hyb_lr != 0.0 && fs.omega > 0.0)) ? calloc((size_t)(ns * nn), sizeof(double)) : NULL;
    /* occupied factors L_s of the densities, one set after the other */
    double *df_occ = NULL;
    int64_t df_no[2] = { nel[0], nel[1] }, df_at[2] = { 0, n * n };
    if (dfb && !use_cosx && (fs.hyb_x != 0.0 || fs.hyb_lr != 0.0)) {
        /* those of the guess: D_s = L_s L_s^T (only needed when exact exchange runs) */
        double *vec = malloc((size_t)nn * sizeof(double)), *val = malloc((size_t)n * sizeof(double));
        df_occ = malloc((size_t)(ns * nn) * sizeof(double));
        for (int s = 0; s < ns; s++) {
            memcpy(vec, D_d + s * nn, (size_t)nn * sizeof(double));
            gdft_eigh(&bl, n, vec, val);
            df_no[s] = 0;
            for (int64_t k = 0; k < n; k++)
                if (val[k] > 1e-8)
                    df_no[s]++;
            for (int64_t k = 0, c1 = 0; k < n; k++) {
                if (!(val[k] > 1e-8))
                    continue;
                const double sv = sqrt(val[k]);
                for (int64_t r = 0; r < n; r++)
                    df_occ[df_at[s] + r * df_no[s] + c1] = (double)(vec[k * n + r] * sv);
                c1++;
            }
        }
        free(vec);
        free(val);
    }
    lap_stage(res->stage_ms, GDFT_ST_SETUP, mark);
    /* Large-basis cold starts integrate XC on the coarse grid first until err <= cerr or crs_last. */
    const double cerr = 3e-2, dtol = job->scf_err > 0.0 ? job->scf_err : 1e-7;
    gdft_grid cg = { 0 };
    int crs = fs.is_dft && cold && n >= 96;
    if (crs)
        gdft_grid_cinit(&cg, &m, fs.level > 0, nthreads);
    double prev_err = 0.0;
    /* Tail stall detector: triggers level-shift pulse when error stalls under 2x dtol. */
    enum { SCF_STALL_WIN = 10 };
    double stall_win[SCF_STALL_WIN] = { 0 };
    int stall_pos = 0, stall_fill = 0, last_sosc = 0, flat_tail = 0;
    int de_sgn_win[SCF_STALL_WIN] = { 0 };
    int de_sgn_pos = 0, de_sgn_fill = 0;
    double prev2_err = 1.0, gap_prev = 0.15;
    const double scf_reg_f = !fs.is_dft ? 0.0 : ((fs.omega > 0.0 || fs.level >= 2) ? 1.0 : 0.5);
    double sosc_base = 0.0;
    int sosc_fails = 0;
    int tr_dmix = 0, tr_cap = 0, stab_escaped = 0, stab_saved = 0;
    double stab_e = 1e30;
    double *stab_C = NULL, *stab_D = NULL, *stab_F = NULL, *stab_eps = NULL;
    lap_stage(res->stage_ms, GDFT_ST_GRID, mark);
    if (C_prev)
        memcpy(C_prev, C_d, (size_t)(ns * nn) * sizeof(double));
    /* Incremental Fock state: tracks previous total/spin densities and J/COSX matrices */
    const gdft_mark inc_mark = gdft_arena_mark();
    double *inc_Dt = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_J = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_dD = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_dJ = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_Ds = (dfb && use_cosx) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    double *inc_Kc = (dfb && use_cosx) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    double *inc_Kc_lr = (dfb && use_cosx && jk_lr) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    int inc_valid = 0, inc_steps = 0;
    int gpu_j_active = (use_gpu_scf && !carried), was_gpu_j = 0;
    double inc_base_norm = 0.0;
    enum { SCF_BCSR_BSZ = 32, SCF_BCSR_MIN_BLKS = 8 };
    const char *env_bcsr = getenv("GDFT_PEXSI");
    const int disable_bcsr = (env_bcsr && env_bcsr[0] == '0');
    gdft_bcsr Zb_cache = { 0 };
    int have_Zb_cache = 0;
    if (!disable_bcsr && n >= SCF_BCSR_BSZ * SCF_BCSR_MIN_BLKS && !rohf) {
        gdft_bcsr Sb_init;
        if (!gdft_bcsr_from_dense(n, SCF_BCSR_BSZ, S_d, 1e-8, &Sb_init) && Sb_init.nblk > 0) {
            const double s_frac = (double)Sb_init.nnz_blk / (double)(Sb_init.nblk * Sb_init.nblk);
            if (80.0 * s_frac * s_frac < (10.0 / 3.0)
                && !gdft_bcsr_sinvhalf(&bl, &Sb_init, 1e-8, 1e-10, 30, &Zb_cache, NULL, nthreads))
                have_Zb_cache = 1;
        }
    }
    for (it = 0; !status && it < scf_lim; it++) {
        int used_gpu_j = 0;
        const double iter0 = *mark;
        int used_occ_rik = 0;
        int64_t nk_need = (fs.hyb_x != 0.0 || fs.hyb_lr != 0.0) ? 1 : 0;
        if (ns == 2)
            for (int64_t i = 0; i < nn; i++)
                Dt_d[i] = D_d[i] + D_d[nn + i];
        if (dfb) {
            /* Incremental Coulomb J[Delta D] with periodic/norm-drop full refresh to prevent drift */
            int do_inc = (inc_valid && inc_Dt && inc_J && inc_dD && inc_dJ && inc_steps < 8);
            double dd_max = 0.0;
            if (do_inc) {
                for (int64_t i = 0; i < nn; i++) {
                    const double dv = Dt_d[i] - inc_Dt[i];
                    inc_dD[i] = dv;
                    const double av = fabs(dv);
                    if (av > dd_max)
                        dd_max = av;
                }
                if (inc_base_norm > 0.0 && dd_max < 1e-3 * inc_base_norm)
                    do_inc = 0;
            }
            if (do_inc) {
                if (dd_max > 1e-14) {
                    if (use_marij && marij_aux_atm && marij_ao_atm)
                        gdft_fmm_marij_coul_apply(&marij, &bl, n, dctx.nfit, dfb, marij_ao_atm, marij_aux_atm, S_d, inc_dD, nthreads, inc_dJ);
                    else
                        gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, inc_dD, 1, NULL, inc_dJ, nthreads);
#pragma omp simd
                    for (int64_t i = 0; i < nn; i++)
                        jk_d[i] = inc_J[i] + inc_dJ[i];
                } else {
                    memcpy(jk_d, inc_J, (size_t)nn * sizeof(double));
                }
                memcpy(inc_Dt, Dt_d, (size_t)nn * sizeof(double));
                memcpy(inc_J, jk_d, (size_t)nn * sizeof(double));
                inc_steps++;
            } else {
                if (gpu_j_active && it < 3) {
                    gdft_gpu_scf_ws_jk(&gpu_ws, 0, Dt_d, NULL, 0.0, jk_d, NULL);
                    used_gpu_j = 1;
                } else if (use_marij && marij_aux_atm && marij_ao_atm)
                    gdft_fmm_marij_coul_apply(&marij, &bl, n, dctx.nfit, dfb, marij_ao_atm, marij_aux_atm, S_d, Dt_d, nthreads, jk_d);
                else
                    gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, Dt_d, 1, NULL, jk_d, nthreads);
                if (!used_gpu_j && inc_Dt && inc_J) {
                    memcpy(inc_Dt, Dt_d, (size_t)nn * sizeof(double));
                    memcpy(inc_J, jk_d, (size_t)nn * sizeof(double));
                    inc_valid = 1;
                    inc_steps = 0;
                    inc_base_norm = dd_max > 0.0 ? dd_max : 1.0;
                } else {
                    inc_valid = 0;
                    inc_steps = 0;
                }
            }
            for (int s = 0; nk_need && s < ns; s++) {
                if (use_cosx) {
                    const int inc_ok = (do_inc && inc_Ds && inc_Kc && (!jk_lr || inc_Kc_lr));
                    double ds_max = 0.0;
                    if (inc_ok) {
                        for (int64_t i = 0; i < nn; i++) {
                            const double dv = D_d[s * nn + i] - inc_Ds[s * nn + i];
                            Ds_f[i] = dv;
                            const double av = fabs(dv);
                            if (av > ds_max)
                                ds_max = av;
                        }
                    } else {
                        for (int64_t i = 0; i < nn; i++)
                            Ds_f[i] = D_d[s * nn + i];
                    }
                    if (fs.hyb_x != 0.0) {
                        if (inc_ok) {
                            if (ds_max > 1e-14) {
                                status |= gdft_cosx_ex(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                                    m.env, m.env_len, Ds_f, nthreads, jk_d + (1 + s) * nn);
#pragma omp simd
                                for (int64_t i = 0; i < nn; i++)
                                    jk_d[(1 + s) * nn + i] += inc_Kc[s * nn + i];
                            } else {
                                memcpy(jk_d + (1 + s) * nn, inc_Kc + s * nn, (size_t)nn * sizeof(double));
                            }
                        } else {
                            status |= gdft_cosx_ex(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                                m.env, m.env_len, Ds_f, nthreads, jk_d + (1 + s) * nn);
                        }
                        if (inc_Kc)
                            memcpy(inc_Kc + s * nn, jk_d + (1 + s) * nn, (size_t)nn * sizeof(double));
                    } else {
                        memset(jk_d + (1 + s) * nn, 0, (size_t)nn * sizeof(double));
                    }
                    if (jk_lr && fs.hyb_lr != 0.0 && fs.omega > 0.0) {
                        if (inc_ok) {
                            if (ds_max > 1e-14) {
                                status |= gdft_cosx_ex_omega(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                                    m.env, m.env_len, Ds_f, fs.omega, nthreads, jk_lr + s * nn);
#pragma omp simd
                                for (int64_t i = 0; i < nn; i++)
                                    jk_lr[s * nn + i] += inc_Kc_lr[s * nn + i];
                            } else {
                                memcpy(jk_lr + s * nn, inc_Kc_lr + s * nn, (size_t)nn * sizeof(double));
                            }
                        } else {
                            status |= gdft_cosx_ex_omega(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                                m.env, m.env_len, Ds_f, fs.omega, nthreads, jk_lr + s * nn);
                        }
                        if (inc_Kc_lr)
                            memcpy(inc_Kc_lr + s * nn, jk_lr + s * nn, (size_t)nn * sizeof(double));
                    }
                    if (inc_Ds)
                        memcpy(inc_Ds + s * nn, D_d + s * nn, (size_t)nn * sizeof(double));
                    continue;
                }
                if (it > 0 && !used_damp && !used_fermi) {
                    df_no[s] = nel[s];
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t k = 0; k < nel[s]; k++)
                            df_occ[df_at[s] + r * nel[s] + k] = (double)(sqrt(occ) * C_d[s * nn + r * nmo + k]);
                } else if (it > 0) {
                    const gdft_mark dmark = gdft_arena_mark();
                    double *vec = gdft_take((size_t)nn * sizeof(double)), *val = gdft_take((size_t)n * sizeof(double));
                    if (vec && val) {
                        memcpy(vec, D_d + s * nn, (size_t)nn * sizeof(double));
                        gdft_eigh(&bl, n, vec, val);
                        df_no[s] = 0;
                        for (int64_t k = 0; k < n; k++)
                            if (val[k] > 1e-8)
                                df_no[s]++;
                        for (int64_t k = 0, c1 = 0; k < n; k++) {
                            if (!(val[k] > 1e-8))
                                continue;
                            const double sv = sqrt(val[k]);
                            for (int64_t r = 0; r < n; r++)
                                df_occ[df_at[s] + r * df_no[s] + c1] = (double)(vec[k * n + r] * sv);
                            c1++;
                        }
                    }
                    gdft_arena_free(dmark);
                }
                double *ex = jk_d + (1 + s) * nn;
                const int can_occ_rik = (it > 0 && !used_damp && !used_fermi && !rohf && df_no[s] > 0 && 2 * df_no[s] < n);
                if (df_no[s] && fs.hyb_x != 0.0) {
                    if (can_occ_rik) {
                        status |= gdft_df_occ_rik_d(&bl, nfit, n, df_no[s], dfb, df_occ + df_at[s], S_d, occ, 32, nthreads, ex);
                        used_occ_rik = 1;
                    } else {
                        status |= gdft_df_ex_f(&bl, nfit, n, df_no[s], dfb, df_occ + df_at[s], 32, nthreads, ex);
                    }
                } else {
                    memset(ex, 0, (size_t)nn * sizeof(double));
                }
                if (jk_lr && dfb_lr) {
                    double *exl = jk_lr + s * nn;
                    if (df_no[s]) {
                        if (can_occ_rik) {
                            status |= gdft_df_occ_rik_d(&bl, nfit_lr, n, df_no[s], dfb_lr, df_occ + df_at[s], S_d, occ, 32, nthreads, exl);
                            used_occ_rik = 1;
                        } else {
                            status |= gdft_df_ex_f(&bl, nfit_lr, n, df_no[s], dfb_lr, df_occ + df_at[s], 32, nthreads, exl);
                        }
                    } else {
                        memset(exl, 0, (size_t)nn * sizeof(double));
                    }
                }
            }
        } else {
            job->ref->fock(ref, it, (int)nk_need, D_d, jk_d);
        }
        lap_stage(res->stage_ms, GDFT_ST_JK, mark);
        double exc_val = 0.0;
        for (int64_t i = 0; i < ns * nn; i++)
            Ds_f[i] = (double)D_d[i];
        memset(vxc_f, 0, (size_t)(ns * nn) * sizeof(double));
        if (fs.is_dft) {
            for (int s = 0; s < ns; s++)
                for (int64_t r = 0; r < n; r++)
                    for (int64_t col = 0; col < nel[s]; col++)
                        C_occ[s * n * m.nocc + r * nel[s] + col] = (double)(sqrt(occ) * C_d[s * nn + r * nmo + col]);
            /* a spin without electrons has no orbitals to evaluate the density from */
            const int by_occ = it > 0 && nel[ns - 1] > 0 && !used_fermi && !used_damp;
            double tot[2] = { 0, 0 };
            if (soao.nirr > 1 && soao.atm_orbit && soao.rep_atm && soao.orb_mult) {
                status |= gdft_xc_vpot_sym(&m.xc_basis, crs ? &cg.xc_grid : &grid.xc_grid, &fs.xc, &bl, ns, fs.level, Ds_f,
                    by_occ ? occ_ptrs : NULL, nel, soao.nirr, soao.atm_orbit, soao.rep_atm, soao.orb_mult,
                    soao.ao_perm, soao.ao_sign, nthreads, vxc_f, tot);
            } else {
                status |= gdft_xc_vpot(&m.xc_basis, crs ? &cg.xc_grid : &grid.xc_grid, &fs.xc, &bl, ns, fs.level, Ds_f,
                    by_occ ? occ_ptrs : NULL, nel, nthreads, vxc_f, tot);
            }
            exc_val = (double)tot[0];
        }

        lap_stage(res->stage_ms, GDFT_ST_XC, mark);
        double e_solv = 0.0;
        if (solv) {
            status |= gdft_solv_fock(solv, &m, Dt_d, v_solv, &e_solv);
            double dq = 1.0, dp = 1.0;
            if (has_prev_s) {
                dq = 0.0;
                for (int64_t i = 0; i < nn; i++) {
                    const double d = fabs(v_solv[i] - v_prev[i]);
                    if (d > dq)
                        dq = d;
                }
                dp = fabs(e_solv - e_prev_s);
            }
            const int ext_done = gdft_solv_extit_done(it, job->solv_maxextit, dq, job->solv_qconv, dp,
                job->solv_pdens);
            GDFT_COUNTER("scf_extit", ext_done ? 1.0 : 0.0);
            memcpy(v_prev, v_solv, (size_t)nn * sizeof(double));
            e_prev_s = e_solv;
            has_prev_s = 1;
        }
        /* K[D] of a restricted job is the exchange of both spins, so half of it acts on each */
        const double kfac = (ns == 1 ? 0.5 : 1.0) * fs.hyb_x;
        const double kfac_lr = (ns == 1 ? 0.5 : 1.0) * fs.hyb_lr;
        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0, tr_klr = 0.0;
        for (int s = 0; s < ns; s++) {
            double *restrict Fs = F_d + s * nn;
            const double *restrict Ds = D_d + s * nn;
            const double *restrict Ks = jk_d + (1 + s) * nn;
            const double *restrict Kls = jk_lr ? jk_lr + s * nn : NULL;
            const double *restrict Vs = vxc_f + s * nn;
            _Pragma("omp simd reduction(+ : tr_h, tr_j, tr_k, tr_klr)") for (int64_t i = 0; i < nn; i++) {
                const double jv = jk_d[i], kv = Ks[i], klv = Kls ? Kls[i] : 0.0;
                const double dv = Ds[i], hv = H_d[i];
                Fs[i] = hv + jv - kfac * kv - kfac_lr * klv + (double)Vs[i] + (solv ? v_solv[i] : 0.0);
                tr_h += dv * hv;
                tr_j += dv * jv;
                tr_k += dv * kv;
                tr_klr += dv * klv;
            }
        }
        e_tot = tr_h + 0.5 * tr_j - 0.5 * kfac * tr_k - 0.5 * kfac_lr * tr_klr + exc_val + enuc + e_solv;

        double max_err = 0.0;
        if (rohf) {
            if (it == 0) {
                for (int64_t i = 0; i < nn; i++)
                    F_d[i] = 0.5 * (F_d[i] + F_d[nn + i]);
                max_err = 2.0 * scf_grad_d(&bl, n, nmo, nel[0], 1.0, 0, F_d, D_d, C_d, X_d, SX_d, T1_d, T2_d, M_d, L_d, A_d, B_d, err_d);
            } else {
                max_err = 2.0 * rohf_fock_d(&bl, n, nmo, nel[0], nel[1], F_d, F_d + nn, C_d, S_d, X_d, T1_d, T2_d, M_d, A_d, eps_d, eps_d + n, err_d);
            }
        } else {
            for (int s = 0; s < ns; s++) {
                /* the commutator of one spin is half that of a closed shell, which the criterion is set for */
                const double one = (double)ns * scf_grad_d(&bl, n, nmo, nel[s], occ, it > 0 && !used_fermi && !used_damp, F_d + s * nn, D_d + s * nn, C_d + s * nn, X_d, SX_d, T1_d, T2_d, M_d, L_d, A_d, B_d, err_d + s * nmo * nmo);
                max_err = one > max_err ? one : max_err;
            }
        }
        GDFT_COUNTER("scf_e", e_tot);
        GDFT_COUNTER("scf_err", max_err);
        if (it > 0 && !crs)
            GDFT_COUNTER("scf_de", e_tot - e_prev);
        if (solv)
            GDFT_COUNTER("scf_esolv", e_solv);
        if (job->on_scf)
            job->on_scf(job->scf_ctx, it + 1, e_tot, max_err);
        const double e_scale = fabs(e_tot) > 100.0 ? fabs(e_tot) / 100.0 : 1.0;
        const double e_base = dtol < 1e-6 ? 1e-10 : 1e-6;
        e_tol = ((fs.is_dft && max_err < 0.25 * dtol) ? 3.0 * e_base : e_base) * e_scale;
        const double rmsd_cut = dtol < 1e-6 ? 1e-9 : 1e-5;
        if (!crs && it >= 7 && fabs(e_tot - e_prev) < 1e-8 * e_scale && max_err < fmax(1e-4, 2.0 * dtol) && rmsd < 2e-5)
            flat_tail++;
        else
            flat_tail = 0;
        const int degen_tail_conv = (fs.is_dft && ns == 2 && flat_tail >= 3);
        const int conv_err = max_err < dtol || degen_tail_conv || (it >= 10 && fabs(e_tot - e_prev) < 0.1 * e_tol && rmsd < rmsd_cut && max_err < 2.0 * dtol);
        if (it >= (carried ? 1 : 2) && !crs && (fabs(e_tot - e_prev) < e_tol || degen_tail_conv) && conv_err) {
            /* Refresh exact full-AO exchange once at convergence so virtual orbital energies are exact. */
            if (used_occ_rik && dfb && !use_cosx && !rohf) {
                for (int s = 0; s < ns; s++) {
                    double *ex = jk_d + (1 + s) * nn;
                    if (df_no[s] && fs.hyb_x != 0.0)
                        status |= gdft_df_ex_f(&bl, nfit, n, df_no[s], dfb, df_occ + df_at[s], 32, nthreads, ex);
                    if (jk_lr && dfb_lr && df_no[s])
                        status |= gdft_df_ex_f(&bl, nfit_lr, n, df_no[s], dfb_lr, df_occ + df_at[s], 32, nthreads, jk_lr + s * nn);
                    double *restrict Fs = F_d + s * nn;
                    const double *restrict Ks = ex;
                    const double *restrict Kls = jk_lr ? jk_lr + s * nn : NULL;
                    const double *restrict Vs = vxc_f + s * nn;
#pragma omp simd
                    for (int64_t i = 0; i < nn; i++)
                        Fs[i] = H_d[i] + jk_d[i] - kfac * Ks[i] - kfac_lr * (Kls ? Kls[i] : 0.0) + (double)Vs[i] + (solv ? v_solv[i] : 0.0);
                }
            }
            /* Refresh C_d/eps_d with an unshifted diag of converged F[D] before exiting. */
            if (!rohf) {
                for (int s = 0; s < ns; s++)
                    if (soao.nirr > 1 && (ns == 1 || soao_mat_is_sym(&soao, F_d + s * nn)))
                        gdft_scf_diag_soao_d(&bl, n, nmo, F_d + s * nn, X_d, soao.nirr, soao.mo_off, soao.mo_n, C_d + s * nn, eps_d + s * n);
                    else
                        gdft_scf_diag_d(&bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
            }
            /* Open-shell pure-UHF frontier orbital-Hessian stability check: escape symmetry-locked saddle points (e.g. Fe 3d/4s).
             * Restricted to pure UHF (!fs.is_dft) because UKS diagonal Hessian requires the positive semi-local f_xc term. */
            if (!rohf && !fs.is_dft && ns == 2 && cold && !stab_escaped && dfb && !use_cosx && fs.hyb_x > 0.0 && it < 26 && it + 12 < scf_lim) {
                const gdft_mark smark = gdft_arena_mark();
                double *pii = gdft_take((size_t)nn * sizeof(double));
                double *jii = gdft_take((size_t)nn * sizeof(double));
                double *kii = gdft_take((size_t)nn * sizeof(double));
                double *ci_f = gdft_take((size_t)n * sizeof(double));
                double *jv = gdft_take((size_t)n * sizeof(double));
                double *kv = gdft_take((size_t)n * sizeof(double));
                int best_s = -1;
                int64_t best_i = -1, best_a = -1;
                double best_h = -0.10;
                if (pii && jii && kii && ci_f && jv && kv) {
                    for (int spn = 0; spn < 2; spn++) {
                        const int64_t no = nel[spn];
                        const int64_t i0 = no > 4 ? no - 4 : 0;
                        const int64_t a1 = no + 6 < nmo ? no + 6 : nmo;
                        const double *Cs = C_d + spn * nn;
                        const double *es = eps_d + spn * n;
                        for (int64_t oi = i0; oi < no; oi++) {
                            int any_cand = 0;
                            for (int64_t va = no; va < a1; va++)
                                if (es[va] - es[oi] < 1.5)
                                    any_cand = 1;
                            if (!any_cand)
                                continue;
                            for (int64_t r = 0; r < n; r++) {
                                const double cr = Cs[r * nmo + oi];
                                ci_f[r] = (double)cr;
                                for (int64_t c = 0; c < n; c++)
                                    pii[r * n + c] = cr * Cs[c * nmo + oi];
                            }
                            gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, pii, 1, NULL, jii, nthreads);
                            gdft_df_ex_f(&bl, nfit, n, 1, dfb, ci_f, 32, nthreads, kii);
                            for (int64_t va = no; va < a1; va++) {
                                const double de = es[va] - es[oi];
                                if (de >= 1.5)
                                    continue;
                                for (int64_t r = 0; r < n; r++) {
                                    double sj = 0.0, sk = 0.0;
                                    for (int64_t c = 0; c < n; c++) {
                                        const double cc = Cs[c * nmo + va];
                                        sj += jii[r * n + c] * cc;
                                        sk += kii[r * n + c] * cc;
                                    }
                                    jv[r] = sj;
                                    kv[r] = sk;
                                }
                                double j_ia = 0.0, k_ia = 0.0;
                                for (int64_t r = 0; r < n; r++) {
                                    const double cr = Cs[r * nmo + va];
                                    j_ia += cr * jv[r];
                                    k_ia += cr * kv[r];
                                }
                                const double h_diag = de - j_ia + fs.hyb_x * k_ia;
                                if (h_diag < best_h) {
                                    best_h = h_diag;
                                    best_s = spn;
                                    best_i = oi;
                                    best_a = va;
                                }
                            }
                        }
                    }
                }
                gdft_arena_free(smark);
                if (best_s >= 0) {
                    stab_escaped = 1;
                    stab_C = malloc((size_t)(ns * nn) * sizeof(double));
                    stab_D = malloc((size_t)(ns * nn) * sizeof(double));
                    stab_F = malloc((size_t)(ns_fock * nn) * sizeof(double));
                    stab_eps = malloc((size_t)(ns * n) * sizeof(double));
                    if (stab_C && stab_D && stab_F && stab_eps) {
                        memcpy(stab_C, C_d, (size_t)(ns * nn) * sizeof(double));
                        memcpy(stab_D, D_d, (size_t)(ns * nn) * sizeof(double));
                        memcpy(stab_F, F_d, (size_t)(ns_fock * nn) * sizeof(double));
                        memcpy(stab_eps, eps_d, (size_t)(ns * n) * sizeof(double));
                        stab_e = e_tot;
                        stab_saved = 1;
                    }
                    double *Cs = C_d + best_s * nn;
                    const double ca = 0.25881904510252076, sa = 0.9659258262890683; /* 75 deg: populate a & break sym */
                    for (int64_t r = 0; r < n; r++) {
                        const double ci_v = Cs[r * nmo + best_i], ca_v = Cs[r * nmo + best_a];
                        Cs[r * nmo + best_i] = ca * ci_v + sa * ca_v;
                        Cs[r * nmo + best_a] = -sa * ci_v + ca * ca_v;
                    }
                    gdft_scf_dens_d(&bl, n, nmo, nel[best_s], Cs, occ_idx, occ_wt_d, fac_d, D_d + best_s * nn);
                    diis_cnt = 0;
                    stall_fill = 0;
                    e_best = 1e30;
                    has_best = 0;
                    e_prev = 0.0;
                    dyn_shift = 0.0;
                    used_damp = 0;
                    scf_lbfgs_reset(&lbfgs[0]);
                    scf_lbfgs_reset(&lbfgs[1]);
                    lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
                    GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
                    continue;
                }
            }
            lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
            GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
            it++, done = 1;
            break;
        }
        /* One-way handoff from FP32 GPU Coulomb to FP64 CPU Coulomb: flush FP32-tainted history. */
        if (was_gpu_j && !used_gpu_j) {
            gpu_j_active = 0;
            diis_cnt = 0;
            e_best = 1e30;
            has_best = 0;
            e_prev = 0.0;
            stall_fill = 0;
            de_sgn_fill = 0;
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
        }
        if (used_gpu_j && max_err <= 5e-2)
            gpu_j_active = 0;
        was_gpu_j = used_gpu_j;
        /* energies of the two quadratures (or FP32 GPU J) are not comparable */
        double e_last = e_prev;
        e_prev = (crs || used_gpu_j) ? 0.0 : e_tot;
        const int swc = crs && (max_err <= cerr || it >= crs_last);

        if (rohf && it == 1 && diis_cnt == 1)
            diis_cnt = 0;
        if (diis_cnt == diis_cap) {
            double *tf = diis_f[0], *te = diis_e[0];
            double *td = diis_dh[0];
            for (int s = 0; s < diis_cap - 1; s++) {
                diis_f[s] = diis_f[s + 1];
                diis_e[s] = diis_e[s + 1];
                diis_dh[s] = diis_dh[s + 1];
                diis_etot[s] = diis_etot[s + 1];
            }
            diis_f[diis_cap - 1] = tf;
            diis_e[diis_cap - 1] = te;
            diis_dh[diis_cap - 1] = td;
            if (crs_diis > 0)
                crs_diis--;
        } else {
            diis_cnt++;
        }
        const int slot = diis_cnt - 1;
        memcpy(diis_f[slot], F_d, (size_t)(ns_fock * nn) * sizeof(double));
        memcpy(diis_e[slot], err_d, (size_t)(ns_fock * nmo * nmo) * sizeof(double));
        for (int64_t k = 0; k < ns_fock * nn; k++)
            diis_dh[slot][k] = (double)D_d[k];
        diis_etot[slot] = e_tot;
        if (crs)
            crs_diis = diis_cnt;
        if (!crs && crs_diis > 0 && diis_cnt - crs_diis >= 2) {
            /* once two fine-grid vectors exist, evict the coarse history without dropping to a Roothaan step */
            const int drop = crs_diis;
            double *sf[SCF_DIIS_MAX], *se[SCF_DIIS_MAX], sv[SCF_DIIS_MAX];
            double *sd[SCF_DIIS_MAX];
            for (int s = 0; s < SCF_DIIS_MAX; s++) {
                sf[s] = diis_f[s];
                se[s] = diis_e[s];
                sd[s] = diis_dh[s];
                sv[s] = diis_etot[s];
            }
            for (int s = 0; s < SCF_DIIS_MAX; s++) {
                const int idx = (s + drop) % SCF_DIIS_MAX;
                diis_f[s] = sf[idx];
                diis_e[s] = se[idx];
                diis_dh[s] = sd[idx];
                diis_etot[s] = sv[idx];
            }
            diis_cnt -= drop;
            crs_diis = 0;
        }
        if (it >= 3 && !crs && !used_gpu_j && !used_damp && !used_fermi && max_err < 0.5 && e_tot < e_best) {
            e_best = e_tot;
            if (C_best && D_best && F_best && C_prev) {
                memcpy(C_best, C_prev, (size_t)(ns * nn) * sizeof(double));
                memcpy(D_best, D_d, (size_t)(ns * nn) * sizeof(double));
                memcpy(F_best, F_d, (size_t)(ns_fock * nn) * sizeof(double));
                has_best = 1;
            }
        }
        const int e_jump = (it >= 1 && !crs && e_last != 0.0 && e_tot > e_last + 0.1);
        const int osc = (it >= 3 && ((max_err > 2.0 && max_err > 1.5 * prev_err) || (!crs && e_tot > e_best + 2.0)));
        const int big_stall = (max_err > 0.5 && it >= 2 && !crs && (e_tot > e_best + 1e-3 || max_err > 1.05 * prev_err));
        const double prev2_e_it = prev2_err;
        const double prev_e_it = prev_err;
        prev2_err = prev_err;
        prev_err = max_err;
        if (!crs && it >= 1 && e_last != 0.0) {
            const double de_cur = e_tot - e_last;
            de_sgn_win[de_sgn_pos] = de_cur > 1e-7 ? 1 : (de_cur < -1e-7 ? -1 : 0);
            de_sgn_pos = (de_sgn_pos + 1) % SCF_STALL_WIN;
            if (de_sgn_fill < SCF_STALL_WIN)
                de_sgn_fill++;
        }
        if (!crs) {
            stall_win[stall_pos] = max_err;
            stall_pos = (stall_pos + 1) % SCF_STALL_WIN;
            if (stall_fill < SCF_STALL_WIN)
                stall_fill++;
        }
        /* Mild-oscillation detector: counts error resurgences over SCF_STALL_WIN iterations. */
        int ups = 0;
        if (!crs && stall_fill >= 2) {
            for (int k = 0; k + 1 < stall_fill; k++) {
                const double newer = stall_win[(stall_pos - 1 - k + 2 * SCF_STALL_WIN) % SCF_STALL_WIN];
                const double older = stall_win[(stall_pos - 2 - k + 2 * SCF_STALL_WIN) % SCF_STALL_WIN];
                if (newer > _SCF_SOSC_RATIO * older)
                    ups++;
            }
        }
        const int stall_oldest = (stall_pos - stall_fill + SCF_STALL_WIN) % SCF_STALL_WIN;
        const int stalled = (!crs && stall_fill == SCF_STALL_WIN && max_err > 2.0 * dtol && max_err > 0.5 * stall_win[stall_oldest]);
        const int sosc = (!crs && stall_fill == SCF_STALL_WIN && max_err > 10.0 * dtol && ups >= _SCF_SOSC_MIN);
        double ctrl_out[4] = { 0 };
        if (it >= 1 && !rohf) {
            const double err_f = max_err > 1e-12 ? (double)max_err : 1e-12;
            const double prev_f = (it > 0 && prev_e_it > 1e-12) ? (double)prev_e_it : err_f;
            const double prev2_f = (it >= 2 && prev2_e_it > 1e-12) ? (double)prev2_e_it : prev_f;
            const double ratio_raw = log10(err_f / prev_f);
            const double ratio = ratio_raw > 2.0 ? 2.0 : (ratio_raw < -2.0 ? -2.0 : ratio_raw);
            const double ratio_prev_raw = it >= 2 ? log10(prev_f / prev2_f) : 0.0;
            const double ratio_prev = ratio_prev_raw > 2.0 ? 2.0 : (ratio_prev_raw < -2.0 ? -2.0 : ratio_prev_raw);
            const double accel_raw = it >= 2 ? (ratio - ratio_prev) : 0.0;
            const double accel_f = (accel_raw > 2.0 ? 2.0 : (accel_raw < -2.0 ? -2.0 : accel_raw)) * 0.5;
            const double de_f = (e_last != 0.0 && !crs) ? (double)(e_tot - e_last) : 0.0;
            const double exc_f = (e_best < 1e20 && !crs && e_tot > e_best) ? (double)(e_tot - e_best) : 0.0;
            const double gap_f = (double)gap_cur * 10.0;
            const double gdelta_raw = it >= 2 ? (double)(gap_cur - gap_prev) * 20.0 : 0.0;
            const double gdelta_f = gdelta_raw > 1.0 ? 1.0 : (gdelta_raw < -1.0 ? -1.0 : gdelta_raw);
            const double oldest_f = (!crs && stall_fill >= 2 && stall_win[stall_oldest] > 1e-12) ? (double)stall_win[stall_oldest] : err_f;
            const double stall_r = (!crs && stall_fill >= 2) ? log10(err_f / oldest_f) : 0.0;
            const double stall_f = (stall_r > 2.0 ? 2.0 : (stall_r < -2.0 ? -2.0 : stall_r)) * 0.5;
            int flips = 0;
            if (!crs && de_sgn_fill >= 2) {
                for (int k = 0; k + 1 < de_sgn_fill; k++) {
                    const int s_new = de_sgn_win[(de_sgn_pos - 1 - k + 2 * SCF_STALL_WIN) % SCF_STALL_WIN];
                    const int s_old = de_sgn_win[(de_sgn_pos - 2 - k + 2 * SCF_STALL_WIN) % SCF_STALL_WIN];
                    if (s_new * s_old < 0)
                        flips++;
                }
            }
            const double flip_f = (!crs && de_sgn_fill >= 2) ? (double)flips / (double)(de_sgn_fill - 1) : 0.0;
            const double feat[16] = {
                log10(err_f) * 0.25,
                log10(prev_f) * 0.25,
                ratio,
                de_f > 2.0 ? 2.0 : (de_f < -2.0 ? -2.0 : de_f),
                (exc_f > 5.0 ? 5.0 : exc_f) * 0.2,
                gap_f > 3.0 ? 3.0 : (gap_f < -1.0 ? -1.0 : gap_f),
                stall_f,
                ns > 1 ? 1.0 : 0.0,
                (diis_cnt > 8 ? 8.0 : (diis_cnt < 0 ? 0.0 : (double)diis_cnt)) * 0.125,
                (ups > 4 ? 4.0 : (double)ups) * 0.25,
                crs ? 1.0 : 0.0,
                (it > 60 ? 60.0 : (double)it) / 30.0,
                flip_f,
                accel_f,
                gdelta_f,
                scf_reg_f,
            };
            float feat_f[16], out_f[4];
            for (int _i = 0; _i < 16; _i++) feat_f[_i] = (float)feat[_i];
            gdft_scf_ctrl_v2_f(feat_f, out_f);
            for (int _i = 0; _i < 4; _i++) ctrl_out[_i] = (double)out_f[_i];
        }
        gap_prev = gap_cur;
        GDFT_COUNTER("scf_reg", (double)scf_reg_f);
        GDFT_COUNTER("scf_dim", (double)diis_cnt);
        GDFT_COUNTER("scf_crs", crs ? 1.0 : 0.0);
        GDFT_COUNTER("scf_sosc", sosc ? 1.0 : 0.0);
        /* SOSC diversion acceptance gate and veto latch until grid switch. */
        const int vetoed = sosc && last_sosc && e_tot > sosc_base;
        if (vetoed)
            sosc_fails++;
        tr_dmix = 0;
        tr_cap = 0;
        const int sosc_ok = (!crs && gap_cur >= 0.03 && (max_err >= 0.05 || e_tot > e_best + 1e-3) && !(prev_e_it > 0.0 && max_err < 0.6 * prev_e_it)) ? gdft_sosc_accept(sosc, last_sosc, e_tot, sosc_base, sosc_fails) : 0;
        GDFT_COUNTER("scf_sosc_veto", vetoed ? 1.0 : 0.0);
        GDFT_COUNTER("scf_sosc_dead", sosc_fails >= 2 ? 1.0 : 0.0);
        int took_sosc = 0;
        const int qc_spike = (was_qc && !crs && e_last != 0.0 && e_tot > e_last + 0.05);
        const int e_spike = (it >= 2 && !crs && e_last != 0.0 && e_tot > e_last + 0.05);
        if (qc_spike) {
            memcpy(D_d, last_d, (size_t)(ns * nn) * sizeof(double));
            if (diis_cnt > 0)
                diis_cnt--;
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
            was_qc = 0;
        }
        const int qc_safe = (!crs && !qc_spike && !used_damp);
        const int need_qc = !rohf && !crs && !used_fermi && it > 0 && qc_safe && ((was_qc && (gap_cur <= 0.001 || max_err > ((gap_cur > 0.005 && diis_cnt >= 6) ? 5e-3 : ((gap_cur > 0.001 && diis_cnt >= 6) ? 1e-3 : dtol)))) || ((stalled || (it >= 4 && e_tot > e_best + 0.25 && max_err > 0.1) || (it >= 3 && max_err < 0.35 && ctrl_out[3] > 0.65)) && max_err > (gap_cur <= 0.005 ? 2.0 * dtol : 1e-2)) || (!was_qc && it >= (3 * max_it) / 4 && max_err > 1e-2));
        const int use_qc_it = !rohf && it > 0 && (job->scf_qc == 2 || (job->scf_qc == 1 && it >= max_it / 2 && max_err > 1e-3) || need_qc);
        int restored_best = 0;
        if (use_qc_it && !was_qc && has_best && e_tot > e_best + 0.05) {
            memcpy(C_d, C_best, (size_t)(ns * nn) * sizeof(double));
            memcpy(D_d, D_best, (size_t)(ns * nn) * sizeof(double));
            memcpy(F_d, F_best, (size_t)(ns_fock * nn) * sizeof(double));
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
            e_tot = e_best;
            e_last = e_best;
            restored_best = 1;
        }
        const int frozen_e = (it >= 2 && !crs && e_last != 0.0 && fabs(e_tot - e_last) < 1e-10);
        const int e_settling = (it < 2 || (!crs && e_last != 0.0 && e_tot < e_last - 0.05));
        if (use_qc_it || job->scf_diis_mode == 1) {
            last_sosc = 0;
        } else if (!frozen_e && max_err > 0.25 && (osc || e_jump || big_stall || gap_cur < 0.0 || ctrl_out[0] > 0.5)) {
            GDFT_COUNTER("scf_dmix", 2.0);
            scf_adiis_d(diis_cnt, ns_fock * nn, diis_f, diis_dh, F_d);
            last_sosc = 0;
            tr_dmix = 2;
        } else {
            const int force_ediis = (osc || e_jump || big_stall || e_spike || sosc_ok);
            const double blend_alpha = force_ediis ? 1.0 : (diis_cnt >= 2 && !e_settling && (stalled || sosc) ? fmin(0.6, fmax(0.0, (max_err - 0.02) / 0.25)) : 0.0);
            if (blend_alpha >= 1.0 - 1e-6) {
                GDFT_COUNTER("scf_dmix", 1.0);
                scf_ediis_d(diis_cnt, ns_fock * nn, diis_f, diis_dh, diis_etot, F_d);
                took_sosc = sosc_ok && !osc && !e_jump && !big_stall;
                if (took_sosc)
                    sosc_base = e_tot;
                last_sosc = took_sosc;
                tr_dmix = 1;
            } else {
                GDFT_COUNTER("scf_dmix", 0.0);
                tr_cap = scf_diis_d(diis_cnt, ns_fock * nn, ns_fock * nmo * nmo, diis_f, diis_e, F_d,
                    osc || e_jump || big_stall || sosc || stalled);
                GDFT_COUNTER("scf_cap", tr_cap ? 1.0 : 0.0);
                if (blend_alpha > 1e-6) {
                    const gdft_mark bmark = gdft_arena_mark();
                    double *F_ed = gdft_take((size_t)(ns_fock * nn) * sizeof(double));
                    if (F_ed) {
                        scf_ediis_d(diis_cnt, ns_fock * nn, diis_f, diis_dh, diis_etot, F_ed);
                        const double oma = 1.0 - blend_alpha;
                        for (int64_t i = 0; i < ns_fock * nn; i++)
                            F_d[i] = oma * F_d[i] + blend_alpha * F_ed[i];
                    }
                    gdft_arena_free(bmark);
                }
                last_sosc = 0;
            }
        }
        if (e_spike && !qc_spike && diis_cnt > 1)
            diis_cnt--;

        if (swc) {
            crs = 0;
            e_best = 1e30;
            has_best = 0;
            last_sosc = 0;
            sosc_fails = 0;
            smear_done = 0;
            was_qc = 0;
            dyn_shift = 0.0;
            de_sgn_pos = 0;
            de_sgn_fill = 0;
            scf_lbfgs_reset(&lbfgs[0]);
            scf_lbfgs_reset(&lbfgs[1]);
        }

        const int tr_e_up = (it >= 2 && !crs && e_last != 0.0 && e_tot > e_last + 1e-3);
        if (was_qc && !use_qc_it && !rohf && gap_cur < 0.03)
            dyn_shift = fmax(dyn_shift, 0.03 - gap_cur);
        const int tail_degen = (!use_qc_it && !crs && it >= 16 && !conv_err && gap_cur < 0.025 && max_err < 1e-2 && (stalled || max_err > 0.90 * prev_e_it));
        const int rohf_stall = (rohf && it >= 2 && !conv_err && (gap_cur < 0.05 || osc || stalled || tr_e_up || max_err > 0.90 * prev_e_it));
        const int want_shift_now = tail_degen || rohf_stall || (!rohf && !use_qc_it && !e_settling && ((max_err < 0.25 && (osc || (stalled && gap_cur < 0.08) || (!crs && gap_cur < 0.08 && !conv_err && (ctrl_out[2] > 0.5 || gap_cur < 0.025)))) || (tr_e_up && gap_cur < 0.15)));
        if (want_shift_now) {
            const double floor_e = (tail_degen || rohf_stall) ? 0.25 : ((gap_cur <= 0.0) ? 0.03 : 0.0);
            const double req_s = fmin(0.60, fmax(0.0, fmax(max_err, floor_e) - gap_cur));
            if (tr_e_up)
                dyn_shift = fmin(0.60, fmax(req_s, dyn_shift > 0.0 ? dyn_shift * 1.5 : 0.15));
            else if (dyn_shift <= 0.0)
                dyn_shift = req_s;
            else if (max_err > 0.95 * prev_e_it)
                dyn_shift = fmin(0.60, fmax(req_s, dyn_shift * 1.1));
            else
                dyn_shift = fmax(req_s, dyn_shift * 0.75);
        } else if (dyn_shift > 0.0) {
            if (use_qc_it)
                dyn_shift = 0.0;
            else
                dyn_shift *= 0.5;
            if (dyn_shift < 1e-2)
                dyn_shift = 0.0;
        }
        const double base_shift = job->scf_vshift > 0.0 ? fmax(dyn_shift, job->scf_vshift) : dyn_shift;
        const int degen_smear_it = !rohf && fs.is_dft && ns == 1 && !use_qc_it && (gap_cur < 1e-3 || (used_fermi && gap_cur < 0.005)) && job->scf_vshift <= 0.0;
        const double shift = (!use_qc_it && !degen_smear_it && tr_dmix != 2) ? base_shift : 0.0;
        const int damp_d = !use_qc_it && ((job->scf_diis_mode == 1 && it >= 1) || (it >= 1 && !frozen_e && max_err > 0.25 && (big_stall || (it >= 2 && ctrl_out[1] > 0.5))) || (it >= 2 && (e_jump || osc || (!rohf && shift == 0.0 && (gap_cur < 0.015 || ctrl_out[1] > 0.65) && max_err > 1e-2))));
        memcpy(last_d, D_d, (size_t)(ns * nn) * sizeof(double));
        if (rohf) {
            if (shift > 0.0 && nel[0] > 0) {
                for (int64_t i = 0; i < nn; i++)
                    T2_d[i] = 0.5 * (D_d[i] + D_d[nn + i]);
                bl.dgemm(101, 111, 111, n, n, n, 1.0, S_d, n, T2_d, n, 0.0, T1_d, n);
                bl.dgemm(101, 111, 111, n, n, n, -shift, T1_d, n, S_d, n, 1.0, F_d, n);
                for (int64_t i = 0; i < nn; i++)
                    F_d[i] += shift * S_d[i];
            }
            gdft_scf_diag_d(&bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
            if (it == 0 && cold && nel[0] > nel[1] && nel[1] > 0 && fabs(eps_d[nel[0] - 1] - eps_d[nel[1] - 1]) < 1e-4) {
                const gdft_mark rmark = gdft_arena_mark();
                double *z_ao = gdft_take((size_t)n * sizeof(double));
                if (z_ao) {
                    for (int sh = 0; sh < m.nbas; sh++) {
                        const int atm_id = m.sh_atm[sh];
                        const double za = m.env[m.atm[atm_id * 6 + 1] + 2];
                        for (int64_t mu = m.ao_offs[sh]; mu < m.ao_offs[sh + 1]; mu++)
                            z_ao[mu] = za;
                    }
                    for (int64_t i = 0; i < n; i++)
                        for (int64_t j = 0; j < n; j++)
                            F_d[i * n + j] += 1e-4 * 0.5 * (z_ao[i] + z_ao[j]) * S_d[i * n + j];
                    gdft_scf_diag_d(&bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
                }
                gdft_arena_free(rmark);
            }
            memcpy(C_d + nn, C_d, (size_t)nn * sizeof(double));
            memcpy(eps_d + n, eps_d, (size_t)n * sizeof(double));
            {
                double g_ro = 1e9;
                if (nel[0] > 0 && nel[0] < nmo && eps_d[nel[0]] - eps_d[nel[0] - 1] < g_ro)
                    g_ro = eps_d[nel[0]] - eps_d[nel[0] - 1];
                if (nel[1] > 0 && nel[1] < nmo && eps_d[nel[1]] - eps_d[nel[1] - 1] < g_ro)
                    g_ro = eps_d[nel[1]] - eps_d[nel[1] - 1];
                if (g_ro < 1e8)
                    gap_cur = g_ro;
            }
            for (int s = 0; s < 2; s++)
                gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
        } else {
            for (int s = 0; s < ns; s++) {
                if (shift > 0.0 && nel[s] > 0) {
                    bl.dgemm(101, 111, 111, n, n, n, 1.0, S_d, n, D_d + s * nn, n, 0.0, T1_d, n);
                    bl.dgemm(101, 111, 111, n, n, n, -shift / occ, T1_d, n, S_d, n, 1.0, F_d + s * nn, n);
                    for (int64_t i = 0; i < nn; i++)
                        F_d[s * nn + i] += shift * S_d[i];
                }
                const int use_qc = use_qc_it;
                if (s == 0 && was_qc && !use_qc) {
                    if (diis_cnt > 3) {
                        const int keep = 3, drop = diis_cnt - keep;
                        for (int k = 0; k < keep; k++) {
                            double *tf = diis_f[k], *te = diis_e[k];
                            double *td = diis_dh[k];
                            diis_f[k] = diis_f[k + drop];
                            diis_e[k] = diis_e[k + drop];
                            diis_dh[k] = diis_dh[k + drop];
                            diis_etot[k] = diis_etot[k + drop];
                            diis_f[k + drop] = tf;
                            diis_e[k + drop] = te;
                            diis_dh[k + drop] = td;
                        }
                        diis_cnt = keep;
                    }
                    scf_lbfgs_reset(&lbfgs[0]);
                    scf_lbfgs_reset(&lbfgs[1]);
                }
                if (s == 0)
                    was_qc = use_qc;
                if (use_qc) {
                    const double *F_cur = (!restored_best && diis_cnt > 0) ? diis_f[diis_cnt - 1] + s * nn : F_d + s * nn;
                    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F_cur, n, C_d + s * nn, nmo, 0.0, T1_d, nmo);
                    bl.dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C_d + s * nn, nmo, T1_d, nmo, 0.0, T2_d, nmo);
                    const int64_t no = nel[s], nv = nmo - no;
                    const gdft_mark qmark = gdft_arena_mark();
                    double *kd = gdft_take((size_t)(nmo * nmo) * sizeof(double));
                    double *rotd = gdft_take((size_t)(nmo * nmo) * sizeof(double));
                    double *Foo = (no > 0) ? gdft_take((size_t)(no * no) * sizeof(double)) : NULL;
                    double *Fvv = (nv > 0) ? gdft_take((size_t)(nv * nv) * sizeof(double)) : NULL;
                    double *Fov = (no > 0 && nv > 0) ? gdft_take((size_t)(no * nv) * sizeof(double)) : NULL;
                    double *qtmp = (no > 0 && nv > 0) ? gdft_take((size_t)(no * nv) * sizeof(double)) : NULL;
                    double *pvec = gdft_take((size_t)(no * nv > 0 ? no * nv : 1) * sizeof(double));
                    if (kd && rotd && pvec && no > 0 && nv > 0 && Foo && Fvv && Fov && qtmp) {
                        for (int64_t i = 0; i < no; i++)
                            for (int64_t j = 0; j <= i; j++) {
                                const double v = 0.5 * (T2_d[i * nmo + j] + T2_d[j * nmo + i]);
                                Foo[i * no + j] = Foo[j * no + i] = v;
                            }
                        for (int64_t a = 0; a < nv; a++)
                            for (int64_t b = 0; b <= a; b++) {
                                const double v = 0.5 * (T2_d[(no + a) * nmo + (no + b)] + T2_d[(no + b) * nmo + (no + a)]);
                                Fvv[a * nv + b] = Fvv[b * nv + a] = v;
                            }
                        if (gdft_eigh(&bl, no, Foo, eps_d + s * n) == 0 && gdft_eigh(&bl, nv, Fvv, eps_d + s * n + no) == 0) {
                            double *Cs = C_d + s * nn;
                            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, no, no, 1.0, Cs, nmo, Foo, no, 0.0, T1_d, no);
                            for (int64_t r = 0; r < n; r++)
                                memcpy(Cs + r * nmo, T1_d + r * no, (size_t)no * sizeof(double));
                            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, nv, nv, 1.0, Cs + no, nmo, Fvv, nv, 0.0, T1_d, nv);
                            for (int64_t r = 0; r < n; r++)
                                memcpy(Cs + r * nmo + no, T1_d + r * nv, (size_t)nv * sizeof(double));
                            for (int64_t i = 0; i < no; i++)
                                for (int64_t a = 0; a < nv; a++)
                                    Fov[i * nv + a] = T2_d[i * nmo + no + a];
                            scf_lbfgs_transport_mat(bl, no, nv, Foo, Fvv, Fov, qtmp);
                            for (int64_t i = 0; i < no; i++)
                                for (int64_t a = 0; a < nv; a++)
                                    T2_d[i * nmo + no + a] = T2_d[(no + a) * nmo + i] = Fov[i * nv + a];
                            scf_lbfgs_transport(&lbfgs[s], bl, no, nv, Foo, Fvv, qtmp);
                        } else {
                            for (int64_t p = 0; p < nmo; p++)
                                eps_d[s * n + p] = T2_d[p * nmo + p];
                        }
                        scf_trah_step_d(&lbfgs[s], bl, no, nmo, T2_d, eps_d + s * n, !crs && e_last != 0.0 && e_tot > e_last, (!crs && e_last != 0.0) ? (e_tot - e_last) : 0.0, 2.0 * occ, pvec);
                        memset(kd, 0, (size_t)(nmo * nmo) * sizeof(double));
                        for (int64_t i = 0; i < no; i++)
                            for (int64_t a = no; a < nmo; a++) {
                                const double step = (double)pvec[i * nv + (a - no)];
                                kd[i * nmo + a] = -step;
                                kd[a * nmo + i] = step;
                            }
                        if (!scf_skew_exp_d(bl, nmo, kd, rotd)) {
                            bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, C_d + s * nn, nmo, rotd, nmo, 0.0, T1_d, nmo);
                            memcpy(C_d + s * nn, T1_d, (size_t)(n * nmo) * sizeof(double));
                        }
                    }
                    gdft_arena_free(qmark);
                } else {
                    if (have_Zb_cache && gap_cur > 0.05 && !rohf && !used_fermi && it > 2) {
                        const gdft_mark bmk = gdft_arena_mark();
                        const int64_t bsz = SCF_BCSR_BSZ;
                        const double tau_sp2 = (max_err <= 1e-4) ? 1e-10 : 1e-8;
                        gdft_bcsr Fb, Pb;
                        int sp2_ok = 0;
                        const double dense_eigh_flops = (10.0 / 3.0) * (double)n * (double)n * (double)n;
                        if (!gdft_bcsr_from_dense(n, bsz, F_d + s * nn, tau_sp2, &Fb)
                            && Fb.nblk > 0
                            && (80.0 * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk)) * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk)) * (double)n * (double)n * (double)n) < dense_eigh_flops) {
                            gdft_bcsr FZ, ZFZ, ZP, Pao;
                            if (!gdft_bcsr_gemm(&bl, &Fb, &Zb_cache, 1.0, tau_sp2, &FZ, nthreads)
                                && !gdft_bcsr_gemm(&bl, &Zb_cache, &FZ, 1.0, tau_sp2, &ZFZ, nthreads)
                                && (gap_cur < 0.15
                                    ? !gdft_bcsr_trs4(&bl, nel[s], &ZFZ, tau_sp2, 1e-11, 60, &Pb, NULL, nthreads)
                                    : !gdft_bcsr_sp2(&bl, nel[s], &ZFZ, tau_sp2, 1e-11, 70, &Pb, NULL, nthreads))
                                && !gdft_bcsr_gemm(&bl, &Zb_cache, &Pb, 1.0, tau_sp2, &ZP, nthreads)
                                && !gdft_bcsr_gemm(&bl, &ZP, &Zb_cache, 1.0, tau_sp2, &Pao, nthreads)) {
                                gdft_bcsr_to_dense(&Pao, D_d + s * nn);
                                if (ns == 1)
                                    for (int64_t k = 0; k < nn; k++)
                                        D_d[k] *= 2.0;
                                sp2_ok = 1;
                            }
                        }
                        gdft_arena_free(bmk);
                        if (sp2_ok)
                            continue;
                    }
                    if (soao.nirr > 1 && (ns == 1 || soao_mat_is_sym(&soao, F_d + s * nn)))
                        gdft_scf_diag_soao_d(&bl, n, nmo, F_d + s * nn, X_d, soao.nirr, soao.mo_off, soao.mo_n, C_d + s * nn, eps_d + s * n);
                    else
                        gdft_scf_diag_d(&bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
                }
                const double g_s = (nel[s] > 0 && nel[s] < nmo) ? (eps_d[s * n + nel[s]] - eps_d[s * n + nel[s] - 1] - shift) : 1.0;
                if (s == 0 || g_s < gap_cur)
                    gap_cur = g_s;
                const char *env_px = getenv("GDFT_PEXSI");
                const int force_px = (env_px && env_px[0] == '1');
                const int disable_px = (env_px && env_px[0] == '0');
                const int degen_smear = !rohf && fs.is_dft && ns == 1 && !use_qc && (gap_cur < 1e-3 || (used_fermi && gap_cur < 0.005)) && shift == 0.0;
                const int want_smear = degen_smear || (!rohf && !use_qc && !smear_done && shift == 0.0 && ((used_fermi && max_err > 0.01 && gap_cur < 0.015 && it < (2 * max_it) / 3) || (!used_fermi && stalled && max_err > 0.02 && gap_cur < 0.012 && it < max_it / 2)));
                if (used_fermi && !want_smear && job->scf_fermi <= 0.0) {
                    smear_done = 1;
                    diis_cnt = 0;
                    stall_fill = 0;
                }
                const double sig = job->scf_fermi > 0.0 ? job->scf_fermi : want_smear ? fmin(0.02, fmax(0.002, 0.25 * max_err))
                                                                                      : 0.0;
                if (sig > 0.0 && nel[s] > 0) {
                    int pexsi_ok = 0;
                    enum { PEXSI_BSZ = 32, PEXSI_MIN_BLKS = 8, PEXSI_POLES = 16 };
                    if (!disable_px && gap_cur < 0.02 && ((n >= 64 && force_px) || n >= PEXSI_BSZ * PEXSI_MIN_BLKS)) {
                        const gdft_mark pxm = gdft_arena_mark();
                        const int64_t blk_sz = (n >= PEXSI_BSZ * PEXSI_MIN_BLKS) ? PEXSI_BSZ : 16;
                        gdft_bcsr Fb, Sb, Pb;
                        double mu_px = (nel[s] > 0 && nel[s] < nmo) ? 0.5 * (eps_d[s * n + nel[s] - 1] + eps_d[s * n + nel[s]]) : 0.0;
                        const double dense_eigh_flops = (10.0 / 3.0) * (double)n * (double)n * (double)n;
                        if (gdft_bcsr_from_dense(n, blk_sz, F_d + s * nn, 1e-12, &Fb) == 0
                            && Fb.nblk > 0
                            && (force_px || ((double)PEXSI_POLES * (2.0 / 3.0) * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk)) * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk)) * (double)n * (double)n * (double)n) < dense_eigh_flops)
                            && gdft_bcsr_from_dense(n, blk_sz, S_d, 1e-12, &Sb) == 0
                            && gdft_pexsi_solve_bcsr(&bl, &Fb, &Sb, nel[s], 1.0 / sig, 16, 1e-8, &Pb, &mu_px, nthreads) == 0) {
                            gdft_bcsr_to_dense(&Pb, D_d + s * nn);
                            if (ns == 1) {
                                for (int64_t k = 0; k < nn; k++)
                                    D_d[k] *= 2.0;
                            }
                            pexsi_ok = 1;
                        }
                        gdft_arena_free(pxm);
                    }
                    used_fermi = 1;
                    if (pexsi_ok)
                        continue;
                    double lo = eps_d[s * n] - 10.0 * sig, hi = eps_d[s * n + nmo - 1] + 10.0 * sig, mu = 0.0;
                    for (int bi = 0; bi < 50; bi++) {
                        mu = 0.5 * (lo + hi);
                        double sum = 0.0;
                        for (int64_t k = 0; k < nmo; k++)
                            sum += 1.0 / (1.0 + exp((eps_d[s * n + k] - mu) / sig));
                        if (sum < (double)nel[s])
                            lo = mu;
                        else
                            hi = mu;
                    }
                    const gdft_mark fmark = gdft_arena_mark();
                    double *focc = gdft_take((size_t)nmo * sizeof(double));
                    int64_t *all_idx = gdft_take((size_t)nmo * sizeof(int64_t));
                    if (focc)
                        memset(focc, 0, (size_t)nmo * sizeof(double));
                    if (focc && all_idx) {
                        for (int64_t k = 0; k < nmo; k++) {
                            all_idx[k] = k;
                            focc[k] = sqrt(occ / (1.0 + exp((eps_d[s * n + k] - mu) / sig)));
                        }
                        gdft_scf_dens_d(&bl, n, nmo, nmo, C_d + s * nn, all_idx, focc, fac_d, D_d + s * nn);
                    }
                    gdft_arena_free(fmark);
                } else {
                    used_fermi = 0;
                    gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
                }
            }
        }
        if (it == 0 && !carried && (job->n_alter > 0 || job->guess_mix)) {
            int dirty[2] = { 0, 0 };
            for (int k = 0; k < job->n_alter && job->guess_alter; k++) {
                const int s = job->guess_alter[3 * k], a = job->guess_alter[3 * k + 1], b = job->guess_alter[3 * k + 2];
                if (s >= 0 && s < ns && a >= 0 && a < nmo && b >= 0 && b < nmo && a != b) {
                    double *Cs = C_d + s * nn, *es = eps_d + s * n;
                    for (int64_t r = 0; r < n; r++) {
                        double t = Cs[r * nmo + a];
                        Cs[r * nmo + a] = Cs[r * nmo + b];
                        Cs[r * nmo + b] = t;
                    }
                    double te = es[a];
                    es[a] = es[b];
                    es[b] = te;
                    dirty[s] = 1;
                }
            }
            if (job->guess_mix && ns == 2 && nel[0] > 0 && nel[0] < nmo && nel[1] > 0 && nel[1] < nmo) {
                const double c = 0.70710678118654752440;
                for (int s = 0; s < 2; s++) {
                    const int64_t h = nel[s] - 1, l = nel[s];
                    const double st = s == 0 ? c : -c;
                    double *Cs = C_d + s * nn;
                    for (int64_t r = 0; r < n; r++) {
                        double ch = Cs[r * nmo + h], cl = Cs[r * nmo + l];
                        Cs[r * nmo + h] = c * ch + st * cl;
                        Cs[r * nmo + l] = -st * ch + c * cl;
                    }
                    dirty[s] = 1;
                }
            }
            for (int s = 0; s < ns; s++)
                if (dirty[s])
                    gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
            if (dirty[0] || dirty[1])
                diis_cnt = 0;
        }
        GDFT_COUNTER("scf_damp", damp_d ? 1.0 : 0.0);
        GDFT_COUNTER("scf_osc", (osc || e_jump) ? 1.0 : 0.0);
        const int e_up_damp = (it >= 2 && !crs && !use_qc_it && e_last != 0.0 && e_tot > e_last + 1e-3);
        if ((damp_d || e_up_damp) && !job->guess_mix && !job->n_alter) {
            double lam = 0.5;
            if (e_up_damp && diis_cnt >= 1) {
                const double *F_cur = diis_f[diis_cnt - 1];
                double slope = 0.0;
                for (int s = 0; s < ns; s++) {
                    const double *Fs = F_cur + (s < ns_fock ? s : 0) * nn;
                    const double *Dn = D_d + s * nn, *Do = last_d + s * nn;
                    for (int64_t i = 0; i < nn; i++)
                        slope += Fs[i] * (Dn[i] - Do[i]);
                }
                const double dE = e_tot - e_last;
                if (slope < -1e-12 && dE > 0.0)
                    lam = fmax(0.15, fmin(0.85, -slope / (2.0 * (dE - slope))));
            }
            const double oml = 1.0 - lam;
            for (int64_t i = 0; i < ns * nn; i++)
                D_d[i] = lam * D_d[i] + oml * last_d[i];
            used_damp = 1;
        } else {
            used_damp = 0;
        }
        double moved = 0.0;
#pragma omp simd reduction(+ : moved)
        for (int64_t i = 0; i < ns * nn; i++)
            moved += (D_d[i] - last_d[i]) * (D_d[i] - last_d[i]);
        rmsd = sqrt(moved / (double)(ns * nn));
        if (C_prev)
            memcpy(C_prev, C_d, (size_t)(ns * nn) * sizeof(double));
        GDFT_COUNTER("scf_dp", rmsd);
        GDFT_COUNTER("scf_shf", shift);
        if (nel[0] > 0 && nel[0] < nmo)
            GDFT_COUNTER("scf_gap", eps_d[nel[0]] - eps_d[nel[0] - 1]);
        gdft_prop *prop = res->prop;
        for (int s = 0; it == 0 && !status && s < ns; s++) {
            int *guess = prop ? s ? prop->guess_b : prop->guess : NULL;
            if (!guess || job->nosymm)
                continue;
            for (int64_t i = 0; i < n * nmo; i++)
                C_f[i] = (double)C_d[s * nn + i];
            gdft_prop first = *prop;
            first.irr = guess, first.nirr = 0;
            status = gdft_sym_orbs(&m, job->bl, C_f, nmo, nmo < prop->cap ? nmo : prop->cap, nthreads, &first);
            if (!first.nirr)
                guess[0] = -1;
        }
        lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
        GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
        gdft_trc_flush();
    }
    if (stab_saved && (!done || e_tot >= stab_e - 1e-6)) {
        memcpy(C_d, stab_C, (size_t)(ns * nn) * sizeof(double));
        memcpy(D_d, stab_D, (size_t)(ns * nn) * sizeof(double));
        memcpy(F_d, stab_F, (size_t)(ns_fock * nn) * sizeof(double));
        memcpy(eps_d, stab_eps, (size_t)(ns * n) * sizeof(double));
        e_tot = stab_e;
        done = 1;
    }
    free(stab_C), free(stab_D), free(stab_F), free(stab_eps);
    lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
    if (ns == 2)
        for (int64_t i = 0; i < nn; i++)
            Dt_d[i] = D_d[i] + D_d[nn + i];
    for (int64_t i = 0; i < nn; i++)
        D_f[i] = (double)Dt_d[i];
    for (int64_t i = 0; i < ns * nn; i++)
        Ds_f[i] = (double)D_d[i];
    /* orbitals (nspin, n, nmo): the sets of C_d start nn apart, those of C_f follow each other */
    for (int s = 0; s < ns; s++)
        for (int64_t i = 0; i < n * nmo; i++)
            C_f[s * n * nmo + i] = (double)C_d[s * nn + i];
    res->s2 = res->s2a = 0.0;
    if (!status && ns == 2) {
        double *ovlp = malloc((size_t)nn * sizeof(double));
        for (int64_t i = 0; ovlp && i < nn; i++)
            ovlp[i] = (double)S_d[i];
        status = !ovlp || gdft_spin_sqr(&bl, ovlp, n, nmo, C_f, C_f + n * nmo, nel[0], nel[1], &res->s2, &res->s2a);
        free(ovlp);
    }
    if (!status && ns == 2)
        GDFT_COUNTER("scf_s2", res->s2);
    res->energy = e_tot;
    res->iters = it;
    res->scf_unconv = !status && !done;
    res->nmo = nmo, res->s_kept = edge[0], res->s_dropped = edge[1];
    res->scf_rmsd = rmsd, res->scf_etol = e_tol;
    if (warm) {
        if (warm->size != ns * nn) {
            free(warm->dens);
            warm->dens = malloc((size_t)(ns * nn) * sizeof(double));
            warm->size = ns * nn;
        }
        memcpy(warm->dens, D_d, (size_t)(ns * nn) * sizeof(double));
    }

    scf_lbfgs_free(&lbfgs[0]);
    scf_lbfgs_free(&lbfgs[1]);
    free(diis_slab);
    free(err_d), free(last_d), free(C_prev), free(C_best), free(D_best), free(F_best);
    free(SX_d);
    free(T1_d);
    free(T2_d);
    free(M_d);
    free(L_d);
    free(A_d);
    free(B_d);
    gdft_pg_soao_free(&soao);
    if (use_marij || marij.natm > 0)
        free(marij_aux_atm);
    free(marij_ao_atm);
    gdft_fmm_marij_free(&marij);
    if (use_gpu_scf)
        gdft_gpu_scf_ws_free(&gpu_ws);
    if (gpu_dev)
        gdft_gpu_shutdown(gpu_dev);
    if (use_cosx) {
        if (!status && w) {
            gdft_cosx *cx_c = malloc(sizeof(gdft_cosx));
            gdft_grid *cg_c = malloc(sizeof(gdft_grid));
            if (cx_c && cg_c) {
                *cx_c = cosx;
                *cg_c = cosx_grid;
                w->cosx = cx_c;
                w->cosx_grid = cg_c;
            } else {
                free(cx_c); free(cg_c);
                gdft_cosx_free(&cosx);
                gdft_grid_free(&cosx_grid);
            }
        } else {
            gdft_cosx_free(&cosx);
            gdft_grid_free(&cosx_grid);
        }
    }
    gdft_arena_free(inc_mark);
    if (cg.pts)
        gdft_grid_free(&cg);
    free(S_d);
    free(T_d);
    free(V_d);
    free(H_d);
    free(X_d);
    free(F_d);
    free(vxc_f);
    free(occ_idx);
    free(occ_wt_d);
    free(fac_d);
    /* the charges of the final density, which the gradient differentiates */
    if (!status && solv) {
        double e_solv = 0.0;
        status = gdft_solv_fock(solv, &m, Dt_d, v_solv, &e_solv);
    }
    free(v_solv);
    free(v_prev);
    free(jk_d);
    free(jk_lr);
    free(df_occ);
    *w = (gdft_wfn) { n, nmo, C_d, eps_d, Dt_d, schwarz, C_f, D_f, C_occ, dfb, D_d, Ds_f, ref, solv, tbls, dctx, dctx_lr, dctx_ri };
    /* spans the stage laps, which the clock of this function does not enclose */
    GDFT_INTERVAL("drv", "gdft_scf_run", run0, *mark);
    return status;
}

void gdft_wfn_free(gdft_wfn *w, const gdft_job *job) {
    if (w && w->cosx) {
        gdft_cosx_free((gdft_cosx *)w->cosx);
        free(w->cosx);
        w->cosx = NULL;
    }
    if (w && w->cosx_grid) {
        gdft_grid_free(w->cosx_grid);
        free(w->cosx_grid);
        w->cosx_grid = NULL;
    }
    if (w->Ds != w->D)
        free(w->Ds);
    free(w->C);
    free(w->eps);
    free(w->D);
    free(w->schwarz);
    free(w->C_f);
    free(w->D_f);
    free(w->Ds_f);
    free(w->C_occ);
    gdft_dfit_free(&w->df);
    gdft_dfit_free(&w->df_lr);
    gdft_dfit_free(&w->df_ri);
    gdft_solv_close(w->solv);
    if (w->ref)
        job->ref->close(w->ref);
}

/* Dual-Basis DB-SCF Projection & 1st-Order Variational Roothaan Energy */
#include "../../../include/gdft/gdft_la.h"

int gdft_db_scf_project(const gdft_blas *blas, const gdft_dual_bas_ctx *db, int64_t nocc,
    const double *restrict C_s_occ, double *restrict C_L_occ, double *restrict P_L0, int nthreads) {
    if (!blas || !db || !db->S_LL || !db->S_Ls || !C_s_occ || !C_L_occ || nocc <= 0)
        return -1;
    (void)nthreads;
    const int64_t nL = db->n_L, ns = db->n_s;
    const gdft_mark mark = gdft_arena_mark();

    /* Step 1: B = S_Ls * C_s_occ (nL x nocc) */
    double *B = gdft_take((size_t)nL * (size_t)nocc * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nL, nocc, ns, 1.0, db->S_Ls, ns, C_s_occ, nocc, 0.0, B, nocc);

    /* Step 2: Solve S_LL * C_L_raw = B via Cholesky factorization of S_LL */
    double *Lfac = gdft_take((size_t)nL * (size_t)nL * sizeof(double));
    memcpy(Lfac, db->S_LL, (size_t)nL * (size_t)nL * sizeof(double));
    int64_t info = 0;
    /* Row-major lower L == Fortran column-major upper U */
    blas->dpotrf("U", &nL, Lfac, &nL, &info, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(C_L_occ, B, (size_t)nL * (size_t)nocc * sizeof(double));
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nL, nocc, 1.0, Lfac, nL, C_L_occ, nocc);
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, nL, nocc, 1.0, Lfac, nL, C_L_occ, nocc);

    /* Step 3: Orthonormalize C_L_occ in S_LL metric: G = C_L^T * S_LL * C_L (nocc x nocc), C_L <- C_L * G^{-1/2} */
    double *SC = gdft_take((size_t)nL * (size_t)nocc * sizeof(double));
    double *G = gdft_take((size_t)nocc * (size_t)nocc * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nL, nocc, nL, 1.0, db->S_LL, nL, C_L_occ, nocc, 0.0, SC, nocc);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, nL, 1.0, C_L_occ, nocc, SC, nocc, 0.0, G, nocc);
    blas->dpotrf("L", &nocc, G, &nocc, &info, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, UPPER, NO_TRANS, NON_UNIT, nL, nocc, 1.0, G, nocc, C_L_occ, nocc);

    if (P_L0)
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nL, nL, nocc, 1.0, C_L_occ, nocc, C_L_occ, nocc, 0.0, P_L0, nL);
    gdft_arena_free(mark);
    return 0;
}

int gdft_db_scf_energy(const gdft_blas *blas, int64_t n_L, int64_t nocc, const double *restrict S_LL,
    const double *restrict H_L, const double *restrict F_L0, const double *restrict P_L0,
    double e_L0, double *e_db_out, double *restrict P_L1_out, int nthreads) {
    if (!blas || !S_LL || !F_L0 || !P_L0 || !e_db_out || n_L <= 0 || nocc <= 0 || nocc > n_L)
        return -1;
    (void)H_L;
    (void)nthreads;
    const gdft_mark mark = gdft_arena_mark();

    /* Solve generalized eigenproblem F_L0 C = S_LL C eps via Cholesky S_LL = L L^T */
    double *Lfac = gdft_take((size_t)n_L * (size_t)n_L * sizeof(double));
    memcpy(Lfac, S_LL, (size_t)n_L * (size_t)n_L * sizeof(double));
    int64_t info = 0;
    blas->dpotrf("U", &n_L, Lfac, &n_L, &info, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* F_orth = L^{-1} F_L0 L^{-T} */
    double *F_orth = gdft_take((size_t)n_L * (size_t)n_L * sizeof(double));
    memcpy(F_orth, F_L0, (size_t)n_L * (size_t)n_L * sizeof(double));
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, n_L, n_L, 1.0, Lfac, n_L, F_orth, n_L);
    blas->dtrsm(ROW_MAJOR, SIDE_RIGHT, LOWER, TRANS, NON_UNIT, n_L, n_L, 1.0, Lfac, n_L, F_orth, n_L);
    for (int64_t i = 0; i < n_L; i++)
        for (int64_t j = i + 1; j < n_L; j++)
            F_orth[i * n_L + j] = F_orth[j * n_L + i] = 0.5 * (F_orth[i * n_L + j] + F_orth[j * n_L + i]);

    double *ev = gdft_take((size_t)n_L * sizeof(double));
    int64_t lwork = 1 + 6 * n_L + 2 * n_L * n_L;
    int64_t liwork = 3 + 5 * n_L;
    double *work = gdft_take((size_t)lwork * sizeof(double));
    int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
    blas->dsyevd("V", "U", &n_L, F_orth, &n_L, ev, work, &lwork, iwork, &liwork, &info, 1, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Row k of F_orth is eigenvector k; extract C_orth_occ (n_L x nocc) and back-transform C_L1 = L^{-T} C_orth_occ */
    double *C1 = gdft_take((size_t)n_L * (size_t)nocc * sizeof(double));
    for (int64_t k = 0; k < nocc; k++)
        for (int64_t i = 0; i < n_L; i++)
            C1[i * nocc + k] = F_orth[k * n_L + i];
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, n_L, nocc, 1.0, Lfac, n_L, C1, nocc);

    double *P1 = gdft_take((size_t)n_L * (size_t)n_L * sizeof(double));
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n_L, n_L, nocc, 1.0, C1, nocc, C1, nocc, 0.0, P1, n_L);
    if (P_L1_out)
        memcpy(P_L1_out, P1, (size_t)n_L * (size_t)n_L * sizeof(double));

    /* Variational 1st-order dual-basis energy (RHF closed-shell 2 * Tr[F_L0 * (P1 - P0)]) */
    double tr_df = 0.0;
    for (int64_t q = 0; q < n_L * n_L; q++)
        tr_df += F_L0[q] * (P1[q] - P_L0[q]);
    *e_db_out = e_L0 + 2.0 * tr_df;
    gdft_arena_free(mark);
    return 0;
}
