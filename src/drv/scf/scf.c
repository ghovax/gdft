/* Unified RHF/UHF/ROHF and RKS/UKS SCF driver: SAD guess, DF/COSX Fock, incremental CDIIS+EDIIS. */
#include "gdft/gdft_sym.h"
#include "../../../include/gdft/gdft_pg.h"
#include "gdft_linalg.h"
#include "gdft_x2c.h"
#include "priv.h"

/* Guest-Saunders effective Fock matrix in MO basis, transformed back to AO F_a, with Lowdin commutator error. */
static double rohf_fock_d(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t na, int64_t nb, double *Fa,
    const double *Fb, const double *C, const double *S, const double *X, double *T1, double *T2,
    double *M, double *A, double *eps_a, double *eps_b, double *err) {
    GDFT_SPAN_FN("drv");
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, Fa, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, T1, nmo, 0.0, T2, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, Fb, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C, nmo, T1, nmo, 0.0, M, nmo);
    double max_err = 0.0;
    for (int64_t p = 0; p < nmo; p++) {
        eps_a[p] = T2[p * nmo + p];
        eps_b[p] = M[p * nmo + p];
        err[p * nmo + p] = 0.0;
        T2[p * nmo + p] = 0.5 * (T2[p * nmo + p] + M[p * nmo + p]);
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
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S, n, C, nmo, 0.0, T1, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, T1, nmo, T2, nmo, 0.0, M, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, M, nmo, T1, nmo, 0.0, Fa, n);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, X, nmo, T1, nmo, 0.0, A, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, nmo, 1.0, A, nmo, err, nmo, 0.0, M, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nmo, nmo, 1.0, M, nmo, A, nmo, 0.0, err, nmo);
    return max_err;
}

/* Pulay commutator E = X^T (F D S - S D F) X in double precision. */
static double scf_grad_d(const gdft_blas *bl, int64_t n, int64_t nmo, int64_t nocc, double occ, int use_occ,
    const double *F, const double *D, const double *C, const double *X, const double *SX,
    double *T1, double *T2, double *M, double *A, double *B, double *err) {
    GDFT_SPAN_FN("drv");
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
    for (int64_t i = 0; i < nmo; i++) {
        err[i * nmo + i] = 0.0;
        for (int64_t j = 0; j < i; j++) {
            const double v = M[i * nmo + j] - M[j * nmo + i];
            err[i * nmo + j] = v;
            err[j * nmo + i] = -v;
            const double av = fabs(v);
            if (av > max_err)
                max_err = av;
        }
    }
    return max_err;
}

static double x2c_gto_norm(int l, double a) {
    static const double pi_34 = 0.75112554446494248286;
    double df = 1.0;
    for (int k = 2 * l + 1; k > 1; k -= 2)
        df *= (double)k;
    return sqrt(pow(2.0, 2 * l + 3) * pow(a, l + 1.5) / (df * pi_34 * pi_34));
}

static int rel_ham_uncontr(const gdft_mol *m, const gdft_cint *ci, const gdft_blas *bl, int rel,
    const double *S_c, const double *T_c, const double *V_c, double *H_c, int nthreads) {
    int max_u = 0;
    for (int s = 0; s < m->nbas; s++)
        max_u += m->bas[s * 8 + 2];
    if (max_u <= 0)
        return -1;
    const gdft_mark rmark = gdft_arena_mark();
    int *ubas = gdft_take((size_t)(max_u * 8) * sizeof(int));
    int64_t *uoffs = gdft_take((size_t)(max_u + 1) * sizeof(int64_t));
    double *uenv = gdft_take((size_t)(m->env_len + max_u) * sizeof(double));
    int *prim_map = gdft_take((size_t)max_u * sizeof(int));
    if (!ubas || !uoffs || !uenv || !prim_map) {
        gdft_arena_free(rmark);
        return -1;
    }
    memcpy(uenv, m->env, (size_t)m->env_len * sizeof(double));
    int env_p = m->env_len, n_u = 0;
    int64_t nu = 0;
    uoffs[0] = 0;
    for (int s = 0; s < m->nbas; s++) {
        const int *bs = m->bas + s * 8;
        const int atm = bs[0], ang = bs[1], nprim = bs[2], pexp = bs[5];
        const int nf = 2 * ang + 1;
        for (int p = 0; p < nprim; p++) {
            const double alp = m->env[pexp + p];
            int dup = -1;
            for (int q = 0; q < n_u; q++) {
                if (ubas[q * 8 + 0] == atm && ubas[q * 8 + 1] == ang
                    && fabs(uenv[ubas[q * 8 + 5]] - alp) <= 1e-12 * (1.0 + alp)) {
                    dup = q;
                    break;
                }
            }
            if (dup >= 0)
                continue;
            ubas[n_u * 8 + 0] = atm;
            ubas[n_u * 8 + 1] = ang;
            ubas[n_u * 8 + 2] = 1;
            ubas[n_u * 8 + 3] = 1;
            ubas[n_u * 8 + 4] = 0;
            ubas[n_u * 8 + 5] = pexp + p;
            ubas[n_u * 8 + 6] = env_p;
            ubas[n_u * 8 + 7] = 0;
            uenv[env_p++] = x2c_gto_norm(ang, alp);
            nu += nf;
            uoffs[++n_u] = nu;
        }
    }
    const int64_t n = m->nao;
    double *C_u = gdft_take_zeros((size_t)(nu * n) * sizeof(double));
    double *S_u = gdft_take_zeros((size_t)(nu * nu) * sizeof(double));
    double *T_u = gdft_take_zeros((size_t)(nu * nu) * sizeof(double));
    double *V_u = gdft_take_zeros((size_t)(nu * nu) * sizeof(double));
    double *W_u = gdft_take_zeros((size_t)(nu * nu) * sizeof(double));
    double *H_u = gdft_take_zeros((size_t)(nu * nu) * sizeof(double));
    double *tmp = gdft_take((size_t)(nu * n) * sizeof(double));
    if (!C_u || !S_u || !T_u || !V_u || !W_u || !H_u || !tmp) {
        gdft_arena_free(rmark);
        return -1;
    }
    for (int s = 0; s < m->nbas; s++) {
        const int *bs = m->bas + s * 8;
        const int atm = bs[0], ang = bs[1], nprim = bs[2], nctr = bs[3], pexp = bs[5], pcf = bs[6];
        const int nf = 2 * ang + 1;
        const int64_t c0 = m->ao_offs[s];
        for (int p = 0; p < nprim; p++) {
            const double alp = m->env[pexp + p];
            int qm = -1;
            for (int q = 0; q < n_u; q++) {
                if (ubas[q * 8 + 0] == atm && ubas[q * 8 + 1] == ang
                    && fabs(uenv[ubas[q * 8 + 5]] - alp) <= 1e-12 * (1.0 + alp)) {
                    qm = q;
                    break;
                }
            }
            if (qm < 0)
                continue;
            const double nrm = uenv[ubas[qm * 8 + 6]];
            const int64_t u0 = uoffs[qm];
            for (int c = 0; c < nctr; c++) {
                const double ratio = m->env[pcf + c * nprim + p] / nrm;
                for (int f = 0; f < nf; f++)
                    C_u[(u0 + f) * n + (c0 + c * nf + f)] += ratio;
            }
        }
    }
    const int64_t rng[2] = { 0, n_u };
    const int64_t w1 = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, ubas, n_u, uenv);
    const int64_t wk = gdft_query_work(ci->kin, 2, m->atm, m->natm, ubas, n_u, uenv);
    const int64_t wn = gdft_query_work(ci->nuc, 2, m->atm, m->natm, ubas, n_u, uenv);
    const int64_t wp = gdft_query_work(ci->pnucp, 2, m->atm, m->natm, ubas, n_u, uenv);
    gdft_int_mat(ci->ovlp, 0, w1, S_u, uoffs, rng, rng, 1, 1, nu, nu, m->atm, m->natm, ubas, n_u, uenv, nthreads);
    gdft_int_mat(ci->kin, 0, wk, T_u, uoffs, rng, rng, 1, 1, nu, nu, m->atm, m->natm, ubas, n_u, uenv, nthreads);
    gdft_int_mat(ci->nuc, 0, wn, V_u, uoffs, rng, rng, 1, 1, nu, nu, m->atm, m->natm, ubas, n_u, uenv, nthreads);
    gdft_int_mat(ci->pnucp, 0, wp, W_u, uoffs, rng, rng, 1, 1, nu, nu, m->atm, m->natm, ubas, n_u, uenv, nthreads);
    if (rel == 2)
        gdft_dkh2_ham(bl, S_u, T_u, V_u, W_u, nu, 137.035999084, 1e-8, H_u, nthreads);
    else
        gdft_x2c_ham(bl, S_u, T_u, V_u, W_u, nu, 137.035999084, 1e-8, H_u, nthreads);
    {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nu, n, nu, 1.0, H_u, nu, C_u, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, nu, 1.0, C_u, n, tmp, n, 0.0, H_c, n);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < i; j++) {
                const double a = 0.5 * (H_c[i * n + j] + H_c[j * n + i]);
                H_c[i * n + j] = H_c[j * n + i] = a;
            }
    }
    (void)S_c;
    (void)T_c;
    (void)V_c;
    gdft_arena_free(rmark);
    return 0;
}

static int soao_mat_is_sym(const gdft_soao *so, const double *M) {
    if (!so || so->nirr <= 1 || !so->ao_perm || !so->ao_sign || !M)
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

static void fermi_occ_d(int64_t nmo, int64_t nel, double occ_max, double sigma, const double *eps,
    int64_t *idx, double *wt, int64_t *nocc_out) {
    const double target = (double)nel * occ_max;
    double lo = eps[0] - 20.0 * sigma, hi = eps[nmo - 1] + 20.0 * sigma;
    for (int b = 0; b < 64; b++) {
        const double mid = 0.5 * (lo + hi);
        double ne = 0.0;
        for (int64_t k = 0; k < nmo; k++) {
            const double x = (eps[k] - mid) / sigma;
            ne += occ_max / (1.0 + exp(x > 50.0 ? 50.0 : (x < -50.0 ? -50.0 : x)));
        }
        if (ne < target)
            lo = mid;
        else
            hi = mid;
    }
    const double mu = 0.5 * (lo + hi);
    int64_t cnt = 0;
    for (int64_t k = 0; k < nmo; k++) {
        const double x = (eps[k] - mu) / sigma;
        const double f = occ_max / (1.0 + exp(x > 50.0 ? 50.0 : (x < -50.0 ? -50.0 : x)));
        if (f > 1e-12) {
            idx[cnt] = k;
            wt[cnt] = sqrt(f);
            cnt++;
        }
    }
    *nocc_out = cnt;
}

static void build_df_occ_from_dens(const gdft_blas *bl, int64_t n, const double *D, double *out, int64_t *no_out) {
    const gdft_mark dmark = gdft_arena_mark();
    double *vec = gdft_take((size_t)(n * n) * sizeof(double));
    double *val = gdft_take((size_t)n * sizeof(double));
    int64_t no = 0;
    if (vec && val) {
        memcpy(vec, D, (size_t)(n * n) * sizeof(double));
        gdft_eigh(bl, n, vec, val);
        for (int64_t k = 0; k < n; k++)
            if (val[k] > 1e-8)
                no++;
        for (int64_t k = 0, c1 = 0; k < n; k++) {
            if (!(val[k] > 1e-8))
                continue;
            const double sv = sqrt(val[k]);
            for (int64_t r = 0; r < n; r++)
                out[r * no + c1] = vec[k * n + r] * sv;
            c1++;
        }
    }
    *no_out = no;
    gdft_arena_free(dmark);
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
    const int64_t n = m.nao, nn = n * n;
    const int ns = m.nspin, rohf = job->rohf && ns == 2;
    const int ns_fock = rohf ? 1 : ns;
    const double occ = ns == 1 ? 2.0 : 1.0;

    const gdft_mark scf_mark = gdft_arena_mark();
    const int64_t w1 = gdft_query_work(ci->ovlp, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t wkin = gdft_query_work(ci->kin, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t wnuc = gdft_query_work(ci->nuc, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t w2 = gdft_query_work(ci->eri, 4, m.atm, m.natm, m.bas, m.nbas, m.env);
    const int64_t bra_sh[2] = { 0, m.nbas };

    double *S_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *T_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *V_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *H_d = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!S_d || !T_d || !V_d || !H_d) {
        gdft_arena_free(scf_mark);
        return -1;
    }
    gdft_int_mat(ci->ovlp, 0, w1, S_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->kin, 0, wkin, T_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);
    gdft_int_mat(ci->nuc, 0, wnuc, V_d, m.ao_offs, bra_sh, bra_sh, 1, 1, n, n, m.atm, m.natm, m.bas, m.nbas, m.env, nthreads);

    if (job->nchg > 0 && ci->rinv) {
        const gdft_mark cmark = gdft_arena_mark();
        double *cenv = gdft_take((size_t)m.env_len * sizeof(double));
        double *cd = gdft_take((size_t)nn * sizeof(double));
        if (!cenv || !cd) {
            status = -1;
        } else {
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
#pragma omp simd
                for (int64_t i = 0; i < nn; i++)
                    V_d[i] -= qk * cd[i];
            }
        }
        gdft_arena_free(cmark);
    }

    if (job->rel > 0 && ci->pnucp) {
        status |= rel_ham_uncontr(&m, ci, &bl, job->rel, S_d, T_d, V_d, H_d, nthreads);
    } else {
#pragma omp simd
        for (int64_t i = 0; i < nn; i++)
            H_d[i] = T_d[i] + V_d[i];
    }

    if ((job->efield[0] != 0.0 || job->efield[1] != 0.0 || job->efield[2] != 0.0) && ci->r) {
        const gdft_mark emark = gdft_arena_mark();
        double *eenv = gdft_take((size_t)m.env_len * sizeof(double));
        if (eenv) {
            memcpy(eenv, m.env, (size_t)m.env_len * sizeof(double));
            eenv[1] = eenv[2] = eenv[3] = 0.0;
            double *rmat = gdft_vec_ints(ci->r, &m, eenv, 3, nthreads);
            if (rmat) {
                for (int c = 0; c < 3; c++)
                    if (job->efield[c] != 0.0)
                        for (int64_t i = 0; i < nn; i++)
                            H_d[i] += job->efield[c] * rmat[c * nn + i];
                free(rmat);
            }
        }
        gdft_arena_free(emark);
    }

    if (m.necp) {
        const gdft_mark ecpmark = gdft_arena_mark();
        double *core = gdft_take_zeros((size_t)nn * sizeof(double));
        status |= (!core || gdft_ecp_add(&m, &bl, nthreads, core, job->int_ecpacc));
        if (!status) {
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                H_d[i] += core[i];
        }
        gdft_arena_free(ecpmark);
    }

    double enuc = 0.0;
    for (int i = 0; i < m.natm; i++)
        for (int j = i + 1; j < m.natm; j++) {
            const double dx = m.xyz_d[3 * i + 0] - m.xyz_d[3 * j + 0];
            const double dy = m.xyz_d[3 * i + 1] - m.xyz_d[3 * j + 1];
            const double dz = m.xyz_d[3 * i + 2] - m.xyz_d[3 * j + 2];
            enuc += (double)m.zval[i] * (double)m.zval[j] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    for (int i = 0; i < m.natm; i++)
        for (int k = 0; k < job->nchg; k++) {
            const double dx = m.xyz_d[3 * i + 0] - job->chg_xyz[3 * k + 0];
            const double dy = m.xyz_d[3 * i + 1] - job->chg_xyz[3 * k + 1];
            const double dz = m.xyz_d[3 * i + 2] - job->chg_xyz[3 * k + 2];
            enuc += (double)m.zval[i] * job->chg_q[k] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    for (int i = 0; i < m.natm; i++)
        enuc -= (double)m.zval[i] * (job->efield[0] * m.xyz_d[3 * i + 0]
            + job->efield[1] * m.xyz_d[3 * i + 1] + job->efield[2] * m.xyz_d[3 * i + 2]);

    /* Schwarz screening table (persistent in wfn). */
    const int64_t npairs = (int64_t)m.nbas * (m.nbas + 1) / 2;
    double *schwarz = calloc((size_t)(m.nbas * m.nbas), sizeof(double));
    {
        const gdft_mark smark = gdft_arena_mark();
        int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
        int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
        if (!schwarz || !sh0 || !sh1) {
            status = -1;
        } else {
            gdft_sh_pairs(0, m.nbas, sh0, sh1);
            gdft_schwarz(ci->eri, 0, w2, schwarz, m.ao_offs, sh0, sh1, npairs, m.nbas, m.atm, m.natm,
                m.bas, m.nbas, m.env, nthreads);
        }
        gdft_arena_free(smark);
    }

    /* Orthogonalizer X (canonical or SOAO symmetry-adapted). */
    double *X_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_d = gdft_take_zeros((size_t)(ns * nn) * sizeof(double));
    double *C_d = calloc((size_t)(ns * nn), sizeof(double));
    double *eps_d = calloc((size_t)(ns * n), sizeof(double));
    double edge[2] = { 0.0, 0.0 };
    const double orth_tol = job->int_basistransform > 0.0 ? job->int_basistransform : 1e-7;
    gdft_soao soao = { 0 };
    if (!job->nosymm && !job->nchg && job->efield[0] == 0.0 && job->efield[1] == 0.0 && job->efield[2] == 0.0)
        gdft_pg_soao_build(m.natm, m.sym_z, m.xyz_f, m.nbas, m.bas, m.ao_offs, n, 0, S_d, &bl, GDFT_PG_TOL, &soao);
    if (soao.nirr > 1 && !soao_mat_is_sym(&soao, H_d))
        gdft_pg_soao_free(&soao);
    const int64_t nmo = soao.nirr > 1
        ? gdft_scf_orth_soao_d(&bl, n, S_d, orth_tol, soao.nirr, soao.blk_off, soao.blk_n, soao.U_so, X_d,
            soao.mo_off, soao.mo_n, edge)
        : gdft_scf_orth_d(&bl, n, S_d, orth_tol, X_d, edge);

    /* Persistent wfn arrays + arena temporaries. */
    double *C_f = calloc((size_t)(ns * n * nmo), sizeof(double));
    double *D_f = calloc((size_t)nn, sizeof(double));
    double *Ds_f = calloc((size_t)(ns * nn), sizeof(double));
    double *C_occ = malloc((size_t)(ns * n * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    double *D_d = calloc((size_t)(ns * nn), sizeof(double));
    double *Dt_d = (ns == 1) ? D_d : calloc((size_t)nn, sizeof(double));

    double *SX_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *T1_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *T2_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *M_d = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *A_d = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *B_d = gdft_take((size_t)(nmo * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    double *vxc_d = gdft_take_zeros((size_t)(ns * nn) * sizeof(double));
    double *jk_d = gdft_take_zeros((size_t)((1 + ns) * nn) * sizeof(double));
    int64_t *occ_idx = gdft_take((size_t)(nmo > 0 ? nmo : 1) * sizeof(int64_t));
    double *occ_wt_d = gdft_take((size_t)(nmo > 0 ? nmo : 1) * sizeof(double));
    double *fac_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *err_d = gdft_take_zeros((size_t)(ns * nmo * nmo) * sizeof(double));
    double *last_d = gdft_take((size_t)(ns * nn) * sizeof(double));
    const size_t diis_f_sz = (size_t)(ns_fock * nn), diis_e_sz = (size_t)(ns_fock * nmo * nmo);
    double *diis_slab = gdft_take((size_t)SCF_DIIS_MAX * (2u * diis_f_sz + diis_e_sz) * sizeof(double));

    if (!X_d || !F_d || !C_d || !eps_d || !C_f || !D_f || !Ds_f || !C_occ || !D_d || !Dt_d
        || !SX_d || !T1_d || !T2_d || !M_d || !A_d || !B_d || !vxc_d || !jk_d
        || !occ_idx || !occ_wt_d || !fac_d || !err_d || !last_d || !diis_slab) {
        status = -1;
    }

    if (!status) {
        bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S_d, n, X_d, nmo, 0.0, SX_d, nmo);
        for (int64_t i = 0; i < m.nocc; i++) {
            occ_idx[i] = i;
            occ_wt_d[i] = sqrt(occ);
        }
    }
    const double *occ_ptrs[2] = { C_occ, C_occ + n * m.nocc };
    const int64_t nel[2] = { m.nel[0], m.nel[1] };

    /* Initial density guess: carried warm density, explicit checkpoint guess, or uniform SAD. */
    const int carried = warm && warm->size == ns * nn;
    const int guessed = !carried && job->guess && job->guess->dens;
    const int cold = !carried && !guessed;
    if (!status) {
        if (carried) {
            memcpy(D_d, warm->dens, (size_t)(ns * nn) * sizeof(double));
            const double inv_occ = 1.0 / occ;
            double *P1 = jk_d, *P2 = jk_d + nn, *P3 = F_d;
            for (int s = 0; s < ns; s++) {
                double *Ds = D_d + s * nn;
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, inv_occ, Ds, n, S_d, n, 0.0, P1, n);
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, inv_occ, P1, n, Ds, n, 0.0, P2, n);
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, P1, n, P2, n, 0.0, P3, n);
#pragma omp simd
                for (int64_t i = 0; i < nn; i++)
                    Ds[i] = occ * (3.0 * P2[i] - 2.0 * P3[i]);
            }
            memset(jk_d, 0, (size_t)(2 * nn) * sizeof(double));
            memset(F_d, 0, (size_t)nn * sizeof(double));
        } else if (guessed) {
            if (job->guess->nao != n)
                status = -1;
            else
                memcpy(D_d, job->guess->dens, (size_t)nn * sizeof(double));
        } else if (gdft_sad_guess(&m, job, D_d)) {
            status = -1;
        }
    }
    if (!status && !carried && ns == 2) {
        const double *diff = guessed ? job->guess->spin_dens : NULL;
        for (int64_t i = 0; i < nn; i++) {
            const double total = D_d[i], half = diff ? diff[i] : 0.0;
            D_d[i] = 0.5 * (total + half);
            D_d[nn + i] = 0.5 * (total - half);
        }
    }

    /* Integral backend setup: DF-J/K (or COSX when explicitly forced or DF exceeds memory cap). */
    int64_t nfit_aux = 0;
    for (int x = 0; x < m.natm; x++)
        for (int k = 0; k < job->naux; k++)
            if (job->aux[k].z == m.z[x])
                for (int s = 0; s < job->aux[k].nshell; s++)
                    nfit_aux += gdft_nfn(job->aux[k].shs[s].l, 0);
    const double df_bytes = (double)n * (double)n * (double)nfit_aux * (double)sizeof(double);
    static const double _DFK_BYTES_MAX = 16.0e9;
    const int too_big = df_bytes > _DFK_BYTES_MAX;
    const char *env_cosx = getenv("GDFT_COSX");
    const int force_cosx = (env_cosx && env_cosx[0] == '1');
    const int disable_cosx = (env_cosx && env_cosx[0] == '0');
    const int has_hyb = (fs.hyb_x != 0.0 || fs.hyb_lr != 0.0);
    const int use_cosx = (allow_cosx && !disable_cosx && !job->ref && has_hyb && (force_cosx || too_big));

    gdft_dfit dctx = { 0 }, dctx_lr = { 0 }, dctx_ri = { 0 };
    double *dfb = (!status && !job->ref)
        ? (use_cosx ? gdft_dfit_init_pack(&dctx, job, &m, schwarz) : gdft_dfit_init(&dctx, job, &m, schwarz))
        : NULL;
    gdft_grid cosx_grid = { 0 };
    gdft_cosx cosx = { 0 };
    if (!status && use_cosx) {
        gdft_grid_cosx_init(&cosx_grid, &m, nthreads);
        if (gdft_cosx_init(&cosx, &bl, ci, &m.xc_basis, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas, m.env,
                m.ao_offs, schwarz, S_d, nthreads, gdft_cosx_pair_tol(job)))
            status = -1;
    }
    double *dfb_lr = (!status && !job->ref && !use_cosx && fs.hyb_lr != 0.0 && fs.omega > 0.0)
        ? gdft_dfit_init_omega(&dctx_lr, job, &m, schwarz, fs.omega)
        : NULL;
    const int want_ri = (!status && !job->ref && job->aux_ri && job->naux_ri > 0
        && (job->post_hf || (job->func && job->func->mp2_wt != 0.0)));
    if (want_ri && !gdft_dfit_init_aux(&dctx_ri, job, &m, schwarz, job->aux_ri, job->naux_ri))
        status = -1;

    const gdft_tbls tbls = { m.natm, m.nbas, n, m.atm, m.bas, m.env, m.ao_offs, m.sh_atm };
    void *ref = (!status && job->ref) ? job->ref->open(&tbls, ci, schwarz, fs.is_dft, nthreads) : NULL;
    if (!status && !dfb && !ref)
        status = -1;

    struct gdft_solv *solv = NULL;
    double *v_solv = NULL, *v_prev = NULL;
    double e_prev_s = 0.0;
    int has_prev_s = 0;
    if (!status && job->eps > 1.0) {
        solv = gdft_solv_open(job, &m);
        v_solv = gdft_take((size_t)nn * sizeof(double));
        v_prev = gdft_take((size_t)nn * sizeof(double));
        if (!solv || !v_solv || !v_prev)
            status = -1;
    }

    const int max_it = job->scf_maxit > 0 ? job->scf_maxit : GDFT_SCF_MAXIT;
    const int scf_lim = (solv && job->solv_maxextit > 0 && job->solv_maxextit < max_it) ? job->solv_maxextit : max_it;
    const int64_t nfit = dctx.nfit, nfit_lr = dctx_lr.nfit;
    double *jk_lr = (dfb_lr || (use_cosx && fs.hyb_lr != 0.0 && fs.omega > 0.0))
        ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double))
        : NULL;

    /* Occupied Cholesky/eigenvector factors for initial DF-K. */
    double *df_occ = NULL;
    int64_t df_no[2] = { nel[0], nel[1] };
    const int64_t df_at[2] = { 0, nn };
    if (!status && dfb && !use_cosx && has_hyb) {
        df_occ = gdft_take((size_t)(ns * nn) * sizeof(double));
        if (!df_occ)
            status = -1;
        else
            for (int s = 0; s < ns; s++)
                build_df_occ_from_dens(&bl, n, D_d + s * nn, df_occ + df_at[s], &df_no[s]);
    }
    lap_stage(res->stage_ms, GDFT_ST_SETUP, mark);

    /* Incremental Coulomb / COSX Fock state. */
    double *inc_Dt = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_J = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_dD = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_dJ = dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *inc_Ds = (dfb && use_cosx) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    double *inc_Kc = (dfb && use_cosx) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    double *inc_Kc_lr = (dfb && use_cosx && jk_lr) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    int inc_valid = 0, inc_steps = 0;
    double inc_base_norm = 0.0;

    scf_diis_t diis;
    scf_diis_init(&diis, job->scf_diis_max, (int64_t)diis_f_sz, (int64_t)diis_e_sz, diis_slab);

    const double dtol = job->scf_err > 0.0 ? job->scf_err : 1e-7;
    double e_prev = 0.0, e_tot = 0.0, rmsd = 0.0, e_tol = 0.0, gap_cur = 1.0, dyn_shift = 0.0;
    int it = 0, done = 0, used_damp = 0, used_fermi = 0, stab_escaped = 0, stab_saved = 0, flat_tail = 0;
    double stab_e = 1e30;
    double *stab_C = NULL, *stab_D = NULL, *stab_F = NULL, *stab_eps = NULL;
    lap_stage(res->stage_ms, GDFT_ST_GRID, mark);

    for (it = 0; !status && it < scf_lim; it++) {
        const double iter0 = *mark;
        const int64_t nk_need = has_hyb ? 1 : 0;
        if (ns == 2) {
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                Dt_d[i] = D_d[i] + D_d[nn + i];
        }

        /* 1. Coulomb J + Exact Exchange K. */
        if (dfb) {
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
                gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, Dt_d, 1, NULL, jk_d, nthreads);
                if (inc_Dt && inc_J) {
                    memcpy(inc_Dt, Dt_d, (size_t)nn * sizeof(double));
                    memcpy(inc_J, jk_d, (size_t)nn * sizeof(double));
                    inc_valid = 1;
                    inc_steps = 0;
                    inc_base_norm = dd_max > 0.0 ? dd_max : 1.0;
                }
            }

            for (int s = 0; nk_need && s < ns; s++) {
                double *ex = jk_d + (1 + s) * nn;
                if (use_cosx) {
                    const int inc_ok = (do_inc && inc_Ds && inc_Kc && (!jk_lr || inc_Kc_lr));
                    double ds_max = 0.0;
                    const double *Dsrc = D_d + s * nn;
                    if (inc_ok) {
                        for (int64_t i = 0; i < nn; i++) {
                            const double dv = Dsrc[i] - inc_Ds[s * nn + i];
                            Ds_f[i] = dv;
                            const double av = fabs(dv);
                            if (av > ds_max)
                                ds_max = av;
                        }
                        Dsrc = Ds_f;
                    }
                    if (fs.hyb_x != 0.0) {
                        if (inc_ok && ds_max <= 1e-14) {
                            memcpy(ex, inc_Kc + s * nn, (size_t)nn * sizeof(double));
                        } else {
                            status |= gdft_cosx_ex(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                                m.env, m.env_len, Dsrc, nthreads, ex);
                            if (inc_ok) {
#pragma omp simd
                                for (int64_t i = 0; i < nn; i++)
                                    ex[i] += inc_Kc[s * nn + i];
                            }
                        }
                        if (inc_Kc)
                            memcpy(inc_Kc + s * nn, ex, (size_t)nn * sizeof(double));
                    } else {
                        memset(ex, 0, (size_t)nn * sizeof(double));
                    }
                    if (jk_lr && fs.hyb_lr != 0.0 && fs.omega > 0.0) {
                        double *exl = jk_lr + s * nn;
                        if (inc_ok && ds_max <= 1e-14) {
                            memcpy(exl, inc_Kc_lr + s * nn, (size_t)nn * sizeof(double));
                        } else {
                            status |= gdft_cosx_ex_omega(&cosx, &bl, ci, &cosx_grid.xc_grid, m.atm, m.natm, m.bas, m.nbas,
                                m.env, m.env_len, Dsrc, fs.omega, nthreads, exl);
                            if (inc_ok) {
#pragma omp simd
                                for (int64_t i = 0; i < nn; i++)
                                    exl[i] += inc_Kc_lr[s * nn + i];
                            }
                        }
                        if (inc_Kc_lr)
                            memcpy(inc_Kc_lr + s * nn, exl, (size_t)nn * sizeof(double));
                    }
                    if (inc_Ds)
                        memcpy(inc_Ds + s * nn, D_d + s * nn, (size_t)nn * sizeof(double));
                    continue;
                }
                if (it > 0 && !used_damp && !used_fermi) {
                    df_no[s] = nel[s];
                    const double sw = sqrt(occ);
                    const double *Cs = C_d + s * nn;
                    double *dst = df_occ + df_at[s];
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t k = 0; k < nel[s]; k++)
                            dst[r * nel[s] + k] = sw * Cs[r * nmo + k];
                } else if (it > 0) {
                    build_df_occ_from_dens(&bl, n, D_d + s * nn, df_occ + df_at[s], &df_no[s]);
                }
                if (df_no[s] && fs.hyb_x != 0.0)
                    status |= gdft_df_ex_f(&bl, nfit, n, df_no[s], dfb, df_occ + df_at[s], 32, nthreads, ex);
                else
                    memset(ex, 0, (size_t)nn * sizeof(double));
                if (jk_lr && dfb_lr) {
                    double *exl = jk_lr + s * nn;
                    if (df_no[s])
                        status |= gdft_df_ex_f(&bl, nfit_lr, n, df_no[s], dfb_lr, df_occ + df_at[s], 32, nthreads, exl);
                    else
                        memset(exl, 0, (size_t)nn * sizeof(double));
                }
            }
        } else {
            job->ref->fock(ref, it, (int)nk_need, D_d, jk_d);
        }
        lap_stage(res->stage_ms, GDFT_ST_JK, mark);

        /* 2. Exchange-Correlation Vxc (zero-copy D_d). */
        double exc_val = 0.0;
        if (fs.is_dft) {
            const int by_occ = it > 0 && nel[ns - 1] > 0 && !used_fermi && !used_damp;
            if (by_occ) {
                const double sw = sqrt(occ);
                for (int s = 0; s < ns; s++) {
                    const double *Cs = C_d + s * nn;
                    double *dst = C_occ + s * n * m.nocc;
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t col = 0; col < nel[s]; col++)
                            dst[r * nel[s] + col] = sw * Cs[r * nmo + col];
                }
            }
            double tot[2] = { 0.0, 0.0 };
            if (soao.nirr > 1 && soao.atm_orbit && soao.rep_atm && soao.orb_mult) {
                status |= gdft_xc_vpot_sym(&m.xc_basis, &grid.xc_grid, &fs.xc, &bl, ns, fs.level, D_d,
                    by_occ ? occ_ptrs : NULL, nel, soao.nirr, soao.atm_orbit, soao.rep_atm, soao.orb_mult,
                    soao.ao_perm, soao.ao_sign, nthreads, vxc_d, tot);
            } else {
                status |= gdft_xc_vpot(&m.xc_basis, &grid.xc_grid, &fs.xc, &bl, ns, fs.level, D_d,
                    by_occ ? occ_ptrs : NULL, nel, nthreads, vxc_d, tot);
            }
            exc_val = tot[0];
        } else {
            memset(vxc_d, 0, (size_t)(ns * nn) * sizeof(double));
        }
        lap_stage(res->stage_ms, GDFT_ST_XC, mark);

        /* 3. Solvation potential. */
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
            const int ext_done = gdft_solv_extit_done(it, job->solv_maxextit, dq, job->solv_qconv, dp, job->solv_pdens);
            GDFT_COUNTER("scf_extit", ext_done ? 1.0 : 0.0);
            memcpy(v_prev, v_solv, (size_t)nn * sizeof(double));
            e_prev_s = e_solv;
            has_prev_s = 1;
        }

        /* 4. Assemble Fock matrix and total energy. */
        const double kfac = (ns == 1 ? 0.5 : 1.0) * fs.hyb_x;
        const double kfac_lr = (ns == 1 ? 0.5 : 1.0) * fs.hyb_lr;
        double tr_h = 0.0, tr_j = 0.0, tr_k = 0.0, tr_klr = 0.0;
        for (int s = 0; s < ns; s++) {
            double *restrict Fs = F_d + s * nn;
            const double *restrict Ds = D_d + s * nn;
            const double *restrict Ks = jk_d + (1 + s) * nn;
            const double *restrict Kls = jk_lr ? jk_lr + s * nn : NULL;
            const double *restrict Vs = vxc_d + s * nn;
#pragma omp simd reduction(+ : tr_h, tr_j, tr_k, tr_klr)
            for (int64_t i = 0; i < nn; i++) {
                const double jv = jk_d[i], kv = Ks[i], klv = Kls ? Kls[i] : 0.0;
                const double dv = Ds[i], hv = H_d[i];
                Fs[i] = hv + jv - kfac * kv - kfac_lr * klv + Vs[i] + (solv ? v_solv[i] : 0.0);
                tr_h += dv * hv;
                tr_j += dv * jv;
                tr_k += dv * kv;
                tr_klr += dv * klv;
            }
        }
        e_tot = tr_h + 0.5 * tr_j - 0.5 * kfac * tr_k - 0.5 * kfac_lr * tr_klr + exc_val + enuc + e_solv;

        /* 5. Pulay orbital gradient / commutator error. */
        double max_err = 0.0;
        if (rohf) {
            if (it == 0) {
                for (int64_t i = 0; i < nn; i++)
                    F_d[i] = 0.5 * (F_d[i] + F_d[nn + i]);
                max_err = 2.0 * scf_grad_d(&bl, n, nmo, nel[0], 1.0, 0, F_d, D_d, C_d, X_d, SX_d,
                    T1_d, T2_d, M_d, A_d, B_d, err_d);
            } else {
                max_err = 2.0 * rohf_fock_d(&bl, n, nmo, nel[0], nel[1], F_d, F_d + nn, C_d, S_d, X_d,
                    T1_d, T2_d, M_d, A_d, eps_d, eps_d + n, err_d);
            }
        } else {
            for (int s = 0; s < ns; s++) {
                const double one = (double)ns * scf_grad_d(&bl, n, nmo, nel[s], occ,
                    it > 0 && !used_fermi && !used_damp, F_d + s * nn, D_d + s * nn, C_d + s * nn,
                    X_d, SX_d, T1_d, T2_d, M_d, A_d, B_d, err_d + s * nmo * nmo);
                if (one > max_err)
                    max_err = one;
            }
        }
        GDFT_COUNTER("scf_e", e_tot);
        GDFT_COUNTER("scf_err", max_err);
        if (it > 0)
            GDFT_COUNTER("scf_de", e_tot - e_prev);
        if (job->on_scf)
            job->on_scf(job->scf_ctx, it + 1, e_tot, max_err);

        /* 6. Convergence check. */
        const double e_scale = fabs(e_tot) > 100.0 ? fabs(e_tot) / 100.0 : 1.0;
        const double e_base = dtol < 1e-6 ? 1e-10 : 1e-6;
        e_tol = ((fs.is_dft && max_err < 0.25 * dtol) ? 3.0 * e_base : e_base) * e_scale;
        const double rmsd_cut = dtol < 1e-6 ? 1e-9 : 1e-5;
        if (it >= 7 && fabs(e_tot - e_prev) < 1e-8 * e_scale && max_err < fmax(1e-4, 2.0 * dtol) && rmsd < 2e-5)
            flat_tail++;
        else
            flat_tail = 0;
        const int degen_tail = (fs.is_dft && ns == 2 && flat_tail >= 3);
        const int conv_err = max_err < dtol || degen_tail
            || (it >= 10 && fabs(e_tot - e_prev) < 0.1 * e_tol && rmsd < rmsd_cut && max_err < 2.0 * dtol);
        if (it >= (carried ? 1 : 2) && (fabs(e_tot - e_prev) < e_tol || degen_tail) && conv_err) {
            /* Refresh C_d/eps_d with unshifted diagonalization of converged F[D]. */
            if (!rohf) {
                for (int s = 0; s < ns; s++) {
                    if (soao.nirr > 1 && (ns == 1 || soao_mat_is_sym(&soao, F_d + s * nn)))
                        gdft_scf_diag_soao_d(&bl, n, nmo, F_d + s * nn, X_d, soao.nirr, soao.mo_off, soao.mo_n,
                            C_d + s * nn, eps_d + s * n);
                    else
                        gdft_scf_diag_d(&bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
                }
            }
            /* Pure-UHF frontier orbital-Hessian stability check to escape symmetry-locked atomic saddles. */
            if (!rohf && !fs.is_dft && ns == 2 && cold && !stab_escaped && dfb && !use_cosx
                && fs.hyb_x > 0.0 && it < 26 && it + 12 < scf_lim) {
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
                                ci_f[r] = cr;
                                for (int64_t c = 0; c < n; c++)
                                    pii[r * n + c] = cr * Cs[c * nmo + oi];
                            }
                            gdft_df_coul(&bl, dfb, &dctx.mf, n, dctx.pack, pii, 1, NULL, jii, nthreads);
                            gdft_df_ex_f(&bl, nfit, n, 1, dfb, ci_f, 32, nthreads, kii);
                            for (int64_t va = no; va < a1; va++) {
                                const double de = es[va] - es[oi];
                                if (de >= 1.5)
                                    continue;
                                double jia = 0.0, kia = 0.0;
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
                                for (int64_t r = 0; r < n; r++) {
                                    const double cr = Cs[r * nmo + va];
                                    jia += cr * jv[r];
                                    kia += cr * kv[r];
                                }
                                const double hdiag = de - fs.hyb_x * jia + fs.hyb_x * kia;
                                if (hdiag < best_h) {
                                    best_h = hdiag;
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
                    stab_C = gdft_take((size_t)(ns * nn) * sizeof(double));
                    stab_D = gdft_take((size_t)(ns * nn) * sizeof(double));
                    stab_F = gdft_take((size_t)(ns_fock * nn) * sizeof(double));
                    stab_eps = gdft_take((size_t)(ns * n) * sizeof(double));
                    if (stab_C && stab_D && stab_F && stab_eps) {
                        memcpy(stab_C, C_d, (size_t)(ns * nn) * sizeof(double));
                        memcpy(stab_D, D_d, (size_t)(ns * nn) * sizeof(double));
                        memcpy(stab_F, F_d, (size_t)(ns_fock * nn) * sizeof(double));
                        memcpy(stab_eps, eps_d, (size_t)(ns * n) * sizeof(double));
                        stab_e = e_tot;
                        stab_saved = 1;
                    }
                    double *Cs = C_d + best_s * nn;
                    const double ct = cos(0.7853981633974483), st = sin(0.7853981633974483);
                    for (int64_t r = 0; r < n; r++) {
                        const double ci_v = Cs[r * nmo + best_i], ca_v = Cs[r * nmo + best_a];
                        Cs[r * nmo + best_i] = ct * ci_v + st * ca_v;
                        Cs[r * nmo + best_a] = -st * ci_v + ct * ca_v;
                    }
                    gdft_scf_dens_d(&bl, n, nmo, nel[best_s], Cs, occ_idx, occ_wt_d, fac_d, D_d + best_s * nn);
                    scf_diis_reset(&diis);
                    e_prev = 0.0;
                    dyn_shift = 0.0;
                    used_damp = 0;
                    lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
                    GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
                    continue;
                }
            }
            lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
            GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
            it++;
            done = 1;
            break;
        }

        const double e_last = e_prev;
        e_prev = e_tot;

        /* 7. Unified DIIS extrapolation (EDIIS far from convergence / energy rise -> CDIIS near convergence). */
        if (!(it == 0 && cold))
            scf_diis_push(&diis, F_d, err_d, D_d, e_tot);
        GDFT_COUNTER("scf_dim", (double)diis.cnt);

        const int e_up = (it >= 2 && e_last != 0.0 && e_tot > e_last + 5e-2);
        if (job->scf_diis_mode != 1 && diis.cnt >= 2) {
            if (max_err > 0.5 || e_up) {
                scf_diis_ediis(&diis, F_d);
                GDFT_COUNTER("scf_dmix", 1.0);
            } else {
                if (scf_diis_pulay(&diis, F_d) != 0)
                    scf_diis_ediis(&diis, F_d);
                GDFT_COUNTER("scf_dmix", 0.0);
            }
        }

        /* 8. Adaptive virtual level shift for tiny/closed HOMO-LUMO gaps. */
        if (it >= 1 && gap_cur < 0.02 && max_err > 1e-3) {
            const double target_sh = gap_cur < 0.0 ? 0.5 : 0.25;
            if (target_sh > dyn_shift)
                dyn_shift = target_sh;
        } else if (dyn_shift > 0.0) {
            dyn_shift *= 0.5;
            if (dyn_shift < 1e-2 || max_err < 5e-4)
                dyn_shift = 0.0;
        }
        const double shift = job->scf_vshift > 0.0
            ? (max_err > 10.0 * dtol ? fmax(dyn_shift, job->scf_vshift) : 0.0)
            : dyn_shift;

        /* 9. Diagonalize Fock and build new density. */
        memcpy(last_d, D_d, (size_t)(ns * nn) * sizeof(double));
        if (rohf) {
            if (shift > 0.0 && nel[0] > 0) {
                for (int64_t i = 0; i < nn; i++)
                    T2_d[i] = 0.5 * (D_d[i] + D_d[nn + i]);
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_d, n, T2_d, n, 0.0, T1_d, n);
                bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -shift, T1_d, n, S_d, n, 1.0, F_d, n);
#pragma omp simd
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
            double g_ro = 1e9;
            if (nel[0] > 0 && nel[0] < nmo && eps_d[nel[0]] - eps_d[nel[0] - 1] < g_ro)
                g_ro = eps_d[nel[0]] - eps_d[nel[0] - 1];
            if (nel[1] > 0 && nel[1] < nmo && eps_d[nel[1]] - eps_d[nel[1] - 1] < g_ro)
                g_ro = eps_d[nel[1]] - eps_d[nel[1] - 1];
            if (g_ro < 1e8)
                gap_cur = g_ro;
            for (int s = 0; s < 2; s++)
                gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
            used_fermi = 0;
        } else {
            double g_min = 1e9;
            used_fermi = 0;
            for (int s = 0; s < ns; s++) {
                if (shift > 0.0 && nel[s] > 0) {
                    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_d, n, D_d + s * nn, n, 0.0, T1_d, n);
                    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -shift / occ, T1_d, n, S_d, n, 1.0, F_d + s * nn, n);
#pragma omp simd
                    for (int64_t i = 0; i < nn; i++)
                        F_d[s * nn + i] += shift * S_d[i];
                }
                if (soao.nirr > 1 && (ns == 1 || soao_mat_is_sym(&soao, F_d + s * nn)))
                    gdft_scf_diag_soao_d(&bl, n, nmo, F_d + s * nn, X_d, soao.nirr, soao.mo_off, soao.mo_n,
                        C_d + s * nn, eps_d + s * n);
                else
                    gdft_scf_diag_d(&bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
                if (nel[s] > 0 && nel[s] < nmo) {
                    const double gs = eps_d[s * n + nel[s]] - eps_d[s * n + nel[s] - 1] - shift;
                    if (gs < g_min)
                        g_min = gs;
                }
                if (job->scf_fermi > 0.0 && nel[s] > 0 && nel[s] < nmo) {
                    int64_t fcnt = 0;
                    fermi_occ_d(nmo, nel[s], occ, job->scf_fermi, eps_d + s * n, occ_idx, occ_wt_d, &fcnt);
                    gdft_scf_dens_d(&bl, n, nmo, fcnt, C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
                    for (int64_t i = 0; i < m.nocc; i++) {
                        occ_idx[i] = i;
                        occ_wt_d[i] = sqrt(occ);
                    }
                    used_fermi = 1;
                } else {
                    gdft_scf_dens_d(&bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
                }
            }
            if (g_min < 1e8)
                gap_cur = g_min;
        }

        /* Optional orbital alteration / HOMO-LUMO spin-symmetry breaking on iter 0. */
        if (it == 0 && (job->n_alter > 0 || job->guess_mix)) {
            int dirty[2] = { 0, 0 };
            for (int k = 0; k < job->n_alter && job->guess_alter; k++) {
                const int s = job->guess_alter[3 * k];
                const int64_t a = job->guess_alter[3 * k + 1], b = job->guess_alter[3 * k + 2];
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
                        const double ch = Cs[r * nmo + h], cl = Cs[r * nmo + l];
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
                scf_diis_reset(&diis);
        }

        /* Explicit damping mode only when requested via job->scf_diis_mode == 1. */
        if (job->scf_diis_mode == 1 && it >= 1 && !job->guess_mix && !job->n_alter) {
#pragma omp simd
            for (int64_t i = 0; i < ns * nn; i++)
                D_d[i] = 0.5 * D_d[i] + 0.5 * last_d[i];
            used_damp = 1;
        } else {
            used_damp = 0;
        }

        double moved = 0.0;
#pragma omp simd reduction(+ : moved)
        for (int64_t i = 0; i < ns * nn; i++)
            moved += (D_d[i] - last_d[i]) * (D_d[i] - last_d[i]);
        rmsd = sqrt(moved / (double)(ns * nn));
        GDFT_COUNTER("scf_dp", rmsd);
        GDFT_COUNTER("scf_shf", shift);
        if (nel[0] > 0 && nel[0] < nmo)
            GDFT_COUNTER("scf_gap", eps_d[nel[0]] - eps_d[nel[0] - 1]);

        gdft_prop *prop = res->prop;
        for (int s = 0; it == 0 && !status && s < ns; s++) {
            int *guess = prop ? (s ? prop->guess_b : prop->guess) : NULL;
            if (!guess || job->nosymm)
                continue;
            memcpy(C_f, C_d + s * nn, (size_t)(n * nmo) * sizeof(double));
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
    if (ns == 2) {
#pragma omp simd
        for (int64_t i = 0; i < nn; i++)
            Dt_d[i] = D_d[i] + D_d[nn + i];
    }
    memcpy(D_f, Dt_d, (size_t)nn * sizeof(double));
    memcpy(Ds_f, D_d, (size_t)(ns * nn) * sizeof(double));
    for (int s = 0; s < ns; s++)
        memcpy(C_f + s * n * nmo, C_d + s * nn, (size_t)(n * nmo) * sizeof(double));

    res->s2 = res->s2a = 0.0;
    if (!status && ns == 2) {
        status = gdft_spin_sqr(&bl, S_d, n, nmo, C_f, C_f + n * nmo, nel[0], nel[1], &res->s2, &res->s2a);
        if (!status)
            GDFT_COUNTER("scf_s2", res->s2);
    }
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
        if (warm->dens)
            memcpy(warm->dens, D_d, (size_t)(ns * nn) * sizeof(double));
    }

    if (!status && solv) {
        double e_solv = 0.0;
        status = gdft_solv_fock(solv, &m, Dt_d, v_solv, &e_solv);
    }

    gdft_pg_soao_free(&soao);
    *w = (gdft_wfn) { n, nmo, C_d, eps_d, Dt_d, schwarz, C_f, D_f, C_occ, dfb, D_d, Ds_f, ref, solv, tbls,
        dctx, dctx_lr, dctx_ri };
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
                free(cx_c);
                free(cg_c);
                gdft_cosx_free(&cosx);
                gdft_grid_free(&cosx_grid);
            }
        } else {
            gdft_cosx_free(&cosx);
            gdft_grid_free(&cosx_grid);
        }
    }
    gdft_arena_free(scf_mark);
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
