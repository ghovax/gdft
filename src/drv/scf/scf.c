/* Unified RHF/UHF/ROHF and RKS/UKS SCF driver: SAD guess, DF Fock, incremental DF-J, and ADIIS+CDIIS. */
#include "gdft/gdft_sym.h"
#include "../../../include/gdft/gdft_pg.h"
#include "gdft_linalg.h"
#include "gdft_x2c.h"
#include "../../../include/gdft/gdft_analysis.h"
#include "priv.h"

extern void gdft_grid_coarse_init(gdft_grid *g, const gdft_mol *m, const gdft_job *job, int cache_ord, int nthreads);
static const double _SCF_COSX_INC_DDK_FAC = 1e-4;
extern void gdft_grid_cosx_final_init(gdft_grid *g, const gdft_mol *m, int nthreads);
extern int gdft_cosx_ex_tol(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcgrid *grid,
    const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len,
    const double *D_f, double omega, double screen_tol, int nthreads, double *ex);
extern int gdft_cosx_ex_mo(const gdft_cosx *cx, const gdft_blas *bl, const gdft_cint *ci, const gdft_xcgrid *grid,
    const int *atm, int natm, const int *bas, int nbas, const double *env, int env_len,
    const double *C_occ, int64_t nocc, double occ_wt, double omega, double screen_tol, int nthreads, double *ex);
extern int gdft_cosx_regrid(gdft_cosx *cx, const gdft_blas *bl, const gdft_xcgrid *grid,
    const double *S_d, int nthreads);

static gdft_job scf_resolve_job(const gdft_job *src) {
    gdft_job j = *src, d;
    gdft_job_init(&d);
    if (j.cosx_screen_tol <= 0.0) j.cosx_screen_tol = d.cosx_screen_tol;
    if (j.scf_grid_grad_min <= 0.0) j.scf_grid_grad_min = d.scf_grid_grad_min;
    if (j.scf_grid_grad_rel <= 0.0) j.scf_grid_grad_rel = d.scf_grid_grad_rel;
    if (j.scf_grid_de_min <= 0.0) j.scf_grid_de_min = d.scf_grid_de_min;
    if (j.scf_grid_de_rel <= 0.0) j.scf_grid_de_rel = d.scf_grid_de_rel;
    if (j.scf_grid_fine_reserve <= 0) j.scf_grid_fine_reserve = d.scf_grid_fine_reserve;
    if (j.scf_grid_diis_keep <= 0) j.scf_grid_diis_keep = d.scf_grid_diis_keep;
    if (j.scf_inc_k_reset <= 0.0) j.scf_inc_k_reset = d.scf_inc_k_reset;
    if (j.scf_inc_k_dd_min <= 0.0) j.scf_inc_k_dd_min = d.scf_inc_k_dd_min;
    if (j.scf_cosx_inc_min_tol <= 0.0) j.scf_cosx_inc_min_tol = d.scf_cosx_inc_min_tol;
    if (j.scf_cosx_inc_rel_tol <= 0.0) j.scf_cosx_inc_rel_tol = d.scf_cosx_inc_rel_tol;
    if (j.scf_floor_err_ratio <= 0.0) j.scf_floor_err_ratio = d.scf_floor_err_ratio;
    if (j.scf_floor_de_fac <= 0.0) j.scf_floor_de_fac = d.scf_floor_de_fac;
    if (j.scf_floor_rmsd_fac <= 0.0) j.scf_floor_rmsd_fac = d.scf_floor_rmsd_fac;
    if (j.scf_floor_err_fac <= 0.0) j.scf_floor_err_fac = d.scf_floor_err_fac;
    if (j.grid_coarse_rad_h <= 0) j.grid_coarse_rad_h = d.grid_coarse_rad_h;
    if (j.grid_coarse_rad_x <= 0) j.grid_coarse_rad_x = d.grid_coarse_rad_x;
    if (j.grid_coarse_nang <= 0) j.grid_coarse_nang = d.grid_coarse_nang;
    return j;
}

/* Shift cached DIIS Fock and error vectors across a coarse-to-fine grid promotion. */
static void scf_diis_shift(scf_diis_t *st, const double *dF, const double *dE) {
    const int cnt = st->cnt;
    const int64_t nf = st->nf, ne = st->ne;
    for (int i = 0; i < cnt; i++) {
        double *restrict fi = st->f[i];
        double *restrict ei = st->e[i];
#pragma omp simd
        for (int64_t k = 0; k < nf; k++)
            fi[k] += dF[k];
#pragma omp simd
        for (int64_t k = 0; k < ne; k++)
            ei[k] += dE[k];
    }
    for (int i = 0; i < cnt; i++) {
        const double *restrict ei = st->e[i];
        const double *restrict di = st->d[i];
        for (int j = 0; j <= i; j++) {
            const double *restrict ej = st->e[j];
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (int64_t k = 0; k < ne; k++)
                s += ei[k] * ej[k];
            st->gram[i][j] = st->gram[j][i] = s;
        }
        for (int j = 0; j < cnt; j++) {
            const double *restrict fj = st->f[j];
            double s = 0.0;
#pragma omp simd reduction(+ : s)
            for (int64_t k = 0; k < nf; k++)
                s += di[k] * fj[k];
            st->dfmat[i][j] = s;
        }
    }
}

static int scf_has_custom_xc(const gdft_xcfun *xc) {
    if (!xc || !xc->kind)
        return 0;
    for (int64_t i = 0; i < xc->cnt; i++)
        if (xc->kind[i] == GDFT_XC_CUSTOM)
            return 1;
    return 0;
}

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

static double fermi_entropy_d(int64_t nmo, double occ_max, double sigma, const double *f_vec) {
    if (sigma <= 0.0 || occ_max <= 0.0)
        return 0.0;
    double ts = 0.0;
    const double inv_occ = 1.0 / occ_max;
    for (int64_t k = 0; k < nmo; k++) {
        const double p = f_vec[k] * inv_occ;
        if (p > 1.0e-14 && p < 1.0 - 1.0e-14)
            ts += occ_max * (p * log(p) + (1.0 - p) * log(1.0 - p));
    }
    return sigma * ts;
}

static void fermi_occ_vec_d(int64_t nmo, int64_t nel, double occ_max, double sigma, const double *eps,
    double *f_vec, double *ts_out) {
    const double target = (double)nel * occ_max;
    double emin = eps[0], emax = eps[0];
    for (int64_t k = 1; k < nmo; k++) {
        if (eps[k] < emin) emin = eps[k];
        if (eps[k] > emax) emax = eps[k];
    }
    double lo = emin - 20.0 * sigma, hi = emax + 20.0 * sigma;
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
    for (int64_t k = 0; k < nmo; k++) {
        const double x = (eps[k] - mu) / sigma;
        f_vec[k] = occ_max / (1.0 + exp(x > 50.0 ? 50.0 : (x < -50.0 ? -50.0 : x)));
    }
    if (ts_out)
        *ts_out = fermi_entropy_d(nmo, occ_max, sigma, f_vec);
}

static void fermi_occ_d(int64_t nmo, int64_t nel, double occ_max, double sigma, const double *eps,
    int64_t *idx, double *wt, int64_t *nocc_out, double *ts_out) {
    const gdft_mark fmk = gdft_arena_mark();
    double *fv = gdft_take((size_t)nmo * sizeof(double));
    if (!fv) {
        const int64_t cnt = nel < nmo ? nel : nmo;
        for (int64_t k = 0; k < cnt; k++) {
            idx[k] = k;
            wt[k] = sqrt(occ_max);
        }
        *nocc_out = cnt;
        if (ts_out)
            *ts_out = 0.0;
        gdft_arena_free(fmk);
        return;
    }
    fermi_occ_vec_d(nmo, nel, occ_max, sigma, eps, fv, ts_out);
    int64_t cnt = 0;
    for (int64_t k = 0; k < nmo; k++) {
        if (fv[k] > 1e-12) {
            idx[cnt] = k;
            wt[cnt] = sqrt(fv[k]);
            cnt++;
        }
    }
    *nocc_out = cnt;
    gdft_arena_free(fmk);
}

/* Pack active orbitals (f_k > 1e-12) scaled by sqrt(f_k) into row-major (n x no_eff) for MO-COSX and XC. */
static int64_t scf_count_active_occ(int64_t nmo, const double *f_vec) {
    int64_t cnt = 0;
    for (int64_t k = 0; k < nmo; k++)
        if (f_vec[k] > 1.0e-12)
            cnt++;
    return cnt;
}

static void scf_pack_active_occ(int64_t n, int64_t nmo, const double *Cs, const double *f_vec,
    int64_t no_eff, double *out) {
    for (int64_t mu = 0; mu < n; mu++) {
        const double *crow = Cs + mu * nmo;
        double *orow = out + mu * no_eff;
        int64_t j = 0;
        for (int64_t k = 0; k < nmo; k++) {
            if (f_vec[k] > 1.0e-12)
                orow[j++] = sqrt(f_vec[k]) * crow[k];
        }
    }
}

/* Complete-pivoting Cholesky decomposition of PSD density D = L L^T into localized orbitals L (n x no). */
static void build_df_chol_occ(int64_t n, const double *D, int64_t max_rank, double *out, int64_t *no_out) {
    if (n <= 0 || max_rank <= 0) {
        *no_out = 0;
        return;
    }
    const int64_t lim = max_rank < n ? max_rank : n;
    const gdft_mark dmark = gdft_arena_mark();
    double *diag = gdft_take((size_t)n * sizeof(double));
    double *lcol = gdft_take((size_t)(lim * n) * sizeof(double));
    unsigned char *used = gdft_take_zeros((size_t)n * sizeof(unsigned char));
    int64_t *pivs = gdft_take((size_t)lim * sizeof(int64_t));
    int64_t *ord = gdft_take((size_t)lim * sizeof(int64_t));
    int64_t no = 0;
    if (diag && lcol && used && pivs && ord) {
        double dmax = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double di = D[i * n + i];
            diag[i] = di;
            if (di > dmax)
                dmax = di;
        }
        const double tol = 1e-14 * dmax;
        if (dmax > 0.0) {
            for (int64_t k = 0; k < lim; k++) {
                int64_t piv = -1;
                double pval = tol;
                for (int64_t i = 0; i < n; i++) {
                    if (!used[i] && diag[i] > pval) {
                        pval = diag[i];
                        piv = i;
                    }
                }
                if (piv < 0)
                    break;
                used[piv] = 1;
                pivs[no] = piv;
                ord[no] = no;
                double *restrict lk = lcol + k * n;
                memcpy(lk, D + piv * n, (size_t)n * sizeof(double));
                for (int64_t j = 0; j < k; j++) {
                    const double *restrict lj = lcol + j * n;
                    const double lpj = lj[piv];
                    if (lpj != 0.0) {
#pragma omp simd
                        for (int64_t i = 0; i < n; i++)
                            lk[i] -= lpj * lj[i];
                    }
                }
                const double inv_s = 1.0 / sqrt(pval);
#pragma omp simd
                for (int64_t i = 0; i < n; i++)
                    lk[i] *= inv_s;
                diag[piv] = 0.0;
                for (int64_t i = 0; i < n; i++) {
                    if (!used[i])
                        diag[i] -= lk[i] * lk[i];
                }
                no++;
            }
            for (int64_t i = 1; i < no; i++) {
                const int64_t oi = ord[i], pi = pivs[oi];
                int64_t j = i - 1;
                while (j >= 0 && pivs[ord[j]] > pi) {
                    ord[j + 1] = ord[j];
                    j--;
                }
                ord[j + 1] = oi;
            }
            for (int64_t r = 0; r < n; r++) {
                double *restrict dst = out + r * no;
                for (int64_t k = 0; k < no; k++)
                    dst[k] = lcol[ord[k] * n + r];
            }
        }
    }
    *no_out = no;
    gdft_arena_free(dmark);
}


typedef struct {
    double *Dt;
    double *J;
    double *dD;
    double *dJ;
    int valid;
    int steps;
    double base_norm;
} scf_inc_j_t;

typedef struct {
    double *D, *K, *K_lr, *dD, *dK;
    double base_norm[2];
    int valid[2], steps[2];
} scf_inc_k_t;

/* Build 1-electron overlap S, core Hamiltonian H (with charges, X2C/DKH2, efield, ECP), and E_nuc. */
static int scf_build_hcore(const gdft_mol *m, const gdft_job *job, const gdft_blas *bl,
    double *S_d, double *H_d, double *enuc_out) {
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    const int64_t n = m->nao, nn = n * n;
    const int64_t bra_sh[2] = { 0, m->nbas };
    const gdft_mark hmark = gdft_arena_mark();
    double *T_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *V_d = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!T_d || !V_d)
        return gdft_arena_free(hmark), -1;
    const int64_t w1 = gdft_query_work(ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    const int64_t wk = gdft_query_work(ci->kin, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    const int64_t wn = gdft_query_work(ci->nuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    gdft_int_mat(ci->ovlp, 0, w1, S_d, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_int_mat(ci->kin, 0, wk, T_d, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_int_mat(ci->nuc, 0, wn, V_d, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);

    int status = 0;
    if (job->nchg > 0 && ci->rinv) {
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        double *cd = gdft_take((size_t)nn * sizeof(double));
        if (!cenv || !cd) {
            status = -1;
        } else {
            memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
            const int64_t wr = gdft_query_work(ci->rinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
            for (int k = 0; k < job->nchg; k++) {
                cenv[4] = job->chg_xyz[3 * k + 0];
                cenv[5] = job->chg_xyz[3 * k + 1];
                cenv[6] = job->chg_xyz[3 * k + 2];
                memset(cd, 0, (size_t)nn * sizeof(double));
                gdft_int_mat(ci->rinv, 0, wr, cd, m->ao_offs, bra_sh, bra_sh, 1, 1, n, n,
                    m->atm, m->natm, m->bas, m->nbas, cenv, nthreads);
                const double qk = job->chg_q[k];
#pragma omp simd
                for (int64_t i = 0; i < nn; i++)
                    V_d[i] -= qk * cd[i];
            }
        }
    }
    if (!status && job->rel > 0 && ci->pnucp) {
        status |= rel_ham_uncontr(m, ci, bl, job->rel, S_d, T_d, V_d, H_d, nthreads);
    } else if (!status) {
#pragma omp simd
        for (int64_t i = 0; i < nn; i++)
            H_d[i] = T_d[i] + V_d[i];
    }
    if (!status && (job->efield[0] != 0.0 || job->efield[1] != 0.0 || job->efield[2] != 0.0) && ci->r) {
        double *eenv = gdft_take((size_t)m->env_len * sizeof(double));
        if (eenv) {
            memcpy(eenv, m->env, (size_t)m->env_len * sizeof(double));
            eenv[1] = eenv[2] = eenv[3] = 0.0;
            double *rmat = gdft_vec_ints(ci->r, m, eenv, 3, nthreads);
            if (rmat) {
                for (int c = 0; c < 3; c++)
                    if (job->efield[c] != 0.0)
                        for (int64_t i = 0; i < nn; i++)
                            H_d[i] += job->efield[c] * rmat[c * nn + i];
                free(rmat);
            }
        }
    }
    if (!status && m->necp) {
        double *core = gdft_take_zeros((size_t)nn * sizeof(double));
        status |= (!core || gdft_ecp_add(m, bl, nthreads, core, job->int_ecpacc));
        if (!status) {
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                H_d[i] += core[i];
        }
    }
    double enuc = 0.0;
    for (int i = 0; i < m->natm; i++)
        for (int j = i + 1; j < m->natm; j++) {
            const double dx = m->xyz_d[3 * i + 0] - m->xyz_d[3 * j + 0];
            const double dy = m->xyz_d[3 * i + 1] - m->xyz_d[3 * j + 1];
            const double dz = m->xyz_d[3 * i + 2] - m->xyz_d[3 * j + 2];
            enuc += (double)m->zval[i] * (double)m->zval[j] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    for (int i = 0; i < m->natm; i++)
        for (int k = 0; k < job->nchg; k++) {
            const double dx = m->xyz_d[3 * i + 0] - job->chg_xyz[3 * k + 0];
            const double dy = m->xyz_d[3 * i + 1] - job->chg_xyz[3 * k + 1];
            const double dz = m->xyz_d[3 * i + 2] - job->chg_xyz[3 * k + 2];
            enuc += (double)m->zval[i] * job->chg_q[k] / sqrt(dx * dx + dy * dy + dz * dz);
        }
    for (int i = 0; i < m->natm; i++)
        enuc -= (double)m->zval[i] * (job->efield[0] * m->xyz_d[3 * i + 0]
            + job->efield[1] * m->xyz_d[3 * i + 1] + job->efield[2] * m->xyz_d[3 * i + 2]);
    *enuc_out = enuc;
    gdft_arena_free(hmark);
    return status;
}

/* Build initial AO density guess (McWeeny carried density, checkpoint guess, or atomic SAD). */
static int scf_init_guess(const gdft_mol *m, const gdft_job *job, const gdft_blas *bl,
    const gdft_scf_state *state, const double *S_d, double *D_d, double *scratch_3nn) {
    const int64_t n = m->nao, nn = n * n;
    const int ns = m->nspin;
    const double occ = ns == 1 ? 2.0 : 1.0;
    const int carried = state && state->mode != GDFT_SCF_INIT_NONE && state->dm && state->size == ns * nn;
    const int guessed = !carried && job->guess && job->guess->dens;
    if (carried) {
        memcpy(D_d, state->dm, (size_t)(ns * nn) * sizeof(double));
        const double inv_occ = 1.0 / occ;
        double *P1 = scratch_3nn, *P2 = scratch_3nn + nn, *P3 = scratch_3nn + 2 * nn;
        for (int s = 0; s < ns; s++) {
            double *Ds = D_d + s * nn;
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, inv_occ, Ds, n, S_d, n, 0.0, P1, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, inv_occ, P1, n, Ds, n, 0.0, P2, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, P1, n, P2, n, 0.0, P3, n);
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                Ds[i] = occ * (3.0 * P2[i] - 2.0 * P3[i]);
        }
        return 0;
    }
    if (guessed) {
        if (job->guess->nao != n)
            return -1;
        memcpy(D_d, job->guess->dens, (size_t)nn * sizeof(double));
    } else if (gdft_sad_guess(m, job, D_d)) {
        return -1;
    }
    if (ns == 2) {
        const double *diff = guessed ? job->guess->spin_dens : NULL;
        for (int64_t i = 0; i < nn; i++) {
            const double total = D_d[i], half = diff ? diff[i] : 0.0;
            D_d[i] = 0.5 * (total + half);
            D_d[nn + i] = 0.5 * (total - half);
        }
    }
    return 0;
}

/* Build incremental DF-J and exact DF-K / RIJCOSX exchange (or external reference callback). */
static int scf_build_jk(const gdft_blas *bl, const gdft_job *job, const gdft_mol *m, const gdft_func *fs,
    const gdft_dfit *dctx, const gdft_dfit *dctx_lr, const gdft_df_store *dfb, const gdft_df_store *dfb_lr,
    const gdft_grid *cosx_grid, const gdft_cosx *cosx,
    void *ref, int it, int ns, int64_t n, int64_t nmo, const int64_t nel[2], double occ,
    int used_damp, int used_fermi, const double *X_d, const double *SX_d, const double *C_d, const double *occ_vec, const double *D_d, const double *Dt_d,
    double *df_occ, int64_t df_no[2], scf_inc_j_t *inc, scf_inc_k_t *inc_k, double *jk_d, double *jk_lr) {
    const int64_t nn = n * n;
    const int nthreads = job->nthreads;
    const int has_hyb = (fs->hyb_x != 0.0 || fs->hyb_lr != 0.0);
    if (!dfb) {
        job->ref->fock(ref, it, has_hyb ? 1 : 0, D_d, jk_d);
        return 0;
    }
    const int inc_max = job->scf_inc_max > 0 ? job->scf_inc_max : 16;
    const int can_inc = (inc->valid && inc->Dt && inc->J && inc->dD && inc->dJ);
    double dd_max = 0.0;
    if (can_inc) {
        for (int64_t i = 0; i < nn; i++) {
            const double dv = Dt_d[i] - inc->Dt[i];
            inc->dD[i] = dv;
            const double av = fabs(dv);
            if (av > dd_max)
                dd_max = av;
        }
    }
    const int do_inc = (can_inc && inc->steps < inc_max && dd_max <= 0.5);
    if (do_inc) {
        if (dd_max > job->scf_inc_k_dd_min) {
            const double dscale = dd_max < 1.0 ? 1.0 / dd_max : 1.0;
            if (dscale > 1.0) {
#pragma omp simd
                for (int64_t i = 0; i < nn; i++)
                    inc->dD[i] *= dscale;
            }
            gdft_df_coul_store(bl, dfb, &dctx->mf, n, dctx->pack, inc->dD, 1, NULL, inc->dJ, nthreads);
            const double inv_scale = 1.0 / dscale;
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                jk_d[i] = inc->J[i] + inv_scale * inc->dJ[i];
        } else {
            memcpy(jk_d, inc->J, (size_t)nn * sizeof(double));
        }
        memcpy(inc->Dt, Dt_d, (size_t)nn * sizeof(double));
        memcpy(inc->J, jk_d, (size_t)nn * sizeof(double));
        inc->steps++;
    } else {
        gdft_df_coul_store(bl, dfb, &dctx->mf, n, dctx->pack, Dt_d, 1, NULL, jk_d, nthreads);
        if (inc->Dt && inc->J) {
            memcpy(inc->Dt, Dt_d, (size_t)nn * sizeof(double));
            memcpy(inc->J, jk_d, (size_t)nn * sizeof(double));
            inc->valid = 1;
            inc->steps = 0;
            inc->base_norm = dd_max > 0.0 ? dd_max : 1.0;
        }
    }
    int status = 0;
    if (has_hyb && cosx && cosx_grid) {
        for (int s = 0; s < ns; s++) {
            const double *Ds = D_d + s * nn;
            double *ex = jk_d + (1 + s) * nn;
            double *ex_lr = jk_lr ? jk_lr + s * nn : NULL;
            const int has_lr = (ex_lr && fs->hyb_lr != 0.0 && fs->omega > 0.0);
            int do_inc_k = (inc_k && inc_k->valid[s] && inc_k->D && inc_k->K && inc_k->dD && inc_k->dK
                && inc_k->steps[s] < inc_max && (!has_lr || inc_k->K_lr));
            double ddk = 0.0;
            if (do_inc_k) {
                const double *Dp = inc_k->D + s * nn;
                for (int64_t i = 0; i < nn; i++) {
                    const double dv = Ds[i] - Dp[i];
                    inc_k->dD[i] = dv;
                    const double av = fabs(dv);
                    if (av > ddk) ddk = av;
                }
                if (inc_k->base_norm[s] > 0.0 && ddk < job->scf_inc_k_reset * inc_k->base_norm[s])
                    do_inc_k = 0;
            }
            const double base_ctol = job->cosx_screen_tol;
            if (do_inc_k) {
                const double inc_rel = job->scf_cosx_inc_rel_tol > 0.0 ? job->scf_cosx_inc_rel_tol : 1e-1;
                const double inc_tol = fmax(job->scf_cosx_inc_min_tol, fmin(base_ctol, inc_rel * _SCF_COSX_INC_DDK_FAC * ddk));
                double *Kp = inc_k->K + s * nn;
                if (fs->hyb_x != 0.0) {
                    if (ddk > job->scf_inc_k_dd_min) {
                        status |= gdft_cosx_ex_tol(cosx, bl, job->ci, &cosx_grid->xc_grid,
                            m->atm, m->natm, m->bas, m->nbas, m->env, m->env_len,
                            inc_k->dD, 0.0, inc_tol, nthreads, inc_k->dK);
#pragma omp simd
                        for (int64_t i = 0; i < nn; i++) ex[i] = Kp[i] + inc_k->dK[i];
                    } else {
                        memcpy(ex, Kp, (size_t)nn * sizeof(double));
                    }
                } else {
                    memset(ex, 0, (size_t)nn * sizeof(double));
                }
                if (has_lr) {
                    double *Klp = inc_k->K_lr + s * nn;
                    if (ddk > job->scf_inc_k_dd_min) {
                        status |= gdft_cosx_ex_tol(cosx, bl, job->ci, &cosx_grid->xc_grid,
                            m->atm, m->natm, m->bas, m->nbas, m->env, m->env_len,
                            inc_k->dD, fs->omega, inc_tol, nthreads, inc_k->dK);
#pragma omp simd
                        for (int64_t i = 0; i < nn; i++) ex_lr[i] = Klp[i] + inc_k->dK[i];
                    } else {
                        memcpy(ex_lr, Klp, (size_t)nn * sizeof(double));
                    }
                    memcpy(Klp, ex_lr, (size_t)nn * sizeof(double));
                }
                memcpy(inc_k->D + s * nn, Ds, (size_t)nn * sizeof(double));
                memcpy(Kp, ex, (size_t)nn * sizeof(double));
                inc_k->steps[s]++;
            } else {
                const double full_tol = base_ctol;
                const int use_mo = (it > 0 && !used_damp && C_d && nel[s] > 0 && nel[s] <= nmo
                    && (!used_fermi || occ_vec != NULL));
                double *c_occ_s = NULL;
                int64_t no_eff = nel[s];
                double mo_occ = occ;
                const gdft_mark cmark = gdft_arena_mark();
                if (use_mo) {
                    if (used_fermi && occ_vec) {
                        no_eff = scf_count_active_occ(nmo, occ_vec + s * nmo);
                        mo_occ = 1.0;
                    }
                    if (no_eff > 0 && no_eff <= nmo)
                        c_occ_s = gdft_take((size_t)(n * no_eff) * sizeof(double));
                    if (c_occ_s) {
                        const double *Cs = C_d + s * nn;
                        if (used_fermi && occ_vec) {
                            scf_pack_active_occ(n, nmo, Cs, occ_vec + s * nmo, no_eff, c_occ_s);
                        } else {
                            for (int64_t mu = 0; mu < n; mu++)
                                memcpy(c_occ_s + mu * no_eff, Cs + mu * nmo, (size_t)no_eff * sizeof(double));
                        }
                    }
                }
                if (fs->hyb_x != 0.0) {
                    if (c_occ_s)
                        status |= gdft_cosx_ex_mo(cosx, bl, job->ci, &cosx_grid->xc_grid,
                            m->atm, m->natm, m->bas, m->nbas, m->env, m->env_len,
                            c_occ_s, no_eff, mo_occ, 0.0, full_tol, nthreads, ex);
                    else
                        status |= gdft_cosx_ex_tol(cosx, bl, job->ci, &cosx_grid->xc_grid,
                            m->atm, m->natm, m->bas, m->nbas, m->env, m->env_len,
                            Ds, 0.0, full_tol, nthreads, ex);
                } else {
                    memset(ex, 0, (size_t)nn * sizeof(double));
                }
                if (has_lr) {
                    if (c_occ_s)
                        status |= gdft_cosx_ex_mo(cosx, bl, job->ci, &cosx_grid->xc_grid,
                            m->atm, m->natm, m->bas, m->nbas, m->env, m->env_len,
                            c_occ_s, no_eff, mo_occ, fs->omega, full_tol, nthreads, ex_lr);
                    else
                        status |= gdft_cosx_ex_tol(cosx, bl, job->ci, &cosx_grid->xc_grid,
                            m->atm, m->natm, m->bas, m->nbas, m->env, m->env_len,
                            Ds, fs->omega, full_tol, nthreads, ex_lr);
                }
                gdft_arena_free(cmark);
                if (inc_k && inc_k->D && inc_k->K) {
                    memcpy(inc_k->D + s * nn, Ds, (size_t)nn * sizeof(double));
                    memcpy(inc_k->K + s * nn, ex, (size_t)nn * sizeof(double));
                    if (has_lr && inc_k->K_lr)
                        memcpy(inc_k->K_lr + s * nn, ex_lr, (size_t)nn * sizeof(double));
                    inc_k->valid[s] = 1;
                    inc_k->steps[s] = 0;
                    inc_k->base_norm[s] = ddk > 0.0 ? ddk : 1.0;
                }
            }
        }
    } else if (has_hyb) {
        (void)occ; (void)nmo; (void)C_d; (void)X_d; (void)SX_d;
        const int has_lr = (jk_lr && dfb_lr);
        for (int s = 0; s < ns; s++) {
            if (it > 0) {
                const int64_t lim = !used_damp ? ((used_fermi && occ_vec) ? scf_count_active_occ(nmo, occ_vec + s * nmo) : nel[s]) : n;
                build_df_chol_occ(n, D_d + s * nn, lim, df_occ + s * nn, &df_no[s]);
            }
        }
        const int64_t df_chunk = 32;
        if (ns == 2) {
            if (fs->hyb_x != 0.0)
                status |= gdft_df_ex_pair_store(bl, dctx->nfit, n, df_no[0], df_no[1], dfb, df_occ, df_occ + nn,
                    df_chunk, nthreads, jk_d + nn, jk_d + 2 * nn);
            else
                memset(jk_d + nn, 0, (size_t)(2 * nn) * sizeof(double));
            if (has_lr)
                status |= gdft_df_ex_pair_store(bl, dctx_lr->nfit, n, df_no[0], df_no[1], dfb_lr, df_occ, df_occ + nn,
                    df_chunk, nthreads, jk_lr, jk_lr + nn);
        } else {
            double *ex = jk_d + nn;
            if (df_no[0] && fs->hyb_x != 0.0)
                status |= gdft_df_ex_f_store(bl, dctx->nfit, n, df_no[0], dfb, df_occ, df_chunk, nthreads, ex);
            else
                memset(ex, 0, (size_t)nn * sizeof(double));
            if (has_lr) {
                if (df_no[0])
                    status |= gdft_df_ex_f_store(bl, dctx_lr->nfit, n, df_no[0], dfb_lr, df_occ, df_chunk, nthreads, jk_lr);
                else
                    memset(jk_lr, 0, (size_t)nn * sizeof(double));
            }
        }
    }
    return status;
}

int gdft_xc_vpot_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid, const gdft_xcfun *restrict xc,
    const gdft_blas *restrict blas, int64_t nspin, int level, const double *dens, const double *const *occ_ptrs,
    const int64_t *restrict nocc, double dens_cut, int nthreads, double *vpot, double *tot);
typedef struct gdft_xc_inc {
    int valid;
    int steps;
    int nspin;
    int level;
    int64_t n;
    int64_t npt;
    int64_t nblk;
    double *d_prev;
    double *v_prev;
    double *wv0_prev;
    double *wvg_prev;
    double *wvt_prev;
    double *blk_exc;
    double *blk_nel;
    double *blk_pmax;
    double *blk_dd;
} gdft_xc_inc;
int gdft_xc_vpot_inc_cut(const gdft_xcbas *restrict basis, const gdft_xcgrid *restrict grid,
    const gdft_xcfun *restrict xc, const gdft_blas *restrict blas, int64_t nspin, int level,
    const double *dens, const double *const *occ_ptrs, const int64_t *restrict nocc, double dens_cut,
    int inc_max, gdft_xc_inc *inc, int nthreads, double *vpot, double *tot);

static void scf_xc_inc_bind(gdft_xc_inc *inc, int ns, int level, int64_t n, const gdft_grid *g) {
    memset(inc, 0, sizeof(*inc));
    if (!g || g->xc_grid.nblk <= 0)
        return;
    const int64_t nblk = g->xc_grid.nblk;
    const int64_t npt = g->xc_grid.blks[nblk];
    if (npt <= 0)
        return;
    inc->d_prev = gdft_take((size_t)(ns * n * n) * sizeof(double));
    inc->v_prev = gdft_take((size_t)(ns * n * n) * sizeof(double));
    inc->wv0_prev = gdft_take((size_t)(ns * npt) * sizeof(double));
    inc->blk_exc = gdft_take((size_t)nblk * sizeof(double));
    inc->blk_nel = gdft_take((size_t)nblk * sizeof(double));
    inc->blk_pmax = gdft_take((size_t)nblk * sizeof(double));
    inc->blk_dd = gdft_take_zeros((size_t)nblk * sizeof(double));
    if (level >= 1)
        inc->wvg_prev = gdft_take((size_t)(ns * 3 * npt) * sizeof(double));
    if (level == 2)
        inc->wvt_prev = gdft_take((size_t)(ns * npt) * sizeof(double));
    if (!inc->d_prev || !inc->v_prev || !inc->wv0_prev || !inc->blk_exc || !inc->blk_nel || !inc->blk_pmax || !inc->blk_dd
        || (level >= 1 && !inc->wvg_prev) || (level == 2 && !inc->wvt_prev))
        memset(inc, 0, sizeof(*inc));
}
int gdft_xc_vpot_sym_cut(const void *restrict basis_v, const void *restrict grid_v, const void *restrict xc_v,
    const void *restrict blas_v, int64_t nspin, int level, const double *restrict dens, const double *const *restrict occ,
    const int64_t *restrict nocc, double dens_cut, int nirr, const int *restrict atm_orbit, const int *restrict rep_atm,
    const int *restrict orb_mult, const int64_t *restrict ao_perm, const signed char *restrict ao_sign, int nthreads,
    double *restrict vpot, double *restrict tot);

/* Evaluate DFT exchange-correlation potential Vxc and energy Exc. */
static int scf_build_vxc(const gdft_mol *m, const gdft_grid *grid, const gdft_func *fs,
    const gdft_blas *bl, const gdft_soao *soao, int it, int ns, int64_t n, int64_t nmo,
    const int64_t nel[2], double occ, double dens_cut, int used_fermi, int used_damp, int nthreads,
    const double *C_d, const double *occ_vec, const double *D_d, double *C_occ, gdft_xc_inc *xc_inc,
    int inc_max, double *vxc_d, double *exc_out) {
    const int64_t nn = n * n;
    *exc_out = 0.0;
    if (!fs->is_dft) {
        memset(vxc_d, 0, (size_t)(ns * nn) * sizeof(double));
        return 0;
    }
    const gdft_mark vmk = gdft_arena_mark();
    int by_occ = (it > 0 && nel[ns - 1] > 0 && !used_damp && (!used_fermi || occ_vec != NULL));
    int64_t no_eff[2] = { nel[0], nel[1] };
    const double *occ_ptrs[2] = { C_occ, C_occ + n * m->nocc };
    if (by_occ && used_fermi && occ_vec) {
        no_eff[0] = scf_count_active_occ(nmo, occ_vec);
        no_eff[1] = ns == 2 ? scf_count_active_occ(nmo, occ_vec + nmo) : 0;
        const int64_t tot_c = no_eff[0] + (ns == 2 ? no_eff[1] : 0);
        int64_t max_na = n;
        if (grid && grid->xc_grid.nblk > 0 && grid->xc_grid.act) {
            max_na = 0;
            for (int64_t b = 0; b < grid->xc_grid.nblk; b++)
                if (grid->xc_grid.act[b] > max_na) max_na = grid->xc_grid.act[b];
        }
        const int fit_xc = (ns == 1 ? no_eff[0] <= max_na : tot_c <= max_na);
        double *act = (fit_xc && tot_c > 0 && no_eff[ns - 1] > 0)
            ? gdft_take((size_t)(n * tot_c) * sizeof(double)) : NULL;
        if (act) {
            scf_pack_active_occ(n, nmo, C_d, occ_vec, no_eff[0], act);
            occ_ptrs[0] = act;
            if (ns == 2) {
                scf_pack_active_occ(n, nmo, C_d + nn, occ_vec + nmo, no_eff[1], act + n * no_eff[0]);
                occ_ptrs[1] = act + n * no_eff[0];
            }
        } else {
            by_occ = 0;
        }
    } else if (by_occ) {
        const double sw = sqrt(occ);
        for (int s = 0; s < ns; s++) {
            const double *Cs = C_d + s * nn;
            double *dst = C_occ + s * n * m->nocc;
            for (int64_t r = 0; r < n; r++)
                for (int64_t col = 0; col < nel[s]; col++)
                    dst[r * nel[s] + col] = sw * Cs[r * nmo + col];
        }
    }
    double tot[2] = { 0.0, 0.0 };
    int rc;
    int sym_vxc = (soao->nirr > 1 && soao->atm_orbit && soao->rep_atm && soao->orb_mult);
    for (int s = 0; sym_vxc && ns == 2 && s < ns; s++)
        sym_vxc = soao_mat_is_sym(soao, D_d + s * nn);
    if (sym_vxc) {
        rc = gdft_xc_vpot_sym_cut(&m->xc_basis, &grid->xc_grid, &fs->xc, bl, ns, fs->level, D_d,
            by_occ ? occ_ptrs : NULL, no_eff, dens_cut, soao->nirr, soao->atm_orbit, soao->rep_atm, soao->orb_mult,
            soao->ao_perm, soao->ao_sign, nthreads, vxc_d, tot);
    } else if (xc_inc) {
        rc = gdft_xc_vpot_inc_cut(&m->xc_basis, &grid->xc_grid, &fs->xc, bl, ns, fs->level, D_d,
            by_occ ? occ_ptrs : NULL, no_eff, dens_cut, inc_max, xc_inc, nthreads, vxc_d, tot);
    } else {
        rc = gdft_xc_vpot_cut(&m->xc_basis, &grid->xc_grid, &fs->xc, bl, ns, fs->level, D_d,
            by_occ ? occ_ptrs : NULL, no_eff, dens_cut, nthreads, vxc_d, tot);
    }
    gdft_arena_free(vmk);
    *exc_out = tot[0];
    return rc;
}

/* Assemble AO Fock matrices, total energy, and Lowdin/MO Pulay orbital gradient. */
static double scf_assemble_fock(const gdft_blas *bl, const gdft_func *fs, int it, int ns, int rohf,
    int64_t n, int64_t nmo, const int64_t nel[2], double occ, int used_fermi, int used_damp,
    double exc_val, double enuc, double e_solv, const double *H_d, const double *S_d,
    const double *X_d, const double *SX_d, const double *C_d, const double *D_d,
    const double *jk_d, const double *jk_lr, const double *vxc_d, const double *v_solv,
    double *F_d, double *eps_d, double *T1_d, double *T2_d, double *M_d, double *A_d,
    double *B_d, double *err_d, double *e_tot_out) {
    const int64_t nn = n * n;
    const double kfac = (ns == 1 ? 0.5 : 1.0) * fs->hyb_x;
    const double kfac_lr = (ns == 1 ? 0.5 : 1.0) * fs->hyb_lr;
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
            Fs[i] = hv + jv - kfac * kv - kfac_lr * klv + Vs[i] + (v_solv ? v_solv[i] : 0.0);
            tr_h += dv * hv;
            tr_j += dv * jv;
            tr_k += dv * kv;
            tr_klr += dv * klv;
        }
    }
    *e_tot_out = tr_h + 0.5 * tr_j - 0.5 * kfac * tr_k - 0.5 * kfac_lr * tr_klr + exc_val + enuc + e_solv;
    if (rohf) {
        if (it == 0) {
            for (int64_t i = 0; i < nn; i++)
                F_d[i] = 0.5 * (F_d[i] + F_d[nn + i]);
            return 2.0 * scf_grad_d(bl, n, nmo, nel[0], 1.0, 0, F_d, D_d, C_d, X_d, SX_d,
                T1_d, T2_d, M_d, A_d, B_d, err_d);
        }
        return 2.0 * rohf_fock_d(bl, n, nmo, nel[0], nel[1], F_d, F_d + nn, C_d, S_d, X_d,
            T1_d, T2_d, M_d, A_d, eps_d, eps_d + n, err_d);
    }
    double max_err = 0.0;
    for (int s = 0; s < ns; s++) {
        const double one = (double)ns * scf_grad_d(bl, n, nmo, nel[s], occ,
            it > 0 && !used_fermi && !used_damp, F_d + s * nn, D_d + s * nn, C_d + s * nn,
            X_d, SX_d, T1_d, T2_d, M_d, A_d, B_d, err_d + s * nmo * nmo);
        if (one > max_err)
            max_err = one;
    }
    return max_err;
}

/* Apply level shift, diagonalize Fock, build density, and apply initial orbital alter/mix. */
static void scf_step_density(const gdft_blas *bl, const gdft_job *job, const gdft_soao *soao,
    int it, int ns, int rohf, int64_t n, int64_t nmo, int64_t nocc_max, const int64_t nel[2],
    double occ, double shift, const double *S_d, const double *X_d, double *F_d, double *C_d,
    double *eps_d, double *occ_vec, double *D_d, double *T1_d, double *T2_d, int64_t *occ_idx, double *occ_wt_d,
    double *fac_d, scf_diis_t *diis, double *gap_cur, int *used_fermi, double *e_ent_out) {
    const int64_t nn = n * n;
    if (rohf) {
        if (shift > 0.0 && nel[0] > 0) {
            for (int64_t i = 0; i < nn; i++)
                T2_d[i] = 0.5 * (D_d[i] + D_d[nn + i]);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_d, n, T2_d, n, 0.0, T1_d, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -shift, T1_d, n, S_d, n, 1.0, F_d, n);
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                F_d[i] += shift * S_d[i];
        }
        gdft_scf_diag_d(bl, 1, n, nmo, F_d, X_d, C_d, eps_d);
        memcpy(C_d + nn, C_d, (size_t)nn * sizeof(double));
        memcpy(eps_d + n, eps_d, (size_t)n * sizeof(double));
        double g_ro = 1e9;
        if (nel[0] > 0 && nel[0] < nmo && eps_d[nel[0]] - eps_d[nel[0] - 1] < g_ro)
            g_ro = eps_d[nel[0]] - eps_d[nel[0] - 1];
        if (nel[1] > 0 && nel[1] < nmo && eps_d[nel[1]] - eps_d[nel[1] - 1] < g_ro)
            g_ro = eps_d[nel[1]] - eps_d[nel[1] - 1];
        if (g_ro < 1e8)
            *gap_cur = g_ro;
        for (int s = 0; s < 2; s++)
            gdft_scf_dens_d(bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
        *used_fermi = 0;
    } else {
        double g_min = 1e9, ts_sum = 0.0;
        *used_fermi = 0;
        if (e_ent_out)
            *e_ent_out = 0.0;
        for (int s = 0; s < ns; s++) {
            if (shift > 0.0 && nel[s] > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_d, n, D_d + s * nn, n, 0.0, T1_d, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -shift / occ, T1_d, n, S_d, n, 1.0, F_d + s * nn, n);
#pragma omp simd
                for (int64_t i = 0; i < nn; i++)
                    F_d[s * nn + i] += shift * S_d[i];
            }
            if (soao->nirr > 1 && (ns == 1 || soao_mat_is_sym(soao, F_d + s * nn)))
                gdft_scf_diag_soao_d(bl, n, nmo, F_d + s * nn, X_d, soao->nirr, soao->mo_off, soao->mo_n,
                    C_d + s * nn, eps_d + s * n);
            else
                gdft_scf_diag_d(bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
            if (nel[s] > 0 && nel[s] < nmo) {
                const double gs = eps_d[s * n + nel[s]] - eps_d[s * n + nel[s] - 1] - shift;
                if (gs < g_min)
                    g_min = gs;
            }
            if (job->scf_fermi > 0.0 && nel[s] > 0 && nel[s] < nmo) {
                int64_t fcnt = 0;
                double ts_s = 0.0;
                if (occ_vec) {
                    double *fv = occ_vec + s * nmo;
                    fermi_occ_vec_d(nmo, nel[s], occ, job->scf_fermi, eps_d + s * n, fv, &ts_s);
                    for (int64_t k = 0; k < nmo; k++) {
                        if (fv[k] > 1.0e-12) {
                            occ_idx[fcnt] = k;
                            occ_wt_d[fcnt] = sqrt(fv[k]);
                            fcnt++;
                        }
                    }
                } else {
                    fermi_occ_d(nmo, nel[s], occ, job->scf_fermi, eps_d + s * n, occ_idx, occ_wt_d, &fcnt, &ts_s);
                }
                ts_sum += ts_s;
                gdft_scf_dens_d(bl, n, nmo, fcnt, C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
                for (int64_t i = 0; i < nocc_max; i++) {
                    occ_idx[i] = i;
                    occ_wt_d[i] = sqrt(occ);
                }
                *used_fermi = 1;
            } else {
                if (occ_vec) {
                    for (int64_t k = 0; k < nmo; k++)
                        occ_vec[s * nmo + k] = (k < nel[s]) ? occ : 0.0;
                }
                gdft_scf_dens_d(bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
            }
        }
        if (g_min < 1e8)
            *gap_cur = g_min;
        if (e_ent_out)
            *e_ent_out = ts_sum;
    }
    if (it == 0 && (job->n_alter > 0 || job->guess_mix)) {
        int dirty[2] = { 0, 0 };
        for (int k = 0; k < job->n_alter && job->guess_alter; k++) {
            const int s = job->guess_alter[3 * k];
            const int64_t a = job->guess_alter[3 * k + 1], b = job->guess_alter[3 * k + 2];
            if (s >= 0 && s < ns && a >= 0 && a < nmo && b >= 0 && b < nmo && a != b) {
                double *Cs = C_d + s * nn, *es = eps_d + s * n;
                for (int64_t r = 0; r < n; r++) {
                    const double t = Cs[r * nmo + a];
                    Cs[r * nmo + a] = Cs[r * nmo + b];
                    Cs[r * nmo + b] = t;
                }
                const double te = es[a];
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
                gdft_scf_dens_d(bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
        if (dirty[0] || dirty[1])
            scf_diis_reset(diis);
    }
}

static int scf_setup_orth(const gdft_mol *m, const gdft_job *job, const gdft_blas *bl,
    const double *S_d, const double *H_d, double *schwarz, double *X_d,
    gdft_soao *soao, int64_t *nmo_out, double edge[2]) {
    const gdft_cint *ci = job->ci;
    const int64_t n = m->nao;
    const int64_t npairs = (int64_t)m->nbas * (m->nbas + 1) / 2;
    const int64_t w2 = gdft_query_work(ci->eri, 4, m->atm, m->natm, m->bas, m->nbas, m->env);
    const gdft_mark smark = gdft_arena_mark();
    int64_t *sh0 = gdft_take((size_t)npairs * sizeof(int64_t));
    int64_t *sh1 = gdft_take((size_t)npairs * sizeof(int64_t));
    int status = (!schwarz || !sh0 || !sh1) ? -1 : 0;
    if (!status) {
        gdft_sh_pairs(0, m->nbas, sh0, sh1);
        gdft_schwarz(ci->eri, 0, w2, schwarz, m->ao_offs, sh0, sh1, npairs, m->nbas, m->atm, m->natm,
            m->bas, m->nbas, m->env, job->nthreads);
    }
    gdft_arena_free(smark);
    if (status)
        return status;
    const double orth_tol = job->int_basistransform > 0.0 ? job->int_basistransform : 1e-7;
    if (!job->nosymm && !job->nchg && job->efield[0] == 0.0 && job->efield[1] == 0.0 && job->efield[2] == 0.0)
        gdft_pg_soao_build(m->natm, m->sym_z, m->xyz_f, m->nbas, m->bas, m->ao_offs, n, 0, S_d, bl, GDFT_PG_TOL, soao);
    if (soao->nirr > 1 && !soao_mat_is_sym(soao, H_d))
        gdft_pg_soao_free(soao);
    *nmo_out = soao->nirr > 1
        ? gdft_scf_orth_soao_d(bl, n, S_d, orth_tol, soao->nirr, soao->blk_off, soao->blk_n, soao->U_so, X_d,
            soao->mo_off, soao->mo_n, edge)
        : gdft_scf_orth_d(bl, n, S_d, orth_tol, X_d, edge);
    return 0;
}

typedef struct {
    gdft_dfit dctx, dctx_lr, dctx_ri;
    gdft_grid *cosx_grid;
    gdft_cosx *cosx;
    gdft_df_store *dfb, *dfb_lr;
    double *jk_lr, *df_occ;
    void *ref;
    struct gdft_solv *solv;
    double *v_solv, *v_prev;
    double e_prev_s;
    int has_prev_s;
    int64_t df_no[2];
    gdft_tbls tbls;
} scf_jk_env_t;

static int scf_setup_jk(const gdft_mol *mp, const gdft_job *job, const gdft_blas *bl, const gdft_func *fs,
    int allow_cosx, const double *S_d, const double *schwarz, const double *D_d, scf_jk_env_t *e) {
    const int64_t n = mp->nao, nn = n * n;
    const int ns = mp->nspin, nthreads = job->nthreads;
    const int has_hyb = (fs->hyb_x != 0.0 || fs->hyb_lr != 0.0);
    int status = 0;
    if (allow_cosx && job->cosx && has_hyb && !job->ref) {
        e->cosx_grid = calloc(1, sizeof(gdft_grid));
        e->cosx = calloc(1, sizeof(gdft_cosx));
        if (!e->cosx_grid || !e->cosx) {
            free(e->cosx_grid); free(e->cosx);
            e->cosx_grid = NULL; e->cosx = NULL;
            return -1;
        }
        const double cosx_tol = job->int_acc2e > 0.0 ? job->int_acc2e
            : (job->cosx_screen_tol > 0.0 ? job->cosx_screen_tol : gdft_cosx_pair_tol(job));
        gdft_grid_cosx_init(e->cosx_grid, mp, nthreads);
        if (gdft_cosx_init(e->cosx, bl, job->ci, &mp->xc_basis, &e->cosx_grid->xc_grid,
                mp->atm, mp->natm, mp->bas, mp->nbas, mp->env, mp->ao_offs, schwarz, S_d, nthreads, cosx_tol) != 0) {
            gdft_cosx_free(e->cosx); gdft_grid_free(e->cosx_grid);
            free(e->cosx); free(e->cosx_grid);
            e->cosx = NULL; e->cosx_grid = NULL;
            return -1;
        }
    }
    const int pack_df = (e->cosx != NULL) && !job->post_hf && fs->mp2_wt == 0.0;
    e->dfb = !job->ref ? (pack_df ? gdft_dfit_init(&e->dctx, job, mp, schwarz, &(gdft_dfit_opts) { .mode = GDFT_DFIT_PACK }) : gdft_dfit_init(&e->dctx, job, mp, schwarz, NULL)) : NULL;
    e->dfb_lr = (!job->ref && !e->cosx && fs->hyb_lr != 0.0 && fs->omega > 0.0)
        ? gdft_dfit_init(&e->dctx_lr, job, mp, schwarz, &(gdft_dfit_opts) { .omega = fs->omega }) : NULL;
    e->tbls = (gdft_tbls) { mp->natm, mp->nbas, n, mp->atm, mp->bas, mp->env, mp->ao_offs, mp->sh_atm };
    e->ref = job->ref ? job->ref->open(&e->tbls, job->ci, schwarz, fs->is_dft, nthreads) : NULL;
    if (!e->dfb && !e->ref)
        return -1;
    if (job->eps > 1.0) {
        e->solv = gdft_solv_open(job, mp);
        e->v_solv = gdft_take((size_t)nn * sizeof(double));
        e->v_prev = gdft_take((size_t)nn * sizeof(double));
        if (!e->solv || !e->v_solv || !e->v_prev)
            return -1;
    }
    e->jk_lr = (e->dfb_lr || (e->cosx && fs->hyb_lr != 0.0 && fs->omega > 0.0))
        ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL;
    e->df_occ = (e->dfb && has_hyb && !e->cosx) ? gdft_take((size_t)(ns * nn) * sizeof(double)) : NULL;
    e->df_no[0] = mp->nel[0];
    e->df_no[1] = mp->nel[1];
    if (e->df_occ)
        for (int s = 0; s < ns; s++)
            build_df_chol_occ(n, D_d + s * nn, n, e->df_occ + s * nn, &e->df_no[s]);
    return status;
}

static int scf_eval_solv(const gdft_mol *m, const gdft_job *job, scf_jk_env_t *e,
    int it, const double *Dt_d, double *e_solv) {
    if (!e->solv) {
        *e_solv = 0.0;
        return 0;
    }
    const int64_t nn = m->nao * m->nao;
    const int st = gdft_solv_fock(e->solv, m, Dt_d, e->v_solv, e_solv);
    double dq = 1.0, dp = 1.0;
    if (e->has_prev_s) {
        dq = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            const double d = fabs(e->v_solv[i] - e->v_prev[i]);
            if (d > dq)
                dq = d;
        }
        dp = fabs(*e_solv - e->e_prev_s);
    }
    GDFT_COUNTER("scf_extit", gdft_solv_extit_done(it, job->solv_maxextit, dq, job->solv_qconv, dp, job->solv_pdens) ? 1.0 : 0.0);
    memcpy(e->v_prev, e->v_solv, (size_t)nn * sizeof(double));
    e->e_prev_s = *e_solv;
    e->has_prev_s = 1;
    return st;
}

static int scf_promote_grid(const gdft_mol *m, const gdft_grid *grid, gdft_grid *cgrid, const gdft_job *job,
    const gdft_func *fs, const gdft_blas *bl, const gdft_soao *soao, int it, int ns, int rohf, int ns_fock,
    int64_t n, int64_t nmo, const int64_t nel[2], double occ, int used_fermi, int used_damp, double enuc,
    double e_solv, const double *H_d, const double *S_d, const double *X_d, const double *SX_d,
    const double *C_d, const double *occ_vec, const double *D_d, const double *jk_d, const double *jk_lr, const double *v_solv,
    double *C_occ, double *vxc_d, double *F_d, double *eps_d, double *T1_d, double *T2_d, double *M_d,
    double *A_d, double *B_d, double *err_d, scf_diis_t *diis, gdft_xc_inc *xc_inc, gdft_res *res, double *mark,
    double *exc_val, double *e_tot, double *max_err, double *e_prev, double *err_prev) {
    const int64_t nn = n * n;
    const gdft_mark pmark = gdft_arena_mark();
    double *f_old = gdft_take((size_t)(ns_fock * nn) * sizeof(double));
    double *e_old = gdft_take((size_t)(ns_fock * nmo * nmo) * sizeof(double));
    if (f_old && e_old) {
        memcpy(f_old, F_d, (size_t)(ns_fock * nn) * sizeof(double));
        memcpy(e_old, err_d, (size_t)(ns_fock * nmo * nmo) * sizeof(double));
    }
    gdft_grid_free(cgrid);
    lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
    const int st = scf_build_vxc(m, grid, fs, bl, soao, it, ns, n, nmo, nel, occ, job->xc_dens_cut,
        used_fermi, used_damp, job->nthreads, C_d, occ_vec, D_d, C_occ, xc_inc, job->scf_inc_max, vxc_d, exc_val);
    lap_stage(res->stage_ms, GDFT_ST_XC, mark);
    *max_err = scf_assemble_fock(bl, fs, it, ns, rohf, n, nmo, nel, occ, used_fermi, used_damp,
        *exc_val, enuc, e_solv, H_d, S_d, X_d, SX_d, C_d, D_d, jk_d, jk_lr, vxc_d, v_solv,
        F_d, eps_d, T1_d, T2_d, M_d, A_d, B_d, err_d, e_tot);
    if (f_old && e_old && diis->cnt > 0) {
        scf_diis_trim(diis, job->scf_grid_diis_keep);
#pragma omp simd
        for (int64_t k = 0; k < ns_fock * nn; k++)
            f_old[k] = F_d[k] - f_old[k];
#pragma omp simd
        for (int64_t k = 0; k < ns_fock * nmo * nmo; k++)
            e_old[k] = err_d[k] - e_old[k];
        scf_diis_shift(diis, f_old, e_old);
    } else {
        scf_diis_reset(diis);
    }
    gdft_arena_free(pmark);
    *e_prev = 0.0;
    *err_prev = 1e30;
    return st;
}

static int scf_finish_conv(const gdft_mol *m, const gdft_job *job, const gdft_blas *bl, const gdft_func *fs,
    const gdft_soao *soao, scf_jk_env_t *jk, int it, int ns, int rohf, int64_t n, int64_t nmo,
    const int64_t nel[2], double occ, int used_damp, int used_fermi, double exc_val, double enuc, double e_solv,
    const double *H_d, const double *S_d, const double *X_d, const double *SX_d, const double *occ_vec, const double *D_d,
    const double *Dt_d, const double *vxc_d, double *C_d, double *F_d, double *eps_d, double *T1_d, double *T2_d,
    double *M_d, double *A_d, double *B_d, double *err_d, double *jk_d, scf_inc_j_t *inc, scf_inc_k_t *inc_k,
    int *cosx_final, double *e_tot) {
    const int64_t nn = n * n;
    int status = 0;
    if (jk->cosx && jk->cosx_grid && !*cosx_final) {
        gdft_grid_free(jk->cosx_grid);
        memset(jk->cosx_grid, 0, sizeof(*jk->cosx_grid));
        gdft_grid_cosx_final_init(jk->cosx_grid, m, job->nthreads);
        if (gdft_cosx_regrid(jk->cosx, bl, &jk->cosx_grid->xc_grid, S_d, job->nthreads) != 0)
            return -1;
        *cosx_final = 1;
        inc_k->valid[0] = inc_k->valid[1] = 0;
        status |= scf_build_jk(bl, job, m, fs, &jk->dctx, &jk->dctx_lr, jk->dfb, jk->dfb_lr, jk->cosx_grid, jk->cosx,
            jk->ref, it, ns, n, nmo, nel, occ, used_damp, used_fermi, X_d, SX_d, C_d, occ_vec, D_d, Dt_d,
            jk->df_occ, jk->df_no, inc, inc_k, jk_d, jk->jk_lr);
        (void)scf_assemble_fock(bl, fs, it, ns, rohf, n, nmo, nel, occ, used_fermi, used_damp,
            exc_val, enuc, e_solv, H_d, S_d, X_d, SX_d, C_d, D_d, jk_d, jk->jk_lr, vxc_d, jk->solv ? jk->v_solv : NULL,
            F_d, eps_d, T1_d, T2_d, M_d, A_d, B_d, err_d, e_tot);
    }
    if (!rohf) {
        for (int s = 0; s < ns; s++) {
            if (soao->nirr > 1 && (ns == 1 || soao_mat_is_sym(soao, F_d + s * nn)))
                gdft_scf_diag_soao_d(bl, n, nmo, F_d + s * nn, X_d, soao->nirr, soao->mo_off, soao->mo_n,
                    C_d + s * nn, eps_d + s * n);
            else
                gdft_scf_diag_d(bl, 1, n, nmo, F_d + s * nn, X_d, C_d + s * nn, eps_d + s * n);
        }
    }
    return status;
}


enum { SCF_LBFGS_M = 20, SCF_FERMI_MARGIN = 4 };
static const double _SCF_SOSCF_H0_MIN = 0.05;
static const double _SCF_SOSCF_TRUST_INIT = 0.15;
static const double _SCF_SOSCF_TRUST_MAX = 0.35;
static const double _SCF_SOSCF_TRUST_MIN = 1.0e-5;
static const double _SCF_SOSCF_ARMIJO_C1 = 1.0e-4;
static const double _SCF_SOSCF_OCC_FLOOR = 1.0e-4;
static const double _SCF_SOSCF_Z_SCALE = 4.0;
static const double _SCF_SOSCF_POLISH_TOL = 1.0e-5;
static const double _SCF_FERMI_WIN = 16.0;

typedef struct {
    int active;
    int stall;
    int hist;
    int has_prev;
    int bad;
    int fermi_mode;
    int64_t dim;
    int64_t dim_k;
    int64_t dim_z;
    int64_t n_lo[2];
    int64_t n_hi[2];
    double err_best;
    double occ_err;
    double e_prev;
    double e_try_prev;
    double alpha;
    double alpha_prev;
    double trust;
    double *g_cur;
    double *g_prev;
    double *h0;
    double *h0_prev;
    double *dir;
    double *step;
    double *C_prev;
    double *f_occ;
    double *f_prev;
    double *z_occ;
    double *z_prev;
    double *s_hist[SCF_LBFGS_M];
    double *y_hist[SCF_LBFGS_M];
    double rho[SCF_LBFGS_M];
} scf_soscf_t;

static void scf_soscf_reset(scf_soscf_t *so) {
    so->active = 0;
    so->stall = 0;
    so->hist = 0;
    so->has_prev = 0;
    so->bad = 0;
    so->err_best = 1.0e30;
    so->occ_err = 0.0;
    so->e_prev = 0.0;
    so->e_try_prev = 0.0;
    so->alpha = 1.0;
    so->alpha_prev = 1.0;
    so->trust = _SCF_SOSCF_TRUST_INIT;
}

static int64_t scf_soscf_spin_dim(int64_t nmo, int64_t n_lo, int64_t n_hi) {
    int64_t d = 0;
    for (int64_t p = 0; p < n_hi; p++) {
        const int64_t q0 = (p + 1 > n_lo) ? (p + 1) : n_lo;
        if (q0 < nmo)
            d += nmo - q0;
    }
    return d;
}

static void scf_fermi_bounds(int64_t nmo, int64_t nel_s, double occ, double sigma,
    const double *eps_s, const double *occ_s, int64_t *lo_out, int64_t *hi_out) {
    int64_t lo = nel_s, hi = nel_s;
    if (occ_s) {
        for (int64_t k = 0; k < nmo; k++) {
            if (occ_s[k] < occ - 1.0e-10 && k < lo)
                lo = k;
            if (occ_s[k] > 1.0e-10 && k + 1 > hi)
                hi = k + 1;
        }
    }
    if (eps_s && sigma > 0.0 && nel_s > 0 && nel_s < nmo) {
        const double mu_est = 0.5 * (eps_s[nel_s - 1] + eps_s[nel_s]);
        const double win = _SCF_FERMI_WIN * sigma;
        for (int64_t k = 0; k < nmo; k++) {
            if (fabs(eps_s[k] - mu_est) <= win) {
                if (k < lo) lo = k;
                if (k + 1 > hi) hi = k + 1;
            }
        }
    }
    lo = lo > SCF_FERMI_MARGIN ? lo - SCF_FERMI_MARGIN : 0;
    hi = hi + SCF_FERMI_MARGIN < nmo ? hi + SCF_FERMI_MARGIN : nmo;
    if (lo >= nel_s && nel_s > 0) lo = nel_s - 1;
    if (hi <= nel_s && nel_s < nmo) hi = nel_s + 1;
    *lo_out = lo;
    *hi_out = hi;
}

static int scf_soscf_alloc(scf_soscf_t *so, int ns, int64_t n, int64_t nmo, const int64_t nel[2],
    double occ, double sigma, const double *eps_d, const double *occ_vec, int fermi_mode) {
    int64_t n_lo[2] = { 0, 0 }, n_hi[2] = { 0, 0 };
    int64_t dim_k = 0, dim_z = 0;
    for (int s = 0; s < ns; s++) {
        if (nel[s] <= 0 || nel[s] >= nmo)
            continue;
        if (fermi_mode) {
            scf_fermi_bounds(nmo, nel[s], occ, sigma,
                eps_d ? eps_d + s * n : NULL, occ_vec ? occ_vec + s * nmo : NULL,
                &n_lo[s], &n_hi[s]);
            dim_z += n_hi[s] - n_lo[s];
        } else {
            n_lo[s] = nel[s];
            n_hi[s] = nel[s];
        }
        dim_k += scf_soscf_spin_dim(nmo, n_lo[s], n_hi[s]);
    }
    const int64_t dim = dim_k + dim_z;
    if (dim <= 0)
        return -1;
    int fits = (so->g_cur && so->fermi_mode == fermi_mode);
    for (int s = 0; fits && s < ns; s++)
        if (n_lo[s] < so->n_lo[s] || n_hi[s] > so->n_hi[s])
            fits = 0;
    if (fits)
        return 0;
    const size_t nvec = (size_t)(6 + 2 * SCF_LBFGS_M) * (size_t)dim;
    const size_t nc = (size_t)(ns * n * nmo);
    const size_t nf = (size_t)(2 * ns * nmo);
    const size_t nz = (size_t)(2 * dim_z);
    double *slab = gdft_take((nvec + nc + nf + nz) * sizeof(double));
    if (!slab)
        return -1;
    so->dim = dim;
    so->dim_k = dim_k;
    so->dim_z = dim_z;
    so->fermi_mode = fermi_mode;
    so->n_lo[0] = n_lo[0];
    so->n_lo[1] = n_lo[1];
    so->n_hi[0] = n_hi[0];
    so->n_hi[1] = n_hi[1];
    so->g_cur = slab;
    so->g_prev = slab + dim;
    so->h0 = slab + 2 * dim;
    so->h0_prev = slab + 3 * dim;
    so->dir = slab + 4 * dim;
    so->step = slab + 5 * dim;
    for (int i = 0; i < SCF_LBFGS_M; i++) {
        so->s_hist[i] = slab + (6 + 2 * i) * dim;
        so->y_hist[i] = slab + (7 + 2 * i) * dim;
    }
    so->C_prev = slab + nvec;
    so->f_occ = so->C_prev + nc;
    so->f_prev = so->f_occ + (size_t)(ns * nmo);
    so->z_occ = dim_z > 0 ? so->f_prev + (size_t)(ns * nmo) : NULL;
    so->z_prev = dim_z > 0 ? so->z_occ + (size_t)dim_z : NULL;
    return 0;
}

static double scf_sdot(const double *restrict a, const double *restrict b, int64_t n) {
    double s = 0.0;
#pragma omp simd reduction(+ : s)
    for (int64_t i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

static void scf_clamp_step(double *st, int64_t dim_k, int64_t dim_z, double trust) {
    double smax_k = 0.0, s2_k = 0.0;
    for (int64_t k = 0; k < dim_k; k++) {
        const double av = fabs(st[k]);
        if (av > smax_k) smax_k = av;
        s2_k += st[k] * st[k];
    }
    double sc = 1.0;
    if (smax_k > trust && smax_k > 0.0)
        sc = fmin(sc, trust / smax_k);
    const double snorm_k = sqrt(s2_k);
    const double tr2 = 3.0 * trust;
    if (snorm_k > tr2 && snorm_k > 0.0)
        sc = fmin(sc, tr2 / snorm_k);
    if (dim_z > 0) {
        double smax_z = 0.0;
        for (int64_t k = 0; k < dim_z; k++) {
            const double av = fabs(st[dim_k + k]);
            if (av > smax_z) smax_z = av;
        }
        const double z_lim = _SCF_SOSCF_Z_SCALE * trust;
        if (smax_z > z_lim && smax_z > 0.0)
            sc = fmin(sc, z_lim / smax_z);
    }
    if (sc < 1.0) {
        const int64_t d = dim_k + dim_z;
#pragma omp simd
        for (int64_t k = 0; k < d; k++)
            st[k] *= sc;
    }
}

/* Evaluate Fermi-Dirac occupations from dimensionless potentials z subject to exact electron count. */
static void scf_fermi_z_occ(int64_t nmo, int64_t nel_s, int64_t n_lo, int64_t n_hi,
    double occ, const double *z, double *f_s) {
    for (int64_t k = 0; k < n_lo; k++)
        f_s[k] = occ;
    for (int64_t k = n_hi; k < nmo; k++)
        f_s[k] = 0.0;
    const int64_t na = n_hi - n_lo;
    if (na <= 0)
        return;
    const double target = (double)(nel_s - n_lo);
    double zmin = z[0], zmax = z[0];
    for (int64_t j = 1; j < na; j++) {
        if (z[j] < zmin) zmin = z[j];
        if (z[j] > zmax) zmax = z[j];
    }
    double lo = zmin - 36.0, hi = zmax + 36.0;
    for (int b = 0; b < 60; b++) {
        const double mid = 0.5 * (lo + hi);
        double ne = 0.0;
        for (int64_t j = 0; j < na; j++) {
            const double x = z[j] - mid;
            ne += 1.0 / (1.0 + exp(x > 50.0 ? 50.0 : (x < -50.0 ? -50.0 : x)));
        }
        if (ne < target)
            lo = mid;
        else
            hi = mid;
    }
    const double mu = 0.5 * (lo + hi);
    for (int64_t j = 0; j < na; j++) {
        const double x = z[j] - mu;
        f_s[n_lo + j] = occ / (1.0 + exp(x > 50.0 ? 50.0 : (x < -50.0 ? -50.0 : x)));
    }
}

/* Preconditioned coupled L-BFGS direction with smooth trust-region clamping. */
static void scf_lbfgs_dir(scf_soscf_t *so) {
    const int64_t d = so->dim;
    const double *restrict g = so->g_cur;
    const double *restrict h0 = so->h0;
    double *restrict st = so->step;
    double *restrict dr = so->dir;
    if (so->has_prev) {
        double sy = 0.0, yy = 0.0, ss = 0.0;
        for (int64_t i = 0; i < d; i++) {
            const double si = st[i], yi = g[i] - so->g_prev[i];
            sy += si * yi;
            yy += yi * yi;
            ss += si * si;
        }
        if (sy > 1.0e-12 * sqrt(ss * yy)) {
            int slot = so->hist;
            if (slot == SCF_LBFGS_M) {
                double *ts = so->s_hist[0], *ty = so->y_hist[0];
                for (int i = 0; i < SCF_LBFGS_M - 1; i++) {
                    so->s_hist[i] = so->s_hist[i + 1];
                    so->y_hist[i] = so->y_hist[i + 1];
                    so->rho[i] = so->rho[i + 1];
                }
                slot = SCF_LBFGS_M - 1;
                so->s_hist[slot] = ts;
                so->y_hist[slot] = ty;
            } else {
                so->hist++;
            }
            double *restrict sh = so->s_hist[slot];
            double *restrict yh = so->y_hist[slot];
            for (int64_t i = 0; i < d; i++) {
                sh[i] = st[i];
                yh[i] = g[i] - so->g_prev[i];
            }
            so->rho[slot] = 1.0 / sy;
        } else {
            so->hist = 0;
        }
    }
    const gdft_mark mk = gdft_arena_mark();
    double *q = gdft_take((size_t)d * sizeof(double));
    double *r = gdft_take((size_t)d * sizeof(double));
    if (!q || !r) {
        gdft_arena_free(mk);
        for (int64_t i = 0; i < d; i++)
            dr[i] = -g[i] / h0[i];
        scf_clamp_step(dr, so->dim_k, so->dim_z, so->trust);
        memcpy(st, dr, (size_t)d * sizeof(double));
        return;
    }
    memcpy(q, g, (size_t)d * sizeof(double));
    double alpha[SCF_LBFGS_M];
    const int m = so->hist;
    for (int i = m - 1; i >= 0; i--) {
        alpha[i] = so->rho[i] * scf_sdot(so->s_hist[i], q, d);
        const double ai = alpha[i];
        const double *restrict yi = so->y_hist[i];
#pragma omp simd
        for (int64_t k = 0; k < d; k++)
            q[k] -= ai * yi[k];
    }
    double gamma = 1.0;
    if (m > 0) {
        const double *restrict sl = so->s_hist[m - 1];
        const double *restrict yl = so->y_hist[m - 1];
        double sy = 0.0, yhy = 0.0;
        for (int64_t k = 0; k < d; k++) {
            sy += sl[k] * yl[k];
            yhy += yl[k] * yl[k] / h0[k];
        }
        if (yhy > 0.0 && sy > 0.0)
            gamma = fmin(fmax(sy / yhy, 0.1), 2.5);
    }
#pragma omp simd
    for (int64_t k = 0; k < d; k++)
        r[k] = (gamma / h0[k]) * q[k];
    for (int i = 0; i < m; i++) {
        const double beta = so->rho[i] * scf_sdot(so->y_hist[i], r, d);
        const double diff = alpha[i] - beta;
        const double *restrict si = so->s_hist[i];
#pragma omp simd
        for (int64_t k = 0; k < d; k++)
            r[k] += diff * si[k];
    }
    if (scf_sdot(g, r, d) <= 0.0) {
        so->hist = 0;
        for (int64_t k = 0; k < d; k++)
            r[k] = g[k] / h0[k];
    }
#pragma omp simd
    for (int64_t k = 0; k < d; k++)
        dr[k] = -r[k];
    scf_clamp_step(dr, so->dim_k, so->dim_z, so->trust);
    memcpy(st, dr, (size_t)d * sizeof(double));
    gdft_arena_free(mk);
}

/* Rebuild density D_d and Mermin entropy from orbitals C_d and fractional occupations f_occ. */
static double scf_soscf_fermi_dens(const gdft_blas *bl, int ns, int64_t n, int64_t nmo, int64_t nocc_max,
    const int64_t nel[2], double occ, double sigma, const double *C_d, const double *f_occ,
    double *D_d, int64_t *occ_idx, double *occ_wt_d, double *fac_d) {
    const int64_t nn = n * n;
    double ts_sum = 0.0;
    for (int s = 0; s < ns; s++) {
        if (nel[s] <= 0 || nel[s] >= nmo)
            continue;
        const double *fs = f_occ + s * nmo;
        ts_sum += fermi_entropy_d(nmo, occ, sigma, fs);
        int64_t fcnt = 0;
        for (int64_t k = 0; k < nmo; k++) {
            if (fs[k] > 1.0e-12) {
                occ_idx[fcnt] = k;
                occ_wt_d[fcnt] = sqrt(fs[k]);
                fcnt++;
            }
        }
        gdft_scf_dens_d(bl, n, nmo, fcnt, C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
        for (int64_t i = 0; i < nocc_max; i++) {
            occ_idx[i] = i;
            occ_wt_d[i] = sqrt(occ);
        }
    }
    return ts_sum;
}

/* Apply coupled orbital rotation C = C_prev * exp(K) and occupation step z = z_prev + dz. */
static int scf_soscf_apply(const gdft_blas *bl, int ns, int64_t n, int64_t nmo, int64_t nocc_max,
    const int64_t nel[2], double occ, double sigma, scf_soscf_t *so, double *C_d, double *D_d,
    double *T1_d, double *M_d, double *A_d, int64_t *occ_idx, double *occ_wt_d, double *fac_d,
    double *e_ent_io) {
    const int64_t nn = n * n;
    int64_t off_k = 0, off_z = 0;
    for (int s = 0; s < ns; s++) {
        if (nel[s] <= 0 || nel[s] >= nmo)
            continue;
        const int64_t n_lo = so->n_lo[s], n_hi = so->n_hi[s];
        memset(M_d, 0, (size_t)(nmo * nmo) * sizeof(double));
        for (int64_t p = 0; p < n_hi; p++) {
            const int64_t q0 = (p + 1 > n_lo) ? (p + 1) : n_lo;
            for (int64_t q = q0; q < nmo; q++) {
                const double kv = so->step[off_k++];
                M_d[q * nmo + p] = kv;
                M_d[p * nmo + q] = -kv;
            }
        }
        if (gdft_skew_exp(bl, nmo, M_d, A_d) != 0)
            return -1;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0,
            so->C_prev + s * n * nmo, nmo, A_d, nmo, 0.0, T1_d, nmo);
        memcpy(C_d + s * nn, T1_d, (size_t)(n * nmo) * sizeof(double));
        if (so->fermi_mode) {
            const int64_t na = n_hi - n_lo;
            double *zs = so->z_occ + off_z;
            const double *zp = so->z_prev + off_z;
            const double *dz = so->step + so->dim_k + off_z;
            for (int64_t j = 0; j < na; j++)
                zs[j] = zp[j] + dz[j];
            scf_fermi_z_occ(nmo, nel[s], n_lo, n_hi, occ, zs, so->f_occ + s * nmo);
            off_z += na;
        } else {
            gdft_scf_dens_d(bl, n, nmo, nel[s], C_d + s * nn, occ_idx, occ_wt_d, fac_d, D_d + s * nn);
        }
    }
    if (so->fermi_mode)
        *e_ent_io = scf_soscf_fermi_dens(bl, ns, n, nmo, nocc_max, nel, occ, sigma, C_d, so->f_occ,
            D_d, occ_idx, occ_wt_d, fac_d);
    return 0;
}

/* Assemble exact analytical Mermin free-energy gradient and diagonal Hessian for coupled (K, z). */
static void scf_soscf_grad(const gdft_blas *bl, int ns, int64_t n, int64_t nmo, const int64_t nel[2],
    double occ, double sigma, const double *F_d, const double *C_d, const double *occ_vec,
    double *T1_d, double *M_d, scf_soscf_t *so) {
    const int64_t nn = n * n;
    int64_t off_k = 0, off_z = 0;
    double occ_err = 0.0;
    for (int s = 0; s < ns; s++) {
        if (nel[s] <= 0 || nel[s] >= nmo)
            continue;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, F_d + s * nn, n, C_d + s * nn, nmo, 0.0, T1_d, nmo);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, C_d + s * nn, nmo, T1_d, nmo, 0.0, M_d, nmo);
        const int64_t n_lo = so->n_lo[s], n_hi = so->n_hi[s];
        const int64_t na = n_hi - n_lo;
        double *fs = so->f_occ + s * nmo;
        if (!so->has_prev) {
            if (so->fermi_mode) {
                double *zs = so->z_occ + off_z;
                double sw_i = 0.0, smu_i = 0.0;
                for (int64_t j = 0; j < na; j++) {
                    const int64_t p = n_lo + j;
                    const double u = occ_vec ? occ_vec[s * nmo + p] / occ : (p < nel[s] ? 1.0 : 0.0);
                    if (u > 1.0e-9 && u < 1.0 - 1.0e-9) {
                        const double zj = log((1.0 - u) / u);
                        const double wj = occ * u * (1.0 - u);
                        zs[j] = zj;
                        sw_i += wj;
                        smu_i += wj * (M_d[p * nmo + p] - sigma * zj);
                    } else {
                        zs[j] = 0.0;
                    }
                }
                const double mu_ref = (sw_i > 1.0e-30) ? (smu_i / sw_i)
                    : 0.5 * (M_d[(nel[s] - 1) * nmo + (nel[s] - 1)] + M_d[nel[s] * nmo + nel[s]]);
                for (int64_t j = 0; j < na; j++) {
                    const int64_t p = n_lo + j;
                    const double u = occ_vec ? occ_vec[s * nmo + p] / occ : (p < nel[s] ? 1.0 : 0.0);
                    if (!(u > 1.0e-9 && u < 1.0 - 1.0e-9))
                        zs[j] = (M_d[p * nmo + p] - mu_ref) / sigma;
                }
                scf_fermi_z_occ(nmo, nel[s], n_lo, n_hi, occ, zs, fs);
            } else {
                for (int64_t k = 0; k < nmo; k++)
                    fs[k] = (k < nel[s]) ? occ : 0.0;
            }
        }
        const double h0_min = so->fermi_mode ? fmin(_SCF_SOSCF_H0_MIN, fmax(sigma, 1.0e-3)) : _SCF_SOSCF_H0_MIN;
        for (int64_t p = 0; p < n_hi; p++) {
            const double ep = M_d[p * nmo + p], fp = fs[p];
            const int64_t q0 = (p + 1 > n_lo) ? (p + 1) : n_lo;
            for (int64_t q = q0; q < nmo; q++) {
                const double df = fp - fs[q];
                if (fabs(df) > 1.0e-12) {
                    const double gv = 2.0 * df * M_d[q * nmo + p];
                    const double h_raw = df * (M_d[q * nmo + q] - ep);
                    so->g_cur[off_k] = gv;
                    so->h0[off_k] = 2.0 * fmax(h_raw, fmax(fabs(df), _SCF_SOSCF_OCC_FLOOR * occ) * h0_min);
                } else {
                    so->g_cur[off_k] = 0.0;
                    so->h0[off_k] = 1.0;
                }
                off_k++;
            }
        }
        if (so->fermi_mode && na > 0) {
            const double *zs = so->z_occ + off_z;
            double sum_w = 0.0, sum_wd = 0.0;
            for (int64_t j = 0; j < na; j++) {
                const int64_t p = n_lo + j;
                const double u = fs[p] / occ;
                const double wj = occ * u * (1.0 - u);
                sum_w += wj;
                sum_wd += wj * (M_d[p * nmo + p] - sigma * zs[j]);
            }
            const double d_bar = (sum_w > 1.0e-30) ? (sum_wd / sum_w) : 0.0;
            for (int64_t j = 0; j < na; j++) {
                const int64_t p = n_lo + j;
                const double u = fs[p] / occ;
                const double wj = occ * u * (1.0 - u);
                const int64_t idx = so->dim_k + off_z + j;
                const double delta = d_bar - (M_d[p * nmo + p] - sigma * zs[j]);
                const int sat_lo = (u < 1.0e-7 && delta < 0.0);
                const int sat_hi = (1.0 - u < 1.0e-7 && delta > 0.0);
                if (wj > 1.0e-10 && !sat_lo && !sat_hi) {
                    const double gz = wj * delta;
                    so->g_cur[idx] = gz;
                    so->h0[idx] = sigma * fmax(wj, _SCF_SOSCF_OCC_FLOOR * occ);
                    if (fabs(gz) > occ_err)
                        occ_err = fabs(gz);
                } else {
                    so->g_cur[idx] = 0.0;
                    so->h0[idx] = 1.0;
                }
            }
            off_z += na;
        }
    }
    so->occ_err = occ_err;
}

/* Compute exact cubic or quadratic Armijo backtracking step length on Mermin free energy A(alpha). */
static double scf_soscf_interp(int bad, double a1, double a0, double e_prev, double e1, double e0, double gs) {
    double a_new = 0.5 * a1;
    if (bad >= 2 && fabs(a1 - a0) > 1.0e-12 && a0 > 0.0 && a1 > 0.0) {
        const double f1 = e1 - e_prev - gs * a1;
        const double f0 = e0 - e_prev - gs * a0;
        const double inv = 1.0 / (a1 * a1 * a0 * a0 * (a1 - a0));
        const double ca = (a0 * a0 * f1 - a1 * a1 * f0) * inv;
        const double cb = (-a0 * a0 * a0 * f1 + a1 * a1 * a1 * f0) * inv;
        const double disc = cb * cb - 3.0 * ca * gs;
        if (fabs(ca) > 1.0e-18 && disc >= 0.0)
            a_new = (-cb + sqrt(disc)) / (3.0 * ca);
    } else {
        const double denom = 2.0 * (e1 - e_prev - gs * a1);
        if (gs < 0.0 && denom > 1.0e-15)
            a_new = -gs * a1 * a1 / denom;
    }
    return fmin(fmax(a_new, 0.1 * a1), 0.5 * a1);
}

/* Advance SCF via coupled (K, z) trust-region L-BFGS on exact Mermin free energy A = E - T*S. */
static int scf_soscf_step(const gdft_blas *bl, const gdft_job *job, int ns, int64_t n, int64_t nmo,
    int64_t nocc_max, const int64_t nel[2], double occ, double e_obj, const double *F_d, double *C_d,
    double *occ_vec, double *D_d, double *last_d, double *T1_d, double *M_d, double *A_d, int64_t *occ_idx,
    double *occ_wt_d, double *fac_d, scf_diis_t *diis, scf_soscf_t *so, int *used_fermi,
    int *used_damp, double *e_ent_io, double *rmsd_out) {
    const int64_t nn = n * n;
    const double sigma = so->fermi_mode ? job->scf_fermi : 0.0;
    const double e_noise = fmax(1.0e-9, 1.0e-11 * fabs(e_obj));
    memcpy(last_d, D_d, (size_t)(ns * nn) * sizeof(double));
    const double gs = so->has_prev ? scf_sdot(so->g_prev, so->dir, so->dim) : 0.0;
    const double armijo = so->e_prev + _SCF_SOSCF_ARMIJO_C1 * so->alpha * gs + e_noise;
    if (so->has_prev && e_obj > armijo) {
        so->bad++;
        so->trust = fmax(_SCF_SOSCF_TRUST_MIN, 0.4 * so->trust);
        if (so->bad >= 6 || so->trust <= _SCF_SOSCF_TRUST_MIN) {
            for (int s = 0; s < ns; s++)
                memcpy(C_d + s * nn, so->C_prev + s * n * nmo, (size_t)(n * nmo) * sizeof(double));
            if (occ_vec)
                memcpy(occ_vec, so->f_prev, (size_t)(ns * nmo) * sizeof(double));
            if (so->fermi_mode) {
                double ts_prev = 0.0;
                for (int s = 0; s < ns; s++)
                    ts_prev += fermi_entropy_d(nmo, occ, sigma, so->f_prev + s * nmo);
                *e_ent_io = ts_prev;
            }
            scf_soscf_reset(so);
            scf_diis_reset(diis);
            return 0;
        }
        if (so->bad == 5) {
            so->hist = 0;
            for (int64_t k = 0; k < so->dim; k++)
                so->dir[k] = -so->g_prev[k] / so->h0_prev[k];
            scf_clamp_step(so->dir, so->dim_k, so->dim_z, so->trust);
            so->alpha = 1.0;
            so->alpha_prev = 1.0;
            memcpy(so->step, so->dir, (size_t)so->dim * sizeof(double));
        } else {
            const double a_new = scf_soscf_interp(so->bad, so->alpha, so->alpha_prev,
                so->e_prev, e_obj, so->e_try_prev, gs);
            so->e_try_prev = e_obj;
            so->alpha_prev = so->alpha;
            so->alpha = a_new;
#pragma omp simd
            for (int64_t k = 0; k < so->dim; k++)
                so->step[k] = a_new * so->dir[k];
        }
        if (scf_soscf_apply(bl, ns, n, nmo, nocc_max, nel, occ, sigma, so, C_d, D_d, T1_d, M_d, A_d,
                occ_idx, occ_wt_d, fac_d, e_ent_io) != 0) {
            scf_soscf_reset(so);
            scf_diis_reset(diis);
            return 0;
        }
    } else {
        if (so->has_prev) {
            if (so->bad == 0 && e_obj < so->e_prev)
                so->trust = fmin(_SCF_SOSCF_TRUST_MAX, 1.5 * so->trust);
            so->bad = 0;
        }
        scf_soscf_grad(bl, ns, n, nmo, nel, occ, sigma, F_d, C_d, occ_vec, T1_d, M_d, so);
        scf_lbfgs_dir(so);
        for (int s = 0; s < ns; s++)
            memcpy(so->C_prev + s * n * nmo, C_d + s * nn, (size_t)(n * nmo) * sizeof(double));
        memcpy(so->f_prev, so->f_occ, (size_t)(ns * nmo) * sizeof(double));
        if (so->dim_z > 0)
            memcpy(so->z_prev, so->z_occ, (size_t)so->dim_z * sizeof(double));
        memcpy(so->g_prev, so->g_cur, (size_t)so->dim * sizeof(double));
        memcpy(so->h0_prev, so->h0, (size_t)so->dim * sizeof(double));
        so->e_prev = e_obj;
        so->e_try_prev = e_obj;
        so->alpha = 1.0;
        so->alpha_prev = 1.0;
        so->has_prev = 1;
        if (scf_soscf_apply(bl, ns, n, nmo, nocc_max, nel, occ, sigma, so, C_d, D_d, T1_d, M_d, A_d,
                occ_idx, occ_wt_d, fac_d, e_ent_io) != 0) {
            scf_soscf_reset(so);
            scf_diis_reset(diis);
            return 0;
        }
    }
    double moved = 0.0;
#pragma omp simd reduction(+ : moved)
    for (int64_t i = 0; i < ns * nn; i++)
        moved += (D_d[i] - last_d[i]) * (D_d[i] - last_d[i]);
    *rmsd_out = sqrt(moved / (double)(ns * nn));
    if (occ_vec)
        memcpy(occ_vec, so->f_occ, (size_t)(ns * nmo) * sizeof(double));
    *used_fermi = so->fermi_mode ? 1 : 0;
    *used_damp = 0;
    GDFT_COUNTER("scf_dp", *rmsd_out);
    return 1;
}

static int scf_advance_iter(const gdft_mol *m, const gdft_job *job, const gdft_blas *bl, const gdft_soao *soao,
    int it, int cold, int ns, int rohf, int64_t n, int64_t nmo, const int64_t nel[2], double occ, double dtol,
    double max_err, double e_tot, double e_last, const double *S_d, const double *X_d, double *F_d, double *C_d,
    double *eps_d, double *occ_vec, double *D_d, double *C_f, double *last_d, double *T1_d, double *T2_d, int64_t *occ_idx,
    double *occ_wt_d, double *fac_d, const double *err_d, scf_diis_t *diis, gdft_res *res,
    double *gap_cur, double *dyn_shift, int *used_fermi, int *used_damp, double *e_ent_out, double *rmsd_out) {
    const int64_t nn = n * n;
    if (!(it == 0 && cold))
        scf_diis_push(diis, F_d, err_d, D_d, e_tot);
    GDFT_COUNTER("scf_dim", (double)diis->cnt);
    const int e_up = (it >= 2 && e_last != 0.0 && e_tot > e_last + 1e-5);
    if (job->scf_diis_mode != 1 && diis->cnt >= 2) {
        const int used_adiis = scf_diis_extrap(diis, job->scf_diis_mode, max_err, e_up, F_d);
        GDFT_COUNTER("scf_dmix", (double)used_adiis);
    }
    if (it >= 1 && *gap_cur < 0.02 && max_err > 2e-2) {
        const double target_sh = *gap_cur < 0.0 ? 0.25 : 0.10;
        if (target_sh > *dyn_shift)
            *dyn_shift = target_sh;
    } else if (*dyn_shift > 0.0) {
        const double sh_floor = *gap_cur < 0.0 ? fmax(0.01, -*gap_cur + 0.005) : 0.0;
        *dyn_shift = fmax(sh_floor, 0.5 * *dyn_shift);
        if (*dyn_shift < 1e-2)
            *dyn_shift = 0.0;
    }
    const double shift = job->scf_vshift > 0.0
        ? (max_err > 10.0 * dtol ? fmax(*dyn_shift, job->scf_vshift) : 0.0) : *dyn_shift;
    memcpy(last_d, D_d, (size_t)(ns * nn) * sizeof(double));
    scf_step_density(bl, job, soao, it, ns, rohf, n, nmo, m->nocc, nel, occ, shift, S_d, X_d,
        F_d, C_d, eps_d, occ_vec, D_d, T1_d, T2_d, occ_idx, occ_wt_d, fac_d, diis, gap_cur, used_fermi, e_ent_out);
    if ((job->scf_diis_mode == 1 && it >= 1 && !job->guess_mix && !job->n_alter)
        || (it == 1 && cold && job->scf_diis_mode != 2 && !job->guess_mix && !job->n_alter
            && (max_err > 0.5 || (e_last != 0.0 && e_tot > e_last)))) {
#pragma omp simd
        for (int64_t i = 0; i < ns * nn; i++)
            D_d[i] = 0.5 * D_d[i] + 0.5 * last_d[i];
        *used_damp = 1;
    } else {
        *used_damp = 0;
    }
    double moved = 0.0;
#pragma omp simd reduction(+ : moved)
    for (int64_t i = 0; i < ns * nn; i++)
        moved += (D_d[i] - last_d[i]) * (D_d[i] - last_d[i]);
    *rmsd_out = sqrt(moved / (double)(ns * nn));
    GDFT_COUNTER("scf_dp", *rmsd_out);
    GDFT_COUNTER("scf_shf", shift);
    if (nel[0] > 0 && nel[0] < nmo)
        GDFT_COUNTER("scf_gap", eps_d[nel[0]] - eps_d[nel[0] - 1]);
    int status = 0;
    gdft_prop *prop = res->prop;
    for (int s = 0; it == 0 && !status && s < ns; s++) {
        int *guess = prop ? (s ? prop->guess_b : prop->guess) : NULL;
        if (!guess || job->nosymm)
            continue;
        memcpy(C_f, C_d + s * nn, (size_t)(n * nmo) * sizeof(double));
        gdft_prop first = *prop;
        first.irr = guess, first.nirr = 0;
        status = gdft_sym_orbs(m, job->bl, C_f, nmo, nmo < prop->cap ? nmo : prop->cap, job->nthreads, &first);
        if (!first.nirr)
            guess[0] = -1;
    }
    return status;
}

static int scf_finalize_wfn(gdft_wfn *w, const gdft_mol *m, const gdft_job *job, const gdft_blas *bl,
    const gdft_func *fs, scf_jk_env_t *jk, gdft_scf_state *state, gdft_res *res, int status, int done, int it,
    int64_t nmo, double e_tot, double rmsd, double e_tol, const double edge[2], const double *S_d,
    double *schwarz, double *C_d, double *eps_d, double *C_f, double *D_f, double *Ds_f, double *C_occ,
    double *D_d, double *Dt_d, gdft_soao *soao, gdft_mark scf_mark) {
    const int64_t n = m->nao, nn = n * n;
    const int ns = m->nspin;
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
        status = gdft_spin_sqr(bl, S_d, n, nmo, C_f, C_f + n * nmo, m->nel[0], m->nel[1], &res->s2, &res->s2a);
        if (!status)
            GDFT_COUNTER("scf_s2", res->s2);
    }
    res->energy = e_tot;
    res->iters = it;
    res->scf_unconv = !status && !done;
    res->nmo = nmo, res->s_kept = edge[0], res->s_dropped = edge[1];
    res->scf_rmsd = rmsd, res->scf_etol = e_tol;
    if (state && state->mode != GDFT_SCF_INIT_WFN) {
        if (state->size != ns * nn) {
            free(state->dm);
            state->dm = malloc((size_t)(ns * nn) * sizeof(double));
            state->size = state->dm ? ns * nn : 0;
        }
        if (state->dm) {
            memcpy(state->dm, D_d, (size_t)(ns * nn) * sizeof(double));
            state->mode = GDFT_SCF_INIT_DENSITY;
        }
    }
    if (!status && jk->solv) {
        double e_solv = 0.0;
        status = gdft_solv_fock(jk->solv, m, Dt_d, jk->v_solv, &e_solv);
    }
    gdft_pg_soao_free(soao);
    gdft_arena_free(scf_mark);
    const int need_df_ri = (!job->ref && job->aux_ri && job->naux_ri > 0
        && (job->post_hf || (job->func && job->func->mp2_wt != 0.0)));
    if (!status && done && need_df_ri) {
        const int sp_only_ri = !res->grad && !res->freq && !res->prop && !res->states
            && !res->nac_vec && !res->chg_grad && !job->prop_flags && !job->nstates
            && (job->post_hf == 1 || job->post_hf == 2 || job->post_hf == 3
                || (job->post_hf == 0 && fs->mp2_wt != 0.0));
        if (sp_only_ri && jk->dctx.store) {
            gdft_dfit_free(&jk->dctx);
            memset(&jk->dctx, 0, sizeof(jk->dctx));
            jk->dfb = NULL;
        }
        if (!gdft_dfit_init(&jk->dctx_ri, job, m, schwarz, &(gdft_dfit_opts) { .mode = GDFT_DFIT_LAZY_RI, .aux = job->aux_ri, .naux = job->naux_ri }))
            status = -1;
        else if (!jk->dfb)
            jk->dfb = jk->dctx_ri.store;
    }
    *w = (gdft_wfn) { n, nmo, C_d, eps_d, Dt_d, schwarz, C_f, D_f, C_occ, jk->dfb, D_d, Ds_f, jk->ref, jk->solv,
        jk->tbls, jk->dctx, jk->dctx_lr, jk->dctx_ri, jk->cosx_grid, jk->cosx };
    return status;
}

static int scf_load_wfn(gdft_wfn *w, const gdft_mol *m, const gdft_job *job, const gdft_func *fs,
    const gdft_scf_state *state, gdft_res *res, int64_t nmo, const double edge[2],
    double *schwarz, double *C_d, double *eps_d, double *C_f, double *D_f, double *Ds_f,
    double *C_occ, double *D_d, double *Dt_d, gdft_soao *soao, gdft_mark scf_mark) {
    const int64_t n = m->nao, nn = n * n;
    const int ns = m->nspin;
    for (int s = 0; s < ns; s++) {
        const double *cs = state->mo_coeff + (int64_t)s * n * nmo;
        const double *es = state->mo_energy + (int64_t)s * nmo;
        const double *ds = state->dm + (int64_t)s * nn;
        memcpy(C_f + (int64_t)s * n * nmo, cs, (size_t)(n * nmo) * sizeof(double));
        for (int64_t r = 0; r < n; r++)
            memcpy(C_d + (int64_t)s * nn + r * n, cs + r * nmo, (size_t)nmo * sizeof(double));
        memcpy(eps_d + (int64_t)s * nmo, es, (size_t)nmo * sizeof(double));
        memcpy(D_d + (int64_t)s * nn, ds, (size_t)nn * sizeof(double));
        const int64_t no = m->nel[s];
        double *co = C_occ + (int64_t)s * n * m->nocc;
        for (int64_t r = 0; r < n; r++)
            for (int64_t k = 0; k < no && k < nmo; k++)
                co[r * no + k] = cs[r * nmo + k];
    }
    if (ns == 2) {
#pragma omp simd
        for (int64_t i = 0; i < nn; i++)
            Dt_d[i] = D_d[i] + D_d[nn + i];
    }
    memcpy(D_f, Dt_d, (size_t)nn * sizeof(double));
    memcpy(Ds_f, D_d, (size_t)(ns * nn) * sizeof(double));
    res->energy = state->e_tot;
    res->s2 = state->s2;
    res->s2a = 0.0;
    res->iters = 0;
    res->scf_unconv = 0;
    res->nmo = nmo;
    res->s_kept = edge[0];
    res->s_dropped = edge[1];
    scf_jk_env_t jk = { 0 };
    jk.tbls = (gdft_tbls) { m->natm, m->nbas, n, m->atm, m->bas, m->env, m->ao_offs, m->sh_atm };
    int status = 0;
    const int need_df_ri = (!job->ref && job->aux_ri && job->naux_ri > 0
        && (job->post_hf || (fs->mp2_wt != 0.0)));
    const int sp_only_ri = need_df_ri && !res->grad && !res->freq && !res->prop && !res->states
        && !res->nac_vec && !res->chg_grad && !job->prop_flags && !job->nstates
        && (job->post_hf == 1 || job->post_hf == 2 || job->post_hf == 3 || job->post_hf == 4 || job->post_hf == 5
            || (job->post_hf == 0 && fs->mp2_wt != 0.0));
    const int skip_df = (job->td_ris != 0) || sp_only_ri;
    if (!skip_df) {
        jk.dfb = gdft_dfit_init(&jk.dctx, job, m, schwarz, NULL);
        if (!jk.dfb)
            status = -1;
    }
    if (!status && !skip_df && fs->hyb_lr != 0.0 && fs->omega > 0.0) {
        jk.dfb_lr = gdft_dfit_init(&jk.dctx_lr, job, m, schwarz, &(gdft_dfit_opts) { .omega = fs->omega });
        if (!jk.dfb_lr)
            status = -1;
    }
    if (!status && need_df_ri) {
        if (!gdft_dfit_init(&jk.dctx_ri, job, m, schwarz,
                &(gdft_dfit_opts) { .mode = GDFT_DFIT_LAZY_RI, .aux = job->aux_ri, .naux = job->naux_ri }))
            status = -1;
        else if (!jk.dfb)
            jk.dfb = jk.dctx_ri.store;
    }
    if (!status && job->eps > 1.0) {
        jk.solv = gdft_solv_open(job, m);
        double *v_solv = gdft_take((size_t)nn * sizeof(double));
        double e_solv = 0.0;
        if (!jk.solv || !v_solv || gdft_solv_fock(jk.solv, m, Dt_d, v_solv, &e_solv) != 0)
            status = -1;
    }
    gdft_pg_soao_free(soao);
    gdft_arena_free(scf_mark);
    *w = (gdft_wfn) { n, nmo, C_d, eps_d, Dt_d, schwarz, C_f, D_f, C_occ, jk.dfb, D_d, Ds_f, jk.ref, jk.solv,
        jk.tbls, jk.dctx, jk.dctx_lr, jk.dctx_ri, jk.cosx_grid, jk.cosx };
    return status;
}

int gdft_scf_run(gdft_wfn *w, const gdft_job *job_in, const gdft_mol *mp, const gdft_grid *gp, gdft_scf_state *state,
    int allow_cosx, gdft_res *res, double *mark) {
    const gdft_job jcfg = scf_resolve_job(job_in);
    const gdft_job *job = &jcfg;
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const int nthreads = job->nthreads;
    gdft_blas bl = *job->bl;
    gdft_grid grid = gp ? *gp : (gdft_grid) { 0 };
    const double run0 = *mark;
    const int64_t n = m.nao, nn = n * n;
    const int ns = m.nspin, rohf = job->rohf && ns == 2, ns_fock = rohf ? 1 : ns;
    const double occ = ns == 1 ? 2.0 : 1.0;
    const int64_t nel[2] = { m.nel[0], m.nel[1] };
    const gdft_mark scf_mark = gdft_arena_mark();

    double *S_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *H_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *X_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F_d = gdft_take_zeros((size_t)(ns * nn) * sizeof(double));
    double *schwarz = calloc((size_t)(m.nbas * m.nbas), sizeof(double));
    double *C_d = calloc((size_t)(ns * nn), sizeof(double));
    double *eps_d = calloc((size_t)(ns * n), sizeof(double));
    double enuc = 0.0, edge[2] = { 0.0, 0.0 };
    gdft_soao soao = { 0 };
    int64_t nmo = 0;
    int status = (!S_d || !H_d || !X_d || !F_d || !schwarz || !C_d || !eps_d) ? -1 : scf_build_hcore(&m, job, &bl, S_d, H_d, &enuc);
    if (!status)
        status = scf_setup_orth(&m, job, &bl, S_d, H_d, schwarz, X_d, &soao, &nmo, edge);

    double *C_f = calloc((size_t)(ns * n * nmo), sizeof(double));
    double *D_f = calloc((size_t)nn, sizeof(double));
    double *Ds_f = calloc((size_t)(ns * nn), sizeof(double));
    double *C_occ = malloc((size_t)(ns * n * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    double *D_d = calloc((size_t)(ns * nn), sizeof(double));
    double *Dt_d = (ns == 1) ? D_d : calloc((size_t)nn, sizeof(double));
    if (!C_f || !D_f || !Ds_f || !C_occ || !D_d || !Dt_d)
        status = -1;
    const int load_wfn = !status && state && state->mode == GDFT_SCF_INIT_WFN
        && state->mo_coeff && state->mo_energy && state->dm
        && state->size == ns * nn && !job->ref
        && (!fs.is_dft || state->grid_lvl == job->grid_lvl);
    if (load_wfn) {
        status = scf_load_wfn(w, &m, job, &fs, state, res, nmo, edge, schwarz, C_d, eps_d, C_f, D_f, Ds_f,
            C_occ, D_d, Dt_d, &soao, scf_mark);
        lap_stage(res->stage_ms, GDFT_ST_SETUP, mark);
        GDFT_INTERVAL("drv", "gdft_scf_run", run0, *mark);
        return status;
    }
    double *SX_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *T1_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *T2_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *M_d = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *A_d = gdft_take((size_t)(nmo * nmo) * sizeof(double));
    double *B_d = gdft_take((size_t)(nmo * (m.nocc > 0 ? m.nocc : 1)) * sizeof(double));
    double *vxc_d = gdft_take_zeros((size_t)(ns * nn) * sizeof(double));
    double *jk_d = gdft_take_zeros((size_t)((1 + ns) * nn) * sizeof(double));
    double *occ_vec = gdft_take_zeros((size_t)(ns * (nmo > 0 ? nmo : 1)) * sizeof(double));
    if (occ_vec) {
        for (int s = 0; s < ns; s++)
            for (int64_t k = 0; k < nel[s] && k < nmo; k++)
                occ_vec[s * nmo + k] = occ;
    }
    int64_t *occ_idx = gdft_take((size_t)(nmo > 0 ? nmo : 1) * sizeof(int64_t));
    double *occ_wt_d = gdft_take((size_t)(nmo > 0 ? nmo : 1) * sizeof(double));
    double *fac_d = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *err_d = gdft_take_zeros((size_t)(ns * nmo * nmo) * sizeof(double));
    double *last_d = gdft_take((size_t)(ns * nn) * sizeof(double));
    double *guess_scr = gdft_take((size_t)(3 * nn) * sizeof(double));
    const size_t diis_f_sz = (size_t)(ns_fock * nn), diis_e_sz = (size_t)(ns_fock * nmo * nmo);
    double *diis_slab = gdft_take((size_t)SCF_DIIS_MAX * (2u * diis_f_sz + diis_e_sz) * sizeof(double));
    if (!C_f || !D_f || !Ds_f || !C_occ || !D_d || !Dt_d || !SX_d || !T1_d || !T2_d || !M_d || !A_d || !B_d
        || !vxc_d || !jk_d || !occ_idx || !occ_wt_d || !fac_d || !err_d || !last_d || !guess_scr || !diis_slab)
        status = -1;
    if (!status) {
        bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, S_d, n, X_d, nmo, 0.0, SX_d, nmo);
        for (int64_t i = 0; i < m.nocc; i++) {
            occ_idx[i] = i;
            occ_wt_d[i] = sqrt(occ);
        }
        status |= scf_init_guess(&m, job, &bl, state, S_d, D_d, guess_scr);
    }

    scf_jk_env_t jk = { 0 };
    if (!status)
        status = scf_setup_jk(mp, job, &bl, &fs, allow_cosx, S_d, schwarz, D_d, &jk);
    lap_stage(res->stage_ms, GDFT_ST_SETUP, mark);

    const int carried = state && state->mode != GDFT_SCF_INIT_NONE && state->dm && state->size == ns * nn;
    const int cold = !carried && !(job->guess && job->guess->dens);
    scf_inc_j_t inc = {
        .Dt = jk.dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL,
        .J = jk.dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL,
        .dD = jk.dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL,
        .dJ = jk.dfb ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL,
    };
    const int use_inc_k = (jk.cosx != NULL);
    scf_inc_k_t inc_k = {
        .D = use_inc_k ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL,
        .K = use_inc_k ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL,
        .K_lr = (use_inc_k && jk.jk_lr) ? gdft_take_zeros((size_t)(ns * nn) * sizeof(double)) : NULL,
        .dD = use_inc_k ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL,
        .dK = use_inc_k ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL,
    };
    scf_diis_t diis;
    scf_diis_init(&diis, job->scf_diis_max, (int64_t)diis_f_sz, (int64_t)diis_e_sz, diis_slab);

    const int max_it = job->scf_maxit > 0 ? job->scf_maxit : GDFT_SCF_MAXIT;
    const int scf_lim = (jk.solv && job->solv_maxextit > 0 && job->solv_maxextit < max_it) ? job->solv_maxextit : max_it;
    const double dtol = job->scf_err > 0.0 ? job->scf_err : 1e-7;
    double e_prev = 0.0, e_tot = 0.0, rmsd = 0.0, e_tol = 0.0, err_prev = 1e30, gap_cur = 1.0, dyn_shift = 0.0;
    int it = 0, done = 0, used_damp = 0, used_fermi = 0, cosx_final = 0, use_coarse = 0, fine_iters = 0;
    const int allow_two_grid = fs.is_dft && gp && !carried && job->grid_lvl != 1 && job->grid_lvl < 6
        && !(job->grid_prune_tol > 0.0 && job->grid_prune_tol < 1e-13) && !scf_has_custom_xc(&fs.xc);
    gdft_grid cgrid = { 0 };
    if (!status && allow_two_grid) {
        gdft_grid_coarse_init(&cgrid, &m, job, 0, nthreads);
        if (cgrid.xc_grid.nblk > 0 && cgrid.xc_grid.nblk < grid.xc_grid.nblk)
            use_coarse = 1;
        else
            gdft_grid_free(&cgrid);
    }
    lap_stage(res->stage_ms, GDFT_ST_GRID, mark);
    gdft_xc_inc xc_inc = { 0 };
    const gdft_mark xc_inc_mark = gdft_arena_mark();
    if (fs.is_dft)
        scf_xc_inc_bind(&xc_inc, ns, fs.level, n, use_coarse ? &cgrid : &grid);
    scf_soscf_t soscf = { 0 };
    scf_soscf_reset(&soscf);
    double e_ent = 0.0, e_obj_prev = 0.0, coarse_err_best = 1.0e30;
    int coarse_stall = 0;

    for (it = 0; !status && it < scf_lim; it++) {
        const double iter0 = *mark;
        if (ns == 2) {
#pragma omp simd
            for (int64_t i = 0; i < nn; i++)
                Dt_d[i] = D_d[i] + D_d[nn + i];
        }
        status |= scf_build_jk(&bl, job, &m, &fs, &jk.dctx, &jk.dctx_lr, jk.dfb, jk.dfb_lr, jk.cosx_grid, jk.cosx,
            jk.ref, it, ns, n, nmo, nel, occ, used_damp, used_fermi, X_d, SX_d, C_d, occ_vec, D_d, Dt_d,
            jk.df_occ, jk.df_no, &inc, &inc_k, jk_d, jk.jk_lr);
        lap_stage(res->stage_ms, GDFT_ST_JK, mark);
        double exc_val = 0.0, e_solv = 0.0;
        status |= scf_build_vxc(&m, use_coarse ? &cgrid : &grid, &fs, &bl, &soao, it, ns, n, nmo, nel, occ,
            job->xc_dens_cut, used_fermi, used_damp, nthreads, C_d, occ_vec, D_d, C_occ, &xc_inc, job->scf_inc_max, vxc_d, &exc_val);
        lap_stage(res->stage_ms, GDFT_ST_XC, mark);
        status |= scf_eval_solv(&m, job, &jk, it, Dt_d, &e_solv);

        double max_err = scf_assemble_fock(&bl, &fs, it, ns, rohf, n, nmo, nel, occ, used_fermi, used_damp,
            exc_val, enuc, e_solv, H_d, S_d, X_d, SX_d, C_d, D_d, jk_d, jk.jk_lr, vxc_d, jk.solv ? jk.v_solv : NULL,
            F_d, eps_d, T1_d, T2_d, M_d, A_d, B_d, err_d, &e_tot);
        const double e_scale = fabs(e_tot) > 100.0 ? fabs(e_tot) / 100.0 : 1.0;
        const double base_etol = job->scf_e_tol > 0.0 ? job->scf_e_tol : 1e-3 * dtol;
        e_tol = base_etol * e_scale;
        const double coarse_grad = fmax(job->scf_grid_grad_min, job->scf_grid_grad_rel * dtol);
        const double coarse_de = fmax(job->scf_grid_de_min, job->scf_grid_de_rel * base_etol) * e_scale;
        const int fine_cutoff = scf_lim > job->scf_grid_fine_reserve ? scf_lim - job->scf_grid_fine_reserve : scf_lim / 2;
        if (use_coarse && it >= 4) {
            if (max_err < 0.85 * coarse_err_best) {
                coarse_err_best = max_err;
                coarse_stall = 0;
            } else {
                coarse_stall++;
            }
        }
        const int coarse_stalled = (it >= 8 && max_err < 0.05 && coarse_stall >= 4);
        if (use_coarse && ((it >= 2 && max_err < coarse_grad && fabs(e_tot - e_prev) < coarse_de)
                || coarse_stalled || it >= fine_cutoff)) {
            use_coarse = 0;
            gdft_arena_free(xc_inc_mark);
            memset(&xc_inc, 0, sizeof(xc_inc));
            if (fs.is_dft)
                scf_xc_inc_bind(&xc_inc, ns, fs.level, n, &grid);
            status |= scf_promote_grid(&m, &grid, &cgrid, job, &fs, &bl, &soao, it, ns, rohf, ns_fock, n, nmo, nel,
                occ, used_fermi, used_damp, enuc, e_solv, H_d, S_d, X_d, SX_d, C_d, occ_vec, D_d, jk_d, jk.jk_lr,
                jk.solv ? jk.v_solv : NULL, C_occ, vxc_d, F_d, eps_d, T1_d, T2_d, M_d, A_d, B_d, err_d, &diis,
                &xc_inc, res, mark, &exc_val, &e_tot, &max_err, &e_prev, &err_prev);
            scf_soscf_reset(&soscf);
            e_obj_prev = 0.0;
        }
        GDFT_COUNTER("scf_e", e_tot);
        GDFT_COUNTER("scf_err", max_err);
        if (it > 0)
            GDFT_COUNTER("scf_de", e_tot - e_prev);
        if (job->on_scf)
            job->on_scf(job->scf_ctx, it + 1, e_tot, max_err);
        if (!use_coarse)
            fine_iters++;
        const int can_conv = !use_coarse && (allow_two_grid ? fine_iters >= 2 : it >= (carried ? 1 : 2));
        const int occ_conv = !(soscf.active && soscf.fermi_mode && soscf.occ_err >= dtol);
        if (can_conv && occ_conv && fabs(e_tot - e_prev) < e_tol && max_err < dtol) {
            status |= scf_finish_conv(&m, job, &bl, &fs, &soao, &jk, it, ns, rohf, n, nmo, nel, occ, used_damp,
                used_fermi, exc_val, enuc, e_solv, H_d, S_d, X_d, SX_d, occ_vec, D_d, Dt_d, vxc_d, C_d, F_d, eps_d,
                T1_d, T2_d, M_d, A_d, B_d, err_d, jk_d, &inc, &inc_k, &cosx_final, &e_tot);
            lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
            GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
            if (!status) { it++; done = 1; }
            break;
        }
        const double e_obj = e_tot + (used_fermi ? e_ent : 0.0);
        const double e_obj_last = e_obj_prev;
        e_prev = e_tot;
        e_obj_prev = e_obj;
        err_prev = max_err;
        if (!use_coarse && !rohf && max_err >= dtol && max_err < 0.5) {
            if (max_err < 0.85 * soscf.err_best) {
                soscf.err_best = max_err;
                soscf.stall = 0;
            } else {
                soscf.stall++;
                if (e_obj_last != 0.0 && e_obj > e_obj_last + 1.0e-6)
                    soscf.stall++;
            }
            const int fermi_mode = (job->scf_fermi > 0.0);
            if (!soscf.active && soscf.stall >= 3
                && scf_soscf_alloc(&soscf, ns, n, nmo, nel, occ, job->scf_fermi, eps_d, occ_vec, fermi_mode) == 0) {
                soscf.active = 1;
                soscf.hist = 0;
                soscf.has_prev = 0;
                soscf.bad = 0;
                soscf.occ_err = fermi_mode ? 1.0 : 0.0;
                soscf.trust = _SCF_SOSCF_TRUST_INIT;
                dyn_shift = 0.0;
            }
        }
        const double polish_tol = _SCF_SOSCF_POLISH_TOL;
        if (soscf.active && max_err < polish_tol && (!soscf.fermi_mode || soscf.occ_err < polish_tol) && soscf.stall >= 4) {
            scf_soscf_reset(&soscf);
            scf_diis_reset(&diis);
        }
        int did_soscf = 0;
        if (soscf.active)
            did_soscf = scf_soscf_step(&bl, job, ns, n, nmo, m.nocc, nel, occ, e_obj, F_d, C_d, occ_vec, D_d, last_d,
                T1_d, M_d, A_d, occ_idx, occ_wt_d, fac_d, &diis, &soscf, &used_fermi, &used_damp, &e_ent, &rmsd);
        if (!did_soscf)
            status |= scf_advance_iter(&m, job, &bl, &soao, it, cold, ns, rohf, n, nmo, nel, occ, dtol, max_err, e_obj,
                e_obj_last, S_d, X_d, F_d, C_d, eps_d, occ_vec, D_d, C_f, last_d, T1_d, T2_d, occ_idx, occ_wt_d, fac_d, err_d,
                &diis, res, &gap_cur, &dyn_shift, &used_fermi, &used_damp, &e_ent, &rmsd);
        lap_stage(res->stage_ms, GDFT_ST_LINALG, mark);
        GDFT_INTERVAL("drv", "scf_iter", iter0, *mark);
        gdft_trc_flush();
    }
    if (use_coarse)
        gdft_grid_free(&cgrid);
    status = scf_finalize_wfn(w, &m, job, &bl, &fs, &jk, state, res, status, done, it, nmo, e_tot, rmsd, e_tol,
        edge, S_d, schwarz, C_d, eps_d, C_f, D_f, Ds_f, C_occ, D_d, Dt_d, &soao, scf_mark);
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
