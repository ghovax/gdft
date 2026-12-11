/* Native C11 float64 periodic non-collinear spin DFT, spin-orbit coupling,
 * Generalized Bloch Theorem spin-spirals, magnetocrystalline anisotropy energy,
 * and relativistic LKAG exchange tensor and DMI extraction. */
#include "gdft/gdft_ncmag.h"
#include "gdft/gdft_quad.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_trc.h"
#include <math.h>
#include <string.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _NCMAG_PI = 3.14159265358979323846;
static const double _NCMAG_TWO_PI = 6.28318530717958647692;

/* Perdew-Zunger (1981) LSDA correlation constants in atomic units (Hartree). */
static const double _NCMAG_PZ_GU = -0.1423;
static const double _NCMAG_PZ_B1U = 1.0529;
static const double _NCMAG_PZ_B2U = 0.3334;
static const double _NCMAG_PZ_AU = 0.0311;
static const double _NCMAG_PZ_BU = -0.0480;
static const double _NCMAG_PZ_CU = 0.0020;
static const double _NCMAG_PZ_DU = -0.0116;

static const double _NCMAG_PZ_GP = -0.0843;
static const double _NCMAG_PZ_B1P = 1.3981;
static const double _NCMAG_PZ_B2P = 0.2611;
static const double _NCMAG_PZ_AP = 0.01555;
static const double _NCMAG_PZ_BP = -0.0269;
static const double _NCMAG_PZ_CP = 0.0007;
static const double _NCMAG_PZ_DP = -0.0048;

void gdft_ncmag_cfg_init(gdft_ncmag_cfg *cfg) {
    if (!cfg)
        return;
    cfg->scf_tol = GDFT_NCMAG_SCF_TOL;
    cfg->max_iter = GDFT_NCMAG_MAX_ITER;
    cfg->mix = GDFT_NCMAG_MIX;
    cfg->smear = GDFT_NCMAG_SMEAR;
    cfg->n_contour = GDFT_NCMAG_N_CONTOUR;
    cfg->eta = GDFT_NCMAG_ETA;
    cfg->diis_space = GDFT_NCMAG_DIIS_SPACE;
    cfg->diis_reg = GDFT_NCMAG_DIIS_REG;
    cfg->n_matsubara = GDFT_NCMAG_N_MATSUBARA;
    cfg->eps = GDFT_NCMAG_EPS;
    cfg->s_min = GDFT_NCMAG_S_MIN;
    cfg->mu_tol = GDFT_NCMAG_MU_TOL;
    cfg->mu_maxit = GDFT_NCMAG_MU_MAXIT;
    cfg->fd_clip = GDFT_NCMAG_FD_CLIP;
    cfg->gl_tol = GDFT_NCMAG_GL_TOL;
    cfg->gl_maxit = GDFT_NCMAG_GL_MAXIT;
    cfg->m_norm_cut = GDFT_NCMAG_M_NORM_CUT;
    cfg->nthreads = 1;
}

static int ncmag_cfg_resolve(const gdft_ncmag_cfg *cfg, gdft_ncmag_cfg *out) {
    if (cfg)
        *out = *cfg;
    else
        gdft_ncmag_cfg_init(out);
    if (out->scf_tol <= 0.0 || out->max_iter < 1 || out->mix <= 0.0 || out->mix > 1.0)
        return -1;
    if (out->smear < 0.0 || out->n_contour < 4 || out->eta <= 0.0)
        return -1;
    if (out->diis_space < 2 || out->diis_reg < 0.0 || out->n_matsubara < 0)
        return -1;
    if (out->eps <= 0.0 || out->s_min <= 0.0 || out->mu_tol <= 0.0 || out->mu_maxit < 1)
        return -1;
    if (out->fd_clip <= 0.0 || out->gl_tol <= 0.0 || out->gl_maxit < 1 || out->m_norm_cut < 0.0)
        return -1;
    return 0;
}

static inline int ncmag_blas_clamp(const gdft_blas *blas, int nthr) {
    if (nthr > 1 && blas && blas->set_threads) {
        const int prev = blas->get_threads ? blas->get_threads() : 1;
        blas->set_threads(1);
        return prev;
    }
    return 0;
}

static inline void ncmag_blas_restore(const gdft_blas *blas, int prev) {
    if (prev > 0 && blas && blas->set_threads)
        blas->set_threads(prev);
}

static inline int ncmag_eff_threads(const gdft_ncmag_cfg *c) {
#ifdef _OPENMP
    return c->nthreads > 0 ? c->nthreads : omp_get_max_threads();
#else
    (void)c;
    return 1;
#endif
}

static inline double ncmag_fermi(double e, double mu, double smear, double fd_clip) {
    if (smear <= 0.0) {
        if (e < mu)
            return 1.0;
        if (e > mu)
            return 0.0;
        return 0.5;
    }
    const double x = (e - mu) / smear;
    if (x > fd_clip)
        return 0.0;
    if (x < -fd_clip)
        return 1.0;
    return 1.0 / (1.0 + exp(x));
}

static inline double ncmag_fd_entropy(double f, double smear, double eps) {
    if (smear <= 0.0 || f <= eps || f >= 1.0 - eps)
        return 0.0;
    return smear * (f * log(f) + (1.0 - f) * log(1.0 - f));
}

static inline double ncmag_grand_pot_ev(double e, double mu, double smear, double fd_clip) {
    if (smear <= 0.0)
        return (e < mu) ? (e - mu) : 0.0;
    const double x = (e - mu) / smear;
    if (x < -fd_clip)
        return e - mu;
    if (x > fd_clip)
        return -smear * exp(-x);
    return -smear * log1p(exp(-x));
}

/* Solve chemical potential mu such that sum_k wk[k] sum_n f(e_{kn} - mu) = n_elec. */
static double ncmag_solve_mu(int nk, int n_spinor, const double *wk, const double *evals,
    double n_elec, const gdft_ncmag_cfg *c) {
    double lo = evals[0], hi = evals[0];
    const int total = nk * n_spinor;
    for (int i = 1; i < total; i++) {
        if (evals[i] < lo)
            lo = evals[i];
        if (evals[i] > hi)
            hi = evals[i];
    }
    const double pad = 20.0 * c->smear + 1.0;
    lo -= pad;
    hi += pad;
    for (int it = 0; it < c->mu_maxit; it++) {
        const double mid = 0.5 * (lo + hi);
        double ne = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            const double w = wk[ik];
            const double *ev = evals + (size_t)ik * (size_t)n_spinor;
            for (int n = 0; n < n_spinor; n++)
                ne += w * ncmag_fermi(ev[n], mid, c->smear, c->fd_clip);
        }
        if (fabs(ne - n_elec) < c->mu_tol || (hi - lo) < c->mu_tol)
            return mid;
        if (ne < n_elec)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

/* Complex matrix multiply C = opA(A) * opB(B) for interleaved float64 arrays via BLAS dgemm.
 * trans_a/trans_b: 0 = none, 1 = conjugate transpose. */
static int ncmag_zgemm(const gdft_blas *blas, int m, int n, int k, int trans_a, int trans_b,
    const double *a, const double *b, double *c) {
    if (!blas || !blas->dgemm)
        return -1;
    const size_t sa = (size_t)m * (size_t)k;
    const size_t sb = (size_t)k * (size_t)n;
    const size_t sc = (size_t)m * (size_t)n;
    const gdft_mark mark = gdft_arena_mark();
    double *ar = gdft_take(sa * sizeof(double));
    double *ai = gdft_take(sa * sizeof(double));
    double *br = gdft_take(sb * sizeof(double));
    double *bi = gdft_take(sb * sizeof(double));
    double *cr = gdft_take(sc * sizeof(double));
    double *ci = gdft_take(sc * sizeof(double));
    if (!ar || !ai || !br || !bi || !cr || !ci) {
        gdft_arena_free(mark);
        return -2;
    }
    for (int i = 0; i < m; i++) {
        for (int p = 0; p < k; p++) {
            const size_t ia = trans_a ? ((size_t)p * (size_t)m + (size_t)i) : ((size_t)i * (size_t)k + (size_t)p);
            const size_t dst = (size_t)i * (size_t)k + (size_t)p;
            ar[dst] = a[2 * ia];
            ai[dst] = trans_a ? -a[2 * ia + 1] : a[2 * ia + 1];
        }
    }
    for (int p = 0; p < k; p++) {
        for (int j = 0; j < n; j++) {
            const size_t ib = trans_b ? ((size_t)j * (size_t)k + (size_t)p) : ((size_t)p * (size_t)n + (size_t)j);
            const size_t dst = (size_t)p * (size_t)n + (size_t)j;
            br[dst] = b[2 * ib];
            bi[dst] = trans_b ? -b[2 * ib + 1] : b[2 * ib + 1];
        }
    }
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ar, k, br, n, 0.0, cr, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, -1.0, ai, k, bi, n, 1.0, cr, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ar, k, bi, n, 0.0, ci, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m, n, k, 1.0, ai, k, br, n, 1.0, ci, n);
    for (size_t i = 0; i < sc; i++) {
        c[2 * i] = cr[i];
        c[2 * i + 1] = ci[i];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Compute Lowdin orthogonalizer X = S^{-1/2} for an interleaved complex Hermitian matrix S. */
static int ncmag_lowdin_inv_sqrt(const gdft_blas *blas, int n, const double *s,
    double s_min, double *x_out) {
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)n * (size_t)n;
    double *w = gdft_take((size_t)n * sizeof(double));
    double *u = gdft_take(2 * nn * sizeof(double));
    double *us = gdft_take(2 * nn * sizeof(double));
    if (!w || !u || !us) {
        gdft_arena_free(mark);
        return -2;
    }
    if (gdft_zheev_z(blas, (int64_t)n, s, w, u, 1) != 0) {
        gdft_arena_free(mark);
        return -3;
    }
    for (int j = 0; j < n; j++) {
        if (w[j] < s_min) {
            gdft_arena_free(mark);
            return -4;
        }
        const double inv_sq = 1.0 / sqrt(w[j]);
        for (int i = 0; i < n; i++) {
            const size_t idx = (size_t)i * (size_t)n + (size_t)j;
            us[2 * idx] = u[2 * idx] * inv_sq;
            us[2 * idx + 1] = u[2 * idx + 1] * inv_sq;
        }
    }
    const int rc = ncmag_zgemm(blas, n, n, n, 0, 1, us, u, x_out);
    gdft_arena_free(mark);
    return rc;
}

/* Transform spatial H0(k) and optional spinor H_SOC(k) into Lowdin-orthogonalized basis. */
static int ncmag_orth_h(const gdft_blas *blas, int nk, int n_orb, const double *s_k,
    double s_min, const double *h0_in, const double *hsoc_in, double *h0_out, double *hsoc_out) {
    const size_t nn = (size_t)n_orb * (size_t)n_orb;
    const size_t n2 = (size_t)(2 * n_orb) * (size_t)(2 * n_orb);
    const gdft_mark mark = gdft_arena_mark();
    double *x = gdft_take(2 * nn * sizeof(double));
    double *tmp = gdft_take(2 * nn * sizeof(double));
    double *blk = hsoc_in ? gdft_take(2 * nn * sizeof(double)) : NULL;
    if (!x || !tmp || (hsoc_in && !blk)) {
        gdft_arena_free(mark);
        return -2;
    }
    for (int ik = 0; ik < nk; ik++) {
        int rc = ncmag_lowdin_inv_sqrt(blas, n_orb, s_k + 2 * (size_t)ik * nn, s_min, x);
        if (rc != 0) {
            gdft_arena_free(mark);
            return rc;
        }
        rc = ncmag_zgemm(blas, n_orb, n_orb, n_orb, 0, 0, h0_in + 2 * (size_t)ik * nn, x, tmp);
        if (rc == 0)
            rc = ncmag_zgemm(blas, n_orb, n_orb, n_orb, 1, 0, x, tmp, h0_out + 2 * (size_t)ik * nn);
        if (rc != 0) {
            gdft_arena_free(mark);
            return rc;
        }
        if (hsoc_in && hsoc_out) {
            const double *hs = hsoc_in + 2 * (size_t)ik * n2;
            double *ho = hsoc_out + 2 * (size_t)ik * n2;
            const int ns = 2 * n_orb;
            for (int sa = 0; sa < 2; sa++) {
                for (int sb = 0; sb < 2; sb++) {
                    for (int a = 0; a < n_orb; a++) {
                        for (int b = 0; b < n_orb; b++) {
                            const size_t src = (size_t)(sa * n_orb + a) * (size_t)ns
                                + (size_t)(sb * n_orb + b);
                            const size_t dst = (size_t)a * (size_t)n_orb + (size_t)b;
                            blk[2 * dst] = hs[2 * src];
                            blk[2 * dst + 1] = hs[2 * src + 1];
                        }
                    }
                    rc = ncmag_zgemm(blas, n_orb, n_orb, n_orb, 0, 0, blk, x, tmp);
                    if (rc == 0)
                        rc = ncmag_zgemm(blas, n_orb, n_orb, n_orb, 1, 0, x, tmp, blk);
                    if (rc != 0) {
                        gdft_arena_free(mark);
                        return rc;
                    }
                    for (int a = 0; a < n_orb; a++) {
                        for (int b = 0; b < n_orb; b++) {
                            const size_t dst = (size_t)(sa * n_orb + a) * (size_t)ns
                                + (size_t)(sb * n_orb + b);
                            const size_t src = (size_t)a * (size_t)n_orb + (size_t)b;
                            ho[2 * dst] = blk[2 * src];
                            ho[2 * dst + 1] = blk[2 * src + 1];
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_ncmag_pauli_decomp(int n_orb, const double *p_spinor, double *n_out, double *m_out) {
    GDFT_SPAN_FN("ncmag");
    if (n_orb < 1 || !p_spinor || !n_out || !m_out)
        return -1;
    const int ns = 2 * n_orb;
    for (int a = 0; a < n_orb; a++) {
        const size_t i_uu = (size_t)a * (size_t)ns + (size_t)a;
        const size_t i_dd = (size_t)(a + n_orb) * (size_t)ns + (size_t)(a + n_orb);
        const size_t i_ud = (size_t)a * (size_t)ns + (size_t)(a + n_orb);
        const double puu = p_spinor[2 * i_uu];
        const double pdd = p_spinor[2 * i_dd];
        const double pud_r = p_spinor[2 * i_ud];
        const double pud_i = p_spinor[2 * i_ud + 1];
        n_out[a] = puu + pdd;
        m_out[3 * a + 0] = 2.0 * pud_r;
        m_out[3 * a + 1] = -2.0 * pud_i;
        m_out[3 * a + 2] = puu - pdd;
    }
    return 0;
}

/* Perdew-Zunger LSDA correlation energy per electron and its rs derivative. */
static void ncmag_pz_branch(double rs, double g, double b1, double b2,
    double a, double b, double c, double d, double *ec, double *dec_drs) {
    if (rs >= 1.0) {
        const double sq = sqrt(rs);
        const double den = 1.0 + b1 * sq + b2 * rs;
        *ec = g / den;
        *dec_drs = -g * (0.5 * b1 / sq + b2) / (den * den);
    } else {
        const double lr = log(rs);
        *ec = a * lr + b + c * rs * lr + d * rs;
        *dec_drs = a / rs + c * (lr + 1.0) + d;
    }
}

int gdft_ncmag_vxc_grid(const gdft_ncmag_cfg *cfg, int64_t n_pts, const double *n_in,
    const double *m_in, double *e_xc_out, double *v_n_out, double *b_xc_out) {
    GDFT_SPAN_FN("ncmag");
    if (n_pts < 1 || !n_in || !m_in || !e_xc_out || !v_n_out || !b_xc_out)
        return -1;
    gdft_ncmag_cfg c;
    if (ncmag_cfg_resolve(cfg, &c) != 0)
        return -1;
    const double cx = -0.75 * cbrt(3.0 / _NCMAG_PI);
    const double f_den = pow(2.0, 4.0 / 3.0) - 2.0;
    const double x_pol_fac = cbrt(2.0) - 1.0;
    const double f_d2_zero = 4.0 / (9.0 * f_den);
    for (int64_t i = 0; i < n_pts; i++) {
        const double n = n_in[i];
        const double mx = m_in[3 * i + 0];
        const double my = m_in[3 * i + 1];
        const double mz = m_in[3 * i + 2];
        if (n <= c.eps) {
            e_xc_out[i] = 0.0;
            v_n_out[i] = 0.0;
            b_xc_out[3 * i + 0] = 0.0;
            b_xc_out[3 * i + 1] = 0.0;
            b_xc_out[3 * i + 2] = 0.0;
            continue;
        }
        const double m_norm = sqrt(mx * mx + my * my + mz * mz);
        const double zeta_raw = m_norm / n;
        const double zeta = zeta_raw > (1.0 - c.eps) ? (1.0 - c.eps) : zeta_raw;
        const double rs = cbrt(3.0 / (4.0 * _NCMAG_PI * n));
        const double drs_dn = -rs / (3.0 * n);

        const double ex_u = cx * cbrt(n);
        const double dex_u_dn = ex_u / (3.0 * n);
        const double op = 1.0 + zeta;
        const double om = 1.0 - zeta;
        const double fz = (pow(op, 4.0 / 3.0) + pow(om, 4.0 / 3.0) - 2.0) / f_den;
        const double dfz_dz = (4.0 / (3.0 * f_den)) * (cbrt(op) - cbrt(om));

        double ecu = 0.0, decu_drs = 0.0, ecp = 0.0, decp_drs = 0.0;
        ncmag_pz_branch(rs, _NCMAG_PZ_GU, _NCMAG_PZ_B1U, _NCMAG_PZ_B2U,
            _NCMAG_PZ_AU, _NCMAG_PZ_BU, _NCMAG_PZ_CU, _NCMAG_PZ_DU, &ecu, &decu_drs);
        ncmag_pz_branch(rs, _NCMAG_PZ_GP, _NCMAG_PZ_B1P, _NCMAG_PZ_B2P,
            _NCMAG_PZ_AP, _NCMAG_PZ_BP, _NCMAG_PZ_CP, _NCMAG_PZ_DP, &ecp, &decp_drs);

        const double eps_x = ex_u * (1.0 + x_pol_fac * fz);
        const double eps_c = ecu + (ecp - ecu) * fz;
        const double eps_xc = eps_x + eps_c;
        const double deps_dn_const_z = dex_u_dn * (1.0 + x_pol_fac * fz)
            + (decu_drs + (decp_drs - decu_drs) * fz) * drs_dn;
        const double deps_dz = (ex_u * x_pol_fac + (ecp - ecu)) * dfz_dz;

        e_xc_out[i] = n * eps_xc;
        v_n_out[i] = eps_xc + n * deps_dn_const_z - zeta * deps_dz;
        /* B_xc = (deps_dz) * m_hat = (deps_dz / m_norm) * m; smooth as |m| -> 0. */
        double b_scale = 0.0;
        if (m_norm > c.m_norm_cut * n)
            b_scale = deps_dz / m_norm;
        else
            b_scale = (ex_u * x_pol_fac + (ecp - ecu)) * (2.0 * f_d2_zero) / n;
        b_xc_out[3 * i + 0] = b_scale * mx;
        b_xc_out[3 * i + 1] = b_scale * my;
        b_xc_out[3 * i + 2] = b_scale * mz;
    }
    return 0;
}

int gdft_ncmag_soc_ls(int n_orb, const double *xi, const double *lx, const double *ly,
    const double *lz, double *h_soc_out) {
    GDFT_SPAN_FN("ncmag");
    if (n_orb < 1 || !xi || !lx || !ly || !lz || !h_soc_out)
        return -1;
    const int ns = 2 * n_orb;
    memset(h_soc_out, 0, 2 * (size_t)ns * (size_t)ns * sizeof(double));
    for (int a = 0; a < n_orb; a++) {
        for (int b = 0; b < n_orb; b++) {
            const double w = 0.25 * (xi[a] + xi[b]);
            const size_t iab = (size_t)a * (size_t)n_orb + (size_t)b;
            const double lxr = lx[2 * iab], lxi = lx[2 * iab + 1];
            const double lyr = ly[2 * iab], lyi = ly[2 * iab + 1];
            const double lzr = lz[2 * iab], lzi = lz[2 * iab + 1];
            /* H_SOC = 0.5 * xi * (Lz sigma_z + Lx sigma_x + Ly sigma_y)
             * Up-Up: +0.5*xi*Lz; Dn-Dn: -0.5*xi*Lz
             * Up-Dn: 0.5*xi*(Lx - i*Ly); Dn-Up: 0.5*xi*(Lx + i*Ly) */
            const size_t uu = (size_t)a * (size_t)ns + (size_t)b;
            const size_t dd = (size_t)(a + n_orb) * (size_t)ns + (size_t)(b + n_orb);
            const size_t ud = (size_t)a * (size_t)ns + (size_t)(b + n_orb);
            const size_t du = (size_t)(a + n_orb) * (size_t)ns + (size_t)b;
            h_soc_out[2 * uu] = w * lzr;
            h_soc_out[2 * uu + 1] = w * lzi;
            h_soc_out[2 * dd] = -w * lzr;
            h_soc_out[2 * dd + 1] = -w * lzi;
            h_soc_out[2 * ud] = w * (lxr + lyi);
            h_soc_out[2 * ud + 1] = w * (lxi - lyr);
            h_soc_out[2 * du] = w * (lxr - lyi);
            h_soc_out[2 * du + 1] = w * (lxi + lyr);
        }
    }
    return 0;
}

/* Assemble spinor H_eff(k) = H0(k) x I2 + H_SOC(k) + diag_a(v_n[a] I2 + B[a] . sigma). */
static void ncmag_build_h_eff(int n_orb, const double *h0, const double *hsoc,
    const double *v_n, const double *b_vec, double *h_out) {
    const int ns = 2 * n_orb;
    if (hsoc)
        memcpy(h_out, hsoc, 2 * (size_t)ns * (size_t)ns * sizeof(double));
    else
        memset(h_out, 0, 2 * (size_t)ns * (size_t)ns * sizeof(double));
    for (int a = 0; a < n_orb; a++) {
        for (int b = 0; b < n_orb; b++) {
            const size_t i0 = (size_t)a * (size_t)n_orb + (size_t)b;
            const double hr = h0[2 * i0], hi = h0[2 * i0 + 1];
            const size_t uu = (size_t)a * (size_t)ns + (size_t)b;
            const size_t dd = (size_t)(a + n_orb) * (size_t)ns + (size_t)(b + n_orb);
            h_out[2 * uu] += hr;
            h_out[2 * uu + 1] += hi;
            h_out[2 * dd] += hr;
            h_out[2 * dd + 1] += hi;
        }
        const double vn = v_n ? v_n[a] : 0.0;
        const double bx = b_vec[3 * a + 0];
        const double by = b_vec[3 * a + 1];
        const double bz = b_vec[3 * a + 2];
        const size_t uu = (size_t)a * (size_t)ns + (size_t)a;
        const size_t dd = (size_t)(a + n_orb) * (size_t)ns + (size_t)(a + n_orb);
        const size_t ud = (size_t)a * (size_t)ns + (size_t)(a + n_orb);
        const size_t du = (size_t)(a + n_orb) * (size_t)ns + (size_t)a;
        h_out[2 * uu] += vn + bz;
        h_out[2 * dd] += vn - bz;
        h_out[2 * ud] += bx;
        h_out[2 * ud + 1] += -by;
        h_out[2 * du] += bx;
        h_out[2 * du + 1] += by;
    }
}

/* Compute orbital density n_a and magnetization m_a from k-resolved spinor eigenvectors. */
static void ncmag_dens_eval(int nk, int n_orb, const double *wk, const double *evals,
    const double *evecs, double mu, const gdft_ncmag_cfg *c, double *n_out, double *m_out,
    double *e_band_out, double *e_ent_out) {
    const int ns = 2 * n_orb;
    const size_t n2 = (size_t)ns * (size_t)ns;
    memset(n_out, 0, (size_t)n_orb * sizeof(double));
    memset(m_out, 0, 3 * (size_t)n_orb * sizeof(double));
    double e_band = 0.0, e_ent = 0.0;
    for (int ik = 0; ik < nk; ik++) {
        const double w = wk[ik];
        const double *ev = evals + (size_t)ik * (size_t)ns;
        const double *vc = evecs + 2 * (size_t)ik * n2;
        for (int n = 0; n < ns; n++) {
            const double f = ncmag_fermi(ev[n], mu, c->smear, c->fd_clip);
            e_band += w * f * ev[n];
            e_ent += w * ncmag_fd_entropy(f, c->smear, c->eps);
            if (f <= c->eps)
                continue;
            const double wf = w * f;
            for (int a = 0; a < n_orb; a++) {
                const size_t iu = (size_t)a * (size_t)ns + (size_t)n;
                const size_t id = (size_t)(a + n_orb) * (size_t)ns + (size_t)n;
                const double ur = vc[2 * iu], ui = vc[2 * iu + 1];
                const double dr = vc[2 * id], di = vc[2 * id + 1];
                const double puu = ur * ur + ui * ui;
                const double pdd = dr * dr + di * di;
                const double pud_r = ur * dr + ui * di;
                const double pud_i = ui * dr - ur * di;
                n_out[a] += wf * (puu + pdd);
                m_out[3 * a + 0] += wf * 2.0 * pud_r;
                m_out[3 * a + 1] += wf * (-2.0 * pud_i);
                m_out[3 * a + 2] += wf * (puu - pdd);
            }
        }
    }
    if (e_band_out)
        *e_band_out = e_band;
    if (e_ent_out)
        *e_ent_out = e_ent;
}

/* Pack/unpack (n, m) <-> flat vector of length 4*n_orb for DIIS mixing. */
static void ncmag_pack_state(int n_orb, const double *n, const double *m, double *x) {
    memcpy(x, n, (size_t)n_orb * sizeof(double));
    memcpy(x + n_orb, m, 3 * (size_t)n_orb * sizeof(double));
}

static void ncmag_unpack_state(int n_orb, const double *x, double *n, double *m) {
    memcpy(n, x, (size_t)n_orb * sizeof(double));
    memcpy(m, x + n_orb, 3 * (size_t)n_orb * sizeof(double));
}

int gdft_ncmag_scf(const gdft_blas *blas, const gdft_ncmag_cfg *cfg, int nk, int n_orb,
    double n_elec, const double *wk, const double *h0_k, const double *h_soc_k,
    const double *s_k, const double *u_hub, const double *i_stoner, const double *b_ext,
    const double *m_init, double *n_out, double *m_out, double *evals_out, double *evecs_out,
    gdft_ncmag_scf_res *res) {
    GDFT_SPAN_FN("ncmag");
    GDFT_SPAN_N("nk", nk);
    GDFT_SPAN_N("n_orb", n_orb);
    gdft_ncmag_cfg c;
    if (ncmag_cfg_resolve(cfg, &c) != 0)
        return -1;
    if (nk < 1 || n_orb < 1 || n_elec <= 0.0 || n_elec >= 2.0 * (double)n_orb)
        return -1;
    if (!wk || !h0_k || !i_stoner || !m_init || !n_out || !m_out || !res)
        return -1;

    const int ns = 2 * n_orb;
    const size_t nn = (size_t)n_orb * (size_t)n_orb;
    const size_t n2 = (size_t)ns * (size_t)ns;
    const int n_vec = 4 * n_orb;
    const int nthr = ncmag_eff_threads(&c);
#ifndef _OPENMP
    (void)nthr;
#endif
    const gdft_mark mark = gdft_arena_mark();

    const double *h0_use = h0_k;
    const double *hsoc_use = h_soc_k;
    if (s_k) {
        double *h0_o = gdft_take(2 * (size_t)nk * nn * sizeof(double));
        double *hs_o = h_soc_k ? gdft_take(2 * (size_t)nk * n2 * sizeof(double)) : NULL;
        if (!h0_o || (h_soc_k && !hs_o)) {
            gdft_arena_free(mark);
            return -2;
        }
        const int orc = ncmag_orth_h(blas, nk, n_orb, s_k, c.s_min, h0_k, h_soc_k, h0_o, hs_o);
        if (orc != 0) {
            gdft_arena_free(mark);
            return orc;
        }
        h0_use = h0_o;
        hsoc_use = hs_o;
    }

    double *evals = evals_out ? evals_out : gdft_take((size_t)nk * (size_t)ns * sizeof(double));
    double *evecs = evecs_out ? evecs_out : gdft_take(2 * (size_t)nk * n2 * sizeof(double));
    double *h_buf = gdft_take(2 * (size_t)nk * n2 * sizeof(double));
    double *v_n = gdft_take((size_t)n_orb * sizeof(double));
    double *b_vec = gdft_take(3 * (size_t)n_orb * sizeof(double));
    double *x_cur = gdft_take((size_t)n_vec * sizeof(double));
    double *x_new = gdft_take((size_t)n_vec * sizeof(double));
    double *x_mix = gdft_take((size_t)n_vec * sizeof(double));
    double *x_hist = gdft_take((size_t)c.diis_space * (size_t)n_vec * sizeof(double));
    double *r_hist = gdft_take((size_t)c.diis_space * (size_t)n_vec * sizeof(double));
    const double **x_ptrs = gdft_take((size_t)c.diis_space * sizeof(double *));
    const double **r_ptrs = gdft_take((size_t)c.diis_space * sizeof(double *));
    if (!evals || !evecs || !h_buf || !v_n || !b_vec || !x_cur || !x_new || !x_mix
        || !x_hist || !r_hist || !x_ptrs || !r_ptrs) {
        gdft_arena_free(mark);
        return -2;
    }

    const double n_avg = n_elec / (double)n_orb;
    for (int a = 0; a < n_orb; a++)
        n_out[a] = n_avg;
    memcpy(m_out, m_init, 3 * (size_t)n_orb * sizeof(double));
    ncmag_pack_state(n_orb, n_out, m_out, x_cur);

    int converged = 0, n_iter = 0, n_hist = 0, h_head = 0;
    _Atomic int diag_err = 0;
    double mu = 0.0, e_band = 0.0, e_ent = 0.0, resid = 0.0;

    for (int it = 0; it < c.max_iter; it++) {
        n_iter = it + 1;
        for (int a = 0; a < n_orb; a++) {
            v_n[a] = u_hub ? (u_hub[a] * x_cur[a]) : 0.0;
            const double half_i = -0.5 * i_stoner[a];
            for (int d = 0; d < 3; d++) {
                const double be = b_ext ? b_ext[3 * a + d] : 0.0;
                b_vec[3 * a + d] = half_i * x_cur[n_orb + 3 * a + d] + be;
            }
        }
        diag_err = 0;
        const int prev_blas = ncmag_blas_clamp(blas, nthr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
        for (int ik = 0; ik < nk; ik++) {
            double *hk = h_buf + 2 * (size_t)ik * n2;
            ncmag_build_h_eff(n_orb, h0_use + 2 * (size_t)ik * nn,
                hsoc_use ? (hsoc_use + 2 * (size_t)ik * n2) : NULL, v_n, b_vec, hk);
            if (gdft_zheev_z(blas, (int64_t)ns, hk, evals + (size_t)ik * (size_t)ns,
                    evecs + 2 * (size_t)ik * n2, 1)
                != 0)
                atomic_store_explicit(&diag_err, 1, memory_order_relaxed);
        }
        ncmag_blas_restore(blas, prev_blas);
        if (diag_err) {
            gdft_arena_free(mark);
            return -3;
        }

        mu = ncmag_solve_mu(nk, ns, wk, evals, n_elec, &c);
        ncmag_dens_eval(nk, n_orb, wk, evals, evecs, mu, &c,
            n_out, m_out, &e_band, &e_ent);
        ncmag_pack_state(n_orb, n_out, m_out, x_new);

        double r2 = 0.0;
        double *xh = x_hist + (size_t)h_head * (size_t)n_vec;
        double *rh = r_hist + (size_t)h_head * (size_t)n_vec;
        for (int i = 0; i < n_vec; i++) {
            const double ri = x_new[i] - x_cur[i];
            xh[i] = x_cur[i];
            rh[i] = ri;
            r2 += ri * ri;
        }
        resid = sqrt(r2);
        h_head = (h_head + 1) % c.diis_space;
        if (n_hist < c.diis_space)
            n_hist++;
        if (resid < c.scf_tol) {
            converged = 1;
            break;
        }
        int diis_ok = 0;
        if (n_hist >= 2) {
            for (int j = 0; j < n_hist; j++) {
                x_ptrs[j] = x_hist + (size_t)j * (size_t)n_vec;
                r_ptrs[j] = r_hist + (size_t)j * (size_t)n_vec;
            }
            if (gdft_diis_extrap(blas, n_hist, (int64_t)n_vec, x_ptrs, NULL, r_ptrs, NULL,
                    c.mix, c.diis_reg, x_mix, NULL)
                == 0) {
                memcpy(x_cur, x_mix, (size_t)n_vec * sizeof(double));
                diis_ok = 1;
            }
        }
        if (!diis_ok) {
            for (int i = 0; i < n_vec; i++)
                x_cur[i] = (1.0 - c.mix) * x_cur[i] + c.mix * x_new[i];
        }
    }

    ncmag_unpack_state(n_orb, converged ? x_new : x_cur, n_out, m_out);
    double e_dc = 0.0;
    double mt[3] = { 0.0, 0.0, 0.0 };
    for (int a = 0; a < n_orb; a++) {
        const double na = n_out[a];
        const double mx = m_out[3 * a + 0], my = m_out[3 * a + 1], mz = m_out[3 * a + 2];
        const double m2 = mx * mx + my * my + mz * mz;
        if (u_hub)
            e_dc -= 0.5 * u_hub[a] * na * na;
        e_dc += 0.25 * i_stoner[a] * m2;
        mt[0] += mx;
        mt[1] += my;
        mt[2] += mz;
    }

    res->e_band = e_band;
    res->e_dc = e_dc;
    res->e_ent = e_ent;
    res->e_tot = e_band + e_dc + e_ent;
    res->mu = mu;
    res->m_tot[0] = mt[0];
    res->m_tot[1] = mt[1];
    res->m_tot[2] = mt[2];
    res->residual = resid;
    res->n_iter = n_iter;
    res->converged = converged;

    gdft_arena_free(mark);
    return 0;
}

/* Fourier transform H0(R) -> H0(k) for a single wavevector k_vec[3]. */
static void ncmag_ft_h0(int n_r, int n_orb, const int *r_vec, const double *h0_r,
    const double k_vec[3], double *h0_k) {
    const size_t nn = (size_t)n_orb * (size_t)n_orb;
    memset(h0_k, 0, 2 * nn * sizeof(double));
    for (int ir = 0; ir < n_r; ir++) {
        const double kr = _NCMAG_TWO_PI
            * (k_vec[0] * (double)r_vec[3 * ir + 0]
                + k_vec[1] * (double)r_vec[3 * ir + 1]
                + k_vec[2] * (double)r_vec[3 * ir + 2]);
        const double cr = cos(kr), si = sin(kr);
        const double *hr = h0_r + 2 * (size_t)ir * nn;
        for (size_t i = 0; i < nn; i++) {
            const double ar = hr[2 * i], ai = hr[2 * i + 1];
            h0_k[2 * i] += cr * ar - si * ai;
            h0_k[2 * i + 1] += cr * ai + si * ar;
        }
    }
}

/* Build twisted GBT spinor Hamiltonian H(k; q) = diag(H0(k-q/2), H0(k+q/2)) + V_Hxc. */
static void ncmag_build_h_spiral(int n_orb, const double *h_up, const double *h_dn,
    const double *v_n, const double *b_vec, double *h_out) {
    const int ns = 2 * n_orb;
    memset(h_out, 0, 2 * (size_t)ns * (size_t)ns * sizeof(double));
    for (int a = 0; a < n_orb; a++) {
        for (int b = 0; b < n_orb; b++) {
            const size_t i0 = (size_t)a * (size_t)n_orb + (size_t)b;
            const size_t uu = (size_t)a * (size_t)ns + (size_t)b;
            const size_t dd = (size_t)(a + n_orb) * (size_t)ns + (size_t)(b + n_orb);
            h_out[2 * uu] = h_up[2 * i0];
            h_out[2 * uu + 1] = h_up[2 * i0 + 1];
            h_out[2 * dd] = h_dn[2 * i0];
            h_out[2 * dd + 1] = h_dn[2 * i0 + 1];
        }
        const double vn = v_n ? v_n[a] : 0.0;
        const double bx = b_vec[3 * a + 0];
        const double by = b_vec[3 * a + 1];
        const double bz = b_vec[3 * a + 2];
        const size_t uu = (size_t)a * (size_t)ns + (size_t)a;
        const size_t dd = (size_t)(a + n_orb) * (size_t)ns + (size_t)(a + n_orb);
        const size_t ud = (size_t)a * (size_t)ns + (size_t)(a + n_orb);
        const size_t du = (size_t)(a + n_orb) * (size_t)ns + (size_t)a;
        h_out[2 * uu] += vn + bz;
        h_out[2 * dd] += vn - bz;
        h_out[2 * ud] += bx;
        h_out[2 * ud + 1] += -by;
        h_out[2 * du] += bx;
        h_out[2 * du + 1] += by;
    }
}

int gdft_ncmag_spiral(const gdft_blas *blas, const gdft_ncmag_cfg *cfg,
    gdft_ncmag_spiral_mode mode, int nk, int n_r, int n_orb, double n_elec,
    const double *kpts, const double *wk, const int *r_vec, const double *h0_r,
    const double q_vec[3], double theta, const double *phi_orb, const double *u_hub,
    const double *i_stoner, const double *m_mag, double *mu_io, double *e_tot_out,
    double *e_band_out, double *m_out) {
    GDFT_SPAN_FN("ncmag");
    GDFT_SPAN_N("nk", nk);
    gdft_ncmag_cfg c;
    if (ncmag_cfg_resolve(cfg, &c) != 0)
        return -1;
    if (nk < 1 || n_r < 1 || n_orb < 1 || !kpts || !wk || !r_vec || !h0_r)
        return -1;
    if (!q_vec || !i_stoner || !m_mag || !mu_io || !e_tot_out)
        return -1;
    if (mode != GDFT_NCMAG_SPIRAL_FORCE_MU && (n_elec <= 0.0 || n_elec >= 2.0 * (double)n_orb))
        return -1;

    const int ns = 2 * n_orb;
    const size_t nn = (size_t)n_orb * (size_t)n_orb;
    const size_t n2 = (size_t)ns * (size_t)ns;
    const int nthr = ncmag_eff_threads(&c);
#ifndef _OPENMP
    (void)nthr;
#endif
    const gdft_mark mark = gdft_arena_mark();

    double *h_up_k = gdft_take(2 * (size_t)nk * nn * sizeof(double));
    double *h_dn_k = gdft_take(2 * (size_t)nk * nn * sizeof(double));
    double *h_buf = gdft_take(2 * (size_t)nk * n2 * sizeof(double));
    double *evals = gdft_take((size_t)nk * (size_t)ns * sizeof(double));
    double *evecs = (mode == GDFT_NCMAG_SPIRAL_SCF)
        ? gdft_take(2 * (size_t)nk * n2 * sizeof(double))
        : NULL;
    double *v_n = gdft_take((size_t)n_orb * sizeof(double));
    double *b_vec = gdft_take(3 * (size_t)n_orb * sizeof(double));
    double *n_cur = gdft_take((size_t)n_orb * sizeof(double));
    double *m_cur = gdft_take((size_t)n_orb * sizeof(double));
    double *n_tmp = gdft_take((size_t)n_orb * sizeof(double));
    double *m_tmp = gdft_take(3 * (size_t)n_orb * sizeof(double));
    double *e_dir = gdft_take(3 * (size_t)n_orb * sizeof(double));
    if (!h_up_k || !h_dn_k || !h_buf || !evals || (mode == GDFT_NCMAG_SPIRAL_SCF && !evecs)
        || !v_n || !b_vec || !n_cur || !m_cur || !n_tmp || !m_tmp || !e_dir) {
        gdft_arena_free(mark);
        return -2;
    }

    const double st = sin(theta), ct = cos(theta);
    for (int a = 0; a < n_orb; a++) {
        const double pa = phi_orb ? phi_orb[a] : 0.0;
        e_dir[3 * a + 0] = st * cos(pa);
        e_dir[3 * a + 1] = st * sin(pa);
        e_dir[3 * a + 2] = ct;
        n_cur[a] = (n_elec > 0.0) ? (n_elec / (double)n_orb) : 0.0;
        m_cur[a] = m_mag[a];
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int ik = 0; ik < nk; ik++) {
        double km[3], kp[3];
        for (int d = 0; d < 3; d++) {
            km[d] = kpts[3 * ik + d] - 0.5 * q_vec[d];
            kp[d] = kpts[3 * ik + d] + 0.5 * q_vec[d];
        }
        ncmag_ft_h0(n_r, n_orb, r_vec, h0_r, km, h_up_k + 2 * (size_t)ik * nn);
        ncmag_ft_h0(n_r, n_orb, r_vec, h0_r, kp, h_dn_k + 2 * (size_t)ik * nn);
    }

    const int max_it = (mode == GDFT_NCMAG_SPIRAL_SCF) ? c.max_iter : 1;
    double mu = *mu_io, e_band = 0.0, e_ent = 0.0, e_tot = 0.0;
    for (int it = 0; it < max_it; it++) {
        for (int a = 0; a < n_orb; a++) {
            v_n[a] = u_hub ? (u_hub[a] * n_cur[a]) : 0.0;
            const double ba = -0.5 * i_stoner[a] * m_cur[a];
            b_vec[3 * a + 0] = ba * e_dir[3 * a + 0];
            b_vec[3 * a + 1] = ba * e_dir[3 * a + 1];
            b_vec[3 * a + 2] = ba * e_dir[3 * a + 2];
        }
        _Atomic int diag_err = 0;
        const int prev_blas = ncmag_blas_clamp(blas, nthr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
        for (int ik = 0; ik < nk; ik++) {
            double *hk = h_buf + 2 * (size_t)ik * n2;
            ncmag_build_h_spiral(n_orb, h_up_k + 2 * (size_t)ik * nn,
                h_dn_k + 2 * (size_t)ik * nn, v_n, b_vec, hk);
            double *vk = evecs ? (evecs + 2 * (size_t)ik * n2) : NULL;
            if (gdft_zheev_z(blas, (int64_t)ns, hk, evals + (size_t)ik * (size_t)ns, vk, 1) != 0)
                atomic_store_explicit(&diag_err, 1, memory_order_relaxed);
        }
        ncmag_blas_restore(blas, prev_blas);
        if (diag_err) {
            gdft_arena_free(mark);
            return -3;
        }

        if (mode == GDFT_NCMAG_SPIRAL_FORCE_MU) {
            double om = 0.0;
            e_band = 0.0;
            for (int ik = 0; ik < nk; ik++) {
                const double w = wk[ik];
                const double *ev = evals + (size_t)ik * (size_t)ns;
                for (int n = 0; n < ns; n++) {
                    om += w * ncmag_grand_pot_ev(ev[n], mu, c.smear, c.fd_clip);
                    e_band += w * ncmag_fermi(ev[n], mu, c.smear, c.fd_clip) * ev[n];
                }
            }
            e_tot = om;
            break;
        }

        mu = ncmag_solve_mu(nk, ns, wk, evals, n_elec, &c);
        if (mode == GDFT_NCMAG_SPIRAL_FORCE_N) {
            e_band = 0.0;
            e_ent = 0.0;
            for (int ik = 0; ik < nk; ik++) {
                const double w = wk[ik];
                const double *ev = evals + (size_t)ik * (size_t)ns;
                for (int n = 0; n < ns; n++) {
                    const double f = ncmag_fermi(ev[n], mu, c.smear, c.fd_clip);
                    e_band += w * f * ev[n];
                    e_ent += w * ncmag_fd_entropy(f, c.smear, c.eps);
                }
            }
            double e_dc = 0.0;
            for (int a = 0; a < n_orb; a++) {
                if (u_hub)
                    e_dc -= 0.5 * u_hub[a] * n_cur[a] * n_cur[a];
                e_dc += 0.25 * i_stoner[a] * m_cur[a] * m_cur[a];
            }
            e_tot = e_band + e_dc + e_ent;
            break;
        }

        ncmag_dens_eval(nk, n_orb, wk, evals, evecs, mu, &c,
            n_tmp, m_tmp, &e_band, &e_ent);
        double r2 = 0.0;
        for (int a = 0; a < n_orb; a++) {
            const double m_proj = m_tmp[3 * a + 0] * e_dir[3 * a + 0]
                + m_tmp[3 * a + 1] * e_dir[3 * a + 1]
                + m_tmp[3 * a + 2] * e_dir[3 * a + 2];
            const double dn = n_tmp[a] - n_cur[a];
            const double dm = m_proj - m_cur[a];
            r2 += dn * dn + dm * dm;
            n_cur[a] += c.mix * dn;
            m_cur[a] += c.mix * dm;
        }
        double e_dc = 0.0;
        for (int a = 0; a < n_orb; a++) {
            if (u_hub)
                e_dc -= 0.5 * u_hub[a] * n_cur[a] * n_cur[a];
            e_dc += 0.25 * i_stoner[a] * m_cur[a] * m_cur[a];
        }
        e_tot = e_band + e_dc + e_ent;
        if (sqrt(r2) < c.scf_tol)
            break;
    }

    *mu_io = mu;
    *e_tot_out = e_tot;
    if (e_band_out)
        *e_band_out = e_band;
    if (m_out)
        memcpy(m_out, m_cur, (size_t)n_orb * sizeof(double));
    gdft_arena_free(mark);
    return 0;
}

/* Evaluate frozen-potential band free energy E_band - T*S for a single spin direction. */
static int ncmag_mae_eval_dir(const gdft_blas *blas, const gdft_ncmag_cfg *c, int nk, int n_orb,
    double n_elec, const double *wk, const double *h0_k, const double *h_soc_k,
    const double *v_n, const double *b_mag, const double dir[3], double *e_out) {
    const double dnorm = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (dnorm < c->eps)
        return -1;
    const double u[3] = { dir[0] / dnorm, dir[1] / dnorm, dir[2] / dnorm };
    const int ns = 2 * n_orb;
    const size_t nn = (size_t)n_orb * (size_t)n_orb;
    const size_t n2 = (size_t)ns * (size_t)ns;
    const int nthr = ncmag_eff_threads(c);
#ifndef _OPENMP
    (void)nthr;
#endif
    const gdft_mark mark = gdft_arena_mark();

    double *b_vec = gdft_take(3 * (size_t)n_orb * sizeof(double));
    double *h_buf = gdft_take(2 * (size_t)nk * n2 * sizeof(double));
    double *evals = gdft_take((size_t)nk * (size_t)ns * sizeof(double));
    if (!b_vec || !h_buf || !evals) {
        gdft_arena_free(mark);
        return -2;
    }
    for (int a = 0; a < n_orb; a++) {
        b_vec[3 * a + 0] = b_mag[a] * u[0];
        b_vec[3 * a + 1] = b_mag[a] * u[1];
        b_vec[3 * a + 2] = b_mag[a] * u[2];
    }
    _Atomic int diag_err = 0;
    const int prev_blas = ncmag_blas_clamp(blas, nthr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int ik = 0; ik < nk; ik++) {
        double *hk = h_buf + 2 * (size_t)ik * n2;
        ncmag_build_h_eff(n_orb, h0_k + 2 * (size_t)ik * nn,
            h_soc_k ? (h_soc_k + 2 * (size_t)ik * n2) : NULL, v_n, b_vec, hk);
        if (gdft_zheev_z(blas, (int64_t)ns, hk, evals + (size_t)ik * (size_t)ns, NULL, 1) != 0)
            atomic_store_explicit(&diag_err, 1, memory_order_relaxed);
    }
    ncmag_blas_restore(blas, prev_blas);
    if (diag_err) {
        gdft_arena_free(mark);
        return -3;
    }
    const double mu = ncmag_solve_mu(nk, ns, wk, evals, n_elec, c);
    double e_free = 0.0;
    for (int ik = 0; ik < nk; ik++) {
        const double w = wk[ik];
        const double *ev = evals + (size_t)ik * (size_t)ns;
        for (int n = 0; n < ns; n++) {
            const double f = ncmag_fermi(ev[n], mu, c->smear, c->fd_clip);
            e_free += w * (f * ev[n] + ncmag_fd_entropy(f, c->smear, c->eps));
        }
    }
    *e_out = e_free;
    gdft_arena_free(mark);
    return 0;
}

int gdft_ncmag_mae(const gdft_blas *blas, const gdft_ncmag_cfg *cfg, int nk, int n_orb,
    double n_elec, const double *wk, const double *h0_k, const double *h_soc_k,
    const double *s_k, const double *v_n, const double *b_mag, const double dir1[3],
    const double dir2[3], double *e1_out, double *e2_out, double *mae_out) {
    GDFT_SPAN_FN("ncmag");
    gdft_ncmag_cfg c;
    if (ncmag_cfg_resolve(cfg, &c) != 0)
        return -1;
    if (nk < 1 || n_orb < 1 || n_elec <= 0.0 || n_elec >= 2.0 * (double)n_orb)
        return -1;
    if (!wk || !h0_k || !b_mag || !dir1 || !dir2 || !mae_out)
        return -1;

    const size_t nn = (size_t)n_orb * (size_t)n_orb;
    const size_t n2 = (size_t)(2 * n_orb) * (size_t)(2 * n_orb);
    const gdft_mark mark = gdft_arena_mark();
    const double *h0_use = h0_k;
    const double *hsoc_use = h_soc_k;
    if (s_k) {
        double *h0_o = gdft_take(2 * (size_t)nk * nn * sizeof(double));
        double *hs_o = h_soc_k ? gdft_take(2 * (size_t)nk * n2 * sizeof(double)) : NULL;
        if (!h0_o || (h_soc_k && !hs_o)) {
            gdft_arena_free(mark);
            return -2;
        }
        const int orc = ncmag_orth_h(blas, nk, n_orb, s_k, c.s_min, h0_k, h_soc_k, h0_o, hs_o);
        if (orc != 0) {
            gdft_arena_free(mark);
            return orc;
        }
        h0_use = h0_o;
        hsoc_use = hs_o;
    }

    double e1 = 0.0, e2 = 0.0;
    int rc = ncmag_mae_eval_dir(blas, &c, nk, n_orb, n_elec, wk, h0_use, hsoc_use,
        v_n, b_mag, dir1, &e1);
    if (rc == 0)
        rc = ncmag_mae_eval_dir(blas, &c, nk, n_orb, n_elec, wk, h0_use, hsoc_use,
            v_n, b_mag, dir2, &e2);
    if (rc == 0) {
        if (e1_out)
            *e1_out = e1;
        if (e2_out)
            *e2_out = e2;
        *mae_out = e1 - e2;
    }
    gdft_arena_free(mark);
    return rc;
}

/* Complex Fermi-Dirac function f(z) = 1 / (1 + exp((z - mu) / smear)). */
static void ncmag_cfermi(double zr, double zi, double mu, double smear, double fd_clip,
    double *fr, double *fi) {
    const double xr = (zr - mu) / smear;
    const double xi = zi / smear;
    if (xr > fd_clip) {
        *fr = 0.0;
        *fi = 0.0;
        return;
    }
    if (xr < -fd_clip) {
        *fr = 1.0;
        *fi = 0.0;
        return;
    }
    const double ex = exp(xr);
    const double dr = 1.0 + ex * cos(xi);
    const double di = ex * sin(xi);
    const double den = dr * dr + di * di;
    *fr = dr / den;
    *fi = -di / den;
}

/* Build Wildberger-Matsubara complex contour nodes z_p and complex weights w_p. */
static int ncmag_build_contour(const gdft_ncmag_cfg *c, double e_min, double mu,
    double *zr, double *zi, double *wr, double *wi) {
    const int ng = c->n_contour;
    const gdft_mark mark = gdft_arena_mark();
    double *xg = gdft_take((size_t)ng * sizeof(double));
    double *wg = gdft_take((size_t)ng * sizeof(double));
    if (!xg || !wg) {
        gdft_arena_free(mark);
        return -2;
    }
    gdft_quad_gl(ng, -1.0, 1.0, c->gl_tol, c->gl_maxit, xg, wg);
    int npts = 0;

    if (c->smear > 0.0 && c->n_matsubara > 0) {
        const double e_top = mu + 35.0 * c->smear;
        const double y_max = _NCMAG_TWO_PI * (double)c->n_matsubara * c->smear;
        /* Segment 1: e_min -> e_min + i*y_max */
        for (int p = 0; p < ng; p++) {
            const double u = 0.5 * (xg[p] + 1.0), wu = 0.5 * wg[p];
            double fr = 0.0, fi = 0.0;
            const double pz_r = e_min, pz_i = y_max * u;
            const double dz_r = 0.0, dz_i = y_max * wu;
            ncmag_cfermi(pz_r, pz_i, mu, c->smear, c->fd_clip, &fr, &fi);
            zr[npts] = pz_r;
            zi[npts] = pz_i;
            wr[npts] = fr * dz_r - fi * dz_i;
            wi[npts] = fr * dz_i + fi * dz_r;
            npts++;
        }
        /* Segment 2a: e_min + i*y_max -> mu + i*y_max (GL clusters near mu). */
        for (int p = 0; p < ng; p++) {
            const double u = 0.5 * (xg[p] + 1.0), wu = 0.5 * wg[p];
            double fr = 0.0, fi = 0.0;
            const double pz_r = e_min + (mu - e_min) * u, pz_i = y_max;
            const double dz_r = (mu - e_min) * wu, dz_i = 0.0;
            ncmag_cfermi(pz_r, pz_i, mu, c->smear, c->fd_clip, &fr, &fi);
            zr[npts] = pz_r;
            zi[npts] = pz_i;
            wr[npts] = fr * dz_r - fi * dz_i;
            wi[npts] = fr * dz_i + fi * dz_r;
            npts++;
        }
        /* Segment 2b: mu + i*y_max -> e_top + i*y_max (GL clusters near mu). */
        for (int p = 0; p < ng; p++) {
            const double u = 0.5 * (xg[p] + 1.0), wu = 0.5 * wg[p];
            double fr = 0.0, fi = 0.0;
            const double pz_r = mu + (e_top - mu) * u, pz_i = y_max;
            const double dz_r = (e_top - mu) * wu, dz_i = 0.0;
            ncmag_cfermi(pz_r, pz_i, mu, c->smear, c->fd_clip, &fr, &fi);
            zr[npts] = pz_r;
            zi[npts] = pz_i;
            wr[npts] = fr * dz_r - fi * dz_i;
            wi[npts] = fr * dz_i + fi * dz_r;
            npts++;
        }
        /* Segment 3: e_top + i*y_max -> e_top */
        for (int p = 0; p < ng; p++) {
            const double u = 0.5 * (xg[p] + 1.0), wu = 0.5 * wg[p];
            double fr = 0.0, fi = 0.0;
            const double pz_r = e_top, pz_i = y_max * (1.0 - u);
            const double dz_r = 0.0, dz_i = -y_max * wu;
            ncmag_cfermi(pz_r, pz_i, mu, c->smear, c->fd_clip, &fr, &fi);
            zr[npts] = pz_r;
            zi[npts] = pz_i;
            wr[npts] = fr * dz_r - fi * dz_i;
            wi[npts] = fr * dz_i + fi * dz_r;
            npts++;
        }
        /* Exact Matsubara pole residues: -2*pi*i*smear * F(mu + i*(2m+1)*pi*smear) */
        for (int m = 0; m < c->n_matsubara; m++) {
            zr[npts] = mu;
            zi[npts] = (double)(2 * m + 1) * _NCMAG_PI * c->smear;
            wr[npts] = 0.0;
            wi[npts] = -_NCMAG_TWO_PI * c->smear;
            npts++;
        }
    } else {
        /* Smooth upper semi-circle from e_min to mu + i*eta. */
        const double ec = 0.5 * (e_min + mu);
        const double rad = 0.5 * (mu - e_min);
        for (int p = 0; p < ng; p++) {
            const double ang = _NCMAG_PI * 0.5 * (1.0 - xg[p]);
            const double d_ang = -0.5 * _NCMAG_PI * wg[p];
            const double ca = cos(ang), sa = sin(ang);
            zr[npts] = ec + rad * ca;
            zi[npts] = rad * sa + c->eta;
            wr[npts] = -rad * sa * d_ang;
            wi[npts] = rad * ca * d_ang;
            npts++;
        }
    }
    gdft_arena_free(mark);
    return npts;
}

/* Accumulate J_ij^{ab} += (1/(8*pi)) Im(w_eff * Tr[Delta_i sigma_a G_ij Delta_j sigma_b G_ji]). */
static void ncmag_lkag_contract(int n_orb, int o_i0, int n_i, int o_j0, int n_j,
    const double *delta_orb, const double *g_ij, const double *g_ji,
    double w_re, double w_im, double j_ten[9]) {
    /* Multiply A_ij(a) = Delta_i * sigma_a * G_ij and B_ji(b) = Delta_j * sigma_b * G_ji
     * on the fly via the 4 spin subblocks (s, t) in {0, 1}x{0, 1}. */
    static const double sr[3][2][2] = {
        { { 0.0, 1.0 }, { 1.0, 0.0 } },
        { { 0.0, 0.0 }, { 0.0, 0.0 } },
        { { 1.0, 0.0 }, { 0.0, -1.0 } }
    };
    static const double si[3][2][2] = {
        { { 0.0, 0.0 }, { 0.0, 0.0 } },
        { { 0.0, -1.0 }, { 1.0, 0.0 } },
        { { 0.0, 0.0 }, { 0.0, 0.0 } }
    };
    const int ns = 2 * n_orb;
    const double pref = 1.0 / (8.0 * _NCMAG_PI);

    /* Pre-compute the 16 spin-channel scalar contractions C[s1, s2, s3, s4] =
     * sum_{a in i, b in j} Delta_a Delta_b G_ij(s2,a; s3,b) G_ji(s4,b; s1,a). */
    double cr[16], ci[16];
    for (int idx = 0; idx < 16; idx++) {
        const int s1 = (idx >> 3) & 1;
        const int s2 = (idx >> 2) & 1;
        const int s3 = (idx >> 1) & 1;
        const int s4 = idx & 1;
        double acc_r = 0.0, acc_i = 0.0;
        for (int ia = 0; ia < n_i; ia++) {
            const int a = o_i0 + ia;
            const double da = delta_orb[a];
            const int r_ij_row = s2 * n_orb + a;
            const int c_ji_col = s1 * n_orb + a;
            for (int ib = 0; ib < n_j; ib++) {
                const int b = o_j0 + ib;
                const double dab = da * delta_orb[b];
                const size_t idx_ij = (size_t)r_ij_row * (size_t)ns + (size_t)(s3 * n_orb + b);
                const size_t idx_ji = (size_t)(s4 * n_orb + b) * (size_t)ns + (size_t)c_ji_col;
                const double gr1 = g_ij[2 * idx_ij], gi1 = g_ij[2 * idx_ij + 1];
                const double gr2 = g_ji[2 * idx_ji], gi2 = g_ji[2 * idx_ji + 1];
                acc_r += dab * (gr1 * gr2 - gi1 * gi2);
                acc_i += dab * (gr1 * gi2 + gi1 * gr2);
            }
        }
        cr[idx] = acc_r;
        ci[idx] = acc_i;
    }

    for (int al = 0; al < 3; al++) {
        for (int be = 0; be < 3; be++) {
            double tr_r = 0.0, tr_i = 0.0;
            for (int s1 = 0; s1 < 2; s1++) {
                for (int s2 = 0; s2 < 2; s2++) {
                    const double ar = sr[al][s1][s2], ai = si[al][s1][s2];
                    if (ar == 0.0 && ai == 0.0)
                        continue;
                    for (int s3 = 0; s3 < 2; s3++) {
                        for (int s4 = 0; s4 < 2; s4++) {
                            const double br = sr[be][s3][s4], bi = si[be][s3][s4];
                            if (br == 0.0 && bi == 0.0)
                                continue;
                            const double pr = ar * br - ai * bi;
                            const double pi = ar * bi + ai * br;
                            const int idx = (s1 << 3) | (s2 << 2) | (s3 << 1) | s4;
                            tr_r += pr * cr[idx] - pi * ci[idx];
                            tr_i += pr * ci[idx] + pi * cr[idx];
                        }
                    }
                }
            }
            const double im_val = w_re * tr_i + w_im * tr_r;
            j_ten[3 * al + be] += pref * im_val;
        }
    }
}

int gdft_ncmag_lkag(const gdft_blas *blas, const gdft_ncmag_cfg *cfg, int nk, int n_orb,
    const double *kpts, const double *wk, const double *h_spinor_k, double mu,
    const double *delta_orb, int n_sites, const int *site_offs, int n_pairs,
    const int *site_i, const int *site_j, const int *r_ij, gdft_ncmag_lkag_res *res_out) {
    GDFT_SPAN_FN("ncmag");
    GDFT_SPAN_N("nk", nk);
    GDFT_SPAN_N("n_pairs", n_pairs);
    gdft_ncmag_cfg c;
    if (ncmag_cfg_resolve(cfg, &c) != 0)
        return -1;
    if (nk < 1 || n_orb < 1 || n_pairs < 1 || !kpts || !wk || !h_spinor_k || !delta_orb)
        return -1;
    if (!site_i || !site_j || !r_ij || !res_out)
        return -1;
    const int nsites = (n_sites > 0 && site_offs) ? n_sites : n_orb;
    if (n_sites > 0 && site_offs) {
        if (site_offs[0] < 0 || site_offs[n_sites] > n_orb)
            return -1;
        for (int s = 0; s < n_sites; s++) {
            if (site_offs[s + 1] < site_offs[s])
                return -1;
        }
    }
    for (int ip = 0; ip < n_pairs; ip++) {
        if (site_i[ip] < 0 || site_i[ip] >= nsites || site_j[ip] < 0 || site_j[ip] >= nsites)
            return -1;
    }

    const int ns = 2 * n_orb;
    const size_t n2 = (size_t)ns * (size_t)ns;
    const int nthr = ncmag_eff_threads(&c);
#ifndef _OPENMP
    (void)nthr;
#endif
    const int max_cpts = 4 * c.n_contour + c.n_matsubara;
    const gdft_mark mark = gdft_arena_mark();

    double *evals = gdft_take((size_t)nk * (size_t)ns * sizeof(double));
    double *evecs = gdft_take(2 * (size_t)nk * n2 * sizeof(double));
    double *zr = gdft_take((size_t)max_cpts * sizeof(double));
    double *zi = gdft_take((size_t)max_cpts * sizeof(double));
    double *wr = gdft_take((size_t)max_cpts * sizeof(double));
    double *wi = gdft_take((size_t)max_cpts * sizeof(double));
    double *g_k = gdft_take(2 * (size_t)nk * n2 * sizeof(double));
    double *g_ij = gdft_take(2 * n2 * sizeof(double));
    double *g_ji = gdft_take(2 * n2 * sizeof(double));
    double *j_acc = gdft_take(9 * (size_t)n_pairs * sizeof(double));
    if (!evals || !evecs || !zr || !zi || !wr || !wi || !g_k || !g_ij || !g_ji || !j_acc) {
        gdft_arena_free(mark);
        return -2;
    }
    memset(j_acc, 0, 9 * (size_t)n_pairs * sizeof(double));

    _Atomic int diag_err = 0;
    const int prev_blas = ncmag_blas_clamp(blas, nthr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int ik = 0; ik < nk; ik++) {
        if (gdft_zheev_z(blas, (int64_t)ns, h_spinor_k + 2 * (size_t)ik * n2,
                evals + (size_t)ik * (size_t)ns, evecs + 2 * (size_t)ik * n2, 1)
            != 0)
            atomic_store_explicit(&diag_err, 1, memory_order_relaxed);
    }
    ncmag_blas_restore(blas, prev_blas);
    if (diag_err) {
        gdft_arena_free(mark);
        return -3;
    }

    double emin = evals[0], emax = evals[0];
    for (int i = 1; i < nk * ns; i++) {
        if (evals[i] < emin)
            emin = evals[i];
        if (evals[i] > emax)
            emax = evals[i];
    }
    const double bw = emax - emin;
    const double e_bot = emin - (bw > 3.0 ? 0.5 * bw : 1.5);
    const int n_cpts = ncmag_build_contour(&c, e_bot, mu, zr, zi, wr, wi);
    if (n_cpts < 0) {
        gdft_arena_free(mark);
        return n_cpts;
    }

    for (int cp = 0; cp < n_cpts; cp++) {
        const double ezr = zr[cp], ezi = zi[cp];
        const double ewr = wr[cp], ewi = wi[cp];
        /* Build G(k, z) = V(k) diag(1/(z - eps)) V(k)^H for all k in parallel. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
        for (int ik = 0; ik < nk; ik++) {
            const double *ev = evals + (size_t)ik * (size_t)ns;
            const double *vc = evecs + 2 * (size_t)ik * n2;
            double *gk = g_k + 2 * (size_t)ik * n2;
            memset(gk, 0, 2 * n2 * sizeof(double));
            for (int n = 0; n < ns; n++) {
                const double dr = ezr - ev[n];
                const double di = ezi;
                const double inv = 1.0 / (dr * dr + di * di);
                const double gr = dr * inv;
                const double gi = -di * inv;
                for (int r = 0; r < ns; r++) {
                    const size_t ir = (size_t)r * (size_t)ns + (size_t)n;
                    const double vr = vc[2 * ir], vi = vc[2 * ir + 1];
                    const double p_r = vr * gr - vi * gi;
                    const double p_i = vr * gi + vi * gr;
                    for (int col = 0; col < ns; col++) {
                        const size_t ic = (size_t)col * (size_t)ns + (size_t)n;
                        const double wr2 = vc[2 * ic], wi2 = -vc[2 * ic + 1];
                        const size_t dst = (size_t)r * (size_t)ns + (size_t)col;
                        gk[2 * dst] += p_r * wr2 - p_i * wi2;
                        gk[2 * dst + 1] += p_r * wi2 + p_i * wr2;
                    }
                }
            }
        }

        for (int ip = 0; ip < n_pairs; ip++) {
            const int si = site_i[ip], sj = site_j[ip];
            const int o_i0 = (n_sites > 0 && site_offs) ? site_offs[si] : si;
            const int n_i = (n_sites > 0 && site_offs) ? (site_offs[si + 1] - o_i0) : 1;
            const int o_j0 = (n_sites > 0 && site_offs) ? site_offs[sj] : sj;
            const int n_j = (n_sites > 0 && site_offs) ? (site_offs[sj + 1] - o_j0) : 1;
            const int rx = r_ij[3 * ip + 0], ry = r_ij[3 * ip + 1], rz = r_ij[3 * ip + 2];

            memset(g_ij, 0, 2 * n2 * sizeof(double));
            memset(g_ji, 0, 2 * n2 * sizeof(double));
            for (int ik = 0; ik < nk; ik++) {
                const double w = wk[ik];
                const double kr = _NCMAG_TWO_PI
                    * (kpts[3 * ik + 0] * (double)rx
                        + kpts[3 * ik + 1] * (double)ry
                        + kpts[3 * ik + 2] * (double)rz);
                const double ph_r = w * cos(kr), ph_i = w * sin(kr);
                const double *gk = g_k + 2 * (size_t)ik * n2;
                for (size_t idx = 0; idx < n2; idx++) {
                    const double gr = gk[2 * idx], gi = gk[2 * idx + 1];
                    g_ij[2 * idx] += ph_r * gr - ph_i * gi;
                    g_ij[2 * idx + 1] += ph_r * gi + ph_i * gr;
                    g_ji[2 * idx] += ph_r * gr + ph_i * gi;
                    g_ji[2 * idx + 1] += ph_r * gi - ph_i * gr;
                }
            }
            ncmag_lkag_contract(n_orb, o_i0, n_i, o_j0, n_j, delta_orb, g_ij, g_ji,
                ewr, ewi, j_acc + 9 * (size_t)ip);
        }
    }

    for (int ip = 0; ip < n_pairs; ip++) {
        const double *jt = j_acc + 9 * (size_t)ip;
        gdft_ncmag_lkag_res *out = res_out + ip;
        memcpy(out->j_tensor, jt, 9 * sizeof(double));
        out->j_iso = 0.5 * (jt[0] + jt[4]);
        out->dmi[0] = 0.5 * (jt[5] - jt[7]);
        out->dmi[1] = 0.5 * (jt[6] - jt[2]);
        out->dmi[2] = 0.5 * (jt[1] - jt[3]);
        const double tr3 = (jt[0] + jt[4] + jt[8]) / 3.0;
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
                const double sym = 0.5 * (jt[3 * a + b] + jt[3 * b + a]);
                out->j_sym[3 * a + b] = sym - ((a == b) ? tr3 : 0.0);
            }
        }
    }

    gdft_arena_free(mark);
    return 0;
}
