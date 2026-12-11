/* Native C11 float64 DFT+U/DFT+U+V, linear-response U, periodic DMET, and DMFT ED engine. */
#include "gdft/gdft_corr_solid.h"
#include "../priv.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_la.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _CS_PI = 3.141592653589793238462643383279502884;

void gdft_corr_solid_cfg_init(gdft_corr_solid_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->scf_tol = GDFT_CORR_SOLID_SCF_TOL;
    cfg->max_iter = GDFT_CORR_SOLID_MAX_ITER;
    cfg->mix = GDFT_CORR_SOLID_MIX;
    cfg->mu_tol = GDFT_CORR_SOLID_MU_TOL;
    cfg->beta = GDFT_CORR_SOLID_BETA;
    cfg->n_matsubara = GDFT_CORR_SOLID_N_MATSUBARA;
    cfg->n_bath = GDFT_CORR_SOLID_N_BATH;
    cfg->bath_tol = GDFT_CORR_SOLID_BATH_TOL;
    cfg->lr_alpha = GDFT_CORR_SOLID_LR_ALPHA;
    cfg->diis_space = GDFT_CORR_SOLID_DIIS_SPACE;
    cfg->diis_reg = GDFT_CORR_SOLID_DIIS_REG;
    cfg->eig_cut = GDFT_CORR_SOLID_EIG_CUT;
    cfg->nthreads = 1;
    cfg->boltz_cut = GDFT_CORR_SOLID_BOLTZ_CUT;
    cfg->exp_cut = GDFT_CORR_SOLID_EXP_CUT;
    cfg->lr_neutral_tol = GDFT_CORR_SOLID_LR_NEUTRAL_TOL;
    cfg->bath_lm_init = GDFT_CORR_SOLID_BATH_LM_INIT;
    cfg->bath_lm_max_tries = GDFT_CORR_SOLID_BATH_LM_MAX_TRIES;
    cfg->bath_lm_shrink = GDFT_CORR_SOLID_BATH_LM_SHRINK;
    cfg->bath_lm_grow = GDFT_CORR_SOLID_BATH_LM_GROW;
    cfg->bath_lm_sing_grow = GDFT_CORR_SOLID_BATH_LM_SING_GROW;
    cfg->bath_lm_tol = GDFT_CORR_SOLID_BATH_LM_TOL;
}

static gdft_corr_solid_cfg cs_resolve_cfg(const gdft_corr_solid_cfg *cfg) {
    gdft_corr_solid_cfg out;
    gdft_corr_solid_cfg_init(&out);
    if (!cfg)
        return out;
    if (cfg->scf_tol > 0.0)
        out.scf_tol = cfg->scf_tol;
    if (cfg->max_iter > 0)
        out.max_iter = cfg->max_iter;
    if (cfg->mix > 0.0 && cfg->mix <= 1.0)
        out.mix = cfg->mix;
    if (cfg->mu_tol > 0.0)
        out.mu_tol = cfg->mu_tol;
    if (cfg->beta > 0.0)
        out.beta = cfg->beta;
    if (cfg->n_matsubara > 0)
        out.n_matsubara = cfg->n_matsubara;
    if (cfg->n_bath >= 0)
        out.n_bath = cfg->n_bath;
    if (cfg->bath_tol > 0.0)
        out.bath_tol = cfg->bath_tol;
    if (cfg->lr_alpha > 0.0)
        out.lr_alpha = cfg->lr_alpha;
    if (cfg->diis_space > 0)
        out.diis_space = cfg->diis_space;
    if (cfg->diis_reg > 0.0)
        out.diis_reg = cfg->diis_reg;
    if (cfg->eig_cut > 0.0)
        out.eig_cut = cfg->eig_cut;
    if (cfg->nthreads > 0)
        out.nthreads = cfg->nthreads;
    if (cfg->boltz_cut > 0.0)
        out.boltz_cut = cfg->boltz_cut;
    if (cfg->exp_cut > 0.0)
        out.exp_cut = cfg->exp_cut;
    if (cfg->lr_neutral_tol > 0.0)
        out.lr_neutral_tol = cfg->lr_neutral_tol;
    if (cfg->bath_lm_init > 0.0)
        out.bath_lm_init = cfg->bath_lm_init;
    if (cfg->bath_lm_max_tries > 0)
        out.bath_lm_max_tries = cfg->bath_lm_max_tries;
    if (cfg->bath_lm_shrink > 0.0 && cfg->bath_lm_shrink < 1.0)
        out.bath_lm_shrink = cfg->bath_lm_shrink;
    if (cfg->bath_lm_grow > 1.0)
        out.bath_lm_grow = cfg->bath_lm_grow;
    if (cfg->bath_lm_sing_grow > 1.0)
        out.bath_lm_sing_grow = cfg->bath_lm_sing_grow;
    if (cfg->bath_lm_tol > 0.0)
        out.bath_lm_tol = cfg->bath_lm_tol;
    return out;
}

static void cs_dgemm(const gdft_blas *blas, int transa, int transb, int64_t m, int64_t n, int64_t k, double alpha,
    const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (m <= 0 || n <= 0)
        return;
    if (blas && blas->dgemm) {
        blas->dgemm(ROW_MAJOR, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double sum = 0.0;
            for (int64_t p = 0; p < k; p++) {
                double av = (transa == NO_TRANS) ? a[i * lda + p] : a[p * lda + i];
                double bv = (transb == NO_TRANS) ? b[p * ldb + j] : b[j * ldb + p];
                sum += av * bv;
            }
            c[i * ldc + j] = (beta == 0.0) ? (alpha * sum) : (beta * c[i * ldc + j] + alpha * sum);
        }
    }
}

static inline int cs_popcount32(uint32_t x) {
    int c = 0;
    while (x) {
        x &= (x - 1u);
        c++;
    }
    return c;
}

static int64_t cs_comb(int n, int k) {
    if (k < 0 || k > n)
        return 0;
    if (k > n - k)
        k = n - k;
    int64_t res = 1;
    for (int i = 1; i <= k; i++)
        res = res * (n - k + i) / i;
    return res;
}

static void cs_gen_dets(int n_orb, int n_e, uint32_t *dets, int64_t *count) {
    if (n_e == 0) {
        dets[0] = 0u;
        *count = 1;
        return;
    }
    uint32_t limit = 1u << (unsigned)n_orb;
    uint32_t mask = (1u << (unsigned)n_e) - 1u;
    int64_t idx = 0;
    while (mask < limit) {
        dets[idx++] = mask;
        uint32_t c = mask & (~mask + 1u);
        uint32_t r = mask + c;
        mask = (((r ^ mask) >> 2) / c) | r;
    }
    *count = idx;
}

static int64_t cs_det_find(const uint32_t *dets, int64_t n_det, uint32_t mask) {
    int64_t lo = 0;
    int64_t hi = n_det - 1;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;
        uint32_t v = dets[mid];
        if (v == mask)
            return mid;
        if (v < mask)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

static inline double cs_fermi_sign(uint32_t mask, int p, int q) {
    int lo = (p < q) ? p : q;
    int hi = (p < q) ? q : p;
    uint32_t between_mask = ((1u << (unsigned)hi) - 1u) ^ ((1u << (unsigned)(lo + 1)) - 1u);
    return (cs_popcount32(mask & between_mask) & 1) ? -1.0 : 1.0;
}

/* DFT+U and DFT+U+V kernels. */

int gdft_dftu_dudarev(int64_t n_orb, int n_spin, double u_eff, const double *occ, double *e_u, double *v_u) {
    GDFT_SPAN_FN("corr_solid");
    if (n_orb <= 0 || (n_spin != 1 && n_spin != 2) || !occ || !e_u || !v_u)
        return -1;
    const int64_t mm = n_orb * n_orb;
    double e_sum = 0.0;
    const double spin_fac = (n_spin == 1) ? 2.0 : 1.0;
    for (int s = 0; s < n_spin; s++) {
        const double *ns = occ + (size_t)s * (size_t)mm;
        double *vs = v_u + (size_t)s * (size_t)mm;
        double tr_n = 0.0;
        double tr_n2 = 0.0;
        for (int64_t i = 0; i < n_orb; i++) {
            tr_n += ns[i * n_orb + i];
            for (int64_t j = 0; j < n_orb; j++) {
                double nij = ns[i * n_orb + j];
                double nji = ns[j * n_orb + i];
                tr_n2 += nij * nji;
                vs[i * n_orb + j] = u_eff * ((i == j ? 0.5 : 0.0) - nji);
            }
        }
        e_sum += 0.5 * u_eff * (tr_n - tr_n2);
    }
    *e_u = spin_fac * e_sum;
    return 0;
}

static void cs_build_kanamori(int64_t m, double u_val, double j_val, double *u4) {
    const int64_t m2 = m * m;
    const int64_t m3 = m2 * m;
    memset(u4, 0, (size_t)(m3 * m) * sizeof(double));
    for (int64_t a = 0; a < m; a++) {
        u4[a * m3 + a * m2 + a * m + a] = u_val;
        for (int64_t b = 0; b < m; b++) {
            if (b == a)
                continue;
            u4[a * m3 + a * m2 + b * m + b] = u_val - 2.0 * j_val;
            u4[a * m3 + b * m2 + b * m + a] = j_val;
            u4[a * m3 + b * m2 + a * m + b] = j_val;
        }
    }
}

int gdft_dftu_liechtenstein(int64_t n_orb, int n_spin, double u_val, double j_val, int dc_type,
    const double *u_ijkl, const double *occ, double *e_u, double *e_dc, double *v_u) {
    GDFT_SPAN_FN("corr_solid");
    if (n_orb <= 0 || (n_spin != 1 && n_spin != 2) || !occ || !e_u || !v_u)
        return -1;
    if (dc_type != GDFT_DFTU_DC_FLL && dc_type != GDFT_DFTU_DC_AMF)
        return -1;

    const gdft_mark mark = gdft_arena_mark();
    const int64_t m = n_orb;
    const int64_t m2 = m * m;
    const int64_t m3 = m2 * m;
    const double *u4 = u_ijkl;
    if (!u4) {
        double *kan = gdft_take((size_t)(m3 * m) * sizeof(double));
        cs_build_kanamori(m, u_val, j_val, kan);
        u4 = kan;
    }

    const double *na = occ;
    const double *nb = (n_spin == 2) ? (occ + m2) : occ;
    double n_tot_a = 0.0;
    double n_tot_b = 0.0;
    for (int64_t i = 0; i < m; i++) {
        n_tot_a += na[i * m + i];
        n_tot_b += nb[i * m + i];
    }
    const double n_tot = n_tot_a + n_tot_b;

    double e_ee = 0.0;
    for (int s = 0; s < 2; s++) {
        const double *ns = (s == 0) ? na : nb;
        const double *no = (s == 0) ? nb : na;
        double *vs = (s < n_spin) ? (v_u + (size_t)s * (size_t)m2) : NULL;
        for (int64_t m1 = 0; m1 < m; m1++) {
            for (int64_t m2i = 0; m2i < m; m2i++) {
                double v_ee = 0.0;
                for (int64_t m3i = 0; m3i < m; m3i++) {
                    for (int64_t m4 = 0; m4 < m; m4++) {
                        double u_dir = u4[m1 * m3 + m2i * m2 + m3i * m + m4];
                        double u_exc = u4[m1 * m3 + m4 * m2 + m3i * m + m2i];
                        v_ee += u_dir * no[m3i * m + m4] + (u_dir - u_exc) * ns[m3i * m + m4];
                    }
                }
                e_ee += 0.5 * ns[m1 * m + m2i] * v_ee;
                if (vs)
                    vs[m2i * m + m1] = v_ee;
            }
        }
    }

    double dc_val = 0.0;
    double v_dc_a = 0.0;
    double v_dc_b = 0.0;
    if (dc_type == GDFT_DFTU_DC_FLL) {
        dc_val = 0.5 * u_val * n_tot * (n_tot - 1.0)
            - 0.5 * j_val * (n_tot_a * (n_tot_a - 1.0) + n_tot_b * (n_tot_b - 1.0));
        v_dc_a = u_val * (n_tot - 0.5) - j_val * (n_tot_a - 0.5);
        v_dc_b = u_val * (n_tot - 0.5) - j_val * (n_tot_b - 0.5);
    } else {
        double amf_fac = (m > 1) ? ((double)(m - 1) / (double)m) : 0.0;
        dc_val = u_val * n_tot_a * n_tot_b
            + 0.5 * (u_val - j_val) * amf_fac * (n_tot_a * n_tot_a + n_tot_b * n_tot_b);
        v_dc_a = u_val * n_tot_b + (u_val - j_val) * amf_fac * n_tot_a;
        v_dc_b = u_val * n_tot_a + (u_val - j_val) * amf_fac * n_tot_b;
    }

    for (int64_t i = 0; i < m; i++) {
        v_u[i * m + i] -= v_dc_a;
        if (n_spin == 2)
            v_u[m2 + i * m + i] -= v_dc_b;
    }

    *e_u = e_ee - dc_val;
    if (e_dc)
        *e_dc = dc_val;
    gdft_arena_free(mark);
    return 0;
}

int gdft_dftuv_intersite(int64_t n_orb_i, int64_t n_orb_j, int n_spin, double v_ij, const double *occ_ij,
    double *e_v, double *v_ij_out) {
    GDFT_SPAN_FN("corr_solid");
    if (n_orb_i <= 0 || n_orb_j <= 0 || (n_spin != 1 && n_spin != 2) || !occ_ij || !e_v || !v_ij_out)
        return -1;
    const int64_t mn = n_orb_i * n_orb_j;
    const double spin_fac = (n_spin == 1) ? 2.0 : 1.0;
    double e_sum = 0.0;
    for (int s = 0; s < n_spin; s++) {
        const double *ns = occ_ij + (size_t)s * (size_t)mn;
        double *vs = v_ij_out + (size_t)s * (size_t)mn;
        double norm2 = 0.0;
        for (int64_t k = 0; k < mn; k++) {
            double val = ns[k];
            norm2 += val * val;
            vs[k] = -v_ij * val;
        }
        e_sum += -0.5 * v_ij * norm2;
    }
    *e_v = spin_fac * e_sum;
    return 0;
}

int gdft_dftu_project(const gdft_blas *blas, int64_t nao, int64_t n_orb, const double *proj, const double *dm,
    double *occ) {
    GDFT_SPAN_FN("corr_solid");
    if (nao <= 0 || n_orb <= 0 || !proj || !dm || !occ)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(nao * n_orb) * sizeof(double));
    cs_dgemm(blas, NO_TRANS, NO_TRANS, nao, n_orb, nao, 1.0, dm, nao, proj, n_orb, 0.0, tmp, n_orb);
    cs_dgemm(blas, TRANS, NO_TRANS, n_orb, n_orb, nao, 1.0, proj, n_orb, tmp, n_orb, 0.0, occ, n_orb);
    gdft_arena_free(mark);
    return 0;
}

int gdft_dftu_unproject(const gdft_blas *blas, int64_t nao, int64_t n_orb, const double *proj, const double *v_u,
    double *v_ao) {
    GDFT_SPAN_FN("corr_solid");
    if (nao <= 0 || n_orb <= 0 || !proj || !v_u || !v_ao)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(nao * n_orb) * sizeof(double));
    cs_dgemm(blas, NO_TRANS, NO_TRANS, nao, n_orb, n_orb, 1.0, proj, n_orb, v_u, n_orb, 0.0, tmp, n_orb);
    cs_dgemm(blas, NO_TRANS, TRANS, nao, nao, n_orb, 1.0, tmp, n_orb, proj, n_orb, 1.0, v_ao, nao);
    gdft_arena_free(mark);
    return 0;
}

int gdft_dftuv_unproject(const gdft_blas *blas, int64_t nao, int64_t n_orb_i, int64_t n_orb_j, const double *proj_i,
    const double *proj_j, const double *v_ij, double *v_ao) {
    GDFT_SPAN_FN("corr_solid");
    if (nao <= 0 || n_orb_i <= 0 || n_orb_j <= 0 || !proj_i || !proj_j || !v_ij || !v_ao)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)(nao * n_orb_j) * sizeof(double));
    double *term = gdft_take((size_t)(nao * nao) * sizeof(double));
    cs_dgemm(blas, NO_TRANS, NO_TRANS, nao, n_orb_j, n_orb_i, 1.0, proj_i, n_orb_i, v_ij, n_orb_j, 0.0, tmp, n_orb_j);
    cs_dgemm(blas, NO_TRANS, TRANS, nao, nao, n_orb_j, 1.0, tmp, n_orb_j, proj_j, n_orb_j, 0.0, term, nao);
    for (int64_t a = 0; a < nao; a++)
        for (int64_t b = 0; b < nao; b++)
            v_ao[a * nao + b] += 0.5 * (term[a * nao + b] + term[b * nao + a]);
    gdft_arena_free(mark);
    return 0;
}

/* Linear-response Hubbard U (Cococcioni-de Gironcoli). */

static int cs_sym_pinv(const gdft_blas *blas, int64_t n, const double *mat, double cut, double *pinv, int *n_null) {
    const gdft_mark mark = gdft_arena_mark();
    double *sym = gdft_take((size_t)(n * n) * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double *v = gdft_take((size_t)(n * n) * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            sym[i * n + j] = 0.5 * (mat[i * n + j] + mat[j * n + i]);
    int rc = gdft_eigh_cols(blas, n, sym, w, v);
    if (rc != 0) {
        gdft_arena_free(mark);
        return rc;
    }
    double max_abs = 0.0;
    for (int64_t k = 0; k < n; k++) {
        double aw = fabs(w[k]);
        if (aw > max_abs)
            max_abs = aw;
    }
    double thresh = cut * (max_abs > 1.0 ? max_abs : 1.0);
    memset(pinv, 0, (size_t)(n * n) * sizeof(double));
    int nulls = 0;
    for (int64_t k = 0; k < n; k++) {
        if (fabs(w[k]) <= thresh) {
            nulls++;
            continue;
        }
        double inv_w = 1.0 / w[k];
        for (int64_t i = 0; i < n; i++) {
            double vi = v[i * n + k] * inv_w;
            for (int64_t j = 0; j < n; j++)
                pinv[i * n + j] += vi * v[j * n + k];
        }
    }
    if (n_null)
        *n_null = nulls;
    gdft_arena_free(mark);
    return 0;
}

static void cs_project_neutral(int64_t n, const double *src, double *dst) {
    const double inv_n = 1.0 / (double)n;
    double mean_all = 0.0;
    for (int64_t i = 0; i < n * n; i++)
        mean_all += src[i];
    mean_all *= inv_n * inv_n;
    for (int64_t i = 0; i < n; i++) {
        double r_mean = 0.0;
        for (int64_t k = 0; k < n; k++)
            r_mean += src[i * n + k];
        r_mean *= inv_n;
        for (int64_t j = 0; j < n; j++) {
            double c_mean = 0.0;
            for (int64_t k = 0; k < n; k++)
                c_mean += src[k * n + j];
            c_mean *= inv_n;
            dst[i * n + j] = src[i * n + j] - r_mean - c_mean + mean_all;
        }
    }
}

int gdft_dftu_lr_invert(const gdft_blas *blas, int64_t n_site, const double *chi0, const double *chi,
    const gdft_corr_solid_cfg *cfg, double *u_mat, double *u_site) {
    GDFT_SPAN_FN("corr_solid");
    if (n_site <= 0 || !chi0 || !chi || !u_mat || !u_site)
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);
    const gdft_mark mark = gdft_arena_mark();
    double *c0_use = gdft_take((size_t)(n_site * n_site) * sizeof(double));
    double *c1_use = gdft_take((size_t)(n_site * n_site) * sizeof(double));
    double *inv0 = gdft_take((size_t)(n_site * n_site) * sizeof(double));
    double *inv1 = gdft_take((size_t)(n_site * n_site) * sizeof(double));

    /* Check whether the constant neutrality mode lies in the null space of chi0. */
    double norm_col = 0.0;
    double norm_all = 0.0;
    for (int64_t i = 0; i < n_site; i++) {
        double rs = 0.0;
        for (int64_t j = 0; j < n_site; j++) {
            rs += chi0[i * n_site + j];
            norm_all += chi0[i * n_site + j] * chi0[i * n_site + j];
        }
        norm_col += rs * rs;
    }
    double neutral_tol = c.lr_neutral_tol * (1.0 + 1e2 * c.lr_alpha);
    int is_neutral = (n_site >= 2) && (sqrt(norm_col) <= neutral_tol * sqrt(norm_all + 1e-30));
    if (is_neutral) {
        cs_project_neutral(n_site, chi0, c0_use);
        cs_project_neutral(n_site, chi, c1_use);
    } else {
        memcpy(c0_use, chi0, (size_t)(n_site * n_site) * sizeof(double));
        memcpy(c1_use, chi, (size_t)(n_site * n_site) * sizeof(double));
    }

    int null0 = 0;
    int null1 = 0;
    if (cs_sym_pinv(blas, n_site, c0_use, c.eig_cut, inv0, &null0) != 0
        || cs_sym_pinv(blas, n_site, c1_use, c.eig_cut, inv1, &null1) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t k = 0; k < n_site * n_site; k++)
        u_mat[k] = inv0[k] - inv1[k];

    for (int64_t i = 0; i < n_site; i++) {
        if (is_neutral) {
            double off = 0.0;
            for (int64_t j = 0; j < n_site; j++)
                if (j != i)
                    off += u_mat[i * n_site + j];
            u_site[i] = u_mat[i * n_site + i] - off / (double)(n_site - 1);
        } else {
            u_site[i] = u_mat[i * n_site + i];
        }
    }
    gdft_arena_free(mark);
    return 0;
}

static int cs_mf_occ(const gdft_blas *blas, int64_t n, int64_t n_occ, const double *fock, double *occ_site) {
    const gdft_mark mark = gdft_arena_mark();
    double *w = gdft_take((size_t)n * sizeof(double));
    double *v = gdft_take((size_t)(n * n) * sizeof(double));
    int rc = gdft_eigh_cols(blas, n, fock, w, v);
    if (rc != 0) {
        gdft_arena_free(mark);
        return rc;
    }
    for (int64_t i = 0; i < n; i++) {
        double sum = 0.0;
        for (int64_t k = 0; k < n_occ; k++) {
            double c = v[i * n + k];
            sum += c * c;
        }
        occ_site[i] = 2.0 * sum;
    }
    gdft_arena_free(mark);
    return 0;
}

static int cs_hubbard_scf(const gdft_blas *blas, int64_t n, int64_t n_occ, const double *h0, const double *u_in,
    const double *alpha_vec, const gdft_corr_solid_cfg *c, double *occ_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *fock = gdft_take((size_t)(n * n) * sizeof(double));
    double *occ_new = gdft_take((size_t)n * sizeof(double));
    const int hist_max = c->diis_space;
    double *x_buf = gdft_take((size_t)(hist_max * n) * sizeof(double));
    double *e_buf = gdft_take((size_t)(hist_max * n) * sizeof(double));
    const double **x_ptrs = gdft_take((size_t)hist_max * sizeof(double *));
    const double **e_ptrs = gdft_take((size_t)hist_max * sizeof(double *));
    int n_hist = 0;

    for (int iter = 0; iter < c->max_iter; iter++) {
        memcpy(fock, h0, (size_t)(n * n) * sizeof(double));
        for (int64_t i = 0; i < n; i++)
            fock[i * n + i] += u_in[i] * occ_out[i] + alpha_vec[i];
        if (cs_mf_occ(blas, n, n_occ, fock, occ_new) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        double max_err = 0.0;
        int slot = n_hist % hist_max;
        for (int64_t i = 0; i < n; i++) {
            double r = occ_new[i] - occ_out[i];
            if (fabs(r) > max_err)
                max_err = fabs(r);
            x_buf[slot * n + i] = occ_out[i];
            e_buf[slot * n + i] = r;
        }
        if (max_err < c->scf_tol) {
            memcpy(occ_out, occ_new, (size_t)n * sizeof(double));
            gdft_arena_free(mark);
            return 0;
        }
        n_hist++;
        int cur_hist = (n_hist < hist_max) ? n_hist : hist_max;
        if (cur_hist >= 2) {
            for (int h = 0; h < cur_hist; h++) {
                x_ptrs[h] = x_buf + (size_t)h * (size_t)n;
                e_ptrs[h] = e_buf + (size_t)h * (size_t)n;
            }
            if (gdft_diis_extrap(blas, cur_hist, n, x_ptrs, NULL, e_ptrs, NULL, c->mix, c->diis_reg, occ_out, NULL)
                != 0) {
                for (int64_t i = 0; i < n; i++)
                    occ_out[i] += c->mix * (occ_new[i] - occ_out[i]);
            }
        } else {
            for (int64_t i = 0; i < n; i++)
                occ_out[i] += c->mix * (occ_new[i] - occ_out[i]);
        }
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_dftu_lr_hubbard(const gdft_blas *blas, int64_t n_site, const double *h0, const double *u_in, int64_t n_occ,
    const gdft_corr_solid_cfg *cfg, double *chi0, double *chi, double *u_mat, double *u_site) {
    GDFT_SPAN_FN("corr_solid");
    if (n_site <= 0 || n_occ <= 0 || n_occ >= n_site || !h0 || !u_in || !chi0 || !chi || !u_mat || !u_site)
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);
    const gdft_mark mark = gdft_arena_mark();
    double *occ0 = gdft_take((size_t)n_site * sizeof(double));
    double *alpha = gdft_take((size_t)n_site * sizeof(double));
    double *fock = gdft_take((size_t)(n_site * n_site) * sizeof(double));
    double *occ_p = gdft_take((size_t)n_site * sizeof(double));
    double *occ_m = gdft_take((size_t)n_site * sizeof(double));

    memset(alpha, 0, (size_t)n_site * sizeof(double));
    for (int64_t i = 0; i < n_site; i++)
        occ0[i] = 2.0 * (double)n_occ / (double)n_site;
    if (cs_hubbard_scf(blas, n_site, n_occ, h0, u_in, alpha, &c, occ0) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    const double da = c.lr_alpha;
    for (int64_t j = 0; j < n_site; j++) {
        /* Bare response at fixed self-consistent potential. */
        memcpy(fock, h0, (size_t)(n_site * n_site) * sizeof(double));
        for (int64_t i = 0; i < n_site; i++)
            fock[i * n_site + i] += u_in[i] * occ0[i];
        fock[j * n_site + j] += da;
        if (cs_mf_occ(blas, n_site, n_occ, fock, occ_p) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        fock[j * n_site + j] -= 2.0 * da;
        if (cs_mf_occ(blas, n_site, n_occ, fock, occ_m) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t i = 0; i < n_site; i++)
            chi0[i * n_site + j] = (occ_p[i] - occ_m[i]) / (2.0 * da);

        /* Self-consistent response. */
        memcpy(occ_p, occ0, (size_t)n_site * sizeof(double));
        alpha[j] = da;
        if (cs_hubbard_scf(blas, n_site, n_occ, h0, u_in, alpha, &c, occ_p) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        memcpy(occ_m, occ0, (size_t)n_site * sizeof(double));
        alpha[j] = -da;
        if (cs_hubbard_scf(blas, n_site, n_occ, h0, u_in, alpha, &c, occ_m) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        alpha[j] = 0.0;
        for (int64_t i = 0; i < n_site; i++)
            chi[i * n_site + j] = (occ_p[i] - occ_m[i]) / (2.0 * da);
    }

    int rc = gdft_dftu_lr_invert(blas, n_site, chi0, chi, &c, u_mat, u_site);
    gdft_arena_free(mark);
    return rc;
}

static int cs_lr_rgrid(const gdft_job *job, double *rvecs) {
    const int n_tv = job->n_tv;
    const int lim[3] = {
        (n_tv >= 1) ? 1 : 0,
        (n_tv >= 2) ? 1 : 0,
        (n_tv >= 3) ? 1 : 0
    };
    int nr = 0;
    rvecs[0] = 0.0;
    rvecs[1] = 0.0;
    rvecs[2] = 0.0;
    nr++;
    for (int i0 = -lim[0]; i0 <= lim[0]; i0++) {
        for (int i1 = -lim[1]; i1 <= lim[1]; i1++) {
            for (int i2 = -lim[2]; i2 <= lim[2]; i2++) {
                if (i0 == 0 && i1 == 0 && i2 == 0)
                    continue;
                for (int c = 0; c < 3; c++)
                    rvecs[3 * nr + c] = i0 * job->tv[0 + c] + i1 * job->tv[3 + c] + i2 * job->tv[6 + c];
                nr++;
            }
        }
    }
    return nr;
}

static int cs_lr_cphf_solve(gdft_wfn *wfn, const gdft_job *j_sup, const gdft_mol *msup,
    const gdft_grid *grid, int64_t n_site, const double *rhs, double *sol) {
    gdft_dfit df_pk;
    memset(&df_pk, 0, sizeof(df_pk));
    int has_df_pk = 0;
    gdft_df_store *saved_dfb = wfn->dfb;
    gdft_dfit saved_df = wfn->df;
    if (wfn->dfb && wfn->df.pack == 2 && wfn->schwarz && j_sup->func) {
        gdft_func pk_func = *j_sup->func;
        pk_func.hyb_x = 1.0;
        gdft_job pk_job = *j_sup;
        pk_job.func = &pk_func;
        if (gdft_dfit_init(&df_pk, &pk_job, msup, wfn->schwarz, NULL) != NULL && df_pk.pack == 0) {
            wfn->dfb = df_pk.store;
            wfn->df = df_pk;
            has_df_pk = 1;
        } else {
            gdft_dfit_free(&df_pk);
        }
    }
    const int rc = gdft_cphf_zvec_batch(wfn, j_sup, msup, grid, n_site, rhs, sol);
    if (has_df_pk) {
        wfn->dfb = saved_dfb;
        wfn->df = saved_df;
        gdft_dfit_free(&df_pk);
    }
    return rc;
}

int gdft_dftu_lr_job(const gdft_job *job, int64_t n_site, const int64_t *ao_starts, const int64_t *ao_stops,
    const gdft_corr_solid_cfg *cfg, double *chi0, double *chi, double *u_mat, double *u_site) {
    GDFT_SPAN_STAGE(_sp, "corr_solid", "dftu_lr_job");
    if (!job || job->natm < 1 || job->n_tv < 0 || job->n_tv > 3 || !job->bl || !job->ci || !job->ci->ovlp
        || n_site <= 0 || !ao_starts || !ao_stops || !chi0 || !chi || !u_mat || !u_site)
        return -1;

    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);
    const gdft_mark mark = gdft_arena_mark();
    double rvecs[27 * 3];
    const int nr = cs_lr_rgrid(job, rvecs);
    const int natm = job->natm;
    int *z_sup = gdft_take((size_t)(nr * natm) * sizeof(int));
    double *xyz_sup = gdft_take((size_t)(3 * nr * natm) * sizeof(double));
    if (!z_sup || !xyz_sup) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int m = 0; m < nr; m++) {
        for (int a = 0; a < natm; a++) {
            z_sup[m * natm + a] = job->z[a];
            for (int k = 0; k < 3; k++)
                xyz_sup[3 * (m * natm + a) + k] = job->xyz[3 * a + k] + rvecs[3 * m + k];
        }
    }

    gdft_job j_sup = *job;
    j_sup.natm = nr * natm;
    j_sup.z = z_sup;
    j_sup.xyz = xyz_sup;
    j_sup.charge = nr * job->charge;
    const int sm = (job->smult > 1) ? job->smult : 1;
    j_sup.smult = 1 + nr * (sm - 1);
    j_sup.n_tv = 0;
    j_sup.nthreads = c.nthreads;
    if (c.max_iter > 0 && (j_sup.scf_maxit <= 0 || c.max_iter < j_sup.scf_maxit))
        j_sup.scf_maxit = (int)c.max_iter;
    if (c.scf_tol > 0.0) {
        if (j_sup.scf_e_tol <= 0.0 || c.scf_tol < j_sup.scf_e_tol)
            j_sup.scf_e_tol = c.scf_tol;
        const double gtol = (sqrt(c.scf_tol) > 1.0e-5) ? sqrt(c.scf_tol) : 1.0e-5;
        if (j_sup.scf_err <= 0.0 || gtol < j_sup.scf_err)
            j_sup.scf_err = gtol;
        if (j_sup.cphf_conv <= 0.0 || c.scf_tol < j_sup.cphf_conv)
            j_sup.cphf_conv = c.scf_tol;
    }

    gdft_mol msup;
    memset(&msup, 0, sizeof(msup));
    if (gdft_mol_init(&msup, &j_sup) != 0) {
        gdft_arena_free(mark);
        return -2;
    }
    const int64_t nsup = msup.nao;
    const int64_t nao_uc = nsup / (int64_t)nr;
    for (int64_t s = 0; s < n_site; s++) {
        if (ao_starts[s] < 0 || ao_stops[s] <= ao_starts[s] || ao_stops[s] > nao_uc) {
            gdft_mol_free(&msup);
            gdft_arena_free(mark);
            return -1;
        }
    }

    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int is_dft = (j_sup.func && j_sup.func->is_dft);
    if (is_dft)
        gdft_grid_init_job(&grid, &msup, &j_sup, j_sup.func->level > 0, c.nthreads);

    gdft_wfn wfn;
    memset(&wfn, 0, sizeof(wfn));
    gdft_res sres;
    memset(&sres, 0, sizeof(sres));
    double mark_t = 0.0;
    const int scf_rc = gdft_scf_run(&wfn, &j_sup, &msup, is_dft ? &grid : NULL, NULL, 0, &sres, &mark_t);
    if (scf_rc != 0 || !wfn.C || !wfn.eps) {
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(mark);
        return -3;
    }

    const gdft_blas *bl = j_sup.bl;
    const gdft_cint *ci = j_sup.ci;
    const int ns = msup.nspin;
    const int64_t nmo = wfn.nmo;
    const double wgt = (ns == 1) ? 2.0 : 1.0;
    int64_t off[3] = { 0, 0, 0 };
    for (int sp = 0; sp < ns; sp++) {
        const int64_t no = msup.nel[sp];
        const int64_t nv = nmo - no;
        off[sp + 1] = off[sp] + no * nv;
    }
    const int64_t dim = off[ns];
    if (dim <= 0) {
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(mark);
        return -4;
    }

    /* Compute Lowdin S^{1/2} columns for the central unit cell (0 .. nao_uc - 1). */
    double *s_half_uc = gdft_take((size_t)(nsup * nao_uc) * sizeof(double));
    const gdft_mark smk = gdft_arena_mark();
    double *s_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
    double *s_eval = gdft_take((size_t)nsup * sizeof(double));
    double *s_evec = gdft_take((size_t)(nsup * nsup) * sizeof(double));
    double *vs_uc = gdft_take((size_t)(nsup * nao_uc) * sizeof(double));
    if (!s_half_uc || !s_sup || !s_eval || !s_evec || !vs_uc) {
        gdft_arena_free(smk);
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(mark);
        return -1;
    }
    const int64_t sh[2] = { 0, msup.nbas };
    const int64_t work = gdft_query_work(ci->ovlp, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env);
    gdft_int_mat(ci->ovlp, 0, work, s_sup, msup.ao_offs, sh, sh, 1, 1, nsup, nsup,
        msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, c.nthreads);
    if (gdft_eigh_cols(bl, nsup, s_sup, s_eval, s_evec) != 0) {
        gdft_arena_free(smk);
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(mark);
        return -5;
    }
    for (int64_t k = 0; k < nsup; k++) {
        const double sw = (s_eval[k] > 0.0) ? sqrt(s_eval[k]) : 0.0;
        for (int64_t mu = 0; mu < nao_uc; mu++)
            vs_uc[k * nao_uc + mu] = sw * s_evec[mu * nsup + k];
    }
    cs_dgemm(bl, NO_TRANS, NO_TRANS, nsup, nao_uc, nsup, 1.0, s_evec, nsup, vs_uc, nao_uc, 0.0, s_half_uc, nao_uc);
    gdft_arena_free(smk);

    /* Project site operators W_s = P_s P_s^T into occupied-virtual MO space. */
    double *rhs = gdft_take_zeros((size_t)(n_site * dim) * sizeof(double));
    double *rhs_w = gdft_take((size_t)(n_site * dim) * sizeof(double));
    double *sol = gdft_take_zeros((size_t)(n_site * dim) * sizeof(double));
    if (!rhs || !rhs_w || !sol) {
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(mark);
        return -1;
    }

    for (int sp = 0; sp < ns; sp++) {
        const int64_t no = msup.nel[sp];
        const int64_t nv = nmo - no;
        if (no <= 0 || nv <= 0)
            continue;
        const gdft_mark pm = gdft_arena_mark();
        const double *c_sp = wfn.C + (size_t)sp * (size_t)(nsup * nmo);
        const double *eps_sp = wfn.eps + (size_t)sp * (size_t)nmo;
        double *c_occ = gdft_take((size_t)(nsup * no) * sizeof(double));
        double *c_vir = gdft_take((size_t)(nsup * nv) * sizeof(double));
        double *co_sh = gdft_take((size_t)(no * nao_uc) * sizeof(double));
        double *cv_sh = gdft_take((size_t)(nv * nao_uc) * sizeof(double));
        if (!c_occ || !c_vir || !co_sh || !cv_sh) {
            gdft_arena_free(pm);
            gdft_wfn_free(&wfn, &j_sup);
            if (is_dft)
                gdft_grid_free(&grid);
            gdft_mol_free(&msup);
            gdft_arena_free(mark);
            return -1;
        }
        for (int64_t i = 0; i < nsup; i++) {
            memcpy(c_occ + i * no, c_sp + i * nmo, (size_t)no * sizeof(double));
            memcpy(c_vir + i * nv, c_sp + i * nmo + no, (size_t)nv * sizeof(double));
        }
        cs_dgemm(bl, TRANS, NO_TRANS, no, nao_uc, nsup, 1.0, c_occ, no, s_half_uc, nao_uc, 0.0, co_sh, nao_uc);
        cs_dgemm(bl, TRANS, NO_TRANS, nv, nao_uc, nsup, 1.0, c_vir, nv, s_half_uc, nao_uc, 0.0, cv_sh, nao_uc);
        const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
        if (n_site > 1 && bl->set_threads)
            bl->set_threads(1);
        const int nth_s = (n_site > 1 && c.nthreads > 1) ? c.nthreads : 1;
        (void)nth_s;
        #pragma omp parallel for schedule(static) num_threads(nth_s)
        for (int64_t s = 0; s < n_site; s++) {
            const int64_t a0 = ao_starts[s];
            const int64_t m_s = ao_stops[s] - a0;
            double *dst = rhs + s * dim + off[sp];
            cs_dgemm(bl, NO_TRANS, TRANS, no, nv, m_s, 1.0, co_sh + a0, nao_uc, cv_sh + a0, nao_uc, 0.0, dst, nv);
            double *dst_w = rhs_w + s * dim + off[sp];
            for (int64_t o = 0; o < no; o++) {
                const double eo = eps_sp[o];
                for (int64_t v = 0; v < nv; v++) {
                    const double gap = eps_sp[no + v] - eo;
                    dst_w[o * nv + v] = (fabs(gap) > c.eig_cut) ? (dst[o * nv + v] / gap) : 0.0;
                }
            }
        }
        if (n_site > 1 && bl->set_threads)
            bl->set_threads(prev_bt);
        gdft_arena_free(pm);
    }

    cs_dgemm(bl, NO_TRANS, TRANS, n_site, n_site, dim, -2.0 * wgt, rhs, dim, rhs_w, dim, 0.0, chi0, n_site);
    if (cs_lr_cphf_solve(&wfn, &j_sup, &msup, is_dft ? &grid : NULL, n_site, rhs, sol) != 0) {
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(mark);
        return -6;
    }
    cs_dgemm(bl, NO_TRANS, TRANS, n_site, n_site, dim, -2.0 * wgt, rhs, dim, sol, dim, 0.0, chi, n_site);
    for (int64_t i = 0; i < n_site; i++) {
        for (int64_t j = i + 1; j < n_site; j++) {
            const double sym = 0.5 * (chi[i * n_site + j] + chi[j * n_site + i]);
            chi[i * n_site + j] = sym;
            chi[j * n_site + i] = sym;
        }
    }

    const int inv_rc = gdft_dftu_lr_invert(bl, n_site, chi0, chi, &c, u_mat, u_site);
    gdft_wfn_free(&wfn, &j_sup);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&msup);
    gdft_arena_free(mark);
    return inv_rc;
}

/* Periodic / fragment DMET engine. */

int gdft_dmet_bath(const gdft_blas *blas, int64_t n_orb, int64_t n_imp, const double *rdm1,
    const gdft_corr_solid_cfg *cfg, int64_t *n_bath_out, double *emb_basis) {
    GDFT_SPAN_FN("corr_solid");
    if (n_orb <= 0 || n_imp <= 0 || n_imp >= n_orb || !rdm1 || !n_bath_out || !emb_basis)
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);
    const int64_t n_env = n_orb - n_imp;
    const gdft_mark mark = gdft_arena_mark();
    double *d_ei = gdft_take((size_t)(n_env * n_imp) * sizeof(double));
    double *gram = gdft_take((size_t)(n_imp * n_imp) * sizeof(double));
    double *w = gdft_take((size_t)n_imp * sizeof(double));
    double *v = gdft_take((size_t)(n_imp * n_imp) * sizeof(double));
    double *bath = gdft_take((size_t)(n_env * n_imp) * sizeof(double));

    for (int64_t e = 0; e < n_env; e++)
        for (int64_t i = 0; i < n_imp; i++)
            d_ei[e * n_imp + i] = rdm1[(n_imp + e) * n_orb + i];

    cs_dgemm(blas, TRANS, NO_TRANS, n_imp, n_imp, n_env, 1.0, d_ei, n_imp, d_ei, n_imp, 0.0, gram, n_imp);
    if (gdft_eigh_cols(blas, n_imp, gram, w, v) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    int64_t nb = 0;
    const double cut2 = c.eig_cut * c.eig_cut;
    for (int64_t k = n_imp - 1; k >= 0; k--) {
        if (w[k] <= cut2)
            continue;
        double inv_s = 1.0 / sqrt(w[k]);
        for (int64_t e = 0; e < n_env; e++) {
            double sum = 0.0;
            for (int64_t i = 0; i < n_imp; i++)
                sum += d_ei[e * n_imp + i] * v[i * n_imp + k];
            bath[e * n_imp + nb] = sum * inv_s;
        }
        /* Modified Gram-Schmidt orthonormalization against previously kept bath vectors. */
        for (int pass = 0; pass < 2; pass++) {
            for (int64_t j = 0; j < nb; j++) {
                double dot = 0.0;
                for (int64_t e = 0; e < n_env; e++)
                    dot += bath[e * n_imp + j] * bath[e * n_imp + nb];
                for (int64_t e = 0; e < n_env; e++)
                    bath[e * n_imp + nb] -= dot * bath[e * n_imp + j];
            }
        }
        double nrm = 0.0;
        for (int64_t e = 0; e < n_env; e++)
            nrm += bath[e * n_imp + nb] * bath[e * n_imp + nb];
        if (nrm > cut2) {
            double inv_n = 1.0 / sqrt(nrm);
            for (int64_t e = 0; e < n_env; e++)
                bath[e * n_imp + nb] *= inv_n;
            nb++;
        }
    }

    const int64_t n_emb = n_imp + nb;
    memset(emb_basis, 0, (size_t)(n_orb * n_emb) * sizeof(double));
    for (int64_t i = 0; i < n_imp; i++)
        emb_basis[i * n_emb + i] = 1.0;
    for (int64_t e = 0; e < n_env; e++)
        for (int64_t b = 0; b < nb; b++)
            emb_basis[(n_imp + e) * n_emb + (n_imp + b)] = bath[e * n_imp + b];

    *n_bath_out = nb;
    gdft_arena_free(mark);
    return 0;
}

int gdft_dmet_kspace_rdm1(const gdft_blas *blas, int64_t nk, int64_t n_cell, int64_t n_occ_tot,
    const double *hk_re, const double *hk_im, const double *kpts_frac, const double *rvecs, int64_t n_r,
    double *rdm1_real) {
    GDFT_SPAN_FN("corr_solid");
    if (nk <= 0 || n_cell <= 0 || n_r <= 0 || n_occ_tot < 0 || n_occ_tot > nk * n_cell || !hk_re || !hk_im
        || !kpts_frac || !rvecs || !rdm1_real)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t n_tot = nk * n_cell;
    const int64_t cc = n_cell * n_cell;
    double *all_e = gdft_take((size_t)n_tot * sizeof(double));
    double *vr = gdft_take((size_t)(nk * cc) * sizeof(double));
    double *vi = gdft_take((size_t)(nk * cc) * sizeof(double));
    int64_t *order = gdft_take((size_t)n_tot * sizeof(int64_t));
    double *occ_k = gdft_take((size_t)n_tot * sizeof(double));
    double *dk_re = gdft_take((size_t)(nk * cc) * sizeof(double));
    double *dk_im = gdft_take((size_t)(nk * cc) * sizeof(double));

    for (int64_t k = 0; k < nk; k++) {
        if (gdft_zheev(blas, n_cell, hk_re + k * cc, hk_im + k * cc, all_e + k * n_cell, vr + k * cc, vi + k * cc)
            != 0) {
            gdft_arena_free(mark);
            return -1;
        }
    }
    for (int64_t idx = 0; idx < n_tot; idx++)
        order[idx] = idx;
    for (int64_t i = 1; i < n_tot; i++) {
        int64_t key = order[i];
        double ek = all_e[key];
        int64_t j = i - 1;
        while (j >= 0 && all_e[order[j]] > ek) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }
    memset(occ_k, 0, (size_t)n_tot * sizeof(double));
    for (int64_t i = 0; i < n_occ_tot; i++)
        occ_k[order[i]] = 1.0;

    for (int64_t k = 0; k < nk; k++) {
        const double *cr = vr + k * cc;
        const double *ci = vi + k * cc;
        double *dr = dk_re + k * cc;
        double *di = dk_im + k * cc;
        for (int64_t p = 0; p < n_cell; p++) {
            for (int64_t q = 0; q < n_cell; q++) {
                double sr = 0.0;
                double si = 0.0;
                for (int64_t b = 0; b < n_cell; b++) {
                    double oc = occ_k[k * n_cell + b];
                    if (oc == 0.0)
                        continue;
                    double pr = cr[p * n_cell + b];
                    double pi = ci[p * n_cell + b];
                    double qr = cr[q * n_cell + b];
                    double qi = ci[q * n_cell + b];
                    sr += oc * (pr * qr + pi * qi);
                    si += oc * (pi * qr - pr * qi);
                }
                dr[p * n_cell + q] = sr;
                di[p * n_cell + q] = si;
            }
        }
    }

    const int64_t n_orb = n_r * n_cell;
    const double inv_nk = 1.0 / (double)nk;
    for (int64_t r1 = 0; r1 < n_r; r1++) {
        for (int64_t r2 = 0; r2 < n_r; r2++) {
            double dx = rvecs[r1 * 3 + 0] - rvecs[r2 * 3 + 0];
            double dy = rvecs[r1 * 3 + 1] - rvecs[r2 * 3 + 1];
            double dz = rvecs[r1 * 3 + 2] - rvecs[r2 * 3 + 2];
            for (int64_t p = 0; p < n_cell; p++) {
                for (int64_t q = 0; q < n_cell; q++) {
                    double sum = 0.0;
                    for (int64_t k = 0; k < nk; k++) {
                        double phase = 2.0 * _CS_PI
                            * (kpts_frac[k * 3 + 0] * dx + kpts_frac[k * 3 + 1] * dy + kpts_frac[k * 3 + 2] * dz);
                        double cp = cos(phase);
                        double sp = sin(phase);
                        double dr = dk_re[k * cc + p * n_cell + q];
                        double di = dk_im[k * cc + p * n_cell + q];
                        sum += cp * dr - sp * di;
                    }
                    rdm1_real[(r1 * n_cell + p) * n_orb + (r2 * n_cell + q)] = sum * inv_nk;
                }
            }
        }
    }
    gdft_arena_free(mark);
    return 0;
}

static void cs_build_fci_sector(int n_orb, int n_imp, const double *h1, double u_val, const uint32_t *dets_a,
    int64_t da, const uint32_t *dets_b, int64_t db, double *ham) {
    const int64_t dim = da * db;
    const uint32_t imp_mask = (n_imp > 0) ? ((1u << (unsigned)n_imp) - 1u) : 0u;
    memset(ham, 0, (size_t)(dim * dim) * sizeof(double));

    for (int64_t ia = 0; ia < da; ia++) {
        uint32_t sa = dets_a[ia];
        double e1a = 0.0;
        for (int p = 0; p < n_orb; p++)
            if (sa & (1u << (unsigned)p))
                e1a += h1[p * n_orb + p];
        for (int64_t ib = 0; ib < db; ib++) {
            uint32_t sb = dets_b[ib];
            double e1b = 0.0;
            for (int p = 0; p < n_orb; p++)
                if (sb & (1u << (unsigned)p))
                    e1b += h1[p * n_orb + p];
            double eu = u_val * (double)cs_popcount32((sa & sb) & imp_mask);
            int64_t idx = ia * db + ib;
            ham[idx * dim + idx] = e1a + e1b + eu;
        }
    }

    for (int p = 0; p < n_orb; p++) {
        for (int q = 0; q < n_orb; q++) {
            if (p == q)
                continue;
            double hpq = h1[p * n_orb + q];
            if (hpq == 0.0)
                continue;
            uint32_t bp = 1u << (unsigned)p;
            uint32_t bq = 1u << (unsigned)q;
            for (int64_t ia = 0; ia < da; ia++) {
                uint32_t sa = dets_a[ia];
                if (!(sa & bq) || (sa & bp))
                    continue;
                uint32_t sa2 = (sa ^ bq) | bp;
                int64_t ja = cs_det_find(dets_a, da, sa2);
                double val = cs_fermi_sign(sa, p, q) * hpq;
                for (int64_t ib = 0; ib < db; ib++)
                    ham[(ja * db + ib) * dim + (ia * db + ib)] += val;
            }
            for (int64_t ib = 0; ib < db; ib++) {
                uint32_t sb = dets_b[ib];
                if (!(sb & bq) || (sb & bp))
                    continue;
                uint32_t sb2 = (sb ^ bq) | bp;
                int64_t jb = cs_det_find(dets_b, db, sb2);
                double val = cs_fermi_sign(sb, p, q) * hpq;
                for (int64_t ia = 0; ia < da; ia++)
                    ham[(ia * db + jb) * dim + (ia * db + ib)] += val;
            }
        }
    }
}

typedef struct {
    int64_t src;
    int64_t dst;
    double val;
} cs_fci_hop;

typedef struct {
    int64_t da;
    int64_t db;
    int64_t dim;
    int64_t na_hop;
    int64_t nb_hop;
    const double *diag;
    const cs_fci_hop *ahop;
    const cs_fci_hop *bhop;
} cs_fci_ctx;

/* Matrix-free FCI Hamiltonian action H * X for nvec row-major CI vectors. */
static int cs_fci_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    const cs_fci_ctx *ctx = (const cs_fci_ctx *)vctx;
    const int64_t da = ctx->da;
    const int64_t db = ctx->db;
    const int64_t dim = ctx->dim;
    for (int64_t iv = 0; iv < nvec; iv++) {
        const double *xv = x + iv * dim;
        double *axv = ax + iv * dim;
        for (int64_t i = 0; i < dim; i++)
            axv[i] = ctx->diag[i] * xv[i];
        for (int64_t k = 0; k < ctx->na_hop; k++) {
            const double val = ctx->ahop[k].val;
            const double *src = xv + ctx->ahop[k].src * db;
            double *dst = axv + ctx->ahop[k].dst * db;
            for (int64_t ib = 0; ib < db; ib++)
                dst[ib] += val * src[ib];
        }
        for (int64_t k = 0; k < ctx->nb_hop; k++) {
            const double val = ctx->bhop[k].val;
            const int64_t s = ctx->bhop[k].src;
            const int64_t d = ctx->bhop[k].dst;
            for (int64_t ia = 0; ia < da; ia++)
                axv[ia * db + d] += val * xv[ia * db + s];
        }
    }
    return 0;
}

static int cs_fci_ground_rdm1(const gdft_blas *blas, int n_orb, int n_imp, int n_a, int n_b, const double *h1,
    double u_val, double *e0_out, double *e2_out, double *rdm1_out) {
    const int64_t da = cs_comb(n_orb, n_a);
    const int64_t db = cs_comb(n_orb, n_b);
    const int64_t dim = da * db;
    if (dim <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t max_ah = (da * (int64_t)n_a * (int64_t)(n_orb - n_a)) + 1;
    const int64_t max_bh = (db * (int64_t)n_b * (int64_t)(n_orb - n_b)) + 1;
    uint32_t *dets_a = gdft_take((size_t)da * sizeof(uint32_t));
    uint32_t *dets_b = gdft_take((size_t)db * sizeof(uint32_t));
    double *diag = gdft_take((size_t)dim * sizeof(double));
    double *psi = gdft_take((size_t)dim * sizeof(double));
    cs_fci_hop *ahop = gdft_take((size_t)max_ah * sizeof(cs_fci_hop));
    cs_fci_hop *bhop = gdft_take((size_t)max_bh * sizeof(cs_fci_hop));
    if (!dets_a || !dets_b || !diag || !psi || !ahop || !bhop) {
        gdft_arena_free(mark);
        return -1;
    }
    int64_t ca = 0;
    int64_t cb = 0;
    cs_gen_dets(n_orb, n_a, dets_a, &ca);
    cs_gen_dets(n_orb, n_b, dets_b, &cb);

    const uint32_t imp_mask = (n_imp > 0) ? ((1u << (unsigned)n_imp) - 1u) : 0u;
    for (int64_t ia = 0; ia < da; ia++) {
        uint32_t sa = dets_a[ia];
        double e1a = 0.0;
        for (int p = 0; p < n_orb; p++)
            if (sa & (1u << (unsigned)p))
                e1a += h1[p * n_orb + p];
        for (int64_t ib = 0; ib < db; ib++) {
            uint32_t sb = dets_b[ib];
            double e1b = 0.0;
            for (int p = 0; p < n_orb; p++)
                if (sb & (1u << (unsigned)p))
                    e1b += h1[p * n_orb + p];
            double eu = u_val * (double)cs_popcount32((sa & sb) & imp_mask);
            diag[ia * db + ib] = e1a + e1b + eu;
        }
    }

    int64_t na_hop = 0;
    int64_t nb_hop = 0;
    for (int p = 0; p < n_orb; p++) {
        for (int q = 0; q < n_orb; q++) {
            if (p == q)
                continue;
            double hpq = h1[p * n_orb + q];
            if (hpq == 0.0)
                continue;
            uint32_t bp = 1u << (unsigned)p;
            uint32_t bq = 1u << (unsigned)q;
            for (int64_t ia = 0; ia < da; ia++) {
                uint32_t sa = dets_a[ia];
                if (!(sa & bq) || (sa & bp))
                    continue;
                int64_t ja = cs_det_find(dets_a, da, (sa ^ bq) | bp);
                ahop[na_hop].src = ia;
                ahop[na_hop].dst = ja;
                ahop[na_hop].val = cs_fermi_sign(sa, p, q) * hpq;
                na_hop++;
            }
            for (int64_t ib = 0; ib < db; ib++) {
                uint32_t sb = dets_b[ib];
                if (!(sb & bq) || (sb & bp))
                    continue;
                int64_t jb = cs_det_find(dets_b, db, (sb ^ bq) | bp);
                bhop[nb_hop].src = ib;
                bhop[nb_hop].dst = jb;
                bhop[nb_hop].val = cs_fermi_sign(sb, p, q) * hpq;
                nb_hop++;
            }
        }
    }

    cs_fci_ctx fci_ctx = { da, db, dim, na_hop, nb_hop, diag, ahop, bhop };
    gdft_dav_cfg dcfg;
    memset(&dcfg, 0, sizeof(dcfg));
    dcfg.nroots = 1;
    dcfg.ntrack = (dim >= 4) ? 2 : 1;
    dcfg.maxsub = (dim < 32) ? dim : 32;
    dcfg.maxit = 200;
    dcfg.tol = 1e-12;
    dcfg.precond_flr = 1e-6;
    dcfg.orth_tol = 1e-12;
    dcfg.nthreads = 1;
    double e0_val = 0.0;
    int dav_iters = 0;
    int dav_conv = 0;
    if (gdft_krylov_davidson(blas, dim, cs_fci_matvec, &fci_ctx, diag, NULL, 0, &dcfg,
            &e0_val, psi, &dav_iters, &dav_conv) != 0 || dav_conv < 1) {
        gdft_arena_free(mark);
        return -1;
    }

    double e2 = 0.0;
    memset(rdm1_out, 0, (size_t)(n_orb * n_orb) * sizeof(double));
    for (int64_t ia = 0; ia < da; ia++) {
        uint32_t sa = dets_a[ia];
        for (int64_t ib = 0; ib < db; ib++) {
            uint32_t sb = dets_b[ib];
            double w = psi[ia * db + ib];
            double w2 = w * w;
            e2 += u_val * (double)cs_popcount32((sa & sb) & imp_mask) * w2;
            for (int p = 0; p < n_orb; p++) {
                uint32_t bp = 1u << (unsigned)p;
                double occ_p = (double)(((sa & bp) != 0u) + ((sb & bp) != 0u));
                rdm1_out[p * n_orb + p] += occ_p * w2;
            }
        }
    }

    for (int p = 0; p < n_orb; p++) {
        for (int q = 0; q < n_orb; q++) {
            if (p == q)
                continue;
            uint32_t bp = 1u << (unsigned)p;
            uint32_t bq = 1u << (unsigned)q;
            double val = 0.0;
            for (int64_t ia = 0; ia < da; ia++) {
                uint32_t sa = dets_a[ia];
                if (!(sa & bq) || (sa & bp))
                    continue;
                int64_t ja = cs_det_find(dets_a, da, (sa ^ bq) | bp);
                double sgn = cs_fermi_sign(sa, p, q);
                for (int64_t ib = 0; ib < db; ib++)
                    val += sgn * psi[ja * db + ib] * psi[ia * db + ib];
            }
            for (int64_t ib = 0; ib < db; ib++) {
                uint32_t sb = dets_b[ib];
                if (!(sb & bq) || (sb & bp))
                    continue;
                int64_t jb = cs_det_find(dets_b, db, (sb ^ bq) | bp);
                double sgn = cs_fermi_sign(sb, p, q);
                for (int64_t ia = 0; ia < da; ia++)
                    val += sgn * psi[ia * db + jb] * psi[ia * db + ib];
            }
            rdm1_out[p * n_orb + q] = val;
        }
    }

    if (e0_out)
        *e0_out = e0_val;
    if (e2_out)
        *e2_out = e2;
    gdft_arena_free(mark);
    return 0;
}

static int cs_dmet_eval_mu(const gdft_blas *blas, int n_emb, int n_imp, int n_e_spin, const double *h_emb0,
    double u_val, double mu, double *n_imp_out, double *e2_out, double *rdm1_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *h_mu = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
    memcpy(h_mu, h_emb0, (size_t)(n_emb * n_emb) * sizeof(double));
    for (int i = 0; i < n_imp; i++)
        h_mu[i * n_emb + i] -= mu;
    double e0 = 0.0;
    int rc = cs_fci_ground_rdm1(blas, n_emb, n_imp, n_e_spin, n_e_spin, h_mu, u_val, &e0, e2_out, rdm1_out);
    gdft_arena_free(mark);
    if (rc != 0)
        return rc;
    double n_sum = 0.0;
    for (int i = 0; i < n_imp; i++)
        n_sum += rdm1_out[i * n_emb + i];
    *n_imp_out = n_sum;
    return 0;
}

int gdft_dmet_hubbard(const gdft_blas *blas, int64_t n_site, int64_t n_imp, int64_t n_occ_spin, const double *h1,
    double u_val, double target_n_imp, const gdft_corr_solid_cfg *cfg, gdft_dmet_res *res, double *rdm1_emb) {
    GDFT_SPAN_FN("corr_solid");
    if (n_site <= 0 || n_imp <= 0 || n_imp >= n_site || n_occ_spin <= 0 || n_occ_spin >= n_site || !h1 || !res)
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);
    memset(res, 0, sizeof(*res));
    const gdft_mark mark = gdft_arena_mark();

    /* Mean-field 1-RDM from h1. */
    double *evals = gdft_take((size_t)n_site * sizeof(double));
    double *evecs = gdft_take((size_t)(n_site * n_site) * sizeof(double));
    double *rdm1 = gdft_take((size_t)(n_site * n_site) * sizeof(double));
    if (gdft_eigh_cols(blas, n_site, h1, evals, evecs) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    cs_dgemm(blas, NO_TRANS, TRANS, n_site, n_site, n_occ_spin, 1.0, evecs, n_site, evecs, n_site, 0.0, rdm1, n_site);

    /* Exact Schmidt bath and embedding basis T. */
    int64_t n_bath = 0;
    double *t_mat = gdft_take((size_t)(n_site * (2 * n_imp)) * sizeof(double));
    if (gdft_dmet_bath(blas, n_site, n_imp, rdm1, &c, &n_bath, t_mat) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const int64_t n_emb = n_imp + n_bath;

    /* Project h1 and rdm1 into the embedding basis. */
    double *tmp = gdft_take((size_t)(n_site * n_emb) * sizeof(double));
    double *h_emb0 = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
    double *d_emb0 = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
    cs_dgemm(blas, NO_TRANS, NO_TRANS, n_site, n_emb, n_site, 1.0, h1, n_site, t_mat, n_emb, 0.0, tmp, n_emb);
    cs_dgemm(blas, TRANS, NO_TRANS, n_emb, n_emb, n_site, 1.0, t_mat, n_emb, tmp, n_emb, 0.0, h_emb0, n_emb);
    cs_dgemm(blas, NO_TRANS, NO_TRANS, n_site, n_emb, n_site, 1.0, rdm1, n_site, t_mat, n_emb, 0.0, tmp, n_emb);
    cs_dgemm(blas, TRANS, NO_TRANS, n_emb, n_emb, n_site, 1.0, t_mat, n_emb, tmp, n_emb, 0.0, d_emb0, n_emb);

    double tr_emb = 0.0;
    for (int64_t i = 0; i < n_emb; i++)
        tr_emb += d_emb0[i * n_emb + i];
    int n_e_spin = (int)llround(tr_emb);
    if (n_e_spin < 1)
        n_e_spin = 1;
    if (n_e_spin >= (int)n_emb)
        n_e_spin = (int)n_emb - 1;

    double *d_imp = gdft_take((size_t)(n_emb * n_emb) * sizeof(double));
    double mu = 0.5 * u_val;
    double n_cur = 0.0;
    double e2 = 0.0;
    if (cs_dmet_eval_mu(blas, (int)n_emb, (int)n_imp, n_e_spin, h_emb0, u_val, mu, &n_cur, &e2, d_imp) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    int iters = 1;
    int converged = (fabs(n_cur - target_n_imp) <= c.mu_tol);
    if (!converged) {
        double lo = mu;
        double hi = mu;
        double f_lo = n_cur - target_n_imp;
        double f_hi = f_lo;
        double step = (fabs(u_val) > 1.0 ? fabs(u_val) : 1.0);
        for (int b = 0; b < 32 && f_lo > 0.0; b++) {
            lo -= step;
            step *= 2.0;
            if (cs_dmet_eval_mu(blas, (int)n_emb, (int)n_imp, n_e_spin, h_emb0, u_val, lo, &n_cur, &e2, d_imp) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            f_lo = n_cur - target_n_imp;
            iters++;
        }
        step = (fabs(u_val) > 1.0 ? fabs(u_val) : 1.0);
        for (int b = 0; b < 32 && f_hi < 0.0; b++) {
            hi += step;
            step *= 2.0;
            if (cs_dmet_eval_mu(blas, (int)n_emb, (int)n_imp, n_e_spin, h_emb0, u_val, hi, &n_cur, &e2, d_imp) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            f_hi = n_cur - target_n_imp;
            iters++;
        }
        for (int it = 0; it < c.max_iter; it++) {
            double mid = 0.5 * (lo + hi);
            if (fabs(f_hi - f_lo) > 1e-14) {
                double sec = lo - f_lo * (hi - lo) / (f_hi - f_lo);
                if (sec > lo + 0.1 * (hi - lo) && sec < hi - 0.1 * (hi - lo))
                    mid = sec;
            }
            if (cs_dmet_eval_mu(blas, (int)n_emb, (int)n_imp, n_e_spin, h_emb0, u_val, mid, &n_cur, &e2, d_imp) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            iters++;
            double f_mid = n_cur - target_n_imp;
            mu = mid;
            if (fabs(f_mid) <= c.mu_tol || fabs(hi - lo) <= 1e-13) {
                converged = (fabs(f_mid) <= c.mu_tol);
                break;
            }
            if (f_mid < 0.0) {
                lo = mid;
                f_lo = f_mid;
            } else {
                hi = mid;
                f_hi = f_mid;
            }
        }
    }

    double e1 = 0.0;
    for (int64_t i = 0; i < n_imp; i++)
        for (int64_t q = 0; q < n_emb; q++)
            e1 += h_emb0[i * n_emb + q] * d_imp[q * n_emb + i];

    res->e_frag = e1 + e2;
    res->e_site = res->e_frag / (double)n_imp;
    res->mu = mu;
    res->n_imp_elec = n_cur;
    res->n_bath = n_bath;
    res->n_emb = n_emb;
    res->mu_iters = iters;
    res->converged = converged;
    if (rdm1_emb)
        memcpy(rdm1_emb, d_imp, (size_t)(n_emb * n_emb) * sizeof(double));
    gdft_arena_free(mark);
    return 0;
}

/* DMFT Matsubara grid, local Green's function, ED impurity solver, bath fit, and self-consistency. */

int gdft_dmft_matsubara_grid(double beta, int n_matsubara, double *omega) {
    GDFT_SPAN_FN("corr_solid");
    if (beta <= 0.0 || n_matsubara <= 0 || !omega)
        return -1;
    const double fac = _CS_PI / beta;
    for (int n = 0; n < n_matsubara; n++)
        omega[n] = (double)(2 * n + 1) * fac;
    return 0;
}

int gdft_dmft_gloc(int64_t nk, const double *eps_k, const double *weights, double mu, int n_matsubara,
    const double *omega, const double *sigma_re, const double *sigma_im, double *gloc_re, double *gloc_im) {
    GDFT_SPAN_FN("corr_solid");
    if (nk <= 0 || n_matsubara <= 0 || !eps_k || !weights || !omega || !sigma_re || !sigma_im || !gloc_re || !gloc_im)
        return -1;
    for (int iw = 0; iw < n_matsubara; iw++) {
        double zr = mu - sigma_re[iw];
        double zi = omega[iw] - sigma_im[iw];
        double sr = 0.0;
        double si = 0.0;
        for (int64_t k = 0; k < nk; k++) {
            double dr = zr - eps_k[k];
            double di = zi;
            double inv_d = 1.0 / (dr * dr + di * di);
            double wk = weights[k];
            sr += wk * dr * inv_d;
            si -= wk * di * inv_d;
        }
        gloc_re[iw] = sr;
        gloc_im[iw] = si;
    }
    return 0;
}

typedef struct {
    int64_t da;
    int64_t db;
    int64_t dim;
    double *evals;
    double *evecs;
} cs_ed_sector;

int gdft_dmft_aim_ed(const gdft_blas *blas, double eps_imp, double mu, double u_val, int n_bath,
    const double *eps_bath, const double *v_bath, double beta, int n_matsubara, const double *omega,
    const gdft_corr_solid_cfg *cfg, double *g_re, double *g_im, double *n_imp_out, double *docc_out,
    double *e_imp_out) {
    GDFT_SPAN_FN("corr_solid");
    if (n_bath < 0 || beta <= 0.0 || n_matsubara <= 0 || !omega || !g_re || !g_im)
        return -1;
    if (n_bath > 0 && (!eps_bath || !v_bath))
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);

    const int n_orb = 1 + n_bath;
    const int n_sec = (n_orb + 1) * (n_orb + 1);
    const gdft_mark mark = gdft_arena_mark();

    double *h1 = gdft_take((size_t)(n_orb * n_orb) * sizeof(double));
    memset(h1, 0, (size_t)(n_orb * n_orb) * sizeof(double));
    h1[0] = eps_imp - mu;
    for (int b = 0; b < n_bath; b++) {
        h1[(b + 1) * n_orb + (b + 1)] = eps_bath[b];
        h1[0 * n_orb + (b + 1)] = v_bath[b];
        h1[(b + 1) * n_orb + 0] = v_bath[b];
    }

    uint32_t **dets = gdft_take((size_t)(n_orb + 1) * sizeof(uint32_t *));
    int64_t *n_dets = gdft_take((size_t)(n_orb + 1) * sizeof(int64_t));
    for (int ne = 0; ne <= n_orb; ne++) {
        int64_t cnt = cs_comb(n_orb, ne);
        dets[ne] = gdft_take((size_t)cnt * sizeof(uint32_t));
        cs_gen_dets(n_orb, ne, dets[ne], &n_dets[ne]);
    }

    cs_ed_sector *secs = gdft_take((size_t)n_sec * sizeof(cs_ed_sector));
    double e_min = 1e300;
    for (int na = 0; na <= n_orb; na++) {
        for (int nb = 0; nb <= n_orb; nb++) {
            cs_ed_sector *s = &secs[na * (n_orb + 1) + nb];
            s->da = n_dets[na];
            s->db = n_dets[nb];
            s->dim = s->da * s->db;
            s->evals = gdft_take((size_t)s->dim * sizeof(double));
            s->evecs = gdft_take((size_t)(s->dim * s->dim) * sizeof(double));
            const gdft_mark hmark = gdft_arena_mark();
            double *ham = gdft_take((size_t)(s->dim * s->dim) * sizeof(double));
            cs_build_fci_sector(n_orb, 1, h1, u_val, dets[na], s->da, dets[nb], s->db, ham);
            const int eig_rc = gdft_eigh_cols(blas, s->dim, ham, s->evals, s->evecs);
            gdft_arena_free(hmark);
            if (eig_rc != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            if (s->evals[0] < e_min)
                e_min = s->evals[0];
        }
    }

    double z_part = 0.0;
    double n_imp_sum = 0.0;
    double docc_sum = 0.0;
    double e_sum = 0.0;
    for (int na = 0; na <= n_orb; na++) {
        for (int nb = 0; nb <= n_orb; nb++) {
            const cs_ed_sector *s = &secs[na * (n_orb + 1) + nb];
            for (int64_t k = 0; k < s->dim; k++) {
                double x = beta * (s->evals[k] - e_min);
                if (x > c.exp_cut)
                    break;
                double wk = exp(-x);
                z_part += wk;
                e_sum += wk * s->evals[k];
                double ni = 0.0;
                double dd = 0.0;
                for (int64_t ia = 0; ia < s->da; ia++) {
                    int oa = (dets[na][ia] & 1u) ? 1 : 0;
                    for (int64_t ib = 0; ib < s->db; ib++) {
                        int ob = (dets[nb][ib] & 1u) ? 1 : 0;
                        double c = s->evecs[(ia * s->db + ib) * s->dim + k];
                        double c2 = c * c;
                        ni += (double)(oa + ob) * c2;
                        dd += (double)(oa & ob) * c2;
                    }
                }
                n_imp_sum += wk * ni;
                docc_sum += wk * dd;
            }
        }
    }

    memset(g_re, 0, (size_t)n_matsubara * sizeof(double));
    memset(g_im, 0, (size_t)n_matsubara * sizeof(double));
    const double inv_z = 1.0 / z_part;

    for (int na = 0; na < n_orb; na++) {
        int64_t *map_a = gdft_take((size_t)n_dets[na] * sizeof(int64_t));
        for (int64_t ia = 0; ia < n_dets[na]; ia++) {
            uint32_t sa = dets[na][ia];
            map_a[ia] = (sa & 1u) ? -1 : cs_det_find(dets[na + 1], n_dets[na + 1], sa | 1u);
        }
        for (int nb = 0; nb <= n_orb; nb++) {
            const cs_ed_sector *sk = &secs[na * (n_orb + 1) + nb];
            const cs_ed_sector *sm = &secs[(na + 1) * (n_orb + 1) + nb];
            double *c_psi = gdft_take((size_t)sm->dim * sizeof(double));
            for (int64_t k = 0; k < sk->dim; k++) {
                double xk = beta * (sk->evals[k] - e_min);
                double wk = (xk <= c.exp_cut) ? exp(-xk) : 0.0;
                double xm0 = beta * (sm->evals[0] - e_min);
                if (wk < c.boltz_cut && xm0 > c.exp_cut)
                    continue;
                memset(c_psi, 0, (size_t)sm->dim * sizeof(double));
                for (int64_t ia = 0; ia < sk->da; ia++) {
                    int64_t ja = map_a[ia];
                    if (ja < 0)
                        continue;
                    for (int64_t ib = 0; ib < sk->db; ib++)
                        c_psi[ja * sm->db + ib] = sk->evecs[(ia * sk->db + ib) * sk->dim + k];
                }
                for (int64_t m = 0; m < sm->dim; m++) {
                    double xm = beta * (sm->evals[m] - e_min);
                    double wm = (xm <= c.exp_cut) ? exp(-xm) : 0.0;
                    if (wk + wm < c.boltz_cut)
                        continue;
                    double ov = 0.0;
                    for (int64_t r = 0; r < sm->dim; r++)
                        ov += sm->evecs[r * sm->dim + m] * c_psi[r];
                    double amp = (wk + wm) * (ov * ov) * inv_z;
                    if (amp < 1e-22)
                        continue;
                    double de = sm->evals[m] - sk->evals[k];
                    for (int iw = 0; iw < n_matsubara; iw++) {
                        double w = omega[iw];
                        double inv_d = amp / (w * w + de * de);
                        g_re[iw] -= de * inv_d;
                        g_im[iw] -= w * inv_d;
                    }
                }
            }
        }
    }

    if (n_imp_out)
        *n_imp_out = n_imp_sum * inv_z;
    if (docc_out)
        *docc_out = docc_sum * inv_z;
    if (e_imp_out)
        *e_imp_out = e_sum * inv_z;
    gdft_arena_free(mark);
    return 0;
}

static double cs_bath_cost(int n_matsubara, const double *omega, const double *hyb_re, const double *hyb_im,
    int n_bath, const double *eps_bath, const double *v_bath) {
    double cost = 0.0;
    for (int iw = 0; iw < n_matsubara; iw++) {
        double w = omega[iw];
        double fr = 0.0;
        double fi = 0.0;
        for (int b = 0; b < n_bath; b++) {
            double v2 = v_bath[b] * v_bath[b];
            double eb = eps_bath[b];
            double inv_d = 1.0 / (eb * eb + w * w);
            fr -= v2 * eb * inv_d;
            fi -= v2 * w * inv_d;
        }
        double dr = fr - hyb_re[iw];
        double di = fi - hyb_im[iw];
        cost += (dr * dr + di * di) / w;
    }
    return cost / (double)n_matsubara;
}

int gdft_dmft_fit_bath(const gdft_blas *blas, int n_matsubara, const double *omega, const double *hyb_re,
    const double *hyb_im, int n_bath, const gdft_corr_solid_cfg *cfg, double *eps_bath, double *v_bath,
    double *err_out) {
    GDFT_SPAN_FN("corr_solid");
    if (n_matsubara <= 0 || n_bath < 0 || !omega || !hyb_re || !hyb_im)
        return -1;
    if (n_bath == 0) {
        if (err_out)
            *err_out = 0.0;
        return 0;
    }
    if (!eps_bath || !v_bath || !blas || !blas->dgesv)
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);

    double max_hyb = 0.0;
    for (int iw = 0; iw < n_matsubara; iw++) {
        double mag = hypot(hyb_re[iw], hyb_im[iw]);
        if (mag > max_hyb)
            max_hyb = mag;
    }
    if (max_hyb <= c.bath_tol) {
        memset(v_bath, 0, (size_t)n_bath * sizeof(double));
        if (err_out)
            *err_out = 0.0;
        return 0;
    }

    double v_norm = 0.0;
    for (int b = 0; b < n_bath; b++)
        v_norm += fabs(v_bath[b]);
    if (v_norm < 1e-12) {
        double m1 = -omega[n_matsubara - 1] * hyb_im[n_matsubara - 1];
        if (m1 < 1e-6)
            m1 = 0.25;
        double v0 = sqrt(m1 / (double)n_bath);
        for (int b = 0; b < n_bath; b++) {
            eps_bath[b] = (n_bath == 1) ? 0.0 : (-1.5 + 3.0 * (double)b / (double)(n_bath - 1));
            v_bath[b] = v0;
        }
    }

    const int np = 2 * n_bath;
    const gdft_mark mark = gdft_arena_mark();
    double *jtj = gdft_take((size_t)(np * np) * sizeof(double));
    double *jtr = gdft_take((size_t)np * sizeof(double));
    double *a_mat = gdft_take((size_t)(np * np) * sizeof(double));
    double *step = gdft_take((size_t)np * sizeof(double));
    double *e_try = gdft_take((size_t)n_bath * sizeof(double));
    double *v_try = gdft_take((size_t)n_bath * sizeof(double));
    double *jr = gdft_take((size_t)np * sizeof(double));
    double *ji = gdft_take((size_t)np * sizeof(double));

    double cost = cs_bath_cost(n_matsubara, omega, hyb_re, hyb_im, n_bath, eps_bath, v_bath);
    double lam = c.bath_lm_init;
    for (int it = 0; it < c.max_iter; it++) {
        if (sqrt(cost) < c.bath_tol)
            break;
        memset(jtj, 0, (size_t)(np * np) * sizeof(double));
        memset(jtr, 0, (size_t)np * sizeof(double));
        for (int iw = 0; iw < n_matsubara; iw++) {
            double w = omega[iw];
            double wt = 1.0 / (w * (double)n_matsubara);
            double fr = 0.0;
            double fi = 0.0;
            for (int b = 0; b < n_bath; b++) {
                double eb = eps_bath[b];
                double vb = v_bath[b];
                double v2 = vb * vb;
                double d = eb * eb + w * w;
                double inv_d = 1.0 / d;
                double inv_d2 = inv_d * inv_d;
                fr -= v2 * eb * inv_d;
                fi -= v2 * w * inv_d;
                /* d/d(eb) [v^2 / (i*w - eb)] = v^2 / (i*w - eb)^2. */
                jr[b] = v2 * (eb * eb - w * w) * inv_d2;
                ji[b] = v2 * (2.0 * eb * w) * inv_d2;
                /* d/d(vb) [v^2 / (i*w - eb)] = 2*vb / (i*w - eb). */
                jr[n_bath + b] = -2.0 * vb * eb * inv_d;
                ji[n_bath + b] = -2.0 * vb * w * inv_d;
            }
            double rr = fr - hyb_re[iw];
            double ri = fi - hyb_im[iw];
            for (int p = 0; p < np; p++) {
                jtr[p] -= wt * (jr[p] * rr + ji[p] * ri);
                for (int q = 0; q < np; q++)
                    jtj[p * np + q] += wt * (jr[p] * jr[q] + ji[p] * ji[q]);
            }
        }
        int accepted = 0;
        for (int tries = 0; tries < c.bath_lm_max_tries; tries++) {
            memcpy(a_mat, jtj, (size_t)(np * np) * sizeof(double));
            for (int p = 0; p < np; p++)
                a_mat[p * np + p] += lam * (a_mat[p * np + p] > c.bath_lm_tol ? a_mat[p * np + p] : 1.0);
            memcpy(step, jtr, (size_t)np * sizeof(double));
            if (gdft_solve(blas, np, 1, a_mat, step) != 0) {
                lam *= c.bath_lm_sing_grow;
                continue;
            }
            for (int b = 0; b < n_bath; b++) {
                e_try[b] = eps_bath[b] + step[b];
                v_try[b] = v_bath[b] + step[n_bath + b];
            }
            double c_try = cs_bath_cost(n_matsubara, omega, hyb_re, hyb_im, n_bath, e_try, v_try);
            if (c_try < cost) {
                memcpy(eps_bath, e_try, (size_t)n_bath * sizeof(double));
                memcpy(v_bath, v_try, (size_t)n_bath * sizeof(double));
                double rel = (cost - c_try) / (cost + 1e-30);
                cost = c_try;
                lam = (lam * c.bath_lm_shrink > c.bath_lm_tol) ? (lam * c.bath_lm_shrink) : c.bath_lm_tol;
                accepted = 1;
                if (rel < c.bath_lm_tol)
                    it = c.max_iter;
                break;
            }
            lam *= c.bath_lm_grow;
        }
        if (!accepted)
            break;
    }

    if (err_out)
        *err_out = sqrt(cost);
    gdft_arena_free(mark);
    return 0;
}

int gdft_dmft_solve(const gdft_blas *blas, int64_t nk, const double *eps_k, const double *weights, double mu,
    double u_val, const gdft_corr_solid_cfg *cfg, gdft_dmft_res *res, double *omega_out, double *sigma_re,
    double *sigma_im, double *gloc_re, double *gloc_im) {
    GDFT_SPAN_FN("corr_solid");
    if (nk <= 0 || !eps_k || !weights || !res)
        return -1;
    const gdft_corr_solid_cfg c = cs_resolve_cfg(cfg);
    const int nw = c.n_matsubara;
    const int nb = c.n_bath;
    memset(res, 0, sizeof(*res));

    const gdft_mark mark = gdft_arena_mark();
    double *omega = gdft_take((size_t)nw * sizeof(double));
    double *sig_r = gdft_take((size_t)nw * sizeof(double));
    double *sig_i = gdft_take((size_t)nw * sizeof(double));
    double *sig_nr = gdft_take((size_t)nw * sizeof(double));
    double *sig_ni = gdft_take((size_t)nw * sizeof(double));
    double *gl_r = gdft_take((size_t)nw * sizeof(double));
    double *gl_i = gdft_take((size_t)nw * sizeof(double));
    double *hyb_r = gdft_take((size_t)nw * sizeof(double));
    double *hyb_i = gdft_take((size_t)nw * sizeof(double));
    double *gimp_r = gdft_take((size_t)nw * sizeof(double));
    double *gimp_i = gdft_take((size_t)nw * sizeof(double));
    double *ebath = (nb > 0) ? gdft_take((size_t)nb * sizeof(double)) : NULL;
    double *vbath = (nb > 0) ? gdft_take((size_t)nb * sizeof(double)) : NULL;
    if (nb > 0) {
        memset(ebath, 0, (size_t)nb * sizeof(double));
        memset(vbath, 0, (size_t)nb * sizeof(double));
    }

    if (gdft_dmft_matsubara_grid(c.beta, nw, omega) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    double eps_imp = 0.0;
    for (int64_t k = 0; k < nk; k++)
        eps_imp += weights[k] * eps_k[k];
    for (int iw = 0; iw < nw; iw++) {
        sig_r[iw] = 0.5 * u_val;
        sig_i[iw] = 0.0;
    }

    const int hist_max = c.diis_space;
    double *xr_buf = gdft_take((size_t)(hist_max * nw) * sizeof(double));
    double *xi_buf = gdft_take((size_t)(hist_max * nw) * sizeof(double));
    double *er_buf = gdft_take((size_t)(hist_max * nw) * sizeof(double));
    double *ei_buf = gdft_take((size_t)(hist_max * nw) * sizeof(double));
    const double **xr_p = gdft_take((size_t)hist_max * sizeof(double *));
    const double **xi_p = gdft_take((size_t)hist_max * sizeof(double *));
    const double **er_p = gdft_take((size_t)hist_max * sizeof(double *));
    const double **ei_p = gdft_take((size_t)hist_max * sizeof(double *));
    int n_hist = 0;

    double bath_err = 0.0;
    double sig_err = 0.0;
    double n_imp = 0.0;
    double docc = 0.0;
    double e_imp = 0.0;
    int converged = 0;
    int iters = 0;

    for (int it = 0; it < c.max_iter; it++) {
        iters = it + 1;
        if (gdft_dmft_gloc(nk, eps_k, weights, mu, nw, omega, sig_r, sig_i, gl_r, gl_i) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        /* Weiss field G0^-1 = G_loc^-1 + Sigma, hybridization Delta = i*w + mu - eps_imp - G0^-1. */
        double max_hyb = 0.0;
        for (int iw = 0; iw < nw; iw++) {
            double inv_g2 = 1.0 / (gl_r[iw] * gl_r[iw] + gl_i[iw] * gl_i[iw]);
            double g0inv_r = gl_r[iw] * inv_g2 + sig_r[iw];
            double g0inv_i = -gl_i[iw] * inv_g2 + sig_i[iw];
            hyb_r[iw] = mu - eps_imp - g0inv_r;
            hyb_i[iw] = omega[iw] - g0inv_i;
            double mag = hypot(hyb_r[iw], hyb_i[iw]);
            if (mag > max_hyb)
                max_hyb = mag;
        }

        int nb_eff = (max_hyb <= c.bath_tol) ? 0 : nb;
        if (nb_eff > 0) {
            if (gdft_dmft_fit_bath(blas, nw, omega, hyb_r, hyb_i, nb_eff, &c, ebath, vbath, &bath_err) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
        } else {
            bath_err = 0.0;
        }

        if (gdft_dmft_aim_ed(blas, eps_imp, mu, u_val, nb_eff, ebath, vbath, c.beta, nw, omega, &c, gimp_r, gimp_i,
                &n_imp, &docc, &e_imp)
            != 0) {
            gdft_arena_free(mark);
            return -1;
        }

        /* Dyson self-energy using the discretized AIM Weiss field for exact U=0 and causal Sigma. */
        sig_err = 0.0;
        int slot = n_hist % hist_max;
        for (int iw = 0; iw < nw; iw++) {
            double w = omega[iw];
            double dr = 0.0;
            double di = 0.0;
            for (int b = 0; b < nb_eff; b++) {
                double v2 = vbath[b] * vbath[b];
                double eb = ebath[b];
                double inv_d = 1.0 / (eb * eb + w * w);
                dr -= v2 * eb * inv_d;
                di -= v2 * w * inv_d;
            }
            double g0a_r = mu - eps_imp - dr;
            double g0a_i = w - di;
            double inv_gi = 1.0 / (gimp_r[iw] * gimp_r[iw] + gimp_i[iw] * gimp_i[iw]);
            double gi_inv_r = gimp_r[iw] * inv_gi;
            double gi_inv_i = -gimp_i[iw] * inv_gi;
            sig_nr[iw] = g0a_r - gi_inv_r;
            sig_ni[iw] = g0a_i - gi_inv_i;
            double rr = sig_nr[iw] - sig_r[iw];
            double ri = sig_ni[iw] - sig_i[iw];
            double mag = hypot(rr, ri);
            if (mag > sig_err)
                sig_err = mag;
            xr_buf[slot * nw + iw] = sig_r[iw];
            xi_buf[slot * nw + iw] = sig_i[iw];
            er_buf[slot * nw + iw] = rr;
            ei_buf[slot * nw + iw] = ri;
        }

        if (sig_err < c.scf_tol) {
            memcpy(sig_r, sig_nr, (size_t)nw * sizeof(double));
            memcpy(sig_i, sig_ni, (size_t)nw * sizeof(double));
            converged = 1;
            break;
        }

        n_hist++;
        int cur_hist = (n_hist < hist_max) ? n_hist : hist_max;
        if (cur_hist >= 2) {
            for (int h = 0; h < cur_hist; h++) {
                xr_p[h] = xr_buf + (size_t)h * (size_t)nw;
                xi_p[h] = xi_buf + (size_t)h * (size_t)nw;
                er_p[h] = er_buf + (size_t)h * (size_t)nw;
                ei_p[h] = ei_buf + (size_t)h * (size_t)nw;
            }
            if (gdft_diis_extrap(blas, cur_hist, nw, xr_p, xi_p, er_p, ei_p, c.mix, c.diis_reg, sig_r, sig_i) != 0) {
                for (int iw = 0; iw < nw; iw++) {
                    sig_r[iw] += c.mix * (sig_nr[iw] - sig_r[iw]);
                    sig_i[iw] += c.mix * (sig_ni[iw] - sig_i[iw]);
                }
            }
        } else {
            for (int iw = 0; iw < nw; iw++) {
                sig_r[iw] += c.mix * (sig_nr[iw] - sig_r[iw]);
                sig_i[iw] += c.mix * (sig_ni[iw] - sig_i[iw]);
            }
        }
    }

    gdft_dmft_gloc(nk, eps_k, weights, mu, nw, omega, sig_r, sig_i, gl_r, gl_i);
    res->z_qp = 1.0 / (1.0 - sig_i[0] / omega[0]);
    res->n_imp = n_imp;
    res->double_occ = docc;
    res->e_imp = e_imp;
    res->bath_err = bath_err;
    res->sigma_err = sig_err;
    res->iters = iters;
    res->converged = converged;

    if (omega_out)
        memcpy(omega_out, omega, (size_t)nw * sizeof(double));
    if (sigma_re)
        memcpy(sigma_re, sig_r, (size_t)nw * sizeof(double));
    if (sigma_im)
        memcpy(sigma_im, sig_i, (size_t)nw * sizeof(double));
    if (gloc_re)
        memcpy(gloc_re, gl_r, (size_t)nw * sizeof(double));
    if (gloc_im)
        memcpy(gloc_im, gl_i, (size_t)nw * sizeof(double));
    gdft_arena_free(mark);
    return 0;
}
