#include <math.h>
#include <stdint.h>
#include <string.h>
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_common.h"
#include "gdft_linalg.h"


/* Consolidated C numerical kernels for gdft.analysis (stability, properties, spectroscopy). */


static void trans_f32(int64_t rows, int64_t cols, const float *src, float *dst) {
    for (int64_t i = 0; i < rows; i++) {
        for (int64_t j = 0; j < cols; j++) {
            dst[j * rows + i] = src[i * cols + j];
        }
    }
}

/* =========================================================================
 * 1. Stability & Second-Order SCF
 * ========================================================================= */

/* Compute exp(K) for an (n, n) real skew-symmetric matrix K using scaling and squaring with [6/6] Pade. */
int gdft_skew_exp(const Blas *blas, int64_t n, const float *k_mat, float *out) {
    if (n <= 0) return 0;
    if (n == 1) {
        out[0] = 1.0F;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(n * n);
    float *b = gdft_take(nn * sizeof(float));
    float *b2 = gdft_take(nn * sizeof(float));
    float *b4 = gdft_take(nn * sizeof(float));
    float *b6 = gdft_take(nn * sizeof(float));
    float *u = gdft_take(nn * sizeof(float));
    float *v = gdft_take(nn * sizeof(float));
    float *q_t = gdft_take(nn * sizeof(float));
    float *p_t = gdft_take(nn * sizeof(float));
    float *tmp = gdft_take(nn * sizeof(float));
    int64_t *ipiv = gdft_take((size_t)n * sizeof(int64_t));

    /* 1-norm of k_mat */
    double norm1 = 0.0;
    for (int64_t j = 0; j < n; j++) {
        double col_sum = 0.0;
        for (int64_t i = 0; i < n; i++) col_sum += fabs((double)k_mat[i * n + j]);
        if (col_sum > norm1) norm1 = col_sum;
    }

    int squarings = 0;
    if (norm1 > 0.25) {
        squarings = (int)ceil(log2(norm1 / 0.25));
        if (squarings < 0) squarings = 0;
    }
    const float scl = ldexpf(1.0F, -squarings);
    for (size_t idx = 0; idx < nn; idx++) b[idx] = k_mat[idx] * scl;

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0F, b, n, b, n, 0.0F, b2, n);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0F, b2, n, b2, n, 0.0F, b4, n);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0F, b4, n, b2, n, 0.0F, b6, n);

    const float c0 = 1.0F;
    const float c1 = 0.5F;
    const float c2 = 5.0F / 44.0F;
    const float c3 = 1.0F / 66.0F;
    const float c4 = 1.0F / 792.0F;
    const float c5 = 1.0F / 15840.0F;
    const float c6 = 1.0F / 665280.0F;

    for (size_t idx = 0; idx < nn; idx++) {
        tmp[idx] = c5 * b4[idx] + c3 * b2[idx];
        v[idx] = c6 * b6[idx] + c4 * b4[idx] + c2 * b2[idx];
    }
    for (int64_t i = 0; i < n; i++) {
        tmp[i * n + i] += c1;
        v[i * n + i] += c0;
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0F, b, n, tmp, n, 0.0F, u, n);

    /* Solve (V - U) * R = (V + U). Transpose into column-major for Fortran sgetrf/sgetrs. */
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const float vij = v[i * n + j];
            const float uij = u[i * n + j];
            q_t[j * n + i] = vij - uij;
            p_t[j * n + i] = vij + uij;
        }
    }

    int64_t info = 0;
    blas->sgetrf(&n, &n, q_t, &n, ipiv, &info);
    if (info != 0) {
        gdft_arena_release(mark);
        return (int)info;
    }
    blas->sgetrs("N", &n, &n, q_t, &n, ipiv, p_t, &n, &info, 1);
    if (info != 0) {
        gdft_arena_release(mark);
        return (int)info;
    }
    trans_f32(n, n, p_t, out);

    for (int s = 0; s < squarings; s++) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0F, out, n, out, n, 0.0F, tmp, n);
        memcpy(out, tmp, nn * sizeof(float));
    }

    gdft_arena_release(mark);
    return 0;
}

/* One Davidson Ritz-projection and preconditioned orthogonalized-correction step for stability analysis. */
int gdft_dav_step(const Blas *blas, int64_t k, int64_t dim, const float *basis, const float *prods,
                                const float *diag, float precond_flr, float tol, float *out_curv,
                                float *out_lowest, float *out_cand, float *out_corr_norm, int *out_conv) {
    *out_conv = 0;
    *out_corr_norm = 0.0F;
    if (k <= 0 || dim <= 0) return 0;

    const gdft_mark mark = gdft_arena_mark();
    float *proj = gdft_take((size_t)(k * k) * sizeof(float));
    double *proj_d = gdft_take((size_t)(k * k) * sizeof(double));
    double *evals_d = gdft_take((size_t)k * sizeof(double));
    float *coeff = gdft_take((size_t)k * sizeof(float));
    float *res = gdft_take((size_t)dim * sizeof(float));
    float *ovlp = gdft_take((size_t)k * sizeof(float));

    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, k, k, dim, 1.0F, basis, dim, prods, dim, 0.0F, proj, k);
    for (int64_t i = 0; i < k; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * ((double)proj[i * k + j] + (double)proj[j * k + i]);
            proj_d[i * k + j] = val;
            proj_d[j * k + i] = val;
        }
    }
    if (gdft_eigh(blas, k, proj_d, evals_d)) {
        gdft_arena_release(mark);
        return 1;
    }

    const double curv = evals_d[0];
    *out_curv = (float)curv;
    for (int64_t i = 0; i < k; i++) coeff[i] = (float)proj_d[i]; /* row 0 of proj_d */

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, dim, k, 1.0F, coeff, k, basis, dim, 0.0F, out_lowest, dim);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, dim, k, 1.0F, coeff, k, prods, dim, 0.0F, res, dim);
    const float curv_f = (float)curv;
    double res_sq = 0.0;
    for (int64_t j = 0; j < dim; j++) {
        const float r = res[j] - curv_f * out_lowest[j];
        res[j] = r;
        res_sq += (double)r * (double)r;
    }
    if (sqrt(res_sq) <= (double)tol) {
        *out_conv = 1;
        gdft_arena_release(mark);
        return 0;
    }

    for (int64_t j = 0; j < dim; j++) {
        const float sh = diag[j] - curv_f;
        const float denom = fabsf(sh) > precond_flr ? sh : copysignf(precond_flr, sh);
        out_cand[j] = -res[j] / denom;
    }

    /* Two rounds of orthogonalization against basis rows */
    for (int round = 0; round < 2; round++) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, 1, k, dim, 1.0F, out_cand, dim, basis, dim, 0.0F, ovlp, k);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, dim, k, -1.0F, ovlp, k, basis, dim, 1.0F, out_cand, dim);
    }

    double corr_sq = 0.0;
    for (int64_t j = 0; j < dim; j++) corr_sq += (double)out_cand[j] * (double)out_cand[j];
    const float norm = (float)sqrt(corr_sq);
    *out_corr_norm = norm;
    if (norm > tol) {
        const float inv = 1.0F / norm;
        for (int64_t j = 0; j < dim; j++) out_cand[j] *= inv;
    }

    gdft_arena_release(mark);
    return 0;
}

/* Single-vector preconditioned CG update: returns 1 if curvature <= 0, 2 if converged, 0 otherwise. */
int gdft_cg_step(int64_t dim, const float *dir_in, const float *prod, const float *diag,
                          float rho, float tgt_norm, float *sol, float *res, float *dir_out,
                          float *out_rho_next) {
    double curv = 0.0;
    for (int64_t i = 0; i < dim; i++) curv += (double)dir_in[i] * (double)prod[i];
    if (curv <= 0.0) return 1;

    const float step = (float)((double)rho / curv);
    double res_sq = 0.0;
    double rho_next = 0.0;
    for (int64_t i = 0; i < dim; i++) {
        sol[i] += step * dir_in[i];
        const float r = res[i] - step * prod[i];
        res[i] = r;
        res_sq += (double)r * (double)r;
        const float p = r / diag[i];
        rho_next += (double)r * (double)p;
    }
    *out_rho_next = (float)rho_next;
    if (sqrt(res_sq) <= (double)tgt_norm) return 2;

    const float beta = (float)(rho_next / (double)rho);
    for (int64_t i = 0; i < dim; i++) {
        const float p = res[i] / diag[i];
        dir_out[i] = p + beta * dir_in[i];
    }
    return 0;
}

/* Diagonalize (m, m) symmetric projection block^T @ fock @ block and return rotated (n, m) orbitals. */
int gdft_sub_diag(const Blas *blas, int64_t n, int64_t m, const float *blk, const float *fock,
                                float *out_blk, float *out_evals) {
    if (n <= 0 || m <= 0) return 0;
    const gdft_mark mark = gdft_arena_mark();
    float *half = gdft_take((size_t)(n * m) * sizeof(float));
    float *f_sub = gdft_take((size_t)(m * m) * sizeof(float));
    double *f_sub_d = gdft_take((size_t)(m * m) * sizeof(double));
    double *evals_d = gdft_take((size_t)m * sizeof(double));
    float *vecs = gdft_take((size_t)(m * m) * sizeof(float));

    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0F, fock, n, blk, m, 0.0F, half, m);
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0F, blk, m, half, m, 0.0F, f_sub, m);
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * ((double)f_sub[i * m + j] + (double)f_sub[j * m + i]);
            f_sub_d[i * m + j] = val;
            f_sub_d[j * m + i] = val;
        }
    }
    if (gdft_eigh(blas, m, f_sub_d, evals_d)) {
        gdft_arena_release(mark);
        return 1;
    }
    for (int64_t i = 0; i < m; i++) out_evals[i] = (float)evals_d[i];
    /* gdft_eigh stores eigenvectors as rows in f_sub_d; transpose to columns in vecs */
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < m; j++) {
            vecs[j * m + i] = (float)f_sub_d[i * m + j];
        }
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, m, 1.0F, blk, m, vecs, m, 0.0F, out_blk, m);
    gdft_arena_release(mark);
    return 0;
}

/* =========================================================================
 * 2. Molecular Properties
 * ========================================================================= */

void gdft_dip(int64_t natom, int64_t nao, const float *zeff, const float *xyz,
                                 const float *pos, const float *dens, float *out_dip) {
    for (int x = 0; x < 3; x++) {
        double nuc = 0.0;
        for (int64_t a = 0; a < natom; a++) {
            nuc += (double)zeff[a] * (double)xyz[a * 3 + x];
        }
        const float *pos_x = pos + (size_t)x * (size_t)(nao * nao);
        double elec = 0.0;
        for (int64_t idx = 0; idx < nao * nao; idx++) {
            elec += (double)pos_x[idx] * (double)dens[idx];
        }
        out_dip[x] = (float)(nuc - elec);
    }
}

void gdft_mull_q(int64_t natom, int64_t nao, const int64_t *ao_atm, const float *zeff,
                                    const float *dens, const float *ovlp, float *q_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *atom_pop = gdft_take_zeros((size_t)natom * sizeof(double));
    for (int64_t i = 0; i < nao; i++) {
        double pop = 0.0;
        const float *d_row = dens + i * nao;
        for (int64_t j = 0; j < nao; j++) {
            pop += (double)d_row[j] * (double)ovlp[j * nao + i];
        }
        const int64_t atom = ao_atm[i];
        if (atom >= 0 && atom < natom) atom_pop[atom] += pop;
    }
    for (int64_t a = 0; a < natom; a++) {
        q_out[a] = zeff[a] - (float)atom_pop[a];
    }
    gdft_arena_release(mark);
}

int gdft_lowdin_q(const Blas *blas, int64_t natom, int64_t nao, const int64_t *ao_atm,
                                 const float *zeff, const float *dens, const float *ovlp,
                                 float *q_out) {
    if (nao <= 0) return 0;
    const gdft_mark mark = gdft_arena_mark();
    const size_t nn = (size_t)(nao * nao);
    double *s_d = gdft_take(nn * sizeof(double));
    double *evals_d = gdft_take((size_t)nao * sizeof(double));
    float *v = gdft_take(nn * sizeof(float));
    float *v_scl = gdft_take(nn * sizeof(float));
    float *s_half = gdft_take(nn * sizeof(float));
    float *sd = gdft_take(nn * sizeof(float));
    double *atom_pop = gdft_take_zeros((size_t)natom * sizeof(double));

    for (size_t idx = 0; idx < nn; idx++) s_d[idx] = (double)ovlp[idx];
    if (gdft_eigh(blas, nao, s_d, evals_d)) {
        gdft_arena_release(mark);
        return 1;
    }
    /* s_d rows are eigenvectors; build v (cols) and v_scaled (cols * sqrt(eval)) */
    for (int64_t k = 0; k < nao; k++) {
        const float root = (float)sqrt(evals_d[k] > 0.0 ? evals_d[k] : 0.0);
        for (int64_t i = 0; i < nao; i++) {
            const float vec = (float)s_d[k * nao + i];
            v[i * nao + k] = vec;
            v_scl[i * nao + k] = vec * root;
        }
    }
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nao, 1.0F, v_scl, nao, v, nao, 0.0F, s_half, nao);
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nao, nao, 1.0F, s_half, nao, dens, nao, 0.0F, sd, nao);

    for (int64_t i = 0; i < nao; i++) {
        double pop = 0.0;
        const float *sd_row = sd + i * nao;
        const float *sh_row = s_half + i * nao;
        for (int64_t j = 0; j < nao; j++) {
            pop += (double)sd_row[j] * (double)sh_row[j];
        }
        const int64_t atom = ao_atm[i];
        if (atom >= 0 && atom < natom) atom_pop[atom] += pop;
    }
    for (int64_t a = 0; a < natom; a++) {
        q_out[a] = zeff[a] - (float)atom_pop[a];
    }
    gdft_arena_release(mark);
    return 0;
}

void gdft_stock_q(const Blas *blas, int64_t natom, int64_t ngrid, int64_t nidx, int64_t nao,
                                       const int64_t *idx, const float *vals, const float *grid_points,
                                       const float *grid_wts, const float *dens, const float *xyz,
                                       const float *zeff, const float *decays, float wt_flr,
                                       float elec_tgt, float *q_out) {
    const gdft_mark mark = gdft_arena_mark();
    float *d_sub = gdft_take((size_t)(nidx * nidx) * sizeof(float));
    float *d_val = gdft_take((size_t)(nidx * ngrid) * sizeof(float));
    float *rho = gdft_take((size_t)ngrid * sizeof(float));
    float *atomic_dens = gdft_take((size_t)(natom * ngrid) * sizeof(float));
    float *ref_dens = gdft_take_zeros((size_t)ngrid * sizeof(float));
    double *pops = gdft_take_zeros((size_t)natom * sizeof(double));

    for (int64_t i = 0; i < nidx; i++) {
        const int64_t ii = idx[i];
        for (int64_t j = 0; j < nidx; j++) {
            d_sub[i * nidx + j] = dens[ii * nao + idx[j]];
        }
    }
    if (nidx > 0 && ngrid > 0) {
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nidx, ngrid, nidx, 1.0F, d_sub, nidx, vals, ngrid, 0.0F, d_val,
                    ngrid);
    }
    for (int64_t p = 0; p < ngrid; p++) {
        double val = 0.0;
        for (int64_t i = 0; i < nidx; i++) {
            val += (double)vals[i * ngrid + p] * (double)d_val[i * ngrid + p];
        }
        rho[p] = (float)val * grid_wts[p];
    }

    const double inv_8pi = 1.0 / (8.0 * M_PI);
    for (int64_t a = 0; a < natom; a++) {
        const double decay = (double)decays[a];
        const double prefactor = (double)zeff[a] * (decay * decay * decay) * inv_8pi;
        const double cx = (double)xyz[a * 3 + 0];
        const double cy = (double)xyz[a * 3 + 1];
        const double cz = (double)xyz[a * 3 + 2];
        float *ad_row = atomic_dens + a * ngrid;
        for (int64_t p = 0; p < ngrid; p++) {
            const double dx = (double)grid_points[p * 3 + 0] - cx;
            const double dy = (double)grid_points[p * 3 + 1] - cy;
            const double dz = (double)grid_points[p * 3 + 2] - cz;
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const float ad = (float)(prefactor * exp(-decay * r));
            ad_row[p] = ad;
            ref_dens[p] += ad;
        }
    }
    for (int64_t p = 0; p < ngrid; p++) {
        if (ref_dens[p] < wt_flr) ref_dens[p] = wt_flr;
    }
    for (int64_t a = 0; a < natom; a++) {
        const float *ad_row = atomic_dens + a * ngrid;
        double pop = 0.0;
        for (int64_t p = 0; p < ngrid; p++) {
            pop += ((double)ad_row[p] / (double)ref_dens[p]) * (double)rho[p];
        }
        pops[a] = pop;
    }
    double tot_pop = 0.0;
    for (int64_t a = 0; a < natom; a++) tot_pop += pops[a];
    const double scl = tot_pop > (double)wt_flr ? ((double)elec_tgt / tot_pop) : 1.0;
    for (int64_t a = 0; a < natom; a++) {
        q_out[a] = zeff[a] - (float)(pops[a] * scl);
    }
    gdft_arena_release(mark);
}

int gdft_chelpg(const Blas *blas, int64_t natom, int64_t npts, const float *inv_dist,
                               const float *tgt_pot, float tot_chg, float *q_out) {
    const int64_t m = natom + 1;
    const gdft_mark mark = gdft_arena_mark();
    float *normal_f = gdft_take((size_t)(natom * natom) * sizeof(float));
    double *sys = gdft_take_zeros((size_t)(m * m) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)m * sizeof(double));

    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, natom, natom, npts, 2.0F, inv_dist, natom, inv_dist, natom, 0.0F, normal_f,
                natom);
    for (int64_t i = 0; i < natom; i++) {
        for (int64_t j = 0; j < natom; j++) {
            sys[i * m + j] = (double)normal_f[i * natom + j];
        }
        sys[i * m + natom] = 1.0;
        sys[natom * m + i] = 1.0;
    }
    for (int64_t i = 0; i < natom; i++) {
        double sum = 0.0;
        for (int64_t p = 0; p < npts; p++) {
            sum += (double)inv_dist[p * natom + i] * (double)tgt_pot[p];
        }
        rhs[i] = 2.0 * sum;
    }
    rhs[natom] = (double)tot_chg;

    if (gdft_solve(blas, m, 1, sys, rhs)) {
        gdft_arena_release(mark);
        return 1;
    }
    for (int64_t i = 0; i < natom; i++) q_out[i] = (float)rhs[i];
    gdft_arena_release(mark);
    return 0;
}

/* =========================================================================
 * 3. Spectroscopy: Vibrations, Thermochemistry, Polarizability, Magnetic
 * ========================================================================= */

int gdft_rigid_modes(const Blas *blas, int64_t natom, const float *masses, const float *xyz,
                                float rank_tol, float *out_basis, int64_t *out_rank) {
    const int64_t ncoord = 3 * natom;
    const gdft_mark mark = gdft_arena_mark();
    double *motions = gdft_take_zeros((size_t)(6 * ncoord) * sizeof(double));
    double *gram = gdft_take((size_t)36 * sizeof(double));
    double *evals = gdft_take((size_t)6 * sizeof(double));
    double *right = gdft_take((size_t)ncoord * sizeof(double));

    double tot_mass = 0.0;
    double com[3] = {0.0, 0.0, 0.0};
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        tot_mass += m;
        com[0] += m * (double)xyz[a * 3 + 0];
        com[1] += m * (double)xyz[a * 3 + 1];
        com[2] += m * (double)xyz[a * 3 + 2];
    }
    com[0] /= tot_mass;
    com[1] /= tot_mass;
    com[2] /= tot_mass;

    for (int64_t a = 0; a < natom; a++) {
        const double r = sqrt((double)masses[a]);
        const double x = (double)xyz[a * 3 + 0] - com[0];
        const double y = (double)xyz[a * 3 + 1] - com[1];
        const double z = (double)xyz[a * 3 + 2] - com[2];
        /* Translations: rows 0, 2, 4 */
        motions[0 * ncoord + a * 3 + 0] = r;
        motions[2 * ncoord + a * 3 + 1] = r;
        motions[4 * ncoord + a * 3 + 2] = r;
        /* Rotations: e_x x r_a, e_y x r_a, e_z x r_a -> rows 1, 3, 5 */
        motions[1 * ncoord + a * 3 + 1] = -r * z;
        motions[1 * ncoord + a * 3 + 2] = r * y;
        motions[3 * ncoord + a * 3 + 0] = r * z;
        motions[3 * ncoord + a * 3 + 2] = -r * x;
        motions[5 * ncoord + a * 3 + 0] = -r * y;
        motions[5 * ncoord + a * 3 + 1] = r * x;
    }

    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 6, 6, ncoord, 1.0, motions, ncoord, motions, ncoord, 0.0, gram, 6);
    if (gdft_eigh(blas, 6, gram, evals)) {
        gdft_arena_release(mark);
        return 1;
    }

    const double max_sv = sqrt(evals[5] > 0.0 ? evals[5] : 0.0);
    const double cut = (double)rank_tol * max_sv;
    int64_t rank = 0;
    for (int idx = 5; idx >= 0; idx--) {
        const double sv = sqrt(evals[idx] > 0.0 ? evals[idx] : 0.0);
        if (sv <= cut) continue;
        const double inv_sv = 1.0 / sv;
        const double *u_row = gram + idx * 6;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 1, ncoord, 6, inv_sv, u_row, 6, motions, ncoord, 0.0, right, ncoord);
        float *dst = out_basis + rank * ncoord;
        for (int64_t c = 0; c < ncoord; c++) dst[c] = (float)right[c];
        rank++;
    }
    *out_rank = rank;
    gdft_arena_release(mark);
    return 0;
}

int gdft_harmonic(const Blas *blas, int64_t natom, const float *masses, const float *hess,
                                    const float *rigid, int64_t rigid_rank, const float *dip_derivs,
                                    float wnum_fac, float wnum_e_val, float ir_fac,
                                    float *out_wnums, float *out_modes, float *out_zpe, float *out_ir) {
    const int64_t ncoord = 3 * natom;
    const int64_t nmodes = ncoord - rigid_rank;
    if (nmodes <= 0) {
        *out_zpe = 0.0F;
        return 0;
    }
    const gdft_mark mark = gdft_arena_mark();
    double *proj = gdft_take((size_t)(ncoord * ncoord) * sizeof(double));
    double *p_evals = gdft_take((size_t)ncoord * sizeof(double));
    float *root = gdft_take((size_t)ncoord * sizeof(float));
    float *weighted = gdft_take((size_t)(ncoord * ncoord) * sizeof(float));
    float *internal = gdft_take((size_t)(nmodes * ncoord) * sizeof(float));
    float *half = gdft_take((size_t)(nmodes * ncoord) * sizeof(float));
    float *h_int = gdft_take((size_t)(nmodes * nmodes) * sizeof(float));
    double *h_int_d = gdft_take((size_t)(nmodes * nmodes) * sizeof(double));
    double *evals_d = gdft_take((size_t)nmodes * sizeof(double));
    float *evecs = gdft_take((size_t)(nmodes * nmodes) * sizeof(float));
    float *mwc = gdft_take((size_t)(ncoord * nmodes) * sizeof(float));

    for (int64_t a = 0; a < natom; a++) {
        const float r = sqrtf(masses[a]);
        root[a * 3 + 0] = r;
        root[a * 3 + 1] = r;
        root[a * 3 + 2] = r;
    }
    for (int64_t i = 0; i < ncoord; i++) {
        for (int64_t j = 0; j < ncoord; j++) {
            weighted[i * ncoord + j] = hess[i * ncoord + j] / (root[i] * root[j]);
        }
    }

    /* Projector P = I - rigid^T @ rigid; eigenvectors with eigenvalue ~1 span the internal space */
    for (int64_t i = 0; i < ncoord; i++) {
        for (int64_t j = 0; j < ncoord; j++) {
            double dot_r = 0.0;
            for (int64_t r = 0; r < rigid_rank; r++) {
                dot_r += (double)rigid[r * ncoord + i] * (double)rigid[r * ncoord + j];
            }
            proj[i * ncoord + j] = (i == j ? 1.0 : 0.0) - dot_r;
        }
    }
    if (gdft_eigh(blas, ncoord, proj, p_evals)) {
        gdft_arena_release(mark);
        return 1;
    }
    for (int64_t m = 0; m < nmodes; m++) {
        const double *src = proj + (rigid_rank + m) * ncoord;
        float *dst = internal + m * ncoord;
        for (int64_t c = 0; c < ncoord; c++) dst[c] = (float)src[c];
    }

    /* h_int = internal @ weighted @ internal^T */
    blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmodes, ncoord, ncoord, 1.0F, internal, ncoord, weighted, ncoord, 0.0F,
                half, ncoord);
    blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nmodes, nmodes, ncoord, 1.0F, half, ncoord, internal, ncoord, 0.0F, h_int,
                nmodes);
    for (int64_t i = 0; i < nmodes; i++) {
        for (int64_t j = 0; j <= i; j++) {
            const double val = 0.5 * ((double)h_int[i * nmodes + j] + (double)h_int[j * nmodes + i]);
            h_int_d[i * nmodes + j] = val;
            h_int_d[j * nmodes + i] = val;
        }
    }
    if (gdft_eigh(blas, nmodes, h_int_d, evals_d)) {
        gdft_arena_release(mark);
        return 1;
    }

    double zpe_sum = 0.0;
    for (int64_t m = 0; m < nmodes; m++) {
        const double ev = evals_d[m];
        const double wn = (ev < 0.0 ? -1.0 : 1.0) * sqrt(fabs(ev)) * (double)wnum_fac;
        out_wnums[m] = (float)wn;
        if (wn > 0.0) zpe_sum += wn;
    }
    *out_zpe = (float)(0.5 * zpe_sum * (double)wnum_e_val);

    /* evecs has eigenvectors as columns (transpose of h_int_d) */
    for (int64_t m = 0; m < nmodes; m++) {
        for (int64_t j = 0; j < nmodes; j++) {
            evecs[j * nmodes + m] = (float)h_int_d[m * nmodes + j];
        }
    }
    /* mwc (ncoord, nmodes) = internal^T @ evecs */
    blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, ncoord, nmodes, nmodes, 1.0F, internal, ncoord, evecs, nmodes, 0.0F, mwc,
                nmodes);
    for (int64_t i = 0; i < ncoord; i++) {
        const float inv_r = 1.0F / root[i];
        for (int64_t m = 0; m < nmodes; m++) {
            mwc[i * nmodes + m] *= inv_r;
        }
    }

    if (dip_derivs != NULL && out_ir != NULL) {
        float *mode_dip = gdft_take((size_t)(nmodes * 3) * sizeof(float));
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nmodes, 3, ncoord, 1.0F, mwc, nmodes, dip_derivs, 3, 0.0F, mode_dip,
                    3);
        for (int64_t m = 0; m < nmodes; m++) {
            const float dx = mode_dip[m * 3 + 0];
            const float dy = mode_dip[m * 3 + 1];
            const float dz = mode_dip[m * 3 + 2];
            out_ir[m] = ir_fac * (dx * dx + dy * dy + dz * dz);
        }
    }

    if (out_modes != NULL) {
        for (int64_t m = 0; m < nmodes; m++) {
            double nrm_sq = 0.0;
            for (int64_t i = 0; i < ncoord; i++) {
                const float val = mwc[i * nmodes + m];
                nrm_sq += (double)val * (double)val;
            }
            const float inv_nrm = nrm_sq > 0.0 ? (float)(1.0 / sqrt(nrm_sq)) : 0.0F;
            float *dst = out_modes + m * ncoord;
            for (int64_t i = 0; i < ncoord; i++) {
                dst[i] = mwc[i * nmodes + m] * inv_nrm;
            }
        }
    }

    gdft_arena_release(mark);
    return 0;
}

int gdft_rot_terms(const Blas *blas, int64_t natom, const float *masses, const float *xyz,
                                   double temperature, int64_t symmetry_num, double lin_tol, double *out_e,
                                   double *out_ent) {
    if (natom <= 1) {
        *out_e = 0.0;
        *out_ent = 0.0;
        return 0;
    }
    const double kb_j = 1.380649e-23;
    const double h_js = 6.62607015e-34;
    const double j_per_eh = 4.3597447222071e-18;
    const double kb_eh = kb_j / j_per_eh;
    const double kg_per_da = 1.66053906660e-27;
    const double m_per_bohr = 5.29177210903e-11;

    double tot_mass = 0.0;
    double com[3] = {0.0, 0.0, 0.0};
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        tot_mass += m;
        com[0] += m * (double)xyz[a * 3 + 0];
        com[1] += m * (double)xyz[a * 3 + 1];
        com[2] += m * (double)xyz[a * 3 + 2];
    }
    com[0] /= tot_mass;
    com[1] /= tot_mass;
    com[2] /= tot_mass;

    double inertia[9] = {0.0};
    for (int64_t a = 0; a < natom; a++) {
        const double m = (double)masses[a];
        const double r[3] = {(double)xyz[a * 3 + 0] - com[0], (double)xyz[a * 3 + 1] - com[1],
                             (double)xyz[a * 3 + 2] - com[2]};
        const double r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                inertia[i * 3 + j] += m * ((i == j ? r2 : 0.0) - r[i] * r[j]);
            }
        }
    }
    double prin[3] = {0.0};
    if (gdft_eigh(blas, 3, inertia, prin)) return 1;
    for (int i = 0; i < 3; i++) {
        if (prin[i] < 0.0) prin[i] = 0.0;
    }

    const double inertia_scl = kg_per_da * (m_per_bohr * m_per_bohr);
    const double fac = 8.0 * M_PI * M_PI * kb_j * temperature / (h_js * h_js);
    if (prin[0] < lin_tol) {
        const double q_rot = fac * (prin[2] * inertia_scl) / (double)symmetry_num;
        *out_e = kb_eh * temperature;
        *out_ent = kb_eh * (log(q_rot > 1.0 ? q_rot : 1.0) + 1.0);
    } else {
        const double q_rot =
            sqrt(M_PI) *
            sqrt((fac * prin[0] * inertia_scl) * (fac * prin[1] * inertia_scl) *
                 (fac * prin[2] * inertia_scl)) /
            (double)symmetry_num;
        *out_e = 1.5 * kb_eh * temperature;
        *out_ent = kb_eh * (log(q_rot > 1.0 ? q_rot : 1.0) + 1.5);
    }
    return 0;
}

void gdft_vib_terms(int64_t nmodes, const float *wnums, double temperature,
                                     double quasi_rrho_cut, double wnum_e_val, double hz_per_eh,
                                     double *out_e, double *out_ent) {
    const double kb_j = 1.380649e-23;
    const double h_js = 6.62607015e-34;
    const double j_per_eh = 4.3597447222071e-18;
    const double kb_eh = kb_j / j_per_eh;
    const double b_av = 1.0e-44;
    const double boltzmann_e = kb_eh * temperature;

    double e_tot = 0.0;
    double ent_tot = 0.0;
    for (int64_t i = 0; i < nmodes; i++) {
        const double wn = (double)wnums[i];
        if (wn <= 1.0) continue;
        const double quantum = wn * wnum_e_val;
        const double rat = quantum / boltzmann_e;
        double harmonic_ent = 0.0;
        if (rat > 500.0) {
            e_tot += 0.5 * quantum;
        } else {
            const double exp_rat = exp(rat);
            e_tot += quantum * (0.5 + 1.0 / (exp_rat - 1.0));
            harmonic_ent = kb_eh * (rat / (exp_rat - 1.0) - log1p(-exp(-rat)));
        }
        if (quasi_rrho_cut > 0.0) {
            const double freq_hz = quantum * hz_per_eh;
            const double ref_mom = h_js / (8.0 * M_PI * M_PI * freq_hz);
            const double eff_mom = (ref_mom * b_av) / (ref_mom + b_av);
            const double rotor_ent =
                kb_eh * (0.5 + log(sqrt(8.0 * M_PI * M_PI * M_PI * eff_mom * kb_j * temperature / (h_js * h_js))));
            const double rat_cut = quasi_rrho_cut / wn;
            const double wt = 1.0 / (1.0 + rat_cut * rat_cut * rat_cut * rat_cut);
            ent_tot += wt * harmonic_ent + (1.0 - wt) * rotor_ent;
        } else {
            ent_tot += harmonic_ent;
        }
    }
    *out_e = e_tot;
    *out_ent = ent_tot;
}

/* Compute (3, nocc * nvirt) occupied-virtual projections for 3 Cartesian components of a (3, nao, nao) operator. */
void gdft_ana_mo_ov_3comp(const Blas *blas, int64_t nao, int64_t nocc, int64_t nvirt, const float *occ,
                               const float *virt, const float *op_ao, float *out_ov) {
    if (nao <= 0 || nocc <= 0 || nvirt <= 0) return;
    const gdft_mark mark = gdft_arena_mark();
    float *half = gdft_take((size_t)(nocc * nao) * sizeof(float));
    const size_t stride_ao = (size_t)(nao * nao);
    const size_t stride_ov = (size_t)(nocc * nvirt);
    for (int axis = 0; axis < 3; axis++) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nao, nao, 1.0F, occ, nocc, op_ao + axis * stride_ao, nao, 0.0F,
                    half, nao);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nocc, nvirt, nao, 1.0F, half, nao, virt, nvirt, 0.0F,
                    out_ov + axis * stride_ov, nvirt);
    }
    gdft_arena_release(mark);
}

/* Symmetrize a 3x3 tensor and return isotropic average and anisotropy (polarizability or shielding). */
int gdft_tensor_inv(const Blas *blas, float *tensor, float *out_iso, float *out_aniso,
                                    int is_shielding) {
    double sym[9];
    double evals[3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            sym[i * 3 + j] = 0.5 * ((double)tensor[i * 3 + j] + (double)tensor[j * 3 + i]);
        }
    }
    if (!is_shielding) {
        for (int i = 0; i < 9; i++) tensor[i] = (float)sym[i];
    }
    *out_iso = (float)((sym[0] + sym[4] + sym[8]) / 3.0);
    if (gdft_eigh(blas, 3, sym, evals)) return 1;
    if (is_shielding) {
        *out_aniso = (float)(evals[2] - 0.5 * (evals[0] + evals[1]));
    } else {
        const double d01 = evals[0] - evals[1];
        const double d12 = evals[1] - evals[2];
        const double d20 = evals[2] - evals[0];
        *out_aniso = (float)sqrt(0.5 * (d01 * d01 + d12 * d12 + d20 * d20));
    }
    return 0;
}

/* One 3-component block PCG update for polarizability. */
void gdft_bpcg_step(int64_t dim, const float *precond, const float *mat_dir, float denom_flr,
                                  float *solution, float *residual, float *direction, float *gamma) {
    for (int axis = 0; axis < 3; axis++) {
        const float *dir = direction + axis * dim;
        const float *mdir = mat_dir + axis * dim;
        float *sol = solution + axis * dim;
        float *res = residual + axis * dim;
        double denom = 0.0;
        for (int64_t i = 0; i < dim; i++) denom += (double)dir[i] * (double)mdir[i];
        const float safe_denom = fabsf((float)denom) > denom_flr ? (float)denom : denom_flr;
        const float alpha = gamma[axis] / safe_denom;
        double gamma_next = 0.0;
        for (int64_t i = 0; i < dim; i++) {
            sol[i] += alpha * dir[i];
            const float r = res[i] - alpha * mdir[i];
            res[i] = r;
            gamma_next += (double)r * (double)(r * precond[i]);
        }
        const float safe_gamma = fabsf(gamma[axis]) > denom_flr ? gamma[axis] : denom_flr;
        const float beta = (float)gamma_next / safe_gamma;
        float *dir_mut = direction + axis * dim;
        for (int64_t i = 0; i < dim; i++) {
            dir_mut[i] = res[i] * precond[i] + beta * dir_mut[i];
        }
        gamma[axis] = (float)gamma_next;
    }
}

/* Accumulate GIAO magnetic perturbed density from one spin channel. */
void gdft_nmr_dm(const Blas *blas, int64_t nao, int64_t nocc, int64_t nvirt, float fac,
                                    const float *occ, const float *virt, const float *ovlp_mag, const float *amp,
                                    float *out_dens_mag) {
    if (nao <= 0 || nocc <= 0 || nvirt <= 0) return;
    const gdft_mark mark = gdft_arena_mark();
    float *half = gdft_take((size_t)(nocc * nao) * sizeof(float));
    float *occ_ovlp = gdft_take((size_t)(nocc * nocc) * sizeof(float));
    float *orb_resp = gdft_take((size_t)(nao * nao) * sizeof(float));
    float *oo_proj = gdft_take((size_t)(nao * nao) * sizeof(float));

    const size_t stride_ao = (size_t)(nao * nao);
    const size_t stride_ov = (size_t)(nocc * nvirt);
    for (int axis = 0; axis < 3; axis++) {
        blas->sgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nao, nao, 1.0F, occ, nocc, ovlp_mag + axis * stride_ao, nao, 0.0F,
                    half, nao);
        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nocc, nocc, nao, 1.0F, half, nao, occ, nocc, 0.0F, occ_ovlp, nocc);

        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nvirt, nocc, 1.0F, occ, nocc, amp + axis * stride_ov, nvirt,
                    0.0F, half, nvirt);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nvirt, 1.0F, half, nvirt, virt, nvirt, 0.0F, orb_resp, nao);

        blas->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, nocc, nocc, 1.0F, occ, nocc, occ_ovlp, nocc, 0.0F, half, nocc);
        blas->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nao, nao, nocc, 1.0F, half, nocc, occ, nocc, 0.0F, oo_proj, nao);

        float *dst = out_dens_mag + axis * stride_ao;
        for (int64_t i = 0; i < nao; i++) {
            for (int64_t j = 0; j < nao; j++) {
                const float term =
                    orb_resp[i * nao + j] - orb_resp[j * nao + i] - 0.5F * oo_proj[i * nao + j];
                dst[i * nao + j] += fac * term;
            }
        }
    }
    gdft_arena_release(mark);
}

/* Contract diamagnetic (3, 3, nao, nao) and paramagnetic (3, nao, nao) integrals into (3, 3) shielding tensor. */
void gdft_nmr_contract(int64_t nao, float ppm, const float *dia_int, const float *tot_dens,
                                      const float *para_int, const float *dens_mag, float *out_tensor) {
    const size_t nn = (size_t)(nao * nao);
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            const float *d_ab = dia_int + ((size_t)(a * 3 + b)) * nn;
            const float *p_a = para_int + (size_t)a * nn;
            const float *dm_b = dens_mag + (size_t)b * nn;
            double dia = 0.0;
            double para = 0.0;
            for (int64_t i = 0; i < nao; i++) {
                for (int64_t j = 0; j < nao; j++) {
                    dia += (double)d_ab[i * nao + j] * (double)tot_dens[i * nao + j];
                    para += (double)p_a[i * nao + j] * (double)dm_b[j * nao + i];
                }
            }
            out_tensor[a * 3 + b] = (float)((double)ppm * (dia - 0.5 * para));
        }
    }
}
