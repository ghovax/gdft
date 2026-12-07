/* Persistent setup/allocation constructors for linear and sub-linear integral/SCF engines.
 * Kept under src/drv/ so hot kernel libraries (src/integrals/, src/scf/, src/xc/) remain zero-malloc. */
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_hmat.h"
#include "../../include/gdft/gdft_la.h"
#include "../../include/gdft/gdft_pcm.h"

struct gdft_ddlpb_ctx {
    gdft_ddcosmo_t cosmo;
    double kappa;
    double eps_solv;
    gdft_sep_kernel yukawa;
    gdft_h2_ulv *h2_precond;
    uint8_t *dirty_sph;
    double *X_prev;
    int has_prev;
    size_t mem_bytes;
};
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static void pari_sym_pinv(int64_t m, const double *A, double tau_reg, double *Ainv) {
    const gdft_mark mark = gdft_arena_mark();
    double *M = gdft_take((size_t)m * (size_t)m * sizeof(double));
    double *V = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
    memcpy(M, A, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        V[i * m + i] = 1.0;
        for (int64_t j = i + 1; j < m; j++)
            M[i * m + j] = M[j * m + i] = 0.5 * (M[i * m + j] + M[j * m + i]);
    }
    for (int sweep = 0; sweep < 45; sweep++) {
        double off = 0.0;
        for (int64_t p = 0; p < m; p++)
            for (int64_t q = p + 1; q < m; q++)
                off += M[p * m + q] * M[p * m + q];
        if (off < 1e-26) break;
        for (int64_t p = 0; p < m; p++) {
            for (int64_t q = p + 1; q < m; q++) {
                const double apq = M[p * m + q];
                if (fabs(apq) < 1e-15) continue;
                const double tau = (M[q * m + q] - M[p * m + p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                const double app = M[p * m + p];
                const double aqq = M[q * m + q];
                M[p * m + p] = app - t * apq;
                M[q * m + q] = aqq + t * apq;
                M[p * m + q] = M[q * m + p] = 0.0;
                for (int64_t r = 0; r < m; r++) {
                    if (r == p || r == q) continue;
                    const double arp = M[r * m + p];
                    const double arq = M[r * m + q];
                    M[r * m + p] = M[p * m + r] = c * arp - s * arq;
                    M[r * m + q] = M[q * m + r] = s * arp + c * arq;
                }
                for (int64_t r = 0; r < m; r++) {
                    const double vrp = V[r * m + p];
                    const double vrq = V[r * m + q];
                    V[r * m + p] = c * vrp - s * vrq;
                    V[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    memset(Ainv, 0, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t k = 0; k < m; k++) {
        const double d = M[k * m + k];
        if (d <= tau_reg) continue;
        const double inv_d = 1.0 / d;
        for (int64_t i = 0; i < m; i++) {
            const double vik = V[i * m + k] * inv_d;
            for (int64_t j = 0; j < m; j++)
                Ainv[i * m + j] += vik * V[j * m + k];
        }
    }
    gdft_arena_free(mark);
}

int gdft_pari_init(int64_t natm, const double *restrict atm_xyz, const int64_t *restrict ao_off,
    const int64_t *restrict aux_off, double r_cut_bohr, double omega, double tau_pari, double tau_fit,
    gdft_pari_2c_fn fn2c, gdft_pari_3c_fn fn3c, const void *fn_ctx, gdft_pari_ctx *out, int nthreads) {
    if (!atm_xyz || !ao_off || !aux_off || !fn2c || !fn3c || !out || natm <= 0)
        return -1;
    memset(out, 0, sizeof(*out));
    out->natm = natm;
    out->nao = ao_off[natm];
    out->naux = aux_off[natm];
    out->omega = omega;
    out->tau_pari = tau_pari > 0.0 ? tau_pari : GDFT_PARI_TAU_REG;
    out->tau_fit = tau_fit > 0.0 ? tau_fit : GDFT_PARI_TAU_FIT;
    const double rcut = r_cut_bohr > 0.0 ? r_cut_bohr : 12.0;
    const double rcut2 = rcut * rcut;

    out->ao_off = (int64_t *)malloc((size_t)(natm + 1) * sizeof(int64_t));
    out->aux_off = (int64_t *)malloc((size_t)(natm + 1) * sizeof(int64_t));
    out->ab_ptr = (int64_t *)calloc((size_t)(natm + 1), sizeof(int64_t));
    if (!out->ao_off || !out->aux_off || !out->ab_ptr) {
        gdft_pari_free(out);
        return -1;
    }
    memcpy(out->ao_off, ao_off, (size_t)(natm + 1) * sizeof(int64_t));
    memcpy(out->aux_off, aux_off, (size_t)(natm + 1) * sizeof(int64_t));

    /* O(N) spatial cell-list to find all atom pairs (A, B) with |R_A - R_B| <= rcut */
    const gdft_mark mark = gdft_arena_mark();
    double lo[3] = { atm_xyz[0], atm_xyz[1], atm_xyz[2] };
    double hi[3] = { atm_xyz[0], atm_xyz[1], atm_xyz[2] };
    for (int64_t a = 1; a < natm; a++) {
        for (int d = 0; d < 3; d++) {
            const double c = atm_xyz[3 * a + d];
            if (c < lo[d]) lo[d] = c;
            if (c > hi[d]) hi[d] = c;
        }
    }
    int64_t nc[3];
    for (int d = 0; d < 3; d++) {
        nc[d] = (int64_t)floor((hi[d] - lo[d]) / rcut) + 1;
        if (nc[d] < 1) nc[d] = 1;
        if (nc[d] > 64) nc[d] = 64;
    }
    const double cw[3] = {
        (hi[0] - lo[0] + 1e-6) / (double)nc[0],
        (hi[1] - lo[1] + 1e-6) / (double)nc[1],
        (hi[2] - lo[2] + 1e-6) / (double)nc[2]
    };
    const int64_t ncell = nc[0] * nc[1] * nc[2];
    int64_t *head = gdft_take((size_t)ncell * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)natm * sizeof(int64_t));
    for (int64_t c = 0; c < ncell; c++) head[c] = -1;
    for (int64_t a = 0; a < natm; a++) {
        int64_t ix = (int64_t)floor((atm_xyz[3 * a + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((atm_xyz[3 * a + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((atm_xyz[3 * a + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const int64_t cid = (ix * nc[1] + iy) * nc[2] + iz;
        next[a] = head[cid];
        head[cid] = a;
    }

    int64_t cap = natm * 16 + 32;
    out->ab_atom = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    if (!out->ab_atom) {
        gdft_arena_free(mark);
        gdft_pari_free(out);
        return -1;
    }
    int64_t npair = 0;
    for (int64_t a = 0; a < natm; a++) {
        out->ab_ptr[a] = npair;
        int64_t ix = (int64_t)floor((atm_xyz[3 * a + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((atm_xyz[3 * a + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((atm_xyz[3 * a + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t b = head[(jx * nc[1] + jy) * nc[2] + jz]; b >= 0; b = next[b]) {
                        const double rx = atm_xyz[3 * a + 0] - atm_xyz[3 * b + 0];
                        const double ry = atm_xyz[3 * a + 1] - atm_xyz[3 * b + 1];
                        const double rz = atm_xyz[3 * a + 2] - atm_xyz[3 * b + 2];
                        if (rx * rx + ry * ry + rz * rz <= rcut2) {
                            if (npair >= cap) {
                                cap *= 2;
                                out->ab_atom = (int64_t *)realloc(out->ab_atom, (size_t)cap * sizeof(int64_t));
                            }
                            out->ab_atom[npair++] = b;
                        }
                    }
                }
            }
        }
    }
    out->ab_ptr[natm] = npair;
    out->npair_ab = npair;

    out->c_off = (int64_t *)calloc((size_t)(npair + 1), sizeof(int64_t));
    int64_t total_c = 0;
    for (int64_t a = 0; a < natm; a++) {
        const int64_t na = ao_off[a + 1] - ao_off[a];
        const int64_t pa = aux_off[a + 1] - aux_off[a];
        for (int64_t k = out->ab_ptr[a]; k < out->ab_ptr[a + 1]; k++) {
            const int64_t b = out->ab_atom[k];
            const int64_t nb = ao_off[b + 1] - ao_off[b];
            const int64_t pb = (b == a) ? 0 : (aux_off[b + 1] - aux_off[b]);
            out->c_off[k] = total_c;
            total_c += (pa + pb) * na * nb;
        }
    }
    out->c_off[npair] = total_c;
    out->c_data = (double *)calloc((size_t)(total_c > 0 ? total_c : 1), sizeof(double));
    if (!out->c_data) {
        gdft_arena_free(mark);
        gdft_pari_free(out);
        return -1;
    }

    const int nth = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && natm >= 4)
#endif
    for (int64_t a = 0; a < natm; a++) {
        const int64_t ao_a0 = ao_off[a], na = ao_off[a + 1] - ao_a0;
        const int64_t aux_a0 = aux_off[a], pa = aux_off[a + 1] - aux_a0;
        for (int64_t k = out->ab_ptr[a]; k < out->ab_ptr[a + 1]; k++) {
            const int64_t b = out->ab_atom[k];
            const int64_t ao_b0 = ao_off[b], nb = ao_off[b + 1] - ao_b0;
            const int64_t aux_b0 = aux_off[b], pb = (b == a) ? 0 : (aux_off[b + 1] - aux_b0);
            const int64_t pab = pa + pb;
            const gdft_mark tmark = gdft_arena_mark();
            double *Jab = gdft_take((size_t)pab * (size_t)pab * sizeof(double));
            double *Jinv = gdft_take((size_t)pab * (size_t)pab * sizeof(double));
            double *Bab = gdft_take((size_t)pab * (size_t)(na * nb) * sizeof(double));
            int64_t *pidx = gdft_take((size_t)pab * sizeof(int64_t));
            for (int64_t i = 0; i < pa; i++) pidx[i] = aux_a0 + i;
            for (int64_t i = 0; i < pb; i++) pidx[pa + i] = aux_b0 + i;

            for (int64_t i = 0; i < pab; i++) {
                for (int64_t j = i; j < pab; j++) {
                    const double v = fn2c(pidx[i], pidx[j], omega, fn_ctx);
                    Jab[i * pab + j] = Jab[j * pab + i] = v;
                }
            }
            pari_sym_pinv(pab, Jab, out->tau_pari, Jinv);

            for (int64_t i = 0; i < pab; i++) {
                for (int64_t mu = 0; mu < na; mu++) {
                    for (int64_t nu = 0; nu < nb; nu++) {
                        Bab[i * (na * nb) + mu * nb + nu] = fn3c(pidx[i], ao_a0 + mu, ao_b0 + nu, omega, fn_ctx);
                    }
                }
            }
            double *Cab = out->c_data + out->c_off[k];
            for (int64_t i = 0; i < pab; i++) {
                for (int64_t q = 0; q < na * nb; q++) {
                    double s = 0.0;
                    for (int64_t j = 0; j < pab; j++)
                        s += Jinv[i * pab + j] * Bab[j * (na * nb) + q];
                    Cab[i * (na * nb) + q] = s;
                }
            }
            gdft_arena_free(tmark);
        }
    }

    out->mem_bytes = sizeof(gdft_pari_ctx) + (size_t)(3 * (natm + 1) + 2 * npair + 1) * sizeof(int64_t)
        + (size_t)total_c * sizeof(double);
    gdft_arena_free(mark);
    return 0;
}

void gdft_pari_free(gdft_pari_ctx *ctx) {
    if (!ctx) return;
    free(ctx->ao_off);
    free(ctx->aux_off);
    free(ctx->ab_ptr);
    free(ctx->ab_atom);
    free(ctx->c_off);
    free(ctx->c_data);
    free(ctx->j_diag);
    memset(ctx, 0, sizeof(*ctx));
}

static inline double es_kernel_exact(double z, double beta) {
    const double u = 1.0 - z * z;
    return u > 0.0 ? exp(beta * (sqrt(u) - 1.0)) : 0.0;
}

/* Fit degree-7 polynomial on subinterval [z0, z1] via 8 Chebyshev nodes (Horner coeffs in local t in [0, 1]). */
static void es_fit_poly(double z0, double z1, double beta, double coeff[GDFT_FINUFFT_POLY_DEG + 1]) {
    const int d = GDFT_FINUFFT_POLY_DEG;
    const int m = d + 1;
    double tx[8], fy[8], V[8][8];
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < m; i++) {
        tx[i] = 0.5 * (1.0 - cos(pi * (2.0 * i + 1.0) / (2.0 * m)));
        const double z = z0 + tx[i] * (z1 - z0);
        fy[i] = es_kernel_exact(z, beta);
        double p = 1.0;
        for (int j = 0; j < m; j++) {
            V[i][j] = p;
            p *= tx[i];
        }
    }
    /* Gaussian elimination with partial pivoting on tiny 8x8 system */
    for (int k = 0; k < m; k++) {
        int piv = k;
        double best = fabs(V[k][k]);
        for (int i = k + 1; i < m; i++) {
            if (fabs(V[i][k]) > best) { best = fabs(V[i][k]); piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < m; j++) {
                const double t = V[k][j]; V[k][j] = V[piv][j]; V[piv][j] = t;
            }
            const double t = fy[k]; fy[k] = fy[piv]; fy[piv] = t;
        }
        for (int i = k + 1; i < m; i++) {
            const double f = V[i][k] / V[k][k];
            for (int j = k; j < m; j++) V[i][j] -= f * V[k][j];
            fy[i] -= f * fy[k];
        }
    }
    for (int i = m - 1; i >= 0; i--) {
        double s = fy[i];
        for (int j = i + 1; j < m; j++) s -= V[i][j] * coeff[j];
        coeff[i] = s / V[i][i];
    }
}

static void es_deconv_1d(int64_t n, int w, double beta, double *out) {
    /* Exact Fourier transform of ES kernel on [-w/2, w/2] via 64-point midpoint rule */
    const double pi = 3.14159265358979323846;
    const int nq = 64;
    const double dz = 2.0 / (double)nq;
    for (int64_t k = 0; k < n; k++) {
        const int64_t ks = (k <= n / 2) ? k : (k - n);
        const double freq = 2.0 * pi * (double)ks / (double)n;
        double sum = 0.0;
        for (int q = 0; q < nq; q++) {
            const double z = -1.0 + ((double)q + 0.5) * dz;
            sum += es_kernel_exact(z, beta) * cos(freq * 0.5 * (double)w * z);
        }
        const double phi_hat = 0.5 * (double)w * dz * sum;
        out[k] = (fabs(phi_hat) > 1e-14) ? (1.0 / phi_hat) : 0.0;
    }
}

static int64_t next_pow2(int64_t v) {
    int64_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

int gdft_finufft_plan_init(int64_t nx, int64_t ny, int64_t nz, const double origin[3], const double box[3],
    double eps, gdft_finufft_plan *plan) {
    if (!origin || !box || !plan || nx < 4 || ny < 4 || nz < 4)
        return -1;
    memset(plan, 0, sizeof(*plan));
    plan->nx = next_pow2(nx);
    plan->ny = next_pow2(ny);
    plan->nz = next_pow2(nz);
    memcpy(plan->origin, origin, 3 * sizeof(double));
    memcpy(plan->box, box, 3 * sizeof(double));
    if (eps <= 0.0) eps = 1e-11;
    int w = (int)ceil(-log10(eps)) + 1;
    if (w < 4) w = 4;
    if (w > GDFT_FINUFFT_MAX_W) w = GDFT_FINUFFT_MAX_W;
    if (w & 1) w++; /* even width simplifies symmetric half-stencil */
    if (w > GDFT_FINUFFT_MAX_W) w = GDFT_FINUFFT_MAX_W;
    plan->w = w;
    plan->beta = 2.30 * (double)w;

    for (int s = 0; s < w; s++) {
        const double z0 = -1.0 + 2.0 * (double)s / (double)w;
        const double z1 = -1.0 + 2.0 * (double)(s + 1) / (double)w;
        es_fit_poly(z0, z1, plan->beta, plan->poly_es[s]);
    }
    plan->deconv_x = (double *)malloc((size_t)plan->nx * sizeof(double));
    plan->deconv_y = (double *)malloc((size_t)plan->ny * sizeof(double));
    plan->deconv_z = (double *)malloc((size_t)plan->nz * sizeof(double));
    if (!plan->deconv_x || !plan->deconv_y || !plan->deconv_z) {
        gdft_finufft_plan_free(plan);
        return -1;
    }
    es_deconv_1d(plan->nx, w, plan->beta, plan->deconv_x);
    es_deconv_1d(plan->ny, w, plan->beta, plan->deconv_y);
    es_deconv_1d(plan->nz, w, plan->beta, plan->deconv_z);
    plan->mem_bytes = sizeof(gdft_finufft_plan)
        + (size_t)(plan->nx + plan->ny + plan->nz) * sizeof(double);
    return 0;
}

void gdft_finufft_plan_free(gdft_finufft_plan *plan) {
    if (!plan) return;
    free(plan->deconv_x);
    free(plan->deconv_y);
    free(plan->deconv_z);
    memset(plan, 0, sizeof(*plan));
}

int gdft_shells_octree_pairs(int64_t nsh, const double *restrict sh_ctr, const double *restrict sh_alpha_min,
    const int *restrict sh_l, const double *restrict sh_cmax, double tau_ov, double tau_ext,
    gdft_qqr_pair **pairs_out, int64_t *npairs_out, int nthreads) {
    if (!sh_ctr || !sh_alpha_min || !sh_l || !pairs_out || !npairs_out || nsh <= 0)
        return -1;
    *pairs_out = NULL;
    *npairs_out = 0;
    if (tau_ov <= 0.0) tau_ov = 1e-12;
    if (tau_ext <= 0.0) tau_ext = 1e-11;

    const gdft_mark mark = gdft_arena_mark();
    double *rad = gdft_take((size_t)nsh * sizeof(double));
    double max_rad = 0.0;
    double lo[3] = { sh_ctr[0], sh_ctr[1], sh_ctr[2] };
    double hi[3] = { sh_ctr[0], sh_ctr[1], sh_ctr[2] };
    const double log_ov = log(1.0 / tau_ov);
    for (int64_t i = 0; i < nsh; i++) {
        const double ai = sh_alpha_min[i] > 1e-6 ? sh_alpha_min[i] : 1e-6;
        const double ci = (sh_cmax && sh_cmax[i] > 1e-12) ? sh_cmax[i] : 1.0;
        const double num = log_ov + log(ci > 1.0 ? ci : 1.0) + 0.5 * (double)sh_l[i];
        rad[i] = sqrt((num > 1.0 ? num : 1.0) / ai);
        if (rad[i] > max_rad) max_rad = rad[i];
        for (int d = 0; d < 3; d++) {
            const double c = sh_ctr[3 * i + d];
            if (c < lo[d]) lo[d] = c;
            if (c > hi[d]) hi[d] = c;
        }
    }

    const double cell_h = (2.0 * max_rad > 2.0) ? (2.0 * max_rad) : 2.0;
    int64_t nc[3];
    for (int d = 0; d < 3; d++) {
        nc[d] = (int64_t)floor((hi[d] - lo[d]) / cell_h) + 1;
        if (nc[d] < 1) nc[d] = 1;
        if (nc[d] > 64) nc[d] = 64;
    }
    const double cw[3] = {
        (hi[0] - lo[0] + 1e-6) / (double)nc[0],
        (hi[1] - lo[1] + 1e-6) / (double)nc[1],
        (hi[2] - lo[2] + 1e-6) / (double)nc[2]
    };
    const int64_t ncell = nc[0] * nc[1] * nc[2];
    int64_t *head = gdft_take((size_t)ncell * sizeof(int64_t));
    int64_t *next = gdft_take((size_t)nsh * sizeof(int64_t));
    for (int64_t c = 0; c < ncell; c++) head[c] = -1;
    for (int64_t i = 0; i < nsh; i++) {
        int64_t ix = (int64_t)floor((sh_ctr[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((sh_ctr[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((sh_ctr[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const int64_t cid = (ix * nc[1] + iy) * nc[2] + iz;
        next[i] = head[cid];
        head[cid] = i;
    }

    int64_t *cnt_per_i = gdft_take_zeros((size_t)(nsh + 1) * sizeof(int64_t));
    const int nth = nthreads > 0 ? nthreads : 1;
    const double log_ext = 2.0 * log(1.0 / tau_ext);

    /* Pass 1: count surviving pairs per shell i in parallel (strictly O(N_sh)) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(nth) if (nth > 1 && nsh >= 32)
#endif
    for (int64_t i = 0; i < nsh; i++) {
        int64_t ix = (int64_t)floor((sh_ctr[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((sh_ctr[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((sh_ctr[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const double ai = sh_alpha_min[i];
        int64_t cnt = 0;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t j = head[(jx * nc[1] + jy) * nc[2] + jz]; j >= 0; j = next[j]) {
                        if (j < i) continue;
                        const double rx = sh_ctr[3 * i + 0] - sh_ctr[3 * j + 0];
                        const double ry = sh_ctr[3 * i + 1] - sh_ctr[3 * j + 1];
                        const double rz = sh_ctr[3 * i + 2] - sh_ctr[3 * j + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        const double rsum = rad[i] + rad[j];
                        if (r2 > rsum * rsum) continue;
                        const double aj = sh_alpha_min[j];
                        const double mu = (ai * aj) / (ai + aj);
                        const double ov = exp(-mu * r2);
                        if (ov >= tau_ov) cnt++;
                    }
                }
            }
        }
        cnt_per_i[i + 1] = cnt;
    }

    for (int64_t i = 0; i < nsh; i++)
        cnt_per_i[i + 1] += cnt_per_i[i];
    const int64_t npairs = cnt_per_i[nsh];
    gdft_qqr_pair *pairs = (gdft_qqr_pair *)malloc((size_t)(npairs > 0 ? npairs : 1) * sizeof(gdft_qqr_pair));
    if (!pairs) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Pass 2: fill gdft_qqr_pair records with Maurer-Ochsenfeld extents & MBIE moments */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8) num_threads(nth) if (nth > 1 && nsh >= 32)
#endif
    for (int64_t i = 0; i < nsh; i++) {
        int64_t ix = (int64_t)floor((sh_ctr[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((sh_ctr[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((sh_ctr[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const double ai = sh_alpha_min[i];
        int64_t pos = cnt_per_i[i];
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t j = head[(jx * nc[1] + jy) * nc[2] + jz]; j >= 0; j = next[j]) {
                        if (j < i) continue;
                        const double rx = sh_ctr[3 * i + 0] - sh_ctr[3 * j + 0];
                        const double ry = sh_ctr[3 * i + 1] - sh_ctr[3 * j + 1];
                        const double rz = sh_ctr[3 * i + 2] - sh_ctr[3 * j + 2];
                        const double r2 = rx * rx + ry * ry + rz * rz;
                        const double rsum = rad[i] + rad[j];
                        if (r2 > rsum * rsum) continue;
                        const double aj = sh_alpha_min[j];
                        const double ap = ai + aj;
                        const double mu = (ai * aj) / ap;
                        const double ov = exp(-mu * r2);
                        if (ov < tau_ov) continue;

                        gdft_qqr_pair *p = &pairs[pos++];
                        p->sh_i = (int32_t)i;
                        p->sh_j = (int32_t)j;
                        const double ci = sh_cmax ? sh_cmax[i] : 1.0;
                        const double cj = sh_cmax ? sh_cmax[j] : 1.0;
                        p->q_schwarz = ci * cj * ov * pow(3.14159265358979323846 / ap, 0.75);
                        p->ext_ij = sqrt((log_ext + (double)(sh_l[i] + sh_l[j])) / ap);
                        for (int d = 0; d < 3; d++)
                            p->ctr[d] = (ai * sh_ctr[3 * i + d] + aj * sh_ctr[3 * j + d]) / ap;
                        const double r_eff = 1.0 / sqrt(2.0 * ap);
                        p->mbie_mom[0] = p->q_schwarz;
                        p->mbie_mom[1] = p->q_schwarz * r_eff;
                        p->mbie_mom[2] = p->q_schwarz * r_eff * r_eff;
                        p->mbie_mom[3] = p->q_schwarz * r_eff * r_eff * r_eff;
                    }
                }
            }
        }
    }

    *pairs_out = pairs;
    *npairs_out = npairs;
    gdft_arena_free(mark);
    return 0;
}


int gdft_chase_init(int64_t n, int64_t nev, int64_t nex, double tol, gdft_chase_ctx *ctx) {
    if (!ctx || n <= 0 || nev <= 0 || nev > n)
        return -1;
    memset(ctx, 0, sizeof(*ctx));
    ctx->n = n;
    ctx->nev = nev;
    if (nex <= 0) nex = (nev / 5 > 4) ? (nev / 5) : 4;
    if (nev + nex > n) nex = n - nev;
    ctx->nex = nex;
    ctx->deg_min = 4;
    ctx->deg_max = 36;
    ctx->tol = tol > 0.0 ? tol : 1e-12;
    ctx->warm_start = 1;
    ctx->has_prev = 0;
    const int64_t m = nev + nex;
    ctx->V_prev = (double *)calloc((size_t)n * (size_t)m, sizeof(double));
    ctx->eps_prev = (double *)calloc((size_t)m, sizeof(double));
    if (!ctx->V_prev || !ctx->eps_prev) {
        gdft_chase_free(ctx);
        return -1;
    }
    return 0;
}

void gdft_chase_free(gdft_chase_ctx *ctx) {
    if (!ctx) return;
    free(ctx->V_prev);
    free(ctx->eps_prev);
    memset(ctx, 0, sizeof(*ctx));
}

typedef struct {
    int64_t natm;
    const double *ctrs;
    const double *rad;
    double kappa;
} ddlpb_coarse_ctx;

static double ddlpb_coarse_kernel(int64_t i, int64_t j, const void *vctx) {
    const ddlpb_coarse_ctx *c = (const ddlpb_coarse_ctx *)vctx;
    if (i == j) {
        const double r = c->rad[i] > 0.1 ? c->rad[i] : 1.0;
        return (1.0 + c->kappa * r) / r;
    }
    const double dx = c->ctrs[3 * i + 0] - c->ctrs[3 * j + 0];
    const double dy = c->ctrs[3 * i + 1] - c->ctrs[3 * j + 1];
    const double dz = c->ctrs[3 * i + 2] - c->ctrs[3 * j + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double ri = c->rad[i] > 0.1 ? c->rad[i] : 1.0;
    const double rj = c->rad[j] > 0.1 ? c->rad[j] : 1.0;
    const double reff = sqrt(r * r + 0.25 * (ri + rj) * (ri + rj));
    return exp(-c->kappa * reff) / reff;
}

int gdft_ddlpb_init(int64_t natm, const double *restrict ctrs, const double *restrict rad,
    int lmax, int ngrid, double eta, double eps_solv, double kappa, gdft_ddlpb_ctx **ctx_out, int nthreads) {
    if (!ctrs || !rad || !ctx_out || natm <= 0)
        return -1;
    *ctx_out = NULL;
    gdft_ddlpb_ctx *ctx = (gdft_ddlpb_ctx *)calloc(1, sizeof(gdft_ddlpb_ctx));
    if (!ctx) return -1;
    ctx->kappa = kappa >= 0.0 ? kappa : 0.0;
    ctx->eps_solv = eps_solv > 1.0 ? eps_solv : 78.3553;
    const int lm_max = lmax > 0 ? lmax : 4;
    const int nlm = (lm_max + 1) * (lm_max + 1);
    const int ng = ngrid > 0 ? ngrid : 50;
    const double eta_val = eta > 0.0 ? eta : 0.2;

    gdft_ddcosmo_t *c = &ctx->cosmo;
    c->natm = natm;
    c->lmax = lm_max;
    c->nlm = nlm;
    c->ngrid = ng;
    c->eta = eta_val;
    c->is_ddpcm = 0;
    c->nthreads = nthreads > 0 ? nthreads : 1;
    c->ctrs = (double *)malloc((size_t)(3 * natm) * sizeof(double));
    c->rad = (double *)malloc((size_t)natm * sizeof(double));
    c->pts_1sph = (double *)malloc((size_t)(3 * ng) * sizeof(double));
    c->wts_1sph = (double *)malloc((size_t)ng * sizeof(double));
    c->ylm_1sph = (double *)malloc((size_t)ng * (size_t)nlm * sizeof(double));
    c->fi = (double *)calloc((size_t)natm * (size_t)ng, sizeof(double));
    c->ui = (double *)calloc((size_t)natm * (size_t)ng, sizeof(double));
    c->L_diag = (double *)calloc((size_t)natm * (size_t)nlm, sizeof(double));
    c->L_inv_diag = (double *)calloc((size_t)natm * (size_t)nlm, sizeof(double));
    c->nbr_off = (int64_t *)calloc((size_t)(natm + 1), sizeof(int64_t));
    if (!c->ctrs || !c->rad || !c->pts_1sph || !c->wts_1sph || !c->ylm_1sph
        || !c->fi || !c->ui || !c->L_diag || !c->L_inv_diag || !c->nbr_off) {
        gdft_ddlpb_free(ctx);
        return -1;
    }
    memcpy(c->ctrs, ctrs, (size_t)(3 * natm) * sizeof(double));
    memcpy(c->rad, rad, (size_t)natm * sizeof(double));

    const double pi = 3.14159265358979323846;
    const double ga = pi * (3.0 - sqrt(5.0));
    const double w0 = (4.0 * pi) / (double)ng;
    for (int g = 0; g < ng; g++) {
        const double z = 1.0 - 2.0 * ((double)g + 0.5) / (double)ng;
        const double rxy = sqrt(1.0 - z * z > 0.0 ? 1.0 - z * z : 0.0);
        const double phi = ga * (double)g;
        c->pts_1sph[3 * g + 0] = rxy * cos(phi);
        c->pts_1sph[3 * g + 1] = rxy * sin(phi);
        c->pts_1sph[3 * g + 2] = z;
        c->wts_1sph[g] = w0;
        gdft_ddcosmo_solid_harm(c->pts_1sph[3 * g + 0], c->pts_1sph[3 * g + 1], c->pts_1sph[3 * g + 2],
            lm_max, c->ylm_1sph + (size_t)g * (size_t)nlm, NULL, NULL);
    }

    /* Build O(N) overlapping sphere neighbor graph via 3D spatial cell list */
    double lo[3] = { 1e30, 1e30, 1e30 }, hi[3] = { -1e30, -1e30, -1e30 }, max_rad = 1.0;
    for (int64_t i = 0; i < natm; i++) {
        if (c->rad[i] > max_rad) max_rad = c->rad[i];
        for (int k = 0; k < 3; k++) {
            const double v = c->ctrs[3 * i + k];
            if (v < lo[k]) lo[k] = v;
            if (v > hi[k]) hi[k] = v;
        }
    }
    const double cell_base = 2.0 * max_rad > 1.0 ? 2.0 * max_rad : 1.0;
    int64_t nc[3];
    double cw[3];
    for (int k = 0; k < 3; k++) {
        const double span = hi[k] - lo[k] + 1e-6;
        double w = cell_base;
        int64_t n = (int64_t)ceil(span / w);
        if (n < 1) n = 1;
        if (n > 64) {
            n = 64;
            w = span / 64.0;
        }
        nc[k] = n;
        cw[k] = w;
    }
    const gdft_mark lmark = gdft_arena_mark();
    const int64_t ncell = nc[0] * nc[1] * nc[2];
    int64_t *head = (int64_t *)gdft_take((size_t)ncell * sizeof(int64_t));
    int64_t *next = (int64_t *)gdft_take((size_t)natm * sizeof(int64_t));
    for (int64_t k = 0; k < ncell; k++) head[k] = -1;
    for (int64_t i = 0; i < natm; i++) {
        int64_t ix = (int64_t)floor((c->ctrs[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((c->ctrs[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((c->ctrs[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        const int64_t cid = (ix * nc[1] + iy) * nc[2] + iz;
        next[i] = head[cid];
        head[cid] = i;
    }
    int64_t cap = natm * 16 + 16;
    c->nbr_idx = (int64_t *)malloc((size_t)cap * sizeof(int64_t));
    int64_t nnz = 0;
    for (int64_t i = 0; i < natm; i++) {
        c->nbr_off[i] = nnz;
        int64_t ix = (int64_t)floor((c->ctrs[3 * i + 0] - lo[0]) / cw[0]);
        int64_t iy = (int64_t)floor((c->ctrs[3 * i + 1] - lo[1]) / cw[1]);
        int64_t iz = (int64_t)floor((c->ctrs[3 * i + 2] - lo[2]) / cw[2]);
        if (ix < 0) ix = 0;
        if (ix >= nc[0]) ix = nc[0] - 1;
        if (iy < 0) iy = 0;
        if (iy >= nc[1]) iy = nc[1] - 1;
        if (iz < 0) iz = 0;
        if (iz >= nc[2]) iz = nc[2] - 1;
        for (int64_t dx = -1; dx <= 1; dx++) {
            const int64_t jx = ix + dx;
            if (jx < 0 || jx >= nc[0]) continue;
            for (int64_t dy = -1; dy <= 1; dy++) {
                const int64_t jy = iy + dy;
                if (jy < 0 || jy >= nc[1]) continue;
                for (int64_t dz = -1; dz <= 1; dz++) {
                    const int64_t jz = iz + dz;
                    if (jz < 0 || jz >= nc[2]) continue;
                    for (int64_t j = head[(jx * nc[1] + jy) * nc[2] + jz]; j >= 0; j = next[j]) {
                        if (i == j) continue;
                        const double rx = c->ctrs[3 * i + 0] - c->ctrs[3 * j + 0];
                        const double ry = c->ctrs[3 * i + 1] - c->ctrs[3 * j + 1];
                        const double rz = c->ctrs[3 * i + 2] - c->ctrs[3 * j + 2];
                        const double rsum = c->rad[i] + c->rad[j];
                        if (rx * rx + ry * ry + rz * rz < rsum * rsum) {
                            if (nnz >= cap) {
                                cap *= 2;
                                c->nbr_idx = (int64_t *)realloc(c->nbr_idx, (size_t)cap * sizeof(int64_t));
                            }
                            c->nbr_idx[nnz++] = j;
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(lmark);
    c->nbr_off[natm] = nnz;
    c->nnz = nnz;
    c->L_off = (double *)calloc((size_t)(nnz > 0 ? nnz : 1) * (size_t)nlm * (size_t)nlm, sizeof(double));

    /* Compute smooth switching ui(i, g) and diagonal L_diag(i, lm) = 4*pi / (2*l + 1) */
    for (int64_t i = 0; i < natm; i++) {
        const double ri = c->rad[i];
        for (int g = 0; g < ng; g++) {
            const double px = c->ctrs[3 * i + 0] + ri * c->pts_1sph[3 * g + 0];
            const double py = c->ctrs[3 * i + 1] + ri * c->pts_1sph[3 * g + 1];
            const double pz = c->ctrs[3 * i + 2] + ri * c->pts_1sph[3 * g + 2];
            double fi = 0.0;
            for (int64_t p = c->nbr_off[i]; p < c->nbr_off[i + 1]; p++) {
                const int64_t j = c->nbr_idx[p];
                const double dx = px - c->ctrs[3 * j + 0];
                const double dy = py - c->ctrs[3 * j + 1];
                const double dz = pz - c->ctrs[3 * j + 2];
                const double t = sqrt(dx * dx + dy * dy + dz * dz) / c->rad[j];
                double chi = 0.0;
                gdft_ddcosmo_switch(t, eta_val, &chi, NULL, NULL);
                fi += chi;
            }
            c->fi[i * ng + g] = fi;
            c->ui[i * ng + g] = (fi <= 1.0) ? (1.0 - fi) : 0.0;
        }
        int lm = 0;
        for (int l = 0; l <= lm_max; l++) {
            const double dl = (4.0 * pi) / (double)(2 * l + 1);
            for (int m = -l; m <= l; m++, lm++) {
                c->L_diag[i * nlm + lm] = dl;
                c->L_inv_diag[i * nlm + lm] = 1.0 / dl;
            }
        }
    }

    if (ctx->kappa > 0.0) {
        gdft_sep_kernel_build(GDFT_KERN_YUKAWA, ctx->kappa, 0.2, 200.0, 1e-10, &ctx->yukawa);
    }
    ddlpb_coarse_ctx hctx = { natm, c->ctrs, c->rad, ctx->kappa };
    if (gdft_h2_ulv_build(natm, c->ctrs, ddlpb_coarse_kernel, &hctx, 16, 0.8, 1e-9,
            &ctx->h2_precond, nthreads) == 0) {
        gdft_h2_ulv_factor(ctx->h2_precond, 1e-10, nthreads);
    }
    ctx->dirty_sph = (uint8_t *)malloc((size_t)natm);
    ctx->X_prev = (double *)calloc((size_t)natm * (size_t)nlm, sizeof(double));
    if (!ctx->dirty_sph || !ctx->X_prev) {
        gdft_ddlpb_free(ctx);
        return -1;
    }
    memset(ctx->dirty_sph, 1, (size_t)natm);
    ctx->mem_bytes = sizeof(gdft_ddlpb_ctx) + (size_t)natm + (size_t)natm * (size_t)nlm * sizeof(double)
        + (size_t)nnz * (size_t)nlm * (size_t)nlm * sizeof(double)
        + gdft_h2_ulv_mem_bytes(ctx->h2_precond);
    *ctx_out = ctx;
    return 0;
}

void gdft_ddlpb_free(gdft_ddlpb_ctx *ctx) {
    if (!ctx) return;
    gdft_ddcosmo_t *c = &ctx->cosmo;
    free(c->ctrs);
    free(c->rad);
    free(c->pts_1sph);
    free(c->wts_1sph);
    free(c->ylm_1sph);
    free(c->fi);
    free(c->ui);
    free(c->part_w);
    free(c->nbr_off);
    free(c->nbr_idx);
    free(c->L_diag);
    free(c->L_inv_diag);
    free(c->L_off);
    free(c->A_diag);
    free(c->A_off);
    gdft_h2_ulv_free(ctx->h2_precond);
    free(ctx->dirty_sph);
    free(ctx->X_prev);
    free(ctx);
}

static int selinv_cmp_i64(const void *a, const void *b) {
    const int64_t va = *(const int64_t *)a, vb = *(const int64_t *)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

/* Symbolic sparse Cholesky/LDL^T pattern of L (strict lower triangle, CSC by column) from BCSR pattern. */
int gdft_selinv_symbolic(const gdft_bcsr *pattern, gdft_selinv_sym *sym) {
    if (!pattern || !sym || pattern->n <= 0)
        return -1;
    memset(sym, 0, sizeof(*sym));
    const int64_t n = pattern->n;
    sym->n = n;
    sym->nsup = n;
    sym->perm = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    sym->iperm = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    sym->etree = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    sym->col_ptr = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    if (!sym->perm || !sym->iperm || !sym->etree || !sym->col_ptr) {
        gdft_selinv_sym_free(sym);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        sym->perm[i] = i;
        sym->iperm[i] = i;
        sym->etree[i] = -1;
    }

    /* Build lower-triangular adjacency of A from BCSR blocks */
    const gdft_mark mark = gdft_arena_mark();
    int64_t *a_cnt = gdft_take_zeros((size_t)(n + 1) * sizeof(int64_t));
    for (int64_t bi = 0; bi < pattern->nblk; bi++) {
        const int64_t r0 = pattern->blk_off[bi], rdim = pattern->blk_dim[bi];
        for (int64_t p = pattern->row_ptr[bi]; p < pattern->row_ptr[bi + 1]; p++) {
            const int64_t bj = pattern->col_idx[p];
            const int64_t c0 = pattern->blk_off[bj], cdim = pattern->blk_dim[bj];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    if (gi > gj) a_cnt[gj + 1]++;
                    else if (gj > gi) a_cnt[gi + 1]++;
                }
            }
        }
    }
    for (int64_t j = 0; j < n; j++) a_cnt[j + 1] += a_cnt[j];
    int64_t *a_row = gdft_take((size_t)(a_cnt[n] > 0 ? a_cnt[n] : 1) * sizeof(int64_t));
    int64_t *a_cur = gdft_take((size_t)n * sizeof(int64_t));
    memcpy(a_cur, a_cnt, (size_t)n * sizeof(int64_t));
    for (int64_t bi = 0; bi < pattern->nblk; bi++) {
        const int64_t r0 = pattern->blk_off[bi], rdim = pattern->blk_dim[bi];
        for (int64_t p = pattern->row_ptr[bi]; p < pattern->row_ptr[bi + 1]; p++) {
            const int64_t bj = pattern->col_idx[p];
            const int64_t c0 = pattern->blk_off[bj], cdim = pattern->blk_dim[bj];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    if (gi > gj) a_row[a_cur[gj]++] = gi;
                    else if (gj > gi) a_row[a_cur[gi]++] = gj;
                }
            }
        }
    }

    /* Symbolic elimination: for each column j = 0..n-1, L(:, j) = union of A(>j, j)
     * and L(>j, k) for all k < j with etree[k] == j. */
    int64_t **col_lists = gdft_take_zeros((size_t)n * sizeof(int64_t *));
    int64_t *col_len = gdft_take_zeros((size_t)n * sizeof(int64_t));
    int64_t *marker = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *tmp_rows = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) marker[i] = -1;

    /* Child linked list of etree */
    int64_t *child_head = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *child_next = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) { child_head[i] = -1; child_next[i] = -1; }

    int64_t total_nnz = 0;
    for (int64_t j = 0; j < n; j++) {
        int64_t cnt = 0;
        /* Direct entries from A(>j, j) */
        for (int64_t p = a_cnt[j]; p < a_cnt[j + 1]; p++) {
            const int64_t r = a_row[p];
            if (r > j && marker[r] != j) {
                marker[r] = j;
                tmp_rows[cnt++] = r;
            }
        }
        /* Fill-in from etree children k with etree[k] == j */
        for (int64_t k = child_head[j]; k >= 0; k = child_next[k]) {
            const int64_t *lk = col_lists[k];
            const int64_t lkl = col_len[k];
            for (int64_t p = 0; p < lkl; p++) {
                const int64_t r = lk[p];
                if (r > j && marker[r] != j) {
                    marker[r] = j;
                    tmp_rows[cnt++] = r;
                }
            }
        }
        if (cnt > 1)
            qsort(tmp_rows, (size_t)cnt, sizeof(int64_t), selinv_cmp_i64);
        col_len[j] = cnt;
        if (cnt > 0) {
            col_lists[j] = gdft_take((size_t)cnt * sizeof(int64_t));
            memcpy(col_lists[j], tmp_rows, (size_t)cnt * sizeof(int64_t));
            const int64_t par = tmp_rows[0];
            sym->etree[j] = par;
            child_next[j] = child_head[par];
            child_head[par] = j;
        }
        sym->col_ptr[j] = total_nnz;
        total_nnz += cnt;
    }
    sym->col_ptr[n] = total_nnz;
    sym->nnz_L = total_nnz;
    sym->row_idx = (int64_t *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int64_t));
    if (!sym->row_idx) {
        gdft_arena_free(mark);
        gdft_selinv_sym_free(sym);
        return -1;
    }
    for (int64_t j = 0; j < n; j++) {
        if (col_len[j] > 0)
            memcpy(sym->row_idx + sym->col_ptr[j], col_lists[j], (size_t)col_len[j] * sizeof(int64_t));
    }
    sym->mem_bytes = sizeof(gdft_selinv_sym) + (size_t)(4 * n + 1 + total_nnz) * sizeof(int64_t);
    gdft_arena_free(mark);
    return 0;
}

void gdft_selinv_sym_free(gdft_selinv_sym *sym) {
    if (!sym) return;
    free(sym->perm);
    free(sym->iperm);
    free(sym->etree);
    free(sym->col_ptr);
    free(sym->row_idx);
    memset(sym, 0, sizeof(*sym));
}
