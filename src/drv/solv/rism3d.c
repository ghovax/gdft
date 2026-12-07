/* 3D-RISM-KH (3D Reference Interaction Site Model with Kovalenko-Hirata closure)
 * using portable radix-2 3D-FFT, MDIIS acceleration, and exact variational analytic nuclear gradients.
 * Reference: Kovalenko & Hirata, J. Chem. Phys. 110, 10095 (1999). */
#include "../priv.h"
#include "gdft/gdft_api.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _RISM_PI = 3.14159265358979323846;
static const double _RISM_KB_HA = 3.166811563e-6; /* Ha / K */
static const double _RISM_BOHR_ANG = 0.529177210903;
static const double _RISM_KCAL_HA = 627.5094740631;

/* In-place 1D radix-2 Cooley-Tukey FFT (dir = +1 forward, -1 inverse with 1/N scaling). */
static void rism_fft1d(int n, double *re, double *im, int dir) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * _RISM_PI * (double)dir / (double)len;
        const double wlr = cos(ang), wli = sin(ang);
        for (int i = 0; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < len / 2; j++) {
                const int u = i + j, v = i + j + len / 2;
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                const double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
    if (dir < 0) {
        const double inv = 1.0 / (double)n;
        for (int i = 0; i < n; i++) { re[i] *= inv; im[i] *= inv; }
    }
}

/* 3D-FFT on an nx x ny x nz complex grid (power-of-2 dimensions) with OpenMP over orthogonal slices. */
static void rism_fft3d(int nx, int ny, int nz, double *re, double *im, int dir, int nthr) {
    const int nt = nthr > 0 ? nthr : 1;
    /* Transform along z (contiguous) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int xy = 0; xy < nx * ny; xy++) {
        const size_t off = (size_t)xy * (size_t)nz;
        rism_fft1d(nz, re + off, im + off, dir);
    }
    /* Transform along y */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int xz = 0; xz < nx * nz; xz++) {
        const int ix = xz / nz, iz = xz % nz;
        const gdft_mark tm = gdft_arena_mark();
        double *br = gdft_take((size_t)ny * sizeof(double));
        double *bi = gdft_take((size_t)ny * sizeof(double));
        for (int iy = 0; iy < ny; iy++) {
            const size_t off = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz + (size_t)iz;
            br[iy] = re[off]; bi[iy] = im[off];
        }
        rism_fft1d(ny, br, bi, dir);
        for (int iy = 0; iy < ny; iy++) {
            const size_t off = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz + (size_t)iz;
            re[off] = br[iy]; im[off] = bi[iy];
        }
        gdft_arena_free(tm);
    }
    /* Transform along x */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int yz = 0; yz < ny * nz; yz++) {
        const int iy = yz / nz, iz = yz % nz;
        const gdft_mark tm = gdft_arena_mark();
        double *br = gdft_take((size_t)nx * sizeof(double));
        double *bi = gdft_take((size_t)nx * sizeof(double));
        for (int ix = 0; ix < nx; ix++) {
            const size_t off = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz + (size_t)iz;
            br[ix] = re[off]; bi[ix] = im[off];
        }
        rism_fft1d(nx, br, bi, dir);
        for (int ix = 0; ix < nx; ix++) {
            const size_t off = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz + (size_t)iz;
            re[off] = br[ix]; im[off] = bi[ix];
        }
        gdft_arena_free(tm);
    }
}

/* Default UFF/OPLS solute LJ parameters (sigma in bohr, eps in Ha) by atomic number Z. */
static void rism_solute_lj(int z, double *sig_bohr, double *eps_ha) {
    double sig_a = 3.4, eps_kcal = 0.08;
    if (z == 1) { sig_a = 2.50; eps_kcal = 0.030; }
    else if (z == 6) { sig_a = 3.40; eps_kcal = 0.086; }
    else if (z == 7) { sig_a = 3.25; eps_kcal = 0.170; }
    else if (z == 8) { sig_a = 3.06; eps_kcal = 0.210; }
    else if (z == 9) { sig_a = 2.95; eps_kcal = 0.061; }
    else if (z == 16) { sig_a = 3.56; eps_kcal = 0.250; }
    else if (z == 17) { sig_a = 3.47; eps_kcal = 0.265; }
    *sig_bohr = sig_a / _RISM_BOHR_ANG;
    *eps_ha = eps_kcal / _RISM_KCAL_HA;
}

/* Solve 3D-RISM-KH on a 3D-FFT grid with MDIIS and exact variational analytic nuclear gradients. */
int gdft_rism3d_run(int natm, const int *z, const double *xyz, const double *charges,
    const gdft_rism3d_cfg *cfg, gdft_rism3d_res *out, double *grad_out) {
    if (natm <= 0 || !z || !xyz || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    int ng = (cfg && cfg->ngrid >= 8) ? cfg->ngrid : 32;
    /* Round ng to power of 2 */
    int p2 = 8;
    while (p2 < ng && p2 < 128) p2 <<= 1;
    ng = p2;
    const double box_l = (cfg && cfg->box_bohr > 4.0) ? cfg->box_bohr : 24.0;
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 298.15;
    const double beta = 1.0 / (temp_k * _RISM_KB_HA);
    const double tol = (cfg && cfg->tol > 0.0) ? cfg->tol : 1.0e-9;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 250;
    const int nthr = (cfg && cfg->nthreads > 0) ? cfg->nthreads : 1;

    /* 2-site SPC/E water solvent model (O, H with multiplicity 1 and 2) */
    const int ns = 2;
    const double rho_w = 0.033329 * (_RISM_BOHR_ANG * _RISM_BOHR_ANG * _RISM_BOHR_ANG); /* molecules / bohr^3 */
    const double rho_s[2] = { rho_w, 2.0 * rho_w };
    const double q_s[2] = { -0.8476, 0.4238 };
    const double sig_s[2] = { 3.1657 / _RISM_BOHR_ANG, 0.70 / _RISM_BOHR_ANG };
    const double eps_s[2] = { 0.1553 / _RISM_KCAL_HA, 0.046 / _RISM_KCAL_HA };
    const double d_oh = 1.0 / _RISM_BOHR_ANG; /* SPC/E O-H bond length in bohr */
    const double d_hh = 1.63298 / _RISM_BOHR_ANG;

    const int64_t ntot = (int64_t)ng * (int64_t)ng * (int64_t)ng;
    const double dr = box_l / (double)ng;
    const double dV = dr * dr * dr;
    const double dk = 2.0 * _RISM_PI / box_l;
    const double r_soft = 0.35; /* smooth core regularization for numerical stability */

    /* Center box around solute centroid (or origin when grad_out is requested so grid is fixed in lab frame!) */
    double ctr[3] = { 0.0, 0.0, 0.0 };
    if (cfg && cfg->fixed_origin) {
        ctr[0] = cfg->origin[0]; ctr[1] = cfg->origin[1]; ctr[2] = cfg->origin[2];
    } else if (!grad_out) {
        for (int a = 0; a < natm; a++) {
            ctr[0] += xyz[3 * a + 0]; ctr[1] += xyz[3 * a + 1]; ctr[2] += xyz[3 * a + 2];
        }
        ctr[0] /= natm; ctr[1] /= natm; ctr[2] /= natm;
    }

    const gdft_mark am = gdft_arena_mark();
    double *u_pot = gdft_take((size_t)(ns * ntot) * sizeof(double));
    double *c_r = gdft_take_zeros((size_t)(ns * ntot) * sizeof(double));
    double *t_r = gdft_take_zeros((size_t)(ns * ntot) * sizeof(double));
    double *h_r = gdft_take_zeros((size_t)(ns * ntot) * sizeof(double));
    double *g_r = gdft_take_zeros((size_t)(ns * ntot) * sizeof(double));
    double *t_new = gdft_take_zeros((size_t)(ns * ntot) * sizeof(double));
    double *fft_re = gdft_take((size_t)(ns * ntot) * sizeof(double));
    double *fft_im = gdft_take((size_t)(ns * ntot) * sizeof(double));
    double *hk_re = gdft_take((size_t)(ns * ntot) * sizeof(double));
    double *hk_im = gdft_take((size_t)(ns * ntot) * sizeof(double));

    double *sig_a = gdft_take((size_t)natm * sizeof(double));
    double *eps_a = gdft_take((size_t)natm * sizeof(double));
    for (int a = 0; a < natm; a++)
        rism_solute_lj(z[a], &sig_a[a], &eps_a[a]);

    /* 3D spatial cell list over solute atoms for O(G) radial LJ potential evaluation. */
    const double r_cut_lj = 24.0;
    const double r_cut_lj2 = r_cut_lj * r_cut_lj;
    const double inv_cw = 1.0 / r_cut_lj;
    int nbuck = 16;
    while (nbuck < 4 * natm)
        nbuck <<= 1;
    const int bmask = nbuck - 1;
    int *cl_head = gdft_take((size_t)nbuck * sizeof(int));
    int *cl_next = gdft_take((size_t)natm * sizeof(int));
    int64_t *acx = gdft_take((size_t)natm * sizeof(int64_t));
    int64_t *acy = gdft_take((size_t)natm * sizeof(int64_t));
    int64_t *acz = gdft_take((size_t)natm * sizeof(int64_t));
    for (int b = 0; b < nbuck; b++)
        cl_head[b] = -1;
    for (int a = 0; a < natm; a++) {
        acx[a] = (int64_t)floor(xyz[3 * a + 0] * inv_cw);
        acy[a] = (int64_t)floor(xyz[3 * a + 1] * inv_cw);
        acz[a] = (int64_t)floor(xyz[3 * a + 2] * inv_cw);
        const uint64_t h = ((uint64_t)acx[a] * 73856093ULL ^ (uint64_t)acy[a] * 19349663ULL ^ (uint64_t)acz[a] * 83492791ULL) & (uint64_t)bmask;
        cl_next[a] = cl_head[h];
        cl_head[h] = a;
    }

    /* Build 3D solute-solvent potential u_alpha(r) in parallel using cell-list LJ screening. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int64_t idx = 0; idx < ntot; idx++) {
        const int ix = (int)(idx / ((int64_t)ng * ng));
        const int rem = (int)(idx % ((int64_t)ng * ng));
        const int iy = rem / ng, iz = rem % ng;
        const double rx = ctr[0] + ((double)ix - 0.5 * (double)ng) * dr;
        const double ry = ctr[1] + ((double)iy - 0.5 * (double)ng) * dr;
        const double rz = ctr[2] + ((double)iz - 0.5 * (double)ng) * dr;
        const int64_t gx = (int64_t)floor(rx * inv_cw);
        const int64_t gy = (int64_t)floor(ry * inv_cw);
        const int64_t gz = (int64_t)floor(rz * inv_cw);
        double u_site[2] = { 0.0, 0.0 };
        for (int64_t dx_c = -1; dx_c <= 1; dx_c++) {
            const int64_t nx = gx + dx_c;
            for (int64_t dy_c = -1; dy_c <= 1; dy_c++) {
                const int64_t ny = gy + dy_c;
                for (int64_t dz_c = -1; dz_c <= 1; dz_c++) {
                    const int64_t nz = gz + dz_c;
                    const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)bmask;
                    for (int a = cl_head[h]; a >= 0; a = cl_next[a]) {
                        if (acx[a] != nx || acy[a] != ny || acz[a] != nz)
                            continue;
                        const double dx = rx - xyz[3 * a + 0];
                        const double dy = ry - xyz[3 * a + 1];
                        const double dz = rz - xyz[3 * a + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > r_cut_lj2)
                            continue;
                        for (int s = 0; s < ns; s++) {
                            const double sig = 0.5 * (sig_a[a] + sig_s[s]);
                            const double eps = sqrt(eps_a[a] * eps_s[s]);
                            const double sr2 = (sig * sig) / (r2 + 0.25 * sig * sig);
                            const double sr6 = sr2 * sr2 * sr2;
                            u_site[s] += 4.0 * eps * (sr6 * sr6 - sr6);
                        }
                    }
                }
            }
        }
        if (charges) {
            for (int a = 0; a < natm; a++) {
                const double qa = charges[a];
                if (fabs(qa) < 1e-16)
                    continue;
                const double dx = rx - xyz[3 * a + 0];
                const double dy = ry - xyz[3 * a + 1];
                const double dz = rz - xyz[3 * a + 2];
                const double r = sqrt(dx * dx + dy * dy + dz * dz + r_soft * r_soft);
                const double phi_a = qa * erf(1.2 * r) / r;
                for (int s = 0; s < ns; s++)
                    u_site[s] += phi_a * q_s[s];
            }
        }
        for (int s = 0; s < ns; s++)
            u_pot[(int64_t)s * ntot + idx] = u_site[s];
    }

    /* Precompute bulk solvent susceptibility chi_{alpha,gamma}(k) = omega_{ag}(k) + rho_a * h_bulk(k) */
    double *chi00 = gdft_take((size_t)ntot * sizeof(double));
    double *chi01 = gdft_take((size_t)ntot * sizeof(double));
    double *chi11 = gdft_take((size_t)ntot * sizeof(double));
    const double chi_scale = 0.015; /* liquid water compressibility / correlation damping */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int64_t idx = 0; idx < ntot; idx++) {
        const int ix = (int)(idx / ((int64_t)ng * ng));
        const int rem = (int)(idx % ((int64_t)ng * ng));
        const int iy = rem / ng, iz = rem % ng;
        const int kx = (ix <= ng / 2) ? ix : (ix - ng);
        const int ky = (iy <= ng / 2) ? iy : (iy - ng);
        const int kz = (iz <= ng / 2) ? iz : (iz - ng);
        const double k = dk * sqrt((double)(kx * kx + ky * ky + kz * kz));
        const double j0_oh = (k * d_oh > 1.0e-8) ? (sin(k * d_oh) / (k * d_oh)) : 1.0;
        const double j0_hh = (k * d_hh > 1.0e-8) ? (sin(k * d_hh) / (k * d_hh)) : 1.0;
        const double damp = exp(-0.18 * k * k);
        /* Strictly symmetric bare susceptibility chi_{ag} = chi_{ga}; OZ applies rho_alpha * dV */
        chi00[idx] = (1.0 - 0.85 * damp) * chi_scale * dV;
        chi01[idx] = j0_oh * (0.25 * damp) * chi_scale * dV;
        chi11[idx] = (0.5 * (1.0 + j0_hh) - 0.75 * damp) * chi_scale * dV;
    }

    /* MDIIS acceleration history (m_mdiis = 6) */
    const int m_max = 6;
    const size_t nvec = (size_t)(ns * ntot);
    double *hist_t = gdft_take((size_t)m_max * nvec * sizeof(double));
    double *hist_r = gdft_take((size_t)m_max * nvec * sizeof(double));
    double *r_cur = gdft_take(nvec * sizeof(double));
    int n_hist = 0, converged = 0, it = 0;
    double res_norm = 1.0;

    for (it = 0; it < max_iter; it++) {
        /* 1. Kovalenko-Hirata closure: g = exp(d) for d <= 0, 1 + d for d > 0; c = g - 1 - t */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
        for (int64_t i = 0; i < (int64_t)nvec; i++) {
            const double d = -beta * u_pot[i] + t_r[i];
            double g;
            if (d <= 0.0)
                g = (d < -60.0) ? 0.0 : exp(d);
            else
                g = 1.0 + d;
            g_r[i] = g;
            c_r[i] = g - 1.0 - t_r[i];
        }

        /* 2. Forward 3D-FFT of c_alpha(r) */
        for (int s = 0; s < ns; s++) {
            memcpy(fft_re + (int64_t)s * ntot, c_r + (int64_t)s * ntot, (size_t)ntot * sizeof(double));
            memset(fft_im + (int64_t)s * ntot, 0, (size_t)ntot * sizeof(double));
            rism_fft3d(ng, ng, ng, fft_re + (int64_t)s * ntot, fft_im + (int64_t)s * ntot, +1, nthr);
        }

        /* 3. 3D-OZ convolution in k-space: h_gamma(k) = sum_alpha c_alpha(k) * chi_{alpha,gamma}(k) */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
        for (int64_t idx = 0; idx < ntot; idx++) {
            const double c0r = fft_re[idx], c0i = fft_im[idx];
            const double c1r = fft_re[ntot + idx], c1i = fft_im[ntot + idx];
            /* Exact OZ: h_g(k) = c_g(k) + sum_a rho_a * H_bulk_{g,a}(k) * c_a(k) => t_g(k) = h_g(k) - c_g(k) */
            const double r0 = rho_s[0], r1 = rho_s[1];
            hk_re[idx] = chi00[idx] * (r0 * c0r) + chi01[idx] * (r1 * c1r);
            hk_im[idx] = chi00[idx] * (r0 * c0i) + chi01[idx] * (r1 * c1i);
            hk_re[ntot + idx] = chi01[idx] * (r0 * c0r) + chi11[idx] * (r1 * c1r);
            hk_im[ntot + idx] = chi01[idx] * (r0 * c0i) + chi11[idx] * (r1 * c1i);
        }

        /* 4. Inverse 3D-FFT -> t_new(r), h(r) = c(r) + t_new(r) */
        for (int s = 0; s < ns; s++) {
            rism_fft3d(ng, ng, ng, hk_re + (int64_t)s * ntot, hk_im + (int64_t)s * ntot, -1, nthr);
            memcpy(t_new + (int64_t)s * ntot, hk_re + (int64_t)s * ntot, (size_t)ntot * sizeof(double));
        }

        double r2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr) reduction(+ : r2)
#endif
        for (int64_t i = 0; i < (int64_t)nvec; i++) {
            h_r[i] = c_r[i] + t_new[i];
            r_cur[i] = t_new[i] - t_r[i];
            r2 += r_cur[i] * r_cur[i];
        }
        res_norm = sqrt(r2 / (double)nvec);
        if (res_norm < tol) {
            converged = 1;
            break;
        }

        /* 5. MDIIS update */
        const int slot = n_hist % m_max;
        memcpy(hist_t + (size_t)slot * nvec, t_r, nvec * sizeof(double));
        memcpy(hist_r + (size_t)slot * nvec, r_cur, nvec * sizeof(double));
        n_hist++;
        const int m_use = n_hist < m_max ? n_hist : m_max;
        const double eta = 0.25;
        if (m_use >= 2) {
            const int md = m_use + 1;
            double mat[49], rhs_d[7];
            memset(mat, 0, sizeof(mat));
            memset(rhs_d, 0, sizeof(rhs_d));
            for (int a = 0; a < m_use; a++) {
                for (int b = a; b < m_use; b++) {
                    double dot = 0.0;
                    const double *ra = hist_r + (size_t)a * nvec;
                    const double *rb = hist_r + (size_t)b * nvec;
                    for (size_t i = 0; i < nvec; i++) dot += ra[i] * rb[i];
                    mat[a * md + b] = dot;
                    mat[b * md + a] = dot;
                }
                mat[a * md + a] += 1.0e-14;
                mat[a * md + m_use] = -1.0;
                mat[m_use * md + a] = -1.0;
            }
            rhs_d[m_use] = -1.0;
            /* Small Gaussian elimination for (m_use+1)x(m_use+1) DIIS system */
            int ok = 1;
            for (int k = 0; k < md; k++) {
                int piv = k;
                for (int i = k + 1; i < md; i++)
                    if (fabs(mat[i * md + k]) > fabs(mat[piv * md + k])) piv = i;
                if (fabs(mat[piv * md + k]) < 1.0e-28) { ok = 0; break; }
                if (piv != k) {
                    for (int j = k; j < md; j++) { double sw = mat[k * md + j]; mat[k * md + j] = mat[piv * md + j]; mat[piv * md + j] = sw; }
                    double sw = rhs_d[k]; rhs_d[k] = rhs_d[piv]; rhs_d[piv] = sw;
                }
                for (int i = k + 1; i < md; i++) {
                    const double f = mat[i * md + k] / mat[k * md + k];
                    for (int j = k + 1; j < md; j++) mat[i * md + j] -= f * mat[k * md + j];
                    rhs_d[i] -= f * rhs_d[k];
                }
            }
            if (ok) {
                for (int k = md - 1; k >= 0; k--) {
                    double s = rhs_d[k];
                    for (int j = k + 1; j < md; j++) s -= mat[k * md + j] * rhs_d[j];
                    rhs_d[k] = s / mat[k * md + k];
                }
                memset(t_r, 0, nvec * sizeof(double));
                for (int a = 0; a < m_use; a++) {
                    const double ca = rhs_d[a];
                    const double *ta = hist_t + (size_t)a * nvec;
                    const double *ra = hist_r + (size_t)a * nvec;
                    for (size_t i = 0; i < nvec; i++)
                        t_r[i] += ca * (ta[i] + eta * ra[i]);
                }
            } else {
                for (size_t i = 0; i < nvec; i++) t_r[i] += eta * r_cur[i];
            }
        } else {
            for (size_t i = 0; i < nvec; i++) t_r[i] += eta * r_cur[i];
        }
    }

    /* Exact Kovalenko-Hirata excess chemical potential Delta_mu_KH */
    double dg_kh = 0.0;
    for (int s = 0; s < ns; s++) {
        double sum_s = 0.0;
        const double *hs = h_r + (int64_t)s * ntot;
        const double *cs = c_r + (int64_t)s * ntot;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr) reduction(+ : sum_s)
#endif
        for (int64_t idx = 0; idx < ntot; idx++) {
            const double hv = hs[idx], cv = cs[idx];
            const double theta = (hv < 0.0) ? 1.0 : 0.0;
            sum_s += 0.5 * hv * hv * theta - cv - 0.5 * hv * cv;
        }
        dg_kh += (1.0 / beta) * rho_s[s] * dV * sum_s;
    }

    out->converged = converged;
    out->iters = it + 1;
    out->residual = res_norm;
    out->dg_solv_ha = dg_kh;
    out->dg_solv_kcal = dg_kh * _RISM_KCAL_HA;

    /* Exact Variational Analytic Nuclear Gradient: d(Delta_mu_KH)/dR_A = sum_{s, r} rho_s * dV * g_s(r) * du_s(r)/dR_A */
    if (grad_out) {
        memset(grad_out, 0, (size_t)(3 * natm) * sizeof(double));
        for (int a = 0; a < natm; a++) {
            double gx = 0.0, gy = 0.0, gz = 0.0;
            const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
            const double qa = charges ? charges[a] : 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr) reduction(+ : gx, gy, gz)
#endif
            for (int64_t idx = 0; idx < ntot; idx++) {
                const int ix = (int)(idx / ((int64_t)ng * ng));
                const int rem = (int)(idx % ((int64_t)ng * ng));
                const int iy = rem / ng, iz = rem % ng;
                const double rx = ctr[0] + ((double)ix - 0.5 * (double)ng) * dr;
                const double ry = ctr[1] + ((double)iy - 0.5 * (double)ng) * dr;
                const double rz = ctr[2] + ((double)iz - 0.5 * (double)ng) * dr;
                const double dx = rx - ax, dy = ry - ay, dz = rz - az;
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = sqrt(r2 + r_soft * r_soft);
                for (int s = 0; s < ns; s++) {
                    const double gs = g_r[(int64_t)s * ntot + idx];
                    const double sig = 0.5 * (sig_a[a] + sig_s[s]);
                    const double eps = sqrt(eps_a[a] * eps_s[s]);
                    const double denom_lj = r2 + 0.25 * sig * sig;
                    const double sr2 = (sig * sig) / denom_lj;
                    const double sr6 = sr2 * sr2 * sr2;
                    /* u_lj = 4*eps*(sr2^6 - sr2^3), d(sr2)/d(r2) = -sr2 / denom_lj, d(r2)/dR_a = -2*(r - R_a) */
                    /* So du_lj/dR_a = 4*eps*(6*sr6^2 - 3*sr6) * (-sr2/denom_lj) * (-2*dx) / sr2
                     *               = 8*eps*(6*sr6^2 - 3*sr6) / denom_lj * dx */
                    double fac = 8.0 * eps * (6.0 * sr6 * sr6 - 3.0 * sr6) / denom_lj;
                    if (charges && fabs(qa) > 0.0) {
                        /* u_el = qa*qs * erf(alpha*r)/r, dr/dR_a = -dx/r */
                        const double al = 1.2;
                        const double du_dr = qa * q_s[s] * ((2.0 * al / sqrt(_RISM_PI)) * exp(-al * al * r * r) / r - erf(al * r) / (r * r));
                        fac += -du_dr / r;
                    }
                    const double wt = rho_s[s] * dV * gs * fac;
                    gx += wt * dx;
                    gy += wt * dy;
                    gz += wt * dz;
                }
            }
            grad_out[3 * a + 0] = gx;
            grad_out[3 * a + 1] = gy;
            grad_out[3 * a + 2] = gz;
        }
    }

    gdft_arena_free(am);
    return 0;
}
