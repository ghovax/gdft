/* Native C11 float64 GIPAW solid-state NMR chemical shielding tensors, periodic
 * Ewald EFG/NQR tensors, periodic Adler-Wiser/Lindhard RPA EELS, and X-ray/neutron
 * scattering S(Q) and G(r). */
#include "gdft/gdft_gipaw.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_fft.h"
#include "gdft_linalg.h"
#include "gdft_trc.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _GIPAW_PI = 3.14159265358979323846;
static const double _GIPAW_TWO_PI = 6.28318530717958647692;
static const double _GIPAW_FOUR_PI = 12.56637061435917295385;
static const double _GIPAW_TWO_OVER_SQRT_PI = 1.12837916709551257390;
static const double _GIPAW_ALPHA_FS = 7.2973525693e-3;
static const double _GIPAW_PPM = 1.0e6;

void gdft_gipaw_cfg_init(gdft_gipaw_cfg *cfg) {
    if (!cfg)
        return;
    cfg->q_fd = GDFT_GIPAW_Q_FD;
    cfg->eta = GDFT_GIPAW_ETA;
    cfg->ewald_alpha = GDFT_GIPAW_EWALD_ALPHA;
    cfg->ewald_rmax = GDFT_GIPAW_EWALD_RMAX;
    cfg->ewald_gmax = GDFT_GIPAW_EWALD_GMAX;
    cfg->n_omega = GDFT_GIPAW_N_OMEGA;
    cfg->n_q = GDFT_GIPAW_N_Q;
    cfg->n_r = GDFT_GIPAW_N_R;
    cfg->omega_max = GDFT_GIPAW_OMEGA_MAX;
    cfg->q_max = GDFT_GIPAW_Q_MAX;
    cfg->r_max = GDFT_GIPAW_R_MAX;
    cfg->sigma_q = 0.0;
    cfg->deg_tol = GDFT_GIPAW_DEG_TOL;
    cfg->zero_tol = GDFT_GIPAW_ZERO_TOL;
    cfg->eps = GDFT_GIPAW_EPS;
    cfg->mic_tol = GDFT_GIPAW_MIC_TOL;
    cfg->sinc_cut_lo = GDFT_GIPAW_SINC_CUT_LO;
    cfg->sinc_cut_hi = GDFT_GIPAW_SINC_CUT_HI;
    cfg->nthreads = 1;
}

/* Reciprocal lattice B = 2*pi*(A^-1)^T; returns cell volume |det(A)|. */
static double gipaw_recip_lat(const double a_lat[9], double eps, double b_lat[9]) {
    double c0[3], c1[3], c2[3];
    cross3(a_lat + 3, a_lat + 6, c0);
    cross3(a_lat + 6, a_lat + 0, c1);
    cross3(a_lat + 0, a_lat + 3, c2);
    const double det = dot3(a_lat + 0, c0);
    if (fabs(det) < eps)
        return 0.0;
    const double inv = _GIPAW_TWO_PI / det;
    for (int c = 0; c < 3; c++) {
        b_lat[0 + c] = inv * c0[c];
        b_lat[3 + c] = inv * c1[c];
        b_lat[6 + c] = inv * c2[c];
    }
    return fabs(det);
}

/* Maximum integer shell index along each lattice axis to cover sphere of radius r_cut. */
static void gipaw_shell_bounds(const double lat[9], double r_cut, double eps, int nmax[3]) {
    double recip[9];
    const double vol = gipaw_recip_lat(lat, eps, recip);
    if (vol < eps) {
        nmax[0] = nmax[1] = nmax[2] = 0;
        return;
    }
    for (int d = 0; d < 3; d++) {
        const double bnorm = sqrt(dot3(recip + 3 * d, recip + 3 * d));
        const double h_d = _GIPAW_TWO_PI / bnorm;
        const int n = (int)ceil(r_cut / h_d) + 1;
        nmax[d] = (n < 1) ? 1 : n;
    }
}

/* Symmetrize and project out the trace of a 3x3 tensor in place. */
static void gipaw_sym_traceless(double t[9]) {
    const double tr = (t[0] + t[4] + t[8]) / 3.0;
    t[0] -= tr;
    t[4] -= tr;
    t[8] -= tr;
    const double s01 = 0.5 * (t[1] + t[3]);
    const double s02 = 0.5 * (t[2] + t[6]);
    const double s12 = 0.5 * (t[5] + t[7]);
    t[1] = t[3] = s01;
    t[2] = t[6] = s02;
    t[5] = t[7] = s12;
}

/* Real-space Ewald ionic EFG contribution for all atoms. */
static void gipaw_efg_real(const double a_lat[9], int natm, const double *xyz,
    const double *z_ion, double alpha, double r_cut, double eps, int nth, double *v_ion) {
    int nmax[3];
    gipaw_shell_bounds(a_lat, r_cut, eps, nmax);
    const double r_cut2 = r_cut * r_cut;
    const double a2 = alpha * alpha;
    (void)nth;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int i = 0; i < natm; i++) {
        double acc[9] = { 0 };
        const double ri[3] = { xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2] };
        for (int n0 = -nmax[0]; n0 <= nmax[0]; n0++) {
            for (int n1 = -nmax[1]; n1 <= nmax[1]; n1++) {
                for (int n2 = -nmax[2]; n2 <= nmax[2]; n2++) {
                    double tv[3];
                    for (int c = 0; c < 3; c++)
                        tv[c] = n0 * a_lat[c] + n1 * a_lat[3 + c] + n2 * a_lat[6 + c];
                    for (int j = 0; j < natm; j++) {
                        if (i == j && n0 == 0 && n1 == 0 && n2 == 0)
                            continue;
                        const double dx = ri[0] - (xyz[3 * j] + tv[0]);
                        const double dy = ri[1] - (xyz[3 * j + 1] + tv[1]);
                        const double dz = ri[2] - (xyz[3 * j + 2] + tv[2]);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < eps || r2 > r_cut2)
                            continue;
                        const double r = sqrt(r2);
                        const double ar = alpha * r;
                        const double ar2 = a2 * r2;
                        const double f = erfc(ar) + _GIPAW_TWO_OVER_SQRT_PI * ar * (1.0 + (2.0 / 3.0) * ar2) * exp(-ar2);
                        const double coeff = z_ion[j] * (3.0 / (r2 * r)) * f;
                        const double inv_r2 = 1.0 / r2;
                        const double dr[3] = { dx, dy, dz };
                        for (int a = 0; a < 3; a++) {
                            for (int b = 0; b < 3; b++) {
                                const double qab = dr[a] * dr[b] * inv_r2 - ((a == b) ? (1.0 / 3.0) : 0.0);
                                acc[3 * a + b] += coeff * qab;
                            }
                        }
                    }
                }
            }
        }
        for (int k = 0; k < 9; k++)
            v_ion[9 * i + k] += acc[k];
    }
}

/* Reciprocal-space Ewald ionic EFG contribution for all atoms. */
static void gipaw_efg_recip(const double b_lat[9], double vol, int natm,
    const double *xyz, const double *z_ion, double alpha, double g_cut, double eps, double *v_ion) {
    int nmax[3];
    gipaw_shell_bounds(b_lat, g_cut, eps, nmax);
    const double g_cut2 = g_cut * g_cut;
    const double inv_4a2 = 1.0 / (4.0 * alpha * alpha);
    const double pref = -_GIPAW_FOUR_PI / vol;

    for (int m0 = -nmax[0]; m0 <= nmax[0]; m0++) {
        for (int m1 = -nmax[1]; m1 <= nmax[1]; m1++) {
            for (int m2 = -nmax[2]; m2 <= nmax[2]; m2++) {
                if (m0 == 0 && m1 == 0 && m2 == 0)
                    continue;
                double gv[3];
                for (int c = 0; c < 3; c++)
                    gv[c] = m0 * b_lat[c] + m1 * b_lat[3 + c] + m2 * b_lat[6 + c];
                const double g2 = dot3(gv, gv);
                if (g2 < eps || g2 > g_cut2)
                    continue;
                const double fac = pref * exp(-g2 * inv_4a2) / g2;
                double s_re = 0.0, s_im = 0.0;
                for (int j = 0; j < natm; j++) {
                    const double ph = dot3(gv, xyz + 3 * j);
                    s_re += z_ion[j] * cos(ph);
                    s_im -= z_ion[j] * sin(ph);
                }
                double qg[9];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        qg[3 * a + b] = fac * (gv[a] * gv[b] - ((a == b) ? (g2 / 3.0) : 0.0));
                for (int i = 0; i < natm; i++) {
                    const double ph = dot3(gv, xyz + 3 * i);
                    const double re_val = s_re * cos(ph) - s_im * sin(ph);
                    for (int k = 0; k < 9; k++)
                        v_ion[9 * i + k] += re_val * qg[k];
                }
            }
        }
    }
}

/* Valence electronic EFG contribution from a 3D real-space density grid via gdft_fft3d. */
static int gipaw_efg_val(const double b_lat[9], int natm, const double *xyz,
    const int nfft[3], const double *rho_val, double eps, int nth, double *v_val) {
    const int64_t nx = nfft[0], ny = nfft[1], nz = nfft[2];
    if (nx < 1 || ny < 1 || nz < 1)
        return -1;
    const int64_t ngrid = nx * ny * nz;
    const gdft_mark mk = gdft_arena_mark();
    double *re = gdft_take((size_t)ngrid * sizeof(double));
    double *im = gdft_take_zeros((size_t)ngrid * sizeof(double));
    if (!re || !im) {
        gdft_arena_free(mk);
        return -1;
    }
    memcpy(re, rho_val, (size_t)ngrid * sizeof(double));
    if (gdft_fft3d(nx, ny, nz, re, im, -1, 1, nth) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    for (int64_t ix = 0; ix < nx; ix++) {
        const int64_t gx = (ix <= nx / 2) ? ix : (ix - nx);
        for (int64_t iy = 0; iy < ny; iy++) {
            const int64_t gy = (iy <= ny / 2) ? iy : (iy - ny);
            for (int64_t iz = 0; iz < nz; iz++) {
                const int64_t gz = (iz <= nz / 2) ? iz : (iz - nz);
                if (gx == 0 && gy == 0 && gz == 0)
                    continue;
                const int64_t idx = (ix * ny + iy) * nz + iz;
                const double nr = re[idx], ni = im[idx];
                if (nr * nr + ni * ni < eps * eps)
                    continue;
                double gv[3];
                for (int c = 0; c < 3; c++)
                    gv[c] = (double)gx * b_lat[c] + (double)gy * b_lat[3 + c] + (double)gz * b_lat[6 + c];
                const double g2 = dot3(gv, gv);
                if (g2 < eps)
                    continue;
                const double fac = _GIPAW_FOUR_PI / g2;
                double qg[9];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        qg[3 * a + b] = fac * (gv[a] * gv[b] - ((a == b) ? (g2 / 3.0) : 0.0));
                for (int i = 0; i < natm; i++) {
                    const double ph = dot3(gv, xyz + 3 * i);
                    const double re_val = nr * cos(ph) - ni * sin(ph);
                    for (int k = 0; k < 9; k++)
                        v_val[9 * i + k] += re_val * qg[k];
                }
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_gipaw_efg(const gdft_gipaw_cfg *cfg, const double a_lat[9], int natm,
    const double *xyz, const double *z_ion, const double *q_nuc_au,
    const int nfft[3], const double *rho_val, const double *v_paw,
    gdft_gipaw_efg_atom *out) {
    GDFT_SPAN_STAGE(_sp, "gipaw", "efg");
    if (!a_lat || natm < 1 || !xyz || !z_ion || !out)
        return -1;
    gdft_gipaw_cfg lc;
    if (cfg)
        lc = *cfg;
    else
        gdft_gipaw_cfg_init(&lc);
    if (lc.ewald_alpha <= 0.0 || lc.ewald_rmax <= 0.0 || lc.ewald_gmax <= 0.0)
        return -1;

    double b_lat[9];
    const double vol = gipaw_recip_lat(a_lat, lc.eps, b_lat);
    if (vol < lc.eps)
        return -1;

    const int nth = (lc.nthreads > 0) ? lc.nthreads : 1;
    const gdft_mark mk = gdft_arena_mark();
    double *v_ion = gdft_take_zeros((size_t)(9 * natm) * sizeof(double));
    double *v_val = gdft_take_zeros((size_t)(9 * natm) * sizeof(double));
    if (!v_ion || !v_val) {
        gdft_arena_free(mk);
        return -1;
    }

    const double r_cut = lc.ewald_rmax / lc.ewald_alpha;
    const double g_cut = 2.0 * lc.ewald_alpha * lc.ewald_gmax;
    gipaw_efg_real(a_lat, natm, xyz, z_ion, lc.ewald_alpha, r_cut, lc.eps, nth, v_ion);
    gipaw_efg_recip(b_lat, vol, natm, xyz, z_ion, lc.ewald_alpha, g_cut, lc.eps, v_ion);

    if (rho_val) {
        if (!nfft || gipaw_efg_val(b_lat, natm, xyz, nfft, rho_val, lc.eps, nth, v_val) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
    }

    for (int i = 0; i < natm; i++) {
        memset(&out[i], 0, sizeof(gdft_gipaw_efg_atom));
        memcpy(out[i].tensor_ion, v_ion + 9 * i, 9 * sizeof(double));
        gipaw_sym_traceless(out[i].tensor_ion);
        memcpy(out[i].tensor_val, v_val + 9 * i, 9 * sizeof(double));
        gipaw_sym_traceless(out[i].tensor_val);
        if (v_paw) {
            memcpy(out[i].tensor_paw, v_paw + 9 * i, 9 * sizeof(double));
            gipaw_sym_traceless(out[i].tensor_paw);
        }
        for (int k = 0; k < 9; k++)
            out[i].tensor[k] = out[i].tensor_ion[k] + out[i].tensor_val[k] + out[i].tensor_paw[k];
        gipaw_sym_traceless(out[i].tensor);
        out[i].trace = out[i].tensor[0] + out[i].tensor[4] + out[i].tensor[8];

        double w[3], ev[9];
        if (gdft_eigh_cols(NULL, 3, out[i].tensor, w, ev) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        int ord[3] = { 0, 1, 2 };
        for (int a = 0; a < 2; a++) {
            for (int b = a + 1; b < 3; b++) {
                if (fabs(w[ord[b]]) < fabs(w[ord[a]])) {
                    const int tmp = ord[a];
                    ord[a] = ord[b];
                    ord[b] = tmp;
                }
            }
        }
        for (int k = 0; k < 3; k++) {
            out[i].eigvals[k] = w[ord[k]];
            for (int r = 0; r < 3; r++)
                out[i].eigvecs[3 * r + k] = ev[3 * r + ord[k]];
        }
        out[i].v_zz = out[i].eigvals[2];
        if (fabs(out[i].v_zz) > lc.zero_tol) {
            double eta = (out[i].eigvals[0] - out[i].eigvals[1]) / out[i].v_zz;
            if (eta < 0.0)
                eta = 0.0;
            if (eta > 1.0)
                eta = 1.0;
            out[i].eta_q = eta;
        } else {
            out[i].eta_q = 0.0;
        }
        out[i].cq_au = q_nuc_au ? (q_nuc_au[i] * out[i].v_zz) : 0.0;
    }

    gdft_arena_free(mk);
    return 0;
}

/* Free-atom nonrelativistic Lamb diamagnetic shielding in ppm (Z = 1..86). */
static double gipaw_lamb_ppm(int z) {
    static const double tbl[37] = {
        0.0,
        17.75, 59.93, 101.45, 149.26, 201.99, 260.74, 325.47, 395.11, 470.71, 552.27,
        628.86, 708.60, 789.88, 874.09, 961.14, 1050.47, 1142.64, 1237.65, 1329.36, 1422.87,
        1521.40, 1622.63, 1726.58, 1833.42, 1942.06, 2053.55, 2167.85, 2284.99, 2404.88, 2527.64,
        2638.62, 2751.40, 2866.04, 2982.55, 3100.96, 3221.30
    };
    if (z <= 0)
        return 0.0;
    if (z <= 36)
        return tbl[z];
    return 17.75 * pow((double)z, 1.43);
}

/* Extract Haeberlen and Herzfeld-Berger NMR shielding invariants from a 3x3 tensor in ppm. */
static int gipaw_nmr_invariants(const double sigma[9], double zero_tol, gdft_gipaw_nmr_atom *out) {
    double sym[9];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            sym[3 * a + b] = 0.5 * (sigma[3 * a + b] + sigma[3 * b + a]);
    double w[3];
    if (gdft_eigh_cols(NULL, 3, sym, w, NULL) != 0)
        return -1;
    out->eigvals_hb[0] = w[0];
    out->eigvals_hb[1] = w[1];
    out->eigvals_hb[2] = w[2];
    const double iso = (w[0] + w[1] + w[2]) / 3.0;
    out->sigma_iso = iso;
    const double span = w[2] - w[0];
    out->span = (span > 0.0) ? span : 0.0;
    if (out->span > zero_tol) {
        double skew = 3.0 * (w[1] - iso) / out->span;
        if (skew < -1.0)
            skew = -1.0;
        if (skew > 1.0)
            skew = 1.0;
        out->skew = skew;
    } else {
        out->skew = 0.0;
    }

    int ord[3] = { 0, 1, 2 };
    for (int a = 0; a < 2; a++) {
        for (int b = a + 1; b < 3; b++) {
            if (fabs(w[ord[b]] - iso) > fabs(w[ord[a]] - iso)) {
                const int tmp = ord[a];
                ord[a] = ord[b];
                ord[b] = tmp;
            }
        }
    }
    const double szz = w[ord[0]];
    const double sxx = w[ord[1]];
    const double syy = w[ord[2]];
    const double red = szz - iso;
    out->delta_sigma = szz - 0.5 * (sxx + syy);
    if (fabs(red) > zero_tol) {
        double eta = (syy - sxx) / red;
        if (eta < 0.0)
            eta = 0.0;
        if (eta > 1.0)
            eta = 1.0;
        out->eta = eta;
    } else {
        out->eta = 0.0;
    }
    return 0;
}

int gdft_gipaw_nmr(const gdft_gipaw_cfg *cfg, const double a_lat[9], int natm,
    const int *z, int nk, int nb, const double *kpts_wgt,
    const double *eigvals, const double *occ,
    const double *v_mat_z, const double *h_pso_z,
    const double *sigma_dia_in, const double *sigma_aug_dia,
    const double *sigma_aug_para, const double chi0_macro[9],
    gdft_gipaw_nmr_atom *out, double chi0_out[9]) {
    GDFT_SPAN_STAGE(_sp, "gipaw", "nmr");
    if (!a_lat || natm < 1 || !z || nk < 1 || nb < 1 || !kpts_wgt || !eigvals
        || !occ || !v_mat_z || !h_pso_z || !out)
        return -1;
    gdft_gipaw_cfg lc;
    if (cfg)
        lc = *cfg;
    else
        gdft_gipaw_cfg_init(&lc);

    double b_lat[9];
    const double vol = gipaw_recip_lat(a_lat, lc.eps, b_lat);
    if (vol < lc.eps)
        return -1;

    const double a2 = _GIPAW_ALPHA_FS * _GIPAW_ALPHA_FS;
    const size_t nb2 = (size_t)nb * (size_t)nb;
    double chi0[9] = { 0 };
    if (chi0_macro) {
        memcpy(chi0, chi0_macro, 9 * sizeof(double));
    } else {
        const double pref = -a2 / (6.0 * vol);
        for (int ik = 0; ik < nk; ik++) {
            const double wk = kpts_wgt[ik];
            const double *ek = eigvals + (size_t)ik * (size_t)nb;
            const double *fk = occ + (size_t)ik * (size_t)nb;
            const double *vk = v_mat_z + (size_t)ik * 3 * 2 * nb2;
            for (int n = 0; n < nb; n++) {
                for (int m = 0; m < nb; m++) {
                    const double df = fk[n] - fk[m];
                    const double de = ek[m] - ek[n];
                    if (fabs(df) < lc.eps || fabs(de) < lc.deg_tol)
                        continue;
                    const double wgt = pref * wk * df / (de * de);
                    for (int a = 0; a < 3; a++) {
                        const double *va = vk + (size_t)a * 2 * nb2;
                        const size_t p_nm = (size_t)n * (size_t)nb + (size_t)m;
                        const double ar = va[2 * p_nm], ai = va[2 * p_nm + 1];
                        for (int b = 0; b < 3; b++) {
                            const double *vb = vk + (size_t)b * 2 * nb2;
                            const size_t p_mn = (size_t)m * (size_t)nb + (size_t)n;
                            const double br = vb[2 * p_mn], bi = vb[2 * p_mn + 1];
                            chi0[3 * a + b] += wgt * (ar * br - ai * bi);
                        }
                    }
                }
            }
        }
    }
    if (chi0_out)
        memcpy(chi0_out, chi0, 9 * sizeof(double));

    double sig_macro[9];
    for (int k = 0; k < 9; k++)
        sig_macro[k] = -(8.0 * _GIPAW_PI / 3.0) * chi0[k] * _GIPAW_PPM;

    const int nth = (lc.nthreads > 0) ? lc.nthreads : 1;
    (void)nth;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int at = 0; at < natm; at++) {
        memset(&out[at], 0, sizeof(gdft_gipaw_nmr_atom));
        if (sigma_dia_in) {
            memcpy(out[at].sigma_dia, sigma_dia_in + 9 * at, 9 * sizeof(double));
        } else {
            const double lamb = gipaw_lamb_ppm(z[at]);
            out[at].sigma_dia[0] = lamb;
            out[at].sigma_dia[4] = lamb;
            out[at].sigma_dia[8] = lamb;
        }
        if (sigma_aug_dia) {
            for (int k = 0; k < 9; k++)
                out[at].sigma_dia[k] += sigma_aug_dia[9 * at + k];
        }

        double spara[9] = { 0 };
        const double *h_at = h_pso_z + (size_t)at * (size_t)nk * 3 * 2 * nb2;
        for (int ik = 0; ik < nk; ik++) {
            const double wk = kpts_wgt[ik];
            const double *ek = eigvals + (size_t)ik * (size_t)nb;
            const double *fk = occ + (size_t)ik * (size_t)nb;
            const double *vk = v_mat_z + (size_t)ik * 3 * 2 * nb2;
            const double *hk = h_at + (size_t)ik * 3 * 2 * nb2;
            for (int n = 0; n < nb; n++) {
                for (int m = 0; m < nb; m++) {
                    const double df = fk[n] - fk[m];
                    const double de = ek[n] - ek[m];
                    if (fabs(df) < lc.eps || fabs(de) < lc.deg_tol)
                        continue;
                    const double wgt = a2 * _GIPAW_PPM * wk * (df / de);
                    const size_t p_nm = (size_t)n * (size_t)nb + (size_t)m;
                    const size_t p_mn = (size_t)m * (size_t)nb + (size_t)n;
                    for (int a = 0; a < 3; a++) {
                        const double *ha = hk + (size_t)a * 2 * nb2;
                        const double hr = ha[2 * p_nm], hi = ha[2 * p_nm + 1];
                        for (int b = 0; b < 3; b++) {
                            const double *vb = vk + (size_t)b * 2 * nb2;
                            const double vr = vb[2 * p_mn], vi = vb[2 * p_mn + 1];
                            spara[3 * a + b] += wgt * (hr * vr - hi * vi);
                        }
                    }
                }
            }
        }
        if (sigma_aug_para) {
            for (int k = 0; k < 9; k++)
                spara[k] += sigma_aug_para[9 * at + k];
        }
        memcpy(out[at].sigma_para, spara, 9 * sizeof(double));
        memcpy(out[at].sigma_macro, sig_macro, 9 * sizeof(double));
        for (int k = 0; k < 9; k++)
            out[at].sigma[k] = out[at].sigma_dia[k] + out[at].sigma_para[k] + out[at].sigma_macro[k];
    }

    for (int at = 0; at < natm; at++) {
        if (gipaw_nmr_invariants(out[at].sigma, lc.zero_tol, &out[at]) != 0)
            return -1;
    }
    return 0;
}

/* Construct 3x3 lattice from a 1D/2D/3D periodic gdft_job. */
static void gipaw_job_lat(const gdft_job *job, double a_lat[9]) {
    memset(a_lat, 0, 9 * sizeof(double));
    for (int d = 0; d < job->n_tv && d < 3; d++)
        for (int c = 0; c < 3; c++)
            a_lat[3 * d + c] = job->tv[3 * d + c];
    if (job->n_tv == 1) {
        const double nrm = sqrt(dot3(a_lat, a_lat));
        const double u[3] = { a_lat[0] / nrm, a_lat[1] / nrm, a_lat[2] / nrm };
        const double ref[3] = { fabs(u[0]) < 0.9 ? 1.0 : 0.0, fabs(u[0]) < 0.9 ? 0.0 : 1.0, 0.0 };
        double v1[3], v2[3];
        cross3(u, ref, v1);
        const double s1 = 10.0 / sqrt(dot3(v1, v1));
        for (int c = 0; c < 3; c++)
            a_lat[3 + c] = s1 * v1[c];
        cross3(u, a_lat + 3, v2);
        for (int c = 0; c < 3; c++)
            a_lat[6 + c] = v2[c];
    } else if (job->n_tv == 2) {
        double v2[3];
        cross3(a_lat, a_lat + 3, v2);
        const double s2 = 10.0 / sqrt(dot3(v2, v2));
        for (int c = 0; c < 3; c++)
            a_lat[6 + c] = s2 * v2[c];
    }
}

/* Inversion-symmetric minimum-image displacement dr = mic(pos - ref) under lattice a_lat / b_lat.
 * Half-lattice zone-boundary coordinates (|frac| = 0.5) have equal +0.5 and -0.5 images and average to 0. */
static void gipaw_mic(const double a_lat[9], const double b_lat[9],
    const double pos[3], const double ref[3], double mic_tol, double dr[3]) {
    const double d[3] = { pos[0] - ref[0], pos[1] - ref[1], pos[2] - ref[2] };
    double frac[3];
    for (int k = 0; k < 3; k++) {
        double f = dot3(b_lat + 3 * k, d) / _GIPAW_TWO_PI;
        f -= round(f);
        if (fabs(fabs(f) - 0.5) < mic_tol)
            f = 0.0;
        frac[k] = f;
    }
    for (int c = 0; c < 3; c++)
        dr[c] = frac[0] * a_lat[c] + frac[1] * a_lat[3 + c] + frac[2] * a_lat[6 + c];
}

/* Complex matrix multiply C = opA(A) * opB(B) for n x n interleaved arrays via BLAS dgemm.
 * op_a/op_b: 0 = none, 1 = conjugate transpose. */
static int gipaw_zgemm(const gdft_blas *bl, int n, int op_a, int op_b,
    const double *a, const double *b, double *c) {
    if (!bl || !bl->dgemm)
        return -1;
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark mk = gdft_arena_mark();
    double *ar = gdft_take(nn * sizeof(double));
    double *ai = gdft_take(nn * sizeof(double));
    double *br = gdft_take(nn * sizeof(double));
    double *bi = gdft_take(nn * sizeof(double));
    double *cr = gdft_take(nn * sizeof(double));
    double *ci = gdft_take(nn * sizeof(double));
    if (!ar || !ai || !br || !bi || !cr || !ci) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            const size_t dst = (size_t)i * (size_t)n + (size_t)j;
            const size_t ia = op_a ? ((size_t)j * (size_t)n + (size_t)i) : dst;
            const size_t ib = op_b ? ((size_t)j * (size_t)n + (size_t)i) : dst;
            ar[dst] = a[2 * ia];
            ai[dst] = op_a ? -a[2 * ia + 1] : a[2 * ia + 1];
            br[dst] = b[2 * ib];
            bi[dst] = op_b ? -b[2 * ib + 1] : b[2 * ib + 1];
        }
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, ar, n, br, n, 0.0, cr, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, ai, n, bi, n, 1.0, cr, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, ar, n, bi, n, 0.0, ci, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, ai, n, br, n, 1.0, ci, n);
    for (size_t p = 0; p < nn; p++) {
        c[2 * p] = cr[p];
        c[2 * p + 1] = ci[p];
    }
    gdft_arena_free(mk);
    return 0;
}

/* Solve complex generalized eigenproblem F C = S C diag(e) via Lowdin S^{-1/2} and gdft_zheev_z. */
static int gipaw_zgeev(const gdft_blas *bl, int n, const double *F_z, const double *S_z,
    double zero_tol, double *eig, double *C_z) {
    if (!bl || !bl->dgemm)
        return -1;
    const size_t nn = (size_t)n * (size_t)n;
    const gdft_mark mk = gdft_arena_mark();
    double *sw = gdft_take((size_t)n * sizeof(double));
    double *su = gdft_take(2 * nn * sizeof(double));
    double *us = gdft_take(2 * nn * sizeof(double));
    double *X = gdft_take(2 * nn * sizeof(double));
    double *T = gdft_take(2 * nn * sizeof(double));
    double *Fp = gdft_take(2 * nn * sizeof(double));
    double *Cp = gdft_take(2 * nn * sizeof(double));
    if (!sw || !su || !us || !X || !T || !Fp || !Cp) {
        gdft_arena_free(mk);
        return -1;
    }
    if (gdft_zheev_z(bl, n, S_z, sw, su, 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            const size_t p = (size_t)i * (size_t)n + (size_t)k;
            const double invs = (sw[k] >= zero_tol) ? (1.0 / sqrt(sw[k])) : 0.0;
            us[2 * p] = su[2 * p] * invs;
            us[2 * p + 1] = su[2 * p + 1] * invs;
        }
    }
    if (gipaw_zgemm(bl, n, 0, 1, us, su, X) != 0
        || gipaw_zgemm(bl, n, 0, 0, F_z, X, T) != 0
        || gipaw_zgemm(bl, n, 1, 0, X, T, Fp) != 0
        || gdft_zheev_z(bl, n, Fp, eig, Cp, 1) != 0
        || gipaw_zgemm(bl, n, 0, 0, X, Cp, C_z) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    gdft_arena_free(mk);
    return 0;
}

/* Transform AO complex operator A_z into eigenbasis M_z = C^H * A_z * C via BLAS-3. */
static int gipaw_ao_mo(const gdft_blas *bl, int n, const double *C_z, const double *A_z,
    double *work, double *M_z) {
    if (gipaw_zgemm(bl, n, 0, 0, A_z, C_z, work) != 0)
        return -1;
    return gipaw_zgemm(bl, n, 1, 0, C_z, work, M_z);
}

/* Build supercell real-space S(R) and F(R) matrices for a periodic gdft_job. */
static int gipaw_pbc_mats(const gdft_job *job, int nr, const double *rvecs,
    const int *neg_m, int nth, int *n_out, int *nocc_out,
    double **S_R_out, double **F_R_out, double **ao_ctr_out) {
    const int natm = job->natm;
    const gdft_mark tmk = gdft_arena_mark();
    int *z_sup = gdft_take((size_t)(nr * natm) * sizeof(int));
    double *xyz_sup = gdft_take((size_t)(3 * nr * natm) * sizeof(double));
    if (!z_sup || !xyz_sup) {
        gdft_arena_free(tmk);
        return -1;
    }
    for (int m = 0; m < nr; m++) {
        for (int a = 0; a < natm; a++) {
            z_sup[m * natm + a] = job->z[a];
            for (int c = 0; c < 3; c++)
                xyz_sup[3 * (m * natm + a) + c] = job->xyz[3 * a + c] + rvecs[3 * m + c];
        }
    }
    gdft_job j_sup = *job;
    j_sup.natm = nr * natm;
    j_sup.z = z_sup;
    j_sup.xyz = xyz_sup;
    j_sup.charge = nr * job->charge;
    j_sup.smult = 1;
    j_sup.n_tv = 0;
    j_sup.nthreads = nth;

    gdft_mol msup;
    memset(&msup, 0, sizeof(msup));
    if (gdft_mol_init(&msup, &j_sup) != 0) {
        gdft_arena_free(tmk);
        return -2;
    }
    const int n = (int)(msup.nao / nr);
    const int nsup = (int)msup.nao;
    const int nocc = (int)(msup.nocc / nr);
    *n_out = n;
    *nocc_out = nocc;

    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int is_dft = (j_sup.func && j_sup.func->is_dft);
    if (is_dft)
        gdft_grid_init_job(&grid, &msup, &j_sup, j_sup.func->level > 0, nth);

    gdft_wfn wfn;
    memset(&wfn, 0, sizeof(wfn));
    gdft_res sres;
    memset(&sres, 0, sizeof(sres));
    double mark_t = now_sec();
    const int scf_rc = gdft_scf_run(&wfn, &j_sup, &msup, is_dft ? &grid : NULL, NULL, 0, &sres, &mark_t);
    if (scf_rc != 0 || !wfn.C || !wfn.eps) {
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(tmk);
        return -3;
    }

    const size_t ns2 = (size_t)nsup * (size_t)nsup;
    const size_t nn = (size_t)n * (size_t)n;
    double *S_R = gdft_take_zeros((size_t)nr * nn * sizeof(double));
    double *F_R = gdft_take_zeros((size_t)nr * nn * sizeof(double));
    double *ao_ctr = gdft_take((size_t)(3 * n) * sizeof(double));
    const gdft_mark smk = gdft_arena_mark();
    double *S_sup = gdft_take_zeros(ns2 * sizeof(double));
    double *F_sup = gdft_take_zeros(ns2 * sizeof(double));
    double *SC = gdft_take((size_t)nsup * (size_t)wfn.nmo * sizeof(double));
    if (!S_R || !F_R || !ao_ctr || !S_sup || !F_sup || !SC) {
        gdft_arena_free(smk);
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(tmk);
        return -1;
    }

    const int64_t sh[2] = { 0, msup.nbas };
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    gdft_int_mat(ci->ovlp, 0, gdft_query_work(ci->ovlp, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        S_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
    const int64_t nmo = wfn.nmo;
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsup, nmo, nsup, 1.0, S_sup, nsup, wfn.C, nmo, 0.0, SC, nmo);
    for (int64_t i = 0; i < nsup; i++) {
        for (int64_t j = 0; j < nsup; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < nmo; k++)
                s += SC[i * nmo + k] * wfn.eps[k] * SC[j * nmo + k];
            F_sup[i * nsup + j] = s;
        }
    }

    for (int i = 0; i < n; i++) {
        const int64_t a_idx = msup.sh_atm[msup.ao_sh[i]];
        for (int c = 0; c < 3; c++)
            ao_ctr[3 * i + c] = job->xyz[3 * a_idx + c];
    }
    for (int m = 0; m < nr; m++) {
        const int nm = neg_m[m];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                const size_t p = (size_t)m * nn + (size_t)i * (size_t)n + (size_t)j;
                const double s0 = S_sup[(size_t)i * (size_t)nsup + (size_t)(m * n + j)];
                const double s1 = S_sup[(size_t)j * (size_t)nsup + (size_t)(nm * n + i)];
                S_R[p] = 0.5 * (s0 + s1);
                const double f0 = F_sup[(size_t)i * (size_t)nsup + (size_t)(m * n + j)];
                const double f1 = F_sup[(size_t)j * (size_t)nsup + (size_t)(nm * n + i)];
                F_R[p] = 0.5 * (f0 + f1);
            }
        }
    }

    gdft_arena_free(smk);
    gdft_wfn_free(&wfn, &j_sup);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&msup);
    *S_R_out = S_R;
    *F_R_out = F_R;
    *ao_ctr_out = ao_ctr;
    return 0;
}

int gdft_gipaw_nmr_pbc(const gdft_job *job, const gdft_gipaw_cfg *cfg,
    const int nk[3], gdft_gipaw_nmr_atom *out, double chi0_out[9]) {
    GDFT_SPAN_STAGE(_sp, "gipaw", "nmr_pbc");
    if (!job || job->n_tv < 1 || job->n_tv > 3 || !job->bl || !job->ci || !job->ci->ovlp
        || job->unres || job->rohf || job->smult > 1
        || !nk || nk[0] < 1 || nk[1] < 1 || nk[2] < 1 || !out)
        return -1;
    gdft_gipaw_cfg lc;
    if (cfg)
        lc = *cfg;
    else
        gdft_gipaw_cfg_init(&lc);

    const int nth = (lc.nthreads > 0) ? lc.nthreads : ((job->nthreads > 0) ? job->nthreads : 1);
    const int natm = job->natm;
    const gdft_mark mk = gdft_arena_mark();

    double rvecs[27 * 3] = { 0 };
    int neg_m[27] = { 0 };
    int nr = 1;
    const int rx = (job->n_tv >= 1) ? 1 : 0;
    const int ry = (job->n_tv >= 2) ? 1 : 0;
    const int rz = (job->n_tv >= 3) ? 1 : 0;
    int idx_r = 0;
    int r_int[27][3];
    for (int i0 = -rx; i0 <= rx; i0++) {
        for (int i1 = -ry; i1 <= ry; i1++) {
            for (int i2 = -rz; i2 <= rz; i2++) {
                r_int[idx_r][0] = i0;
                r_int[idx_r][1] = i1;
                r_int[idx_r][2] = i2;
                for (int c = 0; c < 3; c++) {
                    double v = 0.0;
                    if (job->n_tv >= 1)
                        v += i0 * job->tv[c];
                    if (job->n_tv >= 2)
                        v += i1 * job->tv[3 + c];
                    if (job->n_tv >= 3)
                        v += i2 * job->tv[6 + c];
                    rvecs[3 * idx_r + c] = v;
                }
                idx_r++;
            }
        }
    }
    nr = idx_r;
    for (int m = 0; m < nr; m++) {
        for (int q = 0; q < nr; q++) {
            if (r_int[q][0] == -r_int[m][0] && r_int[q][1] == -r_int[m][1] && r_int[q][2] == -r_int[m][2]) {
                neg_m[m] = q;
                break;
            }
        }
    }

    int n = 0, nocc = 0;
    double *S_R = NULL, *F_R = NULL, *ao_ctr = NULL;
    if (gipaw_pbc_mats(job, nr, rvecs, neg_m, nth, &n, &nocc, &S_R, &F_R, &ao_ctr) != 0) {
        gdft_arena_free(mk);
        return -1;
    }

    double a_lat[9], b_lat[9];
    gipaw_job_lat(job, a_lat);
    const double vol = gipaw_recip_lat(a_lat, lc.eps, b_lat);
    if (vol < lc.eps) {
        gdft_arena_free(mk);
        return -1;
    }

    const int nk_tot = nk[0] * nk[1] * nk[2];
    const size_t nn = (size_t)n * (size_t)n;
    double *ek = gdft_take((size_t)n * sizeof(double));
    double *fk = gdft_take_zeros((size_t)n * sizeof(double));
    double *Fk = gdft_take(2 * nn * sizeof(double));
    double *Sk = gdft_take(2 * nn * sizeof(double));
    double *Ck = gdft_take(2 * nn * sizeof(double));
    double *Vk_ao = gdft_take(3 * 2 * nn * sizeof(double));
    double *Vk_mo = gdft_take(3 * 2 * nn * sizeof(double));
    double *Wk_mo = gdft_take(3 * 2 * nn * sizeof(double));
    double *Hk_ao = gdft_take(2 * nn * sizeof(double));
    double *Hk_mo = gdft_take(2 * nn * sizeof(double));
    double *work = gdft_take(2 * nn * sizeof(double));
    double *w_at = gdft_take((size_t)(3 * natm * n) * sizeof(double));
    double *spara_all = gdft_take_zeros((size_t)(9 * natm) * sizeof(double));
    if (!ek || !fk || !Fk || !Sk || !Ck || !Vk_ao || !Vk_mo || !Wk_mo
        || !Hk_ao || !Hk_mo || !work || !w_at || !spara_all) {
        gdft_arena_free(mk);
        return -1;
    }

    /* Precompute translation-invariant atom-centered dipole weight w_at[at, mu, beta]. */
    for (int at = 0; at < natm; at++) {
        const double r_core2 = 0.25;
        for (int mu = 0; mu < n; mu++) {
            double dr[3];
            gipaw_mic(a_lat, b_lat, ao_ctr + 3 * mu, job->xyz + 3 * at, lc.mic_tol, dr);
            const double d2 = dot3(dr, dr) + r_core2;
            const double inv_d3 = 1.0 / (d2 * sqrt(d2));
            for (int c = 0; c < 3; c++)
                w_at[3 * (at * n + mu) + c] = dr[c] * inv_d3;
        }
    }

    for (int b = 0; b < nocc && b < n; b++)
        fk[b] = 2.0;

    const double wk = 1.0 / (double)nk_tot;
    const double a2 = _GIPAW_ALPHA_FS * _GIPAW_ALPHA_FS;
    const double chi_pref = -a2 / (6.0 * vol);
    double chi0[9] = { 0 };
    static const int eps_b[3] = { 1, 2, 0 };
    static const int eps_g[3] = { 2, 0, 1 };

    for (int i0 = 0; i0 < nk[0]; i0++) {
        for (int i1 = 0; i1 < nk[1]; i1++) {
            for (int i2 = 0; i2 < nk[2]; i2++) {
                double kc[3] = { 0.0, 0.0, 0.0 };
                const double f[3] = { (double)i0 / nk[0], (double)i1 / nk[1], (double)i2 / nk[2] };
                for (int d = 0; d < 3; d++)
                    for (int c = 0; c < 3; c++)
                        kc[c] += f[d] * b_lat[3 * d + c];
                memset(Fk, 0, 2 * nn * sizeof(double));
                memset(Sk, 0, 2 * nn * sizeof(double));
                memset(Vk_ao, 0, 3 * 2 * nn * sizeof(double));
                for (int m = 0; m < nr; m++) {
                    const double ph = dot3(kc, rvecs + 3 * m);
                    const double cp = cos(ph), sp = sin(ph);
                    const double *fm = F_R + (size_t)m * nn;
                    const double *sm = S_R + (size_t)m * nn;
                    for (int i = 0; i < n; i++) {
                        for (int j = 0; j < n; j++) {
                            const size_t p = (size_t)i * (size_t)n + (size_t)j;
                            Fk[2 * p] += fm[p] * cp;
                            Fk[2 * p + 1] += fm[p] * sp;
                            Sk[2 * p] += sm[p] * cp;
                            Sk[2 * p + 1] += sm[p] * sp;
                            for (int a = 0; a < 3; a++) {
                                const double disp = rvecs[3 * m + a] + ao_ctr[3 * j + a] - ao_ctr[3 * i + a];
                                double *va = Vk_ao + (size_t)a * 2 * nn;
                                /* i * disp * exp(i k.R) * F(R) */
                                va[2 * p] += -disp * fm[p] * sp;
                                va[2 * p + 1] += disp * fm[p] * cp;
                            }
                        }
                    }
                }
                if (gipaw_zgeev(job->bl, n, Fk, Sk, lc.zero_tol, ek, Ck) != 0) {
                    gdft_arena_free(mk);
                    return -1;
                }
                for (int a = 0; a < 3; a++) {
                    if (gipaw_ao_mo(job->bl, n, Ck, Vk_ao + (size_t)a * 2 * nn, work,
                            Vk_mo + (size_t)a * 2 * nn) != 0) {
                        gdft_arena_free(mk);
                        return -1;
                    }
                }
                memset(Wk_mo, 0, 3 * 2 * nn * sizeof(double));
                for (int ib = 0; ib < n; ib++) {
                    for (int jb = 0; jb < n; jb++) {
                        const double df = fk[ib] - fk[jb];
                        const double de_chi = ek[jb] - ek[ib];
                        if (fabs(df) < lc.eps || fabs(de_chi) < lc.deg_tol)
                            continue;
                        const size_t p_nm = (size_t)ib * (size_t)n + (size_t)jb;
                        const size_t p_mn = (size_t)jb * (size_t)n + (size_t)ib;
                        const double w_chi = chi_pref * wk * df / (de_chi * de_chi);
                        const double w_para = a2 * _GIPAW_PPM * wk * (df / (ek[ib] - ek[jb]));
                        for (int a = 0; a < 3; a++) {
                            const double *va = Vk_mo + (size_t)a * 2 * nn;
                            const double ar = va[2 * p_nm], ai = va[2 * p_nm + 1];
                            for (int b = 0; b < 3; b++) {
                                const double *vb = Vk_mo + (size_t)b * 2 * nn;
                                const double br = vb[2 * p_mn], bi = vb[2 * p_mn + 1];
                                chi0[3 * a + b] += w_chi * (ar * br - ai * bi);
                            }
                        }
                        for (int b = 0; b < 3; b++) {
                            const double *vb = Vk_mo + (size_t)b * 2 * nn;
                            double *wb = Wk_mo + (size_t)b * 2 * nn;
                            wb[2 * p_nm] = w_para * vb[2 * p_mn];
                            wb[2 * p_nm + 1] = w_para * vb[2 * p_mn + 1];
                        }
                    }
                }
                for (int at = 0; at < natm; at++) {
                    double *spara = spara_all + (size_t)at * 9;
                    for (int a = 0; a < 3; a++) {
                        const int b = eps_b[a], g = eps_g[a];
                        const double *vb = Vk_ao + (size_t)b * 2 * nn;
                        const double *vg = Vk_ao + (size_t)g * 2 * nn;
                        for (int i = 0; i < n; i++) {
                            const double wbi = w_at[3 * (at * n + i) + b];
                            const double wgi = w_at[3 * (at * n + i) + g];
                            for (int j = 0; j < n; j++) {
                                const double wbj = w_at[3 * (at * n + j) + b];
                                const double wgj = w_at[3 * (at * n + j) + g];
                                const size_t p = (size_t)i * (size_t)n + (size_t)j;
                                const double wb_avg = 0.5 * (wbi + wbj);
                                const double wg_avg = 0.5 * (wgi + wgj);
                                Hk_ao[2 * p] = wb_avg * vg[2 * p] - wg_avg * vb[2 * p];
                                Hk_ao[2 * p + 1] = wb_avg * vg[2 * p + 1] - wg_avg * vb[2 * p + 1];
                            }
                        }
                        if (gipaw_ao_mo(job->bl, n, Ck, Hk_ao, work, Hk_mo) != 0) {
                            gdft_arena_free(mk);
                            return -1;
                        }
                        for (int cb = 0; cb < 3; cb++) {
                            const double *wb = Wk_mo + (size_t)cb * 2 * nn;
                            double acc = 0.0;
                            for (size_t p = 0; p < nn; p++)
                                acc += Hk_mo[2 * p] * wb[2 * p] - Hk_mo[2 * p + 1] * wb[2 * p + 1];
                            spara[3 * a + cb] += acc;
                        }
                    }
                }
            }
        }
    }

    if (chi0_out)
        memcpy(chi0_out, chi0, 9 * sizeof(double));
    double sig_macro[9];
    for (int k = 0; k < 9; k++)
        sig_macro[k] = -(8.0 * _GIPAW_PI / 3.0) * chi0[k] * _GIPAW_PPM;
    for (int at = 0; at < natm; at++) {
        memset(&out[at], 0, sizeof(gdft_gipaw_nmr_atom));
        const double lamb = gipaw_lamb_ppm(job->z[at]);
        out[at].sigma_dia[0] = lamb;
        out[at].sigma_dia[4] = lamb;
        out[at].sigma_dia[8] = lamb;
        memcpy(out[at].sigma_para, spara_all + (size_t)at * 9, 9 * sizeof(double));
        memcpy(out[at].sigma_macro, sig_macro, 9 * sizeof(double));
        for (int k = 0; k < 9; k++)
            out[at].sigma[k] = out[at].sigma_dia[k] + out[at].sigma_para[k] + out[at].sigma_macro[k];
        if (gipaw_nmr_invariants(out[at].sigma, lc.zero_tol, &out[at]) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Populate EELS peak and trapezoidal f-sum rule summary scalars. */
static void gipaw_eels_summary(double q_norm, int n_omega, const double *omega,
    const double *eps_z, const double *loss, gdft_gipaw_eels_res *summary) {
    if (!summary)
        return;
    memset(summary, 0, sizeof(gdft_gipaw_eels_res));
    summary->q_norm = q_norm;
    double best_l = -1.0, best_w = 0.0;
    for (int iw = 0; iw < n_omega; iw++) {
        if (loss[iw] > best_l) {
            best_l = loss[iw];
            best_w = omega[iw];
        }
    }
    summary->omega_peak = best_w;
    summary->loss_peak = (best_l > 0.0) ? best_l : 0.0;
    double f_loss = 0.0, f_eps = 0.0;
    for (int iw = 0; iw + 1 < n_omega; iw++) {
        const double dw = omega[iw + 1] - omega[iw];
        if (dw <= 0.0)
            continue;
        f_loss += 0.5 * dw * (omega[iw] * loss[iw] + omega[iw + 1] * loss[iw + 1]);
        f_eps += 0.5 * dw * (omega[iw] * eps_z[2 * iw + 1] + omega[iw + 1] * eps_z[2 * (iw + 1) + 1]);
    }
    summary->f_sum_loss = f_loss;
    summary->f_sum_eps = f_eps;
    summary->omega_p_eff = (f_loss > 0.0) ? sqrt((2.0 / _GIPAW_PI) * f_loss) : 0.0;
}

int gdft_gipaw_eels(const gdft_gipaw_cfg *cfg, double volume, const double q_vec[3],
    int nk, int nb, const double *kpts_wgt,
    const double *eig_k, const double *eig_kq,
    const double *occ_k, const double *occ_kq,
    const double *m_kq_z, int n_omega, const double *omega,
    double *chi0_z, double *eps_z, double *loss, gdft_gipaw_eels_res *summary) {
    GDFT_SPAN_STAGE(_sp, "gipaw", "eels");
    if (volume <= 0.0 || !q_vec || nk < 1 || nb < 1 || !kpts_wgt || !eig_k || !eig_kq
        || !occ_k || !occ_kq || !m_kq_z || n_omega < 1 || !omega
        || !chi0_z || !eps_z || !loss)
        return -1;
    gdft_gipaw_cfg lc;
    if (cfg)
        lc = *cfg;
    else
        gdft_gipaw_cfg_init(&lc);
    if (lc.eta <= 0.0)
        return -1;

    const double q2 = dot3(q_vec, q_vec);
    if (q2 < lc.eps)
        return -1;
    const double q_norm = sqrt(q2);
    const double vq = _GIPAW_FOUR_PI / q2;
    const double inv_vol = 1.0 / volume;
    const double eta = lc.eta;
    const double eta2 = eta * eta;
    const size_t nb2 = (size_t)nb * (size_t)nb;
    const int nth = (lc.nthreads > 0) ? lc.nthreads : 1;
    (void)nth;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int iw = 0; iw < n_omega; iw++) {
        const double w = omega[iw];
        double cr = 0.0, ci = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            const double wk = kpts_wgt[ik] * inv_vol;
            const double *ek = eig_k + (size_t)ik * (size_t)nb;
            const double *ekq = eig_kq + (size_t)ik * (size_t)nb;
            const double *fk = occ_k + (size_t)ik * (size_t)nb;
            const double *fkq = occ_kq + (size_t)ik * (size_t)nb;
            const double *mk = m_kq_z + (size_t)ik * 2 * nb2;
            for (int n = 0; n < nb; n++) {
                for (int m = 0; m < nb; m++) {
                    const double df = fk[n] - fkq[m];
                    if (fabs(df) < lc.eps)
                        continue;
                    const size_t p = (size_t)n * (size_t)nb + (size_t)m;
                    const double mr = mk[2 * p], mi = mk[2 * p + 1];
                    const double m2 = mr * mr + mi * mi;
                    if (m2 < lc.eps * lc.eps)
                        continue;
                    const double dw = w + (ek[n] - ekq[m]);
                    const double denom = dw * dw + eta2;
                    const double num = wk * df * m2 / denom;
                    cr += num * dw;
                    ci -= num * eta;
                }
            }
        }
        chi0_z[2 * iw] = cr;
        chi0_z[2 * iw + 1] = ci;
        const double er = 1.0 - vq * cr;
        const double ei = -vq * ci;
        eps_z[2 * iw] = er;
        eps_z[2 * iw + 1] = ei;
        const double e2 = er * er + ei * ei;
        const double lv = (e2 > lc.eps * lc.eps) ? (ei / e2) : 0.0;
        loss[iw] = (lv > 0.0) ? lv : 0.0;
    }

    gipaw_eels_summary(q_norm, n_omega, omega, eps_z, loss, summary);
    return 0;
}

/* Complex natural logarithm log(a + i b). */
static inline void gipaw_clog(double a, double b, double *re_out, double *im_out) {
    *re_out = 0.5 * log(a * a + b * b);
    *im_out = atan2(b, a);
}

int gdft_gipaw_eels_lindhard(const gdft_gipaw_cfg *cfg, double n_elec_dens, double q_norm,
    int n_omega, const double *omega,
    double *chi0_z, double *eps_z, double *loss, gdft_gipaw_eels_res *summary) {
    GDFT_SPAN_STAGE(_sp, "gipaw", "eels_lindhard");
    if (n_elec_dens <= 0.0 || q_norm <= 0.0 || n_omega < 1 || !omega
        || !chi0_z || !eps_z || !loss)
        return -1;
    gdft_gipaw_cfg lc;
    if (cfg)
        lc = *cfg;
    else
        gdft_gipaw_cfg_init(&lc);
    if (lc.eta <= 0.0)
        return -1;

    const double kf = cbrt(3.0 * _GIPAW_PI * _GIPAW_PI * n_elec_dens);
    const double zq = q_norm / (2.0 * kf);
    const double n0_dos = kf / (_GIPAW_PI * _GIPAW_PI);
    const double vq = _GIPAW_FOUR_PI / (q_norm * q_norm);
    const double eta = lc.eta;

    for (int iw = 0; iw < n_omega; iw++) {
        /* Complex dimensionless frequency u = (omega + i*eta) / (q * k_F). */
        const double ur = omega[iw] / (q_norm * kf);
        const double ui = eta / (q_norm * kf);

        /* F(z, u) = 0.5 + (1 - (z - u)^2)/(8z) log((z - u + 1)/(z - u - 1))
         *               + (1 - (z + u)^2)/(8z) log((z + u + 1)/(z + u - 1)) */
        double fr = 0.5, fi = 0.0;
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            const double zr = zq + (double)sgn * ur;
            const double zi = (double)sgn * ui;
            /* coeff = (1 - z^2) / (8 * zq) */
            const double cr = (1.0 - (zr * zr - zi * zi)) / (8.0 * zq);
            const double ci = (-2.0 * zr * zi) / (8.0 * zq);
            /* ratio = (z + 1) / (z - 1) */
            const double dr = zr - 1.0, di = zi;
            const double d2 = dr * dr + di * di;
            const double nr = zr + 1.0, ni = zi;
            const double qr = (nr * dr + ni * di) / d2;
            const double qi = (ni * dr - nr * di) / d2;
            double lr = 0.0, li = 0.0;
            gipaw_clog(qr, qi, &lr, &li);
            fr += cr * lr - ci * li;
            fi += cr * li + ci * lr;
        }
        const double chi_re = -n0_dos * fr;
        const double chi_im = -n0_dos * fi;
        chi0_z[2 * iw] = chi_re;
        chi0_z[2 * iw + 1] = chi_im;
        const double er = 1.0 - vq * chi_re;
        const double ei = -vq * chi_im;
        eps_z[2 * iw] = er;
        eps_z[2 * iw + 1] = ei;
        const double e2 = er * er + ei * ei;
        const double lv = (e2 > lc.eps * lc.eps) ? (ei / e2) : 0.0;
        loss[iw] = (lv > 0.0) ? lv : 0.0;
    }

    gipaw_eels_summary(q_norm, n_omega, omega, eps_z, loss, summary);
    return 0;
}

/* Cromer-Mann 9-parameter X-ray atomic form factor table (Z = 1..20 + common heavier). */
typedef struct {
    int z;
    double a[4];
    double b[4];
    double c;
} gipaw_cm_entry;

static const gipaw_cm_entry _GIPAW_CM_TBL[] = {
    { 1, { 0.489918, 0.262003, 0.196767, 0.049879 }, { 20.6593, 7.74039, 49.5519, 2.20159 }, 0.001305 },
    { 2, { 0.8734, 0.6309, 0.3112, 0.1780 }, { 9.1037, 3.3568, 22.9276, 0.9821 }, 0.0064 },
    { 3, { 1.1282, 0.7508, 0.6175, 0.4653 }, { 3.9546, 1.0524, 85.3905, 168.261 }, 0.0377 },
    { 4, { 1.5919, 1.1278, 0.5391, 0.7029 }, { 43.6427, 1.8623, 103.483, 0.5420 }, 0.0385 },
    { 5, { 2.0545, 1.3326, 1.0979, 0.7068 }, { 23.2185, 1.0210, 60.3498, 0.1403 }, -0.1932 },
    { 6, { 2.3100, 1.0200, 1.5886, 0.8650 }, { 20.8439, 10.2075, 0.5687, 51.6512 }, 0.2156 },
    { 7, { 12.2126, 3.1322, 2.0125, 1.1663 }, { 0.0057, 9.8933, 28.9975, 0.5826 }, -11.5290 },
    { 8, { 3.0485, 2.2868, 1.5463, 0.8670 }, { 13.2771, 5.7011, 0.3239, 32.9089 }, 0.2508 },
    { 9, { 3.5392, 2.6412, 1.5170, 1.0243 }, { 10.2825, 4.2944, 0.2615, 26.1476 }, 0.2776 },
    { 10, { 3.9553, 3.1125, 1.4546, 1.1251 }, { 8.4042, 3.4262, 0.2306, 21.7184 }, 0.3515 },
    { 11, { 4.7626, 3.1736, 1.2674, 1.1128 }, { 3.2850, 8.8422, 0.3136, 129.424 }, 0.6760 },
    { 12, { 5.4204, 2.1735, 1.2269, 2.3073 }, { 2.8275, 79.2611, 0.3808, 7.1937 }, 0.8584 },
    { 13, { 6.4202, 1.9002, 1.5936, 1.9646 }, { 3.0387, 0.7426, 31.5472, 85.0886 }, 1.1151 },
    { 14, { 6.2915, 3.0353, 1.9891, 1.5410 }, { 2.4386, 32.3337, 0.6785, 81.6937 }, 1.1407 },
    { 15, { 6.4345, 4.1791, 1.7800, 1.4908 }, { 1.9067, 27.1570, 0.5260, 68.1645 }, 1.1149 },
    { 16, { 6.9053, 5.2034, 1.4379, 1.5863 }, { 1.4679, 22.2151, 0.2536, 56.1720 }, 0.8669 },
    { 17, { 11.4604, 7.1964, 6.2556, 1.6455 }, { 0.0104, 1.1662, 18.5194, 47.7784 }, -9.5574 },
    { 18, { 7.4845, 6.7723, 0.6539, 1.6442 }, { 0.9072, 14.8407, 43.8983, 33.3929 }, 1.4445 },
    { 19, { 8.2186, 7.4398, 1.0519, 0.8659 }, { 12.7949, 0.7748, 213.187, 41.6841 }, 1.4228 },
    { 20, { 8.6266, 7.3873, 1.5899, 1.0211 }, { 10.4421, 0.6599, 85.7484, 178.437 }, 1.3751 },
    { 26, { 11.7695, 7.3573, 3.5222, 2.3045 }, { 4.7611, 0.3072, 15.3535, 76.8805 }, 1.0369 },
    { 29, { 13.3380, 7.1676, 5.6158, 1.6735 }, { 3.5828, 0.2470, 11.3966, 64.8126 }, 1.1910 },
    { 30, { 14.0743, 7.0318, 5.1652, 2.4100 }, { 3.2655, 0.2333, 10.3163, 58.7097 }, 1.3041 },
    { 32, { 16.0816, 6.3747, 3.7068, 3.6830 }, { 2.8509, 0.2516, 11.4468, 54.7625 }, 2.1313 },
    { 47, { 19.2808, 16.6885, 4.8045, 1.0463 }, { 0.6446, 7.4726, 24.6605, 99.8156 }, 5.1790 },
    { 79, { 16.8819, 18.5913, 25.5582, 5.8600 }, { 0.4611, 8.6216, 1.4826, 36.3956 }, 12.0658 }
};

double gdft_gipaw_xray_ff(int z, double q_bohr) {
    if (z <= 0)
        return 0.0;
    const double q = (q_bohr > 0.0) ? q_bohr : 0.0;
    const double s = q / (_GIPAW_FOUR_PI * (GDFT_BOHR_M * 1e10));
    const double s2 = s * s;
    const size_t n_tbl = sizeof(_GIPAW_CM_TBL) / sizeof(_GIPAW_CM_TBL[0]);
    for (size_t i = 0; i < n_tbl; i++) {
        if (_GIPAW_CM_TBL[i].z == z) {
            const gipaw_cm_entry *e = &_GIPAW_CM_TBL[i];
            double val = e->c;
            for (int k = 0; k < 4; k++)
                val += e->a[k] * exp(-e->b[k] * s2);
            return val;
        }
    }
    /* Smooth Thomas-Fermi-Dirac analytic form factor for unlisted Z, exact at Q=0. */
    const double r_tf = 0.8853 / cbrt((double)z);
    const double x = q * r_tf;
    return (double)z / (1.0 + 0.35 * x * x + 0.04 * x * x * x * x);
}

double gdft_gipaw_neutron_b(int z) {
    static const double b_tbl[37] = {
        0.0,
        -3.7390, 3.26, -1.90, 7.79, 5.30, 6.6460, 9.36, 5.803, 5.654, 4.566,
        3.63, 5.375, 3.449, 4.1491, 5.13, 2.847, 9.5770, 1.909, 3.67, 4.70,
        12.29, -3.438, -0.3824, 3.635, -3.73, 9.45, 2.49, 10.3, 7.718, 5.680,
        7.288, 8.185, 6.58, 7.970, 6.795, 7.81
    };
    if (z <= 0)
        return 0.0;
    if (z <= 36)
        return b_tbl[z];
    if (z == 47)
        return 5.922;
    if (z == 53)
        return 5.28;
    if (z == 79)
        return 7.63;
    if (z == 82)
        return 9.405;
    return 6.0;
}

int gdft_gipaw_scat(const gdft_gipaw_cfg *cfg, int mode, const double a_lat[9],
    int natm, const int *z, const double *xyz,
    int n_q, const double *q_grid, int n_r, const double *r_grid,
    double *s_q, double *g_r) {
    GDFT_SPAN_STAGE(_sp, "gipaw", "scat");
    if (natm < 1 || !z || !xyz || n_q < 2 || !q_grid || n_r < 1 || !r_grid || !s_q || !g_r)
        return -1;
    if (mode != GDFT_GIPAW_SCAT_XRAY && mode != GDFT_GIPAW_SCAT_NEUTRON)
        return -1;
    gdft_gipaw_cfg lc;
    if (cfg)
        lc = *cfg;
    else
        gdft_gipaw_cfg_init(&lc);

    const int is_pbc = (a_lat != NULL);
    double vol = 0.0, rho0 = 0.0, r_cut = 0.0;
    int nmax[3] = { 0, 0, 0 };
    if (is_pbc) {
        double b_lat[9];
        vol = gipaw_recip_lat(a_lat, lc.eps, b_lat);
        if (vol < lc.eps)
            return -1;
        rho0 = (double)natm / vol;
        double r_max_g = 0.0;
        for (int ir = 0; ir < n_r; ir++)
            if (r_grid[ir] > r_max_g)
                r_max_g = r_grid[ir];
        r_cut = r_max_g + 4.0;
        gipaw_shell_bounds(a_lat, r_cut, lc.eps, nmax);
    }

    const gdft_mark mk = gdft_arena_mark();
    double *w_q = gdft_take((size_t)n_q * (size_t)natm * sizeof(double));
    double *w_avg = gdft_take((size_t)n_q * sizeof(double));
    if (!w_q || !w_avg) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int iq = 0; iq < n_q; iq++) {
        double sum_w = 0.0;
        for (int i = 0; i < natm; i++) {
            const double wi = (mode == GDFT_GIPAW_SCAT_XRAY)
                ? gdft_gipaw_xray_ff(z[i], q_grid[iq])
                : gdft_gipaw_neutron_b(z[i]);
            w_q[(size_t)iq * (size_t)natm + (size_t)i] = wi;
            sum_w += wi;
        }
        w_avg[iq] = sum_w / (double)natm;
    }

    /* Collect all valid (i, j, r) pairs once into arena scratch for fast Q-grid evaluation. */
    const double r_cut2 = r_cut * r_cut;
    size_t npair = 0;
    for (int n0 = -nmax[0]; n0 <= nmax[0]; n0++) {
        for (int n1 = -nmax[1]; n1 <= nmax[1]; n1++) {
            for (int n2 = -nmax[2]; n2 <= nmax[2]; n2++) {
                double tv[3] = { 0.0, 0.0, 0.0 };
                if (is_pbc) {
                    for (int c = 0; c < 3; c++)
                        tv[c] = n0 * a_lat[c] + n1 * a_lat[3 + c] + n2 * a_lat[6 + c];
                }
                for (int i = 0; i < natm; i++) {
                    for (int j = 0; j < natm; j++) {
                        if (i == j && n0 == 0 && n1 == 0 && n2 == 0)
                            continue;
                        const double dx = xyz[3 * i] - (xyz[3 * j] + tv[0]);
                        const double dy = xyz[3 * i + 1] - (xyz[3 * j + 1] + tv[1]);
                        const double dz = xyz[3 * i + 2] - (xyz[3 * j + 2] + tv[2]);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < lc.eps || (is_pbc && r2 > r_cut2))
                            continue;
                        npair++;
                    }
                }
            }
        }
    }

    double *pair_r = (npair > 0) ? gdft_take(npair * sizeof(double)) : NULL;
    int *pair_i = (npair > 0) ? gdft_take(npair * sizeof(int)) : NULL;
    int *pair_j = (npair > 0) ? gdft_take(npair * sizeof(int)) : NULL;
    if (npair > 0 && (!pair_r || !pair_i || !pair_j)) {
        gdft_arena_free(mk);
        return -1;
    }
    size_t pidx = 0;
    for (int n0 = -nmax[0]; n0 <= nmax[0]; n0++) {
        for (int n1 = -nmax[1]; n1 <= nmax[1]; n1++) {
            for (int n2 = -nmax[2]; n2 <= nmax[2]; n2++) {
                double tv[3] = { 0.0, 0.0, 0.0 };
                if (is_pbc) {
                    for (int c = 0; c < 3; c++)
                        tv[c] = n0 * a_lat[c] + n1 * a_lat[3 + c] + n2 * a_lat[6 + c];
                }
                for (int i = 0; i < natm; i++) {
                    for (int j = 0; j < natm; j++) {
                        if (i == j && n0 == 0 && n1 == 0 && n2 == 0)
                            continue;
                        const double dx = xyz[3 * i] - (xyz[3 * j] + tv[0]);
                        const double dy = xyz[3 * i + 1] - (xyz[3 * j + 1] + tv[1]);
                        const double dz = xyz[3 * i + 2] - (xyz[3 * j + 2] + tv[2]);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < lc.eps || (is_pbc && r2 > r_cut2))
                            continue;
                        pair_r[pidx] = sqrt(r2);
                        pair_i[pidx] = i;
                        pair_j[pidx] = j;
                        pidx++;
                    }
                }
            }
        }
    }

    const double sig2 = 0.5 * lc.sigma_q * lc.sigma_q;
    const int nth = (lc.nthreads > 0) ? lc.nthreads : 1;
    (void)nth;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int iq = 0; iq < n_q; iq++) {
        const double q = q_grid[iq];
        const double dw = (sig2 > 0.0) ? exp(-sig2 * q * q) : 1.0;
        const double *wi = w_q + (size_t)iq * (size_t)natm;
        const double denom = (double)natm * w_avg[iq] * w_avg[iq];
        if (fabs(denom) < lc.eps) {
            s_q[iq] = 1.0;
            continue;
        }
        double acc = 0.0;
        for (size_t p = 0; p < npair; p++) {
            const double qr = q * pair_r[p];
            const double sinc = (qr > lc.sinc_cut_lo) ? (sin(qr) / qr) : (1.0 - qr * qr / 6.0);
            acc += wi[pair_i[p]] * wi[pair_j[p]] * sinc;
        }
        double s_minus_1 = (acc * dw) / denom;
        if (is_pbc) {
            const double qr = q * r_cut;
            double base = 0.0;
            if (qr > lc.sinc_cut_hi) {
                base = _GIPAW_FOUR_PI * rho0 * (qr * cos(qr) - sin(qr)) / (q * q * q);
            } else {
                base = -(_GIPAW_FOUR_PI / 3.0) * rho0 * r_cut * r_cut * r_cut * (1.0 - 0.1 * qr * qr);
            }
            s_minus_1 += base;
        }
        s_q[iq] = 1.0 + s_minus_1;
    }

    /* Sine Fourier transform G(r) = (2 / pi) * int_0^{Q_max} Q * [S(Q) - 1] * sin(Q * r) dQ. */
    const double pref = 2.0 / _GIPAW_PI;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int ir = 0; ir < n_r; ir++) {
        const double r = r_grid[ir];
        double sum = 0.0;
        for (int iq = 0; iq + 1 < n_q; iq++) {
            const double dq = q_grid[iq + 1] - q_grid[iq];
            if (dq <= 0.0)
                continue;
            const double f0 = q_grid[iq] * (s_q[iq] - 1.0) * sin(q_grid[iq] * r);
            const double f1 = q_grid[iq + 1] * (s_q[iq + 1] - 1.0) * sin(q_grid[iq + 1] * r);
            sum += 0.5 * dq * (f0 + f1);
        }
        g_r[ir] = pref * sum;
    }

    gdft_arena_free(mk);
    return 0;
}
