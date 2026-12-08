/* Native C11 float64 plane-wave / FFT Kohn-Sham DFT engine for periodic solids, metals, and slabs. */
#include "pw.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_trc.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _PW_PI = 3.14159265358979323846;
static const double _PW_2PI = 6.28318530717958647692;
static const double _PW_SQRT_PI = 1.77245385090551602730;
static const double _PW_SQRT_2PI3 = 15.749609945722419; /* (2*pi)^(3/2) */

/* Built-in local GTH pseudopotential parameters (Z_val, r_loc, C1, C2, C3, C4) for Z = 1..18. */
typedef struct {
    double zv;
    double rl;
    double c[4];
} pw_gth_t;

static pw_gth_t pw_gth_default(int z) {
    static const pw_gth_t tbl[18] = {
        { 1.0, 0.200000, { -4.17890044,  0.72446331,  0.0, 0.0 } }, /* H  */
        { 2.0, 0.200000, { -9.11202340,  1.69836797,  0.0, 0.0 } }, /* He */
        { 1.0, 0.400000, { -1.40000000,  0.00000000,  0.0, 0.0 } }, /* Li */
        { 2.0, 0.325000, { -1.85513615,  0.00000000,  0.0, 0.0 } }, /* Be */
        { 3.0, 0.433930, { -5.57864200,  0.80425100,  0.0, 0.0 } }, /* B  */
        { 4.0, 0.348830, { -8.51377100,  1.22843200,  0.0, 0.0 } }, /* C  */
        { 5.0, 0.288904, { -12.2046419,  1.75582490,  0.0, 0.0 } }, /* N  */
        { 6.0, 0.247621, { -16.5803180,  2.39570100,  0.0, 0.0 } }, /* O  */
        { 7.0, 0.218524, { -21.3073610,  3.07286900,  0.0, 0.0 } }, /* F  */
        { 8.0, 0.194500, { -26.4000000,  3.80000000,  0.0, 0.0 } }, /* Ne */
        { 1.0, 0.885509, { -1.23884600,  0.00000000,  0.0, 0.0 } }, /* Na */
        { 2.0, 0.650000, { -2.20000000,  0.00000000,  0.0, 0.0 } }, /* Mg */
        { 3.0, 0.450000, { -8.49131500,  0.00000000,  0.0, 0.0 } }, /* Al */
        { 4.0, 0.440000, { -7.33610297,  0.00000000,  0.0, 0.0 } }, /* Si */
        { 5.0, 0.389000, { -8.54192800,  0.00000000,  0.0, 0.0 } }, /* P  */
        { 6.0, 0.350000, { -9.60000000,  0.00000000,  0.0, 0.0 } }, /* S  */
        { 7.0, 0.320000, { -10.8000000,  0.00000000,  0.0, 0.0 } }, /* Cl */
        { 8.0, 0.300000, { -12.0000000,  0.00000000,  0.0, 0.0 } }  /* Ar */
    };
    if (z >= 1 && z <= 18) return tbl[z - 1];
    pw_gth_t fb = { (double)(z > 0 ? z : 1), 0.4, { 0.0, 0.0, 0.0, 0.0 } };
    return fb;
}

void gdft_pw_cfg_init(gdft_pw_cfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->lattice[0] = 10.0;
    cfg->lattice[4] = 10.0;
    cfg->lattice[8] = 10.0;
    cfg->ecut = 10.0;
    cfg->nk[0] = 1;
    cfg->nk[1] = 1;
    cfg->nk[2] = 1;
    cfg->xc = GDFT_PW_XC_LDA;
    cfg->smear = GDFT_PW_SMEAR_FD;
    cfg->sigma = 1.0e-3;
    cfg->max_iter = 64;
    cfg->tol_e = 1.0e-10;
    cfg->tol_rho = 1.0e-8;
    cfg->mix_beta = 0.5;
    cfg->kerker_q0 = 0.8;
    cfg->diis_dim = 8;
    cfg->nthreads = 1;
}

void gdft_pw_res_free(gdft_pw_res *res) {
    if (!res) return;
    free(res->eigvals);
    free(res->occ);
    free(res->forces);
    memset(res, 0, sizeof(*res));
}

/* ============================================================================
 * Self-Contained 1D & 3D Complex float64 FFT (Radix-2 Cooley-Tukey + Bluestein)
 * ============================================================================ */

static int pw_next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

static void pw_fft1d_pow2(int n, double complex *x, int dir) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double complex t = x[i];
            x[i] = x[j];
            x[j] = t;
        }
    }
    const double sgn = (dir >= 0) ? 1.0 : -1.0;
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = sgn * _PW_2PI / (double)len;
        const double complex wlen = cos(ang) + I * sin(ang);
        const int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            double complex w = 1.0;
            for (int j = 0; j < half; j++) {
                const double complex u = x[i + j];
                const double complex v = x[i + j + half] * w;
                x[i + j] = u + v;
                x[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (dir >= 0) {
        const double inv = 1.0 / (double)n;
        for (int i = 0; i < n; i++) x[i] *= inv;
    }
}

static void pw_fft1d(int n, double complex *x, int dir, double complex *work) {
    if (n <= 1) return;
    if ((n & (n - 1)) == 0) {
        pw_fft1d_pow2(n, x, dir);
        return;
    }
    /* Bluestein chirp-Z transform for arbitrary non-power-of-2 length n. */
    const int m = pw_next_pow2(2 * n - 1);
    double complex *a = work;
    double complex *b = work + m;
    double complex *chirp = work + 2 * m;
    const double sgn = (dir >= 0) ? 1.0 : -1.0;
    for (int k = 0; k < n; k++) {
        const double ang = sgn * _PW_PI * (double)((int64_t)k * k % (2 * n)) / (double)n;
        chirp[k] = cos(ang) + I * sin(ang);
    }
    memset(a, 0, (size_t)m * sizeof(double complex));
    memset(b, 0, (size_t)m * sizeof(double complex));
    for (int k = 0; k < n; k++) a[k] = x[k] * chirp[k];
    b[0] = conj(chirp[0]);
    for (int k = 1; k < n; k++) {
        b[k] = conj(chirp[k]);
        b[m - k] = conj(chirp[k]);
    }
    pw_fft1d_pow2(m, a, -1);
    pw_fft1d_pow2(m, b, -1);
    for (int k = 0; k < m; k++) a[k] *= b[k];
    pw_fft1d_pow2(m, a, +1);
    const double scale = (dir >= 0) ? (1.0 / (double)n) : 1.0;
    for (int k = 0; k < n; k++) x[k] = a[k] * chirp[k] * scale;
}

static size_t pw_fft_work_len(int nx, int ny, int nz) {
    int nmax = nx;
    if (ny > nmax) nmax = ny;
    if (nz > nmax) nmax = nz;
    const int m = pw_next_pow2(2 * nmax - 1);
    return (size_t)(3 * m + nmax);
}

static void pw_fft3d(int nx, int ny, int nz, double complex *data, int dir, double complex *work) {
    const int nmax = (nx > ny ? (nx > nz ? nx : nz) : (ny > nz ? ny : nz));
    double complex *line = work;
    double complex *w1d = work + nmax;
    /* Transform along z (contiguous) */
    if (nz > 1) {
        for (int ix = 0; ix < nx; ix++)
            for (int iy = 0; iy < ny; iy++)
                pw_fft1d(nz, data + ((size_t)ix * ny + iy) * nz, dir, w1d);
    }
    /* Transform along y */
    if (ny > 1) {
        for (int ix = 0; ix < nx; ix++) {
            for (int iz = 0; iz < nz; iz++) {
                for (int iy = 0; iy < ny; iy++) line[iy] = data[((size_t)ix * ny + iy) * nz + iz];
                pw_fft1d(ny, line, dir, w1d);
                for (int iy = 0; iy < ny; iy++) data[((size_t)ix * ny + iy) * nz + iz] = line[iy];
            }
        }
    }
    /* Transform along x */
    if (nx > 1) {
        const size_t yz = (size_t)ny * nz;
        for (size_t iyz = 0; iyz < yz; iyz++) {
            for (int ix = 0; ix < nx; ix++) line[ix] = data[(size_t)ix * yz + iyz];
            pw_fft1d(nx, line, dir, w1d);
            for (int ix = 0; ix < nx; ix++) data[(size_t)ix * yz + iyz] = line[ix];
        }
    }
}

/* ============================================================================
 * Lattice Geometry, Reciprocal Grid, and Self-Contained Hermitian Eigensolver
 * ============================================================================ */

static double pw_recip_lattice(const double a[9], double b[9]) {
    const double *a0 = a + 0, *a1 = a + 3, *a2 = a + 6;
    const double c0[3] = { a1[1] * a2[2] - a1[2] * a2[1], a1[2] * a2[0] - a1[0] * a2[2], a1[0] * a2[1] - a1[1] * a2[0] };
    const double c1[3] = { a2[1] * a0[2] - a2[2] * a0[1], a2[2] * a0[0] - a2[0] * a0[2], a2[0] * a0[1] - a2[1] * a0[0] };
    const double c2[3] = { a0[1] * a1[2] - a0[2] * a1[1], a0[2] * a1[0] - a0[0] * a1[2], a0[0] * a1[1] - a0[1] * a1[0] };
    const double det = a0[0] * c0[0] + a0[1] * c0[1] + a0[2] * c0[2];
    const double vol = fabs(det);
    if (vol < 1.0e-12) return 0.0;
    const double fac = _PW_2PI / det;
    for (int d = 0; d < 3; d++) {
        b[0 + d] = fac * c0[d];
        b[3 + d] = fac * c1[d];
        b[6 + d] = fac * c2[d];
    }
    return vol;
}

/* Cyclic Hermitian Jacobi eigensolver: overwrites A with column eigenvectors, writes sorted eigenvalues to w. */
static int pw_zheev_jacobi(int n, double complex *A, double *w, double complex *V) {
    if (n <= 0) return -1;
    memset(V, 0, (size_t)(n * n) * sizeof(double complex));
    for (int i = 0; i < n; i++) V[i * n + i] = 1.0;
    const int max_sw = 64;
    for (int sw = 0; sw < max_sw; sw++) {
        double off = 0.0;
        for (int p = 0; p < n; p++)
            for (int q = p + 1; q < n; q++) {
                const double complex apq = A[p * n + q];
                off += creal(apq) * creal(apq) + cimag(apq) * cimag(apq);
            }
        if (off < 1.0e-28) break;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                const double complex apq = A[p * n + q];
                const double mag = cabs(apq);
                if (mag < 1.0e-16) continue;
                const double app = creal(A[p * n + p]);
                const double aqq = creal(A[q * n + q]);
                const double tau = (aqq - app) / (2.0 * mag);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                const double complex phase = apq / mag;
                const double complex s_ph = s * phase;
                const double complex s_phc = s * conj(phase);
                for (int r = 0; r < n; r++) {
                    if (r == p || r == q) continue;
                    const double complex arp = A[r * n + p];
                    const double complex arq = A[r * n + q];
                    A[r * n + p] = c * arp - s_phc * arq;
                    A[r * n + q] = s_ph * arp + c * arq;
                    A[p * n + r] = conj(A[r * n + p]);
                    A[q * n + r] = conj(A[r * n + q]);
                }
                A[p * n + p] = app - t * mag;
                A[q * n + q] = aqq + t * mag;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (int r = 0; r < n; r++) {
                    const double complex vrp = V[r * n + p];
                    const double complex vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s_phc * vrq;
                    V[r * n + q] = s_ph * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) w[i] = creal(A[i * n + i]);
    /* Insertion sort eigenvalues & eigenvector columns ascending */
    for (int i = 1; i < n; i++) {
        const double key = w[i];
        int j = i - 1;
        while (j >= 0 && w[j] > key) {
            w[j + 1] = w[j];
            for (int r = 0; r < n; r++) {
                const double complex tmp = V[r * n + j];
                V[r * n + j] = V[r * n + j + 1];
                V[r * n + j + 1] = tmp;
            }
            j--;
        }
        w[j + 1] = key;
    }
    memcpy(A, V, (size_t)(n * n) * sizeof(double complex));
    return 0;
}

/* ============================================================================
 * Exact LDA (Slater + PW92) and PBE GGA Exchange-Correlation Kernels
 * ============================================================================ */

static void pw_lda_pw92_pt(double rho, double *eps_xc, double *v_xc) {
    if (rho < 1.0e-14) {
        *eps_xc = 0.0;
        *v_xc = 0.0;
        return;
    }
    /* Slater exchange */
    const double cx = -0.7385587663820224; /* -(3/4)*(3/pi)^(1/3) */
    const double rho13 = cbrt(rho);
    const double ex = cx * rho13;
    const double vx = (4.0 / 3.0) * ex;
    /* Perdew-Wang 92 unpolarized correlation */
    const double rs = cbrt(3.0 / (4.0 * _PW_PI * rho));
    const double srs = sqrt(rs);
    const double A = 0.0310907, a1 = 0.21370;
    const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    const double q0 = -2.0 * A * (1.0 + a1 * rs);
    const double q1 = 2.0 * A * srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)));
    const double q1p = A * (b1 / srs + 2.0 * b2 + 3.0 * b3 * srs + 4.0 * b4 * rs);
    const double q2 = log(1.0 + 1.0 / q1);
    const double ec = q0 * q2;
    const double dec_drs = -2.0 * A * a1 * q2 - q0 * q1p / (q1 * q1 + q1);
    const double vc = ec - (rs / 3.0) * dec_drs;
    *eps_xc = ex + ec;
    *v_xc = vx + vc;
}

static void pw_pbe_pt(double rho, double sigma, double *eps_xc, double *v_rho, double *v_sig) {
    if (rho < 1.0e-14) {
        *eps_xc = 0.0;
        *v_rho = 0.0;
        *v_sig = 0.0;
        return;
    }
    /* Exchange: PBE96 */
    const double cx = -0.7385587663820224;
    const double rho13 = cbrt(rho);
    const double ex_lda = cx * rho13;
    const double kf = cbrt(3.0 * _PW_PI * _PW_PI * rho);
    const double s2 = sigma / (4.0 * kf * kf * rho * rho);
    const double kap = 0.804, mu = 0.2195149727645171;
    const double den_x = 1.0 + (mu / kap) * s2;
    const double fx = 1.0 + kap - kap / den_x;
    const double dfx_ds2 = mu / (den_x * den_x);
    const double ex = ex_lda * fx;
    const double ds2_drho = -(8.0 / 3.0) * s2 / rho;
    const double ds2_dsig = 1.0 / (4.0 * kf * kf * rho * rho);
    const double vx_rho = (4.0 / 3.0) * ex + rho * ex_lda * dfx_ds2 * ds2_drho;
    const double vx_sig = rho * ex_lda * dfx_ds2 * ds2_dsig;

    /* Correlation: PW92 + PBE96 gradient correction */
    const double rs = cbrt(3.0 / (4.0 * _PW_PI * rho));
    const double srs = sqrt(rs);
    const double A_pw = 0.0310907, a1 = 0.21370;
    const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    const double q0 = -2.0 * A_pw * (1.0 + a1 * rs);
    const double q1 = 2.0 * A_pw * srs * (b1 + srs * (b2 + srs * (b3 + srs * b4)));
    const double q1p = A_pw * (b1 / srs + 2.0 * b2 + 3.0 * b3 * srs + 4.0 * b4 * rs);
    const double q2 = log(1.0 + 1.0 / q1);
    const double ec_lda = q0 * q2;
    const double dec_drs = -2.0 * A_pw * a1 * q2 - q0 * q1p / (q1 * q1 + q1);
    const double dec_drho = -(rs / (3.0 * rho)) * dec_drs;

    const double gam = 0.031090690869654895; /* (1 - ln 2) / pi^2 */
    const double bet = 0.06672455060314922;
    const double ks = sqrt(4.0 * kf / _PW_PI);
    const double t2 = sigma / (4.0 * ks * ks * rho * rho);
    const double exp_ec = exp(-ec_lda / gam);
    const double exm1 = exp_ec - 1.0;
    const double Ac = (fabs(exm1) > 1.0e-15) ? ((bet / gam) / exm1) : 0.0;
    const double at2 = Ac * t2;
    const double num_c = 1.0 + at2;
    const double den_c = 1.0 + at2 + at2 * at2;
    const double frac = num_c / den_c;
    const double arg = 1.0 + (bet / gam) * t2 * frac;
    const double H = gam * log(arg);

    const double dH_dt2 = bet * (1.0 + 2.0 * at2) / (arg * den_c * den_c);
    const double dH_dAc = -bet * t2 * t2 * at2 * (2.0 + at2) / (arg * den_c * den_c);
    const double dAc_dec = (fabs(exm1) > 1.0e-15) ? (Ac * exp_ec / (gam * exm1)) : 0.0;
    const double dt2_drho = -(7.0 / 3.0) * t2 / rho;
    const double dt2_dsig = 1.0 / (4.0 * ks * ks * rho * rho);
    const double vc_rho = (ec_lda + H) + rho * (dec_drho + dH_dt2 * dt2_drho + dH_dAc * dAc_dec * dec_drho);
    const double vc_sig = rho * dH_dt2 * dt2_dsig;

    *eps_xc = ex + ec_lda + H;
    *v_rho = vx_rho + vc_rho;
    *v_sig = vx_sig + vc_sig;
}

/* ============================================================================
 * Analytic Local GTH Form Factor and 3D Ewald Energy / Force / Stress
 * ============================================================================ */

static double pw_vloc_g(const pw_gth_t *g, double vol, double g2, double *dv_dg2_vol) {
    const double rl = g->rl, rl2 = rl * rl, rl3 = rl2 * rl;
    if (g2 < 1.0e-14) {
        if (dv_dg2_vol) *dv_dg2_vol = 0.0;
        const double csum = g->c[0] + 3.0 * g->c[1] + 15.0 * g->c[2] + 105.0 * g->c[3];
        return (_PW_2PI * g->zv * rl2 + _PW_SQRT_2PI3 * rl3 * csum) / vol;
    }
    const double x = g2 * rl2;
    const double e = exp(-0.5 * x);
    const double p = g->c[0] + g->c[1] * (3.0 - x) + g->c[2] * (15.0 - 10.0 * x + x * x)
                   + g->c[3] * (105.0 - 105.0 * x + 21.0 * x * x - x * x * x);
    const double v_vol = (-4.0 * _PW_PI * g->zv / g2 + _PW_SQRT_2PI3 * rl3 * p) * e;
    if (dv_dg2_vol) {
        const double dp = -g->c[1] + g->c[2] * (-10.0 + 2.0 * x) + g->c[3] * (-105.0 + 42.0 * x - 3.0 * x * x);
        const double df1 = 4.0 * _PW_PI * g->zv * e * (1.0 / (g2 * g2) + 0.5 * rl2 / g2);
        const double df2 = _PW_SQRT_2PI3 * rl3 * rl2 * e * (dp - 0.5 * p);
        *dv_dg2_vol = df1 + df2;
    }
    return v_vol / vol;
}

static double pw_ewald_3d(int natm, const double *zv, const double *xyz, const double a[9], const double b[9],
    double vol, double *forces, double stress[9]) {
    if (forces) memset(forces, 0, (size_t)(3 * natm) * sizeof(double));
    if (stress) memset(stress, 0, 9 * sizeof(double));
    if (natm <= 0) return 0.0;
    double qsum = 0.0, q2sum = 0.0;
    for (int i = 0; i < natm; i++) {
        qsum += zv[i];
        q2sum += zv[i] * zv[i];
    }
    if (q2sum < 1.0e-20) return 0.0;
    double eta = sqrt(_PW_PI) * pow((double)natm / (vol * vol), 1.0 / 6.0);
    if (eta < 0.25) eta = 0.25;
    if (eta > 1.5) eta = 1.5;
    const double rcut = 6.5 / eta, gcut = 13.0 * eta;
    const double rcut2 = rcut * rcut, gcut2 = gcut * gcut;

    /* Determine real-space and reciprocal-space integer bounds */
    int nr[3], ng[3];
    for (int d = 0; d < 3; d++) {
        const double bn = sqrt(b[3 * d] * b[3 * d] + b[3 * d + 1] * b[3 * d + 1] + b[3 * d + 2] * b[3 * d + 2]);
        const double an = sqrt(a[3 * d] * a[3 * d] + a[3 * d + 1] * a[3 * d + 1] + a[3 * d + 2] * a[3 * d + 2]);
        nr[d] = (int)ceil(rcut * bn / _PW_2PI) + 1;
        ng[d] = (int)ceil(gcut * an / _PW_2PI) + 1;
        if (nr[d] > 12) nr[d] = 12;
        if (ng[d] > 12) ng[d] = 12;
    }

    double e_real = 0.0;
    for (int i = 0; i < natm; i++) {
        for (int j = 0; j < natm; j++) {
            const double qij = zv[i] * zv[j];
            for (int n0 = -nr[0]; n0 <= nr[0]; n0++)
                for (int n1 = -nr[1]; n1 <= nr[1]; n1++)
                    for (int n2 = -nr[2]; n2 <= nr[2]; n2++) {
                        if (i == j && n0 == 0 && n1 == 0 && n2 == 0) continue;
                        const double dx = xyz[3 * i + 0] - xyz[3 * j + 0] + n0 * a[0] + n1 * a[3] + n2 * a[6];
                        const double dy = xyz[3 * i + 1] - xyz[3 * j + 1] + n0 * a[1] + n1 * a[4] + n2 * a[7];
                        const double dz = xyz[3 * i + 2] - xyz[3 * j + 2] + n0 * a[2] + n1 * a[5] + n2 * a[8];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > rcut2 || r2 < 1.0e-18) continue;
                        const double r = sqrt(r2);
                        const double er = eta * r;
                        const double erfc_v = erfc(er);
                        e_real += 0.5 * qij * erfc_v / r;
                        const double df = qij * (erfc_v / (r2 * r) + (2.0 * eta / _PW_SQRT_PI) * exp(-er * er) / r2);
                        if (forces) {
                            forces[3 * i + 0] += df * dx;
                            forces[3 * i + 1] += df * dy;
                            forces[3 * i + 2] += df * dz;
                        }
                        if (stress) {
                            const double vfac = -0.5 * df / vol;
                            const double dv[3] = { dx, dy, dz };
                            for (int al = 0; al < 3; al++)
                                for (int be = 0; be < 3; be++)
                                    stress[3 * al + be] += vfac * dv[al] * dv[be];
                        }
                    }
        }
    }

    double e_recip = 0.0;
    const double inv_4eta2 = 1.0 / (4.0 * eta * eta);
    for (int m0 = -ng[0]; m0 <= ng[0]; m0++)
        for (int m1 = -ng[1]; m1 <= ng[1]; m1++)
            for (int m2 = -ng[2]; m2 <= ng[2]; m2++) {
                if (m0 == 0 && m1 == 0 && m2 == 0) continue;
                const double gx = m0 * b[0] + m1 * b[3] + m2 * b[6];
                const double gy = m0 * b[1] + m1 * b[4] + m2 * b[7];
                const double gz = m0 * b[2] + m1 * b[5] + m2 * b[8];
                const double g2 = gx * gx + gy * gy + gz * gz;
                if (g2 > gcut2) continue;
                double sr = 0.0, si = 0.0;
                for (int i = 0; i < natm; i++) {
                    const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                    sr += zv[i] * cos(gr);
                    si -= zv[i] * sin(gr);
                }
                const double s2 = sr * sr + si * si;
                const double fac = (_PW_2PI / vol) * exp(-g2 * inv_4eta2) / g2;
                e_recip += fac * s2;
                if (forces) {
                    const double fpref = 2.0 * fac;
                    for (int i = 0; i < natm; i++) {
                        const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                        const double fmag = fpref * zv[i] * (sin(gr) * sr + cos(gr) * si);
                        forces[3 * i + 0] += fmag * gx;
                        forces[3 * i + 1] += fmag * gy;
                        forces[3 * i + 2] += fmag * gz;
                    }
                }
                if (stress) {
                    const double gv[3] = { gx, gy, gz };
                    const double term = fac * s2 / vol;
                    const double kfac = 2.0 * (1.0 / g2 + inv_4eta2);
                    for (int al = 0; al < 3; al++)
                        for (int be = 0; be < 3; be++)
                            stress[3 * al + be] += term * (kfac * gv[al] * gv[be] - (al == be ? 1.0 : 0.0));
                }
            }

    const double e_self = -(eta / _PW_SQRT_PI) * q2sum;
    const double e_bg = -(_PW_PI / (2.0 * eta * eta * vol)) * qsum * qsum;
    if (stress) {
        const double s_bg = -e_bg / vol;
        stress[0] += s_bg;
        stress[4] += s_bg;
        stress[8] += s_bg;
    }
    return e_real + e_recip + e_self + e_bg;
}

/* ============================================================================
 * Metallic Smearing Occupations & Chemical Potential Solver
 * ============================================================================ */

static void pw_smear_occ(int kind, double x, double *f, double *s_ent) {
    /* Returns single-spin occupation f(x) in [0, 1] and dimensionless entropy weight s(x) so E_ent = -sigma * sum w_k g_s s(x). */
    if (kind == GDFT_PW_SMEAR_GAUSS) {
        *f = 0.5 * erfc(x);
        *s_ent = (0.5 / _PW_SQRT_PI) * exp(-x * x);
    } else if (kind == GDFT_PW_SMEAR_MP1) {
        const double ex2 = exp(-x * x);
        *f = 0.5 * erfc(x) + (x / (2.0 * _PW_SQRT_PI)) * ex2;
        *s_ent = (1.0 / (4.0 * _PW_SQRT_PI)) * (1.0 - 2.0 * x * x) * ex2;
    } else {
        /* Fermi-Dirac */
        if (x > 40.0) {
            *f = 0.0;
            *s_ent = 0.0;
        } else if (x < -40.0) {
            *f = 1.0;
            *s_ent = 0.0;
        } else {
            const double fv = 1.0 / (1.0 + exp(x));
            *f = fv;
            *s_ent = (fv > 1.0e-15 && fv < 1.0 - 1.0e-15) ? -(fv * log(fv) + (1.0 - fv) * log(1.0 - fv)) : 0.0;
        }
    }
}

static double pw_solve_fermi(int nk, int nb, const double *kwgt, const double *eig, double nelec,
    int smear, double sigma, double *occ, double *e_ent_out, double *nelec_out) {
    const double sig = (sigma > 1.0e-12) ? sigma : 1.0e-4;
    double emin = eig[0], emax = eig[0];
    for (int i = 1; i < nk * nb; i++) {
        if (eig[i] < emin) emin = eig[i];
        if (eig[i] > emax) emax = eig[i];
    }
    double lo = emin - 20.0 * sig - 1.0;
    double hi = emax + 20.0 * sig + 1.0;
    double mu = 0.5 * (lo + hi);
    for (int it = 0; it < 120; it++) {
        mu = 0.5 * (lo + hi);
        double ntot = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            for (int ib = 0; ib < nb; ib++) {
                double fv, sv;
                pw_smear_occ(smear, (eig[ik * nb + ib] - mu) / sig, &fv, &sv);
                ntot += 2.0 * kwgt[ik] * fv;
            }
        }
        if (ntot < nelec) lo = mu;
        else hi = mu;
        if (fabs(ntot - nelec) < 1.0e-14 || (hi - lo) < 1.0e-15) break;
    }
    double ntot = 0.0, ent = 0.0;
    for (int ik = 0; ik < nk; ik++) {
        for (int ib = 0; ib < nb; ib++) {
            double fv, sv;
            pw_smear_occ(smear, (eig[ik * nb + ib] - mu) / sig, &fv, &sv);
            occ[ik * nb + ib] = 2.0 * fv;
            ntot += 2.0 * kwgt[ik] * fv;
            ent -= 2.0 * kwgt[ik] * sig * sv;
        }
    }
    *e_ent_out = ent;
    *nelec_out = ntot;
    return mu;
}

/* ============================================================================
 * Matrix-Free Plane-Wave Hamiltonian Application and Block Davidson Solver
 * ============================================================================ */

typedef struct {
    int nx, ny, nz;
    int ngrid;
    int npw;
    int *g_idx;     /* Grid flat index for each plane wave (length npw) */
    double *ekin;   /* 0.5 * |k + G|^2 (length npw) */
    double *kpg;    /* (k + G) Cartesian vectors (length 3*npw) */
} pw_kbasis_t;

static void pw_apply_hk(const pw_kbasis_t *kb, const double *v_eff_r, const double complex *c_in,
    double complex *hc_out, double complex *grid_buf, double complex *fft_work) {
    const int ng = kb->ngrid, npw = kb->npw;
    memset(grid_buf, 0, (size_t)ng * sizeof(double complex));
    for (int ig = 0; ig < npw; ig++) grid_buf[kb->g_idx[ig]] = c_in[ig];
    pw_fft3d(kb->nx, kb->ny, kb->nz, grid_buf, +1, fft_work);
    for (int r = 0; r < ng; r++) grid_buf[r] *= v_eff_r[r];
    pw_fft3d(kb->nx, kb->ny, kb->nz, grid_buf, -1, fft_work);
    for (int ig = 0; ig < npw; ig++) hc_out[ig] = kb->ekin[ig] * c_in[ig] + grid_buf[kb->g_idx[ig]];
}

static void pw_ortho_append(int npw, int ncur, double complex *V, double complex *w) {
    for (int pass = 0; pass < 2; pass++) {
        for (int j = 0; j < ncur; j++) {
            const double complex *vj = V + (size_t)j * npw;
            double complex dot = 0.0;
            for (int ig = 0; ig < npw; ig++) dot += conj(vj[ig]) * w[ig];
            for (int ig = 0; ig < npw; ig++) w[ig] -= dot * vj[ig];
        }
    }
    double nrm2 = 0.0;
    for (int ig = 0; ig < npw; ig++) nrm2 += creal(w[ig]) * creal(w[ig]) + cimag(w[ig]) * cimag(w[ig]);
    const double nrm = sqrt(nrm2);
    if (nrm > 1.0e-12) {
        const double inv = 1.0 / nrm;
        for (int ig = 0; ig < npw; ig++) w[ig] *= inv;
    } else {
        memset(w, 0, (size_t)npw * sizeof(double complex));
    }
}

static int pw_davidson_k(const pw_kbasis_t *kb, int nb, const double *v_eff_r,
    double complex *psi, double *eigvals, double tol_res) {
    const int npw = kb->npw;
    if (nb > npw) nb = npw;
    const int max_sub = (4 * nb < npw) ? (4 * nb) : npw;
    const gdft_mark mk = gdft_arena_mark();
    double complex *V = gdft_take_zeros((size_t)max_sub * npw * sizeof(double complex));
    double complex *HV = gdft_take_zeros((size_t)max_sub * npw * sizeof(double complex));
    double complex *Hsub = gdft_take_zeros((size_t)max_sub * max_sub * sizeof(double complex));
    double complex *Zsub = gdft_take_zeros((size_t)max_sub * max_sub * sizeof(double complex));
    double *esub = gdft_take((size_t)max_sub * sizeof(double));
    double complex *res = gdft_take((size_t)npw * sizeof(double complex));
    double complex *grid_buf = gdft_take((size_t)kb->ngrid * sizeof(double complex));
    double complex *fft_work = gdft_take(pw_fft_work_len(kb->nx, kb->ny, kb->nz) * sizeof(double complex));
    if (!V || !HV || !Hsub || !Zsub || !esub || !res || !grid_buf || !fft_work) {
        gdft_arena_free(mk);
        return -1;
    }

    int nsub = 0;
    for (int ib = 0; ib < nb; ib++) {
        memcpy(V + (size_t)nsub * npw, psi + (size_t)ib * npw, (size_t)npw * sizeof(double complex));
        pw_ortho_append(npw, nsub, V, V + (size_t)nsub * npw);
        nsub++;
    }
    int ndone = 0;
    for (int it = 0; it < 64; it++) {
        for (int s = ndone; s < nsub; s++)
            pw_apply_hk(kb, v_eff_r, V + (size_t)s * npw, HV + (size_t)s * npw, grid_buf, fft_work);
        ndone = nsub;
        for (int r = 0; r < nsub; r++) {
            for (int c = r; c < nsub; c++) {
                double complex dot = 0.0;
                const double complex *vr = V + (size_t)r * npw;
                const double complex *hvc = HV + (size_t)c * npw;
                for (int ig = 0; ig < npw; ig++) dot += conj(vr[ig]) * hvc[ig];
                Hsub[r * nsub + c] = dot;
                Hsub[c * nsub + r] = conj(dot);
            }
            Hsub[r * nsub + r] = creal(Hsub[r * nsub + r]);
        }
        pw_zheev_jacobi(nsub, Hsub, esub, Zsub);

        double max_rnrm = 0.0;
        int nadd = 0;
        for (int ib = 0; ib < nb; ib++) {
            eigvals[ib] = esub[ib];
            double complex *p_ib = psi + (size_t)ib * npw;
            memset(p_ib, 0, (size_t)npw * sizeof(double complex));
            memset(res, 0, (size_t)npw * sizeof(double complex));
            for (int j = 0; j < nsub; j++) {
                const double complex zji = Hsub[j * nsub + ib];
                const double complex *vj = V + (size_t)j * npw;
                const double complex *hvj = HV + (size_t)j * npw;
                for (int ig = 0; ig < npw; ig++) {
                    p_ib[ig] += zji * vj[ig];
                    res[ig] += zji * hvj[ig];
                }
            }
            double rn2 = 0.0;
            for (int ig = 0; ig < npw; ig++) {
                res[ig] -= esub[ib] * p_ib[ig];
                rn2 += creal(res[ig]) * creal(res[ig]) + cimag(res[ig]) * cimag(res[ig]);
            }
            const double rn = sqrt(rn2);
            if (rn > max_rnrm) max_rnrm = rn;
            if (rn > tol_res && nsub + nadd < max_sub) {
                double complex *wn = V + (size_t)(nsub + nadd) * npw;
                for (int ig = 0; ig < npw; ig++) {
                    double d = kb->ekin[ig] - esub[ib];
                    if (fabs(d) < 0.5) d = (d >= 0.0) ? 0.5 : -0.5;
                    wn[ig] = res[ig] / d;
                }
                pw_ortho_append(npw, nsub + nadd, V, wn);
                double wn2 = 0.0;
                for (int ig = 0; ig < npw; ig++) wn2 += creal(wn[ig]) * creal(wn[ig]) + cimag(wn[ig]) * cimag(wn[ig]);
                if (wn2 > 0.5) nadd++;
            }
        }
        if (max_rnrm <= tol_res) break;
        if (nadd > 0) {
            nsub += nadd;
        } else if (nsub > nb) {
            /* Subspace full: restart from converged Ritz vectors */
            for (int ib = 0; ib < nb; ib++)
                memcpy(V + (size_t)ib * npw, psi + (size_t)ib * npw, (size_t)npw * sizeof(double complex));
            nsub = nb;
            ndone = 0;
        } else {
            break;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* ============================================================================
 * Pulay / DIIS Mixing with Kerker Preconditioning in Reciprocal Space
 * ============================================================================ */

static int pw_solve_linear(int n, double *A, double *b) {
    for (int i = 0; i < n; i++) {
        int piv = i;
        double mx = fabs(A[i * n + i]);
        for (int r = i + 1; r < n; r++) {
            const double v = fabs(A[r * n + i]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1.0e-18) return -1;
        if (piv != i) {
            for (int c = i; c < n; c++) {
                const double t = A[i * n + c]; A[i * n + c] = A[piv * n + c]; A[piv * n + c] = t;
            }
            const double tb = b[i]; b[i] = b[piv]; b[piv] = tb;
        }
        const double inv = 1.0 / A[i * n + i];
        for (int r = i + 1; r < n; r++) {
            const double fac = A[r * n + i] * inv;
            for (int c = i; c < n; c++) A[r * n + c] -= fac * A[i * n + c];
            b[r] -= fac * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int c = i + 1; c < n; c++) s -= A[i * n + c] * b[c];
        b[i] = s / A[i * n + i];
    }
    return 0;
}

static void pw_kerker_pulay_mix(int ng, int hist_len, double beta, double q0, const double *g2_grid,
    double complex *rho_g_hist, double complex *res_g_hist, double complex *rho_g_out) {
    const int m = hist_len;
    const double q02 = q0 * q0;
    if (m <= 1) {
        const double complex *rg = rho_g_hist;
        const double complex *dg = res_g_hist;
        for (int i = 0; i < ng; i++) {
            const double g2 = g2_grid[i];
            const double w = (g2 > 1.0e-14) ? (beta * g2 / (g2 + q02)) : beta;
            rho_g_out[i] = rg[i] + w * dg[i];
        }
        return;
    }
    const gdft_mark mk = gdft_arena_mark();
    const int dim = m + 1;
    double *B = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)dim * sizeof(double));
    for (int i = 0; i < m; i++) {
        for (int j = i; j < m; j++) {
            double dot = 0.0;
            const double complex *ri = res_g_hist + (size_t)i * ng;
            const double complex *rj = res_g_hist + (size_t)j * ng;
            for (int g = 0; g < ng; g++) dot += creal(conj(ri[g]) * rj[g]);
            B[i * dim + j] = B[j * dim + i] = dot;
        }
        B[i * dim + m] = 1.0;
        B[m * dim + i] = 1.0;
    }
    rhs[m] = 1.0;
    int ok = (B && rhs) ? (pw_solve_linear(dim, B, rhs) == 0) : 0;
    if (!ok) {
        const double complex *rg = rho_g_hist + (size_t)(m - 1) * ng;
        const double complex *dg = res_g_hist + (size_t)(m - 1) * ng;
        for (int i = 0; i < ng; i++) {
            const double g2 = g2_grid[i];
            const double w = (g2 > 1.0e-14) ? (beta * g2 / (g2 + q02)) : beta;
            rho_g_out[i] = rg[i] + w * dg[i];
        }
        gdft_arena_free(mk);
        return;
    }
    memset(rho_g_out, 0, (size_t)ng * sizeof(double complex));
    for (int i = 0; i < m; i++) {
        const double ci = rhs[i];
        const double complex *rg = rho_g_hist + (size_t)i * ng;
        const double complex *dg = res_g_hist + (size_t)i * ng;
        for (int g = 0; g < ng; g++) {
            const double g2 = g2_grid[g];
            const double w = (g2 > 1.0e-14) ? (beta * g2 / (g2 + q02)) : beta;
            rho_g_out[g] += ci * (rg[g] + w * dg[g]);
        }
    }
    gdft_arena_free(mk);
}

/* ============================================================================
 * Effective Potential (Local + Hartree + LDA/PBE XC) and Stress Evaluation
 * ============================================================================ */

static void pw_eval_pot_xc(int nx, int ny, int nz, double vol, int xc_kind,
    const double *gvec_grid, const double *g2_grid, const int *nyq_mask,
    const double *v_ion_r, const double *rho_r, const double complex *rho_g,
    double *v_eff_r, double *e_h_out, double *e_xc_out, double *e_loc_out,
    double stress_h[9], double stress_xc[9], double complex *cbuf, double complex *fft_work) {
    GDFT_SPAN_STAGE(sp_xc, "pw", "xc");
    const int ng = nx * ny * nz;
    const double dvol = vol / (double)ng;
    /* Hartree in G-space */
    double e_h = 0.0;
    if (stress_h) memset(stress_h, 0, 9 * sizeof(double));
    cbuf[0] = 0.0;
    for (int g = 1; g < ng; g++) {
        const double g2 = g2_grid[g];
        if (g2 > 1.0e-14) {
            const double pref = 4.0 * _PW_PI / g2;
            const double n2 = creal(rho_g[g]) * creal(rho_g[g]) + cimag(rho_g[g]) * cimag(rho_g[g]);
            e_h += 0.5 * vol * pref * n2;
            cbuf[g] = pref * rho_g[g];
            if (stress_h) {
                const double *gv = gvec_grid + 3 * g;
                const double fac = 0.5 * pref * n2;
                for (int al = 0; al < 3; al++)
                    for (int be = 0; be < 3; be++)
                        stress_h[3 * al + be] += fac * (2.0 * gv[al] * gv[be] / g2 - (al == be ? 1.0 : 0.0));
            }
        } else {
            cbuf[g] = 0.0;
        }
    }
    pw_fft3d(nx, ny, nz, cbuf, +1, fft_work);
    double e_loc = 0.0;
    for (int r = 0; r < ng; r++) {
        v_eff_r[r] = v_ion_r[r] + (double)ng * creal(cbuf[r]);
        e_loc += dvol * v_ion_r[r] * rho_r[r];
    }
    *e_h_out = e_h;
    *e_loc_out = e_loc;

    /* Exchange-correlation */
    double e_xc = 0.0;
    if (stress_xc) memset(stress_xc, 0, 9 * sizeof(double));
    if (xc_kind == GDFT_PW_XC_LDA) {
        double s_iso = 0.0;
        for (int r = 0; r < ng; r++) {
            double eps_pt = 0.0, v_pt = 0.0;
            pw_lda_pw92_pt(rho_r[r], &eps_pt, &v_pt);
            e_xc += dvol * rho_r[r] * eps_pt;
            v_eff_r[r] += v_pt;
            s_iso += (eps_pt - v_pt) * rho_r[r];
        }
        if (stress_xc) {
            const double sv = s_iso / (double)ng;
            stress_xc[0] = stress_xc[4] = stress_xc[8] = sv;
        }
    } else if (xc_kind == GDFT_PW_XC_PBE) {
        const gdft_mark mk = gdft_arena_mark();
        double *gr_r = gdft_take((size_t)(3 * ng) * sizeof(double));
        double *vsig_r = gdft_take((size_t)ng * sizeof(double));
        for (int d = 0; d < 3; d++) {
            for (int g = 0; g < ng; g++)
                cbuf[g] = nyq_mask[g] ? 0.0 : (I * gvec_grid[3 * g + d] * rho_g[g]);
            pw_fft3d(nx, ny, nz, cbuf, +1, fft_work);
            for (int r = 0; r < ng; r++) gr_r[3 * r + d] = (double)ng * creal(cbuf[r]);
        }
        double s_iso = 0.0;
        for (int r = 0; r < ng; r++) {
            const double gx = gr_r[3 * r + 0], gy = gr_r[3 * r + 1], gz = gr_r[3 * r + 2];
            const double sig = gx * gx + gy * gy + gz * gz;
            double eps_pt = 0.0, vr_pt = 0.0, vs_pt = 0.0;
            pw_pbe_pt(rho_r[r], sig, &eps_pt, &vr_pt, &vs_pt);
            e_xc += dvol * rho_r[r] * eps_pt;
            v_eff_r[r] += vr_pt;
            vsig_r[r] = vs_pt;
            s_iso += (eps_pt - vr_pt) * rho_r[r] - 2.0 * vs_pt * sig;
            if (stress_xc) {
                const double gv[3] = { gx, gy, gz };
                const double fac = -2.0 * vs_pt / (double)ng;
                for (int al = 0; al < 3; al++)
                    for (int be = 0; be < 3; be++)
                        stress_xc[3 * al + be] += fac * gv[al] * gv[be];
            }
        }
        if (stress_xc) {
            const double sv = s_iso / (double)ng;
            stress_xc[0] += sv;
            stress_xc[4] += sv;
            stress_xc[8] += sv;
        }
        /* Add GGA potential divergence: -div(2 * vsig * grad rho) via FFT */
        double complex *div_g = gdft_take_zeros((size_t)ng * sizeof(double complex));
        for (int d = 0; d < 3; d++) {
            for (int r = 0; r < ng; r++) cbuf[r] = 2.0 * vsig_r[r] * gr_r[3 * r + d];
            pw_fft3d(nx, ny, nz, cbuf, -1, fft_work);
            for (int g = 0; g < ng; g++)
                if (!nyq_mask[g]) div_g[g] += I * gvec_grid[3 * g + d] * cbuf[g];
        }
        pw_fft3d(nx, ny, nz, div_g, +1, fft_work);
        for (int r = 0; r < ng; r++) v_eff_r[r] -= creal(div_g[r]);
        gdft_arena_free(mk);
    }
    *e_xc_out = e_xc;
}

/* ============================================================================
 * Plane-Wave Basis & K-Point Mesh Setup
 * ============================================================================ */

static void pw_build_ggrid(int nx, int ny, int nz, const double b[9],
    double *gvec, double *g2, int *nyq_mask) {
    for (int ix = 0; ix < nx; ix++) {
        const int mx = (ix <= nx / 2) ? ix : ix - nx;
        const int nx_nyq = ((nx % 2 == 0) && ix == nx / 2);
        for (int iy = 0; iy < ny; iy++) {
            const int my = (iy <= ny / 2) ? iy : iy - ny;
            const int ny_nyq = ((ny % 2 == 0) && iy == ny / 2);
            for (int iz = 0; iz < nz; iz++) {
                const int mz = (iz <= nz / 2) ? iz : iz - nz;
                const int nz_nyq = ((nz % 2 == 0) && iz == nz / 2);
                const int idx = (ix * ny + iy) * nz + iz;
                const double gx = mx * b[0] + my * b[3] + mz * b[6];
                const double gy = mx * b[1] + my * b[4] + mz * b[7];
                const double gz = mx * b[2] + my * b[5] + mz * b[8];
                gvec[3 * idx + 0] = gx;
                gvec[3 * idx + 1] = gy;
                gvec[3 * idx + 2] = gz;
                g2[idx] = gx * gx + gy * gy + gz * gz;
                nyq_mask[idx] = (nx_nyq || ny_nyq || nz_nyq) ? 1 : 0;
            }
        }
    }
}

static int pw_build_kbasis(int nx, int ny, int nz, const double *gvec, const double kcart[3],
    double ecut, pw_kbasis_t *kb) {
    const int ng = nx * ny * nz;
    kb->nx = nx; kb->ny = ny; kb->nz = nz; kb->ngrid = ng;
    int cnt = 0;
    for (int g = 0; g < ng; g++) {
        const double kx = kcart[0] + gvec[3 * g + 0];
        const double ky = kcart[1] + gvec[3 * g + 1];
        const double kz = kcart[2] + gvec[3 * g + 2];
        if (0.5 * (kx * kx + ky * ky + kz * kz) <= ecut + 1.0e-12) cnt++;
    }
    if (cnt <= 0) return -1;
    kb->npw = cnt;
    kb->g_idx = gdft_take((size_t)cnt * sizeof(int));
    kb->ekin = gdft_take((size_t)cnt * sizeof(double));
    kb->kpg = gdft_take((size_t)(3 * cnt) * sizeof(double));
    if (!kb->g_idx || !kb->ekin || !kb->kpg) return -1;
    int p = 0;
    for (int g = 0; g < ng; g++) {
        const double kx = kcart[0] + gvec[3 * g + 0];
        const double ky = kcart[1] + gvec[3 * g + 1];
        const double kz = kcart[2] + gvec[3 * g + 2];
        const double ek = 0.5 * (kx * kx + ky * ky + kz * kz);
        if (ek <= ecut + 1.0e-12) {
            kb->g_idx[p] = g;
            kb->ekin[p] = ek;
            kb->kpg[3 * p + 0] = kx;
            kb->kpg[3 * p + 1] = ky;
            kb->kpg[3 * p + 2] = kz;
            p++;
        }
    }
    /* Sort plane waves by ascending kinetic energy so initial trial states are exact free-electron states */
    for (int i = 1; i < cnt; i++) {
        const double ke = kb->ekin[i];
        const int gi = kb->g_idx[i];
        const double k0 = kb->kpg[3 * i + 0], k1 = kb->kpg[3 * i + 1], k2 = kb->kpg[3 * i + 2];
        int j = i - 1;
        while (j >= 0 && kb->ekin[j] > ke) {
            kb->ekin[j + 1] = kb->ekin[j];
            kb->g_idx[j + 1] = kb->g_idx[j];
            kb->kpg[3 * (j + 1) + 0] = kb->kpg[3 * j + 0];
            kb->kpg[3 * (j + 1) + 1] = kb->kpg[3 * j + 1];
            kb->kpg[3 * (j + 1) + 2] = kb->kpg[3 * j + 2];
            j--;
        }
        kb->ekin[j + 1] = ke;
        kb->g_idx[j + 1] = gi;
        kb->kpg[3 * (j + 1) + 0] = k0;
        kb->kpg[3 * (j + 1) + 1] = k1;
        kb->kpg[3 * (j + 1) + 2] = k2;
    }
    return 0;
}

/* ============================================================================
 * Analytic Hellmann-Feynman Forces & Local Pseudopotential Stress
 * ============================================================================ */

static void pw_eval_loc_force_stress(int natm, int ng, double vol, const double *xyz,
    const pw_gth_t *gth, const double *gvec, const double *g2, const double complex *rho_g,
    double *forces, double stress_loc[9]) {
    if (natm <= 0) return;
    if (forces) {
        GDFT_SPAN_STAGE(sp_f, "pw", "force");
        for (int i = 0; i < natm; i++) {
            double fx = 0.0, fy = 0.0, fz = 0.0;
            const double rx = xyz[3 * i + 0], ry = xyz[3 * i + 1], rz = xyz[3 * i + 2];
            for (int g = 1; g < ng; g++) {
                const double vl = pw_vloc_g(&gth[i], vol, g2[g], NULL);
                const double gr = gvec[3 * g + 0] * rx + gvec[3 * g + 1] * ry + gvec[3 * g + 2] * rz;
                const double complex prod = conj(rho_g[g]) * (cos(gr) - I * sin(gr));
                const double im_p = cimag(prod);
                const double fac = -vol * vl * im_p;
                fx += fac * gvec[3 * g + 0];
                fy += fac * gvec[3 * g + 1];
                fz += fac * gvec[3 * g + 2];
            }
            forces[3 * i + 0] += fx;
            forces[3 * i + 1] += fy;
            forces[3 * i + 2] += fz;
        }
    }
    if (stress_loc) {
        GDFT_SPAN_STAGE(sp_s, "pw", "stress");
        memset(stress_loc, 0, 9 * sizeof(double));
        for (int g = 0; g < ng; g++) {
            const double gx = gvec[3 * g + 0], gy = gvec[3 * g + 1], gz = gvec[3 * g + 2];
            const double gv[3] = { gx, gy, gz };
            double re_v = 0.0, re_dv = 0.0;
            for (int i = 0; i < natm; i++) {
                double dv_vol = 0.0;
                const double vl = pw_vloc_g(&gth[i], vol, g2[g], &dv_vol);
                const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                const double re_p = creal(conj(rho_g[g]) * (cos(gr) - I * sin(gr)));
                re_v += re_p * vl;
                re_dv += re_p * (dv_vol / vol);
            }
            for (int al = 0; al < 3; al++)
                for (int be = 0; be < 3; be++)
                    stress_loc[3 * al + be] -= re_v * (al == be ? 1.0 : 0.0) + 2.0 * gv[al] * gv[be] * re_dv;
        }
    }
}

/* ============================================================================
 * Public Plane-Wave DFT Driver Helpers
 * ============================================================================ */

static void pw_setup_kpts(const gdft_pw_cfg *cfg, const double b[9], int nk, double *kcart, double *kwgt) {
    if (cfg->nk_explicit > 0 && cfg->kpts_frac) {
        double wsum = 0.0;
        for (int ik = 0; ik < nk; ik++) {
            const double f0 = cfg->kpts_frac[3 * ik + 0];
            const double f1 = cfg->kpts_frac[3 * ik + 1];
            const double f2 = cfg->kpts_frac[3 * ik + 2];
            for (int d = 0; d < 3; d++) kcart[3 * ik + d] = f0 * b[d] + f1 * b[3 + d] + f2 * b[6 + d];
            kwgt[ik] = cfg->kpts_wgt ? cfg->kpts_wgt[ik] : (1.0 / (double)nk);
            wsum += kwgt[ik];
        }
        if (wsum > 1.0e-15) for (int ik = 0; ik < nk; ik++) kwgt[ik] /= wsum;
    } else {
        const int n0 = cfg->nk[0] > 0 ? cfg->nk[0] : 1;
        const int n1 = cfg->nk[1] > 0 ? cfg->nk[1] : 1;
        const int n2 = cfg->nk[2] > 0 ? cfg->nk[2] : 1;
        int ik = 0;
        for (int i0 = 0; i0 < n0; i0++)
            for (int i1 = 0; i1 < n1; i1++)
                for (int i2 = 0; i2 < n2; i2++, ik++) {
                    const double f0 = (double)i0 / (double)n0;
                    const double f1 = (double)i1 / (double)n1;
                    const double f2 = (double)i2 / (double)n2;
                    for (int d = 0; d < 3; d++) kcart[3 * ik + d] = f0 * b[d] + f1 * b[3 + d] + f2 * b[6 + d];
                    kwgt[ik] = 1.0 / (double)nk;
                }
    }
}

static void pw_build_vion(int natm, int nx, int ny, int nz, double vol, const double *xyz,
    const pw_gth_t *gth, const double *gvec, const double *g2,
    double *v_ion_r, double complex *cbuf, double complex *fft_work) {
    const int ng = nx * ny * nz;
    memset(v_ion_r, 0, (size_t)ng * sizeof(double));
    if (natm <= 0) return;
    for (int g = 0; g < ng; g++) {
        double complex vg = 0.0;
        for (int i = 0; i < natm; i++) {
            const double gr = gvec[3 * g + 0] * xyz[3 * i + 0]
                            + gvec[3 * g + 1] * xyz[3 * i + 1]
                            + gvec[3 * g + 2] * xyz[3 * i + 2];
            vg += (cos(gr) - I * sin(gr)) * pw_vloc_g(&gth[i], vol, g2[g], NULL);
        }
        cbuf[g] = vg;
    }
    pw_fft3d(nx, ny, nz, cbuf, +1, fft_work);
    for (int r = 0; r < ng; r++) v_ion_r[r] = (double)ng * creal(cbuf[r]);
}

static double pw_accum_density(int nk, int nb, int nx, int ny, int nz, double vol,
    const pw_kbasis_t *kbas, const double *kwgt, const double *occ,
    double complex *const *psi_k, double *rho_new_r, double complex *cbuf, double complex *fft_work) {
    const int ng = nx * ny * nz;
    memset(rho_new_r, 0, (size_t)ng * sizeof(double));
    double e_kin = 0.0;
    const double ng_scale = (double)ng * (double)ng / vol;
    for (int ik = 0; ik < nk; ik++) {
        const pw_kbasis_t *kb = &kbas[ik];
        const double wk = kwgt[ik];
        for (int ib = 0; ib < nb; ib++) {
            const double focc = occ[ik * nb + ib];
            if (fabs(focc) < 1.0e-15) continue;
            const double complex *c = psi_k[ik] + (size_t)ib * kb->npw;
            double tk = 0.0;
            memset(cbuf, 0, (size_t)ng * sizeof(double complex));
            for (int ig = 0; ig < kb->npw; ig++) {
                const double c2 = creal(c[ig]) * creal(c[ig]) + cimag(c[ig]) * cimag(c[ig]);
                tk += kb->ekin[ig] * c2;
                cbuf[kb->g_idx[ig]] = c[ig];
            }
            e_kin += wk * focc * tk;
            pw_fft3d(nx, ny, nz, cbuf, +1, fft_work);
            const double wf = wk * focc * ng_scale;
            for (int r = 0; r < ng; r++) {
                const double pr = creal(cbuf[r]), pi = cimag(cbuf[r]);
                rho_new_r[r] += wf * (pr * pr + pi * pi);
            }
        }
    }
    return e_kin;
}

static void pw_eval_kin_stress(int nk, int nb, double vol, const pw_kbasis_t *kbas,
    const double *kwgt, const double *occ, double complex *const *psi_k, double stress_kin[9]) {
    memset(stress_kin, 0, 9 * sizeof(double));
    for (int ik = 0; ik < nk; ik++) {
        const pw_kbasis_t *kb = &kbas[ik];
        const double wk = kwgt[ik];
        for (int ib = 0; ib < nb; ib++) {
            const double focc = occ[ik * nb + ib];
            if (fabs(focc) < 1.0e-15) continue;
            const double complex *c = psi_k[ik] + (size_t)ib * kb->npw;
            const double pref = -(wk * focc) / vol;
            for (int ig = 0; ig < kb->npw; ig++) {
                const double c2 = creal(c[ig]) * creal(c[ig]) + cimag(c[ig]) * cimag(c[ig]);
                const double *kv = kb->kpg + 3 * ig;
                for (int al = 0; al < 3; al++)
                    for (int be = 0; be < 3; be++)
                        stress_kin[3 * al + be] += pref * c2 * kv[al] * kv[be];
            }
        }
    }
}

static void pw_mix_step(int nx, int ny, int nz, int diis_cap, double beta, double q0,
    const double *g2, const double complex *rho_new_g, int *hist_len,
    double complex *rho_hist, double complex *res_hist, double complex *rho_g,
    double *rho_r, double complex *cbuf, double complex *fft_work) {
    const int ng = nx * ny * nz;
    if (*hist_len == diis_cap) {
        memmove(rho_hist, rho_hist + ng, (size_t)(diis_cap - 1) * ng * sizeof(double complex));
        memmove(res_hist, res_hist + ng, (size_t)(diis_cap - 1) * ng * sizeof(double complex));
        *hist_len = diis_cap - 1;
    }
    memcpy(rho_hist + (size_t)(*hist_len) * ng, rho_g, (size_t)ng * sizeof(double complex));
    for (int g = 0; g < ng; g++) res_hist[(size_t)(*hist_len) * ng + g] = rho_new_g[g] - rho_g[g];
    (*hist_len)++;
    pw_kerker_pulay_mix(ng, *hist_len, beta, q0, g2, rho_hist, res_hist, rho_g);
    for (int g = 0; g < ng; g++) cbuf[g] = rho_g[g];
    pw_fft3d(nx, ny, nz, cbuf, +1, fft_work);
    for (int r = 0; r < ng; r++) {
        const double val = (double)ng * creal(cbuf[r]);
        rho_r[r] = (val > 0.0) ? val : 0.0;
    }
}

int gdft_pw_run(const gdft_pw_cfg *cfg, gdft_pw_res *out) {
    GDFT_SPAN_STAGE(sp_pw, "pw", "scf");
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));
    const int natm = cfg->natm;
    if (natm < 0 || (natm > 0 && !cfg->xyz)) return -1;
    const double ecut = (cfg->ecut > 0.0) ? cfg->ecut : 10.0;
    double b[9];
    const double vol = pw_recip_lattice(cfg->lattice, b);
    if (vol <= 0.0) return -1;

    int nfft[3];
    const double gmax = sqrt(2.0 * ecut);
    for (int d = 0; d < 3; d++) {
        if (cfg->nfft[d] > 0) {
            nfft[d] = cfg->nfft[d];
        } else {
            const double an = sqrt(cfg->lattice[3 * d] * cfg->lattice[3 * d]
                + cfg->lattice[3 * d + 1] * cfg->lattice[3 * d + 1]
                + cfg->lattice[3 * d + 2] * cfg->lattice[3 * d + 2]);
            int req = (int)ceil(2.0 * gmax * an / _PW_PI) + 1;
            nfft[d] = pw_next_pow2(req < 8 ? 8 : req);
        }
    }
    const int nx = nfft[0], ny = nfft[1], nz = nfft[2], ng = nx * ny * nz;
    const int nk = (cfg->nk_explicit > 0 && cfg->kpts_frac) ? cfg->nk_explicit
                 : ((cfg->nk[0] > 0 ? cfg->nk[0] : 1) * (cfg->nk[1] > 0 ? cfg->nk[1] : 1) * (cfg->nk[2] > 0 ? cfg->nk[2] : 1));
    const int nth = (cfg->nthreads > 0) ? cfg->nthreads : 1;

    const gdft_mark am = gdft_arena_mark();
    pw_gth_t *gth = natm > 0 ? gdft_take((size_t)natm * sizeof(pw_gth_t)) : NULL;
    double *zv = natm > 0 ? gdft_take((size_t)natm * sizeof(double)) : NULL;
    double zsum = 0.0;
    for (int i = 0; i < natm; i++) {
        gth[i] = pw_gth_default(cfg->z ? cfg->z[i] : 1);
        if (cfg->z_val) gth[i].zv = cfg->z_val[i];
        if (cfg->r_loc) gth[i].rl = cfg->r_loc[i];
        if (cfg->c_loc) memcpy(gth[i].c, cfg->c_loc + 4 * i, 4 * sizeof(double));
        zv[i] = gth[i].zv;
        zsum += zv[i];
    }
    const double nelec = (cfg->nelec > 0.0) ? cfg->nelec : zsum;
    int nb = (cfg->nbands > 0) ? cfg->nbands : ((int)ceil(0.5 * nelec) + 4);
    if (nb < 1) nb = 1;

    double *kcart = gdft_take((size_t)(3 * nk) * sizeof(double));
    double *kwgt = gdft_take((size_t)nk * sizeof(double));
    pw_setup_kpts(cfg, b, nk, kcart, kwgt);

    double *gvec = gdft_take((size_t)(3 * ng) * sizeof(double));
    double *g2 = gdft_take((size_t)ng * sizeof(double));
    int *nyq = gdft_take((size_t)ng * sizeof(int));
    pw_build_ggrid(nx, ny, nz, b, gvec, g2, nyq);

    pw_kbasis_t *kbas = gdft_take((size_t)nk * sizeof(pw_kbasis_t));
    int min_npw = ng;
    for (int ik = 0; ik < nk; ik++) {
        if (pw_build_kbasis(nx, ny, nz, gvec, kcart + 3 * ik, ecut, &kbas[ik]) != 0) {
            gdft_arena_free(am);
            return -1;
        }
        if (kbas[ik].npw < min_npw) min_npw = kbas[ik].npw;
    }
    if (nb > min_npw) nb = min_npw;

    out->nfft[0] = nx; out->nfft[1] = ny; out->nfft[2] = nz;
    out->nk = nk; out->nbands = nb; out->natm = natm; out->volume = vol;
    out->eigvals = calloc((size_t)(nk * nb), sizeof(double));
    out->occ = calloc((size_t)(nk * nb), sizeof(double));
    if (cfg->calc_force && natm > 0) out->forces = calloc((size_t)(3 * natm), sizeof(double));
    if (!out->eigvals || !out->occ || (cfg->calc_force && natm > 0 && !out->forces)) {
        gdft_arena_free(am);
        gdft_pw_res_free(out);
        return -1;
    }

    double complex *cbuf = gdft_take((size_t)ng * sizeof(double complex));
    double complex *fft_work = gdft_take(pw_fft_work_len(nx, ny, nz) * sizeof(double complex));
    double *v_ion_r = gdft_take_zeros((size_t)ng * sizeof(double));
    pw_build_vion(natm, nx, ny, nz, vol, cfg->xyz, gth, gvec, g2, v_ion_r, cbuf, fft_work);

    double stress_ew[9] = { 0 };
    out->e_ewald = pw_ewald_3d(natm, zv, cfg->xyz, cfg->lattice, b, vol,
        cfg->calc_force ? out->forces : NULL, cfg->calc_stress ? stress_ew : NULL);

    double complex **psi_k = gdft_take((size_t)nk * sizeof(double complex *));
    for (int ik = 0; ik < nk; ik++) {
        psi_k[ik] = gdft_take_zeros((size_t)nb * kbas[ik].npw * sizeof(double complex));
        for (int ib = 0; ib < nb; ib++) psi_k[ik][(size_t)ib * kbas[ik].npw + ib] = 1.0;
    }

    double *rho_r = gdft_take((size_t)ng * sizeof(double));
    double *rho_new_r = gdft_take((size_t)ng * sizeof(double));
    double *v_eff_r = gdft_take((size_t)ng * sizeof(double));
    double complex *rho_g = gdft_take_zeros((size_t)ng * sizeof(double complex));
    double complex *rho_new_g = gdft_take_zeros((size_t)ng * sizeof(double complex));
    for (int r = 0; r < ng; r++) rho_r[r] = nelec / vol;
    rho_g[0] = nelec / vol;

    const int max_it = (cfg->max_iter > 0) ? cfg->max_iter : 64;
    const double tol_e = (cfg->tol_e > 0.0) ? cfg->tol_e : 1.0e-10;
    const double tol_rho = (cfg->tol_rho > 0.0) ? cfg->tol_rho : 1.0e-8;
    const double beta = (cfg->mix_beta > 0.0 && cfg->mix_beta <= 1.0) ? cfg->mix_beta : 0.5;
    const double q0 = (cfg->kerker_q0 >= 0.0) ? cfg->kerker_q0 : 0.8;
    const int diis_cap = (cfg->diis_dim > 0) ? cfg->diis_dim : 8;
    double complex *rho_hist = gdft_take((size_t)diis_cap * ng * sizeof(double complex));
    double complex *res_hist = gdft_take((size_t)diis_cap * ng * sizeof(double complex));

    double e_free_prev = 1.0e30, rho_res = 1.0;
    double e_kin = 0.0, e_h = 0.0, e_xc = 0.0, e_loc = 0.0, e_ent = 0.0;
    double stress_h[9] = { 0 }, stress_xc[9] = { 0 };
    int hist_len = 0, conv = 0, it = 0;

    for (it = 0; it < max_it; it++) {
        pw_eval_pot_xc(nx, ny, nz, vol, cfg->xc, gvec, g2, nyq, v_ion_r, rho_r, rho_g,
            v_eff_r, &e_h, &e_xc, &e_loc, NULL, NULL, cbuf, fft_work);
        double dav_tol = (it == 0) ? 1.0e-5 : (0.05 * rho_res);
        if (dav_tol > 1.0e-3) dav_tol = 1.0e-3;
        if (dav_tol < 1.0e-11 || nelec <= 0.0) dav_tol = 1.0e-11;
        {
            GDFT_SPAN_STAGE(sp_diag, "pw", "diag");
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && nk > 1)
#endif
            for (int ik = 0; ik < nk; ik++)
                pw_davidson_k(&kbas[ik], nb, v_eff_r, psi_k[ik], out->eigvals + (size_t)ik * nb, dav_tol);
        }
        if (nelec > 0.0) {
            out->e_fermi = pw_solve_fermi(nk, nb, kwgt, out->eigvals, nelec, cfg->smear, cfg->sigma,
                out->occ, &e_ent, &out->nelec_calc);
        } else {
            memset(out->occ, 0, (size_t)(nk * nb) * sizeof(double));
            out->e_fermi = out->eigvals[0];
            e_ent = 0.0;
            out->nelec_calc = 0.0;
        }
        e_kin = pw_accum_density(nk, nb, nx, ny, nz, vol, kbas, kwgt, out->occ, psi_k, rho_new_r, cbuf, fft_work);
        for (int r = 0; r < ng; r++) cbuf[r] = rho_new_r[r];
        pw_fft3d(nx, ny, nz, cbuf, -1, fft_work);
        const double inv_ng = 1.0 / (double)ng;
        double dr2 = 0.0;
        for (int g = 0; g < ng; g++) {
            rho_new_g[g] = cbuf[g] * inv_ng;
            const double complex d = rho_new_g[g] - rho_g[g];
            dr2 += creal(d) * creal(d) + cimag(d) * cimag(d);
        }
        rho_res = sqrt(vol * dr2);

        pw_eval_pot_xc(nx, ny, nz, vol, cfg->xc, gvec, g2, nyq, v_ion_r, rho_new_r, rho_new_g,
            v_eff_r, &e_h, &e_xc, &e_loc, NULL, NULL, cbuf, fft_work);
        const double e_free = e_kin + e_h + e_xc + e_loc + out->e_ewald + e_ent;
        const double de = fabs(e_free - e_free_prev);
        e_free_prev = e_free;
        if (rho_res < tol_rho && (it == 0 ? (rho_res < 1.0e-12) : (de < tol_e))) {
            memcpy(rho_r, rho_new_r, (size_t)ng * sizeof(double));
            memcpy(rho_g, rho_new_g, (size_t)ng * sizeof(double complex));
            conv = 1;
            it++;
            break;
        }
        pw_mix_step(nx, ny, nz, diis_cap, beta, q0, g2, rho_new_g, &hist_len, rho_hist, res_hist, rho_g, rho_r, cbuf, fft_work);
    }

    pw_eval_pot_xc(nx, ny, nz, vol, cfg->xc, gvec, g2, nyq, v_ion_r, rho_r, rho_g,
        v_eff_r, &e_h, &e_xc, &e_loc, cfg->calc_stress ? stress_h : NULL,
        cfg->calc_stress ? stress_xc : NULL, cbuf, fft_work);
    double stress_loc[9] = { 0 };
    if (cfg->calc_force || cfg->calc_stress)
        pw_eval_loc_force_stress(natm, ng, vol, cfg->xyz, gth, gvec, g2, rho_g,
            cfg->calc_force ? out->forces : NULL, cfg->calc_stress ? stress_loc : NULL);
    if (cfg->calc_stress) {
        double stress_kin[9];
        pw_eval_kin_stress(nk, nb, vol, kbas, kwgt, out->occ, psi_k, stress_kin);
        for (int i = 0; i < 9; i++)
            out->stress[i] = stress_kin[i] + stress_h[i] + stress_xc[i] + stress_loc[i] + stress_ew[i];
        for (int al = 0; al < 3; al++)
            for (int be = al + 1; be < 3; be++) {
                const double avg = 0.5 * (out->stress[3 * al + be] + out->stress[3 * be + al]);
                out->stress[3 * al + be] = out->stress[3 * be + al] = avg;
            }
    }

    out->converged = conv;
    out->iters = it;
    out->e_kin = e_kin;
    out->e_hartree = e_h;
    out->e_xc = e_xc;
    out->e_loc = e_loc;
    out->e_ent = e_ent;
    out->e_tot = e_kin + e_h + e_xc + e_loc + out->e_ewald;
    out->e_free = out->e_tot + e_ent;
    out->rho_res = rho_res;
    gdft_arena_free(am);
    return 0;
}
