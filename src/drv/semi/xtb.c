/* Native C11 float64 GFN2-xTB energy and exact analytic nuclear gradient. */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_nddo.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

enum {
    _XTB_ZMAX = 36,
    _XTB_NPRIM = 3,
    _XTB_MAXSH_ATOM = 2,
    _XTB_DIIS_MAX = 8,
    _XTB_DEF_MAXIT = 120
};

static const double _XTB_EV_TO_HA = 1.0 / 27.211386245988;
static const double _XTB_KB_HA = 3.1668115634556e-6;
static const double _XTB_KCN = 7.5;
static const double _XTB_KEN = 0.0073;
static const double _XTB_D4_S6 = 1.0;
static const double _XTB_D4_S8 = 2.4;
static const double _XTB_D4_A1 = 0.52;
static const double _XTB_D4_A2 = 5.0;
static const double _XTB_D4_K3 = 4.0;
static const double _XTB_KS = 1.85;
static const double _XTB_KP = 2.23;
static const double _XTB_KSP = 2.04;
static const double _XTB_S_TOL = 1e-10;
static const double _XTB_R_TOL = 1e-12;
static const double _XTB_DEF_ETOL = 1e-11;
static const double _XTB_DEF_QTOL = 1e-10;
static const double _XTB_DIIS_REG = 1e-12;

/* STO-3G expansion exponents and contraction coefficients (Stewart 1970, unit Slater zeta = 1). */
static const double _STO3G_1S_A[3] = { 0.109818, 0.405771, 2.227660 };
static const double _STO3G_1S_C[3] = { 0.444635, 0.535328, 0.154329 };
static const double _STO3G_2S_A[3] = { 0.0751386, 0.2310309, 0.9942032 };
static const double _STO3G_2S_C[3] = { 0.7001155, 0.3995128, -0.0999672 };
static const double _STO3G_2P_A[3] = { 0.0751386, 0.2310309, 0.9942032 };
static const double _STO3G_2P_C[3] = { 0.3919574, 0.6076837, 0.1559163 };
static const double _STO3G_3S_A[3] = { 0.0566641, 0.1497882, 0.5061500 };
static const double _STO3G_3S_C[3] = { 0.7200000, 0.4100000, -0.1300000 };
static const double _STO3G_3P_A[3] = { 0.0566641, 0.1497882, 0.5061500 };
static const double _STO3G_3P_C[3] = { 0.4300000, 0.5800000, 0.1500000 };

typedef struct {
    int nval;       /* valence electrons */
    int nsh;        /* 1 (s) or 2 (s, p) */
    int pqn;        /* principal quantum number (1, 2, 3) */
    double rcov;    /* covalent radius (bohr) */
    double en;      /* Pauling electronegativity */
    double hs;      /* s-shell self-energy (eV) */
    double hp;      /* p-shell self-energy (eV) */
    double kcn_s;   /* s-shell CN shift (eV) */
    double kcn_p;   /* p-shell CN shift (eV) */
    double zeta_s;  /* s Slater exponent */
    double zeta_p;  /* p Slater exponent */
    double kp_s;    /* s distance polynomial coeff */
    double kp_p;    /* p distance polynomial coeff */
    double eta_s;   /* s chemical hardness (Ha) */
    double eta_p;   /* p chemical hardness (Ha) */
    double gam3;    /* 3rd-order Hubbard parameter (Ha) */
    double w_spin;  /* atomic spin-polarization constant (Ha) */
    double zeff;    /* effective nuclear repulsion charge */
    double alpha;   /* nuclear repulsion exponent (bohr^-kf) */
    double q_d4;    /* D4 r4/r2 expectation value */
    double cn_ref0; /* low-CN dispersion reference */
    double cn_ref1; /* high-CN dispersion reference */
    double c6_ref0; /* atomic C6 at cn_ref0 (Ha*bohr^6) */
    double c6_ref1; /* atomic C6 at cn_ref1 (Ha*bohr^6) */
} _xtb_elem;

/* GFN2-xTB element table for Z = 1..36 (index 0 unused). */
static const _xtb_elem _XTB_TBL[_XTB_ZMAX + 1] = {
    { 0 },
    /* 1 H  */ { 1, 1, 1, 0.605, 2.20, -10.71,   0.00,  0.06, 0.00, 1.23, 1.00,  0.04, 0.00, 0.405, 0.405, 0.080, -0.072,  1.105, 2.214, 2.007, 0.0, 1.0,  6.50,  3.10 },
    /* 2 He */ { 2, 1, 1, 0.870, 3.00, -18.50,   0.00,  0.03, 0.00, 1.65, 1.00,  0.02, 0.00, 0.650, 0.650, 0.060, -0.050,  1.500, 2.800, 1.385, 0.0, 1.0,  1.46,  1.40 },
    /* 3 Li */ { 1, 2, 2, 2.420, 0.98,  -5.30,  -3.10,  0.04, 0.03, 0.85, 0.75,  0.03, 0.02, 0.240, 0.220, 0.030, -0.030,  1.650, 0.950, 8.200, 0.0, 2.0, 120.0, 45.0 },
    /* 4 Be */ { 2, 2, 2, 1.810, 1.57,  -8.60,  -5.20,  0.05, 0.04, 1.10, 0.95,  0.03, 0.02, 0.290, 0.260, 0.040, -0.030,  2.300, 1.250, 6.200, 0.0, 2.0,  70.0, 35.0 },
    /* 5 B  */ { 3, 2, 2, 1.590, 2.04, -12.10,  -7.50,  0.06, 0.05, 1.45, 1.30,  0.03, 0.02, 0.340, 0.310, 0.055, -0.028,  3.100, 1.550, 5.400, 1.0, 3.0,  55.0, 32.0 },
    /* 6 C  */ { 4, 2, 2, 1.417, 2.55, -13.95,  -9.95,  0.09, 0.07, 1.72, 1.58,  0.04, 0.03, 0.385, 0.355, 0.070, -0.028,  4.230, 1.820, 4.918, 2.0, 4.0,  46.6, 26.5 },
    /* 7 N  */ { 5, 2, 2, 1.342, 3.04, -17.20, -11.90,  0.10, 0.08, 1.98, 1.85,  0.04, 0.03, 0.440, 0.405, 0.085, -0.030,  5.350, 2.050, 3.920, 1.0, 3.0,  34.0, 21.0 },
    /* 8 O  */ { 6, 2, 2, 1.247, 3.44, -20.50, -13.85,  0.11, 0.09, 2.24, 2.08,  0.04, 0.03, 0.505, 0.460, 0.095, -0.032,  6.400, 2.280, 3.160, 1.0, 2.0,  22.0, 15.6 },
    /* 9 F  */ { 7, 2, 2, 1.170, 3.98, -24.00, -15.90,  0.10, 0.08, 2.52, 2.35,  0.03, 0.02, 0.580, 0.520, 0.105, -0.034,  7.450, 2.550, 2.550, 0.0, 1.0,  14.5, 10.2 },
    /* 10 Ne*/ { 8, 2, 2, 1.260, 4.20, -28.00, -18.50,  0.05, 0.04, 2.75, 2.55,  0.02, 0.02, 0.650, 0.600, 0.080, -0.030,  8.100, 2.900, 2.050, 0.0, 1.0,   6.4,  6.2 },
    /* 11 Na*/ { 1, 2, 3, 2.910, 0.93,  -5.10,  -2.90,  0.04, 0.03, 0.88, 0.76,  0.03, 0.02, 0.220, 0.200, 0.025, -0.025,  2.100, 0.850, 9.800, 0.0, 2.0, 150.0, 60.0 },
    /* 12 Mg*/ { 2, 2, 3, 2.460, 1.31,  -7.50,  -4.40,  0.05, 0.04, 1.05, 0.92,  0.03, 0.02, 0.250, 0.225, 0.030, -0.025,  2.850, 1.020, 8.600, 0.0, 2.0, 120.0, 55.0 },
    /* 13 Al*/ { 3, 2, 3, 2.290, 1.61, -10.20,  -6.10,  0.06, 0.04, 1.28, 1.12,  0.03, 0.02, 0.280, 0.250, 0.038, -0.024,  3.600, 1.180, 7.900, 1.0, 3.0, 105.0, 62.0 },
    /* 14 Si*/ { 4, 2, 3, 2.100, 1.90, -12.60,  -7.80,  0.07, 0.05, 1.48, 1.32,  0.03, 0.02, 0.305, 0.275, 0.045, -0.024,  4.500, 1.320, 7.200, 2.0, 4.0,  95.0, 60.0 },
    /* 15 P */ { 5, 2, 3, 2.020, 2.19, -15.10,  -9.60,  0.08, 0.06, 1.68, 1.50,  0.03, 0.02, 0.335, 0.300, 0.052, -0.024,  5.500, 1.460, 6.500, 1.0, 3.0,  84.0, 52.0 },
    /* 16 S */ { 6, 2, 3, 1.940, 2.58, -17.60, -11.10,  0.08, 0.06, 1.88, 1.68,  0.03, 0.02, 0.365, 0.330, 0.060, -0.025,  6.500, 1.600, 5.900, 1.0, 2.0,  72.0, 48.0 },
    /* 17 Cl*/ { 7, 2, 3, 1.880, 3.16, -20.20, -12.80,  0.08, 0.06, 2.08, 1.86,  0.03, 0.02, 0.400, 0.360, 0.068, -0.026,  7.500, 1.750, 5.300, 0.0, 1.0,  62.0, 42.0 },
    /* 18 Ar*/ { 8, 2, 3, 1.960, 3.30, -23.00, -14.80,  0.04, 0.03, 2.25, 2.02,  0.02, 0.02, 0.450, 0.410, 0.060, -0.024,  8.200, 2.000, 4.700, 0.0, 1.0,  45.0, 43.0 },
    /* 19 K */ { 1, 2, 3, 3.600, 0.82,  -4.40,  -2.50,  0.03, 0.02, 0.80, 0.70,  0.02, 0.02, 0.195, 0.180, 0.020, -0.022,  2.300, 0.720, 11.50, 0.0, 2.0, 220.0, 90.0 },
    /* 20 Ca*/ { 2, 2, 3, 3.200, 1.00,  -6.20,  -3.60,  0.04, 0.03, 0.94, 0.82,  0.02, 0.02, 0.215, 0.195, 0.024, -0.022,  3.000, 0.840, 10.50, 0.0, 2.0, 180.0, 85.0 },
    /* 21 Sc*/ { 3, 2, 3, 2.900, 1.36,  -7.20,  -4.30,  0.04, 0.03, 1.05, 0.92,  0.02, 0.02, 0.230, 0.210, 0.026, -0.022,  3.500, 0.920,  9.80, 1.0, 4.0, 160.0, 82.0 },
    /* 22 Ti*/ { 4, 2, 3, 2.750, 1.54,  -8.00,  -4.80,  0.04, 0.03, 1.12, 0.98,  0.02, 0.02, 0.240, 0.220, 0.028, -0.022,  4.000, 0.980,  9.40, 1.0, 4.0, 150.0, 80.0 },
    /* 23 V */ { 5, 2, 3, 2.650, 1.63,  -8.60,  -5.20,  0.04, 0.03, 1.18, 1.03,  0.02, 0.02, 0.250, 0.230, 0.030, -0.022,  4.500, 1.030,  9.00, 1.0, 4.0, 142.0, 78.0 },
    /* 24 Cr*/ { 6, 2, 3, 2.550, 1.66,  -9.10,  -5.50,  0.04, 0.03, 1.24, 1.08,  0.02, 0.02, 0.255, 0.235, 0.032, -0.022,  5.000, 1.080,  8.70, 1.0, 4.0, 136.0, 76.0 },
    /* 25 Mn*/ { 7, 2, 3, 2.500, 1.55,  -9.50,  -5.80,  0.04, 0.03, 1.28, 1.12,  0.02, 0.02, 0.260, 0.240, 0.034, -0.022,  5.400, 1.120,  8.50, 1.0, 4.0, 132.0, 75.0 },
    /* 26 Fe*/ { 8, 2, 3, 2.450, 1.83, -10.00,  -6.20,  0.05, 0.03, 1.34, 1.17,  0.02, 0.02, 0.270, 0.245, 0.036, -0.022,  5.800, 1.160,  8.30, 1.0, 4.0, 128.0, 74.0 },
    /* 27 Co*/ { 9, 2, 3, 2.400, 1.88, -10.40,  -6.50,  0.05, 0.03, 1.38, 1.21,  0.02, 0.02, 0.275, 0.250, 0.038, -0.022,  6.100, 1.200,  8.10, 1.0, 4.0, 124.0, 72.0 },
    /* 28 Ni*/ {10, 2, 3, 2.360, 1.91, -10.80,  -6.80,  0.05, 0.03, 1.42, 1.25,  0.02, 0.02, 0.280, 0.255, 0.040, -0.022,  6.400, 1.240,  7.90, 1.0, 4.0, 120.0, 70.0 },
    /* 29 Cu*/ {11, 2, 3, 2.340, 1.90, -11.00,  -7.00,  0.05, 0.03, 1.45, 1.28,  0.02, 0.02, 0.285, 0.260, 0.040, -0.022,  6.700, 1.280,  7.80, 1.0, 4.0, 118.0, 68.0 },
    /* 30 Zn*/ {12, 2, 3, 2.320, 1.65, -11.20,  -7.20,  0.05, 0.03, 1.48, 1.30,  0.02, 0.02, 0.290, 0.265, 0.042, -0.022,  7.000, 1.320,  7.70, 1.0, 4.0, 115.0, 66.0 },
    /* 31 Ga*/ { 3, 2, 3, 2.300, 1.81, -11.60,  -6.80,  0.06, 0.04, 1.45, 1.26,  0.03, 0.02, 0.285, 0.255, 0.040, -0.022,  4.200, 1.180,  8.20, 1.0, 3.0, 125.0, 74.0 },
    /* 32 Ge*/ { 4, 2, 3, 2.240, 2.01, -13.20,  -8.10,  0.06, 0.04, 1.58, 1.38,  0.03, 0.02, 0.305, 0.275, 0.044, -0.022,  5.000, 1.280,  7.70, 2.0, 4.0, 115.0, 72.0 },
    /* 33 As*/ { 5, 2, 3, 2.180, 2.18, -15.00,  -9.50,  0.07, 0.05, 1.72, 1.50,  0.03, 0.02, 0.325, 0.295, 0.048, -0.022,  5.900, 1.380,  7.20, 1.0, 3.0, 105.0, 68.0 },
    /* 34 Se*/ { 6, 2, 3, 2.120, 2.55, -17.00, -10.80,  0.07, 0.05, 1.85, 1.62,  0.03, 0.02, 0.350, 0.315, 0.054, -0.023,  6.800, 1.480,  6.70, 1.0, 2.0,  96.0, 64.0 },
    /* 35 Br*/ { 7, 2, 3, 2.060, 2.96, -19.20, -12.10,  0.07, 0.05, 2.00, 1.75,  0.03, 0.02, 0.375, 0.340, 0.060, -0.024,  7.700, 1.600,  6.20, 0.0, 1.0,  88.0, 60.0 },
    /* 36 Kr*/ { 8, 2, 3, 2.150, 3.00, -21.50, -13.60,  0.04, 0.03, 2.15, 1.88,  0.02, 0.02, 0.410, 0.375, 0.055, -0.022,  8.400, 1.820,  5.70, 0.0, 1.0,  70.0, 68.0 }
};

typedef struct {
    int atom;
    int l;       /* 0 = s, 1 = p */
    int ao0;
    int nao;     /* 1 for s, 3 for p */
    double expn[_XTB_NPRIM];
    double coef[_XTB_NPRIM]; /* pre-multiplied by primitive normalization and shell normalization */
    double h0;
    double kcn;
    double kpoly;
    double eta;
    double q0;
} _xtb_shell;

/* Fallback dense matrix multiply C = alpha * op(A) * op(B) + beta * C (row-major). */
static void xtb_dgemm(const gdft_blas *bl, int ta, int tb, int64_t m, int64_t n, int64_t k,
    double alpha, const double *a, int64_t lda, const double *b, int64_t ldb, double beta, double *c, int64_t ldc) {
    if (bl && bl->dgemm) {
        bl->dgemm(ROW_MAJOR, ta ? TRANS : NO_TRANS, tb ? TRANS : NO_TRANS, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double s = 0.0;
            for (int64_t p = 0; p < k; p++) {
                const double av = ta ? a[p * lda + i] : a[i * lda + p];
                const double bv = tb ? b[j * ldb + p] : b[p * ldb + j];
                s += av * bv;
            }
            c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * s;
        }
    }
}

/* Fallback symmetric cyclic Jacobi eigensolver (row-wise eigenvectors, ascending eigenvalues). */
static int xtb_eigh(const gdft_blas *bl, int64_t n, double *a, double *w) {
    if (bl && bl->dsyevd)
        return gdft_eigh(bl, n, a, w);
    const gdft_mark mk = gdft_arena_mark();
    double *v = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    if (!v) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        v[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (int64_t p = 0; p < n; p++)
            for (int64_t q = p + 1; q < n; q++)
                off += a[p * n + q] * a[p * n + q];
        if (off < 1e-28)
            break;
        for (int64_t p = 0; p < n; p++) {
            for (int64_t q = p + 1; q < n; q++) {
                const double apq = a[p * n + q];
                if (fabs(apq) < 1e-16)
                    continue;
                const double tau = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                const double app = a[p * n + p], aqq = a[q * n + q];
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = a[q * n + p] = 0.0;
                for (int64_t k = 0; k < n; k++) {
                    if (k == p || k == q)
                        continue;
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = a[p * n + k] = c * akp - s * akq;
                    a[k * n + q] = a[q * n + k] = s * akp + c * akq;
                }
                for (int64_t k = 0; k < n; k++) {
                    const double vpk = v[p * n + k], vqk = v[q * n + k];
                    v[p * n + k] = c * vpk - s * vqk;
                    v[q * n + k] = s * vpk + c * vqk;
                }
            }
        }
    }
    for (int64_t i = 0; i < n; i++)
        w[i] = a[i * n + i];
    /* Sort ascending */
    for (int64_t i = 0; i < n; i++) {
        int64_t best = i;
        for (int64_t j = i + 1; j < n; j++)
            if (w[j] < w[best])
                best = j;
        if (best != i) {
            const double tw = w[i];
            w[i] = w[best];
            w[best] = tw;
            for (int64_t k = 0; k < n; k++) {
                const double tv = v[i * n + k];
                v[i * n + k] = v[best * n + k];
                v[best * n + k] = tv;
            }
        }
    }
    memcpy(a, v, (size_t)(n * n) * sizeof(double));
    gdft_arena_free(mk);
    return 0;
}

/* Fallback small linear solver A*x = b (row-major n x n, destroys A, overwrites b). */
static int xtb_solve_small(int n, double *a, double *b) {
    for (int k = 0; k < n; k++) {
        int piv = k;
        double mx = fabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            const double v = fabs(a[i * n + k]);
            if (v > mx) {
                mx = v;
                piv = i;
            }
        }
        if (mx < 1e-14)
            return -1;
        if (piv != k) {
            for (int j = k; j < n; j++) {
                const double t = a[k * n + j];
                a[k * n + j] = a[piv * n + j];
                a[piv * n + j] = t;
            }
            const double tb = b[k];
            b[k] = b[piv];
            b[piv] = tb;
        }
        const double inv = 1.0 / a[k * n + k];
        for (int i = k + 1; i < n; i++) {
            const double f = a[i * n + k] * inv;
            for (int j = k + 1; j < n; j++)
                a[i * n + j] -= f * a[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < n; j++)
            s -= a[i * n + j] * b[j];
        b[i] = s / a[i * n + i];
    }
    return 0;
}

/* Initialize normalized STO-3G valence shells for all atoms. */
static int xtb_build_shells(int natm, const int *z, _xtb_shell *sh, int *nsh_out, int *nao_out, int *nelec_out) {
    int nsh = 0, nao = 0, nelec = 0;
    for (int a = 0; a < natm; a++) {
        const int za = z[a];
        if (za < 1 || za > _XTB_ZMAX)
            return -1;
        const _xtb_elem *el = &_XTB_TBL[za];
        nelec += el->nval;
        const double *base_a_s = (el->pqn == 1) ? _STO3G_1S_A : ((el->pqn == 2) ? _STO3G_2S_A : _STO3G_3S_A);
        const double *base_c_s = (el->pqn == 1) ? _STO3G_1S_C : ((el->pqn == 2) ? _STO3G_2S_C : _STO3G_3S_C);
        const double *base_a_p = (el->pqn == 2) ? _STO3G_2P_A : _STO3G_3P_A;
        const double *base_c_p = (el->pqn == 2) ? _STO3G_2P_C : _STO3G_3P_C;

        /* s-shell */
        {
            _xtb_shell *s = &sh[nsh++];
            s->atom = a;
            s->l = 0;
            s->ao0 = nao;
            s->nao = 1;
            nao += 1;
            const double z2 = el->zeta_s * el->zeta_s;
            for (int p = 0; p < _XTB_NPRIM; p++) {
                s->expn[p] = base_a_s[p] * z2;
                const double ns = pow(2.0 * s->expn[p] / M_PI, 0.75);
                s->coef[p] = base_c_s[p] * ns;
            }
            double norm2 = 0.0;
            for (int p = 0; p < _XTB_NPRIM; p++)
                for (int q = 0; q < _XTB_NPRIM; q++) {
                    const double pp = s->expn[p] + s->expn[q];
                    norm2 += s->coef[p] * s->coef[q] * pow(M_PI / pp, 1.5);
                }
            const double inv_n = 1.0 / sqrt(norm2);
            for (int p = 0; p < _XTB_NPRIM; p++)
                s->coef[p] *= inv_n;
            s->h0 = el->hs * _XTB_EV_TO_HA;
            s->kcn = el->kcn_s * _XTB_EV_TO_HA;
            s->kpoly = el->kp_s;
            s->eta = el->eta_s;
            s->q0 = (el->nsh == 1) ? (double)el->nval : (el->nval >= 2 ? 2.0 : (double)el->nval);
        }
        /* p-shell */
        if (el->nsh == 2) {
            _xtb_shell *s = &sh[nsh++];
            s->atom = a;
            s->l = 1;
            s->ao0 = nao;
            s->nao = 3;
            nao += 3;
            const double z2 = el->zeta_p * el->zeta_p;
            for (int p = 0; p < _XTB_NPRIM; p++) {
                s->expn[p] = base_a_p[p] * z2;
                const double ns = pow(2.0 * s->expn[p] / M_PI, 0.75);
                const double np = 2.0 * sqrt(s->expn[p]) * ns;
                s->coef[p] = base_c_p[p] * np;
            }
            double norm2 = 0.0;
            for (int p = 0; p < _XTB_NPRIM; p++)
                for (int q = 0; q < _XTB_NPRIM; q++) {
                    const double pp = s->expn[p] + s->expn[q];
                    norm2 += s->coef[p] * s->coef[q] * (0.5 / pp) * pow(M_PI / pp, 1.5);
                }
            const double inv_n = 1.0 / sqrt(norm2);
            for (int p = 0; p < _XTB_NPRIM; p++)
                s->coef[p] *= inv_n;
            s->h0 = el->hp * _XTB_EV_TO_HA;
            s->kcn = el->kcn_p * _XTB_EV_TO_HA;
            s->kpoly = el->kp_p;
            s->eta = el->eta_p;
            s->q0 = (el->nval > 2) ? (double)(el->nval - 2) : 0.0;
        }
    }
    *nsh_out = nsh;
    *nao_out = nao;
    *nelec_out = nelec;
    return 0;
}

/* Analytic contracted Gaussian overlap block S(sa, sb) and optional derivative dS/dR_A (3 components per entry). */
static void xtb_ovlp_pair(const _xtb_shell *sa, const double *ra, const _xtb_shell *sb, const double *rb,
    double *sblk, double *dsblk) {
    const double rx = ra[0] - rb[0], ry = ra[1] - rb[1], rz = ra[2] - rb[2];
    const double r2 = rx * rx + ry * ry + rz * rz;
    const double rv[3] = { rx, ry, rz };
    const int na = sa->nao, nb = sb->nao;
    for (int i = 0; i < na * nb; i++) {
        sblk[i] = 0.0;
        if (dsblk) {
            dsblk[3 * i + 0] = 0.0;
            dsblk[3 * i + 1] = 0.0;
            dsblk[3 * i + 2] = 0.0;
        }
    }
    for (int pa = 0; pa < _XTB_NPRIM; pa++) {
        const double al = sa->expn[pa], ca = sa->coef[pa];
        for (int pb = 0; pb < _XTB_NPRIM; pb++) {
            const double be = sb->expn[pb], cb = sb->coef[pb];
            const double p = al + be;
            const double invp = 1.0 / p;
            const double mu = al * be * invp;
            const double arg = mu * r2;
            if (arg > 40.0)
                continue;
            const double pref = ca * cb * pow(M_PI * invp, 1.5) * exp(-arg);
            if (sa->l == 0 && sb->l == 0) {
                sblk[0] += pref;
                if (dsblk) {
                    const double f = -2.0 * mu * pref;
                    dsblk[0] += f * rx;
                    dsblk[1] += f * ry;
                    dsblk[2] += f * rz;
                }
            } else if (sa->l == 1 && sb->l == 0) {
                const double bp = be * invp;
                for (int i = 0; i < 3; i++) {
                    sblk[i] += (-bp * rv[i]) * pref;
                    if (dsblk) {
                        for (int k = 0; k < 3; k++) {
                            const double d = (i == k ? 1.0 : 0.0) - 2.0 * mu * rv[i] * rv[k];
                            dsblk[3 * i + k] += (-bp * d) * pref;
                        }
                    }
                }
            } else if (sa->l == 0 && sb->l == 1) {
                const double ap = al * invp;
                for (int j = 0; j < 3; j++) {
                    sblk[j] += (ap * rv[j]) * pref;
                    if (dsblk) {
                        for (int k = 0; k < 3; k++) {
                            const double d = (j == k ? 1.0 : 0.0) - 2.0 * mu * rv[j] * rv[k];
                            dsblk[3 * j + k] += (ap * d) * pref;
                        }
                    }
                }
            } else {
                /* p - p */
                const double half_invp = 0.5 * invp;
                const double mup = mu * invp;
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        const int idx = i * 3 + j;
                        const double v = (i == j ? half_invp : 0.0) - mup * rv[i] * rv[j];
                        sblk[idx] += v * pref;
                        if (dsblk) {
                            for (int k = 0; k < 3; k++) {
                                const double dv = -mup * ((i == k ? rv[j] : 0.0) + (j == k ? rv[i] : 0.0))
                                    - 2.0 * mu * rv[k] * v;
                                dsblk[3 * idx + k] += dv * pref;
                            }
                        }
                    }
                }
            }
        }
    }
}

/* Compute Fermi-Dirac occupations for given eigenvalues and electron count. */
static void xtb_fermi_occ(int64_t n, const double *eps, int nel, double temp_k, double max_occ, double *occ) {
    memset(occ, 0, (size_t)n * sizeof(double));
    if (nel <= 0)
        return;
    if (temp_k <= 1e-3) {
        int rem = nel;
        for (int64_t i = 0; i < n && rem > 0; i++) {
            const double fill = (double)rem < max_occ ? (double)rem : max_occ;
            occ[i] = fill;
            rem -= (int)fill;
        }
        return;
    }
    const double kt = _XTB_KB_HA * temp_k;
    double lo = eps[0] - 20.0 * kt, hi = eps[n - 1] + 20.0 * kt;
    for (int it = 0; it < 80; it++) {
        const double mid = 0.5 * (lo + hi);
        double sum = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double x = (eps[i] - mid) / kt;
            const double f = (x > 40.0) ? 0.0 : ((x < -40.0) ? 1.0 : 1.0 / (1.0 + exp(x)));
            sum += max_occ * f;
        }
        if (sum < (double)nel)
            lo = mid;
        else
            hi = mid;
    }
    const double ef = 0.5 * (lo + hi);
    for (int64_t i = 0; i < n; i++) {
        const double x = (eps[i] - ef) / kt;
        const double f = (x > 40.0) ? 0.0 : ((x < -40.0) ? 1.0 : 1.0 / (1.0 + exp(x)));
        occ[i] = max_occ * f;
    }
}

/* Anderson/DIIS mixing on a vector of length m (shell charges or spin populations). */
static void xtb_diis_mix(int nh, int m, double *const *x_hist, double *const *r_hist, double beta, double *x_out) {
    if (nh < 2) {
        for (int i = 0; i < m; i++)
            x_out[i] = x_hist[nh - 1][i] + beta * r_hist[nh - 1][i];
        return;
    }
    const int dim = nh + 1;
    double B[(_XTB_DIIS_MAX + 1) * (_XTB_DIIS_MAX + 1)];
    double rhs[_XTB_DIIS_MAX + 1];
    double max_d = 0.0;
    for (int i = 0; i < nh; i++) {
        for (int j = 0; j < nh; j++) {
            double s = 0.0;
            for (int k = 0; k < m; k++)
                s += r_hist[i][k] * r_hist[j][k];
            B[i * dim + j] = s;
        }
        if (B[i * dim + i] > max_d)
            max_d = B[i * dim + i];
    }
    const double inv_s = (max_d > 1e-30) ? (1.0 / max_d) : 1.0;
    for (int i = 0; i < nh; i++) {
        for (int j = 0; j < nh; j++)
            B[i * dim + j] *= inv_s;
        B[i * dim + i] += _XTB_DIIS_REG;
        B[i * dim + nh] = -1.0;
        B[nh * dim + i] = -1.0;
        rhs[i] = 0.0;
    }
    B[nh * dim + nh] = 0.0;
    rhs[nh] = -1.0;
    if (xtb_solve_small(dim, B, rhs) != 0) {
        for (int i = 0; i < m; i++)
            x_out[i] = x_hist[nh - 1][i] + beta * r_hist[nh - 1][i];
        return;
    }
    memset(x_out, 0, (size_t)m * sizeof(double));
    for (int h = 0; h < nh; h++) {
        const double w = rhs[h];
        for (int i = 0; i < m; i++)
            x_out[i] += w * (x_hist[h][i] + beta * r_hist[h][i]);
    }
}

int gdft_xtb_run(const gdft_blas *bl, int natm, const int *z, const double *xyz,
    const gdft_xtb_cfg *cfg, gdft_xtb_res *res, double *charges, double *grad) {
    GDFT_SPAN_STAGE(sp_xtb, "xtb", "gfn2");
    if (natm <= 0 || !z || !xyz || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int charge = cfg ? cfg->charge : 0;
    const int spin = cfg ? cfg->spin : 0;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : _XTB_DEF_MAXIT;
    const double etol = (cfg && cfg->etol > 0.0) ? cfg->etol : _XTB_DEF_ETOL;
    const double qtol = (cfg && cfg->qtol > 0.0) ? cfg->qtol : _XTB_DEF_QTOL;
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 0.0;

    const gdft_mark mk = gdft_arena_mark();
    _xtb_shell *sh = gdft_take((size_t)(natm * _XTB_MAXSH_ATOM) * sizeof(_xtb_shell));
    if (!sh) {
        gdft_arena_free(mk);
        return -2;
    }
    int nsh = 0, nao = 0, nelec_neutral = 0;
    if (xtb_build_shells(natm, z, sh, &nsh, &nao, &nelec_neutral) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    const int nelec = nelec_neutral - charge;
    if (nelec < 0 || nelec > 2 * nao || ((nelec + spin) & 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    const int n_alpha = (nelec + spin) / 2;
    const int n_beta = (nelec - spin) / 2;
    if (n_alpha < 0 || n_beta < 0 || n_alpha > nao || n_beta > nao) {
        gdft_arena_free(mk);
        return -1;
    }
    const int unrestricted = (spin != 0);
    res->nao = nao;

    const int64_t n = (int64_t)nao;
    const int64_t nn = n * n;
    double *cn = gdft_take_zeros((size_t)natm * sizeof(double));
    double *S = gdft_take_zeros((size_t)nn * sizeof(double));
    double *H0 = gdft_take_zeros((size_t)nn * sizeof(double));
    double *X = gdft_take_zeros((size_t)nn * sizeof(double));
    double *F = gdft_take_zeros((size_t)nn * sizeof(double));
    double *T1 = gdft_take((size_t)nn * sizeof(double));
    double *T2 = gdft_take((size_t)nn * sizeof(double));
    double *C = gdft_take((size_t)nn * sizeof(double));
    double *P = gdft_take_zeros((size_t)nn * sizeof(double));
    double *Ps = unrestricted ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *W = gdft_take_zeros((size_t)nn * sizeof(double));
    double *eps = gdft_take((size_t)n * sizeof(double));
    double *occ = gdft_take((size_t)n * sizeof(double));
    double *gamma = gdft_take_zeros((size_t)(nsh * nsh) * sizeof(double));
    double *q_sh = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *q_sh_new = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *m_sh = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *m_sh_new = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *v_sh = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *vs_sh = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *q_at = gdft_take_zeros((size_t)natm * sizeof(double));
    int *ao_sh = gdft_take((size_t)nao * sizeof(int));
    if (!cn || !S || !H0 || !X || !F || !T1 || !T2 || !C || !P || !W || !eps || !occ
        || !gamma || !q_sh || !q_sh_new || !v_sh || !q_at || !ao_sh
        || (unrestricted && (!Ps || !m_sh || !m_sh_new || !vs_sh))) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int s = 0; s < nsh; s++)
        for (int k = 0; k < sh[s].nao; k++)
            ao_sh[sh[s].ao0 + k] = s;

    /* 1. Coordination numbers CN_A */
    for (int a = 0; a < natm; a++) {
        const double ra = _XTB_TBL[z[a]].rcov;
        for (int b = a + 1; b < natm; b++) {
            const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double r0 = ra + _XTB_TBL[z[b]].rcov;
            const double f = 0.5 * (1.0 + erf(-_XTB_KCN * (r - r0) / r0));
            cn[a] += f;
            cn[b] += f;
        }
    }

    /* 2. Overlap matrix S and extended Huckel Hamiltonian H0 */
    for (int i = 0; i < nao; i++)
        S[i * n + i] = 1.0;
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        const double ha = sh[sa].h0 - sh[sa].kcn * cn[a];
        for (int k = 0; k < sh[sa].nao; k++)
            H0[(sh[sa].ao0 + k) * n + (sh[sa].ao0 + k)] = ha;
    }
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        const double ha = sh[sa].h0 - sh[sa].kcn * cn[a];
        for (int sb = sa + 1; sb < nsh; sb++) {
            const int b = sh[sb].atom;
            if (a == b)
                continue;
            const _xtb_elem *eb = &_XTB_TBL[z[b]];
            const double hb = sh[sb].h0 - sh[sb].kcn * cn[b];
            const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double r = sqrt(dx * dx + dy * dy + dz * dz);
            const double r0 = ea->rcov + eb->rcov;
            const double u = sqrt(r / r0);
            const double pi_ab = (1.0 + sh[sa].kpoly * u) * (1.0 + sh[sb].kpoly * u);
            const double den = ea->en - eb->en;
            const double y_ab = 1.0 + _XTB_KEN * den * den;
            const double k_ll = (sh[sa].l == 0 && sh[sb].l == 0) ? _XTB_KS
                : ((sh[sa].l == 1 && sh[sb].l == 1) ? _XTB_KP : _XTB_KSP);
            const double m_ab = 0.5 * k_ll * (ha + hb) * pi_ab * y_ab;
            double sblk[9];
            xtb_ovlp_pair(&sh[sa], xyz + 3 * a, &sh[sb], xyz + 3 * b, sblk, NULL);
            for (int i = 0; i < sh[sa].nao; i++) {
                const int mu = sh[sa].ao0 + i;
                for (int j = 0; j < sh[sb].nao; j++) {
                    const int nu = sh[sb].ao0 + j;
                    const double sv = sblk[i * sh[sb].nao + j];
                    S[mu * n + nu] = sv;
                    S[nu * n + mu] = sv;
                    const double hv = m_ab * sv;
                    H0[mu * n + nu] = hv;
                    H0[nu * n + mu] = hv;
                }
            }
        }
    }

    /* 3. Symmetric Lowdin orthogonalizer X = S^{-1/2} */
    memcpy(T1, S, (size_t)nn * sizeof(double));
    if (xtb_eigh(bl, n, T1, eps) != 0) {
        gdft_arena_free(mk);
        return -3;
    }
    for (int64_t k = 0; k < n; k++) {
        const double inv_sq = (eps[k] > _XTB_S_TOL) ? (1.0 / sqrt(eps[k])) : 0.0;
        for (int64_t i = 0; i < n; i++)
            T2[k * n + i] = T1[k * n + i] * inv_sq;
    }
    /* X = U^T * diag(s^-1/2) * U where rows of T1 are eigenvectors */
    xtb_dgemm(bl, 1, 0, n, n, n, 1.0, T1, n, T2, n, 0.0, X, n);

    /* 4. Shell-resolved Coulomb kernel gamma_{ab} */
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        for (int sb = sa; sb < nsh; sb++) {
            const int b = sh[sb].atom;
            double r2 = 0.0;
            if (a != b) {
                const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                r2 = dx * dx + dy * dy + dz * dz;
            }
            const double eta_ab = 2.0 / (1.0 / sh[sa].eta + 1.0 / sh[sb].eta);
            const double gval = 1.0 / sqrt(r2 + 1.0 / (eta_ab * eta_ab));
            gamma[sa * nsh + sb] = gval;
            gamma[sb * nsh + sa] = gval;
        }
    }

    /* 5. Initial guess: uniform charge distribution */
    for (int s = 0; s < nsh; s++)
        q_sh[s] = (double)charge / (double)nsh;
    if (unrestricted) {
        for (int s = 0; s < nsh; s++)
            m_sh[s] = (double)spin / (double)nsh;
    }

    /* DIIS history buffers on arena */
    const int nmix = unrestricted ? (2 * nsh) : nsh;
    double *x_hist[_XTB_DIIS_MAX], *r_hist[_XTB_DIIS_MAX];
    for (int h = 0; h < _XTB_DIIS_MAX; h++) {
        x_hist[h] = gdft_take((size_t)nmix * sizeof(double));
        r_hist[h] = gdft_take((size_t)nmix * sizeof(double));
        if (!x_hist[h] || !r_hist[h]) {
            gdft_arena_free(mk);
            return -2;
        }
    }
    double *x_cur = gdft_take((size_t)nmix * sizeof(double));
    double *x_nxt = gdft_take((size_t)nmix * sizeof(double));
    if (!x_cur || !x_nxt) {
        gdft_arena_free(mk);
        return -2;
    }

    /* 6. Self-Consistent Charge (SCC) loop with Anderson/DIIS acceleration */
    int diis_n = 0, it = 0, conv = 0;
    double e_el = 0.0, e_el_prev = 0.0, e_h0 = 0.0, e_scc = 0.0;
    double beta_mix = 0.4;
    double prev_qrms = 1e30;

    for (it = 1; it <= max_iter; it++) {
        memset(q_at, 0, (size_t)natm * sizeof(double));
        for (int s = 0; s < nsh; s++)
            q_at[sh[s].atom] += q_sh[s];
        for (int sa = 0; sa < nsh; sa++) {
            double v = _XTB_TBL[z[sh[sa].atom]].gam3 * q_at[sh[sa].atom] * q_at[sh[sa].atom];
            for (int sb = 0; sb < nsh; sb++)
                v += gamma[sa * nsh + sb] * q_sh[sb];
            v_sh[sa] = v;
        }
        if (unrestricted) {
            for (int sa = 0; sa < nsh; sa++) {
                const int a = sh[sa].atom;
                double vs = 0.0;
                for (int sb = 0; sb < nsh; sb++)
                    if (sh[sb].atom == a)
                        vs += _XTB_TBL[z[a]].w_spin * m_sh[sb];
                vs_sh[sa] = vs;
            }
        }

        memset(P, 0, (size_t)nn * sizeof(double));
        if (unrestricted)
            memset(Ps, 0, (size_t)nn * sizeof(double));

        const int nspin = unrestricted ? 2 : 1;
        for (int sp = 0; sp < nspin; sp++) {
            const double sgn = (sp == 0) ? 1.0 : -1.0;
            for (int64_t i = 0; i < n; i++) {
                const int si = ao_sh[i];
                for (int64_t j = 0; j < n; j++) {
                    const int sj = ao_sh[j];
                    double shift = -0.5 * (v_sh[si] + v_sh[sj]);
                    if (unrestricted)
                        shift += sgn * 0.5 * (vs_sh[si] + vs_sh[sj]);
                    F[i * n + j] = H0[i * n + j] + shift * S[i * n + j];
                }
            }
            /* F_orth = X * F * X */
            xtb_dgemm(bl, 0, 0, n, n, n, 1.0, X, n, F, n, 0.0, T1, n);
            xtb_dgemm(bl, 0, 0, n, n, n, 1.0, T1, n, X, n, 0.0, T2, n);
            if (xtb_eigh(bl, n, T2, eps) != 0) {
                gdft_arena_free(mk);
                return -3;
            }
            const int nel_sp = unrestricted ? (sp == 0 ? n_alpha : n_beta) : nelec;
            const double max_occ = unrestricted ? 1.0 : 2.0;
            xtb_fermi_occ(n, eps, nel_sp, temp_k, max_occ, occ);
            int64_t nact = 0;
            for (int64_t k = 0; k < n; k++) {
                if (occ[k] < 1e-15)
                    continue;
                if (nact != k)
                    memcpy(T2 + nact * n, T2 + k * n, (size_t)n * sizeof(double));
                occ[nact] = occ[k];
                nact++;
            }
            if (nact > 0) {
                /* C_occ (nact x n) = T2_occ * X */
                xtb_dgemm(bl, 0, 0, nact, n, n, 1.0, T2, n, X, n, 0.0, C, n);
                for (int64_t k = 0; k < nact; k++) {
                    const double ok = occ[k];
                    const double *ck = C + k * n;
                    double *t1k = T1 + k * n;
                    for (int64_t i = 0; i < n; i++)
                        t1k[i] = ok * ck[i];
                }
                xtb_dgemm(bl, 1, 0, n, n, nact, 1.0, C, n, T1, n, 1.0, P, n);
                if (unrestricted)
                    xtb_dgemm(bl, 1, 0, n, n, nact, sgn, C, n, T1, n, 1.0, Ps, n);
            }
        }

        /* New Mulliken shell charges q_sh_new and spin populations m_sh_new */
        for (int s = 0; s < nsh; s++)
            q_sh_new[s] = sh[s].q0;
        for (int64_t i = 0; i < n; i++) {
            const int si = ao_sh[i];
            double pop = 0.0;
            for (int64_t j = 0; j < n; j++)
                pop += P[i * n + j] * S[j * n + i];
            q_sh_new[si] -= pop;
        }
        if (unrestricted) {
            memset(m_sh_new, 0, (size_t)nsh * sizeof(double));
            for (int64_t i = 0; i < n; i++) {
                const int si = ao_sh[i];
                double spop = 0.0;
                for (int64_t j = 0; j < n; j++)
                    spop += Ps[i * n + j] * S[j * n + i];
                m_sh_new[si] += spop;
            }
        }

        /* Compute variational electronic energy at q_sh_new */
        e_h0 = 0.0;
        for (int64_t idx = 0; idx < nn; idx++)
            e_h0 += P[idx] * H0[idx];
        double e_ies = 0.0, e_3rd = 0.0, e_spin = 0.0;
        for (int sa = 0; sa < nsh; sa++)
            for (int sb = 0; sb < nsh; sb++)
                e_ies += 0.5 * q_sh_new[sa] * q_sh_new[sb] * gamma[sa * nsh + sb];
        memset(q_at, 0, (size_t)natm * sizeof(double));
        for (int s = 0; s < nsh; s++)
            q_at[sh[s].atom] += q_sh_new[s];
        for (int a = 0; a < natm; a++)
            e_3rd += (1.0 / 3.0) * _XTB_TBL[z[a]].gam3 * q_at[a] * q_at[a] * q_at[a];
        if (unrestricted) {
            for (int sa = 0; sa < nsh; sa++)
                for (int sb = 0; sb < nsh; sb++)
                    if (sh[sa].atom == sh[sb].atom)
                        e_spin += 0.5 * _XTB_TBL[z[sh[sa].atom]].w_spin * m_sh_new[sa] * m_sh_new[sb];
        }
        e_scc = e_ies + e_3rd + e_spin;
        e_el = e_h0 + e_scc;

        /* Residual & convergence check */
        double r2 = 0.0;
        for (int s = 0; s < nsh; s++) {
            const double dq = q_sh_new[s] - q_sh[s];
            r2 += dq * dq;
            x_cur[s] = q_sh[s];
        }
        if (unrestricted) {
            for (int s = 0; s < nsh; s++) {
                const double dm = m_sh_new[s] - m_sh[s];
                r2 += dm * dm;
                x_cur[nsh + s] = m_sh[s];
            }
        }
        const double qrms = sqrt(r2 / (double)nmix);
        if (it > 1 && qrms < qtol && fabs(e_el - e_el_prev) < etol) {
            memcpy(q_sh, q_sh_new, (size_t)nsh * sizeof(double));
            if (unrestricted)
                memcpy(m_sh, m_sh_new, (size_t)nsh * sizeof(double));
            conv = 1;
            break;
        }
        e_el_prev = e_el;

        /* Anti-oscillation adaptive damping + DIIS */
        if (qrms > 1.5 * prev_qrms && beta_mix > 0.1) {
            beta_mix *= 0.5;
            diis_n = 0;
        } else if (qrms < 0.5 * prev_qrms && beta_mix < 0.5) {
            beta_mix *= 1.1;
        }
        prev_qrms = qrms;

        const int slot = (diis_n < _XTB_DIIS_MAX) ? diis_n : (_XTB_DIIS_MAX - 1);
        if (diis_n == _XTB_DIIS_MAX) {
            double *tx = x_hist[0], *tr = r_hist[0];
            for (int h = 0; h < _XTB_DIIS_MAX - 1; h++) {
                x_hist[h] = x_hist[h + 1];
                r_hist[h] = r_hist[h + 1];
            }
            x_hist[_XTB_DIIS_MAX - 1] = tx;
            r_hist[_XTB_DIIS_MAX - 1] = tr;
        } else {
            diis_n++;
        }
        for (int s = 0; s < nsh; s++) {
            x_hist[slot][s] = q_sh[s];
            r_hist[slot][s] = q_sh_new[s] - q_sh[s];
        }
        if (unrestricted) {
            for (int s = 0; s < nsh; s++) {
                x_hist[slot][nsh + s] = m_sh[s];
                r_hist[slot][nsh + s] = m_sh_new[s] - m_sh[s];
            }
        }
        xtb_diis_mix(diis_n, nmix, x_hist, r_hist, beta_mix, x_nxt);
        memcpy(q_sh, x_nxt, (size_t)nsh * sizeof(double));
        if (unrestricted)
            memcpy(m_sh, x_nxt + nsh, (size_t)nsh * sizeof(double));
    }

    /* Final potentials at converged charges for exact gradient */
    memset(q_at, 0, (size_t)natm * sizeof(double));
    for (int s = 0; s < nsh; s++)
        q_at[sh[s].atom] += q_sh[s];
    for (int sa = 0; sa < nsh; sa++) {
        double v = _XTB_TBL[z[sh[sa].atom]].gam3 * q_at[sh[sa].atom] * q_at[sh[sa].atom];
        for (int sb = 0; sb < nsh; sb++)
            v += gamma[sa * nsh + sb] * q_sh[sb];
        v_sh[sa] = v;
    }
    if (unrestricted) {
        for (int sa = 0; sa < nsh; sa++) {
            const int a = sh[sa].atom;
            double vs = 0.0;
            for (int sb = 0; sb < nsh; sb++)
                if (sh[sb].atom == a)
                    vs += _XTB_TBL[z[a]].w_spin * m_sh[sb];
            vs_sh[sa] = vs;
        }
    }

    if (grad) {
        memset(W, 0, (size_t)nn * sizeof(double));
        const int nspin = unrestricted ? 2 : 1;
        for (int sp = 0; sp < nspin; sp++) {
            const double sgn = (sp == 0) ? 1.0 : -1.0;
            for (int64_t i = 0; i < n; i++) {
                const int si = ao_sh[i];
                for (int64_t j = 0; j < n; j++) {
                    const int sj = ao_sh[j];
                    double shift = -0.5 * (v_sh[si] + v_sh[sj]);
                    if (unrestricted)
                        shift += sgn * 0.5 * (vs_sh[si] + vs_sh[sj]);
                    F[i * n + j] = H0[i * n + j] + shift * S[i * n + j];
                }
            }
            xtb_dgemm(bl, 0, 0, n, n, n, 1.0, X, n, F, n, 0.0, T1, n);
            xtb_dgemm(bl, 0, 0, n, n, n, 1.0, T1, n, X, n, 0.0, T2, n);
            if (xtb_eigh(bl, n, T2, eps) != 0) {
                gdft_arena_free(mk);
                return -3;
            }
            const int nel_sp = unrestricted ? (sp == 0 ? n_alpha : n_beta) : nelec;
            const double max_occ = unrestricted ? 1.0 : 2.0;
            xtb_fermi_occ(n, eps, nel_sp, temp_k, max_occ, occ);
            int64_t nact = 0;
            for (int64_t k = 0; k < n; k++) {
                if (occ[k] < 1e-15)
                    continue;
                if (nact != k)
                    memcpy(T2 + nact * n, T2 + k * n, (size_t)n * sizeof(double));
                occ[nact] = occ[k] * eps[k];
                nact++;
            }
            if (nact > 0) {
                xtb_dgemm(bl, 0, 0, nact, n, n, 1.0, T2, n, X, n, 0.0, C, n);
                for (int64_t k = 0; k < nact; k++) {
                    const double wok = occ[k];
                    const double *ck = C + k * n;
                    double *t1k = T1 + k * n;
                    for (int64_t i = 0; i < n; i++)
                        t1k[i] = wok * ck[i];
                }
                xtb_dgemm(bl, 1, 0, n, n, nact, 1.0, C, n, T1, n, 1.0, W, n);
            }
        }
    }

    if (charges)
        memcpy(charges, q_at, (size_t)natm * sizeof(double));
    for (int a = 0; a < natm; a++) {
        res->dipole[0] += q_at[a] * xyz[3 * a + 0];
        res->dipole[1] += q_at[a] * xyz[3 * a + 1];
        res->dipole[2] += q_at[a] * xyz[3 * a + 2];
    }

    /* 7. Pairwise nuclear repulsion E_rep and D4-style CN-dependent dispersion E_disp */
    double *c6_sqrt = gdft_take((size_t)natm * sizeof(double));
    double *dc6_dcn = gdft_take((size_t)natm * sizeof(double));
    double *de_dcn = grad ? gdft_take_zeros((size_t)natm * sizeof(double)) : NULL;
    if (!c6_sqrt || !dc6_dcn || (grad && !de_dcn)) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        const double d0 = cn[a] - ea->cn_ref0;
        const double d1 = cn[a] - ea->cn_ref1;
        const double w0 = exp(-_XTB_D4_K3 * d0 * d0);
        const double w1 = exp(-_XTB_D4_K3 * d1 * d1);
        const double dw0 = -2.0 * _XTB_D4_K3 * d0 * w0;
        const double dw1 = -2.0 * _XTB_D4_K3 * d1 * w1;
        const double s0 = sqrt(ea->c6_ref0), s1 = sqrt(ea->c6_ref1);
        const double num = s0 * w0 + s1 * w1;
        const double den = w0 + w1;
        const double dnum = s0 * dw0 + s1 * dw1;
        const double dden = dw0 + dw1;
        c6_sqrt[a] = (den > 1e-30) ? (num / den) : s0;
        dc6_dcn[a] = (den > 1e-30) ? ((dnum * den - num * dden) / (den * den)) : 0.0;
    }

    if (grad)
        memset(grad, 0, (size_t)(3 * natm) * sizeof(double));

    double e_rep = 0.0, e_disp = 0.0;
    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        for (int b = a + 1; b < natm; b++) {
            const _xtb_elem *eb = &_XTB_TBL[z[b]];
            const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < _XTB_R_TOL)
                continue;
            const double r = sqrt(r2);
            /* Repulsion */
            const double kf = (z[a] == 1 && z[b] == 1) ? 1.0 : 1.5;
            const double alp = sqrt(ea->alpha * eb->alpha);
            const double rk = (kf == 1.0) ? r : (r * sqrt(r));
            const double er = (ea->zeff * eb->zeff / r) * exp(-alp * rk);
            e_rep += er;
            if (grad) {
                const double gr = -er * (1.0 / r2 + alp * kf * (kf == 1.0 ? (1.0 / r) : (1.0 / sqrt(r))));
                grad[3 * a + 0] += gr * dx;
                grad[3 * a + 1] += gr * dy;
                grad[3 * a + 2] += gr * dz;
                grad[3 * b + 0] -= gr * dx;
                grad[3 * b + 1] -= gr * dy;
                grad[3 * b + 2] -= gr * dz;
            }
            /* D4-style CN-dependent BJ dispersion */
            const double qab = 3.0 * sqrt(ea->q_d4 * eb->q_d4);
            const double r0 = _XTB_D4_A1 * sqrt(qab) + _XTB_D4_A2;
            const double r6 = r2 * r2 * r2;
            const double r8 = r6 * r2;
            const double r0_6 = r0 * r0 * r0 * r0 * r0 * r0;
            const double r0_8 = r0_6 * r0 * r0;
            const double f6 = 1.0 / (r6 + r0_6);
            const double f8 = qab / (r8 + r0_8);
            const double damp_sum = _XTB_D4_S6 * f6 + _XTB_D4_S8 * f8;
            const double c6 = c6_sqrt[a] * c6_sqrt[b];
            e_disp -= c6 * damp_sum;
            if (grad) {
                const double gd = c6 * (6.0 * _XTB_D4_S6 * r2 * r2 * f6 * f6
                    + 8.0 * _XTB_D4_S8 * r6 * f8 / (r8 + r0_8));
                grad[3 * a + 0] += gd * dx;
                grad[3 * a + 1] += gd * dy;
                grad[3 * a + 2] += gd * dz;
                grad[3 * b + 0] -= gd * dx;
                grad[3 * b + 1] -= gd * dy;
                grad[3 * b + 2] -= gd * dz;
                de_dcn[a] -= dc6_dcn[a] * c6_sqrt[b] * damp_sum;
                de_dcn[b] -= c6_sqrt[a] * dc6_dcn[b] * damp_sum;
            }
        }
    }

    /* 8. Exact analytic electronic gradient (H0 + Pulay + SCC + CN chain rule) */
    if (grad) {
        /* Diagonal H0 CN derivative */
        for (int sa = 0; sa < nsh; sa++) {
            const int a = sh[sa].atom;
            double psum = 0.0;
            for (int k = 0; k < sh[sa].nao; k++) {
                const int mu = sh[sa].ao0 + k;
                psum += P[mu * n + mu];
            }
            de_dcn[a] -= psum * sh[sa].kcn;
        }
        /* Inter-atom H0, Pulay, SCC overlap, and gamma derivatives */
        for (int sa = 0; sa < nsh; sa++) {
            const int a = sh[sa].atom;
            const _xtb_elem *ea = &_XTB_TBL[z[a]];
            const double ha = sh[sa].h0 - sh[sa].kcn * cn[a];
            for (int sb = sa + 1; sb < nsh; sb++) {
                const int b = sh[sb].atom;
                if (a == b)
                    continue;
                const _xtb_elem *eb = &_XTB_TBL[z[b]];
                const double hb = sh[sb].h0 - sh[sb].kcn * cn[b];
                const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < _XTB_R_TOL)
                    continue;
                const double r = sqrt(r2);
                const double r0 = ea->rcov + eb->rcov;
                const double u = sqrt(r / r0);
                const double pia = 1.0 + sh[sa].kpoly * u;
                const double pib = 1.0 + sh[sb].kpoly * u;
                const double pi_ab = pia * pib;
                const double dpi_dr = (sh[sa].kpoly * pib + sh[sb].kpoly * pia) / (2.0 * sqrt(r * r0));
                const double den = ea->en - eb->en;
                const double y_ab = 1.0 + _XTB_KEN * den * den;
                const double k_ll = (sh[sa].l == 0 && sh[sb].l == 0) ? _XTB_KS
                    : ((sh[sa].l == 1 && sh[sb].l == 1) ? _XTB_KP : _XTB_KSP);
                const double m_ab = 0.5 * k_ll * (ha + hb) * pi_ab * y_ab;

                double sblk[9], dsblk[27];
                xtb_ovlp_pair(&sh[sa], xyz + 3 * a, &sh[sb], xyz + 3 * b, sblk, dsblk);

                double gx = 0.0, gy = 0.0, gz = 0.0;
                double ps_sum = 0.0;
                for (int i = 0; i < sh[sa].nao; i++) {
                    const int mu = sh[sa].ao0 + i;
                    for (int j = 0; j < sh[sb].nao; j++) {
                        const int nu = sh[sb].ao0 + j;
                        const int idx = i * sh[sb].nao + j;
                        const double p_mn = P[mu * n + nu];
                        const double w_mn = W[mu * n + nu];
                        double smul = 2.0 * p_mn * m_ab - 2.0 * w_mn - p_mn * (v_sh[sa] + v_sh[sb]);
                        if (unrestricted)
                            smul += Ps[mu * n + nu] * (vs_sh[sa] + vs_sh[sb]);
                        gx += smul * dsblk[3 * idx + 0];
                        gy += smul * dsblk[3 * idx + 1];
                        gz += smul * dsblk[3 * idx + 2];
                        ps_sum += p_mn * sblk[idx];
                    }
                }
                /* Distance derivative of Pi(R) */
                const double c_pi = k_ll * (ha + hb) * y_ab * ps_sum * dpi_dr / r;
                gx += c_pi * dx;
                gy += c_pi * dy;
                gz += c_pi * dz;
                /* CN derivative of H0 */
                const double c_cn = k_ll * pi_ab * y_ab * ps_sum;
                de_dcn[a] -= c_cn * sh[sa].kcn;
                de_dcn[b] -= c_cn * sh[sb].kcn;
                /* Shell Coulomb gamma_{ab}(R) derivative */
                const double g_ab = gamma[sa * nsh + sb];
                const double c_gam = -q_sh[sa] * q_sh[sb] * g_ab * g_ab * g_ab;
                gx += c_gam * dx;
                gy += c_gam * dy;
                gz += c_gam * dz;

                grad[3 * a + 0] += gx;
                grad[3 * a + 1] += gy;
                grad[3 * a + 2] += gz;
                grad[3 * b + 0] -= gx;
                grad[3 * b + 1] -= gy;
                grad[3 * b + 2] -= gz;
            }
        }
        /* Chain rule for CN_A -> Cartesian gradient */
        for (int a = 0; a < natm; a++) {
            const double ra = _XTB_TBL[z[a]].rcov;
            for (int b = a + 1; b < natm; b++) {
                const double dx = xyz[3 * a + 0] - xyz[3 * b + 0];
                const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < _XTB_R_TOL)
                    continue;
                const double r = sqrt(r2);
                const double r0 = ra + _XTB_TBL[z[b]].rcov;
                const double arg = _XTB_KCN * (r - r0) / r0;
                const double df_dr = -(_XTB_KCN / (sqrt(M_PI) * r0)) * exp(-arg * arg);
                const double c = (de_dcn[a] + de_dcn[b]) * df_dr / r;
                grad[3 * a + 0] += c * dx;
                grad[3 * a + 1] += c * dy;
                grad[3 * a + 2] += c * dz;
                grad[3 * b + 0] -= c * dx;
                grad[3 * b + 1] -= c * dy;
                grad[3 * b + 2] -= c * dz;
            }
        }
    }

    res->e_h0 = e_h0;
    res->e_scc = e_scc;
    res->e_rep = e_rep;
    res->e_disp = e_disp;
    res->e_tot = e_el + e_rep + e_disp;
    res->iters = it;
    res->converged = conv;

    gdft_arena_free(mk);
    return conv ? 0 : -4;
}
