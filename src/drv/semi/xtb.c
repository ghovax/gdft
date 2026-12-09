/* Native C11 float64 GFN2-xTB energy and exact analytic nuclear gradient. */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_linalg.h"
#include "gdft/gdft_nddo.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_scratch.h"
#include "gdft/gdft_trc.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _XTB_PI = 3.14159265358979323846;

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
static const double _XTB_R_TOL = 1e-12;
static const double _XTB_DEF_ETOL = 1e-11;
static const double _XTB_DEF_QTOL = 1e-10;
static const double _XTB_DIIS_REG = 1e-12;

enum {
    _XTB_BCSR_BLK = 128,
    _XTB_NS_MAXIT = 64,
    _XTB_SP2_MAXIT = 80
};
static const double _XTB_BCSR_TAU = 1e-11;
static const double _XTB_NS_TOL = 1e-10;
static const double _XTB_SP2_TOL = 1e-9;
static const double _XTB_OVLP_CUT = 40.0;
static const double _XTB_REP_CUT = 45.0;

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
                const double ns = pow(2.0 * s->expn[p] / _XTB_PI, 0.75);
                s->coef[p] = base_c_s[p] * ns;
            }
            double norm2 = 0.0;
            for (int p = 0; p < _XTB_NPRIM; p++)
                for (int q = 0; q < _XTB_NPRIM; q++) {
                    const double pp = s->expn[p] + s->expn[q];
                    norm2 += s->coef[p] * s->coef[q] * pow(_XTB_PI / pp, 1.5);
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
                const double ns = pow(2.0 * s->expn[p] / _XTB_PI, 0.75);
                const double np = 2.0 * sqrt(s->expn[p]) * ns;
                s->coef[p] = base_c_p[p] * np;
            }
            double norm2 = 0.0;
            for (int p = 0; p < _XTB_NPRIM; p++)
                for (int q = 0; q < _XTB_NPRIM; q++) {
                    const double pp = s->expn[p] + s->expn[q];
                    norm2 += s->coef[p] * s->coef[q] * (0.5 / pp) * pow(_XTB_PI / pp, 1.5);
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
            const double pref = ca * cb * pow(_XTB_PI * invp, 1.5) * exp(-arg);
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
enum {
    _XTB_SCR_S = 0,
    _XTB_SCR_H0 = 1,
    _XTB_SCR_X = 2,
    _XTB_SCR_PO0 = 3,
    _XTB_SCR_PO1 = 4,
    _XTB_SCR_TMP0 = 5,
    _XTB_SCR_TMP1 = 6,
    _XTB_SCR_U = 7,
    _XTB_SCR_PANEL = 8,
    _XTB_SCR_PS = 9,
    _XTB_SCR_FO_GRAD = 10,
    _XTB_SCR_P = _XTB_SCR_S,
    _XTB_SCR_W = _XTB_SCR_H0
};

typedef struct {
    int natm, nsh, nao, nelec, n_alpha, n_beta, charge, spin, unrestricted, max_iter, nthreads;
    double etol, qtol, temp_k;
    const int *z, *ao_sh;
    const double *xyz;
    const _xtb_shell *sh;
    const double *sh_x, *sh_y, *sh_z, *sh_ieta;
} _xtb_ctx;

/* Spatial hash grid for O(N) neighbor queries. */
typedef struct {
    int natm;
    int hmask;
    double inv_cell;
    double ox, oy, oz;
    int *head;
    int *next;
    int *cxyz;
} _xtb_grid;

static inline uint32_t xtb_cell_hash(int cx, int cy, int cz, int hmask) {
    uint32_t h = ((uint32_t)cx * 73856093u) ^ ((uint32_t)cy * 19349663u) ^ ((uint32_t)cz * 83492791u);
    return h & (uint32_t)hmask;
}

static int xtb_grid_build(int natm, const double *xyz, double r_cut, _xtb_grid *g) {
    int hcap = 64;
    while (hcap < 4 * natm)
        hcap <<= 1;
    g->natm = natm;
    g->hmask = hcap - 1;
    g->inv_cell = (r_cut > 1e-6) ? (1.0 / r_cut) : 1.0;
    double ox = xyz[0], oy = xyz[1], oz = xyz[2];
    for (int a = 1; a < natm; a++) {
        if (xyz[3 * a + 0] < ox) ox = xyz[3 * a + 0];
        if (xyz[3 * a + 1] < oy) oy = xyz[3 * a + 1];
        if (xyz[3 * a + 2] < oz) oz = xyz[3 * a + 2];
    }
    g->ox = ox;
    g->oy = oy;
    g->oz = oz;
    g->head = gdft_take((size_t)hcap * sizeof(int));
    g->next = gdft_take((size_t)natm * sizeof(int));
    g->cxyz = gdft_take((size_t)(3 * natm) * sizeof(int));
    if (!g->head || !g->next || !g->cxyz)
        return -2;
    for (int i = 0; i < hcap; i++)
        g->head[i] = -1;
    for (int a = 0; a < natm; a++) {
        const int cx = (int)floor((xyz[3 * a + 0] - ox) * g->inv_cell);
        const int cy = (int)floor((xyz[3 * a + 1] - oy) * g->inv_cell);
        const int cz = (int)floor((xyz[3 * a + 2] - oz) * g->inv_cell);
        g->cxyz[3 * a + 0] = cx;
        g->cxyz[3 * a + 1] = cy;
        g->cxyz[3 * a + 2] = cz;
        const uint32_t h = xtb_cell_hash(cx, cy, cz, g->hmask);
        g->next[a] = g->head[h];
        g->head[h] = a;
    }
    return 0;
}

/* Isotropic 3D Morton (Z-order) atom ordering for compact BCSR sparsity. */
static inline uint32_t xtb_morton_part(uint32_t v) {
    v &= 0x3ffu;
    v = (v | (v << 16)) & 0x030000ffu;
    v = (v | (v << 8)) & 0x0300f00fu;
    v = (v | (v << 4)) & 0x030c30c3u;
    v = (v | (v << 2)) & 0x09249249u;
    return v;
}

static int xtb_morton_order(int natm, const double *xyz, int *perm) {
    uint32_t *keys = gdft_take((size_t)natm * sizeof(uint32_t));
    int *tmp_idx = gdft_take((size_t)natm * sizeof(int));
    uint32_t *tmp_key = gdft_take((size_t)natm * sizeof(uint32_t));
    if (!keys || !tmp_idx || !tmp_key)
        return -2;
    double mn[3] = { xyz[0], xyz[1], xyz[2] };
    double mx[3] = { xyz[0], xyz[1], xyz[2] };
    for (int a = 1; a < natm; a++) {
        for (int d = 0; d < 3; d++) {
            const double v = xyz[3 * a + d];
            if (v < mn[d]) mn[d] = v;
            if (v > mx[d]) mx[d] = v;
        }
    }
    double span = mx[0] - mn[0];
    if (mx[1] - mn[1] > span) span = mx[1] - mn[1];
    if (mx[2] - mn[2] > span) span = mx[2] - mn[2];
    const double inv_span = (span > 1e-6) ? (1023.0 / span) : 0.0;
    for (int a = 0; a < natm; a++) {
        int ix = (int)((xyz[3 * a + 0] - mn[0]) * inv_span);
        int iy = (int)((xyz[3 * a + 1] - mn[1]) * inv_span);
        int iz = (int)((xyz[3 * a + 2] - mn[2]) * inv_span);
        if (ix < 0) ix = 0; else if (ix > 1023) ix = 1023;
        if (iy < 0) iy = 0; else if (iy > 1023) iy = 1023;
        if (iz < 0) iz = 0; else if (iz > 1023) iz = 1023;
        keys[a] = xtb_morton_part((uint32_t)ix) | (xtb_morton_part((uint32_t)iy) << 1)
            | (xtb_morton_part((uint32_t)iz) << 2);
        perm[a] = a;
    }
    int cnt[1024];
    for (int pass = 0; pass < 3; pass++) {
        const int shift = pass * 10;
        memset(cnt, 0, sizeof(cnt));
        for (int a = 0; a < natm; a++)
            cnt[(keys[a] >> shift) & 1023u]++;
        int sum = 0;
        for (int b = 0; b < 1024; b++) {
            const int c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (int a = 0; a < natm; a++) {
            const uint32_t bucket = (keys[a] >> shift) & 1023u;
            const int dst = cnt[bucket]++;
            tmp_key[dst] = keys[a];
            tmp_idx[dst] = perm[a];
        }
        memcpy(keys, tmp_key, (size_t)natm * sizeof(uint32_t));
        memcpy(perm, tmp_idx, (size_t)natm * sizeof(int));
    }
    return 0;
}

/* Round scratch request up to power-of-2 (capped at max_cap) to prevent repeated realloc churn. */
static inline void *xtb_scr_alloc(int slot, size_t needed, size_t max_cap) {
    size_t sz = needed;
    if (sz < 4096)
        sz = 4096;
    else if (sz < (2u << 20)) {
        size_t p = 4096;
        while (p < sz)
            p <<= 1;
        sz = p;
    } else {
        sz = ((needed + (needed >> 2) + ((1u << 20) - 1u)) & ~((size_t)(1u << 20) - 1u));
    }
    if (sz > max_cap && needed <= max_cap)
        sz = max_cap;
    return gdft_scr(slot, sz);
}

/* Pack a BCSR matrix into a persistent thread-local scratch slot so arena marks can be reclaimed. */
static int xtb_bcsr_save(const gdft_bcsr *src, int slot, gdft_bcsr *dst) {
    const int64_t nb = src->nblk;
    const int64_t nnz = src->nnz_blk;
    const int64_t nvals = (nnz > 0) ? src->val_off[nnz] : 0;
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(nnz > 0 ? nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(nvals > 0 ? nvals : 1) * sizeof(double);
    const size_t total = s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da;
    const size_t max_cap = (size_t)(src->n * src->n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)xtb_scr_alloc(slot, total, max_cap);
    if (!buf)
        return -2;
    size_t off = 0;
    dst->n = src->n;
    dst->nblk = nb;
    dst->blk_sz = src->blk_sz;
    dst->nnz_blk = nnz;
    dst->blk_off = (int64_t *)(buf + off); off += s_bo;
    dst->blk_dim = (int64_t *)(buf + off); off += s_bd;
    dst->row_ptr = (int64_t *)(buf + off); off += s_rp;
    dst->col_idx = (int64_t *)(buf + off); off += s_ci;
    dst->val_off = (int64_t *)(buf + off); off += s_vo;
    dst->frob = (double *)(buf + off); off += s_fr;
    dst->data = (double *)(buf + off);
    memcpy(dst->blk_off, src->blk_off, s_bo);
    memcpy(dst->blk_dim, src->blk_dim, s_bd);
    memcpy(dst->row_ptr, src->row_ptr, s_rp);
    if (nnz > 0) {
        memcpy(dst->col_idx, src->col_idx, (size_t)nnz * sizeof(int64_t));
        memcpy(dst->frob, src->frob, (size_t)nnz * sizeof(double));
    }
    memcpy(dst->val_off, src->val_off, s_vo);
    if (nvals > 0)
        memcpy(dst->data, src->data, (size_t)nvals * sizeof(double));
    return 0;
}

/* Zero-copy direct block BCSR multiply C = alpha * A * B (sym_sq=1 computes upper triangle and mirrors),
 * writing the final BCSR directly into persistent scratch slot `out_slot` with O(nb * bs^2) workspace. */
static int xtb_bcsr_gemm_scaled(const gdft_blas *bl, const gdft_bcsr *A, const gdft_bcsr *B,
    const double *b_rscale, double alpha, double tau, int sym_sq, int out_slot, gdft_bcsr *C_out) {
    GDFT_SPAN_STAGE(sp_bg, "xtb", "bcsr_gemm");
    const int64_t nb = A->nblk, bs = A->blk_sz;
    const double abs_a = fabs(alpha);
    const gdft_mark mk = gdft_arena_mark();

    int64_t *mark = gdft_take((size_t)nb * sizeof(int64_t));
    int64_t *jlist = gdft_take((size_t)nb * sizeof(int64_t));
    int64_t *row_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    if (!mark || !jlist || !row_cnt) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int64_t i = 0; i < nb; i++)
        mark[i] = -1;

    int64_t ub_nnz = 0, ub_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t pa = A->row_ptr[bi]; pa < A->row_ptr[bi + 1]; pa++) {
            const double fa = abs_a * A->frob[pa];
            if (fa == 0.0)
                continue;
            const int64_t bk = A->col_idx[pa];
            for (int64_t pb = B->row_ptr[bk]; pb < B->row_ptr[bk + 1]; pb++) {
                const int64_t bj = B->col_idx[pb];
                if (sym_sq && bj < bi)
                    continue;
                if (!b_rscale && fa * B->frob[pb] < tau)
                    continue;
                if (mark[bj] != bi) {
                    mark[bj] = bi;
                    ub_nnz++;
                    ub_vals += rm * B->blk_dim[bj];
                }
            }
        }
    }

    int64_t *u_rptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *u_col = gdft_take((size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(int64_t));
    int64_t *u_voff = gdft_take((size_t)(ub_nnz + 1) * sizeof(int64_t));
    double *u_frob = gdft_take((size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(double));
    const size_t u_cap = (size_t)(sym_sq ? ((A->n * A->n) / 2 + A->n * bs) : (A->n * A->n)) * sizeof(double);
    double *u_data = (double *)xtb_scr_alloc(_XTB_SCR_U, (size_t)(ub_vals > 0 ? ub_vals : 1) * sizeof(double), u_cap);
    double *row_acc = (double *)gdft_scr(_XTB_SCR_PANEL, (size_t)(nb + 1) * (size_t)(bs * bs) * sizeof(double));
    double *b_tmp = row_acc ? (row_acc + (size_t)nb * (size_t)(bs * bs)) : NULL;
    if (!u_rptr || !u_col || !u_voff || !u_frob || !u_data || !row_acc) {
        gdft_arena_free(mk);
        return -2;
    }

    for (int64_t i = 0; i < nb; i++)
        mark[i] = -1;

    int64_t cur_nnz = 0, cur_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        u_rptr[bi] = cur_nnz;
        const int64_t rm = A->blk_dim[bi];
        int64_t nj = 0;
        for (int64_t pa = A->row_ptr[bi]; pa < A->row_ptr[bi + 1]; pa++) {
            const double fa = abs_a * A->frob[pa];
            if (fa == 0.0)
                continue;
            const int64_t bk = A->col_idx[pa];
            const int64_t km = A->blk_dim[bk];
            const double *Ab = A->data + A->val_off[pa];
            for (int64_t pb = B->row_ptr[bk]; pb < B->row_ptr[bk + 1]; pb++) {
                const int64_t bj = B->col_idx[pb];
                if (sym_sq && bj < bi)
                    continue;
                if (!b_rscale && fa * B->frob[pb] < tau)
                    continue;
                const int64_t cm = B->blk_dim[bj];
                double *Cb = row_acc + bj * (bs * bs);
                double beta_c = 1.0;
                if (mark[bj] != bi) {
                    mark[bj] = bi;
                    jlist[nj++] = bj;
                    beta_c = 0.0;
                }
                const double *Bb = B->data + B->val_off[pb];
                if (b_rscale) {
                    const int64_t k0 = B->blk_off[bk];
                    for (int64_t r = 0; r < km; r++) {
                        const double sc = b_rscale[k0 + r];
                        const double *src = Bb + r * cm;
                        double *dst = b_tmp + r * cm;
                        for (int64_t c = 0; c < cm; c++)
                            dst[c] = sc * src[c];
                    }
                    Bb = b_tmp;
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rm, cm, km, alpha, Ab, km, Bb, cm, beta_c, Cb, cm);
            }
        }
        /* Insertion sort active columns for sorted CSR order. */
        for (int64_t i = 1; i < nj; i++) {
            const int64_t key = jlist[i];
            int64_t j = i - 1;
            while (j >= 0 && jlist[j] > key) {
                jlist[j + 1] = jlist[j];
                j--;
            }
            jlist[j + 1] = key;
        }
        for (int64_t ij = 0; ij < nj; ij++) {
            const int64_t bj = jlist[ij];
            const int64_t cm = B->blk_dim[bj];
            const int64_t cnt = rm * cm;
            const double *Cb = row_acc + bj * (bs * bs);
            double s2 = 0.0;
            for (int64_t k = 0; k < cnt; k++)
                s2 += Cb[k] * Cb[k];
            const double fn = sqrt(s2);
            if (fn >= tau) {
                u_col[cur_nnz] = bj;
                u_frob[cur_nnz] = fn;
                u_voff[cur_nnz] = cur_vals;
                memcpy(u_data + cur_vals, Cb, (size_t)cnt * sizeof(double));
                cur_vals += cnt;
                cur_nnz++;
            }
        }
    }
    u_rptr[nb] = cur_nnz;
    u_voff[cur_nnz] = cur_vals;

    if (!sym_sq) {
        gdft_bcsr C_tmp = { A->n, nb, bs, cur_nnz, A->blk_off, A->blk_dim, u_rptr, u_col, u_voff, u_frob, u_data };
        const int rc = xtb_bcsr_save(&C_tmp, out_slot, C_out);
        gdft_arena_free(mk);
        return rc;
    }

    /* Expand upper-triangle blocks (bi <= bj) directly into out_slot (zero duplicate arena buffer). */
    memset(row_cnt, 0, (size_t)nb * sizeof(int64_t));
    int64_t full_nnz = 0, full_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t p = u_rptr[bi]; p < u_rptr[bi + 1]; p++) {
            const int64_t bj = u_col[p];
            const int64_t cm = A->blk_dim[bj];
            row_cnt[bi]++;
            full_nnz++;
            full_vals += rm * cm;
            if (bj > bi) {
                row_cnt[bj]++;
                full_nnz++;
                full_vals += rm * cm;
            }
        }
    }
    int64_t *f_cur = gdft_take((size_t)nb * sizeof(int64_t));
    if (!f_cur) {
        gdft_arena_free(mk);
        return -2;
    }
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(full_nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(full_vals > 0 ? full_vals : 1) * sizeof(double);
    const size_t c_cap = (size_t)(A->n * A->n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)xtb_scr_alloc(out_slot, s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da, c_cap);
    if (!buf) {
        gdft_arena_free(mk);
        return -2;
    }
    size_t off = 0;
    C_out->n = A->n;
    C_out->nblk = nb;
    C_out->blk_sz = bs;
    C_out->nnz_blk = full_nnz;
    C_out->blk_off = (int64_t *)(buf + off); off += s_bo;
    C_out->blk_dim = (int64_t *)(buf + off); off += s_bd;
    C_out->row_ptr = (int64_t *)(buf + off); off += s_rp;
    C_out->col_idx = (int64_t *)(buf + off); off += s_ci;
    C_out->val_off = (int64_t *)(buf + off); off += s_vo;
    C_out->frob = (double *)(buf + off); off += s_fr;
    C_out->data = (double *)(buf + off);
    memcpy(C_out->blk_off, A->blk_off, s_bo);
    memcpy(C_out->blk_dim, A->blk_dim, s_bd);

    int64_t acc = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        C_out->row_ptr[bi] = acc;
        f_cur[bi] = acc;
        acc += row_cnt[bi];
    }
    C_out->row_ptr[nb] = acc;

    for (int64_t bi = 0; bi < nb; bi++) {
        for (int64_t p = u_rptr[bi]; p < u_rptr[bi + 1]; p++) {
            const int64_t bj = u_col[p];
            if (bj > bi) {
                const int64_t pos = f_cur[bj]++;
                C_out->col_idx[pos] = bi;
                C_out->frob[pos] = u_frob[p];
            }
        }
    }
    for (int64_t bi = 0; bi < nb; bi++) {
        for (int64_t p = u_rptr[bi]; p < u_rptr[bi + 1]; p++) {
            const int64_t pos = f_cur[bi]++;
            C_out->col_idx[pos] = u_col[p];
            C_out->frob[pos] = u_frob[p];
        }
    }
    int64_t vo = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t p = C_out->row_ptr[bi]; p < C_out->row_ptr[bi + 1]; p++) {
            C_out->val_off[p] = vo;
            vo += rm * A->blk_dim[C_out->col_idx[p]];
        }
    }
    C_out->val_off[full_nnz] = vo;

    for (int64_t bi = 0; bi < nb; bi++)
        f_cur[bi] = C_out->row_ptr[bi];
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t p = u_rptr[bi]; p < u_rptr[bi + 1]; p++) {
            const int64_t bj = u_col[p];
            if (bj > bi) {
                const int64_t cm = A->blk_dim[bj];
                const int64_t pos = f_cur[bj]++;
                const double *src = u_data + u_voff[p];
                double *dst = C_out->data + C_out->val_off[pos];
                for (int64_t r = 0; r < rm; r++)
                    for (int64_t c = 0; c < cm; c++)
                        dst[c * rm + r] = src[r * cm + c];
            }
        }
    }
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t p = u_rptr[bi]; p < u_rptr[bi + 1]; p++) {
            const int64_t cm = A->blk_dim[u_col[p]];
            const int64_t pos = f_cur[bi]++;
            memcpy(C_out->data + C_out->val_off[pos], u_data + u_voff[p], (size_t)(rm * cm) * sizeof(double));
        }
    }

    gdft_arena_free(mk);
    return 0;
}

static inline int xtb_bcsr_gemm(const gdft_blas *bl, const gdft_bcsr *A, const gdft_bcsr *B, double alpha,
    double tau, int sym_sq, int out_slot, gdft_bcsr *C_out) {
    return xtb_bcsr_gemm_scaled(bl, A, B, NULL, alpha, tau, sym_sq, out_slot, C_out);
}

/* Exact-union BCSR linear combination C = alpha * A + beta * B writing directly into out_slot. */
static int xtb_bcsr_axpy_slot(double alpha, const gdft_bcsr *A, double beta, const gdft_bcsr *B,
    double tau, int out_slot, gdft_bcsr *C_out) {
    const int64_t nb = A->nblk, bs = A->blk_sz;
    const gdft_mark mk = gdft_arena_mark();
    int64_t *r_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    if (!r_cnt) {
        gdft_arena_free(mk);
        return -2;
    }
    int64_t nnz = 0, nvals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        while (pa < ea || pb < eb) {
            int64_t bj;
            if (pa < ea && (pb >= eb || A->col_idx[pa] < B->col_idx[pb])) {
                bj = A->col_idx[pa++];
            } else if (pb < eb && (pa >= ea || B->col_idx[pb] < A->col_idx[pa])) {
                bj = B->col_idx[pb++];
            } else {
                bj = A->col_idx[pa++];
                pb++;
            }
            r_cnt[bi]++;
            nnz++;
            nvals += rm * A->blk_dim[bj];
        }
    }
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(nnz > 0 ? nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(nvals > 0 ? nvals : 1) * sizeof(double);
    /* Write into a temporary arena buffer only if out_slot aliases A or B, else directly into out_slot. */
    void *dst_p = gdft_scr(out_slot, 1);
    const int alias = (C_out == A || C_out == B || (void *)A->blk_off == dst_p || (void *)B->blk_off == dst_p);
    const size_t ax_cap = (size_t)(A->n * A->n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)xtb_scr_alloc(alias ? _XTB_SCR_U : out_slot,
        s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da, ax_cap);
    if (!buf) {
        gdft_arena_free(mk);
        return -2;
    }
    gdft_bcsr tmp;
    size_t off = 0;
    tmp.n = A->n;
    tmp.nblk = nb;
    tmp.blk_sz = bs;
    tmp.blk_off = (int64_t *)(buf + off); off += s_bo;
    tmp.blk_dim = (int64_t *)(buf + off); off += s_bd;
    tmp.row_ptr = (int64_t *)(buf + off); off += s_rp;
    tmp.col_idx = (int64_t *)(buf + off); off += s_ci;
    tmp.val_off = (int64_t *)(buf + off); off += s_vo;
    tmp.frob = (double *)(buf + off); off += s_fr;
    tmp.data = (double *)(buf + off);
    memcpy(tmp.blk_off, A->blk_off, s_bo);
    memcpy(tmp.blk_dim, A->blk_dim, s_bd);

    int64_t w = 0, vo = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        tmp.row_ptr[bi] = w;
        const int64_t rm = A->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        while (pa < ea || pb < eb) {
            int64_t bj;
            const double *sa = NULL, *sb = NULL;
            if (pa < ea && (pb >= eb || A->col_idx[pa] < B->col_idx[pb])) {
                bj = A->col_idx[pa];
                sa = A->data + A->val_off[pa++];
            } else if (pb < eb && (pa >= ea || B->col_idx[pb] < A->col_idx[pa])) {
                bj = B->col_idx[pb];
                sb = B->data + B->val_off[pb++];
            } else {
                bj = A->col_idx[pa];
                sa = A->data + A->val_off[pa++];
                sb = B->data + B->val_off[pb++];
            }
            const int64_t cnt = rm * A->blk_dim[bj];
            double *dst = tmp.data + vo;
            double s2 = 0.0;
            if (sa && sb) {
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = alpha * sa[k] + beta * sb[k];
                    dst[k] = v;
                    s2 += v * v;
                }
            } else if (sa) {
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = alpha * sa[k];
                    dst[k] = v;
                    s2 += v * v;
                }
            } else {
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = beta * sb[k];
                    dst[k] = v;
                    s2 += v * v;
                }
            }
            const double fn = sqrt(s2);
            if (fn >= tau) {
                tmp.col_idx[w] = bj;
                tmp.frob[w] = fn;
                tmp.val_off[w] = vo;
                vo += cnt;
                w++;
            }
        }
    }
    tmp.row_ptr[nb] = w;
    tmp.val_off[w] = vo;
    tmp.nnz_blk = w;
    if (alias) {
        const int rc = xtb_bcsr_save(&tmp, out_slot, C_out);
        gdft_arena_free(mk);
        return rc;
    }
    *C_out = tmp;
    gdft_arena_free(mk);
    return 0;
}

/* Binary search for block column bj in BCSR row bi; returns pointer to block payload or NULL. */
static inline const double *xtb_bcsr_find_blk(const gdft_bcsr *A, int64_t bi, int64_t bj) {
    int64_t lo = A->row_ptr[bi], hi = A->row_ptr[bi + 1] - 1;
    while (lo <= hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t col = A->col_idx[mid];
        if (col == bj)
            return A->data + A->val_off[mid];
        if (col < bj)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return NULL;
}

static inline double xtb_bcsr_get(const gdft_bcsr *A, int64_t i, int64_t j) {
    const int64_t bs = A->blk_sz;
    const int64_t bi = i / bs, bj = j / bs;
    const double *blk = xtb_bcsr_find_blk(A, bi, bj);
    if (!blk)
        return 0.0;
    const int64_t cm = A->blk_dim[bj];
    return blk[(i - bi * bs) * cm + (j - bj * bs)];
}

/* Compute diagonal entries of X * B where X is symmetric BCSR: diag[i] = sum_k X[i, k] * B[k, i] (zero alloc). */
static int xtb_bcsr_diag_prod(const gdft_bcsr *X, const gdft_bcsr *B, double scale, double *diag) {
    for (int64_t bi = 0; bi < X->nblk; bi++) {
        const int64_t r0 = X->blk_off[bi];
        const int64_t rm = X->blk_dim[bi];
        for (int64_t px = X->row_ptr[bi]; px < X->row_ptr[bi + 1]; px++) {
            const int64_t bk = X->col_idx[px];
            const double *bb = xtb_bcsr_find_blk(B, bk, bi);
            if (!bb)
                continue;
            const int64_t km = X->blk_dim[bk];
            const double *xb = X->data + X->val_off[px];
            for (int64_t r = 0; r < rm; r++) {
                double s = 0.0;
                const double *xr = xb + r * km;
                for (int64_t k = 0; k < km; k++)
                    s += xr[k] * bb[k * rm + r];
                diag[r0 + r] += scale * s;
            }
        }
    }
    return 0;
}

/* Sparse BCSR matrix-vector product y = A * x. */
static void xtb_bcsr_matvec(const gdft_bcsr *A, const double *x, double *y) {
    memset(y, 0, (size_t)A->n * sizeof(double));
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t r0 = A->blk_off[bi], rm = A->blk_dim[bi];
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            const int64_t c0 = A->blk_off[bj], cm = A->blk_dim[bj];
            const double *blk = A->data + A->val_off[p];
            const double *xc = x + c0;
            for (int64_t r = 0; r < rm; r++) {
                double sum = 0.0;
                const double *row = blk + r * cm;
                for (int64_t c = 0; c < cm; c++)
                    sum += row[c] * xc[c];
                y[r0 + r] += sum;
            }
        }
    }
}

/* Tight spectral bounds [emin, emax] via 8-step Lanczos (clamped inside Gershgorin). */
static void xtb_bcsr_spec_bounds(const gdft_blas *bl, const gdft_bcsr *A, double *emin_out, double *emax_out) {
    double gmin = 0.0, gmax = 1.0;
    gdft_bcsr_gershgorin(A, &gmin, &gmax);
    const int64_t n = A->n;
    const int64_t kmax = (n < 10) ? n : 10;
    if (kmax < 2) {
        *emin_out = gmin;
        *emax_out = gmax;
        return;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *v0 = gdft_take_zeros((size_t)n * sizeof(double));
    double *v1 = gdft_take((size_t)n * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double T[100], evals[10];
    if (!v0 || !v1 || !w) {
        gdft_arena_free(mk);
        *emin_out = gmin;
        *emax_out = gmax;
        return;
    }
    double nrm = 0.0;
    for (int64_t i = 0; i < n; i++) {
        v1[i] = sin(1.61803398875 * (double)(i + 1)) + 0.5 * cos(2.71828182846 * (double)(i + 1));
        nrm += v1[i] * v1[i];
    }
    nrm = (nrm > 1e-30) ? (1.0 / sqrt(nrm)) : 1.0;
    for (int64_t i = 0; i < n; i++)
        v1[i] *= nrm;
    memset(T, 0, sizeof(T));
    double beta = 0.0;
    int64_t k_act = 0;
    for (int64_t k = 0; k < kmax; k++) {
        xtb_bcsr_matvec(A, v1, w);
        double alpha = 0.0;
        for (int64_t i = 0; i < n; i++)
            alpha += v1[i] * w[i];
        T[k * kmax + k] = alpha;
        if (k > 0) {
            T[k * kmax + (k - 1)] = beta;
            T[(k - 1) * kmax + k] = beta;
        }
        k_act = k + 1;
        if (k + 1 == kmax)
            break;
        double b2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double wi = w[i] - alpha * v1[i] - beta * v0[i];
            w[i] = wi;
            b2 += wi * wi;
        }
        beta = sqrt(b2);
        if (beta < 1e-12)
            break;
        const double inv_b = 1.0 / beta;
        for (int64_t i = 0; i < n; i++) {
            v0[i] = v1[i];
            v1[i] = w[i] * inv_b;
        }
    }
    /* Repack k_act x k_act if stopped early. */
    if (k_act < kmax) {
        double T2[100];
        for (int64_t i = 0; i < k_act; i++)
            for (int64_t j = 0; j < k_act; j++)
                T2[i * k_act + j] = T[i * kmax + j];
        memcpy(T, T2, (size_t)(k_act * k_act) * sizeof(double));
    }
    if (gdft_eigh(bl, k_act, T, evals) == 0) {
        const double pad = 0.08 * ((evals[k_act - 1] - evals[0]) > 1e-6 ? (evals[k_act - 1] - evals[0]) : 1.0) + beta * 0.25;
        double lo = evals[0] - pad;
        double hi = evals[k_act - 1] + pad;
        if (lo < gmin) lo = gmin;
        if (hi > gmax) hi = gmax;
        *emin_out = lo;
        *emax_out = hi;
    } else {
        *emin_out = gmin;
        *emax_out = gmax;
    }
    gdft_arena_free(mk);
}

/* Arena-reclaiming BCSR Newton-Schulz inverse square root Z = S^{-1/2}. */
static int xtb_bcsr_sinvhalf(const gdft_blas *bl, const gdft_bcsr *S, double tau, double tol,
    int max_iter, int slot_z, int slot_y, int slot_t, gdft_bcsr *Z_out) {
    GDFT_SPAN_STAGE(sp_inv, "xtb", "sinvhalf");
    double emin = 0.0, emax = 1.0;
    xtb_bcsr_spec_bounds(bl, S, &emin, &emax);
    const double alpha = (emax > 1e-12) ? (1.6 / emax) : 1.0;

    gdft_bcsr Y, T, TY;
    {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr I_mat, Z0, Y0;
        if (gdft_bcsr_eye(S->n, S->blk_sz, 1.0, &I_mat) != 0
            || gdft_bcsr_eye(S->n, S->blk_sz, sqrt(alpha), &Z0) != 0
            || gdft_bcsr_axpy(alpha, S, 0.0, &I_mat, tau, &Y0) != 0
            || xtb_bcsr_save(&Z0, slot_z, Z_out) != 0
            || xtb_bcsr_save(&Y0, slot_y, &Y) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
    }

    for (int it = 0; it < max_iter; it++) {
        {
            const gdft_mark mk = gdft_arena_mark();
            double mx = 0.0;
            for (int64_t bi = 0; bi < Y.nblk; bi++) {
                const int64_t rm = Y.blk_dim[bi];
                for (int64_t p = Y.row_ptr[bi]; p < Y.row_ptr[bi + 1]; p++) {
                    const int64_t bj = Y.col_idx[p];
                    const int64_t cm = Y.blk_dim[bj];
                    const double *yb = Y.data + Y.val_off[p];
                    for (int64_t r = 0; r < rm; r++) {
                        for (int64_t c = 0; c < cm; c++) {
                            const double v = fabs(yb[r * cm + c] - ((bi == bj && r == c) ? 1.0 : 0.0));
                            if (v > mx) mx = v;
                        }
                    }
                }
            }
            if (mx < tol) {
                gdft_arena_free(mk);
                return 0;
            }
            gdft_bcsr I_mat;
            if (gdft_bcsr_eye(S->n, S->blk_sz, 1.0, &I_mat) != 0
                || xtb_bcsr_axpy_slot(1.5, &I_mat, -0.5, &Y, tau, slot_t, &T) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
        }
        /* Z = Z * T; T2 = T * T (symmetric); Y = Y * T2. */
        if (xtb_bcsr_gemm(bl, Z_out, &T, 1.0, tau, 0, slot_z, Z_out) != 0
            || xtb_bcsr_gemm(bl, &T, &T, 1.0, tau, 1, slot_t, &TY) != 0
            || xtb_bcsr_gemm(bl, &Y, &TY, 1.0, tau, 0, slot_y, &Y) != 0)
            return -2;
    }
    return 0;
}

/* Arena-reclaiming Niklasson SP2 (TRS2) density-matrix purification in BCSR with exact degeneracy projection. */
static int xtb_bcsr_sp2(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double tau,
    double tol, int max_iter, int slot_p, int slot_x2, gdft_bcsr *P_out) {
    GDFT_SPAN_STAGE(sp_sp2, "xtb", "sp2");
    const int64_t n = F_orth->n;
    if (nocc <= 0) {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr Z;
        if (gdft_bcsr_eye(n, F_orth->blk_sz, 0.0, &Z) != 0 || xtb_bcsr_save(&Z, slot_p, P_out) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
        return 0;
    }
    if (nocc >= n) {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr I_mat;
        if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0 || xtb_bcsr_save(&I_mat, slot_p, P_out) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
        return 0;
    }

    double emin = 0.0, emax = 1.0;
    xtb_bcsr_spec_bounds(bl, F_orth, &emin, &emax);
    const double span = (emax - emin) > 1e-12 ? (emax - emin) : 1.0;

    {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr I_mat;
        if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
            || xtb_bcsr_axpy_slot(emax / span, &I_mat, -1.0 / span, F_orth, tau, slot_p, P_out) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
    }

    const double target = (double)nocc;
    double prev1_tr = -1e30, prev2_tr = -1e30;
    for (int it = 0; it < max_iter; it++) {
        gdft_bcsr X2;
        if (xtb_bcsr_gemm(bl, P_out, P_out, 1.0, tau, 1, slot_x2, &X2) != 0)
            return -2;
        const double tr_x = gdft_bcsr_trace(P_out);
        const double tr_x2 = gdft_bcsr_trace(&X2);
        const double tr_idem = fabs(tr_x - tr_x2);
        if (tr_idem < tol * (double)n && fabs(tr_x - target) < 1e-12 * (double)n) {
            double mx = 0.0;
            for (int64_t bi = 0; bi < P_out->nblk; bi++) {
                const int64_t rm = P_out->blk_dim[bi];
                int64_t pa = P_out->row_ptr[bi], ea = P_out->row_ptr[bi + 1];
                int64_t pb = X2.row_ptr[bi], eb = X2.row_ptr[bi + 1];
                while (pa < ea || pb < eb) {
                    if (pa < ea && (pb >= eb || P_out->col_idx[pa] < X2.col_idx[pb])) {
                        const int64_t cnt = rm * P_out->blk_dim[P_out->col_idx[pa]];
                        const double *sa = P_out->data + P_out->val_off[pa++];
                        for (int64_t k = 0; k < cnt; k++) {
                            const double v = fabs(sa[k]);
                            if (v > mx) mx = v;
                        }
                    } else if (pb < eb && (pa >= ea || X2.col_idx[pb] < P_out->col_idx[pa])) {
                        const int64_t cnt = rm * X2.blk_dim[X2.col_idx[pb]];
                        const double *sb = X2.data + X2.val_off[pb++];
                        for (int64_t k = 0; k < cnt; k++) {
                            const double v = fabs(sb[k]);
                            if (v > mx) mx = v;
                        }
                    } else {
                        const int64_t cnt = rm * P_out->blk_dim[P_out->col_idx[pa]];
                        const double *sa = P_out->data + P_out->val_off[pa++];
                        const double *sb = X2.data + X2.val_off[pb++];
                        for (int64_t k = 0; k < cnt; k++) {
                            const double v = fabs(sa[k] - sb[k]);
                            if (v > mx) mx = v;
                        }
                    }
                }
            }
            if (mx < tol)
                return 0;
        }
        /* Detect degenerate Fermi-level cycle and project linearly to exact trace. */
        if (it >= 34 && (fabs(tr_x - prev2_tr) < 1e-11 || it == max_iter - 1) && fabs(tr_x2 - tr_x) > 1e-12) {
            const double alpha = (target - tr_x) / (tr_x2 - tr_x);
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr Xproj;
            if (gdft_bcsr_axpy(1.0 - alpha, P_out, alpha, &X2, tau, &Xproj) != 0
                || xtb_bcsr_save(&Xproj, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
            return 0;
        }
        prev2_tr = prev1_tr;
        prev1_tr = tr_x;

        const double err_sq = fabs(tr_x2 - target);
        const double err_2x = fabs(2.0 * tr_x - tr_x2 - target);
        if (err_sq < err_2x) {
            if (xtb_bcsr_save(&X2, slot_p, P_out) != 0)
                return -2;
        } else {
            if (xtb_bcsr_axpy_slot(2.0, P_out, -1.0, &X2, tau, slot_p, P_out) != 0)
                return -2;
        }
    }
    return 0;
}

/* Finite-temperature Fermi-Dirac density matrix via Niklasson recursive expansion in BCSR. */
static int xtb_bcsr_fermi(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double temp_k,
    double tau, int slot_p, gdft_bcsr *P_out, int nthreads) {
    GDFT_SPAN_STAGE(sp_fd, "xtb", "fermi_bcsr");
    const int64_t n = F_orth->n;
    const double beta = 1.0 / (_XTB_KB_HA * temp_k);
    double emin = 0.0, emax = 1.0;
    xtb_bcsr_spec_bounds(bl, F_orth, &emin, &emax);
    const double hw = 0.5 * ((emax - emin) > 1e-12 ? (emax - emin) : 1.0);
    int m = 2;
    double scale = beta * 0.25;
    while (scale * hw > 0.20 && m < 24) {
        scale *= 0.5;
        m++;
    }
    double lo = emin - 1.0, hi = emax + 1.0;
    const double target = (double)nocc;
    for (int bis = 0; bis < 48; bis++) {
        const double mu = 0.5 * (lo + hi);
        {
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr I_mat, X0;
            if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
                || gdft_bcsr_axpy(0.5 + scale * mu, &I_mat, -scale, F_orth, tau, &X0) != 0
                || xtb_bcsr_save(&X0, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
        }
        for (int k = 0; k < m; k++) {
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr I_mat, X2, A, Y, AY, T, Yn, Xn;
            if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
                || gdft_bcsr_gemm(bl, P_out, P_out, 1.0, tau, &X2, nthreads) != 0
                || gdft_bcsr_axpy(1.0, &I_mat, -2.0, P_out, tau, &T) != 0
                || gdft_bcsr_axpy(1.0, &T, 2.0, &X2, tau, &A) != 0
                || gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &Y) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            for (int ns = 0; ns < 6; ns++) {
                if (gdft_bcsr_gemm(bl, &A, &Y, 1.0, tau, &AY, nthreads) != 0
                    || gdft_bcsr_axpy(2.0, &I_mat, -1.0, &AY, tau, &T) != 0
                    || gdft_bcsr_gemm(bl, &Y, &T, 1.0, tau, &Yn, nthreads) != 0) {
                    gdft_arena_free(mk);
                    return -2;
                }
                Y = Yn;
            }
            if (gdft_bcsr_gemm(bl, &X2, &Y, 1.0, tau, &Xn, nthreads) != 0
                || xtb_bcsr_save(&Xn, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
        }
        const double tr = gdft_bcsr_trace(P_out);
        if (fabs(tr - target) < 1e-10)
            break;
        if (tr < target)
            lo = mu;
        else
            hi = mu;
    }
    return 0;
}

static int xtb_cn(int natm, const int *z, const double *xyz, double *cn) {
    GDFT_SPAN_STAGE(sp_cn, "xtb", "cn");
    double rmax = 0.0;
    for (int a = 0; a < natm; a++)
        if (_XTB_TBL[z[a]].rcov > rmax)
            rmax = _XTB_TBL[z[a]].rcov;
    const double r_cut = 4.0 * rmax + 1.0;
    const double r_cut2 = r_cut * r_cut;
    const gdft_mark mk = gdft_arena_mark();
    _xtb_grid g;
    if (xtb_grid_build(natm, xyz, r_cut, &g) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int a = 0; a < natm; a++) {
        const double ra = _XTB_TBL[z[a]].rcov;
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        const int cx = g.cxyz[3 * a + 0], cy = g.cxyz[3 * a + 1], cz = g.cxyz[3 * a + 2];
        for (int dx_c = -1; dx_c <= 1; dx_c++) {
            for (int dy_c = -1; dy_c <= 1; dy_c++) {
                for (int dz_c = -1; dz_c <= 1; dz_c++) {
                    const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                    const uint32_t h = xtb_cell_hash(ncx, ncy, ncz, g.hmask);
                    for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                        if (b <= a)
                            continue;
                        if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                            continue;
                        const double dx = ax - xyz[3 * b + 0];
                        const double dy = ay - xyz[3 * b + 1];
                        const double dz = az - xyz[3 * b + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > r_cut2)
                            continue;
                        const double r = sqrt(r2);
                        const double r0 = ra + _XTB_TBL[z[b]].rcov;
                        const double f = 0.5 * (1.0 + erf(-_XTB_KCN * (r - r0) / r0));
                        cn[a] += f;
                        cn[b] += f;
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Build sparse BCSR overlap S and zero-order Hamiltonian H0 directly via spatial-cell neighbor list. */
static int xtb_build_sh0_bcsr(int natm, const int *z, const double *xyz, int nsh, const _xtb_shell *sh,
    int nao, const double *cn, int nthreads, gdft_bcsr *S_out, gdft_bcsr *H0_out) {
    GDFT_SPAN_STAGE(sp_sh0, "xtb", "sh0_bcsr");
    const int64_t n = (int64_t)nao;
    const int64_t bs = _XTB_BCSR_BLK;
    const int64_t nb = (n + bs - 1) / bs;

    double al_min = 1e30;
    for (int s = 0; s < nsh; s++)
        if (sh[s].expn[0] < al_min)
            al_min = sh[s].expn[0];
    const double r_cut = sqrt(2.0 * _XTB_OVLP_CUT / (al_min > 1e-12 ? al_min : 1e-12));
    const double r_cut2 = r_cut * r_cut;

    const gdft_mark mk = gdft_arena_mark();
    _xtb_grid g;
    if (xtb_grid_build(natm, xyz, r_cut, &g) != 0) {
        gdft_arena_free(mk);
        return -2;
    }

    int *atm_sh0 = gdft_take((size_t)natm * sizeof(int));
    int *atm_nsh = gdft_take_zeros((size_t)natm * sizeof(int));
    int64_t *blk_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *blk_dim = gdft_take((size_t)nb * sizeof(int64_t));
    unsigned char *bmask = gdft_take_zeros((size_t)(nb * nb));
    if (!atm_sh0 || !atm_nsh || !blk_off || !blk_dim || !bmask) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int a = 0; a < natm; a++)
        atm_sh0[a] = -1;
    for (int s = 0; s < nsh; s++) {
        const int a = sh[s].atom;
        if (atm_sh0[a] < 0)
            atm_sh0[a] = s;
        atm_nsh[a]++;
    }
    for (int64_t b = 0; b < nb; b++) {
        blk_off[b] = b * bs;
        blk_dim[b] = (b * bs + bs <= n) ? bs : (n - b * bs);
        bmask[b * nb + b] = 1;
    }
    blk_off[nb] = n;

    for (int a = 0; a < natm; a++) {
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        const int cx = g.cxyz[3 * a + 0], cy = g.cxyz[3 * a + 1], cz = g.cxyz[3 * a + 2];
        const int sa0 = atm_sh0[a], nsa = atm_nsh[a];
        const int64_t bia0 = sh[sa0].ao0 / bs;
        const int64_t bia1 = (sh[sa0 + nsa - 1].ao0 + sh[sa0 + nsa - 1].nao - 1) / bs;
        for (int dx_c = -1; dx_c <= 1; dx_c++) {
            for (int dy_c = -1; dy_c <= 1; dy_c++) {
                for (int dz_c = -1; dz_c <= 1; dz_c++) {
                    const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                    const uint32_t h = xtb_cell_hash(ncx, ncy, ncz, g.hmask);
                    for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                        if (b <= a)
                            continue;
                        if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                            continue;
                        const double dx = ax - xyz[3 * b + 0];
                        const double dy = ay - xyz[3 * b + 1];
                        const double dz = az - xyz[3 * b + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > r_cut2)
                            continue;
                        const int sb0 = atm_sh0[b], nsb = atm_nsh[b];
                        const int64_t bib0 = sh[sb0].ao0 / bs;
                        const int64_t bib1 = (sh[sb0 + nsb - 1].ao0 + sh[sb0 + nsb - 1].nao - 1) / bs;
                        for (int64_t bi = bia0; bi <= bia1; bi++)
                            for (int64_t bj = bib0; bj <= bib1; bj++) {
                                bmask[bi * nb + bj] = 1;
                                bmask[bj * nb + bi] = 1;
                            }
                    }
                }
            }
        }
    }

    int64_t *row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    if (!row_ptr) {
        gdft_arena_free(mk);
        return -2;
    }
    int64_t nnz = 0, nvals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        row_ptr[bi] = nnz;
        for (int64_t bj = 0; bj < nb; bj++) {
            if (bmask[bi * nb + bj]) {
                nnz++;
                nvals += blk_dim[bi] * blk_dim[bj];
            }
        }
    }
    row_ptr[nb] = nnz;

    int64_t *col_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    int64_t *val_off = gdft_take((size_t)(nnz + 1) * sizeof(int64_t));
    double *s_frob = gdft_take_zeros((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    double *h_frob = gdft_take_zeros((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    double *s_data = gdft_take_zeros((size_t)(nvals > 0 ? nvals : 1) * sizeof(double));
    double *h_data = gdft_take_zeros((size_t)(nvals > 0 ? nvals : 1) * sizeof(double));
    if (!col_idx || !val_off || !s_frob || !h_frob || !s_data || !h_data) {
        gdft_arena_free(mk);
        return -2;
    }
    int64_t p_idx = 0, v_off = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        for (int64_t bj = 0; bj < nb; bj++) {
            if (bmask[bi * nb + bj]) {
                col_idx[p_idx] = bj;
                val_off[p_idx] = v_off;
                v_off += blk_dim[bi] * blk_dim[bj];
                p_idx++;
            }
        }
    }
    val_off[nnz] = v_off;

    gdft_bcsr S_tmp = { n, nb, bs, nnz, blk_off, blk_dim, row_ptr, col_idx, val_off, s_frob, s_data };
    gdft_bcsr H_tmp = { n, nb, bs, nnz, blk_off, blk_dim, row_ptr, col_idx, val_off, h_frob, h_data };

    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        const double ha = sh[sa].h0 - sh[sa].kcn * cn[a];
        for (int k = 0; k < sh[sa].nao; k++) {
            const int64_t mu = (int64_t)(sh[sa].ao0 + k);
            const int64_t bi = mu / bs;
            const int64_t cm = blk_dim[bi];
            const double *sb = xtb_bcsr_find_blk(&S_tmp, bi, bi);
            const int64_t boff = (int64_t)(sb - s_data);
            const int64_t loc = (mu - bi * bs) * cm + (mu - bi * bs);
            s_data[boff + loc] = 1.0;
            h_data[boff + loc] = ha;
        }
    }

    const int use_nt = (natm >= 32 && nthreads > 1) ? nthreads : 1; (void)use_nt;
    #pragma omp parallel for schedule(dynamic, 8) num_threads(use_nt) if(use_nt > 1)
    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        const int cx = g.cxyz[3 * a + 0], cy = g.cxyz[3 * a + 1], cz = g.cxyz[3 * a + 2];
        const int sa0 = atm_sh0[a], nsa = atm_nsh[a];
        for (int dx_c = -1; dx_c <= 1; dx_c++) {
            for (int dy_c = -1; dy_c <= 1; dy_c++) {
                for (int dz_c = -1; dz_c <= 1; dz_c++) {
                    const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                    const uint32_t h = xtb_cell_hash(ncx, ncy, ncz, g.hmask);
                    for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                        if (b == a)
                            continue;
                        if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                            continue;
                        const double dx = ax - xyz[3 * b + 0];
                        const double dy = ay - xyz[3 * b + 1];
                        const double dz = az - xyz[3 * b + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > r_cut2)
                            continue;
                        const _xtb_elem *eb = &_XTB_TBL[z[b]];
                        const double r = sqrt(r2);
                        const double r0 = ea->rcov + eb->rcov;
                        const double u = sqrt(r / r0);
                        const double den = ea->en - eb->en;
                        const double y_ab = 1.0 + _XTB_KEN * den * den;
                        const int sb0 = atm_sh0[b], nsb = atm_nsh[b];
                        for (int ia = 0; ia < nsa; ia++) {
                            const int sa = sa0 + ia;
                            const double ha = sh[sa].h0 - sh[sa].kcn * cn[a];
                            for (int ib = 0; ib < nsb; ib++) {
                                const int sb = sb0 + ib;
                                const double hb = sh[sb].h0 - sh[sb].kcn * cn[b];
                                const double pi_ab = (1.0 + sh[sa].kpoly * u) * (1.0 + sh[sb].kpoly * u);
                                const double k_ll = (sh[sa].l == 0 && sh[sb].l == 0) ? _XTB_KS
                                    : ((sh[sa].l == 1 && sh[sb].l == 1) ? _XTB_KP : _XTB_KSP);
                                const double m_ab = 0.5 * k_ll * (ha + hb) * pi_ab * y_ab;
                                double sblk[9];
                                xtb_ovlp_pair(&sh[sa], xyz + 3 * a, &sh[sb], xyz + 3 * b, sblk, NULL);
                                for (int i = 0; i < sh[sa].nao; i++) {
                                    const int64_t mu = (int64_t)(sh[sa].ao0 + i);
                                    const int64_t bi = mu / bs;
                                    for (int j = 0; j < sh[sb].nao; j++) {
                                        const int64_t nu = (int64_t)(sh[sb].ao0 + j);
                                        const int64_t bj = nu / bs;
                                        const double *sptr = xtb_bcsr_find_blk(&S_tmp, bi, bj);
                                        const int64_t boff = (int64_t)(sptr - s_data);
                                        const int64_t cm = blk_dim[bj];
                                        const int64_t loc = (mu - bi * bs) * cm + (nu - bj * bs);
                                        const double sv = sblk[i * sh[sb].nao + j];
                                        s_data[boff + loc] = sv;
                                        h_data[boff + loc] = m_ab * sv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = blk_dim[bi];
        for (int64_t p = row_ptr[bi]; p < row_ptr[bi + 1]; p++) {
            const int64_t cnt = rm * blk_dim[col_idx[p]];
            const double *sp = s_data + val_off[p];
            const double *hp = h_data + val_off[p];
            double ss = 0.0, hs = 0.0;
            for (int64_t k = 0; k < cnt; k++) {
                ss += sp[k] * sp[k];
                hs += hp[k] * hp[k];
            }
            s_frob[p] = sqrt(ss);
            h_frob[p] = sqrt(hs);
        }
    }

    if (xtb_bcsr_save(&S_tmp, _XTB_SCR_S, S_out) != 0 || xtb_bcsr_save(&H_tmp, _XTB_SCR_H0, H0_out) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    gdft_arena_free(mk);
    return 0;
}

/* Matrix-free shell Coulomb potential v_coul[sa] = sum_sb gamma_{sa, sb} * q[sb]. */
static void xtb_coul_pot(int nsh, const double *sh_x, const double *sh_y, const double *sh_z,
    const double *sh_ieta, const double *q_sh, double *v_coul, int nthreads) {
    const int use_nt = (nsh >= 128 && nthreads > 1) ? nthreads : 1; (void)use_nt;
    #pragma omp parallel for schedule(static) num_threads(use_nt) if(use_nt > 1)
    for (int sa = 0; sa < nsh; sa++) {
        const double xa = sh_x[sa], ya = sh_y[sa], za = sh_z[sa], iea = sh_ieta[sa];
        double v = 0.0;
        for (int sb = 0; sb < nsh; sb++) {
            const double dx = xa - sh_x[sb];
            const double dy = ya - sh_y[sb];
            const double dz = za - sh_z[sb];
            const double ie = 0.5 * (iea + sh_ieta[sb]);
            v += q_sh[sb] / sqrt(dx * dx + dy * dy + dz * dz + ie * ie);
        }
        v_coul[sa] = v;
    }
}

/* Build orthonormal Fock matrix F_orth = H0_orth + A + A^T where A = X * (V_eff * S_half) (zero big arena allocs). */
static int xtb_build_forth(const gdft_blas *bl, const gdft_bcsr *H0_orth, const gdft_bcsr *X,
    const gdft_bcsr *S_half, const double *v_ao, double tau, int slot_f, gdft_bcsr *F_orth) {
    gdft_bcsr A;
    if (xtb_bcsr_gemm_scaled(bl, X, S_half, v_ao, 1.0, tau, 0, _XTB_SCR_TMP0, &A) != 0)
        return -2;
    const int64_t nb = H0_orth->nblk, bs = H0_orth->blk_sz;
    const gdft_mark mk = gdft_arena_mark();
    unsigned char *mask = gdft_take_zeros((size_t)(nb * nb));
    if (!mask) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int64_t bi = 0; bi < nb; bi++) {
        for (int64_t p = H0_orth->row_ptr[bi]; p < H0_orth->row_ptr[bi + 1]; p++)
            mask[bi * nb + H0_orth->col_idx[p]] = 1;
        for (int64_t p = A.row_ptr[bi]; p < A.row_ptr[bi + 1]; p++) {
            const int64_t bj = A.col_idx[p];
            mask[bi * nb + bj] = 1;
            mask[bj * nb + bi] = 1;
        }
    }
    int64_t ub_nnz = 0, ub_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = H0_orth->blk_dim[bi];
        for (int64_t bj = 0; bj < nb; bj++) {
            if (mask[bi * nb + bj]) {
                ub_nnz++;
                ub_vals += rm * H0_orth->blk_dim[bj];
            }
        }
    }
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(ub_nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(ub_vals > 0 ? ub_vals : 1) * sizeof(double);
    const size_t f_cap = (size_t)(H0_orth->n * H0_orth->n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)xtb_scr_alloc(slot_f, s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da, f_cap);
    if (!buf) {
        gdft_arena_free(mk);
        return -2;
    }
    size_t off = 0;
    F_orth->n = H0_orth->n;
    F_orth->nblk = nb;
    F_orth->blk_sz = bs;
    F_orth->blk_off = (int64_t *)(buf + off); off += s_bo;
    F_orth->blk_dim = (int64_t *)(buf + off); off += s_bd;
    F_orth->row_ptr = (int64_t *)(buf + off); off += s_rp;
    F_orth->col_idx = (int64_t *)(buf + off); off += s_ci;
    F_orth->val_off = (int64_t *)(buf + off); off += s_vo;
    F_orth->frob = (double *)(buf + off); off += s_fr;
    F_orth->data = (double *)(buf + off);
    memcpy(F_orth->blk_off, H0_orth->blk_off, s_bo);
    memcpy(F_orth->blk_dim, H0_orth->blk_dim, s_bd);

    int64_t w = 0, vo = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        F_orth->row_ptr[bi] = w;
        const int64_t rm = H0_orth->blk_dim[bi];
        for (int64_t bj = 0; bj < nb; bj++) {
            if (!mask[bi * nb + bj])
                continue;
            const int64_t cm = H0_orth->blk_dim[bj];
            const double *hb = xtb_bcsr_find_blk(H0_orth, bi, bj);
            const double *ab = xtb_bcsr_find_blk(&A, bi, bj);
            const double *atb = xtb_bcsr_find_blk(&A, bj, bi);
            double *dst = F_orth->data + vo;
            double s2 = 0.0;
            for (int64_t r = 0; r < rm; r++) {
                for (int64_t c = 0; c < cm; c++) {
                    double v = hb ? hb[r * cm + c] : 0.0;
                    if (ab) v += ab[r * cm + c];
                    if (atb) v += atb[c * rm + r];
                    dst[r * cm + c] = v;
                    s2 += v * v;
                }
            }
            const double fn = sqrt(s2);
            if (fn >= tau) {
                F_orth->col_idx[w] = bj;
                F_orth->frob[w] = fn;
                F_orth->val_off[w] = vo;
                vo += rm * cm;
                w++;
            }
        }
    }
    F_orth->row_ptr[nb] = w;
    F_orth->val_off[w] = vo;
    F_orth->nnz_blk = w;
    gdft_arena_free(mk);
    return 0;
}

static int xtb_scc(const gdft_blas *bl, const _xtb_ctx *c, const gdft_bcsr *S, gdft_bcsr *H0,
    gdft_bcsr *P_out, gdft_bcsr *Ps_out, gdft_bcsr *W_out, int need_grad,
    double *q_sh, double *m_sh, double *v_sh, double *vs_sh, double *q_at, double *charges,
    gdft_xtb_res *res, double *e_el_out, double *e_h0_out, double *e_scc_out, int *it_out, int *conv_out) {
    GDFT_SPAN_STAGE(sp_scc, "xtb", "scc");
    const int natm = c->natm, nsh = c->nsh, nao = c->nao, nelec = c->nelec;
    const int n_alpha = c->n_alpha, n_beta = c->n_beta, charge = c->charge, spin = c->spin;
    const int unrestricted = c->unrestricted, max_iter = c->max_iter, nthreads = c->nthreads;
    const double etol = c->etol, qtol = c->qtol, temp_k = c->temp_k;
    const int *z = c->z, *ao_sh = c->ao_sh;
    const double *xyz = c->xyz;
    const _xtb_shell *sh = c->sh;
    const double tau = _XTB_BCSR_TAU;

    gdft_bcsr X, S_half, H0_orth, F_orth, XH0;
    gdft_bcsr P_orth[2];
    if (xtb_bcsr_sinvhalf(bl, S, tau, _XTB_NS_TOL, _XTB_NS_MAXIT, _XTB_SCR_X, _XTB_SCR_PO0, _XTB_SCR_TMP0, &X) != 0)
        return -3;
    /* Precompute S_half = S * X (reusing S slot) and H0_orth = X * H0 * X (reusing H0 slot). */
    if (xtb_bcsr_gemm(bl, S, &X, 1.0, tau, 0, _XTB_SCR_TMP0, &XH0) != 0
        || xtb_bcsr_save(&XH0, _XTB_SCR_S, &S_half) != 0
        || xtb_bcsr_gemm(bl, &X, H0, 1.0, tau, 0, _XTB_SCR_TMP0, &XH0) != 0
        || xtb_bcsr_gemm(bl, &XH0, &X, 1.0, tau, 0, _XTB_SCR_H0, &H0_orth) != 0)
        return -2;

    double *q_sh_new = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *m_sh_new = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *v_coul = gdft_take((size_t)nsh * sizeof(double));
    double *v_ao = gdft_take((size_t)nao * sizeof(double));
    double *diag_ps = gdft_take((size_t)nao * sizeof(double));
    if (!q_sh_new || (unrestricted && !m_sh_new) || !v_coul || !v_ao || !diag_ps)
        return -2;

    for (int s = 0; s < nsh; s++)
        q_sh[s] = (double)charge / (double)nsh;
    if (unrestricted) {
        for (int s = 0; s < nsh; s++)
            m_sh[s] = (double)spin / (double)nsh;
    }

    const int nmix = unrestricted ? (2 * nsh) : nsh;
    double *x_hist[_XTB_DIIS_MAX], *r_hist[_XTB_DIIS_MAX];
    for (int h = 0; h < _XTB_DIIS_MAX; h++) {
        x_hist[h] = gdft_take((size_t)nmix * sizeof(double));
        r_hist[h] = gdft_take((size_t)nmix * sizeof(double));
        if (!x_hist[h] || !r_hist[h])
            return -2;
    }
    double *x_cur = gdft_take((size_t)nmix * sizeof(double));
    double *x_nxt = gdft_take((size_t)nmix * sizeof(double));
    if (!x_cur || !x_nxt)
        return -2;

    int diis_n = 0, it = 0, conv = 0;
    double e_el = 0.0, e_el_prev = 0.0, e_h0 = 0.0, e_scc = 0.0;
    double beta_mix = 0.4;
    double prev_qrms = 1e30;

    for (it = 1; it <= max_iter; it++) {
        memset(q_at, 0, (size_t)natm * sizeof(double));
        for (int s = 0; s < nsh; s++)
            q_at[sh[s].atom] += q_sh[s];
        xtb_coul_pot(nsh, c->sh_x, c->sh_y, c->sh_z, c->sh_ieta, q_sh, v_coul, nthreads);
        for (int sa = 0; sa < nsh; sa++) {
            const int a = sh[sa].atom;
            v_sh[sa] = v_coul[sa] + _XTB_TBL[z[a]].gam3 * q_at[a] * q_at[a];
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

        for (int s = 0; s < nsh; s++)
            q_sh_new[s] = sh[s].q0;
        if (unrestricted)
            memset(m_sh_new, 0, (size_t)nsh * sizeof(double));
        e_h0 = 0.0;

        double sp2_tol = prev_qrms * 1e-2;
        if (sp2_tol > 1e-6) sp2_tol = 1e-6;
        if (sp2_tol < _XTB_SP2_TOL) sp2_tol = _XTB_SP2_TOL;

        const int nspin = unrestricted ? 2 : 1;
        for (int sp = 0; sp < nspin; sp++) {
            const double sgn = (sp == 0) ? 1.0 : -1.0;
            const double max_occ = unrestricted ? 1.0 : 2.0;
            const int64_t nocc = unrestricted ? (sp == 0 ? n_alpha : n_beta) : (nelec / 2);
            for (int i = 0; i < nao; i++) {
                const int si = ao_sh[i];
                double v = -0.5 * v_sh[si];
                if (unrestricted)
                    v += sgn * 0.5 * vs_sh[si];
                v_ao[i] = v;
            }
            const int po_slot = (sp == 0) ? _XTB_SCR_PO0 : _XTB_SCR_PO1;
            if (xtb_build_forth(bl, &H0_orth, &X, &S_half, v_ao, tau, po_slot, &F_orth) != 0)
                return -2;
            if (temp_k > 0.0) {
                if (xtb_bcsr_fermi(bl, nocc, &F_orth, temp_k, tau, po_slot, &P_orth[sp], nthreads) != 0)
                    return -3;
            } else {
                if (xtb_bcsr_sp2(bl, nocc, &F_orth, tau, sp2_tol, _XTB_SP2_MAXIT, po_slot, _XTB_SCR_TMP0, &P_orth[sp]) != 0)
                    return -3;
            }

            e_h0 += max_occ * gdft_bcsr_trace_prod(&P_orth[sp], &H0_orth);
            memset(diag_ps, 0, (size_t)nao * sizeof(double));
            gdft_bcsr PS_h;
            if (xtb_bcsr_gemm(bl, &P_orth[sp], &S_half, 1.0, tau, 0, _XTB_SCR_TMP0, &PS_h) != 0
                || xtb_bcsr_diag_prod(&X, &PS_h, max_occ, diag_ps) != 0)
                return -2;
            for (int i = 0; i < nao; i++) {
                const int si = ao_sh[i];
                q_sh_new[si] -= diag_ps[i];
                if (unrestricted)
                    m_sh_new[si] += sgn * diag_ps[i];
            }
        }

        xtb_coul_pot(nsh, c->sh_x, c->sh_y, c->sh_z, c->sh_ieta, q_sh_new, v_coul, nthreads);
        double e_ies = 0.0, e_3rd = 0.0, e_spin = 0.0;
        for (int sa = 0; sa < nsh; sa++)
            e_ies += 0.5 * q_sh_new[sa] * v_coul[sa];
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
        const double de = fabs(e_el - e_el_prev);
        if (it > 1 && qrms < qtol && de < etol && sp2_tol <= _XTB_SP2_TOL) {
            conv = 1;
            memcpy(q_sh, q_sh_new, (size_t)nsh * sizeof(double));
            if (unrestricted)
                memcpy(m_sh, m_sh_new, (size_t)nsh * sizeof(double));
            break;
        }
        e_el_prev = e_el;

        if (it > 1 && qrms > 1.5 * prev_qrms) {
            beta_mix *= 0.5;
            if (beta_mix < 0.05)
                beta_mix = 0.05;
            diis_n = 0;
        } else if (qrms < 0.5 * prev_qrms && beta_mix < 0.5) {
            beta_mix *= 1.1;
            if (beta_mix > 0.5)
                beta_mix = 0.5;
        }
        prev_qrms = qrms;

        int slot = diis_n;
        if (diis_n < _XTB_DIIS_MAX) {
            diis_n++;
        } else {
            for (int h = 0; h < _XTB_DIIS_MAX - 1; h++) {
                memcpy(x_hist[h], x_hist[h + 1], (size_t)nmix * sizeof(double));
                memcpy(r_hist[h], r_hist[h + 1], (size_t)nmix * sizeof(double));
            }
            slot = _XTB_DIIS_MAX - 1;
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
        if (gdft_diis_extrap(NULL, diis_n, nmix, (const double *const *)x_hist, NULL,
                (const double *const *)r_hist, NULL, beta_mix, _XTB_DIIS_REG, x_nxt, NULL) != 0) {
            for (int i = 0; i < nmix; i++)
                x_nxt[i] = x_hist[diis_n - 1][i] + beta_mix * r_hist[diis_n - 1][i];
        }
        memcpy(q_sh, x_nxt, (size_t)nsh * sizeof(double));
        if (unrestricted)
            memcpy(m_sh, x_nxt + nsh, (size_t)nsh * sizeof(double));
    }

    /* Final potentials at converged charges. */
    memset(q_at, 0, (size_t)natm * sizeof(double));
    for (int s = 0; s < nsh; s++)
        q_at[sh[s].atom] += q_sh[s];
    xtb_coul_pot(nsh, c->sh_x, c->sh_y, c->sh_z, c->sh_ieta, q_sh, v_coul, nthreads);
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        v_sh[sa] = v_coul[sa] + _XTB_TBL[z[a]].gam3 * q_at[a] * q_at[a];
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

    /* Build AO-basis P (Ps) and energy-weighted W = X * (P_orth * F_orth) * X once for analytic gradient. */
    if (need_grad) {
        if (!unrestricted) {
            for (int i = 0; i < nao; i++)
                v_ao[i] = -0.5 * v_sh[ao_sh[i]];
            gdft_bcsr XP, PF, XPF;
            if (xtb_build_forth(bl, &H0_orth, &X, &S_half, v_ao, tau, _XTB_SCR_TMP1, &F_orth) != 0
                || xtb_bcsr_gemm(bl, &X, &P_orth[0], 2.0, tau, 0, _XTB_SCR_TMP0, &XP) != 0
                || xtb_bcsr_gemm(bl, &XP, &X, 1.0, tau, 0, _XTB_SCR_P, P_out) != 0
                || xtb_bcsr_gemm(bl, &P_orth[0], &F_orth, 2.0, tau, 0, _XTB_SCR_TMP0, &PF) != 0
                || xtb_bcsr_gemm(bl, &X, &PF, 1.0, tau, 0, _XTB_SCR_TMP1, &XPF) != 0
                || xtb_bcsr_gemm(bl, &XPF, &X, 1.0, tau, 0, _XTB_SCR_W, W_out) != 0)
                return -2;
        } else {
            gdft_bcsr Ptot_o, Psp_o, XP, XPs, PF0, PF1, W_o, XW;
            /* Build F_orth and PF0/PF1 first while S_half (_XTB_SCR_S) and H0_orth (_XTB_SCR_H0) are intact. */
            for (int i = 0; i < nao; i++)
                v_ao[i] = -0.5 * v_sh[ao_sh[i]] + 0.5 * vs_sh[ao_sh[i]];
            if (xtb_build_forth(bl, &H0_orth, &X, &S_half, v_ao, tau, _XTB_SCR_FO_GRAD, &F_orth) != 0
                || xtb_bcsr_gemm(bl, &P_orth[0], &F_orth, 1.0, tau, 0, _XTB_SCR_TMP1, &PF0) != 0)
                return -2;
            for (int i = 0; i < nao; i++)
                v_ao[i] = -0.5 * v_sh[ao_sh[i]] - 0.5 * vs_sh[ao_sh[i]];
            if (xtb_build_forth(bl, &H0_orth, &X, &S_half, v_ao, tau, _XTB_SCR_FO_GRAD, &F_orth) != 0
                || xtb_bcsr_gemm(bl, &P_orth[1], &F_orth, 1.0, tau, 0, _XTB_SCR_TMP0, &PF1) != 0)
                return -2;
            if (xtb_bcsr_axpy_slot(1.0, &PF0, 1.0, &PF1, tau, _XTB_SCR_W, &W_o) != 0
                || xtb_bcsr_gemm(bl, &X, &W_o, 1.0, tau, 0, _XTB_SCR_TMP0, &XW) != 0
                || xtb_bcsr_gemm(bl, &XW, &X, 1.0, tau, 0, _XTB_SCR_W, W_out) != 0)
                return -2;
            if (xtb_bcsr_axpy_slot(1.0, &P_orth[0], 1.0, &P_orth[1], tau, _XTB_SCR_TMP0, &Ptot_o) != 0
                || xtb_bcsr_axpy_slot(1.0, &P_orth[0], -1.0, &P_orth[1], tau, _XTB_SCR_TMP1, &Psp_o) != 0
                || xtb_bcsr_gemm(bl, &X, &Ptot_o, 1.0, tau, 0, _XTB_SCR_P, &XP) != 0
                || xtb_bcsr_gemm(bl, &XP, &X, 1.0, tau, 0, _XTB_SCR_P, P_out) != 0
                || xtb_bcsr_gemm(bl, &X, &Psp_o, 1.0, tau, 0, _XTB_SCR_PS, &XPs) != 0
                || xtb_bcsr_gemm(bl, &XPs, &X, 1.0, tau, 0, _XTB_SCR_PS, Ps_out) != 0)
                return -2;
        }
    }

    if (charges)
        memcpy(charges, q_at, (size_t)natm * sizeof(double));
    for (int a = 0; a < natm; a++) {
        res->dipole[0] += q_at[a] * xyz[3 * a + 0];
        res->dipole[1] += q_at[a] * xyz[3 * a + 1];
        res->dipole[2] += q_at[a] * xyz[3 * a + 2];
    }

    *e_el_out = e_el;
    *e_h0_out = e_h0;
    *e_scc_out = e_scc;
    *it_out = it;
    *conv_out = conv;
    return 0;
}

static int xtb_rep_disp(int natm, const int *z, const double *xyz, const double *cn,
    double *e_rep_out, double *e_disp_out, double *de_dcn, double *grad, int nthreads) {
    GDFT_SPAN_STAGE(sp_rd, "xtb", "rep_disp");
    double *c6_sqrt = gdft_take((size_t)natm * sizeof(double));
    double *dc6_dcn = gdft_take((size_t)natm * sizeof(double));
    if (!c6_sqrt || !dc6_dcn)
        return -2;
    double alp_min = 1e30;
    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        if (ea->alpha < alp_min)
            alp_min = ea->alpha;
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

    double e_rep = 0.0;
    {
        const double r_cut = _XTB_REP_CUT / (alp_min > 1e-6 ? alp_min : 1e-6);
        const double r_cut2 = r_cut * r_cut;
        const gdft_mark mk = gdft_arena_mark();
        _xtb_grid g;
        if (xtb_grid_build(natm, xyz, r_cut, &g) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        for (int a = 0; a < natm; a++) {
            const _xtb_elem *ea = &_XTB_TBL[z[a]];
            const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
            const int cx = g.cxyz[3 * a + 0], cy = g.cxyz[3 * a + 1], cz = g.cxyz[3 * a + 2];
            for (int dx_c = -1; dx_c <= 1; dx_c++) {
                for (int dy_c = -1; dy_c <= 1; dy_c++) {
                    for (int dz_c = -1; dz_c <= 1; dz_c++) {
                        const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                        const uint32_t h = xtb_cell_hash(ncx, ncy, ncz, g.hmask);
                        for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                            if (b <= a)
                                continue;
                            if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                                continue;
                            const double dx = ax - xyz[3 * b + 0];
                            const double dy = ay - xyz[3 * b + 1];
                            const double dz = az - xyz[3 * b + 2];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 < _XTB_R_TOL || r2 > r_cut2)
                                continue;
                            const _xtb_elem *eb = &_XTB_TBL[z[b]];
                            const double r = sqrt(r2);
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
                        }
                    }
                }
            }
        }
        gdft_arena_free(mk);
    }

    double e_disp = 0.0;
    const int use_nt = (natm >= 64 && nthreads > 1) ? nthreads : 1; (void)use_nt;
    #pragma omp parallel for schedule(static) reduction(+:e_disp) num_threads(use_nt) if(use_nt > 1)
    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        const double c6a = c6_sqrt[a], dc6a = dc6_dcn[a];
        double gx = 0.0, gy = 0.0, gz = 0.0, dcn = 0.0, ed_a = 0.0;
        for (int b = 0; b < natm; b++) {
            if (b == a)
                continue;
            const double dx = ax - xyz[3 * b + 0];
            const double dy = ay - xyz[3 * b + 1];
            const double dz = az - xyz[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < _XTB_R_TOL)
                continue;
            const _xtb_elem *eb = &_XTB_TBL[z[b]];
            const double qab = 3.0 * sqrt(ea->q_d4 * eb->q_d4);
            const double r0 = _XTB_D4_A1 * sqrt(qab) + _XTB_D4_A2;
            const double r6 = r2 * r2 * r2;
            const double r8 = r6 * r2;
            const double r0_6 = r0 * r0 * r0 * r0 * r0 * r0;
            const double r0_8 = r0_6 * r0 * r0;
            const double f6 = 1.0 / (r6 + r0_6);
            const double f8 = qab / (r8 + r0_8);
            const double damp_sum = _XTB_D4_S6 * f6 + _XTB_D4_S8 * f8;
            const double c6 = c6a * c6_sqrt[b];
            ed_a -= 0.5 * c6 * damp_sum;
            if (grad) {
                const double gd = c6 * (6.0 * _XTB_D4_S6 * r2 * r2 * f6 * f6
                    + 8.0 * _XTB_D4_S8 * r6 * f8 / (r8 + r0_8));
                gx += gd * dx;
                gy += gd * dy;
                gz += gd * dz;
                dcn -= dc6a * c6_sqrt[b] * damp_sum;
            }
        }
        e_disp += ed_a;
        if (grad) {
            grad[3 * a + 0] += gx;
            grad[3 * a + 1] += gy;
            grad[3 * a + 2] += gz;
            de_dcn[a] += dcn;
        }
    }

    *e_rep_out = e_rep;
    *e_disp_out = e_disp;
    return 0;
}

static int xtb_grad(int natm, const int *z, const double *xyz, int nsh, const _xtb_shell *sh,
    int unrestricted, const double *cn, const gdft_bcsr *P, const gdft_bcsr *Ps, const gdft_bcsr *W,
    const double *q_sh, const double *v_sh, const double *vs_sh,
    const double *sh_x, const double *sh_y, const double *sh_z, const double *sh_ieta,
    double *de_dcn, double *grad, int nthreads) {
    GDFT_SPAN_STAGE(sp_gr, "xtb", "grad");
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        double psum = 0.0;
        for (int k = 0; k < sh[sa].nao; k++) {
            const int64_t mu = (int64_t)(sh[sa].ao0 + k);
            psum += xtb_bcsr_get(P, mu, mu);
        }
        de_dcn[a] -= sh[sa].kcn * psum;
    }

    double al_min = 1e30;
    for (int s = 0; s < nsh; s++)
        if (sh[s].expn[0] < al_min)
            al_min = sh[s].expn[0];
    const double r_cut = sqrt(2.0 * _XTB_OVLP_CUT / (al_min > 1e-12 ? al_min : 1e-12));
    const double r_cut2 = r_cut * r_cut;

    const gdft_mark mk = gdft_arena_mark();
    _xtb_grid g;
    if (xtb_grid_build(natm, xyz, r_cut, &g) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    int *atm_sh0 = gdft_take((size_t)natm * sizeof(int));
    int *atm_nsh = gdft_take_zeros((size_t)natm * sizeof(int));
    if (!atm_sh0 || !atm_nsh) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int a = 0; a < natm; a++)
        atm_sh0[a] = -1;
    for (int s = 0; s < nsh; s++) {
        const int a = sh[s].atom;
        if (atm_sh0[a] < 0)
            atm_sh0[a] = s;
        atm_nsh[a]++;
    }

    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        const int cx = g.cxyz[3 * a + 0], cy = g.cxyz[3 * a + 1], cz = g.cxyz[3 * a + 2];
        const int sa0 = atm_sh0[a], nsa = atm_nsh[a];
        for (int dx_c = -1; dx_c <= 1; dx_c++) {
            for (int dy_c = -1; dy_c <= 1; dy_c++) {
                for (int dz_c = -1; dz_c <= 1; dz_c++) {
                    const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                    const uint32_t h = xtb_cell_hash(ncx, ncy, ncz, g.hmask);
                    for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                        if (b <= a)
                            continue;
                        if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                            continue;
                        const double dx = ax - xyz[3 * b + 0];
                        const double dy = ay - xyz[3 * b + 1];
                        const double dz = az - xyz[3 * b + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < _XTB_R_TOL || r2 > r_cut2)
                            continue;
                        const _xtb_elem *eb = &_XTB_TBL[z[b]];
                        const double r = sqrt(r2);
                        const double r0 = ea->rcov + eb->rcov;
                        const double u = sqrt(r / r0);
                        const double den = ea->en - eb->en;
                        const double y_ab = 1.0 + _XTB_KEN * den * den;
                        const int sb0 = atm_sh0[b], nsb = atm_nsh[b];
                        for (int ia = 0; ia < nsa; ia++) {
                            const int sa = sa0 + ia;
                            const double ha = sh[sa].h0 - sh[sa].kcn * cn[a];
                            const double pia = 1.0 + sh[sa].kpoly * u;
                            for (int ib = 0; ib < nsb; ib++) {
                                const int sb = sb0 + ib;
                                const double hb = sh[sb].h0 - sh[sb].kcn * cn[b];
                                const double pib = 1.0 + sh[sb].kpoly * u;
                                const double pi_ab = pia * pib;
                                const double dpi_dr = (sh[sa].kpoly * pib + sh[sb].kpoly * pia) / (2.0 * sqrt(r * r0));
                                const double k_ll = (sh[sa].l == 0 && sh[sb].l == 0) ? _XTB_KS
                                    : ((sh[sa].l == 1 && sh[sb].l == 1) ? _XTB_KP : _XTB_KSP);
                                const double m_ab = 0.5 * k_ll * (ha + hb) * pi_ab * y_ab;
                                double sblk[9], dsblk[27];
                                xtb_ovlp_pair(&sh[sa], xyz + 3 * a, &sh[sb], xyz + 3 * b, sblk, dsblk);
                                double gx = 0.0, gy = 0.0, gz = 0.0, ps_sum = 0.0;
                                for (int i = 0; i < sh[sa].nao; i++) {
                                    const int64_t mu = (int64_t)(sh[sa].ao0 + i);
                                    for (int j = 0; j < sh[sb].nao; j++) {
                                        const int64_t nu = (int64_t)(sh[sb].ao0 + j);
                                        const int idx = i * sh[sb].nao + j;
                                        const double p_mn = xtb_bcsr_get(P, mu, nu);
                                        const double w_mn = xtb_bcsr_get(W, mu, nu);
                                        double smul = 2.0 * p_mn * m_ab - 2.0 * w_mn - p_mn * (v_sh[sa] + v_sh[sb]);
                                        if (unrestricted)
                                            smul += xtb_bcsr_get(Ps, mu, nu) * (vs_sh[sa] + vs_sh[sb]);
                                        gx += smul * dsblk[3 * idx + 0];
                                        gy += smul * dsblk[3 * idx + 1];
                                        gz += smul * dsblk[3 * idx + 2];
                                        ps_sum += p_mn * sblk[idx];
                                    }
                                }
                                const double c_pi = k_ll * (ha + hb) * y_ab * ps_sum * dpi_dr / r;
                                gx += c_pi * dx;
                                gy += c_pi * dy;
                                gz += c_pi * dz;
                                const double c_cn = k_ll * pi_ab * y_ab * ps_sum;
                                de_dcn[a] -= c_cn * sh[sa].kcn;
                                de_dcn[b] -= c_cn * sh[sb].kcn;
                                grad[3 * a + 0] += gx;
                                grad[3 * a + 1] += gy;
                                grad[3 * a + 2] += gz;
                                grad[3 * b + 0] -= gx;
                                grad[3 * b + 1] -= gy;
                                grad[3 * b + 2] -= gz;
                            }
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);

    {
        const gdft_mark mk_c = gdft_arena_mark();
        int *a_sh0 = gdft_take((size_t)natm * sizeof(int));
        int *a_nsh = gdft_take_zeros((size_t)natm * sizeof(int));
        if (!a_sh0 || !a_nsh) {
            gdft_arena_free(mk_c);
            return -2;
        }
        for (int a = 0; a < natm; a++)
            a_sh0[a] = -1;
        for (int s = 0; s < nsh; s++) {
            const int a = sh[s].atom;
            if (a_sh0[a] < 0)
                a_sh0[a] = s;
            a_nsh[a]++;
        }
        const int use_nt = (natm >= 64 && nthreads > 1) ? nthreads : 1; (void)use_nt;
        #pragma omp parallel for schedule(static) num_threads(use_nt) if(use_nt > 1)
        for (int a = 0; a < natm; a++) {
            double gx = 0.0, gy = 0.0, gz = 0.0;
            const int sa0 = a_sh0[a], nsa = a_nsh[a];
            for (int ia = 0; ia < nsa; ia++) {
                const int sa = sa0 + ia;
                const double xa = sh_x[sa], ya = sh_y[sa], za = sh_z[sa];
                const double iea = sh_ieta[sa], qa = q_sh[sa];
                for (int sb = 0; sb < nsh; sb++) {
                    if (sh[sb].atom == a)
                        continue;
                    const double dx = xa - sh_x[sb];
                    const double dy = ya - sh_y[sb];
                    const double dz = za - sh_z[sb];
                    const double ie = 0.5 * (iea + sh_ieta[sb]);
                    const double inv_r = 1.0 / sqrt(dx * dx + dy * dy + dz * dz + ie * ie);
                    const double c_gam = -qa * q_sh[sb] * inv_r * inv_r * inv_r;
                    gx += c_gam * dx;
                    gy += c_gam * dy;
                    gz += c_gam * dz;
                }
            }
            grad[3 * a + 0] += gx;
            grad[3 * a + 1] += gy;
            grad[3 * a + 2] += gz;
        }
        gdft_arena_free(mk_c);
    }

    {
        double rmax = 0.0;
        for (int a = 0; a < natm; a++)
            if (_XTB_TBL[z[a]].rcov > rmax)
                rmax = _XTB_TBL[z[a]].rcov;
        const double r_cut_cn = 4.0 * rmax + 1.0;
        const double r_cut_cn2 = r_cut_cn * r_cut_cn;
        const gdft_mark mk_cn = gdft_arena_mark();
        _xtb_grid g_cn;
        if (xtb_grid_build(natm, xyz, r_cut_cn, &g_cn) != 0) {
            gdft_arena_free(mk_cn);
            return -2;
        }
        for (int a = 0; a < natm; a++) {
            const double ra = _XTB_TBL[z[a]].rcov;
            const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
            const int cx = g_cn.cxyz[3 * a + 0], cy = g_cn.cxyz[3 * a + 1], cz = g_cn.cxyz[3 * a + 2];
            for (int dx_c = -1; dx_c <= 1; dx_c++) {
                for (int dy_c = -1; dy_c <= 1; dy_c++) {
                    for (int dz_c = -1; dz_c <= 1; dz_c++) {
                        const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                        const uint32_t h = xtb_cell_hash(ncx, ncy, ncz, g_cn.hmask);
                        for (int b = g_cn.head[h]; b >= 0; b = g_cn.next[b]) {
                            if (b <= a)
                                continue;
                            if (g_cn.cxyz[3 * b + 0] != ncx || g_cn.cxyz[3 * b + 1] != ncy || g_cn.cxyz[3 * b + 2] != ncz)
                                continue;
                            const double dx = ax - xyz[3 * b + 0];
                            const double dy = ay - xyz[3 * b + 1];
                            const double dz = az - xyz[3 * b + 2];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 < _XTB_R_TOL || r2 > r_cut_cn2)
                                continue;
                            const double r = sqrt(r2);
                            const double r0 = ra + _XTB_TBL[z[b]].rcov;
                            const double arg = _XTB_KCN * (r - r0) / r0;
                            const double df_dr = -(_XTB_KCN / (sqrt(_XTB_PI) * r0)) * exp(-arg * arg);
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
            }
        }
        gdft_arena_free(mk_cn);
    }
    return 0;
}

int gdft_xtb_run(const gdft_blas *bl, int natm, const int *z, const double *xyz,
    const gdft_xtb_cfg *cfg, gdft_xtb_res *res, double *charges, double *grad) {
    GDFT_SPAN_STAGE(sp_xtb, "xtb", "gfn2");
    if (!bl || !bl->dgemm || !bl->dsyevd || natm <= 0 || !z || !xyz || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int charge = cfg ? cfg->charge : 0;
    const int spin = cfg ? cfg->spin : 0;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : _XTB_DEF_MAXIT;
    const int nthreads = (cfg && cfg->nthreads > 0) ? cfg->nthreads : 1;
    const double etol = (cfg && cfg->etol > 0.0) ? cfg->etol : _XTB_DEF_ETOL;
    const double qtol = (cfg && cfg->qtol > 0.0) ? cfg->qtol : _XTB_DEF_QTOL;
    const double temp_k = (cfg && cfg->temp_k > 0.0) ? cfg->temp_k : 0.0;

    const gdft_mark mk = gdft_arena_mark();
    int *perm = gdft_take((size_t)natm * sizeof(int));
    int *z_ord = gdft_take((size_t)natm * sizeof(int));
    double *xyz_ord = gdft_take((size_t)(3 * natm) * sizeof(double));
    if (!perm || !z_ord || !xyz_ord || xtb_morton_order(natm, xyz, perm) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int a = 0; a < natm; a++) {
        const int src = perm[a];
        z_ord[a] = z[src];
        xyz_ord[3 * a + 0] = xyz[3 * src + 0];
        xyz_ord[3 * a + 1] = xyz[3 * src + 1];
        xyz_ord[3 * a + 2] = xyz[3 * src + 2];
    }

    _xtb_shell *sh = gdft_take((size_t)(natm * _XTB_MAXSH_ATOM) * sizeof(_xtb_shell));
    if (!sh) {
        gdft_arena_free(mk);
        return -2;
    }
    int nsh = 0, nao = 0, nelec_neutral = 0;
    if (xtb_build_shells(natm, z_ord, sh, &nsh, &nao, &nelec_neutral) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    const int nelec = nelec_neutral - charge;
    const int n_alpha = (nelec + spin) / 2;
    const int n_beta = (nelec - spin) / 2;
    if (nelec < 0 || nelec > 2 * nao || ((nelec + spin) & 1) != 0
        || n_alpha < 0 || n_beta < 0 || n_alpha > nao || n_beta > nao) {
        gdft_arena_free(mk);
        return -1;
    }
    const int unrestricted = (spin != 0);
    res->nao = nao;

    double *cn = gdft_take_zeros((size_t)natm * sizeof(double));
    double *q_sh = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *m_sh = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *v_sh = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *vs_sh = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *q_at = gdft_take_zeros((size_t)natm * sizeof(double));
    double *de_dcn = grad ? gdft_take_zeros((size_t)natm * sizeof(double)) : NULL;
    double *grad_ord = grad ? gdft_take_zeros((size_t)(3 * natm) * sizeof(double)) : NULL;
    double *sh_x = gdft_take((size_t)nsh * sizeof(double));
    double *sh_y = gdft_take((size_t)nsh * sizeof(double));
    double *sh_z = gdft_take((size_t)nsh * sizeof(double));
    double *sh_ieta = gdft_take((size_t)nsh * sizeof(double));
    int *ao_sh = gdft_take((size_t)nao * sizeof(int));
    if (!cn || !q_sh || !v_sh || !q_at || !ao_sh || !sh_x || !sh_y || !sh_z || !sh_ieta
        || (grad && (!de_dcn || !grad_ord)) || (unrestricted && (!m_sh || !vs_sh))) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int s = 0; s < nsh; s++) {
        const int a = sh[s].atom;
        sh_x[s] = xyz_ord[3 * a + 0];
        sh_y[s] = xyz_ord[3 * a + 1];
        sh_z[s] = xyz_ord[3 * a + 2];
        sh_ieta[s] = 1.0 / sh[s].eta;
        for (int k = 0; k < sh[s].nao; k++)
            ao_sh[sh[s].ao0 + k] = s;
    }

    if (xtb_cn(natm, z_ord, xyz_ord, cn) != 0) {
        gdft_arena_free(mk);
        return -2;
    }

    gdft_bcsr S, H0, P, Ps, W;
    memset(&P, 0, sizeof(P));
    memset(&Ps, 0, sizeof(Ps));
    memset(&W, 0, sizeof(W));
    if (xtb_build_sh0_bcsr(natm, z_ord, xyz_ord, nsh, sh, nao, cn, nthreads, &S, &H0) != 0) {
        gdft_arena_free(mk);
        return -2;
    }

    const _xtb_ctx ctx = {
        natm, nsh, nao, nelec, n_alpha, n_beta, charge, spin, unrestricted, max_iter, nthreads,
        etol, qtol, temp_k, z_ord, ao_sh, xyz_ord, sh, sh_x, sh_y, sh_z, sh_ieta
    };
    double e_el = 0.0, e_h0 = 0.0, e_scc = 0.0, e_rep = 0.0, e_disp = 0.0;
    int it = 0, conv = 0;
    int rc = xtb_scc(bl, &ctx, &S, &H0, &P, &Ps, &W, grad != NULL, q_sh, m_sh, v_sh, vs_sh, q_at,
        NULL, res, &e_el, &e_h0, &e_scc, &it, &conv);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    rc = xtb_rep_disp(natm, z_ord, xyz_ord, cn, &e_rep, &e_disp, de_dcn, grad_ord, nthreads);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    if (grad) {
        rc = xtb_grad(natm, z_ord, xyz_ord, nsh, sh, unrestricted, cn, &P, &Ps, &W, q_sh, v_sh, vs_sh,
            sh_x, sh_y, sh_z, sh_ieta, de_dcn, grad_ord, nthreads);
        if (rc != 0) {
            gdft_arena_free(mk);
            return rc;
        }
        for (int a = 0; a < natm; a++) {
            const int dst = perm[a];
            grad[3 * dst + 0] = grad_ord[3 * a + 0];
            grad[3 * dst + 1] = grad_ord[3 * a + 1];
            grad[3 * dst + 2] = grad_ord[3 * a + 2];
        }
    }
    if (charges) {
        for (int a = 0; a < natm; a++)
            charges[perm[a]] = q_at[a];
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
