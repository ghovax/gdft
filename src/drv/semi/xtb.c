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
    _XTB_MAXSH_ATOM = 2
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
    int natm, nsh, nao, nelec, n_alpha, n_beta, unrestricted;
    gdft_xtb_cfg cfg;
    gdft_bcsr_solv_cfg bcfg;
    const int *z, *ao_sh;
    const double *xyz;
    const _xtb_shell *sh;
    const double *sh_x, *sh_y, *sh_z, *sh_ieta;
} _xtb_ctx;

void gdft_xtb_cfg_init(gdft_xtb_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_iter = GDFT_XTB_DEF_MAXIT;
    cfg->nthreads = 1;
    cfg->diis_max = GDFT_XTB_DEF_DIIS_MAX;
    cfg->bcsr_blk = GDFT_XTB_DEF_BCSR_BLK;
    cfg->ns_maxit = GDFT_XTB_DEF_NS_MAXIT;
    cfg->sp2_maxit = GDFT_XTB_DEF_SP2_MAXIT;
    cfg->sp2_degen_iter = GDFT_XTB_DEF_SP2_DEGEN_ITER;
    cfg->lanczos_k = GDFT_XTB_DEF_LANCZOS_K;
    cfg->fermi_maxit = GDFT_XTB_DEF_FERMI_MAXIT;
    cfg->fermi_ns_iter = GDFT_XTB_DEF_FERMI_NS_ITER;
    cfg->fermi_max_depth = GDFT_XTB_DEF_FERMI_MAX_DEPTH;
    cfg->hash_cap = GDFT_XTB_DEF_HASH_CAP;
    cfg->etol = GDFT_XTB_DEF_ETOL;
    cfg->qtol = GDFT_XTB_DEF_QTOL;
    cfg->r_tol = GDFT_XTB_DEF_R_TOL;
    cfg->diis_reg = GDFT_XTB_DEF_DIIS_REG;
    cfg->bcsr_tau = GDFT_XTB_DEF_BCSR_TAU;
    cfg->ns_tol = GDFT_XTB_DEF_NS_TOL;
    cfg->ns_damp = GDFT_XTB_DEF_NS_DAMP;
    cfg->sp2_tol = GDFT_XTB_DEF_SP2_TOL;
    cfg->sp2_trace_tol = GDFT_XTB_DEF_SP2_TRACE_TOL;
    cfg->sp2_degen_tol = GDFT_XTB_DEF_SP2_DEGEN_TOL;
    cfg->sp2_adapt_scale = GDFT_XTB_DEF_SP2_ADAPT_SCALE;
    cfg->sp2_adapt_cap = GDFT_XTB_DEF_SP2_ADAPT_CAP;
    cfg->lanczos_tol = GDFT_XTB_DEF_LANCZOS_TOL;
    cfg->lanczos_pad = GDFT_XTB_DEF_LANCZOS_PAD;
    cfg->fermi_tol = GDFT_XTB_DEF_FERMI_TOL;
    cfg->fermi_hw_cut = GDFT_XTB_DEF_FERMI_HW_CUT;
    cfg->ovlp_cut = GDFT_XTB_DEF_OVLP_CUT;
    cfg->rep_cut = GDFT_XTB_DEF_REP_CUT;
}

static void xtb_resolve_cfg(const gdft_xtb_cfg *in, gdft_xtb_cfg *out, gdft_bcsr_solv_cfg *bcfg) {
    gdft_xtb_cfg_init(out);
    if (in) {
        out->charge = in->charge;
        out->spin = in->spin;
        if (in->max_iter > 0) out->max_iter = in->max_iter;
        if (in->nthreads > 0) out->nthreads = in->nthreads;
        if (in->diis_max > 0) out->diis_max = in->diis_max;
        if (in->bcsr_blk > 0) out->bcsr_blk = in->bcsr_blk;
        if (in->ns_maxit > 0) out->ns_maxit = in->ns_maxit;
        if (in->sp2_maxit > 0) out->sp2_maxit = in->sp2_maxit;
        if (in->sp2_degen_iter > 0) out->sp2_degen_iter = in->sp2_degen_iter;
        if (in->lanczos_k > 0) out->lanczos_k = in->lanczos_k;
        if (in->fermi_maxit > 0) out->fermi_maxit = in->fermi_maxit;
        if (in->fermi_ns_iter > 0) out->fermi_ns_iter = in->fermi_ns_iter;
        if (in->fermi_max_depth > 0) out->fermi_max_depth = in->fermi_max_depth;
        if (in->hash_cap > 0) out->hash_cap = in->hash_cap;
        if (in->etol > 0.0) out->etol = in->etol;
        if (in->qtol > 0.0) out->qtol = in->qtol;
        if (in->temp_k > 0.0) out->temp_k = in->temp_k;
        if (in->r_tol > 0.0) out->r_tol = in->r_tol;
        if (in->diis_reg > 0.0) out->diis_reg = in->diis_reg;
        if (in->bcsr_tau > 0.0) out->bcsr_tau = in->bcsr_tau;
        if (in->ns_tol > 0.0) out->ns_tol = in->ns_tol;
        if (in->ns_damp > 0.0) out->ns_damp = in->ns_damp;
        if (in->sp2_tol > 0.0) out->sp2_tol = in->sp2_tol;
        if (in->sp2_trace_tol > 0.0) out->sp2_trace_tol = in->sp2_trace_tol;
        if (in->sp2_degen_tol > 0.0) out->sp2_degen_tol = in->sp2_degen_tol;
        if (in->sp2_adapt_scale > 0.0) out->sp2_adapt_scale = in->sp2_adapt_scale;
        if (in->sp2_adapt_cap > 0.0) out->sp2_adapt_cap = in->sp2_adapt_cap;
        if (in->lanczos_tol > 0.0) out->lanczos_tol = in->lanczos_tol;
        if (in->lanczos_pad > 0.0) out->lanczos_pad = in->lanczos_pad;
        if (in->fermi_tol > 0.0) out->fermi_tol = in->fermi_tol;
        if (in->fermi_hw_cut > 0.0) out->fermi_hw_cut = in->fermi_hw_cut;
        if (in->ovlp_cut > 0.0) out->ovlp_cut = in->ovlp_cut;
        if (in->rep_cut > 0.0) out->rep_cut = in->rep_cut;
    }
    gdft_bcsr_solv_cfg_init(bcfg);
    bcfg->tau_blk = out->bcsr_tau;
    bcfg->ns_tol = out->ns_tol;
    bcfg->ns_maxit = out->ns_maxit;
    bcfg->ns_damp = out->ns_damp;
    bcfg->sp2_tol = out->sp2_tol;
    bcfg->sp2_maxit = out->sp2_maxit;
    bcfg->sp2_trace_tol = out->sp2_trace_tol;
    bcfg->sp2_degen_iter = out->sp2_degen_iter;
    bcfg->sp2_degen_tol = out->sp2_degen_tol;
    bcfg->lanczos_k = out->lanczos_k;
    bcfg->lanczos_tol = out->lanczos_tol;
    bcfg->lanczos_pad = out->lanczos_pad;
    bcfg->fermi_tol = out->fermi_tol;
    bcfg->fermi_maxit = out->fermi_maxit;
    bcfg->fermi_ns_iter = out->fermi_ns_iter;
    bcfg->fermi_max_depth = out->fermi_max_depth;
    bcfg->fermi_hw_cut = out->fermi_hw_cut;
    bcfg->slot_u = _XTB_SCR_U;
    bcfg->slot_panel = _XTB_SCR_PANEL;
}

static int xtb_cn(int natm, const int *z, const double *xyz, int hash_cap, double *cn) {
    GDFT_SPAN_STAGE(sp_cn, "xtb", "cn");
    double rmax = 0.0;
    for (int a = 0; a < natm; a++)
        if (_XTB_TBL[z[a]].rcov > rmax)
            rmax = _XTB_TBL[z[a]].rcov;
    const double r_cut = 4.0 * rmax + 1.0;
    const double r_cut2 = r_cut * r_cut;
    const gdft_mark mk = gdft_arena_mark();
    gdft_spatial_grid g;
    if (gdft_spatial_grid_build(natm, xyz, r_cut, hash_cap, &g) != 0) {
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
                    const uint32_t h = gdft_spatial_cell_hash(ncx, ncy, ncz, g.hmask);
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
    int nao, const double *cn, const gdft_xtb_cfg *cfg, gdft_bcsr *S_out, gdft_bcsr *H0_out) {
    GDFT_SPAN_STAGE(sp_sh0, "xtb", "sh0_bcsr");
    const int nthreads = cfg->nthreads;
    const int64_t n = (int64_t)nao;
    const int64_t bs = (int64_t)cfg->bcsr_blk;
    const int64_t nb = (n + bs - 1) / bs;

    double al_min = 1e30;
    for (int s = 0; s < nsh; s++)
        if (sh[s].expn[0] < al_min)
            al_min = sh[s].expn[0];
    const double r_cut = sqrt(2.0 * cfg->ovlp_cut / (al_min > 1e-12 ? al_min : 1e-12));
    const double r_cut2 = r_cut * r_cut;

    const gdft_mark mk = gdft_arena_mark();
    gdft_spatial_grid g;
    if (gdft_spatial_grid_build(natm, xyz, r_cut, cfg->hash_cap, &g) != 0) {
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
                    const uint32_t h = gdft_spatial_cell_hash(ncx, ncy, ncz, g.hmask);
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
            const double *sb = gdft_bcsr_find_blk(&S_tmp, bi, bi);
            const int64_t boff = (int64_t)(sb - s_data);
            const int64_t loc = (mu - bi * bs) * cm + (mu - bi * bs);
            s_data[boff + loc] = 1.0;
            h_data[boff + loc] = ha;
        }
    }

    const int nth = nthreads > 0 ? nthreads : 1; (void)nth;
    #pragma omp parallel for schedule(dynamic, 8) num_threads(nth)
    for (int a = 0; a < natm; a++) {
        const _xtb_elem *ea = &_XTB_TBL[z[a]];
        const double ax = xyz[3 * a + 0], ay = xyz[3 * a + 1], az = xyz[3 * a + 2];
        const int cx = g.cxyz[3 * a + 0], cy = g.cxyz[3 * a + 1], cz = g.cxyz[3 * a + 2];
        const int sa0 = atm_sh0[a], nsa = atm_nsh[a];
        for (int dx_c = -1; dx_c <= 1; dx_c++) {
            for (int dy_c = -1; dy_c <= 1; dy_c++) {
                for (int dz_c = -1; dz_c <= 1; dz_c++) {
                    const int ncx = cx + dx_c, ncy = cy + dy_c, ncz = cz + dz_c;
                    const uint32_t h = gdft_spatial_cell_hash(ncx, ncy, ncz, g.hmask);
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
                                        const double *sptr = gdft_bcsr_find_blk(&S_tmp, bi, bj);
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

    if (gdft_bcsr_save(&S_tmp, _XTB_SCR_S, S_out) != 0 || gdft_bcsr_save(&H_tmp, _XTB_SCR_H0, H0_out) != 0) {
        gdft_arena_free(mk);
        return -2;
    }
    gdft_arena_free(mk);
    return 0;
}

/* Matrix-free shell Coulomb potential v_coul[sa] = sum_sb gamma_{sa, sb} * q[sb]. */
static void xtb_coul_pot(int nsh, const double *sh_x, const double *sh_y, const double *sh_z,
    const double *sh_ieta, const double *q_sh, double *v_coul, int nthreads) {
    const int nth = nthreads > 0 ? nthreads : 1; (void)nth;
    #pragma omp parallel for schedule(static) num_threads(nth)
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

/* Build orthonormal Fock matrix F_orth = H0_orth + A + A^T where A = X * (V_eff * S_half). */
static int xtb_build_forth(const gdft_blas *bl, const gdft_bcsr *H0_orth, const gdft_bcsr *X,
    const gdft_bcsr *S_half, const double *v_ao, double tau, int slot_f, gdft_bcsr *F_orth) {
    gdft_bcsr A;
    if (gdft_bcsr_gemm_slot(bl, X, S_half, v_ao, 1.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &A) != 0)
        return -2;
    return gdft_bcsr_add_sym_slot(H0_orth, &A, tau, slot_f, F_orth);
}

static void xtb_scc_pot(const _xtb_ctx *c, const double *q_sh, const double *m_sh,
    double *q_at, double *v_coul, double *v_sh, double *vs_sh) {
    const int natm = c->natm, nsh = c->nsh;
    const int *z = c->z;
    const _xtb_shell *sh = c->sh;
    memset(q_at, 0, (size_t)natm * sizeof(double));
    for (int s = 0; s < nsh; s++)
        q_at[sh[s].atom] += q_sh[s];
    xtb_coul_pot(nsh, c->sh_x, c->sh_y, c->sh_z, c->sh_ieta, q_sh, v_coul, c->cfg.nthreads);
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        v_sh[sa] = v_coul[sa] + _XTB_TBL[z[a]].gam3 * q_at[a] * q_at[a];
    }
    if (c->unrestricted) {
        for (int sa = 0; sa < nsh; sa++) {
            const int a = sh[sa].atom;
            double vs = 0.0;
            for (int sb = 0; sb < nsh; sb++)
                if (sh[sb].atom == a)
                    vs += _XTB_TBL[z[a]].w_spin * m_sh[sb];
            vs_sh[sa] = vs;
        }
    }
}

static double xtb_scc_energy(const _xtb_ctx *c, const double *q_sh_out, const double *m_sh_out,
    double *q_at, double *v_coul) {
    const int natm = c->natm, nsh = c->nsh;
    const int *z = c->z;
    const _xtb_shell *sh = c->sh;
    xtb_coul_pot(nsh, c->sh_x, c->sh_y, c->sh_z, c->sh_ieta, q_sh_out, v_coul, c->cfg.nthreads);
    double e_ies = 0.0, e_3rd = 0.0, e_spin = 0.0;
    for (int sa = 0; sa < nsh; sa++)
        e_ies += 0.5 * q_sh_out[sa] * v_coul[sa];
    memset(q_at, 0, (size_t)natm * sizeof(double));
    for (int s = 0; s < nsh; s++)
        q_at[sh[s].atom] += q_sh_out[s];
    for (int a = 0; a < natm; a++)
        e_3rd += (1.0 / 3.0) * _XTB_TBL[z[a]].gam3 * q_at[a] * q_at[a] * q_at[a];
    if (c->unrestricted) {
        for (int sa = 0; sa < nsh; sa++)
            for (int sb = 0; sb < nsh; sb++)
                if (sh[sa].atom == sh[sb].atom)
                    e_spin += 0.5 * _XTB_TBL[z[sh[sa].atom]].w_spin * m_sh_out[sa] * m_sh_out[sb];
    }
    return e_ies + e_3rd + e_spin;
}

static void xtb_scc_diis(const _xtb_ctx *c, int it, int nmix, double qrms, double *prev_qrms,
    double *beta_mix, int *diis_n, double **x_hist, double **r_hist, double *x_nxt,
    double *q_sh, double *m_sh, const double *q_sh_out, const double *m_sh_out) {
    const int nsh = c->nsh;
    const int diis_max = c->cfg.diis_max;
    if (it > 1 && qrms > 1.5 * (*prev_qrms)) {
        *beta_mix *= 0.5;
        if (*beta_mix < 0.05)
            *beta_mix = 0.05;
        *diis_n = 0;
    } else if (qrms < 0.5 * (*prev_qrms) && *beta_mix < 0.5) {
        *beta_mix *= 1.1;
        if (*beta_mix > 0.5)
            *beta_mix = 0.5;
    }
    *prev_qrms = qrms;

    int slot = *diis_n;
    if (*diis_n < diis_max) {
        (*diis_n)++;
    } else {
        for (int h = 0; h < diis_max - 1; h++) {
            memcpy(x_hist[h], x_hist[h + 1], (size_t)nmix * sizeof(double));
            memcpy(r_hist[h], r_hist[h + 1], (size_t)nmix * sizeof(double));
        }
        slot = diis_max - 1;
    }
    for (int s = 0; s < nsh; s++) {
        x_hist[slot][s] = q_sh[s];
        r_hist[slot][s] = q_sh_out[s] - q_sh[s];
    }
    if (c->unrestricted) {
        for (int s = 0; s < nsh; s++) {
            x_hist[slot][nsh + s] = m_sh[s];
            r_hist[slot][nsh + s] = m_sh_out[s] - m_sh[s];
        }
    }
    if (gdft_diis_extrap(NULL, *diis_n, nmix, (const double *const *)x_hist, NULL,
            (const double *const *)r_hist, NULL, *beta_mix, c->cfg.diis_reg, x_nxt, NULL) != 0) {
        for (int i = 0; i < nmix; i++)
            x_nxt[i] = x_hist[*diis_n - 1][i] + (*beta_mix) * r_hist[*diis_n - 1][i];
    }
    memcpy(q_sh, x_nxt, (size_t)nsh * sizeof(double));
    if (c->unrestricted)
        memcpy(m_sh, x_nxt + nsh, (size_t)nsh * sizeof(double));
}

static int xtb_scc_grad_mats(const gdft_blas *bl, const _xtb_ctx *c, const gdft_bcsr *H0_orth,
    const gdft_bcsr *X, const gdft_bcsr *S_half, const gdft_bcsr P_orth[2],
    const double *v_sh, const double *vs_sh, double *v_ao,
    gdft_bcsr *P_out, gdft_bcsr *Ps_out, gdft_bcsr *W_out) {
    const int nao = c->nao;
    const int *ao_sh = c->ao_sh;
    const double tau = c->cfg.bcsr_tau;
    gdft_bcsr F_orth;
    if (!c->unrestricted) {
        for (int i = 0; i < nao; i++)
            v_ao[i] = -0.5 * v_sh[ao_sh[i]];
        gdft_bcsr XP, PF, XPF;
        if (xtb_build_forth(bl, H0_orth, X, S_half, v_ao, tau, _XTB_SCR_TMP1, &F_orth) != 0
            || gdft_bcsr_gemm_slot(bl, X, &P_orth[0], NULL, 2.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &XP) != 0
            || gdft_bcsr_gemm_slot(bl, &XP, X, NULL, 1.0, tau, 0, _XTB_SCR_P, _XTB_SCR_U, _XTB_SCR_PANEL, P_out) != 0
            || gdft_bcsr_gemm_slot(bl, &P_orth[0], &F_orth, NULL, 2.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &PF) != 0
            || gdft_bcsr_gemm_slot(bl, X, &PF, NULL, 1.0, tau, 0, _XTB_SCR_TMP1, _XTB_SCR_U, _XTB_SCR_PANEL, &XPF) != 0
            || gdft_bcsr_gemm_slot(bl, &XPF, X, NULL, 1.0, tau, 0, _XTB_SCR_W, _XTB_SCR_U, _XTB_SCR_PANEL, W_out) != 0)
            return -2;
        return 0;
    }
    gdft_bcsr Ptot_o, Psp_o, XP, XPs, PF0, PF1, W_o, XW;
    for (int i = 0; i < nao; i++)
        v_ao[i] = -0.5 * v_sh[ao_sh[i]] + 0.5 * vs_sh[ao_sh[i]];
    if (xtb_build_forth(bl, H0_orth, X, S_half, v_ao, tau, _XTB_SCR_FO_GRAD, &F_orth) != 0
        || gdft_bcsr_gemm_slot(bl, &P_orth[0], &F_orth, NULL, 1.0, tau, 0, _XTB_SCR_TMP1, _XTB_SCR_U, _XTB_SCR_PANEL, &PF0) != 0)
        return -2;
    for (int i = 0; i < nao; i++)
        v_ao[i] = -0.5 * v_sh[ao_sh[i]] - 0.5 * vs_sh[ao_sh[i]];
    if (xtb_build_forth(bl, H0_orth, X, S_half, v_ao, tau, _XTB_SCR_FO_GRAD, &F_orth) != 0
        || gdft_bcsr_gemm_slot(bl, &P_orth[1], &F_orth, NULL, 1.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &PF1) != 0)
        return -2;
    if (gdft_bcsr_axpy_slot(1.0, &PF0, 1.0, &PF1, tau, _XTB_SCR_W, _XTB_SCR_U, &W_o) != 0
        || gdft_bcsr_gemm_slot(bl, X, &W_o, NULL, 1.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &XW) != 0
        || gdft_bcsr_gemm_slot(bl, &XW, X, NULL, 1.0, tau, 1, _XTB_SCR_W, _XTB_SCR_U, _XTB_SCR_PANEL, W_out) != 0)
        return -2;
    if (gdft_bcsr_axpy_slot(1.0, &P_orth[0], 1.0, &P_orth[1], tau, _XTB_SCR_TMP0, _XTB_SCR_U, &Ptot_o) != 0
        || gdft_bcsr_axpy_slot(1.0, &P_orth[0], -1.0, &P_orth[1], tau, _XTB_SCR_TMP1, _XTB_SCR_U, &Psp_o) != 0
        || gdft_bcsr_gemm_slot(bl, X, &Ptot_o, NULL, 1.0, tau, 0, _XTB_SCR_P, _XTB_SCR_U, _XTB_SCR_PANEL, &XP) != 0
        || gdft_bcsr_gemm_slot(bl, &XP, X, NULL, 1.0, tau, 1, _XTB_SCR_P, _XTB_SCR_U, _XTB_SCR_PANEL, P_out) != 0
        || gdft_bcsr_gemm_slot(bl, X, &Psp_o, NULL, 1.0, tau, 0, _XTB_SCR_PS, _XTB_SCR_U, _XTB_SCR_PANEL, &XPs) != 0
        || gdft_bcsr_gemm_slot(bl, &XPs, X, NULL, 1.0, tau, 1, _XTB_SCR_PS, _XTB_SCR_U, _XTB_SCR_PANEL, Ps_out) != 0)
        return -2;
    return 0;
}

static int xtb_bcsr_has_diag(const gdft_bcsr *A) {
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        int found = 0;
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            if (A->col_idx[p] == bi) { found = 1; break; }
        }
        if (!found)
            return 0;
    }
    return 1;
}

static void xtb_bcsr_scale_diag(gdft_bcsr *A, double scale, double diag_add) {
    const double abs_s = fabs(scale);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            const int64_t cm = A->blk_dim[bj];
            double *d = A->data + A->val_off[p];
            if (bi == bj) {
                double s2 = 0.0;
                for (int64_t r = 0; r < rm; r++) {
                    double *dr = d + r * cm;
                    for (int64_t c = 0; c < cm; c++) {
                        const double v = dr[c] * scale + ((r == c) ? diag_add : 0.0);
                        dr[c] = v;
                        s2 += v * v;
                    }
                }
                A->frob[p] = sqrt(s2);
            } else {
                const int64_t cnt = rm * cm;
                for (int64_t k = 0; k < cnt; k++)
                    d[k] *= scale;
                A->frob[p] *= abs_s;
            }
        }
    }
}

static double xtb_bcsr_max_diff(const gdft_bcsr *A, const gdft_bcsr *B) {
    double mx = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(max:mx)
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t rm = A->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        while (pa < ea || pb < eb) {
            if (pa < ea && (pb >= eb || A->col_idx[pa] < B->col_idx[pb])) {
                const int64_t cnt = rm * A->blk_dim[A->col_idx[pa]];
                const double *sa = A->data + A->val_off[pa++];
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = fabs(sa[k]);
                    if (v > mx) mx = v;
                }
            } else if (pb < eb && (pa >= ea || B->col_idx[pb] < A->col_idx[pa])) {
                const int64_t cnt = rm * B->blk_dim[B->col_idx[pb]];
                const double *sb = B->data + B->val_off[pb++];
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = fabs(sb[k]);
                    if (v > mx) mx = v;
                }
            } else {
                const int64_t cnt = rm * A->blk_dim[A->col_idx[pa]];
                const double *sa = A->data + A->val_off[pa++];
                const double *sb = B->data + B->val_off[pb++];
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = fabs(sa[k] - sb[k]);
                    if (v > mx) mx = v;
                }
            }
        }
    }
    return mx;
}

static double xtb_proj_lanczos_max(const gdft_blas *bl, const gdft_bcsr *F_orth, const gdft_bcsr *P,
    double shift_e, double sign_f, int occ_proj, int kmax, double ltol, double *buf) {
    const int64_t n = P->n;
    double *q0 = buf, *q1 = buf + n, *w = buf + 2 * n, *px = buf + 3 * n;
    for (int64_t i = 0; i < n; i++)
        w[i] = sin(0.731 * (double)(i + 1) + (occ_proj ? 0.37 : 1.19));
    gdft_bcsr_matvec(P, w, q1);
    if (!occ_proj) {
        for (int64_t i = 0; i < n; i++)
            q1[i] = w[i] - q1[i];
    }
    double nrm = 0.0;
    for (int64_t i = 0; i < n; i++)
        nrm += q1[i] * q1[i];
    nrm = sqrt(nrm);
    if (nrm < ltol)
        return 0.0;
    for (int64_t i = 0; i < n; i++) {
        q1[i] /= nrm;
        q0[i] = 0.0;
    }
    double alpha[16], beta[16];
    if (kmax > 16) kmax = 16;
    int m = 0;
    double b_prev = 0.0;
    for (int j = 0; j < kmax; j++) {
        gdft_bcsr_matvec(F_orth, q1, px);
        for (int64_t i = 0; i < n; i++)
            px[i] = sign_f * (px[i] - shift_e * q1[i]);
        gdft_bcsr_matvec(P, px, w);
        if (!occ_proj) {
            for (int64_t i = 0; i < n; i++)
                w[i] = px[i] - w[i];
        }
        double aj = 0.0;
        for (int64_t i = 0; i < n; i++)
            aj += q1[i] * w[i];
        alpha[j] = aj;
        for (int64_t i = 0; i < n; i++)
            w[i] -= aj * q1[i] + b_prev * q0[i];
        double bj = 0.0;
        for (int64_t i = 0; i < n; i++)
            bj += w[i] * w[i];
        bj = sqrt(bj);
        beta[j] = bj;
        m = j + 1;
        if (bj < ltol)
            break;
        for (int64_t i = 0; i < n; i++) {
            q0[i] = q1[i];
            q1[i] = w[i] / bj;
        }
        b_prev = bj;
    }
    double T[16 * 16], ev[16];
    memset(T, 0, (size_t)(m * m) * sizeof(double));
    for (int j = 0; j < m; j++) {
        T[j * m + j] = alpha[j];
        if (j + 1 < m) {
            T[j * m + (j + 1)] = beta[j];
            T[(j + 1) * m + j] = beta[j];
        }
    }
    if (gdft_eigh(bl, m, T, ev) != 0)
        return 0.0;
    return ev[m - 1];
}

static void xtb_hl_bounds(const gdft_blas *bl, const gdft_bcsr *F_orth, const gdft_bcsr *P,
    double emin, double emax, int kmax, double ltol, double *e_lumo_out, double *e_homo_out, int *have_hl_out) {
    const int64_t n = P->n;
    const gdft_mark mk = gdft_arena_mark();
    double *buf = gdft_take((size_t)(4 * n) * sizeof(double));
    if (!buf) {
        gdft_arena_free(mk);
        *have_hl_out = 0;
        return;
    }
    const double l_occ = xtb_proj_lanczos_max(bl, F_orth, P, emin, 1.0, 1, kmax, ltol, buf);
    const double l_vir = xtb_proj_lanczos_max(bl, F_orth, P, emax, -1.0, 0, kmax, ltol, buf);
    gdft_arena_free(mk);
    const double eh = emin + l_occ;
    const double el = emax - l_vir;
    if (eh > emin && el < emax && eh < el) {
        *e_homo_out = eh;
        *e_lumo_out = el;
        *have_hl_out = 1;
    } else {
        *have_hl_out = 0;
    }
}

static int xtb_sp2_acc(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out,
    double *emin_io, double *emax_io, double e_lumo, double e_homo, int have_hl) {
    GDFT_SPAN_STAGE(sp_sp2, "bcsr", "sp2_slot");
    const int64_t n = F_orth->n;
    if (nocc <= 0 || nocc >= n)
        return gdft_bcsr_sp2_bounds_slot(bl, nocc, F_orth, tol, cfg, slot_p, slot_x2, P_out, emin_io, emax_io);

    double emin = 0.0, emax = 1.0;
    if (emin_io && emax_io && (*emax_io > *emin_io)) {
        emin = *emin_io;
        emax = *emax_io;
    } else {
        gdft_bcsr_spec_bounds(bl, F_orth, cfg->lanczos_k, cfg->lanczos_tol, cfg->lanczos_pad, &emin, &emax);
        if (emin_io) *emin_io = emin;
        if (emax_io) *emax_io = emax;
    }
    const double tau = cfg->tau_blk;
    const double use_tol = (tol > 0.0) ? tol : cfg->sp2_tol;
    const double tr_tol = cfg->sp2_trace_tol;
    const int max_iter = cfg->sp2_maxit;
    const double span = (emax - emin) > cfg->lanczos_tol ? (emax - emin) : 1.0;

    if (F_orth->data != P_out->data) {
        if (gdft_bcsr_save(F_orth, slot_p, P_out) != 0)
            return -2;
    }
    if (xtb_bcsr_has_diag(P_out)) {
        xtb_bcsr_scale_diag(P_out, -1.0 / span, emax / span);
    } else {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr I_mat;
        if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
            || gdft_bcsr_axpy_slot(-1.0 / span, F_orth, emax / span, &I_mat, tau, slot_p, cfg->slot_u, P_out) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
    }

    double bL = 0.0, bH = 1.0;
    int can_acc = 0;
    if (have_hl && e_homo < e_lumo) {
        bL = (emax - e_lumo) / span;
        bH = (emax - e_homo) / span;
        if (bL < 0.0) bL = 0.0;
        if (bL > 1.0) bL = 1.0;
        if (bH < 0.0) bH = 0.0;
        if (bH > 1.0) bH = 1.0;
        if (bL < bH && (bL > 1e-2 || bH < 1.0 - 1e-2))
            can_acc = 1;
    }

    const double target = (double)nocc;
    double prev1_tr = -1e30, prev2_tr = -1e30, prev_td = 1e30;
    int prev_br = -1;
    const double q_lim = sqrt(0.1 * use_tol);
    int cur_p = slot_p, cur_x2 = slot_x2;

    for (int it = 0; it < max_iter; it++) {
        const double tr_x = gdft_bcsr_trace(P_out);
        int do_acc = 0;
        const int acc_sq = (tr_x > target);
        double a = 0.0, sc = 1.0;
        if (can_acc && xtb_bcsr_has_diag(P_out)) {
            if (acc_sq && bL > 1e-2) {
                a = 0.45 * bL;
                sc = 1.0 / (1.0 - a);
                do_acc = 1;
            } else if (!acc_sq && (1.0 - bH) > 1e-2) {
                a = 0.45 * (1.0 - bH);
                sc = 1.0 / (1.0 - a);
                do_acc = 1;
            }
        }
        if (do_acc) {
            if (acc_sq) {
                xtb_bcsr_scale_diag(P_out, sc, -a * sc);
                gdft_bcsr X2;
                if (gdft_bcsr_syrk_slot(bl, P_out, 1.0, tau, cur_x2, cfg->slot_u, cfg->slot_panel, &X2, 0) != 0)
                    return -2;
                *P_out = X2;
                const int tmp_s = cur_p; cur_p = cur_x2; cur_x2 = tmp_s;
                bL = (bL - a) * sc; bL *= bL;
                bH = (bH - a) * sc; bH *= bH;
            } else {
                xtb_bcsr_scale_diag(P_out, -sc, (1.0 - a) * sc);
                gdft_bcsr Y2;
                if (gdft_bcsr_syrk_slot(bl, P_out, 1.0, tau, cur_x2, cfg->slot_u, cfg->slot_panel, &Y2, 0) != 0)
                    return -2;
                if (xtb_bcsr_has_diag(&Y2)) {
                    xtb_bcsr_scale_diag(&Y2, -1.0, 1.0);
                    *P_out = Y2;
                    const int tmp_s = cur_p; cur_p = cur_x2; cur_x2 = tmp_s;
                } else {
                    const gdft_mark mk = gdft_arena_mark();
                    gdft_bcsr I_mat;
                    if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
                        || gdft_bcsr_axpy_slot(1.0, &I_mat, -1.0, &Y2, tau, cur_p, cfg->slot_u, P_out) != 0) {
                        gdft_arena_free(mk);
                        return -2;
                    }
                    gdft_arena_free(mk);
                }
                const double uH = ((1.0 - bH) - a) * sc;
                const double uL = ((1.0 - bL) - a) * sc;
                bH = 1.0 - uH * uH;
                bL = 1.0 - uL * uL;
            }
            if (bL < 1e-2) bL = 0.0;
            if (1.0 - bH < 1e-2) bH = 1.0;
            if (bL == 0.0 && bH == 1.0) can_acc = 0;
            prev_br = -1;
            prev1_tr = -1e30;
            prev2_tr = -1e30;
            continue;
        }

        gdft_bcsr X2;
        if (gdft_bcsr_syrk_slot(bl, P_out, 1.0, tau, cur_x2, cfg->slot_u, cfg->slot_panel, &X2, 0) != 0)
            return -2;
        const double tr_x2 = gdft_bcsr_trace(&X2);
        const double tr_diff = fabs(tr_x - tr_x2);
        if (tr_diff < use_tol * (double)n && fabs(tr_x - target) < tr_tol * (double)n) {
            if (tr_diff < use_tol || xtb_bcsr_max_diff(P_out, &X2) < use_tol) {
                if (cur_p != slot_p && gdft_bcsr_save(P_out, slot_p, P_out) != 0)
                    return -2;
                return 0;
            }
        }
        if (it >= cfg->sp2_degen_iter
            && (fabs(tr_x - prev2_tr) < cfg->sp2_degen_tol || it == max_iter - 1)
            && fabs(tr_x2 - tr_x) > cfg->sp2_trace_tol) {
            const double alpha = (target - tr_x) / (tr_x2 - tr_x);
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr Xproj;
            if (gdft_bcsr_axpy(1.0 - alpha, P_out, alpha, &X2, tau, &Xproj) != 0
                || gdft_bcsr_save(&Xproj, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
            return 0;
        }
        prev2_tr = prev1_tr;
        prev1_tr = tr_x;
        const int take_sq = (fabs(tr_x2 - target) < fabs(2.0 * tr_x - tr_x2 - target));
        const double tr_nxt = take_sq ? tr_x2 : (2.0 * tr_x - tr_x2);
        if (take_sq) {
            *P_out = X2;
            const int tmp_s = cur_p; cur_p = cur_x2; cur_x2 = tmp_s;
        } else {
            if (gdft_bcsr_axpy_slot(2.0, P_out, -1.0, &X2, tau, cur_p, cfg->slot_u, P_out) != 0)
                return -2;
        }
        if (prev_br != -1 && prev_br != take_sq && prev_td < q_lim && tr_diff < q_lim
            && fabs(tr_nxt - target) < tr_tol * (double)n) {
            if (cur_p != slot_p && gdft_bcsr_save(P_out, slot_p, P_out) != 0)
                return -2;
            return 0;
        }
        prev_br = take_sq;
        prev_td = tr_diff;
    }

    if (cur_p != slot_p && gdft_bcsr_save(P_out, slot_p, P_out) != 0)
        return -2;
    return 0;
}

static int xtb_scc(const gdft_blas *bl, const _xtb_ctx *c, const gdft_bcsr *S, gdft_bcsr *H0,
    gdft_bcsr *P_out, gdft_bcsr *Ps_out, gdft_bcsr *W_out, int need_grad,
    double *q_sh, double *m_sh, double *v_sh, double *vs_sh, double *q_at, double *charges,
    gdft_xtb_res *res, double *e_el_out, double *e_h0_out, double *e_scc_out, int *it_out, int *conv_out) {
    GDFT_SPAN_STAGE(sp_scc, "xtb", "scc");
    const int natm = c->natm, nsh = c->nsh, nao = c->nao, nelec = c->nelec;
    const int n_alpha = c->n_alpha, n_beta = c->n_beta, unrestricted = c->unrestricted;
    const int max_iter = c->cfg.max_iter, nthreads = c->cfg.nthreads, diis_max = c->cfg.diis_max;
    const double etol = c->cfg.etol, qtol = c->cfg.qtol, temp_k = c->cfg.temp_k, tau = c->cfg.bcsr_tau;
    const int *ao_sh = c->ao_sh;
    const double *xyz = c->xyz;
    const _xtb_shell *sh = c->sh;

    gdft_bcsr X, S_half, H0_orth, F_orth, XH0;
    gdft_bcsr P_orth[2];
    if (gdft_bcsr_sinvhalf_slot(bl, S, &c->bcfg, _XTB_SCR_X, _XTB_SCR_PO0, _XTB_SCR_TMP0, &X) != 0)
        return -3;
    if (gdft_bcsr_gemm_slot(bl, S, &X, NULL, 1.0, tau, 1, _XTB_SCR_S, _XTB_SCR_U, _XTB_SCR_PANEL, &S_half) != 0
        || gdft_bcsr_gemm_slot(bl, &X, H0, NULL, 1.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &XH0) != 0
        || gdft_bcsr_gemm_slot(bl, &XH0, &X, NULL, 1.0, tau, 1, _XTB_SCR_H0, _XTB_SCR_U, _XTB_SCR_PANEL, &H0_orth) != 0)
        return -2;
    double emin_x = 0.0, emax_x = 1.0, emin_sh = 0.0, emax_sh = 1.0;
    gdft_bcsr_spec_bounds(bl, &X, c->bcfg.lanczos_k, c->bcfg.lanczos_tol, c->bcfg.lanczos_pad, &emin_x, &emax_x);
    gdft_bcsr_spec_bounds(bl, &S_half, c->bcfg.lanczos_k, c->bcfg.lanczos_tol, c->bcfg.lanczos_pad, &emin_sh, &emax_sh);
    const double nrm_x = (fabs(emax_x) > fabs(emin_x)) ? fabs(emax_x) : fabs(emin_x);
    const double nrm_sh = (fabs(emax_sh) > fabs(emin_sh)) ? fabs(emax_sh) : fabs(emin_sh);
    const double kappa_s = (nrm_x * nrm_sh > 1.0) ? (nrm_x * nrm_sh) : 1.0;

    const int nmix = unrestricted ? (2 * nsh) : nsh;
    double *q_sh_out = gdft_take_zeros((size_t)nsh * sizeof(double));
    double *m_sh_out = unrestricted ? gdft_take_zeros((size_t)nsh * sizeof(double)) : NULL;
    double *v_coul = gdft_take((size_t)nsh * sizeof(double));
    double *v_ao = gdft_take((size_t)nao * sizeof(double));
    double *diag_ps = gdft_take((size_t)nao * sizeof(double));
    double **x_hist = gdft_take((size_t)diis_max * sizeof(double *));
    double **r_hist = gdft_take((size_t)diis_max * sizeof(double *));
    double *x_nxt = gdft_take((size_t)nmix * sizeof(double));
    if (!q_sh_out || (unrestricted && !m_sh_out) || !v_coul || !v_ao || !diag_ps || !x_hist || !r_hist || !x_nxt)
        return -2;
    for (int h = 0; h < diis_max; h++) {
        x_hist[h] = gdft_take((size_t)nmix * sizeof(double));
        r_hist[h] = gdft_take((size_t)nmix * sizeof(double));
        if (!x_hist[h] || !r_hist[h])
            return -2;
    }

    for (int s = 0; s < nsh; s++)
        q_sh[s] = (double)c->cfg.charge / (double)nsh;
    if (unrestricted) {
        for (int s = 0; s < nsh; s++)
            m_sh[s] = (double)c->cfg.spin / (double)nsh;
    }

    double *v_ao_prev = gdft_take_zeros((size_t)(unrestricted ? 2 * nao : nao) * sizeof(double));
    if (!v_ao_prev)
        return -2;
    double emin_sp[2] = { 0.0, 0.0 }, emax_sp[2] = { 0.0, 0.0 };
    double e_lo_sp[2] = { 0.0, 0.0 }, e_hi_sp[2] = { 0.0, 0.0 };
    double weyl_acc[2] = { 0.0, 0.0 }, span_ref[2] = { 0.0, 0.0 };
    int have_bnds[2] = { 0, 0 }, have_gap[2] = { 0, 0 };

    int diis_n = 0, it = 0, conv = 0;
    double e_el = 0.0, e_el_prev = 0.0, e_h0 = 0.0, e_scc = 0.0;
    double beta_mix = 0.4, prev_qrms = 1e30;
    const double beta_ha = (temp_k > 0.0) ? (1.0 / (_XTB_KB_HA * temp_k)) : 0.0;

    for (it = 1; it <= max_iter; it++) {
        xtb_scc_pot(c, q_sh, m_sh, q_at, v_coul, v_sh, vs_sh);
        for (int s = 0; s < nsh; s++)
            q_sh_out[s] = sh[s].q0;
        if (unrestricted)
            memset(m_sh_out, 0, (size_t)nsh * sizeof(double));
        e_h0 = 0.0;

        double sp2_tol = prev_qrms * c->cfg.sp2_adapt_scale;
        if (sp2_tol > c->cfg.sp2_adapt_cap) sp2_tol = c->cfg.sp2_adapt_cap;
        if (sp2_tol < c->cfg.sp2_tol) sp2_tol = c->cfg.sp2_tol;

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
            const int need_hl = (temp_k <= 0.0 && (it == 1 || it == 3));
            const int f_slot = need_hl ? _XTB_SCR_FO_GRAD : po_slot;
            if (xtb_build_forth(bl, &H0_orth, &X, &S_half, v_ao, tau, f_slot, &F_orth) != 0)
                return -2;
            if (temp_k > 0.0) {
                if (gdft_bcsr_fermi_slot(bl, nocc, &F_orth, beta_ha, &c->bcfg, po_slot, &P_orth[sp], nthreads) != 0)
                    return -3;
            } else {
                double *vp = v_ao_prev + (size_t)sp * (size_t)nao;
                if (have_bnds[sp]) {
                    double dv_min = v_ao[0] - vp[0], dv_max = dv_min;
                    for (int i = 1; i < nao; i++) {
                        const double dv = v_ao[i] - vp[i];
                        if (dv < dv_min) dv_min = dv;
                        if (dv > dv_max) dv_max = dv;
                    }
                    const double shift = dv_min + dv_max;
                    const double delta = kappa_s * (dv_max - dv_min);
                    if (have_gap[sp]) {
                        e_lo_sp[sp] += shift + delta;
                        e_hi_sp[sp] += shift - delta;
                    }
                    if (weyl_acc[sp] + delta < 0.5 * c->bcfg.lanczos_pad * span_ref[sp]) {
                        emin_sp[sp] += shift - delta;
                        emax_sp[sp] += shift + delta;
                        weyl_acc[sp] += delta;
                    } else {
                        emin_sp[sp] = 0.0;
                        emax_sp[sp] = 0.0;
                        weyl_acc[sp] = 0.0;
                        have_bnds[sp] = 0;
                    }
                }
                memcpy(vp, v_ao, (size_t)nao * sizeof(double));
                if (need_hl) P_orth[sp].data = NULL; else P_orth[sp] = F_orth;
                if (xtb_sp2_acc(bl, nocc, &F_orth, sp2_tol, &c->bcfg, po_slot, _XTB_SCR_TMP0,
                        &P_orth[sp], &emin_sp[sp], &emax_sp[sp], e_lo_sp[sp], e_hi_sp[sp], have_gap[sp]) != 0)
                    return -3;
                if (!have_bnds[sp] && emax_sp[sp] > emin_sp[sp]) {
                    span_ref[sp] = emax_sp[sp] - emin_sp[sp];
                    have_bnds[sp] = 1;
                }
                if (need_hl) {
                    const int lk = (c->bcfg.lanczos_k < 16) ? c->bcfg.lanczos_k : 16;
                    xtb_hl_bounds(bl, &F_orth, &P_orth[sp], emin_sp[sp], emax_sp[sp], lk, c->bcfg.lanczos_tol,
                        &e_lo_sp[sp], &e_hi_sp[sp], &have_gap[sp]);
                }
            }
            e_h0 += max_occ * gdft_bcsr_trace_prod(&P_orth[sp], &H0_orth);
            memset(diag_ps, 0, (size_t)nao * sizeof(double));
            gdft_bcsr PS_h;
            if (gdft_bcsr_gemm_slot(bl, &P_orth[sp], &S_half, NULL, 1.0, tau, 0, _XTB_SCR_TMP0, _XTB_SCR_U, _XTB_SCR_PANEL, &PS_h) != 0
                || gdft_bcsr_diag_prod(&X, &PS_h, max_occ, diag_ps) != 0)
                return -2;
            for (int i = 0; i < nao; i++) {
                const int si = ao_sh[i];
                q_sh_out[si] -= diag_ps[i];
                if (unrestricted)
                    m_sh_out[si] += sgn * diag_ps[i];
            }
        }

        e_scc = xtb_scc_energy(c, q_sh_out, m_sh_out, q_at, v_coul);
        e_el = e_h0 + e_scc;

        double r2 = 0.0;
        for (int s = 0; s < nsh; s++) {
            const double dq = q_sh_out[s] - q_sh[s];
            r2 += dq * dq;
        }
        if (unrestricted) {
            for (int s = 0; s < nsh; s++) {
                const double dm = m_sh_out[s] - m_sh[s];
                r2 += dm * dm;
            }
        }
        const double qrms = sqrt(r2 / (double)nmix);
        const double de = fabs(e_el - e_el_prev);
        if (it > 1 && qrms < qtol && de < etol && sp2_tol <= c->cfg.sp2_tol) {
            conv = 1;
            memcpy(q_sh, q_sh_out, (size_t)nsh * sizeof(double));
            if (unrestricted)
                memcpy(m_sh, m_sh_out, (size_t)nsh * sizeof(double));
            break;
        }
        e_el_prev = e_el;
        xtb_scc_diis(c, it, nmix, qrms, &prev_qrms, &beta_mix, &diis_n, x_hist, r_hist, x_nxt,
            q_sh, m_sh, q_sh_out, m_sh_out);
    }

    xtb_scc_pot(c, q_sh, m_sh, q_at, v_coul, v_sh, vs_sh);
    if (need_grad) {
        if (xtb_scc_grad_mats(bl, c, &H0_orth, &X, &S_half, P_orth, v_sh, vs_sh, v_ao, P_out, Ps_out, W_out) != 0)
            return -2;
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
    const gdft_xtb_cfg *cfg, double *e_rep_out, double *e_disp_out, double *de_dcn, double *grad) {
    const int nthreads = cfg->nthreads;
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
        const double r_cut = cfg->rep_cut / (alp_min > 1e-6 ? alp_min : 1e-6);
        const double r_cut2 = r_cut * r_cut;
        const gdft_mark mk = gdft_arena_mark();
        gdft_spatial_grid g;
        if (gdft_spatial_grid_build(natm, xyz, r_cut, cfg->hash_cap, &g) != 0) {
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
                        const uint32_t h = gdft_spatial_cell_hash(ncx, ncy, ncz, g.hmask);
                        for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                            if (b <= a)
                                continue;
                            if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                                continue;
                            const double dx = ax - xyz[3 * b + 0];
                            const double dy = ay - xyz[3 * b + 1];
                            const double dz = az - xyz[3 * b + 2];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 < cfg->r_tol || r2 > r_cut2)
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
    const int nth = nthreads > 0 ? nthreads : 1; (void)nth;
    #pragma omp parallel for schedule(static) reduction(+:e_disp) num_threads(nth)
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
            if (r2 < cfg->r_tol)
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
    const gdft_xtb_cfg *cfg, double *de_dcn, double *grad) {
    const int nthreads = cfg->nthreads;
    GDFT_SPAN_STAGE(sp_gr, "xtb", "grad");
    for (int sa = 0; sa < nsh; sa++) {
        const int a = sh[sa].atom;
        double psum = 0.0;
        for (int k = 0; k < sh[sa].nao; k++) {
            const int64_t mu = (int64_t)(sh[sa].ao0 + k);
            psum += gdft_bcsr_get(P, mu, mu);
        }
        de_dcn[a] -= sh[sa].kcn * psum;
    }

    double al_min = 1e30;
    for (int s = 0; s < nsh; s++)
        if (sh[s].expn[0] < al_min)
            al_min = sh[s].expn[0];
    const double r_cut = sqrt(2.0 * cfg->ovlp_cut / (al_min > 1e-12 ? al_min : 1e-12));
    const double r_cut2 = r_cut * r_cut;

    const gdft_mark mk = gdft_arena_mark();
    gdft_spatial_grid g;
    if (gdft_spatial_grid_build(natm, xyz, r_cut, cfg->hash_cap, &g) != 0) {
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
                    const uint32_t h = gdft_spatial_cell_hash(ncx, ncy, ncz, g.hmask);
                    for (int b = g.head[h]; b >= 0; b = g.next[b]) {
                        if (b <= a)
                            continue;
                        if (g.cxyz[3 * b + 0] != ncx || g.cxyz[3 * b + 1] != ncy || g.cxyz[3 * b + 2] != ncz)
                            continue;
                        const double dx = ax - xyz[3 * b + 0];
                        const double dy = ay - xyz[3 * b + 1];
                        const double dz = az - xyz[3 * b + 2];
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < cfg->r_tol || r2 > r_cut2)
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
                                        const double p_mn = gdft_bcsr_get(P, mu, nu);
                                        const double w_mn = gdft_bcsr_get(W, mu, nu);
                                        double smul = 2.0 * p_mn * m_ab - 2.0 * w_mn - p_mn * (v_sh[sa] + v_sh[sb]);
                                        if (unrestricted)
                                            smul += gdft_bcsr_get(Ps, mu, nu) * (vs_sh[sa] + vs_sh[sb]);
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
        const int nth = nthreads > 0 ? nthreads : 1; (void)nth;
        #pragma omp parallel for schedule(static) num_threads(nth)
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
        gdft_spatial_grid g_cn;
        if (gdft_spatial_grid_build(natm, xyz, r_cut_cn, cfg->hash_cap, &g_cn) != 0) {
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
                        const uint32_t h = gdft_spatial_cell_hash(ncx, ncy, ncz, g_cn.hmask);
                        for (int b = g_cn.head[h]; b >= 0; b = g_cn.next[b]) {
                            if (b <= a)
                                continue;
                            if (g_cn.cxyz[3 * b + 0] != ncx || g_cn.cxyz[3 * b + 1] != ncy || g_cn.cxyz[3 * b + 2] != ncz)
                                continue;
                            const double dx = ax - xyz[3 * b + 0];
                            const double dy = ay - xyz[3 * b + 1];
                            const double dz = az - xyz[3 * b + 2];
                            const double r2 = dx * dx + dy * dy + dz * dz;
                            if (r2 < cfg->r_tol || r2 > r_cut_cn2)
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
    gdft_xtb_cfg lcfg;
    gdft_bcsr_solv_cfg bcfg;
    xtb_resolve_cfg(cfg, &lcfg, &bcfg);
    const int charge = lcfg.charge;
    const int spin = lcfg.spin;

    const gdft_mark mk = gdft_arena_mark();
    int *perm = gdft_take((size_t)natm * sizeof(int));
    int *z_ord = gdft_take((size_t)natm * sizeof(int));
    double *xyz_ord = gdft_take((size_t)(3 * natm) * sizeof(double));
    if (!perm || !z_ord || !xyz_ord || gdft_morton_order(natm, xyz, perm) != 0) {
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

    if (xtb_cn(natm, z_ord, xyz_ord, lcfg.hash_cap, cn) != 0) {
        gdft_arena_free(mk);
        return -2;
    }

    gdft_bcsr S, H0, P, Ps, W;
    memset(&P, 0, sizeof(P));
    memset(&Ps, 0, sizeof(Ps));
    memset(&W, 0, sizeof(W));
    if (xtb_build_sh0_bcsr(natm, z_ord, xyz_ord, nsh, sh, nao, cn, &lcfg, &S, &H0) != 0) {
        gdft_arena_free(mk);
        return -2;
    }

    const _xtb_ctx ctx = {
        natm, nsh, nao, nelec, n_alpha, n_beta, unrestricted, lcfg, bcfg,
        z_ord, ao_sh, xyz_ord, sh, sh_x, sh_y, sh_z, sh_ieta
    };
    double e_el = 0.0, e_h0 = 0.0, e_scc = 0.0, e_rep = 0.0, e_disp = 0.0;
    int it = 0, conv = 0;
    int rc = xtb_scc(bl, &ctx, &S, &H0, &P, &Ps, &W, grad != NULL, q_sh, m_sh, v_sh, vs_sh, q_at,
        NULL, res, &e_el, &e_h0, &e_scc, &it, &conv);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    rc = xtb_rep_disp(natm, z_ord, xyz_ord, cn, &lcfg, &e_rep, &e_disp, de_dcn, grad_ord);
    if (rc != 0) {
        gdft_arena_free(mk);
        return rc;
    }
    if (grad) {
        rc = xtb_grad(natm, z_ord, xyz_ord, nsh, sh, unrestricted, cn, &P, &Ps, &W, q_sh, v_sh, vs_sh,
            sh_x, sh_y, sh_z, sh_ieta, &lcfg, de_dcn, grad_ord);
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
