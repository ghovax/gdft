/* SMD continuum solvation radii and Cavity-Dispersion-Solvent-Structure (CDS) energy and analytical SASA gradient
 * (Marenich, Cramer, and Truhlar, J. Phys. Chem. B 2009, 113, 6378-6396). */
#include "priv.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* SMD solvent-accessible-surface probe radius in angstrom (Marenich-Cramer-Truhlar default 0.40) */
#define SOLV_R 0.40

/* staged RSolv probe radius: positive fields override, non-positive keeps the SOLV_R default */
double gdft_smd_probe_radius(double field) {
    return field > 0.0 ? field : SOLV_R;
}
#define TO_KCAL 627.509451

/* Mantina-Valero-Cramer-Truhlar (2010) / Bondi (1964) van der Waals radii in Angstrom for Z = 1..102 */
static const double BONDI[102] = {
    1.20,
    1.40,
    1.82,
    1.53,
    1.92,
    1.70,
    1.55,
    1.52,
    1.47,
    1.54,
    2.27,
    1.73,
    1.84,
    2.10,
    1.80,
    1.80,
    1.75,
    1.88,
    2.75,
    2.31,
    2.16,
    1.87,
    1.79,
    1.89,
    1.97,
    1.94,
    1.92,
    1.84,
    1.86,
    2.10,
    1.87,
    2.11,
    1.85,
    1.90,
    1.85,
    2.02,
    3.03,
    2.49,
    2.19,
    1.86,
    2.07,
    2.09,
    2.09,
    2.07,
    1.95,
    2.02,
    2.03,
    2.30,
    1.93,
    2.17,
    2.06,
    2.06,
    1.98,
    2.16,
    3.43,
    2.68,
    2.40,
    2.35,
    2.39,
    2.29,
    2.36,
    2.29,
    2.33,
    2.37,
    2.21,
    2.29,
    2.16,
    2.35,
    2.27,
    2.42,
    2.21,
    2.12,
    2.17,
    2.10,
    2.17,
    2.16,
    2.02,
    2.09,
    2.17,
    2.09,
    1.96,
    2.02,
    2.07,
    1.97,
    2.02,
    2.20,
    3.48,
    2.83,
    2.60,
    2.37,
    2.43,
    2.40,
    2.21,
    2.43,
    2.44,
    2.45,
    2.44,
    2.45,
    2.45,
    2.45,
    2.46,
    2.46,
};

double gdft_smd_radius(int z, double alpha) {
    switch (z) {
    case 1:
        return 1.20;
    case 6:
        return 1.85;
    case 7:
        return 1.89;
    case 8:
        return alpha >= 0.43 ? 1.52 : 1.52 + 1.8 * (0.43 - alpha);
    case 9:
        return 1.73;
    case 14:
        return 2.47;
    case 15:
        return 2.12;
    case 16:
        return 2.49;
    case 17:
        return 2.38;
    case 35:
        return 2.60;
    case 53:
        return 2.74;
    default:
        return (z >= 1 && z <= 102) ? BONDI[z - 1] : 2.00;
    }
}

static void smd_tbl(const gdft_job *job, double sigma[151], double hsigma[151], double *cssigm) {
    memset(sigma, 0, 151 * sizeof(double));
    memset(hsigma, 0, 151 * sizeof(double));
    if (job->smd_aq) {
        sigma[1] = 48.69;
        sigma[6] = 129.74;
        sigma[9] = 38.18;
        sigma[16] = -9.10;
        sigma[17] = 9.82;
        sigma[35] = -8.72;
        sigma[101] = -72.95;
        sigma[103] = 68.69;
        sigma[105] = -48.22;
        sigma[106] = 121.98;
        sigma[114] = 68.85;
        sigma[116] = 84.10;
        hsigma[6] = -60.77;
        *cssigm = 0.0;
        return;
    }
    const double n = job->eps_inf > 0.0 ? sqrt(job->eps_inf) : 1.0;
    const double a = job->smd_a, b = job->smd_b, g = job->smd_g, phi = job->smd_phi, psi = job->smd_psi;
    sigma[6] = 58.10 * n + 48.10 * a + 32.87 * b;
    sigma[7] = 32.62 * n;
    sigma[8] = -17.56 * n + 193.06 * a - 43.79 * b;
    sigma[14] = -18.04 * n;
    sigma[16] = -33.17 * n;
    sigma[17] = -24.31 * n;
    sigma[35] = -35.42 * n;
    sigma[101] = -62.05 * n;
    sigma[103] = -15.70 * n + 95.99 * a;
    sigma[104] = -128.16 * b;
    sigma[105] = -41.00 * a;
    sigma[106] = 79.13 * b;
    sigma[110] = -99.76 * n + 152.20 * a;
    hsigma[6] = -36.37 * n;
    hsigma[8] = -19.39 * n;
    *cssigm = 0.35 * g - 4.19 * phi * phi - 6.68 * psi * psi;
}

static int smd_type(int z) {
    switch (z) {
    case 1:
        return 1;
    case 6:
        return 2;
    case 7:
        return 3;
    case 8:
        return 4;
    case 9:
        return 5;
    case 14:
        return 11;
    case 15:
        return 9;
    case 16:
        return 6;
    case 17:
        return 7;
    case 35:
        return 8;
    case 53:
        return 10;
    default:
        return 0;
    }
}

/* Cutoff parameters (r_ZZ', delta_r) in Angstrom from SMXCDS */
static double smd_rkk(int t1, int t2) {
    static const double TBL[11][11] = {
        /* H */ { 0.00, 1.55, 1.55, 1.55, 0.00, 2.14, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* C */ { 1.55, 1.84, 1.84, 1.84, 1.84, 2.20, 2.10, 2.30, 2.20, 2.60, 0.00 },
        /* N */ { 1.55, 1.84, 1.85, 1.50, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* O */ { 1.55, 1.84, 1.50, 2.75, 0.00, 1.71, 0.00, 0.00, 2.10, 0.00, 2.10 },
        /* F */ { 0.00, 1.84, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* S */ { 2.14, 2.20, 0.00, 1.71, 0.00, 2.75, 0.00, 0.00, 2.50, 0.00, 0.00 },
        /* Cl*/ { 0.00, 2.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* Br*/ { 0.00, 2.30, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* P */ { 0.00, 2.20, 0.00, 2.10, 0.00, 2.50, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* I */ { 0.00, 2.60, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 },
        /* Si*/ { 0.00, 0.00, 0.00, 2.10, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 },
    };
    return (t1 >= 1 && t1 <= 11 && t2 >= 1 && t2 <= 11) ? TBL[t1 - 1][t2 - 1] : 0.0;
}

static void smd_cot(int zi, int zj, double rij, double *val, double *deriv) {
    *val = 0.0;
    *deriv = 0.0;
    const int ti = smd_type(zi), tj = smd_type(zj);
    if (!ti || !tj || rij <= 0.0)
        return;
    double rh = smd_rkk(ti, tj), dr = 0.30;
    if ((zi == 8 && zj == 6) || (zi == 6 && zj == 8))
        rh = 1.330, dr = 0.10;
    else if (zi == 8 && zj == 8)
        rh = 1.80, dr = 0.30;
    const double cut = rh + dr;
    if (rij < cut) {
        const double ex = dr / (rij - cut);
        const double c = exp(ex);
        *val = c;
        *deriv = -c * ex / (rij - cut);
    }
}

/* Compute atomic surface tensions sts[natm] and optionally dsts[(a * natm + i) * 3 + x] = d(sts[i]) / d(C[a, x]) */
static void smd_sts(int natm, const int *z, const double *c, const double sigma[151],
    const double hsigma[151], double *sts, double *dsts) {
    const int nn = natm * natm;
    double *r = calloc((size_t)nn, sizeof(double));
    double *u = calloc((size_t)(3 * nn), sizeof(double));
    double *cot = calloc((size_t)nn, sizeof(double));
    double *dcot = calloc((size_t)nn, sizeof(double));
    if (!r || !u || !cot || !dcot) {
        free(r), free(u), free(cot), free(dcot);
        return;
    }
    for (int i = 0; i < natm; i++) {
        for (int j = i + 1; j < natm; j++) {
            const double dx = c[3 * j + 0] - c[3 * i + 0];
            const double dy = c[3 * j + 1] - c[3 * i + 1];
            const double dz = c[3 * j + 2] - c[3 * i + 2];
            const double d = sqrt(dx * dx + dy * dy + dz * dz);
            r[i * natm + j] = r[j * natm + i] = d;
            if (d > 1e-12) {
                u[(i * natm + j) * 3 + 0] = dx / d, u[(j * natm + i) * 3 + 0] = -dx / d;
                u[(i * natm + j) * 3 + 1] = dy / d, u[(j * natm + i) * 3 + 1] = -dy / d;
                u[(i * natm + j) * 3 + 2] = dz / d, u[(j * natm + i) * 3 + 2] = -dz / d;
            }
            double cv, dv;
            smd_cot(z[i], z[j], d, &cv, &dv);
            cot[i * natm + j] = cot[j * natm + i] = cv;
            dcot[i * natm + j] = dcot[j * natm + i] = dv;
        }
    }
    for (int i = 0; i < natm; i++) {
        const int zi = z[i];
        sts[i] = (zi >= 1 && zi <= 100) ? sigma[zi] : 0.0;
        if (zi == 1) {
            for (int j = 0; j < natm; j++) {
                if (j == i)
                    continue;
                const int zj = z[j];
                if (zj >= 1 && zj <= 100 && hsigma[zj] != 0.0) {
                    const double w = hsigma[zj];
                    sts[i] += cot[i * natm + j] * w;
                    if (dsts)
                        for (int x = 0; x < 3; x++) {
                            const double g = w * dcot[i * natm + j] * u[(i * natm + j) * 3 + x];
                            dsts[(i * natm + i) * 3 + x] -= g;
                            dsts[(j * natm + i) * 3 + x] += g;
                        }
                }
            }
        } else if (zi == 8) {
            for (int j = 0; j < natm; j++) {
                if (j == i)
                    continue;
                const int idx = z[j] == 6 ? 103 : z[j] == 7 ? 106
                    : z[j] == 15                            ? 114
                    : z[j] == 8                             ? 104
                                                            : 0;
                if (idx && sigma[idx] != 0.0) {
                    const double w = sigma[idx];
                    sts[i] += cot[i * natm + j] * w;
                    if (dsts)
                        for (int x = 0; x < 3; x++) {
                            const double g = w * dcot[i * natm + j] * u[(i * natm + j) * 3 + x];
                            dsts[(i * natm + i) * 3 + x] -= g;
                            dsts[(j * natm + i) * 3 + x] += g;
                        }
                }
            }
        } else if (zi == 7) {
            double rtkks = 0.0;
            for (int j = 0; j < natm; j++) {
                if (j == i || z[j] != 6)
                    continue;
                double rtkk3 = 0.0;
                for (int k = 0; k < natm; k++) {
                    if (k == i || k == j)
                        continue;
                    const double rh2 = smd_rkk(smd_type(z[k]), 2);
                    const double cut2 = rh2 + 0.30;
                    const double djk = r[j * natm + k];
                    if (rh2 > 0.0 && djk < cut2)
                        rtkk3 += exp(0.30 / (djk - cut2));
                }
                rtkks += cot[i * natm + j] * rtkk3 * rtkk3;
            }
            if (rtkks > 0.0 && sigma[105] != 0.0) {
                sts[i] += pow(rtkks, 1.3) * sigma[105];
                if (dsts) {
                    const double fac = 1.3 * pow(rtkks, 0.3) * sigma[105];
                    for (int j = 0; j < natm; j++) {
                        if (j == i || z[j] != 6)
                            continue;
                        double scot = 0.0;
                        for (int k = 0; k < natm; k++) {
                            if (k == i || k == j)
                                continue;
                            const double rh2 = smd_rkk(smd_type(z[k]), 2);
                            const double cut2 = rh2 + 0.30;
                            const double djk = r[j * natm + k];
                            if (rh2 > 0.0 && djk < cut2)
                                scot += exp(0.30 / (djk - cut2));
                        }
                        for (int x = 0; x < 3; x++) {
                            const double g = fac * scot * scot * dcot[i * natm + j] * u[(i * natm + j) * 3 + x];
                            dsts[(i * natm + i) * 3 + x] -= g;
                            dsts[(j * natm + i) * 3 + x] += g;
                        }
                        for (int k = 0; k < natm; k++) {
                            if (k == i || k == j)
                                continue;
                            const double rh2 = smd_rkk(smd_type(z[k]), 2);
                            const double cut2 = rh2 + 0.30;
                            const double djk = r[j * natm + k];
                            if (rh2 > 0.0 && djk < cut2) {
                                const double cjk = exp(0.30 / (djk - cut2));
                                const double dcjk = -cjk * 0.30 / ((djk - cut2) * (djk - cut2));
                                for (int x = 0; x < 3; x++) {
                                    const double g = fac * 2.0 * scot * cot[i * natm + j] * dcjk * u[(j * natm + k) * 3 + x];
                                    dsts[(j * natm + i) * 3 + x] -= g;
                                    dsts[(k * natm + i) * 3 + x] += g;
                                }
                            }
                        }
                    }
                }
            }
            if (sigma[116] != 0.0) {
                for (int j = 0; j < natm; j++) {
                    if (j == i || z[j] != 6)
                        continue;
                    const double cut3 = 1.225 + 0.065;
                    const double d = r[i * natm + j];
                    if (d < cut3) {
                        const double ex = 0.065 / (d - cut3);
                        const double c3 = exp(ex), dc3 = -c3 * ex / (d - cut3);
                        sts[i] += c3 * sigma[116];
                        if (dsts)
                            for (int x = 0; x < 3; x++) {
                                const double g = sigma[116] * dc3 * u[(i * natm + j) * 3 + x];
                                dsts[(i * natm + i) * 3 + x] -= g;
                                dsts[(j * natm + i) * 3 + x] += g;
                            }
                    }
                }
            }
        } else if (zi == 6) {
            if (sigma[101] != 0.0) {
                for (int j = 0; j < natm; j++) {
                    if (j == i || z[j] != 6)
                        continue;
                    const double cut1 = 1.84 + 0.30, d = r[i * natm + j];
                    if (d < cut1) {
                        const double ex = 0.30 / (d - cut1), c1 = exp(ex), dc1 = -c1 * ex / (d - cut1);
                        sts[i] += c1 * sigma[101];
                        if (dsts)
                            for (int x = 0; x < 3; x++) {
                                const double g = sigma[101] * dc1 * u[(i * natm + j) * 3 + x];
                                dsts[(i * natm + i) * 3 + x] -= g;
                                dsts[(j * natm + i) * 3 + x] += g;
                            }
                    }
                }
            }
            if (sigma[110] != 0.0) {
                double rtkk = 0.0;
                for (int j = 0; j < natm; j++)
                    if (j != i && z[j] == 7)
                        rtkk += cot[i * natm + j];
                sts[i] += rtkk * rtkk * sigma[110];
                if (dsts && rtkk > 0.0)
                    for (int j = 0; j < natm; j++)
                        if (j != i && z[j] == 7)
                            for (int x = 0; x < 3; x++) {
                                const double g = sigma[110] * 2.0 * rtkk * dcot[i * natm + j] * u[(i * natm + j) * 3 + x];
                                dsts[(i * natm + i) * 3 + x] -= g;
                                dsts[(j * natm + i) * 3 + x] += g;
                            }
            }
        }
    }
    free(r), free(u), free(cot), free(dcot);
}

typedef struct {
    double a, b;
} seg_t;

typedef struct {
    int j, used;
    double phi0, phi1, cj;
    double p0[3], p1[3], t0[3], t1[3];
} arc_t;

static int clip_segs(seg_t *segs, int nseg, double a, double b) {
    seg_t out[128];
    int nout = 0;
    for (int i = 0; i < nseg; i++) {
        const double x = segs[i].a > a ? segs[i].a : a;
        const double y = segs[i].b < b ? segs[i].b : b;
        if (y - x > 1e-12 && nout < 128)
            out[nout++] = (seg_t) { x, y };
    }
    memcpy(segs, out, (size_t)nout * sizeof(seg_t));
    return nout;
}

/* Analytical SASA (Angstrom^2) and its nuclear derivatives datar[(a * natm + i) * 3 + x] via Gauss-Bonnet */
static void sasa_sph(int i, int natm, const double *c, const double *rad, double *area_i, double *datar) {
    const double ri = rad[i];
    if (ri <= 0.0) {
        *area_i = 0.0;
        return;
    }
    int *ov = malloc((size_t)natm * sizeof(int));
    if (!ov)
        return;
    int nov = 0;
    for (int j = 0; j < natm; j++) {
        if (j == i)
            continue;
        const double dx = c[3 * j + 0] - c[3 * i + 0];
        const double dy = c[3 * j + 1] - c[3 * i + 1];
        const double dz = c[3 * j + 2] - c[3 * i + 2];
        const double d = sqrt(dx * dx + dy * dy + dz * dz);
        const double rj = rad[j];
        if (d + ri <= rj + 1e-10) {
            *area_i = 0.0;
            free(ov);
            return;
        }
        if (d < ri + rj - 1e-10 && d > fabs(ri - rj) + 1e-10)
            ov[nov++] = j;
    }
    if (nov == 0) {
        *area_i = 4.0 * M_PI * ri * ri;
        free(ov);
        return;
    }
    if (nov == 1) {
        const int j = ov[0];
        const double rj = rad[j];
        const double dx = c[3 * j + 0] - c[3 * i + 0];
        const double dy = c[3 * j + 1] - c[3 * i + 1];
        const double dz = c[3 * j + 2] - c[3 * i + 2];
        const double d = sqrt(dx * dx + dy * dy + dz * dz);
        const double cj = (d * d + ri * ri - rj * rj) / (2.0 * ri * d);
        *area_i = 2.0 * M_PI * ri * ri * (1.0 + cj);
        if (datar) {
            const double fac = 2.0 * M_PI * ri * ri * (d * d - ri * ri + rj * rj) / (2.0 * ri * d * d * d);
            const double dr[3] = { fac * dx, fac * dy, fac * dz };
            for (int x = 0; x < 3; x++) {
                datar[(j * natm + i) * 3 + x] += dr[x];
                datar[(i * natm + i) * 3 + x] -= dr[x];
            }
        }
        free(ov);
        return;
    }
    double *u = malloc((size_t)(3 * nov) * sizeof(double));
    double *e1 = malloc((size_t)(3 * nov) * sizeof(double));
    double *e2 = malloc((size_t)(3 * nov) * sizeof(double));
    double *darr = malloc((size_t)nov * sizeof(double));
    double *carr = malloc((size_t)nov * sizeof(double));
    double *sarr = malloc((size_t)nov * sizeof(double));
    arc_t *arcs = calloc((size_t)(8 * nov), sizeof(arc_t));
    if (!u || !e1 || !e2 || !darr || !carr || !sarr || !arcs) {
        free(ov), free(u), free(e1), free(e2), free(darr), free(carr), free(sarr), free(arcs);
        return;
    }
    for (int m = 0; m < nov; m++) {
        const int j = ov[m];
        const double dx = c[3 * j + 0] - c[3 * i + 0];
        const double dy = c[3 * j + 1] - c[3 * i + 1];
        const double dz = c[3 * j + 2] - c[3 * i + 2];
        const double d = sqrt(dx * dx + dy * dy + dz * dz);
        darr[m] = d;
        u[3 * m + 0] = dx / d, u[3 * m + 1] = dy / d, u[3 * m + 2] = dz / d;
        carr[m] = (d * d + ri * ri - rad[j] * rad[j]) / (2.0 * ri * d);
        sarr[m] = sqrt(fmax(0.0, 1.0 - carr[m] * carr[m]));
        const double ref[3] = { fabs(u[3 * m + 0]) < 0.8 ? 1.0 : 0.0, fabs(u[3 * m + 0]) < 0.8 ? 0.0 : 1.0, 0.0 };
        cross3(u + 3 * m, ref, e1 + 3 * m);
        const double nrm = sqrt(dot3(e1 + 3 * m, e1 + 3 * m));
        for (int x = 0; x < 3; x++)
            e1[3 * m + x] /= nrm;
        cross3(u + 3 * m, e1 + 3 * m, e2 + 3 * m);
    }
    int narc = 0;
    double cap_loss = 0.0;
    for (int m = 0; m < nov; m++) {
        seg_t segs[128] = { { 0.0, 2.0 * M_PI } };
        int nseg = 1;
        for (int k = 0; k < nov && nseg > 0; k++) {
            if (k == m)
                continue;
            const double A = sarr[m] * dot3(e1 + 3 * m, u + 3 * k);
            const double B = sarr[m] * dot3(e2 + 3 * m, u + 3 * k);
            const double Cr = carr[k] - carr[m] * dot3(u + 3 * m, u + 3 * k);
            const double amp = hypot(A, B);
            if (amp < 1e-12) {
                if (Cr < 0.0)
                    nseg = 0;
                continue;
            }
            const double ratio = Cr / amp;
            if (ratio >= 1.0 - 1e-12)
                continue;
            if (ratio <= -1.0 + 1e-12) {
                nseg = 0;
                break;
            }
            const double psi = atan2(B, A), dp = acos(ratio);
            double a = fmod(psi + dp, 2.0 * M_PI), b = fmod(psi + 2.0 * M_PI - dp, 2.0 * M_PI);
            if (a < 0.0)
                a += 2.0 * M_PI;
            if (b < 0.0)
                b += 2.0 * M_PI;
            if (a <= b) {
                nseg = clip_segs(segs, nseg, a, b);
            } else {
                seg_t s1[128], s2[128];
                memcpy(s1, segs, (size_t)nseg * sizeof(seg_t));
                memcpy(s2, segs, (size_t)nseg * sizeof(seg_t));
                const int n1 = clip_segs(s1, nseg, 0.0, b), n2 = clip_segs(s2, nseg, a, 2.0 * M_PI);
                nseg = 0;
                for (int q = 0; q < n1 && nseg < 128; q++)
                    segs[nseg++] = s1[q];
                for (int q = 0; q < n2 && nseg < 128; q++)
                    segs[nseg++] = s2[q];
            }
        }
        if (nseg >= 2 && fabs(segs[0].a) < 1e-11 && fabs(segs[nseg - 1].b - 2.0 * M_PI) < 1e-11) {
            segs[nseg - 1].b = 2.0 * M_PI + segs[0].b;
            for (int q = 0; q < nseg - 1; q++)
                segs[q] = segs[q + 1];
            nseg--;
        }
        const int j = ov[m];
        const double rj = rad[j], d = darr[m], cj = carr[m], sj = sarr[m];
        for (int s = 0; s < nseg; s++) {
            const double p0 = segs[s].a, p1 = segs[s].b, dp = p1 - p0;
            if (datar) {
                const double cu = ri * ri * (d * d - ri * ri + rj * rj) / (2.0 * ri * d * d) * dp;
                const double ce1 = -ri * ri * sj / d * (sin(p1) - sin(p0));
                const double ce2 = ri * ri * sj / d * (cos(p1) - cos(p0));
                for (int x = 0; x < 3; x++) {
                    const double g = cu * u[3 * m + x] + ce1 * e1[3 * m + x] + ce2 * e2[3 * m + x];
                    datar[(j * natm + i) * 3 + x] += g;
                    datar[(i * natm + i) * 3 + x] -= g;
                }
            }
            if (dp >= 2.0 * M_PI - 1e-10) {
                cap_loss += 2.0 * M_PI * (1.0 - cj);
                continue;
            }
            if (narc < 8 * nov) {
                arc_t *ar = &arcs[narc++];
                ar->j = m, ar->phi0 = p0, ar->phi1 = p1, ar->cj = cj;
                const double c0 = cos(p0), s0 = sin(p0), c1 = cos(p1), s1 = sin(p1);
                for (int x = 0; x < 3; x++) {
                    ar->p0[x] = cj * u[3 * m + x] + sj * (c0 * e1[3 * m + x] + s0 * e2[3 * m + x]);
                    ar->p1[x] = cj * u[3 * m + x] + sj * (c1 * e1[3 * m + x] + s1 * e2[3 * m + x]);
                    ar->t0[x] = -s0 * e1[3 * m + x] + c0 * e2[3 * m + x];
                    ar->t1[x] = -s1 * e1[3 * m + x] + c1 * e2[3 * m + x];
                }
            }
        }
    }
    double omega = 0.0;
    if (narc == 0) {
        omega = 4.0 * M_PI - cap_loss;
        if (omega < 0.0)
            omega = 0.0;
    } else {
        int nloop = 0;
        for (int a = 0; a < narc; a++) {
            if (arcs[a].used)
                continue;
            int cur = a;
            double sum_g = 0.0, sum_t = 0.0;
            for (int step = 0; step < narc; step++) {
                arcs[cur].used = 1;
                sum_g += arcs[cur].cj * (arcs[cur].phi1 - arcs[cur].phi0);
                int best = -1;
                double bd2 = 1e30;
                for (int b = 0; b < narc; b++) {
                    if (b == cur)
                        continue;
                    const double dx = arcs[cur].p1[0] - arcs[b].p0[0];
                    const double dy = arcs[cur].p1[1] - arcs[b].p0[1];
                    const double dz = arcs[cur].p1[2] - arcs[b].p0[2];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < bd2)
                        bd2 = d2, best = b;
                }
                if (best < 0)
                    break;
                double cr[3];
                cross3(arcs[cur].t1, arcs[best].t0, cr);
                sum_t += atan2(dot3(arcs[cur].p1, cr), dot3(arcs[cur].t1, arcs[best].t0));
                cur = best;
                if (cur == a)
                    break;
            }
            omega += 2.0 * M_PI - sum_g - sum_t;
            nloop++;
        }
        omega -= cap_loss;
        while (omega > 4.0 * M_PI + 1e-8)
            omega -= 4.0 * M_PI;
        if (omega < 0.0)
            omega = 0.0;
    }
    *area_i = ri * ri * omega;
    free(ov), free(u), free(e1), free(e2), free(darr), free(carr), free(sarr), free(arcs);
}

int gdft_smd_cds(const gdft_job *job, const gdft_mol *m, double *energy, double *grad) {
    const int natm = m->natm;
    const double toangs = 1.0 / BOHR_ANG;
    double *c = malloc((size_t)(3 * natm) * sizeof(double));
    double *rad = malloc((size_t)natm * sizeof(double));
    double *area = malloc((size_t)natm * sizeof(double));
    double *sts = malloc((size_t)natm * sizeof(double));
    double *dsts = grad ? calloc((size_t)(3 * natm * natm), sizeof(double)) : NULL;
    double *datar = grad ? calloc((size_t)(3 * natm * natm), sizeof(double)) : NULL;
    if (!c || !rad || !area || !sts || (grad && (!dsts || !datar))) {
        free(c), free(rad), free(area), free(sts), free(dsts), free(datar);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        for (int x = 0; x < 3; x++)
            c[3 * a + x] = job->xyz[3 * a + x] * toangs;
        const int z = m->z[a];
        rad[a] = (z >= 1 && z <= 102 ? BONDI[z - 1] : 2.00) + gdft_smd_probe_radius(job->solv_rsolv);
    }
    double sigma[151], hsigma[151], cssigm = 0.0;
    smd_tbl(job, sigma, hsigma, &cssigm);
    smd_sts(natm, m->z, c, sigma, hsigma, sts, dsts);
    double e_kcal = 0.0;
    for (int i = 0; i < natm; i++) {
        area[i] = 0.0;
        sasa_sph(i, natm, c, rad, &area[i], datar);
        e_kcal += area[i] * (sts[i] + cssigm) * 0.001;
    }
    if (energy)
        *energy = e_kcal / TO_KCAL;
    if (grad) {
        const double scale = 0.001 / TO_KCAL * toangs;
        for (int a = 0; a < natm; a++)
            for (int j = 0; j < natm; j++)
                for (int x = 0; x < 3; x++)
                    grad[3 * a + x] += ((sts[j] + cssigm) * datar[(a * natm + j) * 3 + x] + dsts[(a * natm + j) * 3 + x] * area[j]) * scale;
    }
    free(c), free(rad), free(area), free(sts), free(dsts), free(datar);
    return 0;
}
