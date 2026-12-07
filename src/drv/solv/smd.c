#ifdef _OPENMP
#include <omp.h>
#endif
/* SMD continuum solvation radii and Cavity-Dispersion-Solvent-Structure (CDS) energy and analytical SASA gradient
 * (Marenich, Cramer, and Truhlar, J. Phys. Chem. B 2009, 113, 6378-6396). */
#include "../priv.h"
#include "gdft_arena.h"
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

/* 3D spatial cell list for O(A) SMD covalent neighbor lookup. */
typedef struct {
    int nx, ny, nz, ncells;
    double x0, y0, z0, inv_h;
    int *head;
    int *next;
} smd_cell_list_t;

static int smd_cells_build(smd_cell_list_t *cl, const double *c, int natm, double h) {
    double xmin = c[0], xmax = c[0], ymin = c[1], ymax = c[1], zmin = c[2], zmax = c[2];
    for (int a = 1; a < natm; a++) {
        const double x = c[3 * a], y = c[3 * a + 1], z = c[3 * a + 2];
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
        if (z < zmin) zmin = z;
        if (z > zmax) zmax = z;
    }
    cl->x0 = xmin - 1e-3;
    cl->y0 = ymin - 1e-3;
    cl->z0 = zmin - 1e-3;
    cl->inv_h = 1.0 / h;
    cl->nx = (int)((xmax - cl->x0) * cl->inv_h) + 1;
    cl->ny = (int)((ymax - cl->y0) * cl->inv_h) + 1;
    cl->nz = (int)((zmax - cl->z0) * cl->inv_h) + 1;
    if (cl->nx > 64) cl->nx = 64;
    if (cl->ny > 64) cl->ny = 64;
    if (cl->nz > 64) cl->nz = 64;
    cl->ncells = cl->nx * cl->ny * cl->nz;
    cl->head = malloc((size_t)cl->ncells * sizeof(int));
    cl->next = malloc((size_t)natm * sizeof(int));
    if (!cl->head || !cl->next) {
        free(cl->head), free(cl->next);
        cl->head = cl->next = NULL;
        return -1;
    }
    for (int k = 0; k < cl->ncells; k++)
        cl->head[k] = -1;
    for (int a = 0; a < natm; a++) {
        int ix = (int)((c[3 * a + 0] - cl->x0) * cl->inv_h);
        int iy = (int)((c[3 * a + 1] - cl->y0) * cl->inv_h);
        int iz = (int)((c[3 * a + 2] - cl->z0) * cl->inv_h);
        if (ix < 0) ix = 0; else if (ix >= cl->nx) ix = cl->nx - 1;
        if (iy < 0) iy = 0; else if (iy >= cl->ny) iy = cl->ny - 1;
        if (iz < 0) iz = 0; else if (iz >= cl->nz) iz = cl->nz - 1;
        const int cid = (ix * cl->ny + iy) * cl->nz + iz;
        cl->next[a] = cl->head[cid];
        cl->head[cid] = a;
    }
    return 0;
}

static inline void smd_sts_add_g(int natm, int i, int a_minus, int a_plus, int x, double g,
    double wi, double *grad, double *dsts) {
    if (grad) {
        grad[3 * a_minus + x] -= wi * g;
        grad[3 * a_plus + x] += wi * g;
    }
    if (dsts) {
        dsts[(a_minus * natm + i) * 3 + x] -= g;
        dsts[(a_plus * natm + i) * 3 + x] += g;
    }
}

/* Compute atomic surface tensions sts[natm], optionally accumulating area[i]*grad_scale*d(sts[i])/dC directly
 * into grad[3*natm] (O(natm) memory) and/or populating dsts[(a*natm+i)*3+x] when requested for Hessians. */
static void smd_sts(int natm, const int *z, const double *c, const double sigma[151],
    const double hsigma[151], double *sts, const double *area, double grad_scale, double *grad, double *dsts) {
    if (natm <= 0)
        return;
    const double rcut = 3.10; /* exceeds max smd_rkk + 0.30 = 3.05 Angstrom */
    const double rcut2 = rcut * rcut;
    smd_cell_list_t cl = { 0 };
    if (smd_cells_build(&cl, c, natm, 3.20) != 0)
        return;
    int *nb_off = calloc((size_t)(natm + 1), sizeof(int));
    if (!nb_off) {
        free(cl.head), free(cl.next);
        return;
    }
    /* Pass 1: count neighbors within rcut per atom (O(A)) */
    for (int i = 0; i < natm; i++) {
        int ix0 = (int)((c[3 * i + 0] - cl.x0) * cl.inv_h);
        int iy0 = (int)((c[3 * i + 1] - cl.y0) * cl.inv_h);
        int iz0 = (int)((c[3 * i + 2] - cl.z0) * cl.inv_h);
        if (ix0 < 0) ix0 = 0; else if (ix0 >= cl.nx) ix0 = cl.nx - 1;
        if (iy0 < 0) iy0 = 0; else if (iy0 >= cl.ny) iy0 = cl.ny - 1;
        if (iz0 < 0) iz0 = 0; else if (iz0 >= cl.nz) iz0 = cl.nz - 1;
        int cnt = 0;
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl.nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl.ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl.nz) continue;
                    const int cid = (ix * cl.ny + iy) * cl.nz + iz;
                    for (int j = cl.head[cid]; j >= 0; j = cl.next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        if (rx * rx + ry * ry + rz * rz < rcut2)
                            cnt++;
                    }
                }
            }
        }
        nb_off[i + 1] = nb_off[i] + cnt;
    }
    const int nnz = nb_off[natm];
    const size_t nalloc = (size_t)(nnz > 0 ? nnz : 1);
    int *nb_j = malloc(nalloc * sizeof(int));
    double *nb_d = malloc(nalloc * sizeof(double));
    double *nb_u = malloc(3 * nalloc * sizeof(double));
    double *nb_cot = malloc(nalloc * sizeof(double));
    double *nb_dcot = malloc(nalloc * sizeof(double));
    if (!nb_j || !nb_d || !nb_u || !nb_cot || !nb_dcot) {
        free(cl.head), free(cl.next), free(nb_off);
        free(nb_j), free(nb_d), free(nb_u), free(nb_cot), free(nb_dcot);
        return;
    }
    /* Pass 2: populate CSR neighbor list with distances, unit vectors, cot, dcot */
    for (int i = 0; i < natm; i++) {
        int ix0 = (int)((c[3 * i + 0] - cl.x0) * cl.inv_h);
        int iy0 = (int)((c[3 * i + 1] - cl.y0) * cl.inv_h);
        int iz0 = (int)((c[3 * i + 2] - cl.z0) * cl.inv_h);
        if (ix0 < 0) ix0 = 0; else if (ix0 >= cl.nx) ix0 = cl.nx - 1;
        if (iy0 < 0) iy0 = 0; else if (iy0 >= cl.ny) iy0 = cl.ny - 1;
        if (iz0 < 0) iz0 = 0; else if (iz0 >= cl.nz) iz0 = cl.nz - 1;
        int pos = nb_off[i];
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl.nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl.ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl.nz) continue;
                    const int cid = (ix * cl.ny + iy) * cl.nz + iz;
                    for (int j = cl.head[cid]; j >= 0; j = cl.next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        const double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 >= rcut2) continue;
                        const double d = sqrt(d2);
                        nb_j[pos] = j;
                        nb_d[pos] = d;
                        if (d > 1e-12) {
                            nb_u[3 * pos + 0] = rx / d;
                            nb_u[3 * pos + 1] = ry / d;
                            nb_u[3 * pos + 2] = rz / d;
                        } else {
                            nb_u[3 * pos + 0] = nb_u[3 * pos + 1] = nb_u[3 * pos + 2] = 0.0;
                        }
                        smd_cot(z[i], z[j], d, &nb_cot[pos], &nb_dcot[pos]);
                        pos++;
                    }
                }
            }
        }
    }
    free(cl.head), free(cl.next);

    const int want_g = (grad && area) || (dsts != NULL);
    for (int i = 0; i < natm; i++) {
        const int zi = z[i];
        const int p0 = nb_off[i], p1 = nb_off[i + 1];
        const double wi = (grad && area) ? (area[i] * grad_scale) : 0.0;
        sts[i] = (zi >= 1 && zi <= 100) ? sigma[zi] : 0.0;
        if (zi == 1) {
            for (int p = p0; p < p1; p++) {
                const int j = nb_j[p];
                const int zj = z[j];
                if (zj >= 1 && zj <= 100 && hsigma[zj] != 0.0) {
                    const double w = hsigma[zj];
                    sts[i] += nb_cot[p] * w;
                    if (want_g)
                        for (int x = 0; x < 3; x++) {
                            const double g = w * nb_dcot[p] * nb_u[3 * p + x];
                            smd_sts_add_g(natm, i, i, j, x, g, wi, grad, dsts);
                        }
                }
            }
        } else if (zi == 8) {
            for (int p = p0; p < p1; p++) {
                const int j = nb_j[p];
                const int idx = z[j] == 6 ? 103 : z[j] == 7 ? 106
                    : z[j] == 15                            ? 114
                    : z[j] == 8                             ? 104
                                                            : 0;
                if (idx && sigma[idx] != 0.0) {
                    const double w = sigma[idx];
                    sts[i] += nb_cot[p] * w;
                    if (want_g)
                        for (int x = 0; x < 3; x++) {
                            const double g = w * nb_dcot[p] * nb_u[3 * p + x];
                            smd_sts_add_g(natm, i, i, j, x, g, wi, grad, dsts);
                        }
                }
            }
        } else if (zi == 7) {
            double rtkks = 0.0;
            for (int p = p0; p < p1; p++) {
                const int j = nb_j[p];
                if (z[j] != 6 || nb_cot[p] == 0.0)
                    continue;
                double rtkk3 = 0.0;
                for (int q = nb_off[j]; q < nb_off[j + 1]; q++) {
                    const int k = nb_j[q];
                    if (k == i)
                        continue;
                    const double rh2 = smd_rkk(smd_type(z[k]), 2);
                    const double cut2 = rh2 + 0.30;
                    const double djk = nb_d[q];
                    if (rh2 > 0.0 && djk < cut2)
                        rtkk3 += exp(0.30 / (djk - cut2));
                }
                rtkks += nb_cot[p] * rtkk3 * rtkk3;
            }
            if (rtkks > 0.0 && sigma[105] != 0.0) {
                sts[i] += pow(rtkks, 1.3) * sigma[105];
                if (want_g) {
                    const double fac = 1.3 * pow(rtkks, 0.3) * sigma[105];
                    for (int p = p0; p < p1; p++) {
                        const int j = nb_j[p];
                        if (z[j] != 6 || (nb_cot[p] == 0.0 && nb_dcot[p] == 0.0))
                            continue;
                        double scot = 0.0;
                        for (int q = nb_off[j]; q < nb_off[j + 1]; q++) {
                            const int k = nb_j[q];
                            if (k == i)
                                continue;
                            const double rh2 = smd_rkk(smd_type(z[k]), 2);
                            const double cut2 = rh2 + 0.30;
                            const double djk = nb_d[q];
                            if (rh2 > 0.0 && djk < cut2)
                                scot += exp(0.30 / (djk - cut2));
                        }
                        for (int x = 0; x < 3; x++) {
                            const double g = fac * scot * scot * nb_dcot[p] * nb_u[3 * p + x];
                            smd_sts_add_g(natm, i, i, j, x, g, wi, grad, dsts);
                        }
                        for (int q = nb_off[j]; q < nb_off[j + 1]; q++) {
                            const int k = nb_j[q];
                            if (k == i)
                                continue;
                            const double rh2 = smd_rkk(smd_type(z[k]), 2);
                            const double cut2 = rh2 + 0.30;
                            const double djk = nb_d[q];
                            if (rh2 > 0.0 && djk < cut2) {
                                const double cjk = exp(0.30 / (djk - cut2));
                                const double dcjk = -cjk * 0.30 / ((djk - cut2) * (djk - cut2));
                                for (int x = 0; x < 3; x++) {
                                    const double g = fac * 2.0 * scot * nb_cot[p] * dcjk * nb_u[3 * q + x];
                                    smd_sts_add_g(natm, i, j, k, x, g, wi, grad, dsts);
                                }
                            }
                        }
                    }
                }
            }
            if (sigma[116] != 0.0) {
                for (int p = p0; p < p1; p++) {
                    const int j = nb_j[p];
                    if (z[j] != 6)
                        continue;
                    const double cut3 = 1.225 + 0.065;
                    const double d = nb_d[p];
                    if (d < cut3) {
                        const double ex = 0.065 / (d - cut3);
                        const double c3 = exp(ex), dc3 = -c3 * ex / (d - cut3);
                        sts[i] += c3 * sigma[116];
                        if (want_g)
                            for (int x = 0; x < 3; x++) {
                                const double g = sigma[116] * dc3 * nb_u[3 * p + x];
                                smd_sts_add_g(natm, i, i, j, x, g, wi, grad, dsts);
                            }
                    }
                }
            }
        } else if (zi == 6) {
            if (sigma[101] != 0.0) {
                for (int p = p0; p < p1; p++) {
                    const int j = nb_j[p];
                    if (z[j] != 6)
                        continue;
                    const double cut1 = 1.84 + 0.30, d = nb_d[p];
                    if (d < cut1) {
                        const double ex = 0.30 / (d - cut1), c1 = exp(ex), dc1 = -c1 * ex / (d - cut1);
                        sts[i] += c1 * sigma[101];
                        if (want_g)
                            for (int x = 0; x < 3; x++) {
                                const double g = sigma[101] * dc1 * nb_u[3 * p + x];
                                smd_sts_add_g(natm, i, i, j, x, g, wi, grad, dsts);
                            }
                    }
                }
            }
            if (sigma[110] != 0.0) {
                double rtkk = 0.0;
                for (int p = p0; p < p1; p++)
                    if (z[nb_j[p]] == 7)
                        rtkk += nb_cot[p];
                sts[i] += rtkk * rtkk * sigma[110];
                if (want_g && rtkk > 0.0)
                    for (int p = p0; p < p1; p++)
                        if (z[nb_j[p]] == 7) {
                            const int j = nb_j[p];
                            for (int x = 0; x < 3; x++) {
                                const double g = sigma[110] * 2.0 * rtkk * nb_dcot[p] * nb_u[3 * p + x];
                                smd_sts_add_g(natm, i, i, j, x, g, wi, grad, dsts);
                            }
                        }
            }
        }
    }
    free(nb_off), free(nb_j), free(nb_d), free(nb_u), free(nb_cot), free(nb_dcot);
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
        if (y - x > 1e-7 && nout < 128)
            out[nout++] = (seg_t) { x, y };
    }
    memcpy(segs, out, (size_t)nout * sizeof(seg_t));
    return nout;
}

/* Analytical SASA (Angstrom^2) and its nuclear derivatives via Gauss-Bonnet.
 * Uses O(1) spatial cell-list lookup when cl != NULL and arena scratch (zero heap malloc). */
static void sasa_sph(int i, int natm, const double *c, const double *rad, const smd_cell_list_t *cl,
    double *area_i, double wt_i, double *grad_loc, double *datar) {
    const double ri = rad[i];
    if (ri <= 0.0) {
        *area_i = 0.0;
        return;
    }
    int ix0 = 0, iy0 = 0, iz0 = 0;
    if (cl) {
        ix0 = (int)((c[3 * i + 0] - cl->x0) * cl->inv_h);
        iy0 = (int)((c[3 * i + 1] - cl->y0) * cl->inv_h);
        iz0 = (int)((c[3 * i + 2] - cl->z0) * cl->inv_h);
        if (ix0 < 0) ix0 = 0; else if (ix0 >= cl->nx) ix0 = cl->nx - 1;
        if (iy0 < 0) iy0 = 0; else if (iy0 >= cl->ny) iy0 = cl->ny - 1;
        if (iz0 < 0) iz0 = 0; else if (iz0 >= cl->nz) iz0 = cl->nz - 1;
    }
    int nov = 0;
    if (cl) {
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl->nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl->ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl->nz) continue;
                    const int cid = (ix * cl->ny + iy) * cl->nz + iz;
                    for (int j = cl->head[cid]; j >= 0; j = cl->next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        const double d = sqrt(rx * rx + ry * ry + rz * rz);
                        const double rj = rad[j];
                        if (d + ri <= rj + 1e-10) {
                            *area_i = 0.0;
                            return;
                        }
                        if (d < ri + rj - 1e-10 && d > fabs(ri - rj) + 1e-10)
                            nov++;
                    }
                }
            }
        }
    } else {
        for (int j = 0; j < natm; j++) {
            if (j == i) continue;
            const double rx = c[3 * j + 0] - c[3 * i + 0];
            const double ry = c[3 * j + 1] - c[3 * i + 1];
            const double rz = c[3 * j + 2] - c[3 * i + 2];
            const double d = sqrt(rx * rx + ry * ry + rz * rz);
            const double rj = rad[j];
            if (d + ri <= rj + 1e-10) {
                *area_i = 0.0;
                return;
            }
            if (d < ri + rj - 1e-10 && d > fabs(ri - rj) + 1e-10)
                nov++;
        }
    }
    if (nov == 0) {
        *area_i = 4.0 * M_PI * ri * ri;
        return;
    }
    const gdft_mark sm = gdft_arena_mark();
    int *ov = gdft_take((size_t)nov * sizeof(int));
    if (!ov) {
        gdft_arena_free(sm);
        return;
    }
    int pos = 0;
    if (cl) {
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl->nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl->ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl->nz) continue;
                    const int cid = (ix * cl->ny + iy) * cl->nz + iz;
                    for (int j = cl->head[cid]; j >= 0; j = cl->next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        const double d = sqrt(rx * rx + ry * ry + rz * rz);
                        const double rj = rad[j];
                        if (d < ri + rj - 1e-10 && d > fabs(ri - rj) + 1e-10 && pos < nov)
                            ov[pos++] = j;
                    }
                }
            }
        }
    } else {
        for (int j = 0; j < natm; j++) {
            if (j == i) continue;
            const double rx = c[3 * j + 0] - c[3 * i + 0];
            const double ry = c[3 * j + 1] - c[3 * i + 1];
            const double rz = c[3 * j + 2] - c[3 * i + 2];
            const double d = sqrt(rx * rx + ry * ry + rz * rz);
            const double rj = rad[j];
            if (d < ri + rj - 1e-10 && d > fabs(ri - rj) + 1e-10 && pos < nov)
                ov[pos++] = j;
        }
    }
    nov = pos;
    if (nov == 1) {
        const int j = ov[0];
        const double rj = rad[j];
        const double dx = c[3 * j + 0] - c[3 * i + 0];
        const double dy = c[3 * j + 1] - c[3 * i + 1];
        const double dz = c[3 * j + 2] - c[3 * i + 2];
        const double d = sqrt(dx * dx + dy * dy + dz * dz);
        const double cj = (d * d + ri * ri - rj * rj) / (2.0 * ri * d);
        *area_i = 2.0 * M_PI * ri * ri * (1.0 + cj);
        if (grad_loc || datar) {
            const double fac = 2.0 * M_PI * ri * ri * (d * d - ri * ri + rj * rj) / (2.0 * ri * d * d * d);
            const double dr[3] = { fac * dx, fac * dy, fac * dz };
            for (int x = 0; x < 3; x++) {
                if (grad_loc) {
                    grad_loc[3 * j + x] += wt_i * dr[x];
                    grad_loc[3 * i + x] -= wt_i * dr[x];
                }
                if (datar) {
                    datar[(j * natm + i) * 3 + x] += dr[x];
                    datar[(i * natm + i) * 3 + x] -= dr[x];
                }
            }
        }
        gdft_arena_free(sm);
        return;
    }
    double *u = gdft_take((size_t)(3 * nov) * sizeof(double));
    double *e1 = gdft_take((size_t)(3 * nov) * sizeof(double));
    double *e2 = gdft_take((size_t)(3 * nov) * sizeof(double));
    double *darr = gdft_take((size_t)nov * sizeof(double));
    double *carr = gdft_take((size_t)nov * sizeof(double));
    double *sarr = gdft_take((size_t)nov * sizeof(double));
    arc_t *arcs = gdft_take_zeros((size_t)(8 * nov) * sizeof(arc_t));
    if (!u || !e1 || !e2 || !darr || !carr || !sarr || !arcs) {
        gdft_arena_free(sm);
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
        if (nseg >= 2 && fabs(segs[0].a) < 1e-7 && fabs(segs[nseg - 1].b - 2.0 * M_PI) < 1e-7) {
            segs[nseg - 1].b = 2.0 * M_PI + segs[0].b;
            for (int q = 0; q < nseg - 1; q++)
                segs[q] = segs[q + 1];
            nseg--;
        }
        const int j = ov[m];
        const double rj = rad[j], d = darr[m], cj = carr[m], sj = sarr[m];
        for (int s = 0; s < nseg; s++) {
            const double p0 = segs[s].a, p1 = segs[s].b, dp = p1 - p0;
            if (dp < 1e-7)
                continue;
            if (grad_loc || datar) {
                const double cu = ri * ri * (d * d - ri * ri + rj * rj) / (2.0 * ri * d * d) * dp;
                const double ce1 = -ri * ri * sj / d * (sin(p1) - sin(p0));
                const double ce2 = ri * ri * sj / d * (cos(p1) - cos(p0));
                for (int x = 0; x < 3; x++) {
                    const double g = cu * u[3 * m + x] + ce1 * e1[3 * m + x] + ce2 * e2[3 * m + x];
                    if (grad_loc) {
                        grad_loc[3 * j + x] += wt_i * g;
                        grad_loc[3 * i + x] -= wt_i * g;
                    }
                    if (datar) {
                        datar[(j * natm + i) * 3 + x] += g;
                        datar[(i * natm + i) * 3 + x] -= g;
                    }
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
        /* Each loop (p0->p1 CCW around +u) bounds a buried cap union on its left;
         * exposed solid angle is 4*pi minus total buried solid angle (mod 4*pi). */
        omega = 4.0 * M_PI - omega - cap_loss;
        while (omega < -1e-8)
            omega += 4.0 * M_PI;
        while (omega > 4.0 * M_PI + 1e-8)
            omega -= 4.0 * M_PI;
        if (omega < 0.0)
            omega = 0.0;
    }
    *area_i = ri * ri * omega;
    gdft_arena_free(sm);
}

int gdft_smd_cds(const gdft_job *job, const gdft_mol *m, double *energy, double *grad) {
    const int natm = m->natm;
    const double toangs = 1.0 / BOHR_ANG;
    const gdft_mark am = gdft_arena_mark();
    double *c = gdft_take((size_t)(3 * natm) * sizeof(double));
    double *rad = gdft_take((size_t)natm * sizeof(double));
    double *area = gdft_take_zeros((size_t)natm * sizeof(double));
    double *sts = gdft_take_zeros((size_t)natm * sizeof(double));
    if (!c || !rad || !area || !sts) {
        gdft_arena_free(am);
        return -1;
    }
    double max_rad = 0.0;
    for (int a = 0; a < natm; a++) {
        for (int x = 0; x < 3; x++)
            c[3 * a + x] = job->xyz[3 * a + x] * toangs;
        const int z = m->z[a];
        rad[a] = (z >= 1 && z <= 102 ? BONDI[z - 1] : 2.00) + gdft_smd_probe_radius(job->solv_rsolv);
        if (rad[a] > max_rad)
            max_rad = rad[a];
    }
    smd_cell_list_t sasa_cl = { 0 };
    const int have_cl = (natm >= 8 && smd_cells_build(&sasa_cl, c, natm, 2.0 * max_rad + 0.05) == 0);
    double sigma[151], hsigma[151], cssigm = 0.0;
    smd_tbl(job, sigma, hsigma, &cssigm);
    smd_sts(natm, m->z, c, sigma, hsigma, sts, NULL, 0.0, NULL, NULL);
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int use_par = (natm >= 8 && nth > 1);
    const int pthr = use_par ? nth : 1;
    const double scale = 0.001 / TO_KCAL * toangs;
    const size_t g_stride = ((size_t)(3 * natm) + 15u) & ~(size_t)15u;
    double *g_parts = grad ? gdft_take_zeros((size_t)pthr * g_stride * sizeof(double)) : NULL;
    if (grad && !g_parts) {
        if (have_cl) free(sasa_cl.head), free(sasa_cl.next);
        gdft_arena_free(am);
        return -1;
    }
    double e_kcal = 0.0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : e_kcal) num_threads(pthr) if (use_par)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double *gloc = g_parts ? (g_parts + (size_t)tid * g_stride) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int i = 0; i < natm; i++) {
            area[i] = 0.0;
            const double wt_i = (sts[i] + cssigm) * scale;
            sasa_sph(i, natm, c, rad, have_cl ? &sasa_cl : NULL, &area[i], wt_i, gloc, NULL);
            e_kcal += area[i] * (sts[i] + cssigm) * 0.001;
        }
    }
    if (have_cl)
        free(sasa_cl.head), free(sasa_cl.next);
    if (energy)
        *energy = e_kcal / TO_KCAL;
    if (grad) {
        for (int t = 0; t < pthr; t++) {
            const double *gloc = g_parts + (size_t)t * g_stride;
            for (int k = 0; k < 3 * natm; k++)
                grad[k] += gloc[k];
        }
        smd_sts(natm, m->z, c, sigma, hsigma, sts, area, scale, grad, NULL);
    }
    gdft_arena_free(am);
    return 0;
}

/* Second derivative of SMD cutoff switching function t(r) = exp(dr / (r - cut)). */
static void smd_exp_d2(double rij, double dr, double cut, double *val, double *d1, double *d2) {
    *val = *d1 = *d2 = 0.0;
    if (rij > 0.0 && rij < cut) {
        const double dm = rij - cut;
        const double ex = dr / dm;
        const double c = exp(ex);
        *val = c;
        *d1 = -c * ex / dm;
        *d2 = c * (ex * ex + 2.0 * ex) / (dm * dm);
    }
}

static void smd_cot_d2(int zi, int zj, double rij, double *val, double *d1, double *d2) {
    *val = *d1 = *d2 = 0.0;
    const int ti = smd_type(zi), tj = smd_type(zj);
    if (!ti || !tj || rij <= 0.0)
        return;
    double rh = smd_rkk(ti, tj), dr = 0.30;
    if ((zi == 8 && zj == 6) || (zi == 6 && zj == 8))
        rh = 1.330, dr = 0.10;
    else if (zi == 8 && zj == 8)
        rh = 1.80, dr = 0.30;
    smd_exp_d2(rij, dr, rh + dr, val, d1, d2);
}

/* Accumulate wt * d2 f(r_ij) / (dC_Aa dC_Bb) into H[((A * natm + B) * 3 + a) * 3 + b]. */
static void smd_pair_hess_add(double *H, int natm, int i, int j, double d, const double *uij,
    double d1, double d2, double wt) {
    if (d <= 1e-12 || (d1 == 0.0 && d2 == 0.0) || wt == 0.0)
        return;
    const double c_iso = wt * d1 / d;
    const double c_an = wt * (d2 - d1 / d);
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            const double v = (a == b ? c_iso : 0.0) + c_an * uij[a] * uij[b];
            H[((i * natm + i) * 3 + a) * 3 + b] += v;
            H[((j * natm + j) * 3 + a) * 3 + b] += v;
            H[((i * natm + j) * 3 + a) * 3 + b] -= v;
            H[((j * natm + i) * 3 + a) * 3 + b] -= v;
        }
}

static int smd_act_add(int *act, int *nact, int cap, int a) {
    for (int k = 0; k < *nact; k++)
        if (act[k] == a)
            return k;
    if (*nact >= cap)
        return -1;
    const int idx = (*nact)++;
    act[idx] = a;
    return idx;
}

/* Accumulate sum_i area[i] * d2(sts[i]) / (dC_Aa dC_Bb) into H[((A * natm + B) * 3 + a) * 3 + b] (in Angstrom units).
 * Uses O(N) spatial cell-list CSR neighbor table (rcut = 3.10 A) and O(1) active-atom outer products. */
static void smd_sts_hess(int natm, const int *z, const double *c, const double sigma[151],
    const double hsigma[151], const double *area, double *H) {
    if (natm <= 0)
        return;
    const double rcut = 3.10;
    const double rcut2 = rcut * rcut;
    smd_cell_list_t cl = { 0 };
    if (smd_cells_build(&cl, c, natm, 3.20) != 0)
        return;
    const gdft_mark hm = gdft_arena_mark();
    int *nb_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int));
    if (!nb_off) {
        free(cl.head), free(cl.next);
        gdft_arena_free(hm);
        return;
    }
    for (int i = 0; i < natm; i++) {
        int ix0 = (int)((c[3 * i + 0] - cl.x0) * cl.inv_h);
        int iy0 = (int)((c[3 * i + 1] - cl.y0) * cl.inv_h);
        int iz0 = (int)((c[3 * i + 2] - cl.z0) * cl.inv_h);
        if (ix0 < 0) ix0 = 0; else if (ix0 >= cl.nx) ix0 = cl.nx - 1;
        if (iy0 < 0) iy0 = 0; else if (iy0 >= cl.ny) iy0 = cl.ny - 1;
        if (iz0 < 0) iz0 = 0; else if (iz0 >= cl.nz) iz0 = cl.nz - 1;
        int cnt = 0;
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl.nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl.ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl.nz) continue;
                    const int cid = (ix * cl.ny + iy) * cl.nz + iz;
                    for (int j = cl.head[cid]; j >= 0; j = cl.next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        if (rx * rx + ry * ry + rz * rz < rcut2)
                            cnt++;
                    }
                }
            }
        }
        nb_off[i + 1] = nb_off[i] + cnt;
    }
    const int nnz = nb_off[natm];
    const size_t nalloc = (size_t)(nnz > 0 ? nnz : 1);
    int *nb_j = gdft_take(nalloc * sizeof(int));
    double *nb_d = gdft_take(nalloc * sizeof(double));
    double *nb_u = gdft_take(3 * nalloc * sizeof(double));
    double *nb_cot = gdft_take(nalloc * sizeof(double));
    double *nb_dcot = gdft_take(nalloc * sizeof(double));
    double *nb_d2cot = gdft_take(nalloc * sizeof(double));
    if (!nb_j || !nb_d || !nb_u || !nb_cot || !nb_dcot || !nb_d2cot) {
        free(cl.head), free(cl.next);
        gdft_arena_free(hm);
        return;
    }
    for (int i = 0; i < natm; i++) {
        int ix0 = (int)((c[3 * i + 0] - cl.x0) * cl.inv_h);
        int iy0 = (int)((c[3 * i + 1] - cl.y0) * cl.inv_h);
        int iz0 = (int)((c[3 * i + 2] - cl.z0) * cl.inv_h);
        if (ix0 < 0) ix0 = 0; else if (ix0 >= cl.nx) ix0 = cl.nx - 1;
        if (iy0 < 0) iy0 = 0; else if (iy0 >= cl.ny) iy0 = cl.ny - 1;
        if (iz0 < 0) iz0 = 0; else if (iz0 >= cl.nz) iz0 = cl.nz - 1;
        int pos = nb_off[i];
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl.nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl.ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl.nz) continue;
                    const int cid = (ix * cl.ny + iy) * cl.nz + iz;
                    for (int j = cl.head[cid]; j >= 0; j = cl.next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        const double d2 = rx * rx + ry * ry + rz * rz;
                        if (d2 >= rcut2) continue;
                        const double d = sqrt(d2);
                        nb_j[pos] = j;
                        nb_d[pos] = d;
                        if (d > 1e-12) {
                            nb_u[3 * pos + 0] = rx / d;
                            nb_u[3 * pos + 1] = ry / d;
                            nb_u[3 * pos + 2] = rz / d;
                        } else {
                            nb_u[3 * pos + 0] = nb_u[3 * pos + 1] = nb_u[3 * pos + 2] = 0.0;
                        }
                        smd_cot_d2(z[i], z[j], d, &nb_cot[pos], &nb_dcot[pos], &nb_d2cot[pos]);
                        pos++;
                    }
                }
            }
        }
    }
    free(cl.head), free(cl.next);

    enum { ACT_CAP = 256 };
    int act_t[ACT_CAP], act_s[ACT_CAP];
    double g_t[3 * ACT_CAP], g_s[3 * ACT_CAP];

    for (int i = 0; i < natm; i++) {
        const double ai = area[i];
        if (ai == 0.0)
            continue;
        const int zi = z[i];
        const int p0 = nb_off[i], p1 = nb_off[i + 1];
        if (zi == 1) {
            for (int p = p0; p < p1; p++) {
                const int j = nb_j[p];
                const int zj = z[j];
                if (zj >= 1 && zj <= 100 && hsigma[zj] != 0.0)
                    smd_pair_hess_add(H, natm, i, j, nb_d[p], nb_u + 3 * p, nb_dcot[p], nb_d2cot[p], ai * hsigma[zj]);
            }
        } else if (zi == 8) {
            for (int p = p0; p < p1; p++) {
                const int j = nb_j[p];
                const int idx = z[j] == 6 ? 103 : z[j] == 7 ? 106
                    : z[j] == 15                            ? 114
                    : z[j] == 8                             ? 104
                                                            : 0;
                if (idx && sigma[idx] != 0.0)
                    smd_pair_hess_add(H, natm, i, j, nb_d[p], nb_u + 3 * p, nb_dcot[p], nb_d2cot[p], ai * sigma[idx]);
            }
        } else if (zi == 7) {
            double rtkks = 0.0;
            for (int p = p0; p < p1; p++) {
                const int j = nb_j[p];
                if (z[j] != 6)
                    continue;
                double rtkk3 = 0.0;
                for (int q = nb_off[j]; q < nb_off[j + 1]; q++) {
                    const int k = nb_j[q];
                    if (k == i)
                        continue;
                    const double rh2 = smd_rkk(smd_type(z[k]), 2);
                    if (rh2 > 0.0) {
                        double cv, dv, d2v;
                        smd_exp_d2(nb_d[q], 0.30, rh2 + 0.30, &cv, &dv, &d2v);
                        rtkk3 += cv;
                    }
                }
                rtkks += nb_cot[p] * rtkk3 * rtkk3;
            }
            if (rtkks > 0.0 && sigma[105] != 0.0) {
                const double w1 = ai * sigma[105] * 1.3 * pow(rtkks, 0.3);
                const double w2 = ai * sigma[105] * 1.3 * 0.3 * pow(rtkks, -0.7);
                int nact_t = 0;
                memset(g_t, 0, sizeof(g_t));
                for (int p = p0; p < p1; p++) {
                    const int j = nb_j[p];
                    if (z[j] != 6)
                        continue;
                    double scot = 0.0;
                    int nact_s = 0;
                    memset(g_s, 0, sizeof(g_s));
                    const int is_i = smd_act_add(act_s, &nact_s, ACT_CAP, i);
                    const int is_j = smd_act_add(act_s, &nact_s, ACT_CAP, j);
                    for (int q = nb_off[j]; q < nb_off[j + 1]; q++) {
                        const int k = nb_j[q];
                        if (k == i)
                            continue;
                        const double rh2 = smd_rkk(smd_type(z[k]), 2);
                        if (rh2 <= 0.0)
                            continue;
                        double cv, dv, d2v;
                        smd_exp_d2(nb_d[q], 0.30, rh2 + 0.30, &cv, &dv, &d2v);
                        scot += cv;
                        const int is_k = smd_act_add(act_s, &nact_s, ACT_CAP, k);
                        if (is_j >= 0 && is_k >= 0) {
                            for (int x = 0; x < 3; x++) {
                                const double g = dv * nb_u[3 * q + x];
                                g_s[3 * is_j + x] -= g;
                                g_s[3 * is_k + x] += g;
                            }
                        }
                    }
                    const double cij = nb_cot[p], dcij = nb_dcot[p], d2cij = nb_d2cot[p];
                    double g_cij[6] = { 0 };
                    const int it_i = smd_act_add(act_t, &nact_t, ACT_CAP, i);
                    const int it_j = smd_act_add(act_t, &nact_t, ACT_CAP, j);
                    for (int x = 0; x < 3; x++) {
                        const double g = dcij * nb_u[3 * p + x];
                        g_cij[x] = -g;
                        g_cij[3 + x] = g;
                        if (it_i >= 0) g_t[3 * it_i + x] += scot * scot * (-g);
                        if (it_j >= 0) g_t[3 * it_j + x] += scot * scot * g;
                    }
                    for (int m = 0; m < nact_s; m++) {
                        const int it_m = smd_act_add(act_t, &nact_t, ACT_CAP, act_s[m]);
                        if (it_m >= 0)
                            for (int x = 0; x < 3; x++)
                                g_t[3 * it_m + x] += 2.0 * cij * scot * g_s[3 * m + x];
                    }
                    smd_pair_hess_add(H, natm, i, j, nb_d[p], nb_u + 3 * p, dcij, d2cij, w1 * scot * scot);
                    for (int q = nb_off[j]; q < nb_off[j + 1]; q++) {
                        const int k = nb_j[q];
                        if (k == i)
                            continue;
                        const double rh2 = smd_rkk(smd_type(z[k]), 2);
                        if (rh2 <= 0.0)
                            continue;
                        double cv, dv, d2v;
                        smd_exp_d2(nb_d[q], 0.30, rh2 + 0.30, &cv, &dv, &d2v);
                        smd_pair_hess_add(H, natm, j, k, nb_d[q], nb_u + 3 * q, dv, d2v, w1 * 2.0 * cij * scot);
                    }
                    for (int ma = 0; ma < nact_s; ma++) {
                        const int a = act_s[ma];
                        for (int mb = 0; mb < nact_s; mb++) {
                            const int b = act_s[mb];
                            for (int ka = 0; ka < 3; ka++) {
                                const double gsa = g_s[3 * ma + ka];
                                const double gca = (ma == is_i ? g_cij[ka] : ma == is_j ? g_cij[3 + ka] : 0.0);
                                for (int kb = 0; kb < 3; kb++) {
                                    const double gsb = g_s[3 * mb + kb];
                                    const double gcb = (mb == is_i ? g_cij[kb] : mb == is_j ? g_cij[3 + kb] : 0.0);
                                    H[((a * natm + b) * 3 + ka) * 3 + kb] += w1 * (2.0 * cij * gsa * gsb + 2.0 * scot * (gca * gsb + gsa * gcb));
                                }
                            }
                        }
                    }
                }
                for (int ma = 0; ma < nact_t; ma++) {
                    const int a = act_t[ma];
                    for (int mb = 0; mb < nact_t; mb++) {
                        const int b = act_t[mb];
                        for (int ka = 0; ka < 3; ka++)
                            for (int kb = 0; kb < 3; kb++)
                                H[((a * natm + b) * 3 + ka) * 3 + kb] += w2 * g_t[3 * ma + ka] * g_t[3 * mb + kb];
                    }
                }
            }
            if (sigma[116] != 0.0) {
                for (int p = p0; p < p1; p++) {
                    const int j = nb_j[p];
                    if (z[j] != 6)
                        continue;
                    double cv, dv, d2v;
                    smd_exp_d2(nb_d[p], 0.065, 1.225 + 0.065, &cv, &dv, &d2v);
                    smd_pair_hess_add(H, natm, i, j, nb_d[p], nb_u + 3 * p, dv, d2v, ai * sigma[116]);
                }
            }
        } else if (zi == 6) {
            if (sigma[101] != 0.0) {
                for (int p = p0; p < p1; p++) {
                    const int j = nb_j[p];
                    if (z[j] != 6)
                        continue;
                    double cv, dv, d2v;
                    smd_exp_d2(nb_d[p], 0.30, 1.84 + 0.30, &cv, &dv, &d2v);
                    smd_pair_hess_add(H, natm, i, j, nb_d[p], nb_u + 3 * p, dv, d2v, ai * sigma[101]);
                }
            }
            if (sigma[110] != 0.0) {
                double rtkk = 0.0;
                int nact_t = 0;
                memset(g_t, 0, sizeof(g_t));
                const int it_i = smd_act_add(act_t, &nact_t, ACT_CAP, i);
                for (int p = p0; p < p1; p++) {
                    const int j = nb_j[p];
                    if (z[j] == 7) {
                        rtkk += nb_cot[p];
                        const int it_j = smd_act_add(act_t, &nact_t, ACT_CAP, j);
                        if (it_i >= 0 && it_j >= 0) {
                            for (int x = 0; x < 3; x++) {
                                const double g = nb_dcot[p] * nb_u[3 * p + x];
                                g_t[3 * it_i + x] -= g;
                                g_t[3 * it_j + x] += g;
                            }
                        }
                    }
                }
                if (rtkk > 0.0) {
                    const double w = ai * sigma[110];
                    for (int p = p0; p < p1; p++)
                        if (z[nb_j[p]] == 7)
                            smd_pair_hess_add(H, natm, i, nb_j[p], nb_d[p], nb_u + 3 * p,
                                nb_dcot[p], nb_d2cot[p], 2.0 * w * rtkk);
                    for (int ma = 0; ma < nact_t; ma++) {
                        const int a = act_t[ma];
                        for (int mb = 0; mb < nact_t; mb++) {
                            const int b = act_t[mb];
                            for (int ka = 0; ka < 3; ka++)
                                for (int kb = 0; kb < 3; kb++)
                                    H[((a * natm + b) * 3 + ka) * 3 + kb] += 2.0 * w * g_t[3 * ma + ka] * g_t[3 * mb + kb];
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(hm);
}

/* Second derivative of SASA of sphere i weighted by wt_i, accumulated into H[((A*natm+B)*3+a)*3+b] (Angstrom units).
 * Differentiates the exact Gauss-Bonnet analytic gradient datar over only the O(1) overlapping neighbors of sphere i. */
static void sasa_sph_hess(int i, int natm, double *c, const double *rad, const smd_cell_list_t *cl,
    double wt_i, double *H) {
    const double ri = rad[i];
    if (ri <= 0.0 || wt_i == 0.0)
        return;
    const gdft_mark sh = gdft_arena_mark();
    int *nbr = gdft_take((size_t)natm * sizeof(int));
    if (!nbr) {
        gdft_arena_free(sh);
        return;
    }
    int nnbr = 0;
    nbr[nnbr++] = i;
    if (cl) {
        int ix0 = (int)((c[3 * i + 0] - cl->x0) * cl->inv_h);
        int iy0 = (int)((c[3 * i + 1] - cl->y0) * cl->inv_h);
        int iz0 = (int)((c[3 * i + 2] - cl->z0) * cl->inv_h);
        if (ix0 < 0) ix0 = 0; else if (ix0 >= cl->nx) ix0 = cl->nx - 1;
        if (iy0 < 0) iy0 = 0; else if (iy0 >= cl->ny) iy0 = cl->ny - 1;
        if (iz0 < 0) iz0 = 0; else if (iz0 >= cl->nz) iz0 = cl->nz - 1;
        for (int dx = -1; dx <= 1; dx++) {
            const int ix = ix0 + dx;
            if (ix < 0 || ix >= cl->nx) continue;
            for (int dy = -1; dy <= 1; dy++) {
                const int iy = iy0 + dy;
                if (iy < 0 || iy >= cl->ny) continue;
                for (int dz = -1; dz <= 1; dz++) {
                    const int iz = iz0 + dz;
                    if (iz < 0 || iz >= cl->nz) continue;
                    const int cid = (ix * cl->ny + iy) * cl->nz + iz;
                    for (int j = cl->head[cid]; j >= 0; j = cl->next[j]) {
                        if (j == i) continue;
                        const double rx = c[3 * j + 0] - c[3 * i + 0];
                        const double ry = c[3 * j + 1] - c[3 * i + 1];
                        const double rz = c[3 * j + 2] - c[3 * i + 2];
                        const double d = sqrt(rx * rx + ry * ry + rz * rz);
                        if (d < ri + rad[j] + 1e-4 && d > fabs(ri - rad[j]) - 1e-4)
                            nbr[nnbr++] = j;
                    }
                }
            }
        }
    } else {
        for (int j = 0; j < natm; j++) {
            if (j == i)
                continue;
            const double dx = c[3 * j + 0] - c[3 * i + 0];
            const double dy = c[3 * j + 1] - c[3 * i + 1];
            const double dz = c[3 * j + 2] - c[3 * i + 2];
            const double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d < ri + rad[j] + 1e-4 && d > fabs(ri - rad[j]) - 1e-4)
                nbr[nnbr++] = j;
        }
    }
    if (nnbr <= 1) {
        gdft_arena_free(sh);
        return;
    }
    /* Local sub-problem of size nnbr: O(1) per sphere! */
    double *lc = gdft_take((size_t)(3 * nnbr) * sizeof(double));
    double *lrad = gdft_take((size_t)nnbr * sizeof(double));
    double *gp = gdft_take((size_t)(3 * nnbr * nnbr) * sizeof(double));
    double *gm = gdft_take((size_t)(3 * nnbr * nnbr) * sizeof(double));
    if (lc && lrad && gp && gm) {
        for (int p = 0; p < nnbr; p++) {
            const int g = nbr[p];
            lrad[p] = rad[g];
            for (int k = 0; k < 3; k++)
                lc[3 * p + k] = c[3 * g + k];
        }
        const double h = 1e-5;
        const double inv = wt_i / (2.0 * h);
        for (int p = 0; p < nnbr; p++) {
            const int ga = nbr[p];
            for (int ka = 0; ka < 3; ka++) {
                const double x0 = lc[3 * p + ka];
                double ap = 0.0, am = 0.0;
                memset(gp, 0, (size_t)(3 * nnbr * nnbr) * sizeof(double));
                memset(gm, 0, (size_t)(3 * nnbr * nnbr) * sizeof(double));
                lc[3 * p + ka] = x0 + h;
                sasa_sph(0, nnbr, lc, lrad, NULL, &ap, 0.0, NULL, gp);
                lc[3 * p + ka] = x0 - h;
                sasa_sph(0, nnbr, lc, lrad, NULL, &am, 0.0, NULL, gm);
                lc[3 * p + ka] = x0;
                for (int q = 0; q < nnbr; q++) {
                    const int gb = nbr[q];
                    for (int kb = 0; kb < 3; kb++) {
                        const double d2 = inv * (gp[(q * nnbr + 0) * 3 + kb] - gm[(q * nnbr + 0) * 3 + kb]);
                        H[((ga * natm + gb) * 3 + ka) * 3 + kb] += 0.5 * d2;
                        H[((gb * natm + ga) * 3 + kb) * 3 + ka] += 0.5 * d2;
                    }
                }
            }
        }
    }
    gdft_arena_free(sh);
}

/* Analytic SMD non-electrostatic (CDS) Hessian accumulated into hess[((a * natm + b) * 3 + k) * 3 + l] (Ha/bohr^2). */
int gdft_smd_cds_hess(const gdft_job *job, const gdft_mol *m, double *hess) {
    if (!job || !m || !hess)
        return 0;
    const int natm = m->natm;
    const double toangs = 1.0 / BOHR_ANG;
    double *c = malloc((size_t)(3 * natm) * sizeof(double));
    double *rad = malloc((size_t)natm * sizeof(double));
    double *area = malloc((size_t)natm * sizeof(double));
    double *sts = malloc((size_t)natm * sizeof(double));
    double *dsts = calloc((size_t)(3 * natm * natm), sizeof(double));
    double *datar = calloc((size_t)(3 * natm * natm), sizeof(double));
    double *H_ang = calloc((size_t)(natm * natm * 9), sizeof(double));
    if (!c || !rad || !area || !sts || !dsts || !datar || !H_ang) {
        free(c), free(rad), free(area), free(sts), free(dsts), free(datar), free(H_ang);
        return -1;
    }
    double max_rad = 0.0;
    for (int a = 0; a < natm; a++) {
        for (int x = 0; x < 3; x++)
            c[3 * a + x] = job->xyz[3 * a + x] * toangs;
        const int z = m->z[a];
        rad[a] = (z >= 1 && z <= 102 ? BONDI[z - 1] : 2.00) + gdft_smd_probe_radius(job->solv_rsolv);
        if (rad[a] > max_rad)
            max_rad = rad[a];
    }
    smd_cell_list_t sasa_cl = { 0 };
    const int have_cl = (natm >= 8 && smd_cells_build(&sasa_cl, c, natm, 2.0 * max_rad + 0.05) == 0);
    double sigma[151], hsigma[151], cssigm = 0.0;
    smd_tbl(job, sigma, hsigma, &cssigm);
    smd_sts(natm, m->z, c, sigma, hsigma, sts, NULL, 0.0, NULL, dsts);
    for (int i = 0; i < natm; i++) {
        area[i] = 0.0;
        sasa_sph(i, natm, c, rad, have_cl ? &sasa_cl : NULL, &area[i], 0.0, NULL, datar);
    }
    /* 1) sum_i area[i] * d2(sts[i]) */
    smd_sts_hess(natm, m->z, c, sigma, hsigma, area, H_ang);
    /* 2) sum_i (sts[i] + cssigm) * d2(area[i]) */
    for (int i = 0; i < natm; i++)
        sasa_sph_hess(i, natm, c, rad, have_cl ? &sasa_cl : NULL, sts[i] + cssigm, H_ang);
    if (have_cl)
        free(sasa_cl.head), free(sasa_cl.next);
    /* 3) Cross terms: sum_i [ d(sts[i])/dC_Aa * d(area[i])/dC_Bb + (Aa <-> Bb) ] */
    const int nth_h = job->nthreads > 1 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_h) if (natm >= 8 && nth_h > 1)
#endif
    for (int a = 0; a < natm; a++)
        for (int b = 0; b < natm; b++)
            for (int ka = 0; ka < 3; ka++)
                for (int kb = 0; kb < 3; kb++) {
                    double acc = 0.0;
                    for (int i = 0; i < natm; i++)
                        acc += dsts[(a * natm + i) * 3 + ka] * datar[(b * natm + i) * 3 + kb]
                            + dsts[(b * natm + i) * 3 + kb] * datar[(a * natm + i) * 3 + ka];
                    H_ang[((a * natm + b) * 3 + ka) * 3 + kb] += acc;
                }
    const double scale = (0.001 / TO_KCAL) * toangs * toangs;
    for (int64_t k = 0; k < (int64_t)natm * natm * 9; k++)
        hess[k] += H_ang[k] * scale;
    free(c), free(rad), free(area), free(sts), free(dsts), free(datar), free(H_ang);
    return 0;
}
