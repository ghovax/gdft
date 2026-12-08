/* Grimme D3 zero-damping (GD3) and Becke-Johnson damping (GD3BJ) dispersion energy and analytic gradient.
 * Reference data (c6ab pair table, reference coordination numbers and counts, covalent
 * radii, vdW pair radii, r4r2 factors) in d3_tbl.h match s-dftd3 exactly. */
#include "../priv.h"
#include "d3_tbl.h"
#include "gdft_arena.h"
#ifdef _OPENMP
#include <omp.h>
#endif

static const double D3_K1 = 16.0, D3_K2 = 4.0 / 3.0, D3_K3 = 4.0;

/* Reference C6 of the pair, column-major [iref + 7*jref] with the first index
 * always running over the references of the heavier element. */
static double c6_ref(int za, int zb, int i, int j) {
    const int hi = za > zb ? za : zb, lo = za > zb ? zb : za;
    const size_t base = ((size_t)(lo + hi * (hi - 1) / 2) - 1) * (D3_MAXREF * D3_MAXREF);
    return D3_C6AB[base + (size_t)(za > zb ? i + D3_MAXREF * j : j + D3_MAXREF * i)];
}

/* 3D spatial hash cell list for O(N) DFT-D3 neighbor iteration. */
typedef struct {
    int nx, ny, nz, ncells;
    double x0, y0, z0, inv_h;
    int *head;
    int *next;
} d3_cell_list_t;

static void d3_cells_build(d3_cell_list_t *cl, const double *xyz, int natm, double rcut) {
    double xmin = xyz[0], xmax = xyz[0], ymin = xyz[1], ymax = xyz[1], zmin = xyz[2], zmax = xyz[2];
    for (int a = 1; a < natm; a++) {
        if (xyz[3 * a] < xmin) xmin = xyz[3 * a];
        if (xyz[3 * a] > xmax) xmax = xyz[3 * a];
        if (xyz[3 * a + 1] < ymin) ymin = xyz[3 * a + 1];
        if (xyz[3 * a + 1] > ymax) ymax = xyz[3 * a + 1];
        if (xyz[3 * a + 2] < zmin) zmin = xyz[3 * a + 2];
        if (xyz[3 * a + 2] > zmax) zmax = xyz[3 * a + 2];
    }
    const double h = rcut > 1.0 ? rcut : 60.0;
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
    cl->head = gdft_take((size_t)cl->ncells * sizeof(int));
    cl->next = gdft_take((size_t)natm * sizeof(int));
    for (int c = 0; c < cl->ncells; c++)
        cl->head[c] = -1;
    for (int a = 0; a < natm; a++) {
        int ix = (int)((xyz[3 * a + 0] - cl->x0) * cl->inv_h);
        int iy = (int)((xyz[3 * a + 1] - cl->y0) * cl->inv_h);
        int iz = (int)((xyz[3 * a + 2] - cl->z0) * cl->inv_h);
        if (ix < 0) ix = 0; else if (ix >= cl->nx) ix = cl->nx - 1;
        if (iy < 0) iy = 0; else if (iy >= cl->ny) iy = cl->ny - 1;
        if (iz < 0) iz = 0; else if (iz >= cl->nz) iz = cl->nz - 1;
        const int cid = (ix * cl->ny + iy) * cl->nz + iz;
        cl->next[a] = cl->head[cid];
        cl->head[cid] = a;
    }
}

static int d3_cells_neighbors(const d3_cell_list_t *cl, const double *xyz, int a, double rcut2, int *out_nb) {
    int ix0 = (int)((xyz[3 * a + 0] - cl->x0) * cl->inv_h);
    int iy0 = (int)((xyz[3 * a + 1] - cl->y0) * cl->inv_h);
    int iz0 = (int)((xyz[3 * a + 2] - cl->z0) * cl->inv_h);
    if (ix0 < 0) ix0 = 0; else if (ix0 >= cl->nx) ix0 = cl->nx - 1;
    if (iy0 < 0) iy0 = 0; else if (iy0 >= cl->ny) iy0 = cl->ny - 1;
    if (iz0 < 0) iz0 = 0; else if (iz0 >= cl->nz) iz0 = cl->nz - 1;
    int cnt = 0;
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
                for (int b = cl->head[cid]; b >= 0; b = cl->next[b]) {
                    if (b == a) continue;
                    const double rx = xyz[3 * a] - xyz[3 * b];
                    const double ry = xyz[3 * a + 1] - xyz[3 * b + 1];
                    const double rz = xyz[3 * a + 2] - xyz[3 * b + 2];
                    if (rx * rx + ry * ry + rz * rz <= rcut2)
                        out_nb[cnt++] = b;
                }
            }
        }
    }
    return cnt;
}

int gdft_disp_d3(const gdft_job *job, const gdft_mol *m, double *energy, double *grad) {
    if (!job->disp)
        return 0;
    const int natm = m->natm;
    if (natm <= 0)
        return 0;
    for (int a = 0; a < natm; a++)
        if (m->z[a] <= 0 || m->z[a] > D3_ZMAX)
            return -1;

    const gdft_mark amark = gdft_arena_mark();
    double *cn = gdft_take_zeros((size_t)natm * sizeof(double));
    double *dE_dcn = grad ? gdft_take_zeros((size_t)natm * sizeof(double)) : NULL;
    double *wt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(double));
    double *dwt = grad ? gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(double)) : NULL;

    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const double d3_rcut = 50.0;
    const double d3_rcut2 = d3_rcut * d3_rcut;
    d3_cell_list_t cl = { 0 };
    d3_cells_build(&cl, m->xyz_f, natm, d3_rcut);

    /* Fractional coordination numbers (O(A) cell-list, lock-free OpenMP) */
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        int *nb_buf = gdft_take((size_t)natm * sizeof(int));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int a = 0; a < natm; a++) {
            const double ra = D3_RCOV[m->z[a]];
            double cna = 0.0;
            const int nnb = d3_cells_neighbors(&cl, m->xyz_f, a, d3_rcut2, nb_buf);
            for (int k = 0; k < nnb; k++) {
                const int b = nb_buf[k];
                if (b == a)
                    continue;
                const double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
                const double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
                const double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1e-12 || r2 > d3_rcut2)
                    continue;
                const double r = sqrt(r2);
                const double rcov = D3_K2 * (ra + D3_RCOV[m->z[b]]);
                const double ex = exp(-D3_K1 * (rcov / r - 1.0));
                cna += 1.0 / (1.0 + ex);
            }
            cn[a] = cna;
        }
        gdft_arena_free(tm);
    }

    /* Reference state Gaussian weights */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1)
#endif
    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nr = D3_NREF[za];
        double sum_w = 0.0, sum_dw = 0.0;
        for (int i = 0; i < nr; i++) {
            const double diff = cn[a] - D3_CNREF[za * D3_MAXREF + i];
            const double w = exp(-D3_K3 * diff * diff);
            wt[a * D3_MAXREF + i] = w;
            sum_w += w;
            if (grad) {
                const double dw = -2.0 * D3_K3 * diff * w;
                dwt[a * D3_MAXREF + i] = dw;
                sum_dw += dw;
            }
        }
        const double inv_w = sum_w > 1e-30 ? 1.0 / sum_w : 0.0;
        for (int i = 0; i < nr; i++) {
            const double wi = wt[a * D3_MAXREF + i] * inv_w;
            if (grad)
                dwt[a * D3_MAXREF + i] = (dwt[a * D3_MAXREF + i] - wi * sum_dw) * inv_w;
            wt[a * D3_MAXREF + i] = wi;
        }
    }

    /* Pairwise dispersion energy and direct + CN-chain derivatives (O(A) cell-list) */
    const int bj = job->disp == 2;
    const double s6 = (double)(job->disp_s6 > 0.0 ? job->disp_s6 : 1.0);
    const double s8 = (double)(job->disp_s8 != 0.0 ? job->disp_s8 : (bj ? 0.7875 : 0.722));
    const double a1 = (double)(job->disp_a1 > 0.0 ? job->disp_a1 : (bj ? 0.4289 : 1.217));
    const double a2 = (double)(job->disp_a2 != 0.0 ? job->disp_a2 : (bj ? 4.4407 : 0.0));

    double e_tot = 0.0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : e_tot) num_threads(nth) if (nth > 1)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        int *nb_buf = gdft_take((size_t)natm * sizeof(int));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int a = 0; a < natm; a++) {
            const int za = m->z[a], nra = D3_NREF[za];
            double ga0 = 0.0, ga1 = 0.0, ga2 = 0.0, de_cn_a = 0.0;
            const int nnb = d3_cells_neighbors(&cl, m->xyz_f, a, d3_rcut2, nb_buf);
            for (int k = 0; k < nnb; k++) {
                const int b = nb_buf[k];
                if (b == a)
                    continue;
                const double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
                const double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
                const double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
                const double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 < 1e-12 || r2 > d3_rcut2)
                    continue;
                const double r = sqrt(r2);
                const int zb = m->z[b], nrb = D3_NREF[zb];
                double c6 = 0.0, dc6_da = 0.0;
                for (int i = 0; i < nra; i++) {
                    const double wi = wt[a * D3_MAXREF + i];
                    const double dwi = grad ? dwt[a * D3_MAXREF + i] : 0.0;
                    for (int j = 0; j < nrb; j++) {
                        const double wj = wt[b * D3_MAXREF + j];
                        const double cr = c6_ref(za, zb, i, j);
                        c6 += wi * wj * cr;
                        if (grad)
                            dc6_da += dwi * wj * cr;
                    }
                }
                const double qfac = 3.0 * D3_R2R4[za] * D3_R2R4[zb];
                const double c8 = qfac * c6;
                const double r0 = sqrt(qfac);
                const double r6 = r2 * r2 * r2, r8 = r6 * r2;
                double e_ab, dE_dr = 0.0, dE_dc6 = 0.0;
                if (bj) {
                    const double r0bj = a1 * r0 + a2;
                    const double r0_2 = r0bj * r0bj, r0_6 = r0_2 * r0_2 * r0_2, r0_8 = r0_6 * r0_2;
                    const double den6 = r6 + r0_6, den8 = r8 + r0_8;
                    e_ab = -(s6 * c6 / den6 + s8 * c8 / den8);
                    if (grad) {
                        dE_dc6 = -(s6 / den6 + s8 * qfac / den8);
                        dE_dr = 6.0 * s6 * c6 * r6 / (r * den6 * den6) + 8.0 * s8 * c8 * r8 / (r * den8 * den8);
                    }
                } else {
                    const int hi = za > zb ? za : zb, lo = za > zb ? zb : za;
                    const double rvdw = D3_VDWR[(size_t)(lo + hi * (hi - 1) / 2) - 1];
                    const double sr6 = a1 > 0.0 ? a1 : 1.0;
                    const double t6 = pow(r / (sr6 * rvdw), -14.0), t8 = pow(r / rvdw, -16.0);
                    const double f6 = 1.0 / (1.0 + 6.0 * t6), f8 = 1.0 / (1.0 + 6.0 * t8);
                    e_ab = -(s6 * c6 * f6 / r6 + s8 * c8 * f8 / r8);
                    if (grad) {
                        dE_dc6 = -(s6 * f6 / r6 + s8 * qfac * f8 / r8);
                        const double df6 = 84.0 * t6 * f6 * f6 / r;
                        const double df8 = 96.0 * t8 * f8 * f8 / r;
                        dE_dr = s6 * c6 * (6.0 * f6 / (r6 * r) - df6 / r6) + s8 * c8 * (8.0 * f8 / (r8 * r) - df8 / r8);
                    }
                }
                e_tot += 0.5 * e_ab;
                if (grad) {
                    const double g_r = dE_dr / r;
                    ga0 += g_r * dx;
                    ga1 += g_r * dy;
                    ga2 += g_r * dz;
                    de_cn_a += dE_dc6 * dc6_da;
                }
            }
            if (grad) {
                grad[3 * a + 0] += ga0;
                grad[3 * a + 1] += ga1;
                grad[3 * a + 2] += ga2;
                dE_dcn[a] = de_cn_a;
            }
        }
        gdft_arena_free(tm);
    }
    if (grad) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1)
#endif
        {
            const gdft_mark tm = gdft_arena_mark();
            int *nb_buf = gdft_take((size_t)natm * sizeof(int));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int a = 0; a < natm; a++) {
                double ga0 = 0.0, ga1 = 0.0, ga2 = 0.0;
                const double dea = dE_dcn[a];
                const double ra = D3_RCOV[m->z[a]];
                const int nnb = d3_cells_neighbors(&cl, m->xyz_f, a, d3_rcut2, nb_buf);
                for (int k = 0; k < nnb; k++) {
                    const int b = nb_buf[k];
                    if (b == a)
                        continue;
                    const double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
                    const double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
                    const double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < 1e-12 || r2 > d3_rcut2)
                        continue;
                    const double r = sqrt(r2);
                    const double rcov = D3_K2 * (ra + D3_RCOV[m->z[b]]);
                    const double ex = exp(-D3_K1 * (rcov / r - 1.0));
                    const double f = 1.0 / (1.0 + ex);
                    const double dcn_ab = -f * f * ex * D3_K1 * rcov / r2;
                    const double c = (dea + dE_dcn[b]) * dcn_ab / r;
                    ga0 += c * dx;
                    ga1 += c * dy;
                    ga2 += c * dz;
                }
                grad[3 * a + 0] += ga0;
                grad[3 * a + 1] += ga1;
                grad[3 * a + 2] += ga2;
            }
            gdft_arena_free(tm);
        }
    }
    if (energy)
        *energy += e_tot;
    gdft_arena_free(amark);
    return 0;
}

int gdft_disp_d3_hess(const gdft_job *job, const gdft_mol *m, double *hess) {
    if (!job->disp || !hess)
        return 0;
    const int natm = m->natm, nx = 3 * natm;
    if (natm <= 0)
        return 0;
    for (int a = 0; a < natm; a++)
        if (m->z[a] <= 0 || m->z[a] > D3_ZMAX)
            return -1;

    const gdft_mark amark = gdft_arena_mark();
    const double d3_rcut = 50.0, d3_rcut2 = d3_rcut * d3_rcut;
    d3_cell_list_t cl = { 0 };
    d3_cells_build(&cl, m->xyz_f, natm, d3_rcut);

    /* Build compact CSR neighbor list (all b != a within d3_rcut) for O(A) Hessian assembly. */
    int *nb_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int));
    int *nb_buf = gdft_take((size_t)natm * sizeof(int));
    for (int a = 0; a < natm; a++) {
        int cnt = 0;
        const int nnb = d3_cells_neighbors(&cl, m->xyz_f, a, d3_rcut2, nb_buf);
        for (int k = 0; k < nnb; k++) {
            const int b = nb_buf[k];
            if (b == a) continue;
            const double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            const double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            const double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= 1e-12 && r2 <= d3_rcut2)
                cnt++;
        }
        nb_off[a + 1] = nb_off[a] + cnt;
    }
    const int nnz = nb_off[natm];
    const size_t nalloc = (size_t)(nnz > 0 ? nnz : 1);
    int *nb_b = gdft_take(nalloc * sizeof(int));
    double *nb_df = gdft_take(nalloc * sizeof(double));
    double *nb_d2f = gdft_take(nalloc * sizeof(double));
    double *nb_dcn = gdft_take(3 * nalloc * sizeof(double));
    double *dcn_self = gdft_take_zeros((size_t)nx * sizeof(double));
    double *cn = gdft_take_zeros((size_t)natm * sizeof(double));
    double *dE_dcn = gdft_take_zeros((size_t)natm * sizeof(double));
    double *d2E_diag = gdft_take_zeros((size_t)natm * sizeof(double));
    double *wt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(double));
    double *dwt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(double));
    double *d2wt = gdft_take_zeros((size_t)natm * D3_MAXREF * sizeof(double));

    for (int a = 0; a < natm; a++) {
        const double ra = D3_RCOV[m->z[a]];
        int pos = nb_off[a];
        const int nnb = d3_cells_neighbors(&cl, m->xyz_f, a, d3_rcut2, nb_buf);
        for (int k = 0; k < nnb; k++) {
            const int b = nb_buf[k];
            if (b == a) continue;
            const double dx = m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0];
            const double dy = m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1];
            const double dz = m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < 1e-12 || r2 > d3_rcut2)
                continue;
            const double r = sqrt(r2);
            const double rcov = D3_K2 * (ra + D3_RCOV[m->z[b]]);
            const double c = D3_K1 * rcov;
            const double ex = exp(-D3_K1 * (rcov / r - 1.0));
            const double f = 1.0 / (1.0 + ex);
            const double df_dr = -f * f * ex * c / r2;
            const double d2f_dr2 = df_dr * (-2.0 / r - (c / r2) * (1.0 - 2.0 * f));
            cn[a] += f;
            nb_b[pos] = b;
            nb_df[pos] = df_dr;
            nb_d2f[pos] = d2f_dr2;
            const double ux = dx / r, uy = dy / r, uz = dz / r;
            nb_dcn[3 * pos + 0] = -df_dr * ux;
            nb_dcn[3 * pos + 1] = -df_dr * uy;
            nb_dcn[3 * pos + 2] = -df_dr * uz;
            dcn_self[3 * a + 0] += df_dr * ux;
            dcn_self[3 * a + 1] += df_dr * uy;
            dcn_self[3 * a + 2] += df_dr * uz;
            pos++;
        }
    }

    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nr = D3_NREF[za];
        double sw = 0.0, sdw = 0.0, sd2w = 0.0;
        for (int i = 0; i < nr; i++) {
            const double diff = cn[a] - D3_CNREF[za * D3_MAXREF + i];
            const double w = exp(-D3_K3 * diff * diff);
            const double dw = -2.0 * D3_K3 * diff * w;
            const double d2w = (-2.0 * D3_K3 + 4.0 * D3_K3 * D3_K3 * diff * diff) * w;
            wt[a * D3_MAXREF + i] = w, dwt[a * D3_MAXREF + i] = dw, d2wt[a * D3_MAXREF + i] = d2w;
            sw += w, sdw += dw, sd2w += d2w;
        }
        const double inv = sw > 1e-30 ? 1.0 / sw : 0.0;
        for (int i = 0; i < nr; i++) {
            const double wi = wt[a * D3_MAXREF + i] * inv;
            const double dwi = (dwt[a * D3_MAXREF + i] - wi * sdw) * inv;
            const double d2wi = (d2wt[a * D3_MAXREF + i] - 2.0 * dwi * sdw - wi * sd2w) * inv;
            wt[a * D3_MAXREF + i] = wi, dwt[a * D3_MAXREF + i] = dwi, d2wt[a * D3_MAXREF + i] = d2wi;
        }
    }

    const int bj = job->disp == 2;
    const double s6 = (double)(job->disp_s6 > 0.0 ? job->disp_s6 : 1.0);
    const double s8 = (double)(job->disp_s8 != 0.0 ? job->disp_s8 : (bj ? 0.7875 : 0.722));
    const double a1 = (double)(job->disp_a1 > 0.0 ? job->disp_a1 : (bj ? 0.4289 : 1.217));
    const double a2 = (double)(job->disp_a2 != 0.0 ? job->disp_a2 : (bj ? 4.4407 : 0.0));

    for (int a = 0; a < natm; a++) {
        const int za = m->z[a], nra = D3_NREF[za];
        for (int p = nb_off[a]; p < nb_off[a + 1]; p++) {
            const int b = nb_b[p];
            if (b <= a)
                continue;
            const double dr[3] = {
                m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0],
                m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1],
                m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2],
            };
            const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            if (r2 < 1e-12)
                continue;
            const double r = sqrt(r2);
            const double u[3] = { dr[0] / r, dr[1] / r, dr[2] / r };
            const int zb = m->z[b], nrb = D3_NREF[zb];
            double c6 = 0.0, dc6_da = 0.0, dc6_db = 0.0, d2c6_da2 = 0.0, d2c6_db2 = 0.0, d2c6_dab = 0.0;
            for (int i = 0; i < nra; i++) {
                const double wi = wt[a * D3_MAXREF + i], dwi = dwt[a * D3_MAXREF + i], d2wi = d2wt[a * D3_MAXREF + i];
                for (int j = 0; j < nrb; j++) {
                    const double wj = wt[b * D3_MAXREF + j], dwj = dwt[b * D3_MAXREF + j], d2wj = d2wt[b * D3_MAXREF + j];
                    const double cr = c6_ref(za, zb, i, j);
                    c6 += wi * wj * cr;
                    dc6_da += dwi * wj * cr, dc6_db += wi * dwj * cr;
                    d2c6_da2 += d2wi * wj * cr, d2c6_db2 += wi * d2wj * cr, d2c6_dab += dwi * dwj * cr;
                }
            }
            const double qfac = 3.0 * D3_R2R4[za] * D3_R2R4[zb];
            const double r0 = sqrt(qfac);
            const double r6 = r2 * r2 * r2, r8 = r6 * r2;
            const int hi = za > zb ? za : zb, lo = za > zb ? zb : za;
            const double rvdw = D3_VDWR[(size_t)(lo + hi * (hi - 1) / 2) - 1];

            double de_dr = 0.0, d2e_dr2 = 0.0, de_dc6 = 0.0, d2e_drdc6 = 0.0;
            if (bj) {
                const double r0bj = a1 * r0 + a2;
                const double r0_2 = r0bj * r0bj, r0_6 = r0_2 * r0_2 * r0_2, r0_8 = r0_6 * r0_2;
                const double den6 = r6 + r0_6, den8 = r8 + r0_8;
                const double g6_r = 6.0 * s6 * r6 / (r * den6 * den6);
                const double g8_r = 8.0 * s8 * qfac * r8 / (r * den8 * den8);
                const double g6_rr = 6.0 * s6 * (r6 / r2) * (5.0 * r0_6 - 7.0 * r6) / (den6 * den6 * den6);
                const double g8_rr = 8.0 * s8 * qfac * (r8 / r2) * (7.0 * r0_8 - 9.0 * r8) / (den8 * den8 * den8);
                de_dr = c6 * (g6_r + g8_r);
                d2e_dr2 = c6 * (g6_rr + g8_rr);
                de_dc6 = -s6 / den6 - s8 * qfac / den8;
                d2e_drdc6 = g6_r + g8_r;
            } else {
                const double sr6 = a1 > 0.0 ? a1 : 1.0;
                const double t6 = pow(r / (sr6 * rvdw), -14.0), t8 = pow(r / rvdw, -16.0);
                const double f6 = 1.0 / (1.0 + 6.0 * t6), f8 = 1.0 / (1.0 + 6.0 * t8);
                const double df6 = 84.0 * t6 * f6 * f6 / r;
                const double df8 = 96.0 * t8 * f8 * f8 / r;
                const double d2f6 = 84.0 * t6 * f6 * f6 / r2 * (12.0 * 14.0 * t6 * f6 - 15.0);
                const double d2f8 = 96.0 * t8 * f8 * f8 / r2 * (12.0 * 16.0 * t8 * f8 - 17.0);
                const double g6_r = s6 * (6.0 * f6 / (r6 * r) - df6 / r6);
                const double g8_r = s8 * qfac * (8.0 * f8 / (r8 * r) - df8 / r8);
                const double g6_rr = s6 * (-42.0 * f6 / r8 + 12.0 * df6 / (r6 * r) - d2f6 / r6);
                const double g8_rr = s8 * qfac * (-72.0 * f8 / (r8 * r2) + 16.0 * df8 / (r8 * r) - d2f8 / r8);
                de_dr = c6 * (g6_r + g8_r);
                d2e_dr2 = c6 * (g6_rr + g8_rr);
                de_dc6 = -s6 * f6 / r6 - s8 * qfac * f8 / r8;
                d2e_drdc6 = g6_r + g8_r;
            }
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    const double k = (de_dr / r) * ((i == j ? 1.0 : 0.0) - u[i] * u[j]) + d2e_dr2 * u[i] * u[j];
                    hess[(3 * a + i) * nx + 3 * a + j] += k;
                    hess[(3 * b + i) * nx + 3 * b + j] += k;
                    hess[(3 * a + i) * nx + 3 * b + j] -= k;
                    hess[(3 * b + i) * nx + 3 * a + j] -= k;
                }
            /* Sparse mixed derivative: d(C6)/dy = dc6_da * dcn_a/dy + dc6_db * dcn_b/dy */
            const double fa = dc6_da * d2e_drdc6;
            const double fb = dc6_db * d2e_drdc6;
            for (int j = 0; j < 3; j++) {
                const double va = fa * dcn_self[3 * a + j];
                const double vb = fb * dcn_self[3 * b + j];
                for (int i = 0; i < 3; i++) {
                    const double ma = va * u[i], mb = vb * u[i];
                    hess[(3 * a + i) * nx + 3 * a + j] += ma;
                    hess[(3 * a + j) * nx + 3 * a + i] += ma;
                    hess[(3 * b + i) * nx + 3 * a + j] -= ma;
                    hess[(3 * a + j) * nx + 3 * b + i] -= ma;
                    hess[(3 * a + i) * nx + 3 * b + j] += mb;
                    hess[(3 * b + j) * nx + 3 * a + i] += mb;
                    hess[(3 * b + i) * nx + 3 * b + j] -= mb;
                    hess[(3 * b + j) * nx + 3 * b + i] -= mb;
                }
            }
            for (int q = nb_off[a]; q < nb_off[a + 1]; q++) {
                const int c = nb_b[q];
                for (int j = 0; j < 3; j++) {
                    const double va = fa * nb_dcn[3 * q + j];
                    for (int i = 0; i < 3; i++) {
                        const double ma = va * u[i];
                        hess[(3 * a + i) * nx + 3 * c + j] += ma;
                        hess[(3 * c + j) * nx + 3 * a + i] += ma;
                        hess[(3 * b + i) * nx + 3 * c + j] -= ma;
                        hess[(3 * c + j) * nx + 3 * b + i] -= ma;
                    }
                }
            }
            for (int q = nb_off[b]; q < nb_off[b + 1]; q++) {
                const int c = nb_b[q];
                for (int j = 0; j < 3; j++) {
                    const double vb = fb * nb_dcn[3 * q + j];
                    for (int i = 0; i < 3; i++) {
                        const double mb = vb * u[i];
                        hess[(3 * a + i) * nx + 3 * c + j] += mb;
                        hess[(3 * c + j) * nx + 3 * a + i] += mb;
                        hess[(3 * b + i) * nx + 3 * c + j] -= mb;
                        hess[(3 * c + j) * nx + 3 * b + i] -= mb;
                    }
                }
            }
            dE_dcn[a] += de_dc6 * dc6_da;
            dE_dcn[b] += de_dc6 * dc6_db;
            d2E_diag[a] += de_dc6 * d2c6_da2;
            d2E_diag[b] += de_dc6 * d2c6_db2;
            /* Off-diagonal CN^2 chain term: d2E/(dcn_a dcn_b) * (dcn_a/dx * dcn_b/dy + dcn_b/dx * dcn_a/dy) */
            const double w_ab = de_dc6 * d2c6_dab;
            if (w_ab != 0.0) {
                const int na_nb = nb_off[a + 1] - nb_off[a];
                const int nb_nb = nb_off[b + 1] - nb_off[b];
                for (int ia = -1; ia < na_nb; ia++) {
                    const int ca = ia < 0 ? a : nb_b[nb_off[a] + ia];
                    const double *ga = ia < 0 ? (dcn_self + 3 * a) : (nb_dcn + 3 * (nb_off[a] + ia));
                    for (int ib = -1; ib < nb_nb; ib++) {
                        const int cb = ib < 0 ? b : nb_b[nb_off[b] + ib];
                        const double *gb = ib < 0 ? (dcn_self + 3 * b) : (nb_dcn + 3 * (nb_off[b] + ib));
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++) {
                                const double v = w_ab * ga[i] * gb[j];
                                hess[(3 * ca + i) * nx + 3 * cb + j] += v;
                                hess[(3 * cb + j) * nx + 3 * ca + i] += v;
                            }
                    }
                }
            }
        }
    }

    /* Diagonal CN^2 chain term: d2E_diag[a] * dcn_a/dx * dcn_a/dy */
    for (int a = 0; a < natm; a++) {
        const double w_aa = d2E_diag[a];
        if (w_aa == 0.0)
            continue;
        const int na_nb = nb_off[a + 1] - nb_off[a];
        for (int ia = -1; ia < na_nb; ia++) {
            const int ca = ia < 0 ? a : nb_b[nb_off[a] + ia];
            const double *ga = ia < 0 ? (dcn_self + 3 * a) : (nb_dcn + 3 * (nb_off[a] + ia));
            for (int ib = -1; ib < na_nb; ib++) {
                const int cb = ib < 0 ? a : nb_b[nb_off[a] + ib];
                const double *gb = ib < 0 ? (dcn_self + 3 * a) : (nb_dcn + 3 * (nb_off[a] + ib));
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        hess[(3 * ca + i) * nx + 3 * cb + j] += w_aa * ga[i] * gb[j];
            }
        }
    }

    /* Second derivative of CN with respect to coordinates */
    for (int a = 0; a < natm; a++) {
        for (int p = nb_off[a]; p < nb_off[a + 1]; p++) {
            const int b = nb_b[p];
            if (b <= a)
                continue;
            const double dr[3] = {
                m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0],
                m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1],
                m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2],
            };
            const double r = sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]);
            if (r < 1e-6)
                continue;
            const double u[3] = { dr[0] / r, dr[1] / r, dr[2] / r };
            const double wcn = dE_dcn[a] + dE_dcn[b];
            const double df = nb_df[p] / r;
            const double d2f = nb_d2f[p];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    const double k = wcn * (df * ((i == j ? 1.0 : 0.0) - u[i] * u[j]) + d2f * u[i] * u[j]);
                    hess[(3 * a + i) * nx + 3 * a + j] += k;
                    hess[(3 * b + i) * nx + 3 * b + j] += k;
                    hess[(3 * a + i) * nx + 3 * b + j] -= k;
                    hess[(3 * b + i) * nx + 3 * a + j] -= k;
                }
        }
    }
    gdft_arena_free(amark);
    return 0;
}
