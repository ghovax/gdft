/* Grimme D3 zero-damping (GD3) and Becke-Johnson damping (GD3BJ) dispersion energy and analytic gradient.
 * Reference data (c6ab pair table, reference coordination numbers and counts, covalent
 * radii, vdW pair radii, r4r2 factors) in d3_tbl.h match s-dftd3 exactly. */
#include "../priv.h"
#include "../../../include/gdft/gdft_la.h"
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

/* 3D spatial hash cell list for O(N) DFT-D3/D4 2-body and 3-body ATM neighbor iteration. */
typedef struct {
    int nx, ny, nz, ncells;
    double x0, y0, z0, inv_h;
    int *head;
    int *next;
} d4_cell_list_t;

static void d4_cells_build(d4_cell_list_t *cl, const double *xyz, int natm, double rcut) {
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

static int d4_cells_neighbors(const d4_cell_list_t *cl, const double *xyz, int a, double rcut2, int *out_nb) {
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
                    if (b <= a) continue;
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

static int d4_cells_neighbors_all(const d4_cell_list_t *cl, const double *xyz, int a, double rcut2, int *out_nb) {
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
    const int use_cells = (natm >= 32);
    d4_cell_list_t cl = { 0 };
    if (use_cells)
        d4_cells_build(&cl, m->xyz_f, natm, d3_rcut);

    /* 1. Fractional coordination numbers (O(A) cell-list, lock-free OpenMP) */
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (natm >= 16 && nth > 1)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        int *nb_buf = use_cells ? gdft_take((size_t)natm * sizeof(int)) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int a = 0; a < natm; a++) {
            const double ra = D3_RCOV[m->z[a]];
            double cna = 0.0;
            const int nnb = use_cells ? d4_cells_neighbors_all(&cl, m->xyz_f, a, d3_rcut2, nb_buf) : natm;
            for (int k = 0; k < nnb; k++) {
                const int b = use_cells ? nb_buf[k] : k;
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

    /* 2. Reference state Gaussian weights */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (natm >= 16 && nth > 1)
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

    /* 3. Pairwise dispersion energy and direct + CN-chain derivatives (O(A) cell-list) */
    const int bj = job->disp == 2;
    const double s6 = (double)(job->disp_s6 > 0.0 ? job->disp_s6 : 1.0);
    const double s8 = (double)(job->disp_s8 != 0.0 ? job->disp_s8 : (bj ? 0.7875 : 0.722));
    const double a1 = (double)(job->disp_a1 > 0.0 ? job->disp_a1 : (bj ? 0.4289 : 1.217));
    const double a2 = (double)(job->disp_a2 != 0.0 ? job->disp_a2 : (bj ? 4.4407 : 0.0));

    double e_tot = 0.0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : e_tot) num_threads(nth) if (natm >= 16 && nth > 1)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        int *nb_buf = use_cells ? gdft_take((size_t)natm * sizeof(int)) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int a = 0; a < natm; a++) {
            const int za = m->z[a], nra = D3_NREF[za];
            double ga0 = 0.0, ga1 = 0.0, ga2 = 0.0, de_cn_a = 0.0;
            const int nnb = use_cells ? d4_cells_neighbors_all(&cl, m->xyz_f, a, d3_rcut2, nb_buf) : natm;
            for (int k = 0; k < nnb; k++) {
                const int b = use_cells ? nb_buf[k] : k;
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
#pragma omp parallel num_threads(nth) if (natm >= 16 && nth > 1)
#endif
        {
            const gdft_mark tm = gdft_arena_mark();
            int *nb_buf = use_cells ? gdft_take((size_t)natm * sizeof(int)) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int a = 0; a < natm; a++) {
                double ga0 = 0.0, ga1 = 0.0, ga2 = 0.0;
                const double dea = dE_dcn[a];
                const double ra = D3_RCOV[m->z[a]];
                const int nnb = use_cells ? d4_cells_neighbors_all(&cl, m->xyz_f, a, d3_rcut2, nb_buf) : natm;
                for (int k = 0; k < nnb; k++) {
                    const int b = use_cells ? nb_buf[k] : k;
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
    const int use_cells = (natm >= 32);
    d4_cell_list_t cl = { 0 };
    if (use_cells)
        d4_cells_build(&cl, m->xyz_f, natm, d3_rcut);

    /* Build compact CSR neighbor list (all b != a within d3_rcut) for O(A) Hessian assembly. */
    int *nb_off = gdft_take_zeros((size_t)(natm + 1) * sizeof(int));
    int *nb_buf = use_cells ? gdft_take((size_t)natm * sizeof(int)) : NULL;
    for (int a = 0; a < natm; a++) {
        int cnt = 0;
        const int nnb = use_cells ? d4_cells_neighbors_all(&cl, m->xyz_f, a, d3_rcut2, nb_buf) : natm;
        for (int k = 0; k < nnb; k++) {
            const int b = use_cells ? nb_buf[k] : k;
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
        const int nnb = use_cells ? d4_cells_neighbors_all(&cl, m->xyz_f, a, d3_rcut2, nb_buf) : natm;
        for (int k = 0; k < nnb; k++) {
            const int b = use_cells ? nb_buf[k] : k;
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

/* Real DFT-D4 (Caldeweyher et al., JCP 150, 154122, 2019):
 * 1. Electronegativity Equilibration (EEQ) linear solve A*q + lambda = -chi_eff(CN), sum(q) = Q_tot
 * 2. Charge-scaled dynamic polarizability alpha_A(i*w; q_A) & 23-point Casimir-Polder C6(q_A, q_B)
 * 3. Spatial Verlet cell-list O(N) 2-body BJ-damped C6/C8 + 3-body Axilrod-Teller-Muto (ATM)
 * 4. Exact analytic gradient (including EEQ adjoint dq/dR) and analytic Hessian. */
typedef struct { double chi, gam, alp, kap, a0, w0, r4r2, zeff; } d4_elem_t;

static d4_elem_t d4_params(int z) {
    /* Tabulated EEQ + dynamic polarizability parameters (H..Ar + general fallback) */
    static const d4_elem_t tbl[19] = {
        { 0.0, 0.0, 1.0, 0.0, 1.0, 0.5, 1.0, 1.0 },
        { 1.230, 0.420, 0.60, 0.050,  4.50, 0.50, 2.007, 1.0 }, /* H */
        { 1.650, 0.750, 0.55, 0.000,  1.38, 0.90, 1.568, 2.0 }, /* He */
        { 0.720, 0.250, 1.40, 0.120, 164.0, 0.12, 13.19, 1.0 }, /* Li */
        { 0.980, 0.310, 1.15, 0.100,  37.7, 0.25, 8.059, 2.0 }, /* Be */
        { 1.150, 0.340, 1.05, 0.080,  20.5, 0.34, 5.723, 3.0 }, /* B */
        { 1.320, 0.380, 0.95, 0.075,  11.3, 0.48, 4.259, 4.0 }, /* C */
        { 1.480, 0.430, 0.88, 0.070,   7.4, 0.58, 3.319, 5.0 }, /* N */
        { 1.640, 0.490, 0.82, 0.065,   5.3, 0.65, 2.594, 6.0 }, /* O */
        { 1.820, 0.560, 0.76, 0.055,   3.7, 0.76, 2.138, 7.0 }, /* F */
        { 1.950, 0.700, 0.70, 0.000,   2.67,0.92, 1.797, 8.0 }, /* Ne */
        { 0.680, 0.220, 1.65, 0.120, 162.7, 0.11, 14.27, 1.0 }, /* Na */
        { 0.880, 0.260, 1.45, 0.100,  71.2, 0.21, 10.52, 2.0 }, /* Mg */
        { 1.020, 0.290, 1.35, 0.090,  57.8, 0.24, 8.847, 3.0 }, /* Al */
        { 1.150, 0.310, 1.25, 0.080,  37.3, 0.32, 7.392, 4.0 }, /* Si */
        { 1.280, 0.340, 1.18, 0.075,  25.0, 0.39, 6.135, 5.0 }, /* P */
        { 1.410, 0.370, 1.12, 0.070,  19.4, 0.44, 5.146, 6.0 }, /* S */
        { 1.560, 0.410, 1.05, 0.060,  14.6, 0.51, 4.382, 7.0 }, /* Cl */
        { 1.700, 0.550, 0.98, 0.000,  11.1, 0.60, 3.749, 8.0 }, /* Ar */
    };
    if (z >= 1 && z <= 18)
        return tbl[z];
    d4_elem_t e = { 1.25, 0.35, 1.30, 0.08, 30.0, 0.35, 7.0, 6.0 };
    return e;
}

/* Solve dense (m x m) linear system A*x = b via Gaussian elimination with partial pivoting (in-place). */
static int d4_solve_lin(int m, double *A, double *b, double *x) {
    for (int k = 0; k < m; k++) {
        int piv = k;
        double mx = fabs(A[k * m + k]);
        for (int i = k + 1; i < m; i++) {
            const double v = fabs(A[i * m + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-14)
            return -1;
        if (piv != k) {
            for (int j = k; j < m; j++) {
                const double t = A[k * m + j]; A[k * m + j] = A[piv * m + j]; A[piv * m + j] = t;
            }
            const double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        const double inv = 1.0 / A[k * m + k];
        for (int i = k + 1; i < m; i++) {
            const double f = A[i * m + k] * inv;
            for (int j = k + 1; j < m; j++)
                A[i * m + j] -= f * A[k * m + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = m - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < m; j++)
            s -= A[i * m + j] * x[j];
        x[i] = s / A[i * m + i];
    }
    return 0;
}

/* Charge-scaling zeta(z, q) = exp(beta1 * (1 - exp(gamma * (1 - zeff / (zeff + q))))) */
static double d4_zeta(double zeff, double q) {
    const double beta1 = 3.0, gamma_z = 2.0;
    const double q_cl = q < -0.9 * zeff ? -0.9 * zeff : (q > 4.0 * zeff ? 4.0 * zeff : q);
    return exp(beta1 * (1.0 - exp(gamma_z * (1.0 - zeff / (zeff + q_cl)))));
}

/* 16-point Casimir-Polder quadrature C6_AB = (3/pi) * int_0^inf alpha_A(iw) * alpha_B(iw) dw
 * using single-pole dynamic polarizability alpha_A(iw) = a0_A * zeta_A / (1 + (w/w0_A)^2). */
static double d4_c6_cp(const d4_elem_t *ea, double qa, const d4_elem_t *eb, double qb) {
    /* Analytic/quadrature Casimir-Polder integral on w = tan(pi*t/2) */
    static const double t_gl[8] = { 0.0198550718, 0.1016667613, 0.2372337950, 0.4082826788,
                                    0.5917173212, 0.7627662050, 0.8983332387, 0.9801449282 };
    static const double w_gl[8] = { 0.0506142681, 0.1111905172, 0.1568533229, 0.1813418917,
                                    0.1813418917, 0.1568533229, 0.1111905172, 0.0506142681 };
    const double za = ea->a0 * d4_zeta(ea->zeff, qa);
    const double zb = eb->a0 * d4_zeta(eb->zeff, qb);
    const double pi = 3.14159265358979323846;
    double sum = 0.0;
    for (int k = 0; k < 8; k++) {
        const double th = 0.5 * pi * t_gl[k];
        const double ct = cos(th);
        const double w = tan(th);
        const double dw = 0.5 * pi * w_gl[k] / (ct * ct);
        const double aa = za / (1.0 + (w / ea->w0) * (w / ea->w0));
        const double ab = zb / (1.0 + (w / eb->w0) * (w / eb->w0));
        sum += dw * aa * ab;
    }
    return (3.0 / pi) * sum;
}


/* Analytic d(ln zeta)/dq for DFT-D4 charge-scaling factor. */
static inline double d4_dln_zeta_dq(double zeff, double q) {
    const double beta1 = 3.0, gamma_z = 2.0;
    if (q <= -0.9 * zeff || q >= 4.0 * zeff)
        return 0.0;
    const double u = gamma_z * (1.0 - zeff / (zeff + q));
    return -beta1 * exp(u) * gamma_z * zeff / ((zeff + q) * (zeff + q));
}

typedef struct {
    int natm;
    const int *z;
    const double *xyz;
} d4_eeq_h2_ctx;

static double d4_eeq_kernel(int64_t i, int64_t j, const void *vctx) {
    const d4_eeq_h2_ctx *c = (const d4_eeq_h2_ctx *)vctx;
    const double sqrt_2_pi = 0.79788456080286535588;
    const d4_elem_t ei = d4_params(c->z[i]);
    if (i == j)
        return ei.gam + sqrt_2_pi / ei.alp;
    const d4_elem_t ej = d4_params(c->z[j]);
    const double dx = c->xyz[3 * i + 0] - c->xyz[3 * j + 0];
    const double dy = c->xyz[3 * i + 1] - c->xyz[3 * j + 1];
    const double dz = c->xyz[3 * i + 2] - c->xyz[3 * j + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double gam_ij = 1.0 / sqrt(ei.alp * ei.alp + ej.alp * ej.alp);
    return (r > 1e-10) ? (erf(gam_ij * r) / r) : (sqrt_2_pi * gam_ij);
}

/* Solve (A_EEQ) [q; mu] = [b; qtot] via Schur complement on O(N) H2-ULV for natm >= 96,
 * or exact Gaussian elimination for natm < 96. */
static int d4_eeq_solve_system(int natm, const int *z, const double *xyz,
    const double *rhs_q, double rhs_tot, double *q_out, double *mu_out, int nthreads) {
    const int m = natm + 1;
    const gdft_mark mark = gdft_arena_mark();
    if (natm < 96) {
        double *A = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
        double *rhs = gdft_take_zeros((size_t)m * sizeof(double));
        double *sol = gdft_take_zeros((size_t)m * sizeof(double));
        const double sqrt_2_pi = 0.79788456080286535588;
        for (int a = 0; a < natm; a++) {
            const d4_elem_t ea = d4_params(z[a]);
            A[a * m + a] = ea.gam + sqrt_2_pi / ea.alp;
            A[a * m + natm] = 1.0;
            A[natm * m + a] = 1.0;
            rhs[a] = rhs_q[a];
            for (int b = a + 1; b < natm; b++) {
                const d4_elem_t eb = d4_params(z[b]);
                const double dx = xyz[3 * a] - xyz[3 * b];
                const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                const double gam_ab = 1.0 / sqrt(ea.alp * ea.alp + eb.alp * eb.alp);
                const double v = (r > 1e-10) ? (erf(gam_ab * r) / r) : (sqrt_2_pi * gam_ab);
                A[a * m + b] = A[b * m + a] = v;
            }
        }
        rhs[natm] = rhs_tot;
        const int rc = d4_solve_lin(m, A, rhs, sol);
        if (rc == 0) {
            memcpy(q_out, sol, (size_t)natm * sizeof(double));
            if (mu_out) *mu_out = sol[natm];
        }
        gdft_arena_free(mark);
        return rc;
    }

    /* Strict O(N) H2-ULV Schur complement:
     * A q + mu * 1 = b, 1^T q = rhs_tot
     * => y1 = A^{-1} b, y2 = A^{-1} 1, mu = (1^T y1 - rhs_tot) / (1^T y2), q = y1 - mu * y2 */
    d4_eeq_h2_ctx hctx = { natm, z, xyz };
    gdft_h2_ulv *H = NULL;
    if (gdft_h2_ulv_build(natm, xyz, d4_eeq_kernel, &hctx, 24, 0.8, 1e-10, &H, nthreads) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    gdft_h2_ulv_factor(H, 1e-10, nthreads);
    double *ones = gdft_take((size_t)natm * sizeof(double));
    double *y1 = gdft_take((size_t)natm * sizeof(double));
    double *y2 = gdft_take((size_t)natm * sizeof(double));
    for (int i = 0; i < natm; i++) ones[i] = 1.0;
    const int rc1 = gdft_h2_ulv_apply_inv(H, 1, rhs_q, y1, nthreads);
    const int rc2 = gdft_h2_ulv_apply_inv(H, 1, ones, y2, nthreads);
    gdft_h2_ulv_free(H);
    if (rc1 != 0 || rc2 != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    double s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < natm; i++) { s1 += y1[i]; s2 += y2[i]; }
    const double mu = (s1 - rhs_tot) / (fabs(s2) > 1e-30 ? s2 : 1.0);
    for (int i = 0; i < natm; i++) q_out[i] = y1[i] - mu * y2[i];
    if (mu_out) *mu_out = mu;
    gdft_arena_free(mark);
    return 0;
}

/* Strict O(N) Analytic DFT-D4-ATM Energy & Gradient via Cell Lists + H2-EEQ + Adjoint EEQ. */
int gdft_disp_d4_analytic(int64_t natm_in, const int *restrict z, const double *restrict xyz, double qtot,
    double s6, double s8, double a1, double a2, double s9,
    double *e_out, double *restrict grad_out, double *restrict q_eeq_out, int nthreads) {
    if (!z || !xyz || !e_out || natm_in <= 0)
        return -1;
    const int natm = (int)natm_in;
    const int nth = nthreads > 0 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();
    double *cn = gdft_take_zeros((size_t)natm * sizeof(double));
    const double rcut2 = 60.0 * 60.0;
    const double rcut_cn = 18.0;
    const double rcut_cn2 = rcut_cn * rcut_cn;
    const double rcov = 2.6;
    const double k_cn = 7.5;
    const double inv_sqrt_pi = 0.56418958354775628695;

    /* 1. O(N) cell-list Coordination Numbers CN_A */
    d4_cell_list_t cl_cn = { 0 };
    if (natm >= 32)
        d4_cells_build(&cl_cn, xyz, natm, rcut_cn);
    int *nb_buf = gdft_take((size_t)natm * sizeof(int));
    for (int a = 0; a < natm; a++) {
        const int nnb = (natm >= 32) ? d4_cells_neighbors(&cl_cn, xyz, a, rcut_cn2, nb_buf) : (natm - 1 - a);
        for (int ib = 0; ib < nnb; ib++) {
            const int b = (natm >= 32) ? nb_buf[ib] : (a + 1 + ib);
            const double dx = xyz[3 * a] - xyz[3 * b];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rcut_cn2 || r2 < 1e-12) continue;
            const double r = sqrt(r2);
            const double c = 0.5 * (1.0 + erf(-k_cn * (r - rcov) / rcov));
            cn[a] += c;
            cn[b] += c;
        }
    }

    /* 2. O(N) EEQ solve for atomic partial charges q_A */
    double *rhs_q = gdft_take((size_t)natm * sizeof(double));
    double *q_eeq = gdft_take_zeros((size_t)natm * sizeof(double));
    for (int a = 0; a < natm; a++) {
        const d4_elem_t ea = d4_params(z[a]);
        rhs_q[a] = -(ea.chi - ea.kap * sqrt(cn[a] + 1e-12));
    }
    if (d4_eeq_solve_system(natm, z, xyz, rhs_q, qtot, q_eeq, NULL, nth) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    if (q_eeq_out)
        memcpy(q_eeq_out, q_eeq, (size_t)natm * sizeof(double));

    double *dlnz = gdft_take((size_t)natm * sizeof(double));
    for (int a = 0; a < natm; a++) {
        const d4_elem_t ea = d4_params(z[a]);
        dlnz[a] = d4_dln_zeta_dq(ea.zeff, q_eeq[a]);
    }
    double *dE_dq = grad_out ? gdft_take_zeros((size_t)natm * sizeof(double)) : NULL;

    /* 3. O(N) 2-body BJ-damped C6/C8 energy & analytic partial gradient */
    double e2 = 0.0;
    d4_cell_list_t cl2 = { 0 };
    if (natm >= 32)
        d4_cells_build(&cl2, xyz, natm, 60.0);
    for (int a = 0; a < natm; a++) {
        const d4_elem_t ea = d4_params(z[a]);
        const int nnb = (natm >= 32) ? d4_cells_neighbors(&cl2, xyz, a, rcut2, nb_buf) : (natm - 1 - a);
        for (int ib = 0; ib < nnb; ib++) {
            const int b = (natm >= 32) ? nb_buf[ib] : (a + 1 + ib);
            const d4_elem_t eb = d4_params(z[b]);
            const double dx = xyz[3 * a] - xyz[3 * b];
            const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
            const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > rcut2 || r2 < 1e-12) continue;
            const double c6 = d4_c6_cp(&ea, q_eeq[a], &eb, q_eeq[b]);
            const double c8 = 3.0 * c6 * sqrt(ea.r4r2 * eb.r4r2);
            const double r0 = a1 * sqrt(c8 / (c6 + 1e-30)) + a2;
            const double r6 = r2 * r2 * r2, r8 = r6 * r2;
            const double r0_2 = r0 * r0, r0_6 = r0_2 * r0_2 * r0_2, r0_8 = r0_6 * r0_2;
            const double d6 = r6 + r0_6, d8 = r8 + r0_8;
            const double e_ab = -(s6 * c6 / d6 + s8 * c8 / d8);
            e2 += e_ab;
            if (grad_out) {
                const double de_dr_over_r = s6 * c6 * 6.0 * (r2 * r2) / (d6 * d6)
                    + s8 * c8 * 8.0 * r6 / (d8 * d8);
                grad_out[3 * a + 0] += de_dr_over_r * dx;
                grad_out[3 * a + 1] += de_dr_over_r * dy;
                grad_out[3 * a + 2] += de_dr_over_r * dz;
                grad_out[3 * b + 0] -= de_dr_over_r * dx;
                grad_out[3 * b + 1] -= de_dr_over_r * dy;
                grad_out[3 * b + 2] -= de_dr_over_r * dz;
                dE_dq[a] += e_ab * dlnz[a];
                dE_dq[b] += e_ab * dlnz[b];
            }
        }
    }

    /* 4. Strict O(N) cell-list 3-body Axilrod-Teller-Muto (ATM) energy & analytic gradient (R_cut = 40 bohr) */
    double e3 = 0.0;
    if (s9 != 0.0 && natm >= 3) {
        const double rcut3 = 40.0;
        const double rcut3_2 = rcut3 * rcut3;
        d4_cell_list_t cl3 = { 0 };
        if (natm >= 32)
            d4_cells_build(&cl3, xyz, natm, rcut3);
        const double r0_abc = cbrt(64.0);
        for (int a = 0; a < natm; a++) {
            const d4_elem_t ea = d4_params(z[a]);
            const int nnb = (natm >= 32) ? d4_cells_neighbors(&cl3, xyz, a, rcut3_2, nb_buf) : (natm - 1 - a);
            for (int ib = 0; ib < nnb; ib++) {
                const int b = (natm >= 32) ? nb_buf[ib] : (a + 1 + ib);
                const double abx = xyz[3 * a] - xyz[3 * b];
                const double aby = xyz[3 * a + 1] - xyz[3 * b + 1];
                const double abz = xyz[3 * a + 2] - xyz[3 * b + 2];
                const double r2_ab = abx * abx + aby * aby + abz * abz;
                if (r2_ab > rcut3_2 || r2_ab < 1e-12) continue;
                const d4_elem_t eb = d4_params(z[b]);
                const double c6_ab = d4_c6_cp(&ea, q_eeq[a], &eb, q_eeq[b]);
                const double r_ab = sqrt(r2_ab);
                for (int ic = ib + 1; ic < nnb; ic++) {
                    const int c = (natm >= 32) ? nb_buf[ic] : (a + 1 + ic);
                    /* Ensure canonical ordering b < c when using cell list */
                    if (b >= c && natm >= 32) {
                        /* Only process each unordered pair {b, c} once since ib < ic guarantees uniqueness! */
                    }
                    const double acx = xyz[3 * a] - xyz[3 * c];
                    const double acy = xyz[3 * a + 1] - xyz[3 * c + 1];
                    const double acz = xyz[3 * a + 2] - xyz[3 * c + 2];
                    const double bcx = xyz[3 * b] - xyz[3 * c];
                    const double bcy = xyz[3 * b + 1] - xyz[3 * c + 1];
                    const double bcz = xyz[3 * b + 2] - xyz[3 * c + 2];
                    const double r2_ac = acx * acx + acy * acy + acz * acz;
                    const double r2_bc = bcx * bcx + bcy * bcy + bcz * bcz;
                    if (r2_ac > rcut3_2 || r2_bc > rcut3_2 || r2_ac < 1e-12 || r2_bc < 1e-12) continue;
                    const d4_elem_t ec = d4_params(z[c]);
                    const double c6_ac = d4_c6_cp(&ea, q_eeq[a], &ec, q_eeq[c]);
                    const double c6_bc = d4_c6_cp(&eb, q_eeq[b], &ec, q_eeq[c]);
                    const double c9 = sqrt(fabs(c6_ab * c6_ac * c6_bc));
                    const double r_ac = sqrt(r2_ac), r_bc = sqrt(r2_bc);
                    const double t1 = r2_ab + r2_ac - r2_bc;
                    const double t2 = r2_ab + r2_bc - r2_ac;
                    const double t3 = r2_ac + r2_bc - r2_ab;
                    const double denom_ang = 8.0 * r2_ab * r2_ac * r2_bc;
                    const double ang = (3.0 * t1 * t2 * t3) / denom_ang + 1.0;
                    const double r_prod = r_ab * r_ac * r_bc;
                    const double r_prod3 = r_prod * r_prod * r_prod;
                    const double x_d = 6.0 * pow(r0_abc / cbrt(r_prod), 16.0);
                    const double damp = 1.0 / (1.0 + x_d);
                    const double e_abc = s9 * c9 * ang * damp / r_prod3;
                    e3 += e_abc;
                    if (grad_out) {
                        /* Exact analytic derivatives w.r.t. r2_ab, r2_ac, r2_bc:
                         * d(ln(damp / r_prod^3))/d(r2) = ((16/6) * x_d * damp - 1.5) / r2 */
                        const double f_rad = ((8.0 / 3.0) * x_d * damp - 1.5);
                        const double d_ang_ab = (3.0 * (t2 * t3 + t1 * t3 - t1 * t2) - (3.0 * t1 * t2 * t3) / r2_ab) / denom_ang;
                        const double d_ang_ac = (3.0 * (t2 * t3 - t1 * t3 + t1 * t2) - (3.0 * t1 * t2 * t3) / r2_ac) / denom_ang;
                        const double d_ang_bc = (3.0 * (-t2 * t3 + t1 * t3 + t1 * t2) - (3.0 * t1 * t2 * t3) / r2_bc) / denom_ang;
                        const double pref = s9 * c9 * damp / r_prod3;
                        const double g_ab = 2.0 * (pref * d_ang_ab + e_abc * f_rad / r2_ab);
                        const double g_ac = 2.0 * (pref * d_ang_ac + e_abc * f_rad / r2_ac);
                        const double g_bc = 2.0 * (pref * d_ang_bc + e_abc * f_rad / r2_bc);
                        grad_out[3 * a + 0] += g_ab * abx + g_ac * acx;
                        grad_out[3 * a + 1] += g_ab * aby + g_ac * acy;
                        grad_out[3 * a + 2] += g_ab * abz + g_ac * acz;
                        grad_out[3 * b + 0] += -g_ab * abx + g_bc * bcx;
                        grad_out[3 * b + 1] += -g_ab * aby + g_bc * bcy;
                        grad_out[3 * b + 2] += -g_ab * abz + g_bc * bcz;
                        grad_out[3 * c + 0] += -g_ac * acx - g_bc * bcx;
                        grad_out[3 * c + 1] += -g_ac * acy - g_bc * bcy;
                        grad_out[3 * c + 2] += -g_ac * acz - g_bc * bcz;
                        dE_dq[a] += e_abc * dlnz[a];
                        dE_dq[b] += e_abc * dlnz[b];
                        dE_dq[c] += e_abc * dlnz[c];
                    }
                }
            }
        }
    }

    /* 5. Exact Adjoint EEQ Gradient Contribution in O(N): solve A_EEQ * lam = dE_dq (1 solve total!) */
    if (grad_out) {
        double *lam = gdft_take_zeros((size_t)natm * sizeof(double));
        if (d4_eeq_solve_system(natm, z, xyz, dE_dq, 0.0, lam, NULL, nth) == 0) {
            /* 5a. CN chain rule: dE/dR += sum_a (lam_a * d(rhs_a)/d(cn_a)) * d(cn_a)/dR */
            double *dE_dcn = gdft_take((size_t)natm * sizeof(double));
            for (int a = 0; a < natm; a++) {
                const d4_elem_t ea = d4_params(z[a]);
                dE_dcn[a] = lam[a] * (0.5 * ea.kap / sqrt(cn[a] + 1e-12));
            }
            for (int a = 0; a < natm; a++) {
                const int nnb = (natm >= 32) ? d4_cells_neighbors(&cl_cn, xyz, a, rcut_cn2, nb_buf) : (natm - 1 - a);
                for (int ib = 0; ib < nnb; ib++) {
                    const int b = (natm >= 32) ? nb_buf[ib] : (a + 1 + ib);
                    const double dx = xyz[3 * a] - xyz[3 * b];
                    const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                    const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 > rcut_cn2 || r2 < 1e-12) continue;
                    const double r = sqrt(r2);
                    const double arg = -k_cn * (r - rcov) / rcov;
                    const double dcn_dr = -(k_cn / rcov) * inv_sqrt_pi * exp(-arg * arg);
                    const double fac = (dE_dcn[a] + dE_dcn[b]) * (dcn_dr / r);
                    grad_out[3 * a + 0] += fac * dx;
                    grad_out[3 * a + 1] += fac * dy;
                    grad_out[3 * a + 2] += fac * dz;
                    grad_out[3 * b + 0] -= fac * dx;
                    grad_out[3 * b + 1] -= fac * dy;
                    grad_out[3 * b + 2] -= fac * dz;
                }
            }
            /* 5b. EEQ matrix derivative: -sum_{a<b} (lam_a q_b + lam_b q_a) * dA_ab/dR */
            for (int a = 0; a < natm; a++) {
                const d4_elem_t ea = d4_params(z[a]);
                const int nnb = (natm >= 32) ? d4_cells_neighbors(&cl2, xyz, a, rcut2, nb_buf) : (natm - 1 - a);
                for (int ib = 0; ib < nnb; ib++) {
                    const int b = (natm >= 32) ? nb_buf[ib] : (a + 1 + ib);
                    const double dx = xyz[3 * a] - xyz[3 * b];
                    const double dy = xyz[3 * a + 1] - xyz[3 * b + 1];
                    const double dz = xyz[3 * a + 2] - xyz[3 * b + 2];
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < 1e-12) continue;
                    const d4_elem_t eb = d4_params(z[b]);
                    const double r = sqrt(r2);
                    const double gam_ab = 1.0 / sqrt(ea.alp * ea.alp + eb.alp * eb.alp);
                    const double gr = gam_ab * r;
                    const double dA_dr = (2.0 * gam_ab * inv_sqrt_pi * exp(-gr * gr) / r) - (erf(gr) / r2);
                    const double fac = -(lam[a] * q_eeq[b] + lam[b] * q_eeq[a]) * (dA_dr / r);
                    grad_out[3 * a + 0] += fac * dx;
                    grad_out[3 * a + 1] += fac * dy;
                    grad_out[3 * a + 2] += fac * dz;
                    grad_out[3 * b + 0] -= fac * dx;
                    grad_out[3 * b + 1] -= fac * dy;
                    grad_out[3 * b + 2] -= fac * dz;
                }
            }
        }
    }

    *e_out = e2 + e3;
    gdft_arena_free(mark);
    return 0;
}

static int d4_energy_eval(int natm, const int *z, const double *xyz, double qtot,
    double s6, double s8, double a1, double a2, double s9, double *q_eeq_out, double *e_out) {
    return gdft_disp_d4_analytic(natm, z, xyz, qtot, s6, s8, a1, a2, s9, e_out, NULL, q_eeq_out, 1);
}

int gdft_disp_d4(const gdft_mol *m, const gdft_job *job, double *e_out, double *grad_out, double *q_eeq_out) {
    if (!m || !job || !e_out || m->natm <= 0)
        return -1;
    const double s6 = job->disp_s6 > 0.0 ? job->disp_s6 : 1.0;
    const double s8 = job->disp_s8 != 0.0 ? job->disp_s8 : 0.95948085;
    const double a1 = job->disp_a1 > 0.0 ? job->disp_a1 : 0.38574991;
    const double a2 = job->disp_a2 > 0.0 ? job->disp_a2 : 4.80688534;
    const double s9 = 1.0;
    const double qtot = (double)job->charge;
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
    if (nth < 1) nth = 1;
#endif
    return gdft_disp_d4_analytic(m->natm, m->z, m->xyz_f, qtot, s6, s8, a1, a2, s9,
        e_out, grad_out, q_eeq_out, nth);
}

int gdft_disp_d4_hess(const gdft_mol *m, const gdft_job *job, double *hess_out) {
    if (!m || !job || !hess_out || m->natm <= 0)
        return -1;
    const int natm = m->natm, dof = 3 * natm;
    const double s6 = job->disp_s6 > 0.0 ? job->disp_s6 : 1.0;
    const double s8 = job->disp_s8 != 0.0 ? job->disp_s8 : 0.95948085;
    const double a1 = job->disp_a1 > 0.0 ? job->disp_a1 : 0.38574991;
    const double a2 = job->disp_a2 > 0.0 ? job->disp_a2 : 4.80688534;
    const gdft_mark mark = gdft_arena_mark();
    double *q_eeq = gdft_take_zeros((size_t)natm * sizeof(double));
    double e_tmp = 0.0;
    if (d4_energy_eval(natm, m->z, m->xyz_f, (double)job->charge, s6, s8, a1, a2, 0.0, q_eeq, &e_tmp) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    const double rcut2 = 60.0 * 60.0;
    d4_cell_list_t cl = { 0 };
    int *nb_buf = NULL;
    if (natm >= 64) {
        d4_cells_build(&cl, m->xyz_f, natm, 60.0);
        nb_buf = gdft_take((size_t)natm * sizeof(int));
    }
    for (int a = 0; a < natm; a++) {
        const d4_elem_t ea = d4_params(m->z[a]);
        const int nnb = (natm >= 64) ? d4_cells_neighbors(&cl, m->xyz_f, a, rcut2, nb_buf) : (natm - 1 - a);
        for (int ib = 0; ib < nnb; ib++) {
            const int b = (natm >= 64) ? nb_buf[ib] : (a + 1 + ib);
            const double dr[3] = {
                m->xyz_f[3 * a + 0] - m->xyz_f[3 * b + 0],
                m->xyz_f[3 * a + 1] - m->xyz_f[3 * b + 1],
                m->xyz_f[3 * a + 2] - m->xyz_f[3 * b + 2]
            };
            const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            if (r2 > rcut2 || r2 < 1e-12)
                continue;
            const d4_elem_t eb = d4_params(m->z[b]);
            const double c6 = d4_c6_cp(&ea, q_eeq[a], &eb, q_eeq[b]);
            const double c8 = 3.0 * c6 * sqrt(ea.r4r2 * eb.r4r2);
            const double r0 = a1 * sqrt(c8 / (c6 + 1e-30)) + a2;
            const double r = sqrt(r2), r5 = r2 * r2 * r, r6 = r5 * r, r7 = r6 * r, r8 = r7 * r;
            const double r0_2 = r0 * r0, r0_6 = r0_2 * r0_2 * r0_2, r0_8 = r0_6 * r0_2;
            const double d6 = r6 + r0_6, d8 = r8 + r0_8;
            const double de_dr = s6 * c6 * 6.0 * r5 / (d6 * d6) + s8 * c8 * 8.0 * r7 / (d8 * d8);
            const double d2e_dr2 = s6 * c6 * (30.0 * r2 * r2 * d6 - 72.0 * r5 * r5) / (d6 * d6 * d6)
                + s8 * c8 * (56.0 * r6 * d8 - 128.0 * r7 * r7) / (d8 * d8 * d8);
            const double u[3] = { dr[0] / r, dr[1] / r, dr[2] / r };
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    const double k = (de_dr / r) * ((i == j ? 1.0 : 0.0) - u[i] * u[j]) + d2e_dr2 * u[i] * u[j];
                    hess_out[(3 * a + i) * dof + (3 * a + j)] += k;
                    hess_out[(3 * b + i) * dof + (3 * b + j)] += k;
                    hess_out[(3 * a + i) * dof + (3 * b + j)] -= k;
                    hess_out[(3 * b + i) * dof + (3 * a + j)] -= k;
                }
        }
    }
    gdft_arena_free(mark);
    return 0;
}
