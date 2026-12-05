/* Periodic boundary conditions (Gamma-point and Monkhorst-Pack k-point) GTO SCF and forces. */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"
#ifdef _OPENMP
#include <omp.h>
#endif

enum { PBC_MAXR = 27,
    PBC_MAXIT = 60 };
static const double PBC_TOL = 1e-6;
/* Image ranges of the lattice sum: staged NCellDFT/NCellMax/NCellMin/CellRange (gdft_job) widen them, 0 keeps the defaults; NCellK rides job->pbc_nk. */
enum { _PBC_MLIM_1D = 2,
    _PBC_MLIM_LAT = 1 };
/* Image-range caps keeping (2*mlim+1)^d cells within PBC_MAXR for d = n_tv dimensions. */
enum { _PBC_MLIM_CAP_1D = 13,
    _PBC_MLIM_CAP_2D = 2,
    _PBC_MLIM_CAP_3D = 1 };
static const double _PBC_S_CUT = 1e-8;
static const double _PBC_OCC_CUT = 1e-6;
static const double _PBC_RMAP_TOL = 1e-4;
static const double _PBC_A2_TOL = 1e-12;
static const double _PBC_FD_STEP = 1e-4;

/* Exact reciprocal lattice vectors B = 2*pi*(A^{-1})^T for 1D, 2D, and 3D (orthogonal or triclinic) lattices.
 * Pads 1D/2D with orthogonal unit vectors, inverts the 3x3 lattice matrix, and zeros non-periodic rows. */
static double pbc_recip_bvec(int n_tv, const double *tv, double *bvec) {
    double a[3][3] = { { 0 } };
    for (int d = 0; d < n_tv; d++)
        for (int c = 0; c < 3; c++)
            a[d][c] = tv[3 * d + c];
    if (n_tv == 1) {
        const double l0 = sqrt(dot3(a[0], a[0]));
        double u[3] = { a[0][0] / (l0 > _PBC_A2_TOL ? l0 : 1.0),
            a[0][1] / (l0 > _PBC_A2_TOL ? l0 : 1.0),
            a[0][2] / (l0 > _PBC_A2_TOL ? l0 : 1.0) };
        double ref[3] = { fabs(u[0]) < 0.9 ? 1.0 : 0.0, fabs(u[0]) < 0.9 ? 0.0 : 1.0, 0.0 };
        cross3(u, ref, a[1]);
        const double l1 = sqrt(dot3(a[1], a[1]));
        for (int c = 0; c < 3; c++)
            a[1][c] /= (l1 > _PBC_A2_TOL ? l1 : 1.0);
        cross3(u, a[1], a[2]);
    } else if (n_tv == 2) {
        cross3(a[0], a[1], a[2]);
        const double l2 = sqrt(dot3(a[2], a[2]));
        for (int c = 0; c < 3; c++)
            a[2][c] /= (l2 > _PBC_A2_TOL ? l2 : 1.0);
    }
    double c0[3], c1[3], c2[3];
    cross3(a[1], a[2], c0);
    cross3(a[2], a[0], c1);
    cross3(a[0], a[1], c2);
    const double det = dot3(a[0], c0);
    const double inv = fabs(det) > _PBC_A2_TOL ? (2.0 * M_PI / det) : 0.0;
    memset(bvec, 0, 9 * sizeof(double));
    for (int c = 0; c < 3; c++) {
        if (n_tv >= 1)
            bvec[0 + c] = inv * c0[c];
        if (n_tv >= 2)
            bvec[3 + c] = inv * c1[c];
        if (n_tv >= 3)
            bvec[6 + c] = inv * c2[c];
    }
    return fabs(det);
}

/* 3D Ewald summation for periodic point charges q[natm] and Madelung constant xi (for HF exchange G=0). */
static void pbc_ewald_3d(int natm, const double *q, const double *xyz, const double *tv, const double *bvec,
    double vol, double *e_ewald_out, double *xi_out) {
    if (vol <= _PBC_A2_TOL) {
        if (e_ewald_out)
            *e_ewald_out = 0.0;
        if (xi_out)
            *xi_out = 0.0;
        return;
    }
    const double eta = sqrt(M_PI) / cbrt(vol);
    const double rcut = 6.0 / eta;
    const double gcut = 12.0 * eta;
    const double a0 = sqrt(dot3(tv, tv)), a1 = sqrt(dot3(tv + 3, tv + 3)), a2 = sqrt(dot3(tv + 6, tv + 6));
    const double b0 = sqrt(dot3(bvec, bvec)), b1 = sqrt(dot3(bvec + 3, bvec + 3)), b2 = sqrt(dot3(bvec + 6, bvec + 6));
    int nr1 = (int)ceil(rcut / (a0 > _PBC_A2_TOL ? a0 : 1.0)) + 1;
    int nr2 = (int)ceil(rcut / (a1 > _PBC_A2_TOL ? a1 : 1.0)) + 1;
    int nr3 = (int)ceil(rcut / (a2 > _PBC_A2_TOL ? a2 : 1.0)) + 1;
    int ng1 = (int)ceil(gcut / (b0 > _PBC_A2_TOL ? b0 : 1.0)) + 1;
    int ng2 = (int)ceil(gcut / (b1 > _PBC_A2_TOL ? b1 : 1.0)) + 1;
    int ng3 = (int)ceil(gcut / (b2 > _PBC_A2_TOL ? b2 : 1.0)) + 1;
    if (nr1 > 8)
        nr1 = 8;
    if (nr2 > 8)
        nr2 = 8;
    if (nr3 > 8)
        nr3 = 8;
    if (ng1 > 8)
        ng1 = 8;
    if (ng2 > 8)
        ng2 = 8;
    if (ng3 > 8)
        ng3 = 8;

    double e_real = 0.0, xi_real = 0.0;
    for (int n1 = -nr1; n1 <= nr1; n1++)
        for (int n2 = -nr2; n2 <= nr2; n2++)
            for (int n3 = -nr3; n3 <= nr3; n3++) {
                const double rx = (double)n1 * tv[0] + (double)n2 * tv[3] + (double)n3 * tv[6];
                const double ry = (double)n1 * tv[1] + (double)n2 * tv[4] + (double)n3 * tv[7];
                const double rz = (double)n1 * tv[2] + (double)n2 * tv[5] + (double)n3 * tv[8];
                const int zero_r = (n1 == 0 && n2 == 0 && n3 == 0);
                if (!zero_r) {
                    const double r = sqrt(rx * rx + ry * ry + rz * rz);
                    if (r < rcut)
                        xi_real += erfc(eta * r) / r;
                }
                if (e_ewald_out && q) {
                    for (int i = 0; i < natm; i++)
                        for (int j = 0; j < natm; j++) {
                            if (zero_r && i == j)
                                continue;
                            const double dx = xyz[3 * i + 0] - xyz[3 * j + 0] + rx;
                            const double dy = xyz[3 * i + 1] - xyz[3 * j + 1] + ry;
                            const double dz = xyz[3 * i + 2] - xyz[3 * j + 2] + rz;
                            const double r = sqrt(dx * dx + dy * dy + dz * dz);
                            if (r > _PBC_A2_TOL && r < rcut)
                                e_real += 0.5 * q[i] * q[j] * erfc(eta * r) / r;
                        }
                }
            }

    double e_rec = 0.0, xi_rec = 0.0;
    const double inv4e2 = 1.0 / (4.0 * eta * eta);
    const double gcut2 = gcut * gcut;
    for (int m1 = -ng1; m1 <= ng1; m1++)
        for (int m2 = -ng2; m2 <= ng2; m2++)
            for (int m3 = -ng3; m3 <= ng3; m3++) {
                if (m1 == 0 && m2 == 0 && m3 == 0)
                    continue;
                const double gx = (double)m1 * bvec[0] + (double)m2 * bvec[3] + (double)m3 * bvec[6];
                const double gy = (double)m1 * bvec[1] + (double)m2 * bvec[4] + (double)m3 * bvec[7];
                const double gz = (double)m1 * bvec[2] + (double)m2 * bvec[5] + (double)m3 * bvec[8];
                const double g2 = gx * gx + gy * gy + gz * gz;
                if (g2 > gcut2 || g2 < _PBC_A2_TOL)
                    continue;
                const double fac = (4.0 * M_PI / vol) * exp(-g2 * inv4e2) / g2;
                xi_rec += fac;
                if (e_ewald_out && q) {
                    double sr = 0.0, si = 0.0;
                    for (int i = 0; i < natm; i++) {
                        const double gr = gx * xyz[3 * i + 0] + gy * xyz[3 * i + 1] + gz * xyz[3 * i + 2];
                        sr += q[i] * cos(gr);
                        si += q[i] * sin(gr);
                    }
                    e_rec += 0.5 * fac * (sr * sr + si * si);
                }
            }

    if (e_ewald_out) {
        double qsum = 0.0, q2sum = 0.0;
        if (q) {
            for (int i = 0; i < natm; i++) {
                qsum += q[i];
                q2sum += q[i] * q[i];
            }
        }
        const double e_self = -(eta / sqrt(M_PI)) * q2sum;
        const double e_bg = -(M_PI / (2.0 * vol * eta * eta)) * qsum * qsum;
        *e_ewald_out = e_real + e_rec + e_self + e_bg;
    }
    if (xi_out)
        *xi_out = -(xi_real + xi_rec - 2.0 * eta / sqrt(M_PI) - M_PI / (vol * eta * eta));
}

/* Solve n x n Hermitian generalized eigenproblem (A + i B) C = (SA + i SB) C eps via 2n x 2n real symmetric embedding. */
static int solve_herm_geigh(const gdft_blas *bl, int64_t n, const double *sa, const double *sb,
    const double *fa, const double *fb, double *eps_out, double *da_out, double *db_out,
    int nocc) {
    const int64_t n2 = 2 * n;
    double *S2 = calloc((size_t)(n2 * n2), sizeof(double));
    double *F2 = calloc((size_t)(n2 * n2), sizeof(double));
    double *w = calloc((size_t)n2, sizeof(double));
    double *X = calloc((size_t)(n2 * n2), sizeof(double));
    double *T = calloc((size_t)(n2 * n2), sizeof(double));
    if (!S2 || !F2 || !w || !X || !T) {
        free(S2), free(F2), free(w), free(X), free(T);
        return -1;
    }

    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            S2[i * n2 + j] = sa[i * n + j];
            S2[(i + n) * n2 + (j + n)] = sa[i * n + j];
            S2[i * n2 + (j + n)] = -sb[i * n + j];
            S2[(i + n) * n2 + j] = sb[i * n + j];
            F2[i * n2 + j] = fa[i * n + j];
            F2[(i + n) * n2 + (j + n)] = fa[i * n + j];
            F2[i * n2 + (j + n)] = -fb[i * n + j];
            F2[(i + n) * n2 + j] = fb[i * n + j];
        }
    }
    if (gdft_eigh(bl, n2, S2, w)) {
        free(S2), free(F2), free(w), free(X), free(T);
        return -1;
    }
    for (int64_t k = 0; k < n2; k++) {
        const double s = w[k] > _PBC_S_CUT ? 1.0 / sqrt(w[k]) : 0.0;
        for (int64_t i = 0; i < n2; i++)
            X[i * n2 + k] = S2[k * n2 + i] * s;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n2, n2, n2, 1.0, F2, n2, X, n2, 0.0, T, n2);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n2, n2, n2, 1.0, X, n2, T, n2, 0.0, F2, n2);
    if (gdft_eigh(bl, n2, F2, w)) {
        free(S2), free(F2), free(w), free(X), free(T);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, n2, 1.0, X, n2, F2, n2, 0.0, T, n2);

    for (int64_t k = 0; k < n; k++)
        eps_out[k] = w[2 * k];
    memset(da_out, 0, (size_t)(n * n) * sizeof(double));
    memset(db_out, 0, (size_t)(n * n) * sizeof(double));
    const int64_t n2occ = 2 * nocc;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            double re = 0.0, im = 0.0;
            for (int64_t k = 0; k < n2occ && k < n2; k++) {
                const double ur = T[i * n2 + k], ui = T[(i + n) * n2 + k];
                const double vr = T[j * n2 + k], vi = T[(j + n) * n2 + k];
                re += ur * vr + ui * vi;
                im += ui * vr - ur * vi;
            }
            da_out[i * n + j] = re;
            db_out[i * n + j] = im;
        }
    }
    free(S2), free(F2), free(w), free(X), free(T);
    return 0;
}

static int pbc_energy_eval(const gdft_job *job, const double *xyz_uc, double *e_out, int *iters_out) {
    const int natm = job->natm, n_tv = job->n_tv;
    if (natm <= 0 || n_tv < 1 || n_tv > 3)
        return -1;
    int mlim = n_tv == 1 ? _PBC_MLIM_1D : _PBC_MLIM_LAT;
    if (job->pbc_cell_range > 0.0 && (int)job->pbc_cell_range > mlim)
        mlim = (int)job->pbc_cell_range;
    if (job->pbc_ncell_dft > mlim)
        mlim = job->pbc_ncell_dft;
    if (job->pbc_ncell_min > mlim)
        mlim = job->pbc_ncell_min;
    if (job->pbc_ncell_max > 0 && job->pbc_ncell_max < mlim)
        mlim = job->pbc_ncell_max;
    {
        const int cap = n_tv == 1 ? _PBC_MLIM_CAP_1D : n_tv == 2 ? _PBC_MLIM_CAP_2D
                                                                 : _PBC_MLIM_CAP_3D;
        if (mlim > cap)
            mlim = cap;
    }
    double rvecs[PBC_MAXR * 3];
    int nr = 0;
    rvecs[0] = rvecs[1] = rvecs[2] = 0.0;
    nr = 1;
    for (int n1 = -mlim; n1 <= mlim; n1++)
        for (int n2 = (n_tv >= 2 ? -mlim : 0); n2 <= (n_tv >= 2 ? mlim : 0); n2++)
            for (int n3 = (n_tv >= 3 ? -mlim : 0); n3 <= (n_tv >= 3 ? mlim : 0); n3++) {
                if (!n1 && !n2 && !n3)
                    continue;
                if (nr >= PBC_MAXR)
                    break;
                for (int c = 0; c < 3; c++)
                    rvecs[3 * nr + c] = (double)n1 * job->tv[c]
                        + (n_tv >= 2 ? (double)n2 * job->tv[3 + c] : 0.0)
                        + (n_tv >= 3 ? (double)n3 * job->tv[6 + c] : 0.0);
                nr++;
            }

    /* Precompute lattice difference table rdiff[m1 * nr + m2] = index m with R_m == R_{m2} - R_{m1}, else -1. */
    int rdiff[PBC_MAXR * PBC_MAXR];
    for (int m1 = 0; m1 < nr; m1++)
        for (int m2 = 0; m2 < nr; m2++) {
            const double dx = rvecs[3 * m2] - rvecs[3 * m1];
            const double dy = rvecs[3 * m2 + 1] - rvecs[3 * m1 + 1];
            const double dz = rvecs[3 * m2 + 2] - rvecs[3 * m1 + 2];
            int best = -1;
            double bdist = 1e9;
            for (int m = 0; m < nr; m++) {
                const double d2 = (rvecs[3 * m] - dx) * (rvecs[3 * m] - dx)
                    + (rvecs[3 * m + 1] - dy) * (rvecs[3 * m + 1] - dy)
                    + (rvecs[3 * m + 2] - dz) * (rvecs[3 * m + 2] - dz);
                if (d2 < bdist) {
                    bdist = d2;
                    best = m;
                }
            }
            rdiff[m1 * nr + m2] = (best >= 0 && bdist < _PBC_RMAP_TOL) ? best : -1;
        }

    /* Build supercell of nr unit cells for exact libcint 1e/2e integrals across images. */
    const int n_sup = nr * natm;
    int *z_sup = malloc((size_t)n_sup * sizeof(int));
    double *xyz_sup = malloc((size_t)(3 * n_sup) * sizeof(double));
    if (!z_sup || !xyz_sup) {
        free(z_sup), free(xyz_sup);
        return -1;
    }
    for (int m = 0; m < nr; m++)
        for (int a = 0; a < natm; a++) {
            z_sup[m * natm + a] = job->z[a];
            for (int c = 0; c < 3; c++)
                xyz_sup[3 * (m * natm + a) + c] = xyz_uc[3 * a + c] + rvecs[3 * m + c];
        }

    gdft_job j_sup = *job;
    j_sup.natm = n_sup;
    j_sup.z = z_sup;
    j_sup.xyz = xyz_sup;
    j_sup.charge = job->charge * nr;
    j_sup.smult = 1;
    j_sup.unres = 0;
    j_sup.rohf = 0;
    gdft_mol msup = { 0 };
    if (gdft_mol_init(&msup, &j_sup)) {
        free(z_sup), free(xyz_sup);
        return -1;
    }
    const int64_t nsup = msup.nao, n = nsup / nr, nn = n * n;
    const int nocc = msup.nel[0] / nr;
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    const gdft_func fs = job->func ? *job->func : (gdft_func) { .hyb_x = 1.0 };
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    /* Unit-cell Becke quadrature grid for periodic DFT XC (when fs.is_dft). */
    gdft_mol m_uc = { 0 };
    gdft_grid uc_grid = { 0 };
    double *d_sup_f = NULL, *vxc_sup_f = NULL;
    double *vxc_R = NULL;
    if (fs.is_dft) {
        gdft_job j_uc = *job;
        j_uc.xyz = xyz_uc;
        j_uc.smult = 1;
        j_uc.unres = 0;
        j_uc.rohf = 0;
        if (gdft_mol_init(&m_uc, &j_uc)) {
            gdft_grid_free(&uc_grid);
            gdft_mol_free(&m_uc);
            gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
            return -1;
        }
        gdft_grid_init(&uc_grid, &m_uc, fs.level > 0, nth);
        d_sup_f = malloc((size_t)(nsup * nsup) * sizeof(double));
        vxc_sup_f = malloc((size_t)(nsup * nsup) * sizeof(double));
        vxc_R = malloc((size_t)(nr * nn) * sizeof(double));
        if (!d_sup_f || !vxc_sup_f || !vxc_R) {
            free(d_sup_f), free(vxc_sup_f), free(vxc_R);
            gdft_grid_free(&uc_grid);
            gdft_mol_free(&m_uc);
            gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
            return -1;
        }
    }

    double *S_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *T_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *V_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    if (!S_sup || !T_sup || !V_sup) {
        free(S_sup), free(T_sup), free(V_sup);
        free(d_sup_f), free(vxc_sup_f), free(vxc_R);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }
    const int64_t sh[2] = { 0, msup.nbas };
    gdft_int_mat(ci->ovlp, 0, gdft_query_work(ci->ovlp, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        S_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
    gdft_int_mat(ci->kin, 0, gdft_query_work(ci->kin, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        T_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
    gdft_int_mat(ci->nuc, 0, gdft_query_work(ci->nuc, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        V_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);

    /* Extract (0, m) blocks S_R, H_R (float32 storage for lattice matrices). */
    double *S_R = calloc((size_t)(nr * nn), sizeof(double));
    double *H_R = calloc((size_t)(nr * nn), sizeof(double));
    double *F_R = calloc((size_t)(nr * nn), sizeof(double));
    double *D_R = calloc((size_t)(nr * nn), sizeof(double));
    if (!S_R || !H_R || !F_R || !D_R) {
        free(S_sup), free(T_sup), free(V_sup), free(S_R), free(H_R), free(F_R), free(D_R);
        free(d_sup_f), free(vxc_sup_f), free(vxc_R);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }
    for (int m = 0; m < nr; m++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                S_R[m * nn + i * n + j] = (double)S_sup[i * nsup + (m * n + j)];
                H_R[m * nn + i * n + j] = (double)(T_sup[i * nsup + (m * n + j)] + V_sup[i * nsup + (m * n + j)]);
            }
    free(S_sup), free(T_sup), free(V_sup);

    /* Exact reciprocal lattice B = 2*pi*(A^-1)^T and 3D Ewald/Madelung constants. */
    double bvec[9] = { 0 };
    const double vol = pbc_recip_bvec(n_tv, job->tv, bvec);
    double xi_madelung = 0.0;
    if (n_tv == 3)
        pbc_ewald_3d(natm, NULL, xyz_uc, job->tv, bvec, vol, NULL, &xi_madelung);

    /* Unit-cell nuclear repulsion consistent with the nr-cell supercell V_sup & J_sup monopole cancellation. */
    double enuc = 0.0;
    for (int a = 0; a < natm; a++)
        for (int m = 0; m < nr; m++)
            for (int b = 0; b < natm; b++) {
                if (m == 0 && a == b)
                    continue;
                const double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                const double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                const double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                enuc += 0.5 * (double)(job->z[a] * job->z[b]) / sqrt(dx * dx + dy * dy + dz * dz);
            }

    /* Supercell ERI via DF for 2e lattice sum. */
    gdft_dfit df = { 0 };
    double *schw = malloc((size_t)(msup.nbas * msup.nbas) * sizeof(double));
    if (schw)
        for (int64_t i = 0; i < (int64_t)msup.nbas * msup.nbas; i++)
            schw[i] = 1.0;
    double *dfb = schw ? gdft_dfit_init(&df, &j_sup, &msup, schw) : NULL;
    free(schw);
    int st_df = !dfb;
    double *D_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *JK_sup = calloc((size_t)(2 * nsup * nsup), sizeof(double));
    double *occ_sup = calloc((size_t)(nsup * nsup + 1), sizeof(double));
    if (st_df || !D_sup || !JK_sup || !occ_sup) {
        gdft_dfit_free(&df);
        free(D_sup), free(JK_sup), free(occ_sup), free(S_R), free(H_R), free(F_R), free(D_R);
        free(d_sup_f), free(vxc_sup_f), free(vxc_R);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }

    /* Monkhorst-Pack k-points along periodic axes using exact B = 2*pi*(A^-1)^T. */
    const int nk_d = job->pbc_nk > 0 ? job->pbc_nk : (2 * mlim + 1);
    const int nk1 = nk_d, nk2 = n_tv >= 2 ? nk_d : 1, nk3 = n_tv >= 3 ? nk_d : 1;
    const int nktot = nk1 * nk2 * nk3;

    double *sa = malloc((size_t)nn * sizeof(double)), *sb = malloc((size_t)nn * sizeof(double));
    double *fa = malloc((size_t)nn * sizeof(double)), *fb = malloc((size_t)nn * sizeof(double));
    double *da = malloc((size_t)nn * sizeof(double)), *db = malloc((size_t)nn * sizeof(double));
    double *eps = malloc((size_t)n * sizeof(double));
    memcpy(F_R, H_R, (size_t)(nr * nn) * sizeof(double));

    double e_tot = 0.0, e_prev = 0.0;
    const double hyb = fs.hyb_x;
    int it = 0;
    for (it = 1; it <= PBC_MAXIT; it++) {
        memset(D_R, 0, (size_t)(nr * nn) * sizeof(double));
        for (int k1 = 0; k1 < nk1; k1++)
            for (int k2 = 0; k2 < nk2; k2++)
                for (int k3 = 0; k3 < nk3; k3++) {
                    const double f1 = ((double)k1 + 0.5) / (double)nk1 - 0.5;
                    const double f2 = n_tv >= 2 ? ((double)k2 + 0.5) / (double)nk2 - 0.5 : 0.0;
                    const double f3 = n_tv >= 3 ? ((double)k3 + 0.5) / (double)nk3 - 0.5 : 0.0;
                    double kv[3];
                    for (int c = 0; c < 3; c++)
                        kv[c] = f1 * bvec[c] + f2 * bvec[3 + c] + f3 * bvec[6 + c];
                    memset(sa, 0, (size_t)nn * sizeof(double));
                    memset(sb, 0, (size_t)nn * sizeof(double));
                    memset(fa, 0, (size_t)nn * sizeof(double));
                    memset(fb, 0, (size_t)nn * sizeof(double));
                    for (int m = 0; m < nr; m++) {
                        const double ph = kv[0] * rvecs[3 * m] + kv[1] * rvecs[3 * m + 1] + kv[2] * rvecs[3 * m + 2];
                        const double cs = cos(ph), sn = sin(ph);
                        for (int64_t i = 0; i < nn; i++) {
                            sa[i] += cs * (double)S_R[m * nn + i];
                            sb[i] += sn * (double)S_R[m * nn + i];
                            fa[i] += cs * (double)F_R[m * nn + i];
                            fb[i] += sn * (double)F_R[m * nn + i];
                        }
                    }
                    solve_herm_geigh(bl, n, sa, sb, fa, fb, eps, da, db, nocc);
                    for (int m = 0; m < nr; m++) {
                        const double ph = kv[0] * rvecs[3 * m] + kv[1] * rvecs[3 * m + 1] + kv[2] * rvecs[3 * m + 2];
                        const double cs = cos(ph) / (double)nktot, sn = sin(ph) / (double)nktot;
                        for (int64_t i = 0; i < nn; i++)
                            D_R[m * nn + i] += (double)(cs * da[i] + sn * db[i]);
                    }
                }

        /* Assemble supercell density D_sup[m1, m2] = D_R[R_{m2} - R_{m1}] and compute J, K, and periodic XC. */
        memset(D_sup, 0, (size_t)(nsup * nsup) * sizeof(double));
        for (int m1 = 0; m1 < nr; m1++)
            for (int m2 = 0; m2 < nr; m2++) {
                const int best = rdiff[m1 * nr + m2];
                if (best >= 0)
                    for (int64_t i = 0; i < n; i++)
                        for (int64_t j = 0; j < n; j++)
                            D_sup[(m1 * n + i) * nsup + (m2 * n + j)] = (double)D_R[best * nn + i * n + j];
            }
        gdft_df_coul(bl, dfb, &df.mf, nsup, df.pack, D_sup, 1, NULL, JK_sup, nth);
        memset(JK_sup + nsup * nsup, 0, (size_t)(nsup * nsup) * sizeof(double));
        if (hyb != 0.0 && !df.pack) {
            double *dv = calloc((size_t)(nsup * nsup), sizeof(double));
            double *dw = malloc((size_t)nsup * sizeof(double));
            if (dv && dw) {
                if (nk_d == 1) {
                    /* Gamma-point BvK cell = 1 unit cell: avoid spurious periodic-image exchange aliasing. */
                    for (int m1 = 0; m1 < nr; m1++)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                dv[(m1 * n + i) * nsup + (m1 * n + j)] = (double)D_R[i * n + j];
                } else {
                    memcpy(dv, D_sup, (size_t)(nsup * nsup) * sizeof(double));
                }
                gdft_eigh(bl, nsup, dv, dw);
                int npos = 0;
                for (int64_t k = 0; k < nsup; k++)
                    if (dw[k] > _PBC_OCC_CUT) {
                        const double wt = sqrt(0.5 * dw[k]);
                        for (int64_t i = 0; i < nsup; i++)
                            occ_sup[i * nsup + npos] = wt * dv[k * nsup + i];
                        npos++;
                    }
                if (npos > 0) {
                    double *occf = malloc((size_t)(nsup * npos) * sizeof(double));
                    if (occf) {
                        for (int64_t i = 0; i < nsup; i++)
                            for (int k = 0; k < npos; k++)
                                occf[i * npos + k] = (double)occ_sup[i * nsup + k];
                        gdft_df_ex_f(bl, df.nfit, nsup, npos, dfb, occf, 32, nth, JK_sup + nsup * nsup);
                        free(occf);
                    }
                }
            }
            free(dv), free(dw);
        }

        /* Periodic DFT XC on unit-cell Becke grid with supercell AOs, folded into V_xc(R_m). */
        double exc_val = 0.0;
        if (fs.is_dft) {
            for (int64_t k = 0; k < nsup * nsup; k++)
                d_sup_f[k] = (double)D_sup[k];
            memset(vxc_sup_f, 0, (size_t)(nsup * nsup) * sizeof(double));
            double tot_xc[2] = { 0.0, 0.0 };
            gdft_xc_vpot(&msup.xc_basis, &uc_grid.xc_grid, &fs.xc, bl, 1, fs.level, d_sup_f, NULL, NULL, nth, vxc_sup_f, tot_xc);
            exc_val = (double)tot_xc[0];
            memset(vxc_R, 0, (size_t)(nr * nn) * sizeof(double));
            for (int m1 = 0; m1 < nr; m1++)
                for (int m2 = 0; m2 < nr; m2++) {
                    const int best = rdiff[m1 * nr + m2];
                    if (best >= 0)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                vxc_R[best * nn + i * n + j] += (double)vxc_sup_f[(m1 * n + i) * nsup + (m2 * n + j)];
                }
        }

        double e1 = 0.0, e2 = 0.0;
        const int nth_e = (nth > 1 && nr * nn > 4096) ? nth : 1;
        const gdft_mark emark = gdft_arena_mark();
        double *e_t = gdft_take((size_t)(nth_e * 8) * sizeof(double));
        if (e_t)
            memset(e_t, 0, (size_t)(nth_e * 8) * sizeof(double));
#pragma omp parallel num_threads(nth_e) if (nth_e > 1)
        {
            double le1 = 0.0, le2 = 0.0;
#pragma omp for schedule(static)
            for (int m = 0; m < nr; m++) {
                for (int64_t i = 0; i < n; i++) {
                    const double *restrict drow = D_R + m * nn + i * n;
                    const double *restrict hrow = H_R + m * nn + i * n;
                    double *restrict frow = F_R + m * nn + i * n;
                    const double *restrict jrow = JK_sup + i * nsup + m * n;
                    const double *restrict krow = JK_sup + nsup * nsup + i * nsup + m * n;
                    const double *restrict vrow = vxc_R ? vxc_R + m * nn + i * n : NULL;
#pragma omp simd reduction(+ : le1, le2)
                    for (int64_t j = 0; j < n; j++) {
                        const double jv = jrow[j];
                        const double kv = hyb * krow[j];
                        const double vv = vrow ? vrow[j] : 0.0;
                        const double d = (double)drow[j], h = (double)hrow[j];
                        const double fnew = h + jv - kv + vv;
                        frow[j] = (double)((it == 1) ? fnew : 0.5 * (double)frow[j] + 0.5 * fnew);
                        le1 += d * h;
                        le2 += 0.5 * d * (jv - kv);
                    }
                }
            }
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            if (e_t) {
                e_t[tid * 8] = le1;
                e_t[tid * 8 + 1] = le2;
            }
        }
        if (e_t) {
            for (int t = 0; t < nth_e; t++) {
                e1 += e_t[t * 8];
                e2 += e_t[t * 8 + 1];
            }
        }
        gdft_arena_free(emark);
        /* Long-range 3D Ewald electrostatic correction for ionic/charged cells (vanishes for neutral atoms). */
        double e_lr = 0.0;
        if (n_tv == 3 && natm > 1) {
            double *q_at = calloc((size_t)natm, sizeof(double));
            if (q_at) {
                /* Mulliken net charges q_a = Z_a - sum_{mu in a, R, nu} D_R[mu,nu] S_R[mu,nu]. */
                for (int a = 0; a < natm; a++)
                    q_at[a] = (double)job->z[a];
                for (int sh_i = 0; sh_i < msup.nbas / nr; sh_i++) {
                    const int a = msup.sh_atm[sh_i];
                    if (a >= 0 && a < natm) {
                        for (int64_t i = msup.ao_offs[sh_i]; i < msup.ao_offs[sh_i + 1]; i++)
                            for (int m = 0; m < nr; m++)
                                for (int64_t j = 0; j < n; j++)
                                    q_at[a] -= (double)D_R[m * nn + i * n + j] * (double)S_R[m * nn + i * n + j];
                    }
                }
                double e_ew = 0.0, e_sup_q = 0.0;
                pbc_ewald_3d(natm, q_at, xyz_uc, job->tv, bvec, vol, &e_ew, NULL);
                for (int a = 0; a < natm; a++)
                    for (int m = 0; m < nr; m++)
                        for (int b = 0; b < natm; b++) {
                            if (m == 0 && a == b)
                                continue;
                            const double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                            const double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                            const double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                            e_sup_q += 0.5 * q_at[a] * q_at[b] / sqrt(dx * dx + dy * dy + dz * dz);
                        }
                e_lr = e_ew - e_sup_q;
                free(q_at);
            }
        }
        (void)xi_madelung;
        e_tot = e1 + e2 + exc_val + enuc + e_lr;
        if (it > 1 && fabs(e_tot - e_prev) < PBC_TOL)
            break;
        e_prev = e_tot;
    }

    *e_out = e_tot;
    *iters_out += it;
    free(sa), free(sb), free(fa), free(fb), free(da), free(db), free(eps);
    gdft_dfit_free(&df);
    free(D_sup), free(JK_sup), free(occ_sup), free(S_R), free(H_R), free(F_R), free(D_R);
    free(d_sup_f), free(vxc_sup_f), free(vxc_R);
    gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
    gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
    return 0;
}

int gdft_pbc_run(const gdft_job *job, gdft_work work, gdft_res *res) {
    if (!job || job->n_tv < 1)
        return -1;
    int iters = 0;
    double e0 = 0.0;
    if (pbc_energy_eval(job, job->xyz, &e0, &iters))
        return -1;
    res->energy = e0;
    res->iters = iters;
    res->converged = 1;
    if (work == GDFT_FORCE && res->grad) {
        const int dof = 3 * job->natm;
        double *x = malloc((size_t)dof * sizeof(double));
        if (!x)
            return -1;
        memcpy(x, job->xyz, (size_t)dof * sizeof(double));
        const double h = _PBC_FD_STEP;
        double gmax = 0.0;
        for (int q = 0; q < dof; q++) {
            const double x0 = x[q];
            double ep = 0.0, em = 0.0;
            x[q] = x0 + h;
            pbc_energy_eval(job, x, &ep, &iters);
            x[q] = x0 - h;
            pbc_energy_eval(job, x, &em, &iters);
            x[q] = x0;
            res->grad[q] = (ep - em) / (2.0 * h);
            if (fabs(res->grad[q]) > gmax)
                gmax = fabs(res->grad[q]);
        }
        res->grad_max = gmax;
        res->iters = iters;
        free(x);
    }
    return 0;
}
