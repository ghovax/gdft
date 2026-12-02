/* Periodic boundary conditions (Gamma-point and Monkhorst-Pack k-point) GTO SCF and forces. */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"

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
    /* Eigenvectors of 2n x 2n embedding come in degenerate pairs; take C = X * V^T */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n2, n2, n2, 1.0, X, n2, F2, n2, 0.0, T, n2);

    /* Each MO k of the n x n Hermitian problem appears twice in 2n; sum first 2*nocc states with weight 1 (= 2 / 2) */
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
    /* Staged NCell and CellRange extents widen the sum, NCellMax caps it; 0 keeps the default. */
    if (job->pbc_cell_range > 0.0 && (int)job->pbc_cell_range > mlim)
        mlim = (int)job->pbc_cell_range;
    if (job->pbc_ncell_dft > mlim)
        mlim = job->pbc_ncell_dft;
    if (job->pbc_ncell_min > mlim)
        mlim = job->pbc_ncell_min;
    if (job->pbc_ncell_max > 0 && job->pbc_ncell_max < mlim)
        mlim = job->pbc_ncell_max;
    {
        const int cap = n_tv == 1 ? _PBC_MLIM_CAP_1D : n_tv == 2 ? _PBC_MLIM_CAP_2D : _PBC_MLIM_CAP_3D;
        if (mlim > cap)
            mlim = cap;
    }
    double rvecs[PBC_MAXR * 3];
    int nr = 0;
    /* Lattice vectors R_m with R_0 = (0,0,0) first */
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
                    rvecs[3 * nr + c] = (double)n1 * job->tv[c] + (n_tv >= 2 ? (double)n2 * job->tv[3 + c] : 0.0) + (n_tv >= 3 ? (double)n3 * job->tv[6 + c] : 0.0);
                nr++;
            }

    /* Build supercell of nr unit cells to obtain exact libcint 1e/2e integrals across images */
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

    double *S_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *T_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *V_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    if (!S_sup || !T_sup || !V_sup) {
        free(S_sup), free(T_sup), free(V_sup);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }
    const int64_t sh[2] = { 0, msup.nbas };
    gdft_int_mat(ci->ovlp, 0, gdft_query_work(ci->ovlp, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        S_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, job->nthreads);
    gdft_int_mat(ci->kin, 0, gdft_query_work(ci->kin, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        T_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, job->nthreads);
    gdft_int_mat(ci->nuc, 0, gdft_query_work(ci->nuc, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        V_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, job->nthreads);

    /* Extract (0, m) blocks S_R, H_R */
    double *S_R = calloc((size_t)(nr * nn), sizeof(double));
    double *H_R = calloc((size_t)(nr * nn), sizeof(double));
    double *F_R = calloc((size_t)(nr * nn), sizeof(double));
    double *D_R = calloc((size_t)(nr * nn), sizeof(double));
    if (!S_R || !H_R || !F_R || !D_R) {
        free(S_sup), free(T_sup), free(V_sup), free(S_R), free(H_R), free(F_R), free(D_R);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }
    for (int m = 0; m < nr; m++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                S_R[m * nn + i * n + j] = S_sup[i * nsup + (m * n + j)];
                H_R[m * nn + i * n + j] = T_sup[i * nsup + (m * n + j)] + V_sup[i * nsup + (m * n + j)];
            }
    free(S_sup), free(T_sup), free(V_sup);

    /* Unit-cell nuclear repulsion energy: 0.5 * sum_{a in 0, b in all != (0,a)} Z_a Z_b / |R_a - R_b| */
    double enuc = 0.0;
    for (int a = 0; a < natm; a++)
        for (int m = 0; m < nr; m++)
            for (int b = 0; b < natm; b++) {
                if (m == 0 && a == b)
                    continue;
                double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                enuc += 0.5 * (double)(job->z[a] * job->z[b]) / sqrt(dx * dx + dy * dy + dz * dz);
            }

    /* Supercell ERI via DF on unit-cell/supercell for exact 2e lattice sum */
    gdft_dfit df = { 0 };
    double *schw = malloc((size_t)(msup.nbas * msup.nbas) * sizeof(double));
    if (schw)
        for (int64_t i = 0; i < (int64_t)msup.nbas * msup.nbas; i++)
            schw[i] = 1.0;
    float *dfb = schw ? gdft_dfit_init(&df, &j_sup, &msup, schw) : NULL;
    free(schw);
    int st_df = !dfb;
    double *D_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *JK_sup = calloc((size_t)(2 * nsup * nsup), sizeof(double));
    double *occ_sup = calloc((size_t)(nsup * nsup + 1), sizeof(double));
    if (st_df || !D_sup || !JK_sup || !occ_sup) {
        gdft_dfit_free(&df);
        free(D_sup), free(JK_sup), free(occ_sup), free(S_R), free(H_R), free(F_R), free(D_R);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }

    /* Monkhorst-Pack k-points along periodic axes */
    const int nk_d = job->pbc_nk > 0 ? job->pbc_nk : 1;
    const int nk1 = nk_d, nk2 = n_tv >= 2 ? nk_d : 1, nk3 = n_tv >= 3 ? nk_d : 1;
    const int nktot = nk1 * nk2 * nk3;
    double bvec[9] = { 0 };
    /* Reciprocal lattice vectors for 1D/2D/3D */
    for (int d = 0; d < n_tv; d++) {
        const double a2 = job->tv[3 * d] * job->tv[3 * d] + job->tv[3 * d + 1] * job->tv[3 * d + 1] + job->tv[3 * d + 2] * job->tv[3 * d + 2];
        for (int c = 0; c < 3; c++)
            bvec[3 * d + c] = 2.0 * M_PI * job->tv[3 * d + c] / (a2 > _PBC_A2_TOL ? a2 : 1.0);
    }

    double *sa = malloc((size_t)nn * sizeof(double)), *sb = malloc((size_t)nn * sizeof(double));
    double *fa = malloc((size_t)nn * sizeof(double)), *fb = malloc((size_t)nn * sizeof(double));
    double *da = malloc((size_t)nn * sizeof(double)), *db = malloc((size_t)nn * sizeof(double));
    double *eps = malloc((size_t)n * sizeof(double));
    memcpy(F_R, H_R, (size_t)(nr * nn) * sizeof(double));

    double e_tot = 0.0, e_prev = 0.0;
    const double hyb = job->func ? job->func->hyb_x : 1.0;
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
                            sa[i] += cs * S_R[m * nn + i];
                            sb[i] += sn * S_R[m * nn + i];
                            fa[i] += cs * F_R[m * nn + i];
                            fb[i] += sn * F_R[m * nn + i];
                        }
                    }
                    solve_herm_geigh(bl, n, sa, sb, fa, fb, eps, da, db, nocc);
                    for (int m = 0; m < nr; m++) {
                        const double ph = kv[0] * rvecs[3 * m] + kv[1] * rvecs[3 * m + 1] + kv[2] * rvecs[3 * m + 2];
                        const double cs = cos(ph) / (double)nktot, sn = sin(ph) / (double)nktot;
                        for (int64_t i = 0; i < nn; i++)
                            D_R[m * nn + i] += cs * da[i] + sn * db[i];
                    }
                }

        /* Assemble supercell density D_sup[m1, m2] ~ D_R[m2 - m1] and compute J/K */
        memset(D_sup, 0, (size_t)(nsup * nsup) * sizeof(double));
        for (int m1 = 0; m1 < nr; m1++)
            for (int m2 = 0; m2 < nr; m2++) {
                double dx = rvecs[3 * m2] - rvecs[3 * m1], dy = rvecs[3 * m2 + 1] - rvecs[3 * m1 + 1],
                       dz = rvecs[3 * m2 + 2] - rvecs[3 * m1 + 2];
                int best = -1;
                double bdist = 1e9;
                for (int m = 0; m < nr; m++) {
                    double d2 = (rvecs[3 * m] - dx) * (rvecs[3 * m] - dx) + (rvecs[3 * m + 1] - dy) * (rvecs[3 * m + 1] - dy) + (rvecs[3 * m + 2] - dz) * (rvecs[3 * m + 2] - dz);
                    if (d2 < bdist) {
                        bdist = d2;
                        best = m;
                    }
                }
                if (best >= 0 && bdist < _PBC_RMAP_TOL)
                    for (int64_t i = 0; i < n; i++)
                        for (int64_t j = 0; j < n; j++)
                            D_sup[(m1 * n + i) * nsup + (m2 * n + j)] = D_R[best * nn + i * n + j];
            }
        gdft_df_coul(bl, dfb, &df.mf, nsup, df.pack, D_sup, 1, NULL, JK_sup, job->nthreads);
        memset(JK_sup + nsup * nsup, 0, (size_t)(nsup * nsup) * sizeof(double));
        if (hyb != 0.0) {
            /* K_sup from D_sup eigendecomposition */
            double *dv = malloc((size_t)(nsup * nsup) * sizeof(double));
            double *dw = malloc((size_t)nsup * sizeof(double));
            if (dv && dw) {
                memcpy(dv, D_sup, (size_t)(nsup * nsup) * sizeof(double));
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
                    float *occf = malloc((size_t)(nsup * npos) * sizeof(float));
                    if (occf) {
                        for (int64_t i = 0; i < nsup; i++)
                            for (int k = 0; k < npos; k++)
                                occf[i * npos + k] = (float)occ_sup[i * nsup + k];
                        gdft_df_ex_f(bl, df.nfit, nsup, npos, dfb, occf, 32, job->nthreads, JK_sup + nsup * nsup);
                        free(occf);
                    }
                }
            }
            free(dv), free(dw);
        }

        double e1 = 0.0, e2 = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : e1, e2) if (nr * nn > 4096)
        for (int m = 0; m < nr; m++) {
            for (int64_t i = 0; i < n; i++) {
                const double *restrict drow = D_R + m * nn + i * n;
                const double *restrict hrow = H_R + m * nn + i * n;
                double *restrict frow = F_R + m * nn + i * n;
                const double *restrict jrow = JK_sup + i * nsup + m * n;
                const double *restrict krow = JK_sup + nsup * nsup + i * nsup + m * n;
#pragma omp simd reduction(+ : e1, e2)
                for (int64_t j = 0; j < n; j++) {
                    const double jv = jrow[j];
                    const double kv = hyb * krow[j];
                    const double d = drow[j], h = hrow[j];
                    const double fnew = h + jv - kv;
                    frow[j] = (it == 1) ? fnew : 0.5 * frow[j] + 0.5 * fnew;
                    e1 += d * h;
                    e2 += 0.5 * d * (jv - kv);
                }
            }
        }
        e_tot = e1 + e2 + enuc;
        if (it > 1 && fabs(e_tot - e_prev) < PBC_TOL)
            break;
        e_prev = e_tot;
    }

    *e_out = e_tot;
    *iters_out += it;
    free(sa), free(sb), free(fa), free(fb), free(da), free(db), free(eps);
    gdft_dfit_free(&df);
    free(D_sup), free(JK_sup), free(occ_sup), free(S_R), free(H_R), free(F_R), free(D_R);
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
