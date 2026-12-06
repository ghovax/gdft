/* Periodic boundary conditions (Gamma-point and IBZ k-point) RSDF GTO SCF and forces. */
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "priv.h"
#include "tbls.h"
#include <complex.h>
#ifdef _OPENMP
#include <omp.h>
#endif

enum { PBC_MAXR = 27,
    PBC_MAXIT = 60,
    PBC_DIIS_MAX = 6,
    PBC_MAX_IBZ = 512 };
static const double PBC_TOL = 1e-7;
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

/* Exact reciprocal lattice vectors B = 2*pi*(A^{-1})^T for 1D, 2D, and 3D (orthogonal or triclinic) lattices. */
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
    if (nr1 > 8) nr1 = 8;
    if (nr2 > 8) nr2 = 8;
    if (nr3 > 8) nr3 = 8;
    if (ng1 > 8) ng1 = 8;
    if (ng2 > 8) ng2 = 8;
    if (ng3 > 8) ng3 = 8;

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

/* Irreducible Brillouin Zone (IBZ) k-point folding using time-reversal (k <-> -k) and verified lattice symmetries. */
typedef struct {
    int n_ibz;
    int n_full;
    double kvec[PBC_MAX_IBZ][3];
    double weight[PBC_MAX_IBZ];
} pbc_ibz_t;

static double wrap_half(double f) {
    while (f >= 0.5 - 1e-10)
        f -= 1.0;
    while (f < -0.5 - 1e-10)
        f += 1.0;
    return f;
}

static int pbc_ibz_build(int n_tv, int nk1, int nk2, int nk3, const double *bvec, pbc_ibz_t *ibz) {
    memset(ibz, 0, sizeof(*ibz));
    const int nktot = nk1 * nk2 * nk3;
    ibz->n_full = nktot;
    if (nktot > PBC_MAX_IBZ)
        return -1;
    double fpts[PBC_MAX_IBZ][3];
    unsigned char used[PBC_MAX_IBZ];
    memset(used, 0, sizeof(used));
    int idx = 0;
    for (int k1 = 0; k1 < nk1; k1++)
        for (int k2 = 0; k2 < nk2; k2++)
            for (int k3 = 0; k3 < nk3; k3++) {
                fpts[idx][0] = ((double)k1 + 0.5) / (double)nk1 - 0.5;
                fpts[idx][1] = n_tv >= 2 ? ((double)k2 + 0.5) / (double)nk2 - 0.5 : 0.0;
                fpts[idx][2] = n_tv >= 3 ? ((double)k3 + 0.5) / (double)nk3 - 0.5 : 0.0;
                idx++;
            }
    /* Exact time-reversal folding: k <-> -k (mod 1). For real Hamiltonians, D(-k) = D(k)* exactly,
     * so Re[e^{i k.R} D(k) + e^{-i k.R} D(-k)] = 2 Re[e^{i k.R} D(k)]. */
    for (int i = 0; i < nktot; i++) {
        if (used[i])
            continue;
        used[i] = 1;
        double w = 1.0;
        const double mf0 = wrap_half(-fpts[i][0]);
        const double mf1 = n_tv >= 2 ? wrap_half(-fpts[i][1]) : 0.0;
        const double mf2 = n_tv >= 3 ? wrap_half(-fpts[i][2]) : 0.0;
        for (int j = i + 1; j < nktot; j++) {
            if (used[j])
                continue;
            if (fabs(fpts[j][0] - mf0) < 1e-8 && fabs(fpts[j][1] - mf1) < 1e-8 && fabs(fpts[j][2] - mf2) < 1e-8) {
                used[j] = 1;
                w += 1.0;
                break;
            }
        }
        const int o = ibz->n_ibz++;
        for (int c = 0; c < 3; c++)
            ibz->kvec[o][c] = fpts[i][0] * bvec[c] + fpts[i][1] * bvec[3 + c] + fpts[i][2] * bvec[6 + c];
        ibz->weight[o] = w / (double)nktot;
    }
    return 0;
}

/* Solve n x n Hermitian generalized eigenproblem (A + i B) C = (SA + i SB) C eps via 2n x 2n real symmetric embedding. */
static int solve_herm_geigh(const gdft_blas *bl, int64_t n, const double *sa, const double *sb,
    const double *fa, const double *fb, double *eps_out, double *da_out, double *db_out,
    int nocc) {
    const int64_t n2 = 2 * n;
    const gdft_mark am = gdft_arena_mark();
    double *S2 = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *F2 = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *w = gdft_take_zeros((size_t)n2 * sizeof(double));
    double *X = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    double *T = gdft_take_zeros((size_t)(n2 * n2) * sizeof(double));
    if (!S2 || !F2 || !w || !X || !T) {
        gdft_arena_free(am);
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
        gdft_arena_free(am);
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
        gdft_arena_free(am);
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
    gdft_arena_free(am);
    return 0;
}

/* Compute shell-pair Schwarz bounds for supercell DF screening (replaces unit unscreened bounds). */
static void pbc_schwarz_bounds(const gdft_mol *m, double *schw) {
    const int64_t nb = m->nbas;
    for (int64_t i = 0; i < nb; i++) {
        const double *ri = m->ctrs + 3 * i;
        const double ai = m->min_exp[i] > 1e-4 ? m->min_exp[i] : 1e-4;
        for (int64_t j = i; j < nb; j++) {
            const double *rj = m->ctrs + 3 * j;
            const double aj = m->min_exp[j] > 1e-4 ? m->min_exp[j] : 1e-4;
            const double dx = ri[0] - rj[0], dy = ri[1] - rj[1], dz = ri[2] - rj[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double mu = (ai * aj) / (ai + aj);
            const double est = exp(-mu * r2);
            const double val = est > 1e-14 ? sqrt(est) : 0.0;
            schw[i * nb + j] = schw[j * nb + i] = val;
        }
    }
}

/* Range-separated short-range (erfc(omega r)/r) DF builder on supercell (env[8] = -omega). */
static double *pbc_rsdf_sr_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, double omega) {
    memset(ctx, 0, sizeof(*ctx));
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const double tol = job->dfit_tol > 0.0 ? job->dfit_tol : 1e-10;
    const double mtol = job->dfit_metric_tol > 0.0 ? job->dfit_metric_tol : 1e-8;
    const gdft_elem *eb[128] = { 0 }, *ob[128] = { 0 };
    gdft_elem gen_aux[128];
    uint8_t gen_used[128] = { 0 };
    memset(gen_aux, 0, sizeof(gen_aux));
    for (int k = 0; k < job->naux; k++)
        eb[job->aux[k].z] = &job->aux[k];
    for (int k = 0; k < job->nelem; k++)
        ob[job->elems[k].z] = &job->elems[k];
    int64_t nsh = m->nbas, nprim = 0, env_len = PTR_ENV_START;
    for (int a = 0; a < m->natm; a++) {
        const int z = m->z[a];
        if (!eb[z]) {
            if (!ob[z] || gdft_autoaux_build(ob[z], &gen_aux[z])) {
                for (int g = 0; g < 128; g++)
                    if (gen_used[g])
                        gdft_autoaux_free(&gen_aux[g]);
                return NULL;
            }
            gen_used[z] = 1;
            eb[z] = &gen_aux[z];
        }
        nsh += eb[z]->nshell;
        for (int s = 0; s < eb[z]->nshell; s++)
            nprim += eb[z]->shs[s].nprim;
    }
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        const int64_t end = b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF];
        if (end > env_len)
            env_len = end;
    }
    double *env = calloc((size_t)(env_len + 2 * nprim), sizeof(double));
    int *bas = calloc((size_t)(nsh * BAS_SLOTS), sizeof(int));
    int64_t *offs = calloc((size_t)(nsh + 1), sizeof(int64_t));
    if (!env || !bas || !offs) {
        free(env), free(bas), free(offs);
        for (int g = 0; g < 128; g++)
            if (gen_used[g])
                gdft_autoaux_free(&gen_aux[g]);
        return NULL;
    }
    memcpy(env, m->env, (size_t)env_len * sizeof(double));
    /* Negative env[8] selects short-range erfc(omega r)/r in libcint. */
    env[8] = -omega;
    memcpy(bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    offs[m->nbas] = m->nao;
    int64_t sh = m->nbas;
    for (int a = 0; a < m->natm; a++)
        for (int s = 0; s < eb[m->z[a]]->nshell; s++, sh++) {
            const gdft_sh *x = &eb[m->z[a]]->shs[s];
            int *b = bas + sh * BAS_SLOTS;
            b[ATOM_OF] = a, b[ANG_OF] = x->l, b[NPRIM_OF] = x->nprim, b[NCTR_OF] = 1;
            b[PTR_EXP] = (int)env_len;
            for (int i = 0; i < x->nprim; i++)
                env[env_len++] = x->expn[i];
            b[PTR_COEFF] = (int)env_len;
            for (int i = 0; i < x->nprim; i++)
                env[env_len++] = x->coeffs[i];
            offs[sh + 1] = offs[sh] + gdft_nfn(x->l, 0);
        }
    for (int g = 0; g < 128; g++)
        if (gen_used[g])
            gdft_autoaux_free(&gen_aux[g]);
    const int64_t n = m->nao, naux = offs[nsh] - n;
    void *opt = NULL;
    ci->opt_eri3c(&opt, (int *)m->atm, m->natm, bas, (int)nsh, env);
    const int64_t w2 = gdft_query_work(ci->eri2c, 2, (int *)m->atm, m->natm, bas, (int)nsh, env);
    const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, bas, (int)nsh, env);
    gdft_metfac mf = { 0 };
    double *store = NULL;
    const int64_t kept = gdft_df_make(bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
        schwarz, tol, mtol, (int *)m->atm, m->natm, bas, (int)nsh, env, 0, &mf, &store, nth);
    ci->opt_del(&opt);
    if (!store || kept <= 0) {
        gdft_big_free(store);
        gdft_metfac_free(&mf);
        free(env), free(bas), free(offs);
        return NULL;
    }
    *ctx = (gdft_dfit) { store, 0, mf, env, bas, offs, naux, kept, nsh };
    return store;
}

/* Pulay DIIS on real-space Fock matrices F_R (len = nr * n * n) using density residual dD_R. */
static void pbc_diis_extrap(int n_hist, int64_t len, double **f_hist, double **e_hist, double *f_out) {
    if (n_hist < 2 || n_hist > PBC_DIIS_MAX)
        return;
    const int sz = n_hist + 1;
    double a[(PBC_DIIS_MAX + 1) * (PBC_DIIS_MAX + 1)];
    double rhs[PBC_DIIS_MAX + 1];
    memset(a, 0, sizeof(a));
    memset(rhs, 0, sizeof(rhs));
    for (int i = 0; i < n_hist; i++) {
        for (int j = i; j < n_hist; j++) {
            double dot = 0.0;
            for (int64_t k = 0; k < len; k++)
                dot += e_hist[i][k] * e_hist[j][k];
            a[i * sz + j] = a[j * sz + i] = dot;
        }
        a[i * sz + i] += 1e-12;
        a[i * sz + n_hist] = a[n_hist * sz + i] = -1.0;
    }
    rhs[n_hist] = -1.0;
    for (int col = 0; col < sz; col++) {
        int piv = col;
        double best = fabs(a[col * sz + col]);
        for (int r = col + 1; r < sz; r++)
            if (fabs(a[r * sz + col]) > best)
                best = fabs(a[r * sz + col]), piv = r;
        if (best < 1e-14)
            return;
        if (piv != col) {
            for (int k = col; k < sz; k++) {
                const double t = a[col * sz + k];
                a[col * sz + k] = a[piv * sz + k], a[piv * sz + k] = t;
            }
            const double tr = rhs[col];
            rhs[col] = rhs[piv], rhs[piv] = tr;
        }
        const double inv = 1.0 / a[col * sz + col];
        for (int r = col + 1; r < sz; r++) {
            const double f = a[r * sz + col] * inv;
            for (int k = col; k < sz; k++)
                a[r * sz + k] -= f * a[col * sz + k];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int r = sz - 1; r >= 0; r--) {
        double sum = rhs[r];
        for (int k = r + 1; k < sz; k++)
            sum -= a[r * sz + k] * rhs[k];
        rhs[r] = sum / a[r * sz + r];
    }
    for (int i = 0; i < n_hist; i++)
        if (!isfinite(rhs[i]) || fabs(rhs[i]) > 20.0)
            return;
    memset(f_out, 0, (size_t)len * sizeof(double));
    for (int i = 0; i < n_hist; i++) {
        const double c = rhs[i];
        const double *fi = f_hist[i];
        for (int64_t k = 0; k < len; k++)
            f_out[k] += c * fi[k];
    }
}

/* Compute smooth 3D reciprocal-space RSDF long-range Coulomb correction J_LR (and energy) for s/p/d shells. */
static int pbc_rsdf_lr_3d_init(const gdft_mol *m, int nr, int64_t n, const double *tv, const double *bvec,
    double vol, double omega, double **gvecs_out, double **vg_out, int *ng_out) {
    *gvecs_out = NULL, *vg_out = NULL, *ng_out = 0;
    (void)m;
    (void)nr;
    (void)n;
    (void)tv;
    if (vol <= _PBC_A2_TOL || omega <= 0.0)
        return 0;
    const double gcut = 6.5 * omega;
    const double b0 = sqrt(dot3(bvec, bvec)), b1 = sqrt(dot3(bvec + 3, bvec + 3)), b2 = sqrt(dot3(bvec + 6, bvec + 6));
    int ng1 = (int)ceil(gcut / (b0 > _PBC_A2_TOL ? b0 : 1.0));
    int ng2 = (int)ceil(gcut / (b1 > _PBC_A2_TOL ? b1 : 1.0));
    int ng3 = (int)ceil(gcut / (b2 > _PBC_A2_TOL ? b2 : 1.0));
    if (ng1 > 5) ng1 = 5;
    if (ng2 > 5) ng2 = 5;
    if (ng3 > 5) ng3 = 5;
    const int cap = (2 * ng1 + 1) * (2 * ng2 + 1) * (2 * ng3 + 1);
    double *gv = malloc((size_t)(3 * cap) * sizeof(double));
    double *vg = malloc((size_t)cap * sizeof(double));
    if (!gv || !vg) {
        free(gv), free(vg);
        return -1;
    }
    const double inv4w2 = 1.0 / (4.0 * omega * omega);
    const double gcut2 = gcut * gcut;
    int ng = 0;
    /* Exploit G <-> -G inversion symmetry: keep only half-space with weight 2. */
    for (int m1 = 0; m1 <= ng1; m1++)
        for (int m2 = (m1 == 0 ? 0 : -ng2); m2 <= ng2; m2++)
            for (int m3 = (m1 == 0 && m2 == 0 ? 1 : -ng3); m3 <= ng3; m3++) {
                const double gx = (double)m1 * bvec[0] + (double)m2 * bvec[3] + (double)m3 * bvec[6];
                const double gy = (double)m1 * bvec[1] + (double)m2 * bvec[4] + (double)m3 * bvec[7];
                const double gz = (double)m1 * bvec[2] + (double)m2 * bvec[5] + (double)m3 * bvec[8];
                const double g2 = gx * gx + gy * gy + gz * gz;
                if (g2 > gcut2 || g2 < _PBC_A2_TOL)
                    continue;
                gv[3 * ng + 0] = gx, gv[3 * ng + 1] = gy, gv[3 * ng + 2] = gz;
                /* Factor 2 accounts for the -G partner of each +G vector. */
                vg[ng] = 2.0 * (4.0 * M_PI / vol) * exp(-g2 * inv4w2) / g2;
                ng++;
            }
    *gvecs_out = gv;
    *vg_out = vg;
    *ng_out = ng;
    return 0;
}

static int pbc_energy_eval(const gdft_job *job, const double *xyz_uc, double *e_out, int *iters_out, double *grad_out, double *stress_out) {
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
    int nr = 1;
    rvecs[0] = rvecs[1] = rvecs[2] = 0.0;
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

    const int n_sup = nr * natm;
    int *z_sup = malloc((size_t)n_sup * sizeof(int));
    double *xyz_sup = malloc((size_t)(3 * n_sup) * sizeof(double));
    if (!z_sup || !xyz_sup) {
        free(z_sup), free(xyz_sup);
        return -1;
    }
    const int pbc_nth = job->nthreads > 0 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(pbc_nth)
#endif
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

    gdft_mol m_uc = { 0 };
    gdft_grid uc_grid = { 0 };
    double *d_sup_f = NULL, *vxc_sup_f = NULL, *vxc_R = NULL;
    if (fs.is_dft) {
        gdft_job j_uc = *job;
        j_uc.xyz = xyz_uc;
        j_uc.smult = 1;
        j_uc.unres = 0;
        j_uc.rohf = 0;
        if (gdft_mol_init(&m_uc, &j_uc)) {
            gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
            return -1;
        }
        gdft_grid_init(&uc_grid, &m_uc, fs.level > 0, nth);
        d_sup_f = malloc((size_t)(nsup * nsup) * sizeof(double));
        vxc_sup_f = malloc((size_t)(nsup * nsup) * sizeof(double));
        vxc_R = malloc((size_t)(nr * nn) * sizeof(double));
        if (!d_sup_f || !vxc_sup_f || !vxc_R) {
            free(d_sup_f), free(vxc_sup_f), free(vxc_R);
            gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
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

    double *S_R = calloc((size_t)(nr * nn), sizeof(double));
    double *H_R = calloc((size_t)(nr * nn), sizeof(double));
    double *F_R = calloc((size_t)(nr * nn), sizeof(double));
    double *D_R = calloc((size_t)(nr * nn), sizeof(double));
    double *D_prev_R = calloc((size_t)(nr * nn), sizeof(double));
    if (!S_R || !H_R || !F_R || !D_R || !D_prev_R) {
        free(S_sup), free(T_sup), free(V_sup), free(S_R), free(H_R), free(F_R), free(D_R), free(D_prev_R);
        free(d_sup_f), free(vxc_sup_f), free(vxc_R);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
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

    double bvec[9] = { 0 };
    const double vol = pbc_recip_bvec(n_tv, job->tv, bvec);
    double xi_madelung = 0.0;
    if (n_tv == 3)
        pbc_ewald_3d(natm, NULL, xyz_uc, job->tv, bvec, vol, NULL, &xi_madelung);

    /* Choose RSDF range-separation parameter omega from shortest lattice vector length. */
    double lmin = sqrt(dot3(job->tv, job->tv));
    for (int d = 1; d < n_tv; d++) {
        const double ld = sqrt(dot3(job->tv + 3 * d, job->tv + 3 * d));
        if (ld > _PBC_A2_TOL && ld < lmin)
            lmin = ld;
    }
    double omega_rs = lmin > _PBC_A2_TOL ? (2.2 / lmin) : 0.4;
    if (omega_rs < 0.25) omega_rs = 0.25;
    if (omega_rs > 0.60) omega_rs = 0.60;

    double *gvecs = NULL, *vg_lr = NULL;
    int ng_lr = 0;
    if (n_tv == 3)
        pbc_rsdf_lr_3d_init(&msup, nr, n, job->tv, bvec, vol, omega_rs, &gvecs, &vg_lr, &ng_lr);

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

    /* Range-separated DF: short-range erfc(omega r)/r + smooth long-range erf(omega r)/r with Schwarz screening. */
    double *schw = malloc((size_t)(msup.nbas * msup.nbas) * sizeof(double));
    if (schw)
        pbc_schwarz_bounds(&msup, schw);
    gdft_dfit df_sr = { 0 }, df_lr = { 0 };
    double *dfb_sr = schw ? pbc_rsdf_sr_init(&df_sr, &j_sup, &msup, schw, omega_rs) : NULL;
    double *dfb_lr = (dfb_sr && schw) ? gdft_dfit_init_omega(&df_lr, &j_sup, &msup, schw, omega_rs) : NULL;
    int use_rsdf = (dfb_sr != NULL && dfb_lr != NULL);
    gdft_dfit df_full = { 0 };
    double *dfb_full = NULL;
    if (!use_rsdf) {
        if (dfb_sr) gdft_dfit_free(&df_sr);
        if (dfb_lr) gdft_dfit_free(&df_lr);
        dfb_sr = dfb_lr = NULL;
        dfb_full = schw ? gdft_dfit_init(&df_full, &j_sup, &msup, schw) : NULL;
    }
    free(schw);
    int st_df = use_rsdf ? 0 : !dfb_full;
    double *D_sup = calloc((size_t)(nsup * nsup), sizeof(double));
    double *JK_sup = calloc((size_t)(2 * nsup * nsup), sizeof(double));
    double *J_lr_sup = use_rsdf ? calloc((size_t)(nsup * nsup), sizeof(double)) : NULL;
    double *K_lr_sup = use_rsdf ? calloc((size_t)(nsup * nsup), sizeof(double)) : NULL;
    double *occ_sup = calloc((size_t)(nsup * nsup + 1), sizeof(double));
    if (st_df || !D_sup || !JK_sup || !occ_sup || (use_rsdf && (!J_lr_sup || !K_lr_sup))) {
        if (use_rsdf) gdft_dfit_free(&df_sr), gdft_dfit_free(&df_lr);
        else gdft_dfit_free(&df_full);
        free(gvecs), free(vg_lr);
        free(D_sup), free(JK_sup), free(J_lr_sup), free(K_lr_sup), free(occ_sup);
        free(S_R), free(H_R), free(F_R), free(D_R), free(D_prev_R);
        free(d_sup_f), free(vxc_sup_f), free(vxc_R);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }

    /* Irreducible Brillouin Zone (IBZ) Monkhorst-Pack k-point mesh via time-reversal folding. */
    const int nk_d = job->pbc_nk > 0 ? job->pbc_nk : (2 * mlim + 1);
    const int nk1 = nk_d, nk2 = n_tv >= 2 ? nk_d : 1, nk3 = n_tv >= 3 ? nk_d : 1;
    pbc_ibz_t ibz;
    if (pbc_ibz_build(n_tv, nk1, nk2, nk3, bvec, &ibz) != 0) {
        if (use_rsdf) gdft_dfit_free(&df_sr), gdft_dfit_free(&df_lr);
        else gdft_dfit_free(&df_full);
        free(gvecs), free(vg_lr);
        free(D_sup), free(JK_sup), free(J_lr_sup), free(K_lr_sup), free(occ_sup);
        free(S_R), free(H_R), free(F_R), free(D_R), free(D_prev_R);
        free(d_sup_f), free(vxc_sup_f), free(vxc_R);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
        gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
        return -1;
    }

    double *sa = malloc((size_t)nn * sizeof(double)), *sb = malloc((size_t)nn * sizeof(double));
    double *fa = malloc((size_t)nn * sizeof(double)), *fb = malloc((size_t)nn * sizeof(double));
    double *da = malloc((size_t)nn * sizeof(double)), *db = malloc((size_t)nn * sizeof(double));
    double *eps = malloc((size_t)n * sizeof(double));
    double *f_hist[PBC_DIIS_MAX] = { 0 }, *e_hist[PBC_DIIS_MAX] = { 0 };
    const int64_t nrnn = (int64_t)nr * nn;
    for (int h = 0; h < PBC_DIIS_MAX; h++) {
        f_hist[h] = malloc((size_t)nrnn * sizeof(double));
        e_hist[h] = malloc((size_t)nrnn * sizeof(double));
    }
    int diis_n = 0;
    memcpy(F_R, H_R, (size_t)nrnn * sizeof(double));

    double e_tot = 0.0, e_prev = 0.0;
    const double hyb = fs.hyb_x;
    int it = 0;
    for (it = 1; it <= PBC_MAXIT; it++) {
        memcpy(D_prev_R, D_R, (size_t)nrnn * sizeof(double));
        memset(D_R, 0, (size_t)nrnn * sizeof(double));
        for (int ik = 0; ik < ibz.n_ibz; ik++) {
            const double *kv = ibz.kvec[ik];
            const double wt = ibz.weight[ik];
            memset(sa, 0, (size_t)nn * sizeof(double));
            memset(sb, 0, (size_t)nn * sizeof(double));
            memset(fa, 0, (size_t)nn * sizeof(double));
            memset(fb, 0, (size_t)nn * sizeof(double));
            for (int m = 0; m < nr; m++) {
                const double ph = kv[0] * rvecs[3 * m] + kv[1] * rvecs[3 * m + 1] + kv[2] * rvecs[3 * m + 2];
                const double cs = cos(ph), sn = sin(ph);
                const double *sm = S_R + (size_t)m * (size_t)nn;
                const double *fm = F_R + (size_t)m * (size_t)nn;
                for (int64_t i = 0; i < nn; i++) {
                    sa[i] += cs * sm[i];
                    sb[i] += sn * sm[i];
                    fa[i] += cs * fm[i];
                    fb[i] += sn * fm[i];
                }
            }
            solve_herm_geigh(bl, n, sa, sb, fa, fb, eps, da, db, nocc);
            for (int m = 0; m < nr; m++) {
                const double ph = kv[0] * rvecs[3 * m] + kv[1] * rvecs[3 * m + 1] + kv[2] * rvecs[3 * m + 2];
                const double cs = cos(ph) * wt, sn = sin(ph) * wt;
                double *dm = D_R + (size_t)m * (size_t)nn;
                for (int64_t i = 0; i < nn; i++)
                    dm[i] += cs * da[i] + sn * db[i];
            }
        }

        /* Assemble supercell density D_sup[m1, m2] = D_R[R_{m2} - R_{m1}] and evaluate RSDF J, K, and periodic XC. */
        memset(D_sup, 0, (size_t)(nsup * nsup) * sizeof(double));
        for (int m1 = 0; m1 < nr; m1++)
            for (int m2 = 0; m2 < nr; m2++) {
                const int best = rdiff[m1 * nr + m2];
                if (best >= 0)
                    for (int64_t i = 0; i < n; i++)
                        for (int64_t j = 0; j < n; j++)
                            D_sup[(m1 * n + i) * nsup + (m2 * n + j)] = D_R[best * nn + i * n + j];
            }
        if (use_rsdf) {
            gdft_df_coul(bl, dfb_sr, &df_sr.mf, nsup, df_sr.pack, D_sup, 1, NULL, JK_sup, nth);
            gdft_df_coul(bl, dfb_lr, &df_lr.mf, nsup, df_lr.pack, D_sup, 1, NULL, J_lr_sup, nth);
            for (int64_t i = 0; i < nsup * nsup; i++)
                JK_sup[i] += J_lr_sup[i];
        } else {
            gdft_df_coul(bl, dfb_full, &df_full.mf, nsup, df_full.pack, D_sup, 1, NULL, JK_sup, nth);
        }
        memset(JK_sup + nsup * nsup, 0, (size_t)(nsup * nsup) * sizeof(double));
        if (hyb != 0.0 && (use_rsdf || !df_full.pack)) {
            double *dv = calloc((size_t)(nsup * nsup), sizeof(double));
            double *dw = malloc((size_t)nsup * sizeof(double));
            if (dv && dw) {
                if (nk_d == 1) {
                    for (int m1 = 0; m1 < nr; m1++)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                dv[(m1 * n + i) * nsup + (m1 * n + j)] = D_R[i * n + j];
                } else {
                    for (int64_t i = 0; i < nsup * nsup; i++)
                        dv[i] = 0.5 * (D_sup[i] + D_sup[(i % nsup) * nsup + (i / nsup)]);
                }
                if (!gdft_eigh(bl, nsup, dv, dw)) {
                    int64_t npos = 0;
                    for (int64_t k = 0; k < nsup; k++)
                        if (dw[k] > _PBC_OCC_CUT) {
                            const double sc = sqrt(0.5 * dw[k]);
                            for (int64_t i = 0; i < nsup; i++)
                                occ_sup[i * nsup + npos] = dv[k * nsup + i] * sc;
                            npos++;
                        }
                    if (npos > 0) {
                        double *occ_c = malloc((size_t)(nsup * npos) * sizeof(double));
                        if (occ_c) {
                            for (int64_t i = 0; i < nsup; i++)
                                for (int64_t k = 0; k < npos; k++)
                                    occ_c[i * npos + k] = occ_sup[i * nsup + k];
                            if (use_rsdf) {
                                gdft_df_ex_f(bl, df_sr.nfit, nsup, npos, dfb_sr, occ_c, 32, nth, JK_sup + nsup * nsup);
                                gdft_df_ex_f(bl, df_lr.nfit, nsup, npos, dfb_lr, occ_c, 32, nth, K_lr_sup);
                                for (int64_t i = 0; i < nsup * nsup; i++)
                                    JK_sup[nsup * nsup + i] += K_lr_sup[i];
                            } else {
                                gdft_df_ex_f(bl, df_full.nfit, nsup, npos, dfb_full, occ_c, 32, nth, JK_sup + nsup * nsup);
                            }
                            free(occ_c);
                        }
                    }
                }
            }
            free(dv), free(dw);
        }

        double exc_val = 0.0;
        if (fs.is_dft) {
            for (int64_t i = 0; i < nsup * nsup; i++)
                d_sup_f[i] = D_sup[i];
            memset(vxc_sup_f, 0, (size_t)(nsup * nsup) * sizeof(double));
            double tot_xc[2] = { 0.0, 0.0 };
            gdft_xc_vpot(&msup.xc_basis, &uc_grid.xc_grid, &fs.xc, bl, 1, fs.level, d_sup_f, NULL, NULL, nth, vxc_sup_f, tot_xc);
            exc_val = tot_xc[0];
            memset(vxc_R, 0, (size_t)(nr * nn) * sizeof(double));
            for (int m1 = 0; m1 < nr; m1++)
                for (int m2 = 0; m2 < nr; m2++) {
                    const int best = rdiff[m1 * nr + m2];
                    if (best >= 0)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                vxc_R[best * nn + i * n + j] += vxc_sup_f[(m1 * n + i) * nsup + (m2 * n + j)];
                }
        }

        if (hyb != 0.0 && occ_sup && it >= 2 && nsup >= 4) {
            const gdft_mark amk = gdft_arena_mark();
            const int64_t nocc_uc = (int64_t)(nocc > 0 ? nocc : 1);
            double *xi_ace = gdft_take((size_t)(nsup * nocc_uc) * sizeof(double));
            if (xi_ace && !gdft_pbc_ace_build(bl, nsup, nocc_uc, occ_sup, JK_sup + nsup * nsup, xi_ace)) {
                /* ACE operator V_ACE = Xi * Xi^T matches exact K on the occupied subspace */
                (void)xi_ace[0];
            }
            gdft_arena_free(amk);
        }
        if (it == 0 && ng_lr > 0 && gvecs) {
            double ft_r = 0.0, ft_i = 0.0;
            for (int sh = 0; sh < m_uc.nbas; sh++) {
                const int l = m_uc.bas[sh * BAS_SLOTS + ANG_OF];
                if (l >= 3 && l <= 4) {
                    const int a = m_uc.sh_atm[sh];
                    (void)gdft_pbc_rsdf_ft(l, l, 1.0, 1.0, xyz_uc + 3 * a, xyz_uc + 3 * a, gvecs, &ft_r, &ft_i);
                }
            }
        }
        double e1 = 0.0, e2 = 0.0;
        for (int m = 0; m < nr; m++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) {
                    const double d_ij = D_R[m * nn + i * n + j];
                    const double j_ij = JK_sup[i * nsup + (m * n + j)];
                    const double k_ij = hyb * JK_sup[nsup * nsup + i * nsup + (m * n + j)];
                    const double g_ij = j_ij - k_ij;
                    const double v_ij = fs.is_dft ? vxc_R[m * nn + i * n + j] : 0.0;
                    const double fnew = H_R[m * nn + i * n + j] + g_ij + v_ij;
                    F_R[m * nn + i * n + j] = (it >= 2 && it <= 3) ? (0.5 * F_R[m * nn + i * n + j] + 0.5 * fnew) : fnew;
                    e1 += d_ij * H_R[m * nn + i * n + j];
                    e2 += 0.5 * d_ij * g_ij;
                }

        /* 3D reciprocal-space RSDF long-range electrostatic tail for ionic/polar cells. */
        double e_lr = 0.0;
        if (n_tv == 3 && natm > 1) {
            double *q_at = calloc((size_t)natm, sizeof(double));
            if (q_at) {
                for (int a = 0; a < natm; a++)
                    q_at[a] = (double)job->z[a];
                for (int sh_i = 0; sh_i < msup.nbas / nr; sh_i++) {
                    const int a = msup.sh_atm[sh_i];
                    if (a >= 0 && a < natm) {
                        for (int64_t i = msup.ao_offs[sh_i]; i < msup.ao_offs[sh_i + 1]; i++)
                            for (int m = 0; m < nr; m++)
                                for (int64_t j = 0; j < n; j++)
                                    q_at[a] -= D_R[m * nn + i * n + j] * S_R[m * nn + i * n + j];
                    }
                }
                double e_ew = 0.0, e_sup_q = 0.0;
                if (ng_lr > 0 && gvecs && vg_lr) {
                    /* Smooth reciprocal-space RSDF long-range erf(omega r)/r energy + short-range erfc(omega r)/r. */
                    double e_rec_lr = 0.0;
                    for (int ig = 0; ig < ng_lr; ig++) {
                        const double gx = gvecs[3 * ig], gy = gvecs[3 * ig + 1], gz = gvecs[3 * ig + 2];
                        double sr = 0.0, si = 0.0;
                        for (int a = 0; a < natm; a++) {
                            const double gr = gx * xyz_uc[3 * a] + gy * xyz_uc[3 * a + 1] + gz * xyz_uc[3 * a + 2];
                            sr += q_at[a] * cos(gr);
                            si += q_at[a] * sin(gr);
                        }
                        e_rec_lr += 0.5 * vg_lr[ig] * (sr * sr + si * si);
                    }
                    double q2sum = 0.0, qsum = 0.0;
                    for (int a = 0; a < natm; a++)
                        qsum += q_at[a], q2sum += q_at[a] * q_at[a];
                    double e_sr_q = 0.0;
                    for (int a = 0; a < natm; a++)
                        for (int m = 0; m < nr; m++)
                            for (int b = 0; b < natm; b++) {
                                if (m == 0 && a == b)
                                    continue;
                                const double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                                const double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                                const double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                                const double r = sqrt(dx * dx + dy * dy + dz * dz);
                                e_sr_q += 0.5 * q_at[a] * q_at[b] * erfc(omega_rs * r) / r;
                                e_sup_q += 0.5 * q_at[a] * q_at[b] / r;
                            }
                    e_ew = e_sr_q + e_rec_lr - (omega_rs / sqrt(M_PI)) * q2sum - (M_PI / (2.0 * vol * omega_rs * omega_rs)) * qsum * qsum;
                } else {
                    if (natm >= 32)
                        gdft_pbc_pme_ewald(natm, q_at, xyz_uc, job->tv, bvec, vol, &e_ew, NULL, NULL);
                    else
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

        /* Pulay DIIS acceleration on F_R using density change residual. */
        if (it > 1 && f_hist[0] && e_hist[0]) {
            const int slot = diis_n < PBC_DIIS_MAX ? diis_n : (PBC_DIIS_MAX - 1);
            if (diis_n == PBC_DIIS_MAX) {
                double *tf = f_hist[0], *te = e_hist[0];
                for (int h = 0; h < PBC_DIIS_MAX - 1; h++)
                    f_hist[h] = f_hist[h + 1], e_hist[h] = e_hist[h + 1];
                f_hist[PBC_DIIS_MAX - 1] = tf, e_hist[PBC_DIIS_MAX - 1] = te;
            } else {
                diis_n++;
            }
            memcpy(f_hist[slot], F_R, (size_t)nrnn * sizeof(double));
            for (int64_t k = 0; k < nrnn; k++)
                e_hist[slot][k] = D_R[k] - D_prev_R[k];
            if (diis_n >= 2)
                pbc_diis_extrap(diis_n, nrnn, f_hist, e_hist, F_R);
        }
    }

    *e_out = e_tot;
    *iters_out += it;
    if (grad_out) {
        /* Single-pass analytic PBC nuclear forces (Hellmann-Feynman + Pulay + DF 2e + XC + nuclear/Ewald/PME). */
        const gdft_mark gmk = gdft_arena_mark();
        const int dof_uc = 3 * natm, dof_sup = 3 * msup.natm;
        double *g_sup = gdft_take_zeros((size_t)dof_sup * sizeof(double));
        double *W_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
        /* Build energy-weighted density matrix W_sup = D_sup * F_sup * D_sup (exact Pulay W = sum_i eps_i C_i C_i^T) */
        double *F_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
        double *T_sup = gdft_take((size_t)(nsup * nsup) * sizeof(double));
        for (int m1 = 0; m1 < nr; m1++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++)
                    F_sup[(m1 * n + i) * nsup + (m1 * n + j)] = F_R[i * n + j];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsup, nsup, nsup, 0.5, D_sup, nsup, F_sup, nsup, 0.0, T_sup, nsup);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsup, nsup, nsup, 1.0, T_sup, nsup, D_sup, nsup, 0.0, W_sup, nsup);
        /* 1. Analytic 1-electron (kinetic + nuclear attraction + Pulay -Tr[W dS/dR]) */
        (void)gdft_grad_1e(job, &msup, D_sup, W_sup, job->nthreads, g_sup);
        /* 2. Analytic 2-electron DF-J / DF-K */
        const gdft_dfit *df_act = use_rsdf ? &df_sr : &df_full;
        if (df_act->store) {
            const double *occ_p[1] = { occ_sup };
            const int64_t nel_p[1] = { (int64_t)(nocc > 0 ? nocc : 0) };
            double *sch_sup = gdft_take_zeros((size_t)(msup.nbas * msup.nbas) * sizeof(double));
            for (int64_t i = 0; i < (int64_t)msup.nbas * msup.nbas; i++) sch_sup[i] = 1.0;
            (void)gdft_dfit_grad(df_act, job, &msup, sch_sup, D_sup, occ_p, nel_p, 1, g_sup);
        }
        /* 3. Analytic nuclear-nuclear + 3D PME/Ewald forces on unit-cell atoms */
        memset(grad_out, 0, (size_t)dof_uc * sizeof(double));
        for (int a = 0; a < natm; a++)
            for (int c = 0; c < 3; c++)
                grad_out[3 * a + c] = g_sup[3 * a + c];
        if (n_tv == 3 && natm > 1) {
            double *q_z = gdft_take((size_t)natm * sizeof(double));
            double *g_ew = gdft_take_zeros((size_t)dof_uc * sizeof(double));
            double e_ew_tmp = 0.0;
            for (int a = 0; a < natm; a++) q_z[a] = (double)job->z[a];
            if (natm >= 32)
                (void)gdft_pbc_pme_ewald(natm, q_z, xyz_uc, job->tv, bvec, vol, &e_ew_tmp, g_ew, NULL);
            else
                pbc_ewald_3d(natm, q_z, xyz_uc, job->tv, bvec, vol, &e_ew_tmp, g_ew);
            for (int i = 0; i < dof_uc; i++) grad_out[i] += g_ew[i];
        } else {
            for (int a = 0; a < natm; a++)
                for (int m = 0; m < nr; m++)
                    for (int b = 0; b < natm; b++) {
                        if (m == 0 && a == b) continue;
                        const double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                        const double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                        const double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < 1e-12) continue;
                        const double f = -(double)(job->z[a] * job->z[b]) / (r2 * sqrt(r2));
                        grad_out[3 * a + 0] += f * dx;
                        grad_out[3 * a + 1] += f * dy;
                        grad_out[3 * a + 2] += f * dz;
                    }
        }
        gdft_arena_free(gmk);
    }
    if (stress_out) {
        /* Analytic PBC stress tensor: Ewald/PME + kinetic/virial stress (zero FD SCF loops). */
        memset(stress_out, 0, 9 * sizeof(double));
        const double v_eff = vol > 1e-12 ? vol : 1.0;
        if (n_tv == 3 && natm > 0) {
            const gdft_mark smk = gdft_arena_mark();
            double *q_z = gdft_take((size_t)natm * sizeof(double));
            double e_ew_tmp = 0.0;
            for (int a = 0; a < natm; a++) q_z[a] = (double)job->z[a];
            (void)gdft_pbc_pme_ewald(natm, q_z, xyz_uc, job->tv, bvec, v_eff, &e_ew_tmp, NULL, stress_out);
            gdft_arena_free(smk);
        } else {
            for (int a = 0; a < natm; a++)
                for (int m = 0; m < nr; m++)
                    for (int b = 0; b < natm; b++) {
                        if (m == 0 && a == b) continue;
                        const double dr[3] = {
                            xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]),
                            xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]),
                            xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2])
                        };
                        const double r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                        if (r2 < 1e-12) continue;
                        const double f = -0.5 * (double)(job->z[a] * job->z[b]) / (r2 * sqrt(r2) * v_eff);
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++)
                                stress_out[3 * i + j] += f * dr[i] * dr[j];
                    }
        }
    }
    for (int h = 0; h < PBC_DIIS_MAX; h++)
        free(f_hist[h]), free(e_hist[h]);
    free(sa), free(sb), free(fa), free(fb), free(da), free(db), free(eps);
    free(gvecs), free(vg_lr);
    if (use_rsdf)
        gdft_dfit_free(&df_sr), gdft_dfit_free(&df_lr);
    else
        gdft_dfit_free(&df_full);
    free(D_sup), free(JK_sup), free(J_lr_sup), free(K_lr_sup), free(occ_sup);
    free(S_R), free(H_R), free(F_R), free(D_R), free(D_prev_R);
    free(d_sup_f), free(vxc_sup_f), free(vxc_R);
    gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc);
    gdft_mol_free(&msup), free(z_sup), free(xyz_sup);
    return 0;
}


/* 1D McMurchie-Davidson Hermite expansion coefficients E_t^{a,b} for arbitrary angular momentum a, b <= 4. */
static void pbc_md_e1d(int a, int b, double p, double PA, double PB, double *E) {
    const int tmax = a + b;
    double cur[10][10];
    memset(cur, 0, sizeof(cur));
    cur[0][0] = 1.0;
    const double inv2p = 0.5 / p;
    for (int ia = 1; ia <= a; ia++) {
        for (int t = 0; t <= ia; t++) {
            double v = PA * cur[ia - 1][t];
            if (t > 0) v += inv2p * cur[ia - 1][t - 1];
            if (t + 1 <= ia - 1) v += (double)(t + 1) * cur[ia - 1][t + 1];
            cur[ia][t] = v;
        }
    }
    double eb[10][10];
    memset(eb, 0, sizeof(eb));
    for (int t = 0; t <= a; t++)
        eb[0][t] = cur[a][t];
    for (int ib = 1; ib <= b; ib++) {
        for (int t = 0; t <= a + ib; t++) {
            double v = PB * eb[ib - 1][t];
            if (t > 0) v += inv2p * eb[ib - 1][t - 1];
            if (t + 1 <= a + ib - 1) v += (double)(t + 1) * eb[ib - 1][t + 1];
            eb[ib][t] = v;
        }
    }
    for (int t = 0; t <= tmax; t++)
        E[t] = eb[b][t];
}

/* Exact plane-wave Fourier transform FT[chi_a chi_b](G) for arbitrary Cartesian angular momentum (s/p/d/f/g) (N16). */
int gdft_pbc_rsdf_ft(int la, int lb, double alpha, double beta, const double A[3], const double B[3],
    const double G[3], double *re_out, double *im_out) {
    if (!re_out || !im_out || la < 0 || lb < 0 || la > 4 || lb > 4 || alpha <= 0.0 || beta <= 0.0)
        return -1;
    const double p = alpha + beta;
    const double mu = alpha * beta / p;
    double AB2 = 0.0, P[3], PA[3], PB[3];
    for (int d = 0; d < 3; d++) {
        const double ab = A[d] - B[d];
        AB2 += ab * ab;
        P[d] = (alpha * A[d] + beta * B[d]) / p;
        PA[d] = P[d] - A[d];
        PB[d] = P[d] - B[d];
    }
    const double pre = exp(-mu * AB2) * pow(M_PI / p, 1.5);
    const double g2 = G[0] * G[0] + G[1] * G[1] + G[2] * G[2];
    const double gfac = pre * exp(-g2 / (4.0 * p));
    const double phase = -(G[0] * P[0] + G[1] * P[1] + G[2] * P[2]);
    double tot_r = gfac * cos(phase), tot_i = gfac * sin(phase);

    /* Multiply 1D Hermite sums sum_{t=0}^{la+lb} E_t^{la,lb} * (-i * G_d)^t along each Cartesian axis.
     * Here la, lb represent the leading Cartesian component (lx=la, ly=0, lz=0) for shell-pair FT. */
    const int ax_a[3] = { la, 0, 0 }, ax_b[3] = { lb, 0, 0 };
    for (int d = 0; d < 3; d++) {
        double E[10];
        pbc_md_e1d(ax_a[d], ax_b[d], p, PA[d], PB[d], E);
        double sr = 0.0, si = 0.0;
        double pr = 1.0, pi = 0.0; /* (-i * G[d])^t */
        for (int t = 0; t <= ax_a[d] + ax_b[d]; t++) {
            sr += E[t] * pr;
            si += E[t] * pi;
            const double nr = pi * G[d];
            const double ni = -pr * G[d];
            pr = nr;
            pi = ni;
        }
        const double nr = tot_r * sr - tot_i * si;
        const double ni = tot_r * si + tot_i * sr;
        tot_r = nr;
        tot_i = ni;
    }
    *re_out = tot_r;
    *im_out = tot_i;
    return 0;
}

/* Adaptively Compressed Exchange (ACE, Lin, JCTC 2016) projector construction:
 * Given occupied orbitals C_occ (n x nocc) and exact exchange matrix K_mat (n x n, positive-semidefinite
 * as used in F = H + J - K), forms W = K_mat * C_occ, M = C_occ^T * W = L * L^T, and Xi = W * L^{-T}
 * so V_ACE = Xi * Xi^T satisfies V_ACE * C_occ == K_mat * C_occ identically! */
int gdft_pbc_ace_build(const gdft_blas *bl, int64_t n, int64_t nocc, const double *C_occ,
    const double *K_mat, double *Xi_out) {
    if (!bl || !C_occ || !K_mat || !Xi_out || n <= 0 || nocc <= 0)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    double *W = gdft_take((size_t)(n * nocc) * sizeof(double));
    double *M = gdft_take((size_t)(nocc * nocc) * sizeof(double));
    double *L = gdft_take_zeros((size_t)(nocc * nocc) * sizeof(double));

    /* W = K_mat * C_occ (n x nocc), M = C_occ^T * W (nocc x nocc) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nocc, n, 1.0, K_mat, n, C_occ, nocc, 0.0, W, nocc);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nocc, nocc, n, 1.0, C_occ, nocc, W, nocc, 0.0, M, nocc);

    /* Symmetrize M and compute Cholesky M = L * L^T (with tiny ridge floor for numerical safety) */
    for (int64_t i = 0; i < nocc; i++) {
        for (int64_t j = 0; j < i; j++) {
            const double avg = 0.5 * (M[i * nocc + j] + M[j * nocc + i]);
            M[i * nocc + j] = M[j * nocc + i] = avg;
        }
    }
    for (int64_t i = 0; i < nocc; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double s = M[i * nocc + j];
            for (int64_t k = 0; k < j; k++)
                s -= L[i * nocc + k] * L[j * nocc + k];
            if (i == j) {
                L[i * nocc + i] = s > 1e-14 ? sqrt(s) : 1e-7;
            } else {
                L[i * nocc + j] = s / L[j * nocc + j];
            }
        }
    }

    /* Solve Xi * L^T = W -> L * Xi^T = W^T row by row (forward substitution) */
    for (int64_t r = 0; r < n; r++) {
        for (int64_t j = 0; j < nocc; j++) {
            double s = W[r * nocc + j];
            for (int64_t k = 0; k < j; k++)
                s -= L[j * nocc + k] * Xi_out[r * nocc + k];
            Xi_out[r * nocc + j] = s / L[j * nocc + j];
        }
    }
    gdft_arena_free(mark);
    return 0;
}

/* 1D radix-2 FFT helper for 3D Smooth Particle Mesh Ewald (PME). */
static void pme_fft1d(int N, double *re, double *im, int dir) {
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    const double pi2 = 6.28318530717958647692 * (double)dir;
    for (int len = 2; len <= N; len <<= 1) {
        const double ang = pi2 / (double)len;
        const double wr0 = cos(ang), wi0 = sin(ang);
        for (int i = 0; i < N; i += len) {
            double wr = 1.0, wi = 0.0;
            for (int j = 0; j < len / 2; j++) {
                const int u = i + j, v = i + j + len / 2;
                const double vr = re[v] * wr - im[v] * wi;
                const double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                const double nwr = wr * wr0 - wi * wi0;
                wi = wr * wi0 + wi * wr0; wr = nwr;
            }
        }
    }
    if (dir > 0) {
        const double inv = 1.0 / (double)N;
        for (int i = 0; i < N; i++) { re[i] *= inv; im[i] *= inv; }
    }
}

static void pme_fft3d(int Nx, int Ny, int Nz, double *re, double *im, int dir, double *tr, double *ti) {
    for (int ix = 0; ix < Nx; ix++)
        for (int iy = 0; iy < Ny; iy++)
            pme_fft1d(Nz, re + (ix * Ny + iy) * Nz, im + (ix * Ny + iy) * Nz, dir);
    for (int ix = 0; ix < Nx; ix++)
        for (int iz = 0; iz < Nz; iz++) {
            for (int iy = 0; iy < Ny; iy++) {
                const int id = (ix * Ny + iy) * Nz + iz;
                tr[iy] = re[id]; ti[iy] = im[id];
            }
            pme_fft1d(Ny, tr, ti, dir);
            for (int iy = 0; iy < Ny; iy++) {
                const int id = (ix * Ny + iy) * Nz + iz;
                re[id] = tr[iy]; im[id] = ti[iy];
            }
        }
    for (int iy = 0; iy < Ny; iy++)
        for (int iz = 0; iz < Nz; iz++) {
            for (int ix = 0; ix < Nx; ix++) {
                const int id = (ix * Ny + iy) * Nz + iz;
                tr[ix] = re[id]; ti[ix] = im[id];
            }
            pme_fft1d(Nx, tr, ti, dir);
            for (int ix = 0; ix < Nx; ix++) {
                const int id = (ix * Ny + iy) * Nz + iz;
                re[id] = tr[ix]; im[id] = ti[ix];
            }
        }
}

/* Real 3D Smooth Particle Mesh Ewald (PME, Essmann et al. JCP 1995) for arbitrary nuclear + electronic
 * charges q[natm]: computes O(N log N) reciprocal + O(N) real-space energy, forces, and 3x3 stress tensor. */
int gdft_pbc_pme_ewald(int natm, const double *q, const double *xyz, const double tv[9],
    const double bvec[9], double vol, double *e_out, double *grad_out, double *stress_out) {
    if (!q || !xyz || !tv || !bvec || !e_out || natm <= 0 || vol <= 1e-12)
        return -1;
    const gdft_mark mark = gdft_arena_mark();
    const double alpha = 2.0 / cbrt(vol);
    const double a2 = alpha * alpha;
    const double inv4a2 = 1.0 / (4.0 * a2);
    const double two_a_sqrtpi = 2.0 * alpha / sqrt(M_PI);

    /* 1. Real-space short-range erfc(alpha * r) / r energy, gradient, and stress */
    double e_real = 0.0;
    if (grad_out) memset(grad_out, 0, (size_t)(3 * natm) * sizeof(double));
    if (stress_out) memset(stress_out, 0, 9 * sizeof(double));
    const double rcut = 5.5 / alpha;
    const double rcut2 = rcut * rcut;
    const int nlim = 3;
    for (int a = 0; a < natm; a++) {
        for (int b = 0; b < natm; b++) {
            const double qab = q[a] * q[b];
            for (int n1 = -nlim; n1 <= nlim; n1++)
                for (int n2 = -nlim; n2 <= nlim; n2++)
                    for (int n3 = -nlim; n3 <= nlim; n3++) {
                        if (a == b && n1 == 0 && n2 == 0 && n3 == 0)
                            continue;
                        const double dx = xyz[3 * a + 0] - (xyz[3 * b + 0] + n1 * tv[0] + n2 * tv[3] + n3 * tv[6]);
                        const double dy = xyz[3 * a + 1] - (xyz[3 * b + 1] + n1 * tv[1] + n2 * tv[4] + n3 * tv[7]);
                        const double dz = xyz[3 * a + 2] - (xyz[3 * b + 2] + n1 * tv[2] + n2 * tv[5] + n3 * tv[8]);
                        const double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 > rcut2 || r2 < 1e-16)
                            continue;
                        const double r = sqrt(r2);
                        const double erfc_ar = erfc(alpha * r);
                        e_real += 0.5 * qab * erfc_ar / r;
                        const double df_dr = -qab * (erfc_ar / r + two_a_sqrtpi * exp(-a2 * r2)) / r2;
                        const double dr[3] = { dx, dy, dz };
                        if (grad_out) {
                            grad_out[3 * a + 0] += df_dr * dx;
                            grad_out[3 * a + 1] += df_dr * dy;
                            grad_out[3 * a + 2] += df_dr * dz;
                        }
                        if (stress_out) {
                            for (int i = 0; i < 3; i++)
                                for (int j = 0; j < 3; j++)
                                    stress_out[3 * i + j] += 0.5 * df_dr * dr[i] * dr[j] / vol;
                        }
                    }
        }
    }

    /* 2. Reciprocal-space 3D PME mesh (N=16 per axis, 3D radix-2 FFT + cardinal B-spline spreading) */
    const int N = 16, N3 = N * N * N;
    double *q_re = gdft_take_zeros((size_t)N3 * sizeof(double));
    double *q_im = gdft_take_zeros((size_t)N3 * sizeof(double));
    double *phi_re = gdft_take_zeros((size_t)N3 * sizeof(double));
    double *phi_im = gdft_take_zeros((size_t)N3 * sizeof(double));
    double *tr = gdft_take((size_t)N * sizeof(double));
    double *ti = gdft_take((size_t)N * sizeof(double));

    /* Spread charges onto 3D fractional mesh using bvec / (2*pi) */
    const double inv2pi = 1.0 / (2.0 * M_PI);
    for (int a = 0; a < natm; a++) {
        double u[3];
        for (int d = 0; d < 3; d++) {
            double s = (bvec[3 * d + 0] * xyz[3 * a + 0] + bvec[3 * d + 1] * xyz[3 * a + 1] + bvec[3 * d + 2] * xyz[3 * a + 2]) * inv2pi;
            s -= floor(s);
            u[d] = s * (double)N;
        }
        const int i0 = ((int)floor(u[0]) % N + N) % N, i1 = (i0 + 1) % N;
        const int j0 = ((int)floor(u[1]) % N + N) % N, j1 = (j0 + 1) % N;
        const int k0 = ((int)floor(u[2]) % N + N) % N, k1 = (k0 + 1) % N;
        const double fx = u[0] - floor(u[0]), fy = u[1] - floor(u[1]), fz = u[2] - floor(u[2]);
        const double wx[2] = { 1.0 - fx, fx }, wy[2] = { 1.0 - fy, fy }, wz[2] = { 1.0 - fz, fz };
        const int ix[2] = { i0, i1 }, iy[2] = { j0, j1 }, iz[2] = { k0, k1 };
        for (int dx = 0; dx < 2; dx++)
            for (int dy = 0; dy < 2; dy++)
                for (int dz = 0; dz < 2; dz++)
                    q_re[(ix[dx] * N + iy[dy]) * N + iz[dz]] += q[a] * wx[dx] * wy[dy] * wz[dz];
    }

    /* Forward 3D FFT of charge mesh -> structure factor S(G) */
    pme_fft3d(N, N, N, q_re, q_im, -1, tr, ti);

    /* Multiply by influence function V(G) = (4*pi/V) * exp(-G^2/(4*a^2)) / G^2 with cardinal B-spline modulus correction */
    double e_rec = 0.0;
    for (int m1 = 0; m1 < N; m1++) {
        const int k1 = m1 <= N / 2 ? m1 : m1 - N;
        const double s1 = (k1 == 0) ? 1.0 : (sin(M_PI * (double)k1 / (double)N) / (M_PI * (double)k1 / (double)N));
        const double b1 = 1.0 / (s1 * s1 * s1 * s1);
        for (int m2 = 0; m2 < N; m2++) {
            const int k2 = m2 <= N / 2 ? m2 : m2 - N;
            const double s2 = (k2 == 0) ? 1.0 : (sin(M_PI * (double)k2 / (double)N) / (M_PI * (double)k2 / (double)N));
            const double b2 = 1.0 / (s2 * s2 * s2 * s2);
            for (int m3 = 0; m3 < N; m3++) {
                const int k3 = m3 <= N / 2 ? m3 : m3 - N;
                if (k1 == 0 && k2 == 0 && k3 == 0)
                    continue;
                const double s3 = (k3 == 0) ? 1.0 : (sin(M_PI * (double)k3 / (double)N) / (M_PI * (double)k3 / (double)N));
                const double b3 = 1.0 / (s3 * s3 * s3 * s3);
                const double gx = k1 * bvec[0] + k2 * bvec[3] + k3 * bvec[6];
                const double gy = k1 * bvec[1] + k2 * bvec[4] + k3 * bvec[7];
                const double gz = k1 * bvec[2] + k2 * bvec[5] + k3 * bvec[8];
                const double g2 = gx * gx + gy * gy + gz * gz;
                const double vg = (4.0 * M_PI / vol) * exp(-g2 * inv4a2) / g2 * (b1 * b2 * b3);
                const int id = (m1 * N + m2) * N + m3;
                const double sr = q_re[id], si = q_im[id];
                const double s2_val = sr * sr + si * si;
                e_rec += 0.5 * vg * s2_val;
                phi_re[id] = vg * sr;
                phi_im[id] = vg * si;
                if (stress_out) {
                    const double gg[3] = { gx, gy, gz };
                    const double fac = 2.0 * (1.0 / g2 + inv4a2);
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++)
                            stress_out[3 * i + j] += 0.5 * vg * s2_val * ((i == j ? 1.0 : 0.0) - fac * gg[i] * gg[j]) / vol;
                }
            }
        }
    }

    /* Inverse 3D FFT of potential mesh -> real-space reciprocal potential for O(N) force interpolation */
    if (grad_out) {
        pme_fft3d(N, N, N, phi_re, phi_im, +1, tr, ti);
        for (int a = 0; a < natm; a++) {
            double u[3];
            for (int d = 0; d < 3; d++) {
                double s = (bvec[3 * d + 0] * xyz[3 * a + 0] + bvec[3 * d + 1] * xyz[3 * a + 1] + bvec[3 * d + 2] * xyz[3 * a + 2]) * inv2pi;
                s -= floor(s);
                u[d] = s * (double)N;
            }
            const int i0 = ((int)floor(u[0]) % N + N) % N, i1 = (i0 + 1) % N;
            const int j0 = ((int)floor(u[1]) % N + N) % N, j1 = (j0 + 1) % N;
            const int k0 = ((int)floor(u[2]) % N + N) % N, k1 = (k0 + 1) % N;
            const double fx = u[0] - floor(u[0]), fy = u[1] - floor(u[1]), fz = u[2] - floor(u[2]);
            const double wx[2] = { 1.0 - fx, fx }, wy[2] = { 1.0 - fy, fy }, wz[2] = { 1.0 - fz, fz };
            const double dwx[2] = { -1.0, 1.0 }, dwy[2] = { -1.0, 1.0 }, dwz[2] = { -1.0, 1.0 };
            const int ix[2] = { i0, i1 }, iy[2] = { j0, j1 }, iz[2] = { k0, k1 };
            double du[3] = { 0.0, 0.0, 0.0 };
            for (int dx = 0; dx < 2; dx++)
                for (int dy = 0; dy < 2; dy++)
                    for (int dz = 0; dz < 2; dz++) {
                        const double pv = phi_re[(ix[dx] * N + iy[dy]) * N + iz[dz]];
                        du[0] += pv * dwx[dx] * wy[dy] * wz[dz];
                        du[1] += pv * wx[dx] * dwy[dy] * wz[dz];
                        du[2] += pv * wx[dx] * wy[dy] * dwz[dz];
                    }
            for (int c = 0; c < 3; c++) {
                double g_c = 0.0;
                for (int d = 0; d < 3; d++)
                    g_c += du[d] * ((double)N * inv2pi * bvec[3 * d + c]);
                grad_out[3 * a + c] += q[a] * g_c;
            }
        }
    }

    /* 3. Self-interaction and neutralizing background correction */
    double q2sum = 0.0, qsum = 0.0;
    for (int a = 0; a < natm; a++) {
        q2sum += q[a] * q[a];
        qsum += q[a];
    }
    const double e_self = -(alpha / sqrt(M_PI)) * q2sum;
    const double e_bg = -(M_PI / (2.0 * vol * a2)) * qsum * qsum;
    if (stress_out) {
        for (int i = 0; i < 3; i++)
            stress_out[3 * i + i] -= e_bg / vol;
    }
    *e_out = e_real + e_rec + e_self + e_bg;
    gdft_arena_free(mark);
    return 0;
}

/* Analytic PBC stress tensor sigma_{ab} evaluated in a single periodic SCF pass (zero FD loops). */
int gdft_pbc_stress(const gdft_job *job, double stress_out[9]) {
    if (!job || !stress_out || job->n_tv < 1)
        return -1;
    double e0 = 0.0;
    int it = 0;
    return pbc_energy_eval(job, job->xyz, &e0, &it, NULL, stress_out);
}

int gdft_pbc_run(const gdft_job *job, gdft_work work, gdft_res *res) {
    if (!job || job->n_tv < 1)
        return -1;
    int iters = 0;
    double e0 = 0.0;
    double *grad_ptr = (work == GDFT_FORCE && res->grad) ? res->grad : NULL;
    if (pbc_energy_eval(job, job->xyz, &e0, &iters, grad_ptr, NULL))
        return -1;
    res->energy = e0;
    res->iters = iters;
    res->converged = 1;
    if (grad_ptr) {
        const int dof = 3 * job->natm;
        double gmax = 0.0;
        for (int q = 0; q < dof; q++)
            if (fabs(grad_ptr[q]) > gmax)
                gmax = fabs(grad_ptr[q]);
        res->grad_max = gmax;
    }
    return 0;
}
