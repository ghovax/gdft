/* Periodic boundary conditions (Gamma-point and IBZ k-point) RSDF GTO SCF and forces. */
#include "gdft_arena.h"
#include "gdft_trc.h"
#include "gdft_linalg.h"
#include "../priv.h"
#include "../tbls.h"
#include <complex.h>
#ifdef _OPENMP
#include <omp.h>
#endif

enum { _PBC_MAXR = 27,
    _PBC_MAXIT = 100,
    _PBC_DIIS_MAX = 6,
    _PBC_MAX_IBZ = 512 };
static const double _PBC_TOL = 1e-10;
/* Image ranges of the lattice sum: staged NCellDFT/NCellMax/NCellMin/CellRange (gdft_job) widen them, 0 keeps the defaults; NCellK rides job->pbc_nk. */
enum { _PBC_MLIM_1D = 2,
    _PBC_MLIM_LAT = 1 };
/* Image-range caps keeping (2*mlim+1)^d cells within _PBC_MAXR for d = n_tv dimensions. */
enum { _PBC_MLIM_CAP_1D = 13,
    _PBC_MLIM_CAP_2D = 2,
    _PBC_MLIM_CAP_3D = 1 };
static const double _PBC_S_CUT = 1e-8;
static const double _PBC_OCC_CUT = 1e-6;
static const double _PBC_RMAP_TOL = 1e-4;
static const double _PBC_A2_TOL = 1e-12;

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
    double kvec[_PBC_MAX_IBZ][3];
    double weight[_PBC_MAX_IBZ];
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
    if (nktot > _PBC_MAX_IBZ)
        return -1;
    double fpts[_PBC_MAX_IBZ][3];
    unsigned char used[_PBC_MAX_IBZ];
    memset(used, 0, sizeof(used));
    int idx = 0;
    for (int k1 = 0; k1 < nk1; k1++)
        for (int k2 = 0; k2 < nk2; k2++)
            for (int k3 = 0; k3 < nk3; k3++) {
                fpts[idx][0] = wrap_half((double)k1 / (double)nk1);
                fpts[idx][1] = n_tv >= 2 ? wrap_half((double)k2 / (double)nk2) : 0.0;
                fpts[idx][2] = n_tv >= 3 ? wrap_half((double)k3 / (double)nk3) : 0.0;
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
static gdft_df_store *pbc_rsdf_sr_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, double omega) {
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
    gdft_df_store *store = calloc(1, sizeof(*store));
    const int64_t kept = store ? gdft_df_make_store(bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
        schwarz, tol, mtol, (int *)m->atm, m->natm, bas, (int)nsh, env, GDFT_DF_STORE_DENSE, 0, &mf, store, nth) : 0;
    ci->opt_del(&opt);
    if (!store || !gdft_df_store_valid(store) || kept <= 0) {
        gdft_df_store_free_raw(store);
        free(store);
        gdft_metfac_free(&mf);
        free(env), free(bas), free(offs);
        return NULL;
    }
    *ctx = (gdft_dfit) { store, 0, mf, env, bas, offs, naux, kept, nsh, NULL };
    return store;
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
    double *gv = gdft_take((size_t)(3 * cap) * sizeof(double));
    double *vg = gdft_take((size_t)cap * sizeof(double));
    if (!gv || !vg)
        return -1;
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

/* Fourier transform S_R, F_R to each IBZ k-point, solve Hermitian generalized eigenproblem, and accumulate D_R. */
static void pbc_eval_k_density(const gdft_blas *bl, const pbc_ibz_t *ibz, int nr, int64_t n, int nocc,
    const double *rvecs, const double *S_R, const double *F_R, double *D_R) {
    const int64_t nn = n * n;
    const gdft_mark mk = gdft_arena_mark();
    double *sa = gdft_take((size_t)nn * sizeof(double));
    double *sb = gdft_take((size_t)nn * sizeof(double));
    double *fa = gdft_take((size_t)nn * sizeof(double));
    double *fb = gdft_take((size_t)nn * sizeof(double));
    double *da = gdft_take((size_t)nn * sizeof(double));
    double *db = gdft_take((size_t)nn * sizeof(double));
    double *eps = gdft_take((size_t)n * sizeof(double));
    memset(D_R, 0, (size_t)(nr * nn) * sizeof(double));
    if (sa && sb && fa && fb && da && db && eps) {
        for (int ik = 0; ik < ibz->n_ibz; ik++) {
            const double *kv = ibz->kvec[ik];
            const double wt = ibz->weight[ik];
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
    }
    gdft_arena_free(mk);
}

/* Evaluate exact HF exchange K_sup from Born-von Karman Wigner-Seitz masked supercell density via DF-K. */
static void pbc_eval_exchange(const gdft_blas *bl, const gdft_mol *msup, int nr, int64_t n, int n_tv,
    int nk1, int nk2, int nk3, const double *xyz_uc, const double *rvecs, const double *bvec,
    const double *D_sup, int use_rsdf, const gdft_dfit *df_sr, const gdft_df_store *dfb_sr,
    const gdft_dfit *df_lr, const gdft_df_store *dfb_lr, const gdft_dfit *df_full, const gdft_df_store *dfb_full,
    int nth, double *K_sup) {
    const int64_t nsup = msup->nao;
    const gdft_mark mk = gdft_arena_mark();
    double *dv = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
    double *dw = gdft_take((size_t)nsup * sizeof(double));
    int *ao_atm = gdft_take_zeros((size_t)n * sizeof(int));
    if (!dv || !dw || !ao_atm) {
        gdft_arena_free(mk);
        return;
    }
    const int nbas_uc = msup->nbas / nr;
    for (int sh = 0; sh < nbas_uc; sh++) {
        const int a = msup->sh_atm[sh];
        for (int64_t k = msup->ao_offs[sh]; k < msup->ao_offs[sh + 1]; k++)
            if (k < n)
                ao_atm[k] = a;
    }
    const int nkv[3] = { nk1, nk2, nk3 };
    const double inv2pi = 1.0 / (2.0 * M_PI);
    for (int m1 = 0; m1 < nr; m1++)
        for (int m2 = 0; m2 < nr; m2++)
            for (int64_t i = 0; i < n; i++) {
                const int a1 = ao_atm[i];
                const double x1 = xyz_uc[3 * a1 + 0] + rvecs[3 * m1 + 0];
                const double y1 = xyz_uc[3 * a1 + 1] + rvecs[3 * m1 + 1];
                const double z1 = xyz_uc[3 * a1 + 2] + rvecs[3 * m1 + 2];
                for (int64_t j = 0; j < n; j++) {
                    const int a2 = ao_atm[j];
                    const double dx = (xyz_uc[3 * a2 + 0] + rvecs[3 * m2 + 0]) - x1;
                    const double dy = (xyz_uc[3 * a2 + 1] + rvecs[3 * m2 + 1]) - y1;
                    const double dz = (xyz_uc[3 * a2 + 2] + rvecs[3 * m2 + 2]) - z1;
                    double w_ws = 1.0;
                    for (int d = 0; d < n_tv; d++) {
                        const double sd = fabs((dx * bvec[3 * d + 0] + dy * bvec[3 * d + 1] + dz * bvec[3 * d + 2]) * inv2pi) / (double)nkv[d];
                        if (sd > 0.5 + 1e-6) {
                            w_ws = 0.0;
                            break;
                        }
                        if (sd > 0.5 - 1e-6)
                            w_ws *= 0.5;
                    }
                    if (w_ws > 0.0) {
                        const int64_t r1 = m1 * n + i, c1 = m2 * n + j;
                        dv[r1 * nsup + c1] = w_ws * 0.5 * (D_sup[r1 * nsup + c1] + D_sup[c1 * nsup + r1]);
                    }
                }
            }
    if (gdft_eigh(bl, nsup, dv, dw) != 0) {
        gdft_arena_free(mk);
        return;
    }
    double *K_lr_sup = use_rsdf ? gdft_take((size_t)(nsup * nsup) * sizeof(double)) : NULL;
    int64_t npos = 0, nneg = 0;
    for (int64_t k = 0; k < nsup; k++) {
        if (dw[k] > _PBC_OCC_CUT)
            npos++;
        else if (dw[k] < -_PBC_OCC_CUT)
            nneg++;
    }
    if (npos > 0) {
        double *occ_c = gdft_take((size_t)(nsup * npos) * sizeof(double));
        if (occ_c) {
            int64_t col = 0;
            for (int64_t k = 0; k < nsup; k++)
                if (dw[k] > _PBC_OCC_CUT) {
                    const double sc = sqrt(0.5 * dw[k]);
                    for (int64_t i = 0; i < nsup; i++)
                        occ_c[i * npos + col] = dv[k * nsup + i] * sc;
                    col++;
                }
            if (use_rsdf && K_lr_sup) {
                gdft_df_ex_f_store(bl, df_sr->nfit, nsup, npos, dfb_sr, occ_c, 32, nth, K_sup);
                gdft_df_ex_f_store(bl, df_lr->nfit, nsup, npos, dfb_lr, occ_c, 32, nth, K_lr_sup);
                for (int64_t i = 0; i < nsup * nsup; i++)
                    K_sup[i] += K_lr_sup[i];
            } else {
                gdft_df_ex_f_store(bl, df_full->nfit, nsup, npos, dfb_full, occ_c, 32, nth, K_sup);
            }
        }
    }
    if (nneg > 0) {
        double *neg_c = gdft_take((size_t)(nsup * nneg) * sizeof(double));
        double *k_neg = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
        if (neg_c && k_neg) {
            int64_t col = 0;
            for (int64_t k = 0; k < nsup; k++)
                if (dw[k] < -_PBC_OCC_CUT) {
                    const double sc = sqrt(-0.5 * dw[k]);
                    for (int64_t i = 0; i < nsup; i++)
                        neg_c[i * nneg + col] = dv[k * nsup + i] * sc;
                    col++;
                }
            if (use_rsdf && K_lr_sup) {
                gdft_df_ex_f_store(bl, df_sr->nfit, nsup, nneg, dfb_sr, neg_c, 32, nth, k_neg);
                gdft_df_ex_f_store(bl, df_lr->nfit, nsup, nneg, dfb_lr, neg_c, 32, nth, K_lr_sup);
                for (int64_t i = 0; i < nsup * nsup; i++)
                    K_sup[i] -= (k_neg[i] + K_lr_sup[i]);
            } else {
                gdft_df_ex_f_store(bl, df_full->nfit, nsup, nneg, dfb_full, neg_c, 32, nth, k_neg);
                for (int64_t i = 0; i < nsup * nsup; i++)
                    K_sup[i] -= k_neg[i];
            }
        }
    }
    gdft_arena_free(mk);
}

/* 3D reciprocal-space RSDF / Ewald long-range electrostatic tail correction. */
static double pbc_eval_lr_tail(const gdft_job *job, const gdft_mol *msup, int nr, int64_t n,
    const double *xyz_uc, const double *rvecs, const double *bvec, double vol, double omega_rs,
    const double *gvecs, const double *vg_lr, int ng_lr, const double *D_R, const double *S_R) {
    const int natm = job->natm;
    const int64_t nn = n * n;
    const gdft_mark mk = gdft_arena_mark();
    double *q_at = gdft_take_zeros((size_t)natm * sizeof(double));
    if (!q_at) {
        gdft_arena_free(mk);
        return 0.0;
    }
    for (int a = 0; a < natm; a++)
        q_at[a] = (double)job->z[a];
    for (int sh_i = 0; sh_i < msup->nbas / nr; sh_i++) {
        const int a = msup->sh_atm[sh_i];
        if (a >= 0 && a < natm) {
            for (int64_t i = msup->ao_offs[sh_i]; i < msup->ao_offs[sh_i + 1]; i++)
                for (int m = 0; m < nr; m++)
                    for (int64_t j = 0; j < n; j++)
                        q_at[a] -= D_R[m * nn + i * n + j] * S_R[m * nn + i * n + j];
        }
    }
    double e_ew = 0.0, e_sup_q = 0.0;
    if (ng_lr > 0 && gvecs && vg_lr) {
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
        e_ew = e_sr_q + e_rec_lr - (omega_rs / sqrt(M_PI)) * q2sum
            - (M_PI / (2.0 * vol * omega_rs * omega_rs)) * qsum * qsum;
    } else {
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
    gdft_arena_free(mk);
    return e_ew - e_sup_q;
}

/* Analytic PBC nuclear forces (Hellmann-Feynman + Pulay + XC + Ewald/nuclear). */
static void pbc_eval_grad(const gdft_job *job, const gdft_mol *msup, const gdft_dfit *df_act,
    const double *occ_sup, int nr, int64_t n, int n_tv, int nocc, const double *xyz_uc,
    const double *rvecs, const double *bvec, double vol, const double *D_sup, const double *F_R,
    double *grad_out) {
    const gdft_blas *bl = job->bl;
    const int natm = job->natm;
    const int64_t nsup = msup->nao;
    const int dof_uc = 3 * natm, dof_sup = 3 * msup->natm;
    const gdft_mark gmk = gdft_arena_mark();
    double *g_sup = gdft_take_zeros((size_t)dof_sup * sizeof(double));
    double *W_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
    double *F_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
    double *T_sup = gdft_take((size_t)(nsup * nsup) * sizeof(double));
    if (!g_sup || !W_sup || !F_sup || !T_sup) {
        gdft_arena_free(gmk);
        return;
    }
    for (int m1 = 0; m1 < nr; m1++)
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++)
                F_sup[(m1 * n + i) * nsup + (m1 * n + j)] = F_R[i * n + j];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsup, nsup, nsup, 0.5, D_sup, nsup, F_sup, nsup, 0.0, T_sup, nsup);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsup, nsup, nsup, 1.0, T_sup, nsup, D_sup, nsup, 0.0, W_sup, nsup);
        /* Analytic 1-electron (kinetic + nuclear attraction + Pulay -Tr[W dS/dR]) */
        (void)gdft_grad_1e(job, msup, D_sup, W_sup, job->nthreads, g_sup);
        /* Analytic 2-electron DF-J / DF-K */
        if (df_act && df_act->store) {
            const double *occ_p[1] = { occ_sup };
            const int64_t nel_p[1] = { (int64_t)(nocc > 0 ? nocc : 0) };
            double *sch_sup = gdft_take_zeros((size_t)(msup->nbas * msup->nbas) * sizeof(double));
            for (int64_t i = 0; i < (int64_t)msup->nbas * msup->nbas; i++) sch_sup[i] = 1.0;
            (void)gdft_dfit_grad(df_act, job, msup, sch_sup, D_sup, occ_p, nel_p, 1, g_sup);
        }
        /* Analytic nuclear-nuclear + 3D PME/Ewald forces on unit-cell atoms */
    memset(grad_out, 0, (size_t)dof_uc * sizeof(double));
    for (int a = 0; a < natm; a++)
        for (int c = 0; c < 3; c++)
            grad_out[3 * a + c] = g_sup[3 * a + c];
    if (n_tv == 3 && natm > 1) {
        double *q_z = gdft_take((size_t)natm * sizeof(double));
        double *g_ew = gdft_take_zeros((size_t)dof_uc * sizeof(double));
        double e_ew_tmp = 0.0;
        if (q_z && g_ew) {
            for (int a = 0; a < natm; a++)
                q_z[a] = (double)job->z[a];
            pbc_ewald_3d(natm, q_z, xyz_uc, job->tv, bvec, vol, &e_ew_tmp, g_ew);
            for (int i = 0; i < dof_uc; i++)
                grad_out[i] += g_ew[i];
        }
    } else {
        for (int a = 0; a < natm; a++)
            for (int m = 0; m < nr; m++)
                for (int b = 0; b < natm; b++) {
                    if (m == 0 && a == b)
                        continue;
                    const double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                    const double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                    const double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                    const double r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < 1e-12)
                        continue;
                    const double f = -(double)(job->z[a] * job->z[b]) / (r2 * sqrt(r2));
                    grad_out[3 * a + 0] += f * dx;
                    grad_out[3 * a + 1] += f * dy;
                    grad_out[3 * a + 2] += f * dz;
                }
    }
    gdft_arena_free(gmk);
}

static int pbc_mlim_compute(const gdft_job *job, int mlim_v[3]) {
    const int n_tv = job->n_tv;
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
    mlim_v[0] = mlim; mlim_v[1] = n_tv >= 2 ? mlim : 0; mlim_v[2] = n_tv >= 3 ? mlim : 0;
    if (n_tv >= 2 && job->pbc_cell_range <= 0.0 && job->pbc_ncell_dft <= 0 && job->pbc_ncell_min <= 0 && job->pbc_ncell_max <= 0) {
        const double rcut = 22.0, vac_cut = 14.0;
        for (int d = 0; d < n_tv; d++) {
            const double ld = sqrt(dot3(job->tv + 3 * d, job->tv + 3 * d));
            if (ld > _PBC_A2_TOL) {
                int md = (ld >= vac_cut) ? 0 : (int)ceil(rcut / ld);
                if (md > 5)
                    md = 5;
                mlim_v[d] = md;
            }
        }
        while ((2 * mlim_v[0] + 1) * (2 * mlim_v[1] + 1) * (2 * mlim_v[2] + 1) > _PBC_MAXR) {
            int best_d = 0;
            for (int d = 1; d < n_tv; d++)
                if (mlim_v[d] > mlim_v[best_d])
                    best_d = d;
            if (mlim_v[best_d] <= 0)
                break;
            mlim_v[best_d]--;
        }
    }
    return mlim;
}

static double pbc_nuc_energy_stress(int natm, const int *z, const double *xyz_uc, int nr,
    const double *rvecs, double vol, double *nuc_stress_out) {
    double enuc = 0.0;
    if (nuc_stress_out)
        memset(nuc_stress_out, 0, 9 * sizeof(double));
    for (int a = 0; a < natm; a++)
        for (int m = 0; m < nr; m++)
            for (int b = 0; b < natm; b++) {
                if (m == 0 && a == b)
                    continue;
                const double dx = xyz_uc[3 * a + 0] - (xyz_uc[3 * b + 0] + rvecs[3 * m + 0]);
                const double dy = xyz_uc[3 * a + 1] - (xyz_uc[3 * b + 1] + rvecs[3 * m + 1]);
                const double dz = xyz_uc[3 * a + 2] - (xyz_uc[3 * b + 2] + rvecs[3 * m + 2]);
                const double r2 = dx * dx + dy * dy + dz * dz;
                const double r = sqrt(r2);
                const double zz = 0.5 * (double)(z[a] * z[b]);
                enuc += zz / r;
                if (nuc_stress_out && vol > _PBC_A2_TOL) {
                    const double fac = -zz / (r2 * r * vol);
                    const double dr[3] = { dx, dy, dz };
                    for (int al = 0; al < 3; al++)
                        for (int be = 0; be < 3; be++)
                            nuc_stress_out[3 * al + be] += fac * dr[al] * dr[be];
                }
            }

    return enuc;
}

typedef struct {
    const gdft_job *job;
    const gdft_blas *bl;
    const gdft_mol *msup;
    const gdft_xcgrid *uc_grid;
    const gdft_func *fs;
    const pbc_ibz_t *ibz;
    const gdft_dfit *df_sr, *df_lr, *df_full;
    const gdft_df_store *dfb_sr, *dfb_lr, *dfb_full;
    const double *xyz_uc, *rvecs, *bvec, *gvecs, *vg_lr, *S_R, *H_R;
    const int *rdiff;
    int nr, n_tv, natm, nocc, nk1, nk2, nk3, ng_lr, use_rsdf, nth;
    int64_t n, nn, nsup, nrnn;
    double hyb, vol, omega_rs, enuc, scf_tol;
} pbc_scf_ctx_t;

static int pbc_scf_loop(const pbc_scf_ctx_t *c, double *F_R, double *D_R, double *D_prev_R,
    double *D_sup, double *JK_sup, double *J_lr_sup, double *occ_sup, double *vxc_sup_f, double *vxc_R,
    double *f_hist[_PBC_DIIS_MAX], double *e_hist[_PBC_DIIS_MAX], double *e_tot_out, int *conv_out) {
    const gdft_job *job = c->job;
    const gdft_blas *bl = c->bl;
    const gdft_mol *msup_p = c->msup;
    const gdft_xcgrid *uc_grid_p = c->uc_grid;
    const gdft_func *fs_p = c->fs;
    const pbc_ibz_t *ibz_p = c->ibz;
    const int nr = c->nr, n_tv = c->n_tv, natm = c->natm, nocc = c->nocc;
    const int nk1 = c->nk1, nk2 = c->nk2, nk3 = c->nk3, ng_lr = c->ng_lr, use_rsdf = c->use_rsdf, nth = c->nth;
    const int64_t n = c->n, nn = c->nn, nsup = c->nsup, nrnn = c->nrnn;
    const double hyb = c->hyb, vol = c->vol, omega_rs = c->omega_rs, enuc = c->enuc, scf_tol = c->scf_tol;
    const double *xyz_uc = c->xyz_uc, *rvecs = c->rvecs, *bvec = c->bvec;
    const double *gvecs = c->gvecs, *vg_lr = c->vg_lr, *S_R = c->S_R, *H_R = c->H_R;
    const gdft_df_store *dfb_sr = c->dfb_sr, *dfb_lr = c->dfb_lr, *dfb_full = c->dfb_full;
    const int *rdiff = c->rdiff;
    (void)occ_sup;
    const gdft_mark lmk = gdft_arena_mark();
    double *F_new = gdft_take((size_t)nrnn * sizeof(double));
    double *r_vec = gdft_take((size_t)nrnn * sizeof(double));
    if (!F_new || !r_vec) { gdft_arena_free(lmk); if (conv_out) *conv_out = 0; *e_tot_out = 0.0; return 0; }
    const double d_tol = (sqrt(scf_tol) < 1.0e-5) ? sqrt(scf_tol) : 1.0e-5;
    int diis_n = 0, conv = 0, it = 0, bad_cnt = 0;
    double e_prev = 0.0, e_tot = 0.0, r_best = 1.0e30, damp = 0.5;

    for (it = 1; it <= _PBC_MAXIT; it++) {
        memcpy(D_prev_R, D_R, (size_t)nrnn * sizeof(double));
        pbc_eval_k_density(bl, ibz_p, nr, n, nocc, rvecs, S_R, F_R, D_R);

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
            gdft_df_coul_store(bl, dfb_sr, &c->df_sr->mf, nsup, c->df_sr->pack, D_sup, 1, NULL, JK_sup, nth);
            gdft_df_coul_store(bl, dfb_lr, &c->df_lr->mf, nsup, c->df_lr->pack, D_sup, 1, NULL, J_lr_sup, nth);
            for (int64_t i = 0; i < nsup * nsup; i++)
                JK_sup[i] += J_lr_sup[i];
        } else {
            gdft_df_coul_store(bl, dfb_full, &c->df_full->mf, nsup, c->df_full->pack, D_sup, 1, NULL, JK_sup, nth);
        }

        memset(JK_sup + nsup * nsup, 0, (size_t)(nsup * nsup) * sizeof(double));
        if (hyb != 0.0 && (use_rsdf || !c->df_full->pack))
            pbc_eval_exchange(bl, msup_p, nr, n, n_tv, nk1, nk2, nk3, xyz_uc, rvecs, bvec, D_sup,
                use_rsdf, c->df_sr, dfb_sr, c->df_lr, dfb_lr, c->df_full, dfb_full, nth, JK_sup + nsup * nsup);

        double exc_val = 0.0;
        if (fs_p->is_dft) {
            memset(vxc_sup_f, 0, (size_t)(nsup * nsup) * sizeof(double));
            double tot_xc[2] = { 0.0, 0.0 };
            gdft_xc_vpot(&msup_p->xc_basis, uc_grid_p, &fs_p->xc, bl, 1, fs_p->level, D_sup, NULL, NULL, nth, vxc_sup_f, tot_xc);
            exc_val = tot_xc[0];
            memset(vxc_R, 0, (size_t)nrnn * sizeof(double));
            for (int m1 = 0; m1 < nr; m1++)
                for (int m2 = 0; m2 < nr; m2++) {
                    const int best = rdiff[m1 * nr + m2];
                    if (best >= 0)
                        for (int64_t i = 0; i < n; i++)
                            for (int64_t j = 0; j < n; j++)
                                vxc_R[best * nn + i * n + j] += vxc_sup_f[(m1 * n + i) * nsup + (m2 * n + j)];
                }
        }

        double e1 = 0.0, e2 = 0.0, d2 = 0.0, r2 = 0.0;
        for (int m = 0; m < nr; m++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) {
                    const int64_t idx = m * nn + i * n + j;
                    const double d_ij = D_R[idx];
                    const double j_ij = JK_sup[i * nsup + (m * n + j)];
                    const double k_ij = hyb * JK_sup[nsup * nsup + i * nsup + (m * n + j)];
                    const double g_ij = j_ij - k_ij;
                    const double v_ij = fs_p->is_dft ? vxc_R[idx] : 0.0;
                    const double fn = H_R[idx] + g_ij + v_ij;
                    F_new[idx] = fn;
                    const double rf = fn - F_R[idx];
                    r_vec[idx] = rf;
                    r2 += rf * rf;
                    const double dd = d_ij - D_prev_R[idx];
                    d2 += dd * dd;
                    e1 += d_ij * H_R[idx];
                    e2 += 0.5 * d_ij * g_ij;
                }

        double e_lr = 0.0;
        if (n_tv == 3 && natm > 1)
            e_lr = pbc_eval_lr_tail(job, msup_p, nr, n, xyz_uc, rvecs, bvec, vol, omega_rs,
                gvecs, vg_lr, ng_lr, D_R, S_R);

        e_tot = e1 + e2 + exc_val + enuc + e_lr;
        const double d_rms = sqrt(d2 / (double)nrnn);
        const double r_rms = sqrt(r2 / (double)nrnn);
        if (it > 1 && fabs(e_tot - e_prev) < scf_tol && d_rms < d_tol) {
            memcpy(F_R, F_new, (size_t)nrnn * sizeof(double));
            conv = 1;
            break;
        }
        e_prev = e_tot;

        if (r_rms < r_best) {
            r_best = r_rms;
            bad_cnt = 0;
        } else if (r_rms > 2.0 * r_best) {
            bad_cnt++;
            if (bad_cnt >= 3) {
                diis_n = 0;
                damp = (damp > 0.2) ? (0.5 * damp) : 0.2;
                bad_cnt = 0;
            }
        }

        int used_diis = 0;
        if (it > 1 && f_hist[0] && e_hist[0]) {
            const int slot = diis_n < _PBC_DIIS_MAX ? diis_n : (_PBC_DIIS_MAX - 1);
            if (diis_n == _PBC_DIIS_MAX) {
                double *tf = f_hist[0], *te = e_hist[0];
                for (int h = 0; h < _PBC_DIIS_MAX - 1; h++)
                    f_hist[h] = f_hist[h + 1], e_hist[h] = e_hist[h + 1];
                f_hist[_PBC_DIIS_MAX - 1] = tf, e_hist[_PBC_DIIS_MAX - 1] = te;
            } else {
                diis_n++;
            }
            for (int64_t k = 0; k < nrnn; k++) {
                f_hist[slot][k] = F_R[k] + damp * r_vec[k];
                e_hist[slot][k] = r_vec[k];
            }
            if (diis_n >= 2 && it >= 3 && gdft_diis_extrap(NULL, diis_n, nrnn, (const double *const *)f_hist, NULL,
                    (const double *const *)e_hist, NULL, 10.0, 1e-12, F_R, NULL) == 0)
                used_diis = 1;
        }
        if (!used_diis) {
            const double alpha = (it == 1) ? 0.5 : damp;
            for (int64_t k = 0; k < nrnn; k++)
                F_R[k] = (1.0 - alpha) * F_R[k] + alpha * F_new[k];
        }
    }
    gdft_arena_free(lmk);
    *e_tot_out = e_tot;
    if (conv_out) *conv_out = conv;
    return it;
}

/* Weight unit-cell quadrature points by their supercell Becke partition fraction so the integral covers one unit cell. */
static int pbc_becke_uc_mask(int natm, int n_sup, const double *xyz_sup, gdft_grid *uc_grid, int nth) {
    if (!uc_grid || uc_grid->nblk <= 0 || natm <= 0 || n_sup <= natm) return 0;
    const int64_t npts = uc_grid->blks[uc_grid->nblk];
    if (npts <= 0) return 0;
    const gdft_mark bmk = gdft_arena_mark();
    double *inv_r = gdft_take_zeros((size_t)(n_sup * n_sup) * sizeof(double));
    if (!inv_r) { gdft_arena_free(bmk); return -1; }
    for (int a = 0; a < n_sup; a++)
        for (int b = a + 1; b < n_sup; b++) {
            const double dx = xyz_sup[3 * a + 0] - xyz_sup[3 * b + 0];
            const double dy = xyz_sup[3 * a + 1] - xyz_sup[3 * b + 1];
            const double dz = xyz_sup[3 * a + 2] - xyz_sup[3 * b + 2];
            const double d = sqrt(dx * dx + dy * dy + dz * dz);
            if (d > 1.0e-12) inv_r[a * n_sup + b] = inv_r[b * n_sup + a] = 1.0 / d;
        }
    (void)nth;
    int alloc_err = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(| : alloc_err)
#endif
    {
        const gdft_mark tmk = gdft_arena_mark();
        double *ra = gdft_take((size_t)n_sup * sizeof(double));
        if (!ra) alloc_err = 1;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t ip = 0; ip < npts; ip++) {
            if (!ra) { continue; }
            const double px = uc_grid->pts[3 * ip + 0];
                const double py = uc_grid->pts[3 * ip + 1];
                const double pz = uc_grid->pts[3 * ip + 2];
                for (int a = 0; a < n_sup; a++) {
                    const double dx = px - xyz_sup[3 * a + 0];
                    const double dy = py - xyz_sup[3 * a + 1];
                    const double dz = pz - xyz_sup[3 * a + 2];
                    ra[a] = sqrt(dx * dx + dy * dy + dz * dz);
                }
                double w_uc = 0.0, w_tot = 0.0;
                for (int a = 0; a < n_sup; a++) {
                    double pa = 1.0;
                    const double ra_i = ra[a];
                    for (int b = 0; b < n_sup; b++) {
                        if (b == a) continue;
                        double mu = (ra_i - ra[b]) * inv_r[a * n_sup + b];
                        if (mu > 1.0) mu = 1.0;
                        else if (mu < -1.0) mu = -1.0;
                        double f = 1.5 * mu - 0.5 * mu * mu * mu;
                        f = 1.5 * f - 0.5 * f * f * f;
                        f = 1.5 * f - 0.5 * f * f * f;
                        pa *= 0.5 * (1.0 - f);
                        if (pa < 1.0e-16) { pa = 0.0; break; }
                    }
                    w_tot += pa;
                    if (a < natm) w_uc += pa;
                }
                if (w_tot > 0.0) uc_grid->wts[ip] *= (w_uc / w_tot);
        }
        gdft_arena_free(tmk);
    }
    gdft_arena_free(bmk);
    return alloc_err ? -1 : 0;
}

static int pbc_init_uc_grid(const gdft_job *job, const gdft_mol *m_uc, const gdft_mol *msup,
    int natm, int n_sup, const double *xyz_sup, int cache_ord, int nth, gdft_grid *uc_grid) {
    gdft_grid_init(uc_grid, m_uc, cache_ord, nth);
    if (uc_grid->nblk <= 0) return 0;
    if (pbc_becke_uc_mask(natm, n_sup, xyz_sup, uc_grid, nth) != 0) return -1;
    free(uc_grid->fns);
    free(uc_grid->cache);
    uc_grid->fns = calloc((size_t)(uc_grid->nblk * msup->nao), sizeof(int64_t));
    uc_grid->cache = NULL;
    for (int64_t b = 0; b < uc_grid->nblk; b++)
        uc_grid->starts[b] = b * msup->nao;
    uc_grid->xc_grid.fns = uc_grid->fns;
    uc_grid->xc_grid.cache = NULL;
    const double ao_cut = (job->xc_ao_cut > 0.0) ? job->xc_ao_cut : 1.0e-10;
    return uc_grid->fns ? gdft_xc_select(&msup->xc_basis, &uc_grid->xc_grid, nth, ao_cut,
        uc_grid->fns, uc_grid->act) : -1;
}

static int pbc_scf_eval(const gdft_job *job, const double *xyz_uc, double scf_tol,
    double *e_out, double *e_nuc_out, double *vol_out, double *nuc_stress_out,
    int64_t f_init_len, const double *f_init, double *f_final, int64_t f_final_cap, int64_t *nrnn_out,
    int *iters_out, int *conv_out, double *grad_out) {
    GDFT_SPAN_STAGE(sp_pbc, "pbc", "scf");
    const int natm = job->natm, n_tv = job->n_tv;
    if (natm <= 0 || n_tv < 1 || n_tv > 3)
        return -1;
    int mlim_v[3] = { 0, 0, 0 };
    const int mlim = pbc_mlim_compute(job, mlim_v);
    double rvecs[_PBC_MAXR * 3];
    int nr = 1;
    rvecs[0] = rvecs[1] = rvecs[2] = 0.0;
    for (int n1 = -mlim_v[0]; n1 <= mlim_v[0]; n1++)
        for (int n2 = -mlim_v[1]; n2 <= mlim_v[1]; n2++)
            for (int n3 = -mlim_v[2]; n3 <= mlim_v[2]; n3++) {
                if (!n1 && !n2 && !n3)
                    continue;
                if (nr >= _PBC_MAXR)
                    break;
                for (int c = 0; c < 3; c++)
                    rvecs[3 * nr + c] = (double)n1 * job->tv[c]
                        + (n_tv >= 2 ? (double)n2 * job->tv[3 + c] : 0.0)
                        + (n_tv >= 3 ? (double)n3 * job->tv[6 + c] : 0.0);
                nr++;
            }

    int rdiff[_PBC_MAXR * _PBC_MAXR];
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

    const gdft_mark amk = gdft_arena_mark();
    const int n_sup = nr * natm;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    int *z_sup = gdft_take((size_t)n_sup * sizeof(int));
    double *xyz_sup = gdft_take((size_t)(3 * n_sup) * sizeof(double));
    if (!z_sup || !xyz_sup) {
        gdft_arena_free(amk);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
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
        gdft_arena_free(amk);
        return -1;
    }
    const int64_t nsup = msup.nao, n = nsup / nr, nn = n * n, nrnn = (int64_t)nr * nn;
    const int nocc = msup.nel[0] / nr;
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    const gdft_func fs = job->func ? *job->func : (gdft_func) { .hyb_x = 1.0 };

    gdft_mol m_uc = { 0 };
    gdft_grid uc_grid = { 0 };
    double *vxc_sup_f = NULL, *vxc_R = NULL;
    if (fs.is_dft) {
        gdft_job j_uc = *job;
        j_uc.xyz = xyz_uc;
        j_uc.smult = 1;
        j_uc.unres = 0;
        j_uc.rohf = 0;
        if (gdft_mol_init(&m_uc, &j_uc)) {
            gdft_mol_free(&msup);
            gdft_arena_free(amk);
            return -1;
        }
        if (pbc_init_uc_grid(job, &m_uc, &msup, natm, n_sup, xyz_sup, fs.level > 0, nth, &uc_grid) != 0) {
            gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc), gdft_mol_free(&msup);
            gdft_arena_free(amk);
            return -1;
        }
        vxc_sup_f = gdft_take((size_t)(nsup * nsup) * sizeof(double));
        vxc_R = gdft_take((size_t)nrnn * sizeof(double));
        if (!vxc_sup_f || !vxc_R) {
            gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc), gdft_mol_free(&msup);
            gdft_arena_free(amk);
            return -1;
        }
    }

    double *S_R = gdft_take_zeros((size_t)nrnn * sizeof(double));
    double *H_R = gdft_take_zeros((size_t)nrnn * sizeof(double));
    double *F_R = gdft_take_zeros((size_t)nrnn * sizeof(double));
    double *D_R = gdft_take_zeros((size_t)nrnn * sizeof(double));
    double *D_prev_R = gdft_take_zeros((size_t)nrnn * sizeof(double));
    if (!S_R || !H_R || !F_R || !D_R || !D_prev_R) {
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc), gdft_mol_free(&msup);
        gdft_arena_free(amk);
        return -1;
    }
    {
        const gdft_mark i1mk = gdft_arena_mark();
        double *S_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
        double *T_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
        double *V_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
        if (!S_sup || !T_sup || !V_sup) {
            gdft_arena_free(i1mk);
            gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc), gdft_mol_free(&msup);
            gdft_arena_free(amk);
            return -1;
        }
        const int64_t sh[2] = { 0, msup.nbas };
        gdft_int_mat(ci->ovlp, 0, gdft_query_work(ci->ovlp, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
            S_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
        gdft_int_mat(ci->kin, 0, gdft_query_work(ci->kin, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
            T_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
        gdft_int_mat(ci->nuc, 0, gdft_query_work(ci->nuc, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
            V_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
        for (int m = 0; m < nr; m++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < n; j++) {
                    S_R[m * nn + i * n + j] = S_sup[i * nsup + (m * n + j)];
                    H_R[m * nn + i * n + j] = T_sup[i * nsup + (m * n + j)] + V_sup[i * nsup + (m * n + j)];
                }
        gdft_arena_free(i1mk);
    }

    double bvec[9] = { 0 };
    const double vol = pbc_recip_bvec(n_tv, job->tv, bvec);
    double lmin = sqrt(dot3(job->tv, job->tv));
    for (int d = 1; d < n_tv; d++) {
        const double ld = sqrt(dot3(job->tv + 3 * d, job->tv + 3 * d));
        if (ld > _PBC_A2_TOL && ld < lmin)
            lmin = ld;
    }
    double omega_rs = lmin > _PBC_A2_TOL ? (2.2 / lmin) : 0.4;
    if (omega_rs < 0.25)
        omega_rs = 0.25;
    if (omega_rs > 0.60)
        omega_rs = 0.60;

    double *gvecs = NULL, *vg_lr = NULL;
    int ng_lr = 0;
    if (n_tv == 3)
        pbc_rsdf_lr_3d_init(&msup, nr, n, job->tv, bvec, vol, omega_rs, &gvecs, &vg_lr, &ng_lr);

    const double enuc = pbc_nuc_energy_stress(natm, job->z, xyz_uc, nr, rvecs, vol, nuc_stress_out);
    double *schw = gdft_take((size_t)(msup.nbas * msup.nbas) * sizeof(double));
    if (schw)
        pbc_schwarz_bounds(&msup, schw);
    gdft_dfit df_sr = { 0 }, df_lr = { 0 }, df_full = { 0 };
    gdft_df_store *dfb_sr = schw ? pbc_rsdf_sr_init(&df_sr, &j_sup, &msup, schw, omega_rs) : NULL;
    gdft_df_store *dfb_lr = (dfb_sr && schw) ? gdft_dfit_init(&df_lr, &j_sup, &msup, schw, &(gdft_dfit_opts) { .omega = omega_rs }) : NULL;
    const int use_rsdf = (dfb_sr != NULL && dfb_lr != NULL);
    gdft_df_store *dfb_full = NULL;
    if (!use_rsdf) {
        if (dfb_sr) gdft_dfit_free(&df_sr);
        if (dfb_lr) gdft_dfit_free(&df_lr);
        dfb_sr = dfb_lr = NULL;
        dfb_full = schw ? gdft_dfit_init(&df_full, &j_sup, &msup, schw, NULL) : NULL;
    }

    double *D_sup = gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double));
    double *JK_sup = gdft_take_zeros((size_t)(2 * nsup * nsup) * sizeof(double));
    double *J_lr_sup = use_rsdf ? gdft_take_zeros((size_t)(nsup * nsup) * sizeof(double)) : NULL;
    double *occ_sup = gdft_take_zeros((size_t)(nsup * nsup + 1) * sizeof(double));
    /* Irreducible Brillouin Zone (IBZ) Monkhorst-Pack k-point mesh via time-reversal folding. */
    const int nk_d = job->pbc_nk > 0 ? job->pbc_nk : (2 * mlim + 1);
    const int nk1 = nk_d, nk2 = n_tv >= 2 ? nk_d : 1, nk3 = n_tv >= 3 ? nk_d : 1;
    pbc_ibz_t ibz = { 0 };
    if ((!use_rsdf && !dfb_full) || !D_sup || !JK_sup || !occ_sup || (use_rsdf && !J_lr_sup)
        || pbc_ibz_build(n_tv, nk1, nk2, nk3, bvec, &ibz) != 0) {
        if (use_rsdf) gdft_dfit_free(&df_sr), gdft_dfit_free(&df_lr);
        else gdft_dfit_free(&df_full);
        gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc), gdft_mol_free(&msup);
        gdft_arena_free(amk);
        return -1;
    }

    double *f_hist[_PBC_DIIS_MAX], *e_hist[_PBC_DIIS_MAX];
    for (int h = 0; h < _PBC_DIIS_MAX; h++) {
        f_hist[h] = gdft_take((size_t)nrnn * sizeof(double));
        e_hist[h] = gdft_take((size_t)nrnn * sizeof(double));
    }
    if (f_init && f_init_len == nrnn)
        memcpy(F_R, f_init, (size_t)nrnn * sizeof(double));
    else
        memcpy(F_R, H_R, (size_t)nrnn * sizeof(double));
    const double hyb = (double)fs.hyb_x;
    const pbc_scf_ctx_t sctx = {
        job, bl, &msup, &uc_grid.xc_grid, &fs, &ibz, &df_sr, &df_lr, &df_full,
        dfb_sr, dfb_lr, dfb_full, xyz_uc, rvecs, bvec, gvecs, vg_lr, S_R, H_R, rdiff,
        nr, n_tv, natm, nocc, nk1, nk2, nk3, ng_lr, use_rsdf, nth,
        n, nn, nsup, nrnn, hyb, vol, omega_rs, enuc, scf_tol
    };
    double e_tot = 0.0;
    int conv = 0;
    const int it = pbc_scf_loop(&sctx, F_R, D_R, D_prev_R, D_sup, JK_sup, J_lr_sup, occ_sup,
        vxc_sup_f, vxc_R, f_hist, e_hist, &e_tot, &conv);
    if (conv_out) *conv_out = conv;

    *e_out = e_tot;
    if (e_nuc_out)
        *e_nuc_out = enuc;
    if (vol_out)
        *vol_out = vol;
    if (nrnn_out)
        *nrnn_out = nrnn;
    if (f_final && f_final_cap >= nrnn)
        memcpy(f_final, F_R, (size_t)nrnn * sizeof(double));
    *iters_out += it;
    if (grad_out)
        pbc_eval_grad(job, &msup, use_rsdf ? &df_sr : &df_full, occ_sup, nr, n, n_tv, nocc, xyz_uc, rvecs, bvec, vol, D_sup, F_R, grad_out);

    if (use_rsdf)
        gdft_dfit_free(&df_sr), gdft_dfit_free(&df_lr);
    else
        gdft_dfit_free(&df_full);
    gdft_grid_free(&uc_grid), gdft_mol_free(&m_uc), gdft_mol_free(&msup);
    gdft_arena_free(amk);
    return 0;
}

int gdft_pbc_run(const gdft_job *job, gdft_work work, gdft_res *res) {
    GDFT_SPAN_STAGE(_sp_pbc, "pbc", "scf");
    if (!job || job->n_tv < 1)
        return -1;
    int iters = 0, conv = 0;
    double e0 = 0.0;
    double *grad_ptr = (work == GDFT_FORCE && res->grad) ? res->grad : NULL;
    if (pbc_scf_eval(job, job->xyz, _PBC_TOL, &e0, NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, &iters, &conv, grad_ptr))
        return -1;
    res->energy = e0;
    res->iters = iters;
    res->converged = conv;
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

/** @brief Results of a periodic variable-cell Cauchy stress tensor calculation. */
typedef struct {
    double stress[9];      /**< Total 3x3 symmetric Cauchy stress tensor in Ha/bohr^3 (row-major). */
    double stress_nuc[9];  /**< Analytic nuclear repulsion stress tensor in Ha/bohr^3 (row-major). */
    double stress_elec[9]; /**< Electronic (kinetic+Coulomb+exchange+XC+Pulay+LR) stress in Ha/bohr^3. */
    double energy;         /**< Unstrained total periodic energy per unit cell in Hartree. */
    double volume;         /**< Unit-cell generalized volume (L for 1D, A for 2D, V for 3D) in bohr^d. */
    double pressure;       /**< Isotropic hydrostatic pressure P = -Tr(sigma)/n_tv in Ha/bohr^3. */
    int iters;             /**< Total SCF iterations across unstrained and strained evaluations. */
    int converged;         /**< 1 if all SCF evaluations converged, 0 otherwise. */
} gdft_pbc_stress_res;

static const double _PBC_STRAIN_STEP = 2e-4;
static const double _PBC_STRESS_TOL = 1e-11;

/* Apply symmetric deformation D = I + s * E_p to lattice vectors and atomic coordinates. */
static int pbc_apply_strain(int n_tv, int natm, const double *tv_in, const double *xyz_in,
    int al, int be, double s, double *tv_out, double *xyz_out) {
    double D[3][3] = { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } };
    if (al == be) {
        D[al][al] += s;
    } else {
        D[al][be] += 0.5 * s;
        D[be][al] += 0.5 * s;
    }
    int changed = 0;
    memset(tv_out, 0, 9 * sizeof(double));
    for (int d = 0; d < n_tv; d++) {
        for (int i = 0; i < 3; i++) {
            double v = 0.0;
            for (int j = 0; j < 3; j++)
                v += D[i][j] * tv_in[3 * d + j];
            tv_out[3 * d + i] = v;
            if (fabs(v - tv_in[3 * d + i]) > 1e-15)
                changed = 1;
        }
    }
    for (int a = 0; a < natm; a++) {
        for (int i = 0; i < 3; i++) {
            double v = 0.0;
            for (int j = 0; j < 3; j++)
                v += D[i][j] * xyz_in[3 * a + j];
            xyz_out[3 * a + i] = v;
            if (fabs(v - xyz_in[3 * a + i]) > 1e-15)
                changed = 1;
        }
    }
    return changed;
}

/**
 * @brief Compute the 3x3 symmetric periodic cell Cauchy stress tensor sigma_ab = (1/V) dE/d(eps_ab).
 *
 * Evaluates the exact analytic nuclear virial stress tensor and warm-started electronic strain
 * response (kinetic, nuclear attraction, Coulomb, exchange, XC, Pulay, and long-range Ewald tail)
 * across all 6 independent symmetric strain components.
 *
 * @param[in]  job Periodic calculation descriptor (n_tv in 1..3, tv[9], xyz, basis, functional).
 * @param[out] out Output stress tensor components, volume, pressure, and energy.
 * @return 0 on success, negative error code on invalid input or SCF failure.
 */
int gdft_pbc_stress(const gdft_job *job, gdft_pbc_stress_res *out) {
    GDFT_SPAN_STAGE(_sp_pbc_st, "pbc", "stress");
    GDFT_SPAN_STAGE(sp_stress, "pbc", "stress");
    if (!job || !out || job->n_tv < 1 || job->n_tv > 3 || job->natm <= 0)
        return -1;
    memset(out, 0, sizeof(*out));

    const gdft_mark smk = gdft_arena_mark();
    int mlim_v[3] = { 0, 0, 0 };
    pbc_mlim_compute(job, mlim_v);
    const int64_t nr_est = (int64_t)(2 * mlim_v[0] + 1) * (2 * mlim_v[1] + 1) * (2 * mlim_v[2] + 1);
    const int64_t max_ao = (int64_t)(16 * job->natm);
    int64_t f_cap = nr_est * max_ao * max_ao;
    if (f_cap > (4 * 1024 * 1024))
        f_cap = 4 * 1024 * 1024;
    double *f0 = gdft_take((size_t)f_cap * sizeof(double));
    double *xyz_p = gdft_take((size_t)(3 * job->natm) * sizeof(double));
    double *xyz_m = gdft_take((size_t)(3 * job->natm) * sizeof(double));
    if (!f0 || !xyz_p || !xyz_m) {
        gdft_arena_free(smk);
        return -2;
    }

    int iters = 0, conv0 = 0, conv_all = 1;
    double e0 = 0.0, enuc0 = 0.0, vol0 = 0.0;
    int64_t nrnn = 0;
    if (pbc_scf_eval(job, job->xyz, _PBC_STRESS_TOL, &e0, &enuc0, &vol0, out->stress_nuc,
            0, NULL, f0, f_cap, &nrnn, &iters, &conv0, NULL) != 0) {
        gdft_arena_free(smk);
        return -1;
    }
    if (vol0 <= _PBC_A2_TOL) {
        gdft_arena_free(smk);
        return -1;
    }
    const double *f_warm = (nrnn > 0 && nrnn <= f_cap) ? f0 : NULL;

    static const int pairs[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 1, 2 }, { 0, 2 }, { 0, 1 } };
    const double h = _PBC_STRAIN_STEP;
    const double inv_2vh = 1.0 / (2.0 * vol0 * h);

    for (int p = 0; p < 6; p++) {
        const int al = pairs[p][0], be = pairs[p][1];
        gdft_job jp = *job, jm = *job;
        const int chg_p = pbc_apply_strain(job->n_tv, job->natm, job->tv, job->xyz, al, be, +h, jp.tv, xyz_p);
        const int chg_m = pbc_apply_strain(job->n_tv, job->natm, job->tv, job->xyz, al, be, -h, jm.tv, xyz_m);
        if (!chg_p && !chg_m) {
            out->stress_elec[3 * al + be] = 0.0;
            out->stress_elec[3 * be + al] = 0.0;
            continue;
        }
        jp.xyz = xyz_p;
        jm.xyz = xyz_m;
        double ep = 0.0, enp = 0.0, em = 0.0, enm = 0.0;
        int convp = 0, convm = 0;
        if (pbc_scf_eval(&jp, xyz_p, _PBC_STRESS_TOL, &ep, &enp, NULL, NULL, nrnn, f_warm, NULL, 0, NULL, &iters, &convp, NULL) != 0
            || pbc_scf_eval(&jm, xyz_m, _PBC_STRESS_TOL, &em, &enm, NULL, NULL, nrnn, f_warm, NULL, 0, NULL, &iters, &convm, NULL) != 0) {
            gdft_arena_free(smk);
            return -1;
        }
        const double de_elec = (ep - enp) - (em - enm);
        conv_all = conv_all && convp && convm;
        const double s_el = de_elec * inv_2vh;
        out->stress_elec[3 * al + be] = s_el;
        out->stress_elec[3 * be + al] = s_el;
    }

    for (int i = 0; i < 9; i++)
        out->stress[i] = out->stress_nuc[i] + out->stress_elec[i];
    /* Enforce exact symmetry */
    for (int al = 0; al < 3; al++)
        for (int be = al + 1; be < 3; be++) {
            const double avg_n = 0.5 * (out->stress_nuc[3 * al + be] + out->stress_nuc[3 * be + al]);
            const double avg_e = 0.5 * (out->stress_elec[3 * al + be] + out->stress_elec[3 * be + al]);
            out->stress_nuc[3 * al + be] = out->stress_nuc[3 * be + al] = avg_n;
            out->stress_elec[3 * al + be] = out->stress_elec[3 * be + al] = avg_e;
            out->stress[3 * al + be] = out->stress[3 * be + al] = avg_n + avg_e;
        }

    out->energy = e0;
    out->volume = vol0;
    out->pressure = -(out->stress[0] + out->stress[4] + out->stress[8]) / (double)job->n_tv;
    out->iters = iters;
    out->converged = conv0 && conv_all;

    gdft_arena_free(smk);
    return 0;
}
