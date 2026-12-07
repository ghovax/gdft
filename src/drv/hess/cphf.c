#include "gdft/gdft_gpu.h"
#include "gdft/gdft_bcsr.h"
#include "gdft/gdft_la.h"
#include "gdft/gdft_sym.h"
/* Coupled-perturbed Hartree-Fock and Kohn-Sham equations of the nuclear and electric-field perturbations, and the
 * Hessian, dipole derivatives and polarizability they complete.
 * Response cap and residual tolerance: job->cphf_maxit caps the Krylov restarts (non-positive keeps CPHF_MAXIT
 * below) and job->cphf_conv overrides CPHF_ERR (non-positive keeps it); a solve whose residual stays above
 * _CPHF_RES_SLOP times the resolved tolerance when the subspace restarts are exhausted returns -1, so the
 * Hessian/polarizability caller fails loudly like Gaussian. The Grid leg refines the quadrature through
 * the grid the caller builds at job->grid_lvl (gdft_grid_init_job), which the Hessian and polarizability paths
 * already honor. */
#include "../../../include/gdft/gdft_pg.h"
#include "gdft_arena.h"
#include "hess.h"

/* trial vectors of one response build, and Krylov iterations before the solve gives up */
enum { CPHF_BATCH = 64,
    CPHF_TK = 32,
    CPHF_MAXIT = 80,
    _CPHF_RES_SLOP = 10 };
/* preconditioned residual at convergence in float64 for sub-0.05 cm-1 harmonic frequencies */
static const double CPHF_ERR = 1e-9;
/* correlated derivatives are first order in CPHF response error: 1e-11 eliminates mode drift */
static const double CPHF_CORR_ERR = 1e-11;
/* directions below this share of the target or of the largest singular value are dropped */
static const double DIR_FLR = 0.25, RANK_FLR = 1e-13;
/* bytes of the Krylov basis and its products */
static const double KRYLOV_BYTES = 1e9;

typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    int ns;
    int maxit;
    int64_t batch; /* Krylov restart cap resolved from job->cphf_maxit in cphf_init */
    double err; /* residual tolerance resolved from job->cphf_conv in cphf_init */
    int64_t n, nmo, dim; /* dim: occupied-virtual pairs of all sets */
    int64_t no[2], nv[2], off[3];
    double hyb, hyb_lr, *occ[2], *virt[2], *all[2], *gaps, *map;
    double *left, *right[2], *xc[2], *tmp;
    double *b_oo[2], *b_oa[2]; /* precomputed MO-basis DF factors (nfit, o, o) and (nfit, o, nmo) */
    double *sym, *coul, *ex;
    /* recycled Krylov subspace across sequential solve() calls on the same reference */
    int64_t rec_size, rec_cap;
    double *rec_basis, *rec_prod, *rec_red;
    int use_cosx;
    gdft_grid cosx_grid;
    gdft_cosx cosx;
    gdft_soao soao;
    int *mo_irr[2]; /* (nmo,) Abelian irrep index per MO for symmetry-blocked CPHF */
    int irr_pure;
    int irr_mul[8][8];
    int *pair_irr; /* (dim,) Abelian irrep of each (s, i, a) occupied-virtual pair */
    int64_t irr_cnt[8];
    int has_coarse_xc;
    int use_coarse_xc;
    int xc_only;
    gdft_grid coarse_grid;
    double *coarse_map;
} cphf_t;

static void cphf_free(cphf_t *c) {
    for (int s = 0; s < 2; s++) {
        free(c->occ[s]), free(c->virt[s]), free(c->all[s]), free(c->right[s]), free(c->xc[s]);
        gdft_big_free(c->b_oo[s]), gdft_big_free(c->b_oa[s]);
    }
    free(c->gaps), free(c->map), free(c->left), free(c->tmp), free(c->sym), free(c->coul), free(c->ex);
    free(c->rec_basis), free(c->rec_prod), free(c->rec_red);
    if (c->use_cosx) {
        gdft_cosx_free(&c->cosx);
        gdft_grid_free(&c->cosx_grid);
    }
    free(c->mo_irr[0]), free(c->mo_irr[1]), free(c->pair_irr);
    gdft_pg_soao_free(&c->soao);
    if (c->has_coarse_xc) {
        gdft_grid_free(&c->coarse_grid);
        free(c->coarse_map);
    }
}

static int cphf_init(cphf_t *c, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int64_t max_batch) {
    memset(c, 0, sizeof(*c));
    c->w = w, c->job = job, c->m = m, c->grid = grid, c->ns = m->nspin, c->n = w->n, c->nmo = w->nmo;
    c->maxit = job->cphf_maxit > 0 ? job->cphf_maxit : CPHF_MAXIT;
    c->err = job->cphf_conv > 0.0 ? job->cphf_conv : CPHF_ERR;
    c->batch = max_batch > 0 && max_batch < CPHF_BATCH ? max_batch : CPHF_BATCH;
    c->hyb = (double)job->func->hyb_x;
    c->hyb_lr = (double)job->func->hyb_lr;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n;
    int64_t most = 1;
    for (int s = 0; s < c->ns; s++) {
        c->no[s] = m->nel[s], c->nv[s] = nmo - c->no[s];
        c->off[s + 1] = c->off[s] + c->no[s] * c->nv[s];
        if (c->no[s] > most)
            most = c->no[s];
    }
    c->dim = c->off[c->ns];
    c->gaps = malloc((size_t)(c->dim + 1) * sizeof(double));
    c->left = malloc((size_t)(c->ns * c->batch * most * n) * sizeof(double));
    c->tmp = malloc((size_t)(3 * nn) * sizeof(double));
    c->sym = malloc((size_t)(c->batch * (c->ns + 1) * nn) * sizeof(double));
    c->coul = malloc((size_t)(c->batch * nn) * sizeof(double));
    c->ex = malloc((size_t)(c->ns * c->batch * nn) * sizeof(double));
    if (!c->gaps || !c->left || !c->tmp || !c->sym || !c->coul || !c->ex)
        return -1;
    const int want_sym = (gdft_job_sym_ok(job, m->natm) && n >= 8);
    const int want_cosx = (w->dfb && c->hyb != 0.0 && c->hyb_lr == 0.0 && w->df.pack);
    if (want_sym || want_cosx) {
        double *ovlp_s = calloc((size_t)nn, sizeof(double));
        if (ovlp_s) {
            const int64_t sh_rng[2] = { 0, m->nbas };
            const int64_t wk = gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
            gdft_int_mat(job->ci->ovlp, 0, wk, ovlp_s, m->ao_offs, sh_rng, sh_rng, 1, 1, n, n,
                m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
            if (want_sym) {
                gdft_pg_soao_build(m->natm, m->sym_z, m->xyz_f, m->nbas, m->bas, m->ao_offs, n, 0,
                    ovlp_s, job->bl, GDFT_PG_TOL, &c->soao);
                if (c->soao.nirr > 1 && c->soao.nirr <= 8) {
                    const int nirr = c->soao.nirr;
                    int mul_ok = 1;
                    for (int r1 = 0; r1 < nirr; r1++) {
                        for (int r2 = 0; r2 < nirr; r2++) {
                            int found = -1;
                            for (int r = 0; r < nirr; r++) {
                                int match = 1;
                                for (int g = 0; g < nirr; g++)
                                    if (c->soao.chi[r][g] != c->soao.chi[r1][g] * c->soao.chi[r2][g]) {
                                        match = 0;
                                        break;
                                    }
                                if (match) {
                                    found = r;
                                    break;
                                }
                            }
                            if (found < 0)
                                mul_ok = 0;
                            c->irr_mul[r1][r2] = found >= 0 ? found : 0;
                        }
                    }
                    double *sc_tmp = malloc((size_t)(n * nmo) * sizeof(double));
                    double *us_tmp = malloc((size_t)(n * nmo) * sizeof(double));
                    if (mul_ok && sc_tmp && us_tmp) {
                        int all_pure = 1;
                        for (int s = 0; s < c->ns; s++) {
                            c->mo_irr[s] = calloc((size_t)nmo, sizeof(int));
                            if (!c->mo_irr[s]) {
                                all_pure = 0;
                                continue;
                            }
                            job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, ovlp_s, n,
                                w->C_f + s * n * nmo, nmo, 0.0, sc_tmp, nmo);
                            job->bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, nmo, n, 1.0, c->soao.U_so, n,
                                sc_tmp, nmo, 0.0, us_tmp, nmo);
                            for (int64_t p = 0; p < nmo; p++) {
                                int best_r = 0;
                                double best_n2 = -1.0, tot_n2 = 0.0;
                                for (int r = 0; r < nirr; r++) {
                                    double n2 = 0.0;
                                    for (int64_t row = c->soao.blk_off[r]; row < c->soao.blk_off[r + 1]; row++) {
                                        const double v = us_tmp[row * nmo + p];
                                        n2 += v * v;
                                    }
                                    tot_n2 += n2;
                                    if (n2 > best_n2) {
                                        best_n2 = n2;
                                        best_r = r;
                                    }
                                }
                                if (tot_n2 <= 0.0 || best_n2 < 0.999 * tot_n2)
                                    all_pure = 0;
                                c->mo_irr[s][p] = best_r;
                            }
                        }
                        if (all_pure && c->dim > 0) {
                            c->pair_irr = malloc((size_t)c->dim * sizeof(int));
                            if (c->pair_irr) {
                                for (int s = 0; s < c->ns; s++) {
                                    const int64_t o = c->no[s], v = c->nv[s];
                                    for (int64_t i = 0; i < o; i++) {
                                        const int ri = c->mo_irr[s][i];
                                        for (int64_t a = 0; a < v; a++) {
                                            const int pr = c->irr_mul[ri][c->mo_irr[s][o + a]];
                                            c->pair_irr[c->off[s] + i * v + a] = pr;
                                            c->irr_cnt[pr]++;
                                        }
                                    }
                                }
                                c->irr_pure = 1;
                            }
                        }
                    }
                    free(sc_tmp);
                    free(us_tmp);
                }
            }
            if (want_cosx) {
                gdft_grid_cosx_init(&c->cosx_grid, m, job->nthreads);
                if (!gdft_cosx_init(&c->cosx, job->bl, job->ci, &m->xc_basis, &c->cosx_grid.xc_grid,
                        m->atm, m->natm, m->bas, m->nbas, m->env, m->ao_offs, w->schwarz, ovlp_s,
                        job->nthreads, gdft_cosx_pair_tol(job)))
                    c->use_cosx = 1;
                else
                    gdft_grid_free(&c->cosx_grid);
            }
            free(ovlp_s);
        }
    }
    for (int s = 0; s < c->ns; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        c->occ[s] = malloc((size_t)(n * o + 1) * sizeof(double));
        c->virt[s] = malloc((size_t)(n * v + 1) * sizeof(double));
        c->all[s] = malloc((size_t)(n * nmo) * sizeof(double));
        c->right[s] = malloc((size_t)(c->batch * n * o + 1) * sizeof(double));
        c->xc[s] = malloc((size_t)(c->batch * o * n + 1) * sizeof(double));
        if (!c->occ[s] || !c->virt[s] || !c->all[s] || !c->right[s] || !c->xc[s])
            return -1;
        memcpy(c->all[s], w->C_f + s * n * nmo, (size_t)(n * nmo) * sizeof(double));
        for (int64_t r = 0; r < n; r++) {
            memcpy(c->occ[s] + r * o, c->all[s] + r * nmo, (size_t)o * sizeof(double));
            memcpy(c->virt[s] + r * v, c->all[s] + r * nmo + o, (size_t)v * sizeof(double));
        }
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                c->gaps[c->off[s] + i * v + a] = (double)(w->eps[s * n + o + a] - w->eps[s * n + i]);
        const int64_t nfit = w->dfb ? w->df.mf.nfit : 0;
        const size_t boa_bytes = (size_t)nfit * (size_t)o * (size_t)nmo * sizeof(double);
        const size_t boa_cap = (job->nthreads >= 16 ? (size_t)4u : (size_t)1u) << 30;
        if (c->hyb != 0.0 && nfit > 0 && o > 0 && boa_bytes <= boa_cap) {
            c->b_oo[s] = gdft_big_alloc((size_t)nfit * (size_t)o * (size_t)o * sizeof(double));
            c->b_oa[s] = gdft_big_alloc(boa_bytes);
            if (c->b_oo[s] && c->b_oa[s]) {
                const gdft_blas *bl = job->bl;
                const int nth = job->nthreads;
                const int par_b = (nth > 1 && nfit > 1);
                const int sv = (par_b && bl->get_threads) ? bl->get_threads() : 0;
                if (par_b && bl->set_threads)
                    bl->set_threads(1);
                const int64_t qb = 8;
#pragma omp parallel num_threads(nth) if (par_b)
                {
                    const gdft_mark pm = gdft_arena_mark();
                    double *half = gdft_take((size_t)(qb * n * o) * sizeof(double));
#pragma omp for schedule(static)
                    for (int64_t q0 = 0; q0 < nfit; q0 += qb) {
                        const int64_t qn = (nfit - q0) < qb ? (nfit - q0) : qb;
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, qn * n, o, n, 1.0, w->dfb + q0 * nn, n, c->occ[s], o,
                            0.0, half, o);
                        for (int64_t k = 0; k < qn; k++) {
                            const int64_t q = q0 + k;
                            double *boa_q = c->b_oa[s] + q * o * nmo;
                            double *boo_q = c->b_oo[s] + q * o * o;
                            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, nmo, n, 1.0, half + k * n * o, o, c->all[s], nmo,
                                0.0, boa_q, nmo);
                            for (int64_t i = 0; i < o; i++)
                                memcpy(boo_q + i * o, boa_q + i * nmo, (size_t)o * sizeof(double));
                        }
                    }
                    gdft_arena_free(pm);
                }
                if (par_b && bl->set_threads && sv > 0)
                    bl->set_threads(sv);
            } else {
                gdft_big_free(c->b_oo[s]), gdft_big_free(c->b_oa[s]);
                c->b_oo[s] = NULL, c->b_oa[s] = NULL;
            }
        }
    }
    if (!job->func->is_dft)
        return 0;
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int nc = job->func->level == 2 ? 5 : (job->func->level ? 4 : 1);
    double *rho = malloc((size_t)(8 * np) * sizeof(double));
    c->map = malloc((size_t)(c->ns * nc * c->ns * nc * np) * sizeof(double));
    td_kern k = { 0 };
    int status = !rho || !c->map || td_xc_ground(w, job, m, grid, rho, rho + 2 * np, &k);
    if (!status)
        status = td_kern_map(&k, rho + 2 * np, np, nc, c->ns, 1.0, job->nthreads, c->map);
    td_kern_free(&k);
    free(rho);
    /* Two-grid defect-correction CPKS cost model:
     * Direct fine-grid solve costs ~K_ITER * nrhs * N_fine XC evaluations;
     * Two-grid solve costs ~K_SETUP * N_coarse (grid build + ground kernel)
     * + (K_ITER + K_DC) * nrhs * N_coarse + K_DC * nrhs * N_fine.
     * For hybrids (J/K-dominated), only UltraFine/SuperFine (grid_lvl >= 3) provides enough
     * grid compression to amortize setup; for pure DFT (XC-dominated), Fine grid also qualifies
     * once max_batch is large enough. */
    enum { C2F_K_ITER = 6, C2F_K_DC = 2, C2F_K_SETUP = 4, C2F_MIN_RHS_HYB = 9, C2F_MIN_RHS_PURE = 18 };
    const int is_hyb = (job->func->hyb_x != 0.0 || job->func->hyb_lr != 0.0);
    const int want_c2f = (job->grid_lvl >= 3 && max_batch >= C2F_MIN_RHS_HYB)
        || (!is_hyb && job->grid_lvl != 1 && max_batch >= C2F_MIN_RHS_PURE);
    if (!status && want_c2f) {
        gdft_grid_init_lvl(&c->coarse_grid, m, 1, job->func->level > 0 ? 1 : 0, job->nthreads);
        const int64_t npc = c->coarse_grid.xc_grid.blks[c->coarse_grid.xc_grid.nblk];
        const int64_t rhs_n = max_batch > 1 ? max_batch : 1;
        const int64_t lhs_cost = npc * ((C2F_K_ITER + C2F_K_DC) * rhs_n + C2F_K_SETUP);
        const int64_t rhs_save = (C2F_K_ITER - C2F_K_DC) * rhs_n * np;
        if (npc > 0 && lhs_cost < rhs_save) {
            double *rhoc = malloc((size_t)(8 * npc) * sizeof(double));
            c->coarse_map = malloc((size_t)(c->ns * nc * c->ns * nc * npc) * sizeof(double));
            td_kern kc = { 0 };
            int cst = !rhoc || !c->coarse_map || td_xc_ground(w, job, m, &c->coarse_grid, rhoc, rhoc + 2 * npc, &kc);
            if (!cst)
                cst = td_kern_map(&kc, rhoc + 2 * npc, npc, nc, c->ns, 1.0, job->nthreads, c->coarse_map);
            td_kern_free(&kc);
            free(rhoc);
            if (!cst) {
                c->has_coarse_xc = 1;
            } else {
                gdft_grid_free(&c->coarse_grid);
                free(c->coarse_map);
                c->coarse_map = NULL;
            }
        } else {
            gdft_grid_free(&c->coarse_grid);
        }
    }
    return status ? -1 : 0;
}

/* MO-hybrid DF exchange response for Krylov iterations (ao_out == NULL):
 * Subtracts hyb * (C_o^T (K[D_k] + K[D_k]^T) C_all) directly into out_s (len, o, nmo) using
 * precomputed b_oo (nfit, o, o) and b_oa (nfit, o, nmo), avoiding repeated AO half-transforms of C_occ
 * and forming full (n, n) AO exchange matrices. */
static int cphf_ex_mo(const cphf_t *c, int s, int64_t len, const double *rot_s, const double *left_s, double *out_s) {
    const gdft_blas *bl = c->job->bl;
    const gdft_wfn *w = c->w;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n, o = c->no[s];
    const int64_t nfit = w->df.mf.nfit;
    const int nth = c->job->nthreads > 1 ? c->job->nthreads : 1;
    const int64_t lo = len * o, lon = lo * n, lom = lo * nmo;
    const gdft_mark am = gdft_arena_mark();
    double *v_parts = gdft_take_zeros((size_t)nth * (size_t)lon * sizeof(double));
    double *t2_parts = gdft_take_zeros((size_t)nth * (size_t)lom * sizeof(double));
    if (!v_parts || !t2_parts) {
        gdft_arena_free(am);
        return -1;
    }
    const int par_m = (nth > 1 && nfit > 1);
    const int sv = (par_m && bl->get_threads) ? bl->get_threads() : 0;
    if (par_m && bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth) if (par_m)
    {
        #ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *w_blk = gdft_take((size_t)lon * sizeof(double));
        double *m_blk = gdft_take((size_t)(o * lo) * sizeof(double));
        double *v_loc = v_parts + (size_t)tid * (size_t)lon;
        double *t2_loc = t2_parts + (size_t)tid * (size_t)lom;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            const double *boo_q = c->b_oo[s] + q * o * o;
            const double *boa_q = c->b_oa[s] + q * o * nmo;
            /* T1: W_k[i, sigma] = sum_j B^q_{ij} left_k[j, sigma]; V_all += W_blk @ B^q */
            for (int64_t k = 0; k < len; k++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, n, o, 1.0, boo_q, o, left_s + k * o * n, n, 0.0,
                    w_blk + k * o * n, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, lo, n, n, 1.0, w_blk, n, w->dfb + q * nn, n, 1.0, v_loc, n);
            /* T2 (pure MO): M_k[i, j] = sum_p B^q_{ip} rot_k[j, p]; T2_k += M_k @ B^q_{jp} */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, lo, nmo, 1.0, boa_q, nmo, rot_s, nmo, 0.0, m_blk, lo);
            for (int64_t k = 0; k < len; k++)
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, o, 1.0, m_blk + k * o, lo, boa_q, nmo, 1.0,
                    t2_loc + k * o * nmo, nmo);
        }
        gdft_arena_free(tm);
    }
    if (par_m && bl->set_threads && sv > 0)
        bl->set_threads(sv);

    /* Reduce v_parts -> v_parts[0] and t2_parts -> t2_parts[0], then project V with C_all and subtract hyb*(T1+T2). */
    const double neg_hyb = -c->hyb;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && lon >= 4096)
    for (int64_t e = 0; e < lon; e++) {
        double acc = v_parts[e];
        for (int t_i = 1; t_i < nth; t_i++)
            acc += v_parts[(size_t)t_i * (size_t)lon + e];
        v_parts[e] = acc;
    }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && lom >= 4096)
    for (int64_t e = 0; e < lom; e++) {
        double acc = t2_parts[e];
        for (int t_i = 1; t_i < nth; t_i++)
            acc += t2_parts[(size_t)t_i * (size_t)lom + e];
        out_s[e] += neg_hyb * acc;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, lo, nmo, n, neg_hyb, v_parts, n, c->all[s], nmo, 1.0, out_s, nmo);
    gdft_arena_free(am);
    return 0;
}

/* potential of the density changes of the rotations rot[s] (cnt, o, nmo): out[s] (cnt, o, nmo) = C_o^T V C */
static int potential_ext(cphf_t *c, int64_t cnt, const double *const *rot, double *const *out, double *ao_out) {
    const gdft_blas *bl = c->job->bl;
    const gdft_wfn *w = c->w;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n;
    const int ns = c->ns, nth = c->job->nthreads;
    for (int64_t first = 0; first < cnt; first += c->batch) {
        const int64_t len = cnt - first < c->batch ? cnt - first : c->batch;
        double *lefts[2] = { NULL, NULL };
        /* J of the density change of all sets; restricted sets stand for both spins */
        const int has_lr = !c->xc_only && c->hyb_lr != 0.0 && w->df_lr.store != NULL;
        const int has_k = !c->xc_only && (c->hyb != 0.0 || has_lr);
        memset(c->coul, 0, (size_t)(len * nn) * sizeof(double));
        memset(c->sym, 0, (size_t)(len * (ns + 1) * nn) * sizeof(double));
        double *sym_s = c->sym + len * nn;
        for (int s = 0; s < ns; s++) {
            const int64_t o = c->no[s];
            lefts[s] = c->left + s * c->batch * (o > c->no[0] ? o : c->no[0]) * n;
            if (!o)
                continue;
            /* L^T = U C^T */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, len * o, n, nmo, 1.0, rot[s] + first * o * nmo, nmo, c->all[s], nmo,
                0.0, lefts[s], n);
            for (int64_t k = 0; k < len; k++) {
                for (int64_t r = 0; r < n; r++)
                    for (int64_t i = 0; i < o; i++)
                        c->right[s][(k * n + r) * o + i] = lefts[s][(k * o + i) * n + r];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, o, 1.0, c->occ[s], o, lefts[s] + k * o * n, n, 0.0,
                    c->tmp, n);
                gdft_symz(n, c->tmp, 1.0, 1.0, 0, c->tmp + nn, nth);
                const double both = ns == 1 ? 2.0 : 1.0;
                for (int64_t e = 0; e < nn; e++) {
                    const double v_sym = (double)c->tmp[nn + e];
                    c->sym[k * nn + e] += both * v_sym;
                    sym_s[(s * len + k) * nn + e] = v_sym;
                }
            }
            const int use_mo_k = !c->xc_only && !ao_out && c->hyb != 0.0 && c->b_oa[s] != NULL;
            if (has_k && (!use_mo_k || has_lr)) {
                double *exs = c->ex + s * c->batch * nn;
                if (c->hyb != 0.0 && !use_mo_k) {
                    if (c->use_cosx) {
                        if (gdft_cosx_tk_batch(&c->cosx, bl, c->job->ci, &c->cosx_grid.xc_grid,
                                c->m->atm, c->m->natm, c->m->bas, c->m->nbas, c->m->env, c->m->env_len,
                                sym_s + s * len * nn, len, 1, nth, exs))
                            return -1;
                        for (int64_t e = 0; e < len * nn; e++)
                            exs[e] *= 0.5 * (double)c->hyb;
                    } else {
                        if (gdft_df_tk(bl, w->dfb, w->df.mf.nfit, n, c->occ[s], o, c->right[s], len, CPHF_TK, exs, nth))
                            return -1;
                        for (int64_t e = 0; e < len * nn; e++)
                            exs[e] *= (double)c->hyb;
                    }
                } else {
                    memset(exs, 0, (size_t)(len * nn) * sizeof(double));
                }
                if (has_lr) {
                    const gdft_mark lrm = gdft_arena_mark();
                    double *ex_lr = gdft_take((size_t)(len * nn) * sizeof(double));
                    if (!ex_lr || gdft_df_tk(bl, w->df_lr.store, w->df_lr.mf.nfit, n, c->occ[s], o, c->right[s], len, CPHF_TK, ex_lr, nth)) {
                        gdft_arena_free(lrm);
                        return -1;
                    }
                    for (int64_t e = 0; e < len * nn; e++)
                        exs[e] += (double)c->hyb_lr * ex_lr[e];
                    gdft_arena_free(lrm);
                }
            }
        }
        if (!c->xc_only) {
            gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, c->sym, len, NULL, c->coul, nth);
            if (w->solv && gdft_solv_resp(w->solv, c->m, len, c->sym, c->coul, 0))
                return -1;
        }
        if (c->job->func->is_dft) {
            const double *occ[2], *left[2];
            double *xc[2];
            int64_t no[2];
            for (int s = 0; s < ns; s++)
                occ[s] = c->occ[s], left[s] = lefts[s], xc[s] = c->xc[s], no[s] = c->no[s];
            const gdft_grid *guse = c->use_coarse_xc ? &c->coarse_grid : c->grid;
            const double *muse = c->use_coarse_xc ? c->coarse_map : c->map;
            if (gdft_xc_resp(&c->m->xc_basis, &guse->xc_grid, bl, c->job->func->level, ns, occ, no, len, left,
                    muse, nth, c->batch, xc))
                return -1;
        }
        for (int s = 0; s < ns; s++) {
            const int64_t o = c->no[s];
            if (!o)
                continue;
            const int use_mo_k = !c->xc_only && !ao_out && c->hyb != 0.0 && c->b_oa[s] != NULL;
            const int has_ao_ex = has_k && (!use_mo_k || has_lr);
            const int par_k = nth > 1 && len > 1;
            const int sv_k = (par_k && bl->get_threads) ? bl->get_threads() : 0;
            if (par_k && bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(static) if (par_k)
            for (int64_t k = 0; k < len; k++) {
                const gdft_mark km = gdft_arena_mark();
                double *v = gdft_take((size_t)nn * sizeof(double));
                double *half = gdft_take((size_t)(o * n) * sizeof(double));
                const double *ex = c->ex + (s * c->batch + k) * nn, *j = c->coul + k * nn;
                if (has_ao_ex)
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            v[a * n + b] = (double)(j[a * n + b] - (ex[a * n + b] + ex[b * n + a]));
                else
                    for (int64_t e = 0; e < nn; e++)
                        v[e] = (double)j[e];
                if (ao_out)
                    memcpy(ao_out + (s * cnt + first + k) * nn, v, (size_t)nn * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, c->occ[s], o, v, n, 0.0, half, n);
                double *dst = out[s] + (first + k) * o * nmo;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 1.0, half, n, c->all[s], nmo, 0.0, dst, nmo);
                /* the grid response of one-sided densities: twice it is the potential of the symmetric change */
                if (c->job->func->is_dft)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 2.0, c->xc[s] + k * o * n, n, c->all[s], nmo,
                        1.0, dst, nmo);
                gdft_arena_free(km);
            }
            if (par_k && bl->set_threads && sv_k > 0)
                bl->set_threads(sv_k);
            if (use_mo_k && cphf_ex_mo(c, s, len, rot[s] + first * o * nmo, lefts[s], out[s] + first * o * nmo))
                return -1;
        }
        if (ao_out && c->job->func->is_dft) {
            const gdft_mark xam = gdft_arena_mark();
            double *xc_ao = gdft_take_zeros((size_t)(ns * len * nn) * sizeof(double));
            if (!xc_ao)
                return -1;
            const double *xc_in = ns == 1 ? c->sym : sym_s;
            const gdft_grid *guse = c->use_coarse_xc ? &c->coarse_grid : c->grid;
            const double *muse = c->use_coarse_xc ? c->coarse_map : c->map;
            int xst = gdft_xc_resp_ao(&c->m->xc_basis, &guse->xc_grid, bl, c->job->func->level, ns, len,
                xc_in, muse, nth, len, xc_ao);
            if (!xst) {
                for (int s = 0; s < ns; s++) {
                    double *dst = ao_out + (s * cnt + first) * nn;
                    const double *src = xc_ao + s * len * nn;
                    for (int64_t e = 0; e < len * nn; e++)
                        dst[e] += (double)src[e];
                }
            }
            gdft_arena_free(xam);
            if (xst)
                return -1;
        }
    }
    return 0;
}

static int potential(cphf_t *c, int64_t cnt, const double *const *rot, double *const *out) {
    return potential_ext(c, cnt, rot, out, NULL);
}

/* Double-precision squared norm for accurate CPHF Krylov residual convergence checks. */
static double norm2(const double *restrict x, int64_t n) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        const double v = (double)x[i];
        sum += v * v;
    }
    return sum;
}

/* Double-precision partial-pivoting LU solve for small CPHF Krylov reduced systems A (n,n) X = B (n,nrhs) col-major. */
static int cphf_dsolve(int64_t n, int64_t nrhs, double *A, double *B) {
    for (int64_t k = 0; k < n; k++) {
        int64_t piv = k;
        double mx = fabs(A[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            const double v = fabs(A[k * n + i]);
            if (v > mx) {
                mx = v;
                piv = i;
            }
        }
        if (mx < 1e-15) {
            A[k * n + k] += (A[k * n + k] >= 0.0 ? 1e-13 : -1e-13);
            if (fabs(A[k * n + k]) < 1e-30)
                return 1;
        }
        if (piv != k) {
            for (int64_t j = k; j < n; j++) {
                const double t = A[j * n + k];
                A[j * n + k] = A[j * n + piv];
                A[j * n + piv] = t;
            }
            for (int64_t r = 0; r < nrhs; r++) {
                const double t = B[r * n + k];
                B[r * n + k] = B[r * n + piv];
                B[r * n + piv] = t;
            }
        }
        const double inv = 1.0 / A[k * n + k];
        for (int64_t i = k + 1; i < n; i++) {
            const double f = A[k * n + i] * inv;
            A[k * n + i] = f;
            for (int64_t j = k + 1; j < n; j++)
                A[j * n + i] -= f * A[j * n + k];
            for (int64_t r = 0; r < nrhs; r++)
                B[r * n + i] -= f * B[r * n + k];
        }
    }
    for (int64_t k = n - 1; k >= 0; k--) {
        const double inv = 1.0 / A[k * n + k];
        for (int64_t r = 0; r < nrhs; r++) {
            double s = B[r * n + k];
            for (int64_t j = k + 1; j < n; j++)
                s -= A[j * n + k] * B[r * n + j];
            B[r * n + k] = s * inv;
        }
    }
    return 0;
}

/* (A + B) x for occupied-virtual vectors x (cnt, dim) */
static int apply(cphf_t *c, int64_t cnt, const double *x, double *out) {
    const gdft_mark am = gdft_arena_mark();
    double *rot[2] = { NULL, NULL }, *pot[2] = { NULL, NULL };
    int status = 0;
    for (int s = 0; s < c->ns; s++) {
        const int64_t len = cnt * c->no[s] * c->nmo;
        rot[s] = gdft_take_zeros((size_t)(len + 1) * sizeof(double)), pot[s] = gdft_take((size_t)(len + 1) * sizeof(double));
        status |= !rot[s] || !pot[s];
    }
    for (int s = 0; s < c->ns && !status; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        for (int64_t k = 0; k < cnt; k++)
            for (int64_t i = 0; i < o; i++)
                memcpy(rot[s] + (k * o + i) * c->nmo + o, x + k * c->dim + c->off[s] + i * v, (size_t)v * sizeof(double));
    }
    if (!status)
        status = potential(c, cnt, (const double *const *)rot, pot);
    for (int s = 0; s < c->ns && !status; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        for (int64_t k = 0; k < cnt; k++)
            for (int64_t i = 0; i < o; i++) {
                const double *restrict p = pot[s] + (k * o + i) * c->nmo + o, *restrict g = c->gaps + c->off[s] + i * v;
                const double *restrict in = x + k * c->dim + c->off[s] + i * v;
                double *restrict dst = out + k * c->dim + c->off[s] + i * v;
#pragma omp simd
                for (int64_t a = 0; a < v; a++)
                    dst[a] = g[a] * in[a] + p[a];
            }
    }
    gdft_arena_free(am);
    return status ? -1 : 0;
}

/* Core preconditioned block Krylov solve of (A + B) x = b using the currently active grid/operator.
 * Preserves and reuses the Krylov basis (basis, prod, red, size) across defect-correction sweeps when keep_sub=1. */
static int solve_krylov(cphf_t *c, int64_t cnt, const double *rhs, double *sol, double *res,
    double tol_err, int use_rec) {
    const gdft_blas *bl = c->job->bl;
    const int64_t dim = c->dim;
    if (!dim || !cnt)
        return 0;
    int64_t cap = (int64_t)(KRYLOV_BYTES / (8.0 * (double)(dim + 1)));
    if (cap < 2 * cnt)
        cap = 2 * cnt;
    if (cap > cnt * c->maxit)
        cap = cnt * c->maxit;
    if (cap > dim)
        cap = dim;
    double *scl = malloc((size_t)(dim + 1) * sizeof(double));
    double *rhs_scl = malloc((size_t)(cnt + 1) * sizeof(double));
    double *proj = malloc((size_t)(cnt * dim + 1) * sizeof(double));
    double *left = malloc((size_t)(cnt * dim + 1) * sizeof(double));
    double *cand = malloc((size_t)(cnt * dim + 1) * sizeof(double));
    double *dirs = malloc((size_t)(cnt * dim + 1) * sizeof(double));
    double *basis = malloc((size_t)(cap * dim + 1) * sizeof(double));
    double *prod = malloc((size_t)(cap * dim + 1) * sizeof(double));
    double *red = malloc((size_t)(cap * cap + 1) * sizeof(double));
    double *lu = malloc((size_t)(cap * cap + 1) * sizeof(double));
    double *red_blk = malloc((size_t)(cap * cnt + 1) * sizeof(double));
    double *coeff_d = malloc((size_t)(cnt * cap + 1) * sizeof(double));
    double *coeff = malloc((size_t)(cnt * cap + 1) * sizeof(double));
    int status = !scl || !rhs_scl || !proj || !left || !cand || !dirs || !basis || !prod
        || !red || !lu || !red_blk || !coeff_d || !coeff;
    int64_t size = 0;
    if (!status) {
        for (int64_t e = 0; e < dim; e++) {
            const double g = fabs(c->gaps[e]);
            scl[e] = sqrt(g > 1e-4 ? g : 1e-4);
        }
        for (int64_t k = 0; k < cnt; k++) {
            const double *restrict rk = rhs + k * dim;
            double *restrict pk = proj + k * dim;
#pragma omp simd
            for (int64_t e = 0; e < dim; e++)
                pk[e] = rk[e] / scl[e];
            rhs_scl[k] = 1.0 + sqrt(norm2(pk, dim));
        }
        memcpy(left, proj, (size_t)(cnt * dim) * sizeof(double));
        memset(sol, 0, (size_t)(cnt * dim) * sizeof(double));
        if (use_rec && c->rec_size > 0 && c->rec_size < cap) {
            size = c->rec_size;
            memcpy(basis, c->rec_basis, (size_t)(size * dim) * sizeof(double));
            memcpy(prod, c->rec_prod, (size_t)(size * dim) * sizeof(double));
            for (int64_t i = 0; i < size; i++) {
                memcpy(red + i * cap, c->rec_red + i * size, (size_t)size * sizeof(double));
                memcpy(lu + i * size, c->rec_red + i * size, (size_t)size * sizeof(double));
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, size, dim, 1.0, proj, dim, basis, dim, 0.0, coeff_d, size);
            if (!cphf_dsolve(size, cnt, lu, coeff_d)) {
                memcpy(coeff, coeff_d, (size_t)(cnt * size) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, -1.0, coeff, size, prod, dim, 1.0, left, dim);
            } else {
                size = 0;
            }
        }
    }
    double best_res = 1e30;
    int stag = 0, nref = 0;
    for (int it = 0; it < c->maxit && !status; it++) {
        int64_t nact = 0;
        double max_rel = 0.0;
        for (int64_t k = 0; k < cnt; k++) {
            const double rk = (double)sqrt(norm2(left + k * dim, dim));
            const double rel = rk / rhs_scl[k];
            if (rel > max_rel)
                max_rel = rel;
            const double tol_k = tol_err * rhs_scl[k];
            if (rk <= tol_k)
                continue;
            for (int64_t e = 0; e < dim; e++)
                cand[nact * dim + e] = left[k * dim + e] / tol_k;
            nact++;
        }
        if (!c->use_coarse_xc && c->job->on_cphf && cnt > 0)
            c->job->on_cphf(c->job->cphf_ctx, 4, it + 1, max_rel, tol_err, (int)(cnt - nact), (int)cnt);
        if (!nact)
            break;
        if (max_rel < best_res * 0.99) {
            best_res = max_rel;
            stag = 0;
        } else if (max_rel <= (double)_CPHF_RES_SLOP * tol_err && ++stag >= 3) {
            break;
        }
        int64_t got = 0;
        status = gdft_krylov_orth(bl, nact, size, dim, DIR_FLR, RANK_FLR, cand, basis, dirs, &got);
        if (status)
            break;
        if (!got) {
            if (size > 0 && nref < 2) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, 1.0, coeff, size, basis, dim, 1.0, sol, dim);
                for (int64_t k = 0; k < cnt; k++)
                    for (int64_t e = 0; e < dim; e++)
                        cand[k * dim + e] = sol[k * dim + e] / scl[e];
                status = apply(c, cnt, cand, left);
                if (!status) {
                    for (int64_t k = 0; k < cnt; k++)
                        for (int64_t e = 0; e < dim; e++)
                            left[k * dim + e] = (rhs[k * dim + e] - left[k * dim + e]) / scl[e];
                    memcpy(proj, left, (size_t)(cnt * dim) * sizeof(double));
                }
                size = 0;
                nref++;
                continue;
            }
            break;
        }
        if (size + got > cap) {
            if (!size)
                got = cap;
            else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, 1.0, coeff, size, basis, dim, 1.0, sol, dim);
                memcpy(proj, left, (size_t)(cnt * dim) * sizeof(double));
                const int64_t keep = (cap >= 4 * cnt) ? (cap / 4) : 0;
                if (keep > 0 && keep < size && keep + got <= cap) {
                    const int64_t drop = size - keep;
                    memmove(basis, basis + drop * dim, (size_t)(keep * dim) * sizeof(double));
                    memmove(prod, prod + drop * dim, (size_t)(keep * dim) * sizeof(double));
                    for (int64_t i = 0; i < keep; i++)
                        memmove(red + i * cap, red + (drop + i) * cap + drop, (size_t)keep * sizeof(double));
                    size = keep;
                } else {
                    size = 0;
                }
                continue;
            }
        }
        for (int64_t k = 0; k < got; k++)
            for (int64_t e = 0; e < dim; e++) {
                basis[(size + k) * dim + e] = dirs[k * dim + e];
                cand[k * dim + e] = dirs[k * dim + e] / scl[e];
            }
        status = apply(c, got, cand, prod + size * dim);
        if (status)
            break;
        for (int64_t k = 0; k < got; k++)
            for (int64_t e = 0; e < dim; e++)
                prod[(size + k) * dim + e] /= scl[e];
        const int64_t total = size + got;
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, total, got, dim, 1.0, basis, dim, prod + size * dim, dim, 0.0, red_blk, got);
        for (int64_t i = 0; i < total; i++) {
            for (int64_t j = 0; j < got; j++) {
                const double s = red_blk[i * got + j];
                red[i * cap + (size + j)] = s;
                if (i < size)
                    red[(size + j) * cap + i] = s;
            }
        }
        size = total;
        for (int64_t i = 0; i < size; i++)
            memcpy(lu + i * size, red + i * cap, (size_t)size * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, size, dim, 1.0, proj, dim, basis, dim, 0.0, coeff_d, size);
        status = cphf_dsolve(size, cnt, lu, coeff_d);
        memcpy(coeff, coeff_d, (size_t)(cnt * size) * sizeof(double));
        memcpy(left, proj, (size_t)(cnt * dim) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, -1.0, coeff, size, prod, dim, 1.0, left, dim);
    }
    if (!status) {
        if (size)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, 1.0, coeff, size, basis, dim, 1.0, sol, dim);
        for (int64_t k = 0; k < cnt; k++) {
            if ((double)sqrt(norm2(left + k * dim, dim)) > (double)_CPHF_RES_SLOP * tol_err * rhs_scl[k])
                status = 1;
            for (int64_t e = 0; e < dim; e++) {
                sol[k * dim + e] /= scl[e];
                res[k * dim + e] = left[k * dim + e] * scl[e];
            }
        }
    }
    if (!status && use_rec && size > 0 && size > c->rec_size) {
        const int64_t keep = size <= cap / 2 ? size : cap / 2;
        if (keep > 0 && (double)keep * (double)dim * 16.0 <= KRYLOV_BYTES * 0.25) {
            double *rb = realloc(c->rec_basis, (size_t)(keep * dim) * sizeof(double));
            double *rp = realloc(c->rec_prod, (size_t)(keep * dim) * sizeof(double));
            double *rr = realloc(c->rec_red, (size_t)(keep * keep) * sizeof(double));
            if (rb && rp && rr) {
                c->rec_basis = rb, c->rec_prod = rp, c->rec_red = rr;
                c->rec_size = keep, c->rec_cap = keep;
                memcpy(c->rec_basis, basis, (size_t)(keep * dim) * sizeof(double));
                memcpy(c->rec_prod, prod, (size_t)(keep * dim) * sizeof(double));
                for (int64_t i = 0; i < keep; i++)
                    memcpy(c->rec_red + i * keep, red + i * cap, (size_t)keep * sizeof(double));
            }
        }
    }
    free(scl), free(rhs_scl), free(proj), free(left), free(cand), free(dirs), free(basis), free(prod), free(red), free(lu), free(red_blk), free(coeff_d), free(coeff);
    return status ? -1 : 0;
}

/* Adaptive Two-Grid Defect-Correction CPKS:
 * Solves A_coarse * x_0 = rhs on SG-1 coarse grid, evaluates exact fine-grid residual r = rhs - A_fine * x,
 * and applies coarse-grid defect-correction updates (reusing the coarse Krylov subspace!) until the exact
 * fine-grid residual meets c->err — cutting fine-grid gdft_xc_resp calls from ~10 to 1-2! */
static int solve(cphf_t *c, int64_t cnt, const double *rhs, double *sol, double *res) {
    const int64_t dim = c->dim;
    if (!dim || !cnt)
        return 0;
    if (!c->has_coarse_xc) {
        c->use_coarse_xc = 0;
        return solve_krylov(c, cnt, rhs, sol, res, c->err, 1);
    }
    const gdft_mark mk = gdft_arena_mark();
    double *ax = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *dx = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *dres = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *rhs_nrm = gdft_take((size_t)cnt * sizeof(double));
    if (!ax || !dx || !dres || !rhs_nrm) {
        gdft_arena_free(mk);
        c->use_coarse_xc = 0;
        return solve_krylov(c, cnt, rhs, sol, res, c->err, 1);
    }
    for (int64_t k = 0; k < cnt; k++)
        rhs_nrm[k] = 1.0 + sqrt(norm2(rhs + k * dim, dim));

    /* Step 1: Initial coarse-grid solve (builds reusable coarse Krylov subspace in c->rec_*) */
    c->use_coarse_xc = 1;
    c->xc_only = 0;
    int status = solve_krylov(c, cnt, rhs, sol, res, fmax(c->err * 2.0, 1e-5), 1);
    /* Step 2: Exact XC-only defect-correction sweeps:
     * Since gaps, J, K, and PCM are identical on fine & coarse grids,
     * res_fine = res_coarse - (V_xc_fine[step] - V_xc_coarse[step]) with ZERO extra J/K/PCM calls! */
    int converged = 0;
    double *ax_c = gdft_take((size_t)(cnt * dim) * sizeof(double));
    if (!ax_c)
        status = -1;
    const double *step_vec = sol;
    for (int dc = 0; dc < 3 && !status && !converged; dc++) {
        c->xc_only = 1;
        c->use_coarse_xc = 0;
        status = apply(c, cnt, step_vec, ax);
        if (!status) {
            c->use_coarse_xc = 1;
            status = apply(c, cnt, step_vec, ax_c);
        }
        c->xc_only = 0;
        c->use_coarse_xc = 0;
        if (status)
            break;
        /* Note: apply() adds gaps*step_vec to both ax and ax_c, which cancels identically in (ax - ax_c)! */
        double max_rel = 0.0;
        for (int64_t k = 0; k < cnt; k++) {
            for (int64_t e = 0; e < dim; e++)
                res[k * dim + e] -= (ax[k * dim + e] - ax_c[k * dim + e]);
            const double rel = sqrt(norm2(res + k * dim, dim)) / rhs_nrm[k];
            if (rel > max_rel)
                max_rel = rel;
        }
        if (max_rel <= (double)_CPHF_RES_SLOP * c->err) {
            converged = 1;
            break;
        }
        if (dc < 2) {
            c->use_coarse_xc = 1;
            status = solve_krylov(c, cnt, res, dx, dres, fmax(c->err, 1e-6), 1);
            c->use_coarse_xc = 0;
            if (!status) {
                for (int64_t e = 0; e < cnt * dim; e++) {
                    sol[e] += dx[e];
                    res[e] = dres[e];
                }
                step_vec = dx;
            }
        }
    }
    c->xc_only = 0;
    c->use_coarse_xc = 0;
    if (!status && !converged) {
        /* Fallback polish directly on fine grid from current residual res */
        const int64_t sv_rec = c->rec_size;
        c->rec_size = 0;
        status = solve_krylov(c, cnt, res, dx, dres, c->err, 0);
        c->rec_size = sv_rec;
        if (!status) {
            for (int64_t e = 0; e < cnt * dim; e++) {
                sol[e] += dx[e];
                res[e] = dres[e];
            }
        }
    }
    gdft_arena_free(mk);
    return status;
}
/* out (cnt, o, cols) = C_o^T M_k R for the matrices m (cnt, n, n) */
static void to_mo(const cphf_t *c, int s, int64_t cnt, const double *mats, const double *right, int64_t cols, double *out) {
    const gdft_blas *bl = c->job->bl;
    const int64_t n = c->n, o = c->no[s];
    for (int64_t k = 0; k < cnt && o && cols; k++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, c->occ[s], o, mats + k * n * n, n, 0.0, c->tmp, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cols, n, 1.0, c->tmp, n, right, cols, 0.0, out + k * o * cols,
            cols);
    }
}

/* derivative parts of one orbital set, all (nx, o, o) or (nx, o, nmo) */
typedef struct {
    double *soo, *foo, *poo, *sov, *fov, *rot;
} part_t;

void gdft_cphf_nuc_free(gdft_cphf_nuc *nuc) {
    if (!nuc)
        return;
    free(nuc->u_mo), free(nuc->eps_d), free(nuc->fock_d), free(nuc->ovlp_d), free(nuc->fn_atm);
    memset(nuc, 0, sizeof(*nuc));
}

int gdft_hess_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_freq *out) {
    return gdft_hess_run_ext(w, job, m, grid, out, NULL);
}

typedef struct cphf_dcpscf_ctx_s cphf_dcpscf_ctx;
static int cphf_dcpscf_bcsr_g_cb(const gdft_bcsr *X, gdft_bcsr *GX, void *vctx, int nthreads);
static int cphf_solve_bcsr_mo(const cphf_t *c, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t cnt, const double *rhs, double *sol, double *res);

int gdft_hess_run_ext(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_freq *out,
    gdft_cphf_nuc *nuc_out) {
    GDFT_SPAN_FN("drv");
    const int sv_bl_entry = (job->bl && job->bl->get_threads) ? job->bl->get_threads() : 0;
    if (job->bl && job->bl->set_threads && job->nthreads > 1)
        job->bl->set_threads(job->nthreads);
    gdft_skel sk = { 0 };
    cphf_t c;
    if (gdft_skel_make(&sk, w, job, m, grid)) {
        if (job->bl && job->bl->set_threads && sv_bl_entry > 0)
            job->bl->set_threads(sv_bl_entry);
        return -1;
    }
    if (job->on_cphf)
        job->on_cphf(job->cphf_ctx, 3, 0, 0.0, 0.0, 0, 3 * m->natm + 3);
    int status = cphf_init(&c, w, job, m, grid, 3 * m->natm + 3);
    if (!status && nuc_out && job->cphf_conv <= 0.0)
        c.err = CPHF_CORR_ERR;
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nx = sk.nx, nrhs = nx + 3, dim = status ? 0 : c.dim;
    const int ns = m->nspin;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    part_t part[2] = { { 0 }, { 0 } };
    double *rhs = calloc((size_t)(nrhs * dim + 1), sizeof(double)), *sol = calloc((size_t)(nrhs * dim + 1), sizeof(double));
    double *res = calloc((size_t)(nrhs * dim + 1), sizeof(double));
    double *hess = calloc((size_t)(nx * nx), sizeof(double));
    double *dip = status ? NULL : gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
    status |= !rhs || !sol || !res || !hess || !dip;
    for (int s = 0; s < ns && !status; s++) {
        part_t *p = &part[s];
        const int64_t o = c.no[s], v = c.nv[s];
        p->soo = malloc((size_t)(nx * o * o + 1) * sizeof(double));
        p->foo = malloc((size_t)(nx * o * o + 1) * sizeof(double));
        p->poo = malloc((size_t)(nx * o * o + 1) * sizeof(double));
        p->sov = calloc((size_t)(nx * o * v + 1), sizeof(double));
        p->fov = calloc((size_t)(nx * o * v + 1), sizeof(double));
        p->rot = calloc((size_t)(nx * o * nmo + 1), sizeof(double));
        status = !p->soo || !p->foo || !p->poo || !p->sov || !p->fov || !p->rot;
        if (status)
            break;
        const double *fock = sk.fock + s * nx * nn;
        to_mo(&c, s, nx, sk.ovlp, c.occ[s], o, p->soo), to_mo(&c, s, nx, fock, c.occ[s], o, p->foo);
        to_mo(&c, s, nx, sk.ovlp, c.virt[s], v, p->sov), to_mo(&c, s, nx, fock, c.virt[s], v, p->fov);
        /* the occupied-occupied rotation is fixed by orthonormality */
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    p->rot[(x * o + i) * nmo + j] = -0.5 * p->soo[(x * o + i) * o + j];
    }
    double *pot[2] = { NULL, NULL }, *rots[2] = { NULL, NULL };
    for (int s = 0; s < ns && !status; s++) {
        pot[s] = malloc((size_t)(nx * c.no[s] * nmo + 1) * sizeof(double));
        rots[s] = part[s].rot;
        status = !pot[s];
    }
    if (!status)
        status = potential(&c, nx, (const double *const *)rots, pot);
    for (int s = 0; s < ns && !status; s++) {
        part_t *p = &part[s];
        const int64_t o = c.no[s], v = c.nv[s];
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++) {
                const double ei = (double)w->eps[s * n + i];
                for (int64_t j = 0; j < o; j++)
                    p->poo[(x * o + i) * o + j] = pot[s][(x * o + i) * nmo + j];
                for (int64_t a = 0; a < v; a++) {
                    const int64_t e = (x * o + i) * v + a;
                    rhs[x * dim + c.off[s] + i * v + a] = -(p->fov[e] - ei * p->sov[e] + pot[s][(x * o + i) * nmo + o + a]);
                }
            }
        double *mo = malloc((size_t)(3 * o * v + 1) * sizeof(double));
        status = !mo;
        if (!status) {
            to_mo(&c, s, 3, dip, c.virt[s], v, mo);
            for (int a = 0; a < 3; a++)
                memcpy(rhs + (nx + a) * dim + c.off[s], mo + a * o * v, (size_t)(o * v) * sizeof(double));
        }
        free(mo);
    }
    gdft_pg_orb pgo = { 0 };
    const int use_sym = gdft_job_sym_ok(job, m->natm) && !out->polard && gdft_pg_orbits(m->natm, m->sym_z, m->xyz_f, bl, GDFT_PG_TOL, &pgo) == 0 && pgo.nu < m->natm;
    const int64_t nxu = use_sym ? pgo.nx_u : nx, nrhs_u = nxu + 3;
    if (!status) {
        if (use_sym) {
            double *rhs_u = malloc((size_t)(nrhs_u * dim + 1) * sizeof(double));
            double *sol_u = malloc((size_t)(nrhs_u * dim + 1) * sizeof(double));
            double *res_u = malloc((size_t)(nrhs_u * dim + 1) * sizeof(double));
            if (!rhs_u || !sol_u || !res_u)
                status = -1;
            else {
                for (int64_t xu = 0; xu < nxu; xu++)
                    memcpy(rhs_u + xu * dim, rhs + pgo.u_map[xu] * dim, (size_t)dim * sizeof(double));
                memcpy(rhs_u + nxu * dim, rhs + nx * dim, (size_t)(3 * dim) * sizeof(double));
                status = solve(&c, nrhs_u, rhs_u, sol_u, res_u);
                if (!status) {
                    for (int64_t xu = 0; xu < nxu; xu++) {
                        memcpy(sol + pgo.u_map[xu] * dim, sol_u + xu * dim, (size_t)dim * sizeof(double));
                        memcpy(res + pgo.u_map[xu] * dim, res_u + xu * dim, (size_t)dim * sizeof(double));
                    }
                    memcpy(sol + nx * dim, sol_u + nxu * dim, (size_t)(3 * dim) * sizeof(double));
                    memcpy(res + nx * dim, res_u + nxu * dim, (size_t)(3 * dim) * sizeof(double));
                }
            }
            free(rhs_u), free(sol_u), free(res_u);
        } else {
            enum { CPHF_BCSR_BSZ = 16, CPHF_BCSR_MIN_BLKS = 16 };
            const char *env_db = getenv("GDFT_DCPSCF_BCSR");
            const char *env_dc = getenv("GDFT_DCPSCF");
            const int force_bcsr_h = (env_db && env_db[0] == '1') || (env_dc && env_dc[0] == '1');
            const int disable_bcsr_h = (env_db && env_db[0] == '0');
            const int use_bcsr_h = (ns == 1 && job->func && job->func->hyb_lr == 0.0
                && w->nmo == w->n && !disable_bcsr_h
                && (!w->df.pack || (w->cosx != NULL && w->cosx_grid != NULL))
                && (force_bcsr_h || w->n >= CPHF_BCSR_BSZ * CPHF_BCSR_MIN_BLKS));
            if (use_bcsr_h && cphf_solve_bcsr_mo(&c, w, job, m, nrhs, rhs, sol, res) == 0)
                status = 0;
            else
                status = solve(&c, nrhs, rhs, sol, res);
        }
    }
    if (!status && job->on_cphf)
        job->on_cphf(job->cphf_ctx, 5, 0, 0.0, c.err, (int)nrhs_u, (int)nrhs_u);
    /* Hessian: the terms of the occupied rotations, then the variational response correction */
    double *h_u = (use_sym && !status) ? calloc((size_t)(nxu * nx), sizeof(double)) : NULL;
    double *h_tgt = h_u ? h_u : hess;
    if (use_sym && !status && !h_u)
        status = -1;
    for (int s = 0; s < ns && !status; s++) {
        const part_t *p = &part[s];
        const int64_t o = c.no[s], oo = o * o;
        if (!o)
            continue;
        const gdft_mark hm = gdft_arena_mark();
        double *weighted = gdft_take((size_t)(nxu * oo + 1) * sizeof(double));
        double *fo_u = use_sym ? gdft_take((size_t)(nxu * oo + 1) * sizeof(double)) : NULL;
        double *so_u = use_sym ? gdft_take((size_t)(nxu * oo + 1) * sizeof(double)) : NULL;
        double *sum = gdft_take((size_t)(nxu * nx + 1) * sizeof(double));
        status = !weighted || !sum || (use_sym && (!fo_u || !so_u));
        if (!status) {
            for (int64_t xu = 0; xu < nxu; xu++) {
                const int64_t x = use_sym ? pgo.u_map[xu] : xu;
                if (use_sym) {
                    memcpy(fo_u + xu * oo, p->foo + x * oo, (size_t)oo * sizeof(double));
                    memcpy(so_u + xu * oo, p->soo + x * oo, (size_t)oo * sizeof(double));
                }
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        weighted[xu * oo + i * o + j] = (double)(w->eps[s * n + i] + w->eps[s * n + j]) * p->soo[x * oo + i * o + j];
            }
            const double *f_lhs = use_sym ? fo_u : p->foo, *s_lhs = use_sym ? so_u : p->soo;
            /* Accumulate each occupied-rotation Hessian term separately in double to avoid core-orbital cancellation. */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, oo, 1.0, weighted, oo, p->soo, oo, 0.0, sum, nx);
            for (int64_t e = 0; e < nxu * nx; e++)
                h_tgt[e] += wgt * (double)sum[e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, oo, 1.0, f_lhs, oo, p->soo, oo, 0.0, sum, nx);
            for (int64_t e = 0; e < nxu * nx; e++)
                h_tgt[e] -= wgt * (double)sum[e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, oo, 1.0, s_lhs, oo, p->foo, oo, 0.0, sum, nx);
            for (int64_t e = 0; e < nxu * nx; e++)
                h_tgt[e] -= wgt * (double)sum[e];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, oo, 1.0, s_lhs, oo, p->poo, oo, 0.0, sum, nx);
            for (int64_t e = 0; e < nxu * nx; e++)
                h_tgt[e] -= wgt * (double)sum[e];
        }
        gdft_arena_free(hm);
    }
    /* overlaps of the solutions with the right-hand sides */
    double *over = status ? NULL : calloc((size_t)(nx * nx + 3 * nx + 9), sizeof(double));
    status |= !over;
    if (!status) {
        if (dim) {
            if (use_sym) {
                double *sol_u = malloc((size_t)(nxu * dim + 1) * sizeof(double));
                if (!sol_u)
                    status = -1;
                else {
                    for (int64_t xu = 0; xu < nxu; xu++)
                        memcpy(sol_u + xu * dim, sol + pgo.u_map[xu] * dim, (size_t)dim * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, dim, 1.0, sol_u, dim, rhs, dim, 0.0, over, nx);
                    free(sol_u);
                }
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, dim, 1.0, rhs, dim, sol, dim, 0.0, over, nx);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, dim, 1.0, sol, dim, res, dim, 1.0, over, nx);
            }
        }
        for (int64_t e = 0; e < nxu * nx; e++)
            h_tgt[e] -= 2.0 * wgt * (double)over[e];
        if (h_u) {
            for (int A = 0; A < m->natm; A++) {
                const int u = pgo.atm_orbit[A], g = pgo.atm_g[A];
                const double *R = pgo.r_mat + g * 9;
                for (int B = 0; B < m->natm; B++) {
                    int Bp = 0;
                    for (int t = 0; t < m->natm; t++)
                        if (pgo.perm[g * m->natm + t] == B) {
                            Bp = t;
                            break;
                        }
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double sum = 0.0;
                            for (int c = 0; c < 3; c++)
                                for (int d2 = 0; d2 < 3; d2++)
                                    sum += (double)R[a * 3 + c] * h_u[(3 * u + c) * nx + 3 * Bp + d2] * (double)R[b * 3 + d2];
                            hess[(3 * A + a) * nx + 3 * B + b] = sum;
                        }
                }
            }
        }
        for (int64_t x = 0; x < nx; x++)
            for (int64_t y = 0; y < nx; y++)
                hess[x * nx + y] += sk.hess[(((x / 3) * m->natm + y / 3) * 3 + x % 3) * 3 + y % 3];
        for (int64_t x = 0; x < nx; x++)
            for (int64_t y = 0; y < nx; y++)
                out->hess[x * nx + y] = 0.5 * (hess[x * nx + y] + hess[y * nx + x]);
        /* translational invariance fixes the blocks of one atom: the quadrature does not move its points with the
         * nuclei, and these blocks carry nearly all of that error */
        for (int A = 0; A < m->natm; A++) {
            double block[9];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    double sum = 0.0;
                    for (int B = 0; B < m->natm; B++)
                        if (B != A)
                            sum += out->hess[(3 * A + a) * nx + 3 * B + b];
                    block[3 * a + b] = -sum;
                }
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    out->hess[(3 * A + a) * nx + 3 * A + b] = 0.5 * (block[3 * a + b] + block[3 * b + a]);
        }
        /* Exact symmetric Eckart translational projection H <- P_T H P_T (eliminates antisymmetric
         * quadrature residual from H_AA symmetrization so sum_A H_AB == 0 identically). */
        if (m->natm > 1) {
            const double inv_n = 1.0 / (double)m->natm;
            double tot_m[3][3];
            memset(tot_m, 0, sizeof(tot_m));
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    double tsum = 0.0;
                    for (int A = 0; A < m->natm; A++)
                        for (int B = 0; B < m->natm; B++)
                            tsum += out->hess[(3 * A + a) * nx + 3 * B + b];
                    tot_m[a][b] = tsum * inv_n * inv_n;
                }
            const gdft_mark pm = gdft_arena_mark();
            double *rm = gdft_take((size_t)(m->natm * 9) * sizeof(double));
            if (rm) {
                for (int A = 0; A < m->natm; A++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double s = 0.0;
                            for (int B = 0; B < m->natm; B++)
                                s += out->hess[(3 * A + a) * nx + 3 * B + b];
                            rm[(A * 3 + a) * 3 + b] = s * inv_n;
                        }
                for (int A = 0; A < m->natm; A++)
                    for (int B = 0; B < m->natm; B++)
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++)
                                out->hess[(3 * A + a) * nx + 3 * B + b] += -rm[(A * 3 + a) * 3 + b]
                                    - rm[(B * 3 + b) * 3 + a] + tot_m[a][b];
            }
            gdft_arena_free(pm);
        }
    }
    /* dipole derivatives: nuclei, moving basis functions, then orbital rotations */
    double *irp = status ? NULL : gdft_vec_ints(job->ci->irp, m, m->env, 9, job->nthreads);
    status |= !irp;
    if (!status) {
        memset(out->dipd, 0, (size_t)(3 * nx) * sizeof(double));
        for (int64_t x = 0; x < nx; x++)
            out->dipd[3 * x + x % 3] = (double)m->zval[x / 3];
        /* the density is symmetric, so its rows run along the rows of the integrals */
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double *restrict acc = c.tmp;
                memset(acc, 0, (size_t)n * sizeof(double));
                for (int64_t nu = 0; nu < n; nu++) {
                    const double *restrict row = irp + (3 * b + a) * nn + nu * n, *restrict d = w->D_f + nu * n;
                    for (int64_t mu = 0; mu < n; mu++)
                        acc[mu] += d[mu] * row[mu];
                }
                for (int64_t mu = 0; mu < n; mu++)
                    out->dipd[3 * (3 * sk.fn_atm[mu] + a) + b] += 2.0 * (double)acc[mu];
            }
        for (int a = 0; a < 9; a++)
            out->polar[a] = 0.0;
    }
    for (int s = 0; s < ns && !status; s++) {
        const int64_t o = c.no[s], v = c.nv[s];
        double *mo = malloc((size_t)(3 * o * nmo + 1) * sizeof(double));
        status = !mo;
        if (status)
            break;
        to_mo(&c, s, 3, dip, c.all[s], nmo, mo);
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++)
                memcpy(part[s].rot + (x * o + i) * nmo + o, sol + x * dim + c.off[s] + i * v, (size_t)v * sizeof(double));
        if (o) {
            if (use_sym) {
                double *rot_u = malloc((size_t)(nxu * o * nmo + 1) * sizeof(double));
                double *ov_u = malloc((size_t)(3 * nxu + 1) * sizeof(double));
                if (!rot_u || !ov_u)
                    status = -1;
                else {
                    for (int64_t xu = 0; xu < nxu; xu++)
                        memcpy(rot_u + xu * o * nmo, part[s].rot + pgo.u_map[xu] * o * nmo, (size_t)(o * nmo) * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, o * nmo, 1.0, rot_u, o * nmo, mo, o * nmo, 0.0, ov_u, 3);
                    for (int A = 0; A < m->natm; A++) {
                        const int u = pgo.atm_orbit[A], g = pgo.atm_g[A];
                        const double *R = pgo.r_mat + g * 9;
                        for (int a = 0; a < 3; a++)
                            for (int b = 0; b < 3; b++) {
                                double sum = 0.0;
                                for (int c2 = 0; c2 < 3; c2++)
                                    for (int d2 = 0; d2 < 3; d2++)
                                        sum += (double)R[a * 3 + c2] * (double)ov_u[(3 * u + c2) * 3 + d2] * (double)R[b * 3 + d2];
                                out->dipd[3 * (3 * A + a) + b] -= 2.0 * wgt * sum;
                            }
                    }
                }
                free(rot_u), free(ov_u);
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, 3, o * nmo, 1.0, part[s].rot, o * nmo, mo, o * nmo, 0.0, over, 3);
                for (int64_t e = 0; e < 3 * nx; e++)
                    out->dipd[e] -= 2.0 * wgt * (double)over[e];
            }
        }
        free(mo);
    }
    if (!status && dim) {
        const double *field = sol + nx * dim;
        if (use_sym) {
            double *res_u = malloc((size_t)(nxu * dim + 1) * sizeof(double));
            double *ov_u = malloc((size_t)(3 * nxu + 1) * sizeof(double));
            if (!res_u || !ov_u)
                status = -1;
            else {
                for (int64_t xu = 0; xu < nxu; xu++)
                    memcpy(res_u + xu * dim, res + pgo.u_map[xu] * dim, (size_t)dim * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, dim, 1.0, res_u, dim, field, dim, 0.0, ov_u, 3);
                for (int A = 0; A < m->natm; A++) {
                    const int u = pgo.atm_orbit[A], g = pgo.atm_g[A];
                    const double *R = pgo.r_mat + g * 9;
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double sum = 0.0;
                            for (int c2 = 0; c2 < 3; c2++)
                                for (int d2 = 0; d2 < 3; d2++)
                                    sum += (double)R[a * 3 + c2] * (double)ov_u[(3 * u + c2) * 3 + d2] * (double)R[b * 3 + d2];
                            out->dipd[3 * (3 * A + a) + b] -= 2.0 * wgt * sum;
                        }
                }
            }
            free(res_u), free(ov_u);
        } else {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, 3, dim, 1.0, res, dim, field, dim, 0.0, over, 3);
            for (int64_t e = 0; e < 3 * nx; e++)
                out->dipd[e] -= 2.0 * wgt * (double)over[e];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, rhs + nx * dim, dim, field, dim, 0.0, over, 3);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, field, dim, res + nx * dim, dim, 1.0, over, 3);
        for (int e = 0; e < 9; e++)
            out->polar[e] = 2.0 * wgt * (double)over[e];
    }
    if (!status && (nuc_out || out->polard)) {
        gdft_cphf_nuc local_nuc = { 0 };
        gdft_cphf_nuc *nuc = nuc_out ? nuc_out : &local_nuc;
        memset(nuc, 0, sizeof(*nuc));
        nuc->nx = nx, nuc->n = n, nuc->nmo = nmo, nuc->ns = ns;
        nuc->u_mo = calloc((size_t)(ns * nx * nmo * nmo + 1), sizeof(double));
        nuc->eps_d = calloc((size_t)(ns * nx * nmo + 1), sizeof(double));
        nuc->fock_d = calloc((size_t)(ns * nx * nn + 1), sizeof(double));
        nuc->ovlp_d = malloc((size_t)(nx * nn + 1) * sizeof(double));
        nuc->fn_atm = malloc((size_t)(n + 1) * sizeof(int64_t));
        double *f_mo_all = malloc((size_t)(ns * nx * nmo * nmo + 1) * sizeof(double));
        double *s_mo_all = malloc((size_t)(ns * nx * nmo * nmo + 1) * sizeof(double));
        double *tmp_mo = malloc((size_t)(n * nmo + 1) * sizeof(double));
        if (!nuc->u_mo || !nuc->eps_d || !nuc->fock_d || !nuc->ovlp_d || !nuc->fn_atm || !f_mo_all || !s_mo_all
            || !tmp_mo)
            status = -1;
        else {
            memcpy(nuc->ovlp_d, sk.ovlp, (size_t)(nx * nn) * sizeof(double));
            memcpy(nuc->fn_atm, sk.fn_atm, (size_t)n * sizeof(int64_t));
            if (use_sym) {
                double *rots_u[2] = { NULL, NULL }, *pot_u[2] = { NULL, NULL };
                double *fd_u = malloc((size_t)(ns * nxu * nn + 1) * sizeof(double));
                if (!fd_u)
                    status = -1;
                for (int s = 0; s < ns && !status; s++) {
                    const int64_t o = c.no[s];
                    rots_u[s] = malloc((size_t)(nxu * o * nmo + 1) * sizeof(double));
                    pot_u[s] = malloc((size_t)(nxu * o * nmo + 1) * sizeof(double));
                    if (!rots_u[s] || !pot_u[s])
                        status = -1;
                    else
                        for (int64_t xu = 0; xu < nxu; xu++)
                            memcpy(rots_u[s] + xu * o * nmo, rots[s] + pgo.u_map[xu] * o * nmo, (size_t)(o * nmo) * sizeof(double));
                }
                if (!status)
                    status = potential_ext(&c, nxu, (const double *const *)rots_u, pot_u, fd_u);
                for (int s = 0; s < ns && !status; s++)
                    for (int64_t xu = 0; xu < nxu; xu++) {
                        const int64_t x = pgo.u_map[xu];
                        const double *src = fd_u + (s * nxu + xu) * nn;
                        const double *skf = sk.fock + (s * nx + x) * nn;
                        double *dst = nuc->fock_d + (s * nx + x) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] = src[e] + skf[e];
                    }
                for (int s = 0; s < 2; s++)
                    free(rots_u[s]), free(pot_u[s]);
                free(fd_u);
            } else {
                status = potential_ext(&c, nx, (const double *const *)rots, pot, nuc->fock_d);
                for (int64_t e = 0; !status && e < ns * nx * nn; e++)
                    nuc->fock_d[e] += sk.fock[e];
            }
            const int saved_u = (bl->get_threads && job->nthreads > 1 && nxu > 1) ? bl->get_threads() : 0;
            if (bl->set_threads && job->nthreads > 1 && nxu > 1)
                bl->set_threads(1);
            for (int s = 0; s < ns && !status; s++) {
                const int64_t o = c.no[s], v = c.nv[s];
                const double *Cs = c.all[s];
#pragma omp parallel for num_threads(job->nthreads) schedule(dynamic, 1) if (job->nthreads > 1 && nxu > 1)
                for (int64_t xu = 0; xu < nxu; xu++) {
                    const int64_t x = use_sym ? pgo.u_map[xu] : xu;
                    const gdft_mark xam = gdft_arena_mark();
                    double *tmp_mo_x = gdft_take((size_t)(n * nmo + 1) * sizeof(double));
                    const double *fx_ao = nuc->fock_d + (s * nx + x) * nn;
                    const double *sx_ao = nuc->ovlp_d + x * nn;
                    double *f_mo = f_mo_all + (s * nx + x) * nmo * nmo;
                    double *s_mo = s_mo_all + (s * nx + x) * nmo * nmo;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, fx_ao, n, 0.0, tmp_mo_x, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp_mo_x, n, Cs, nmo, 0.0, f_mo, nmo);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, sx_ao, n, 0.0, tmp_mo_x, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp_mo_x, n, Cs, nmo, 0.0, s_mo, nmo);
                    double *ux = nuc->u_mo + (s * nx + x) * nmo * nmo;
                    double *ed = nuc->eps_d + (s * nx + x) * nmo;
                    /* an asymmetry of the float32 transforms would be divided by the orbital gaps below */
                    for (int64_t p = 0; p < nmo; p++)
                        for (int64_t q = p + 1; q < nmo; q++) {
                            f_mo[p * nmo + q] = f_mo[q * nmo + p] = 0.5 * (f_mo[p * nmo + q] + f_mo[q * nmo + p]);
                            s_mo[p * nmo + q] = s_mo[q * nmo + p] = 0.5 * (s_mo[p * nmo + q] + s_mo[q * nmo + p]);
                        }
                    for (int64_t p = 0; p < nmo; p++)
                        ed[p] = f_mo[p * nmo + p] - (double)w->eps[s * n + p] * s_mo[p * nmo + p];
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++) {
                            const double de = w->eps[s * n + j] - w->eps[s * n + i];
                            if (i != j && fabs(de) > GDFT_ROT_GAP)
                                ux[i * nmo + j] = (double)(((double)f_mo[i * nmo + j]
                                                              - w->eps[s * n + j] * (double)s_mo[i * nmo + j])
                                    / de);
                            else
                                ux[i * nmo + j] = -0.5 * s_mo[i * nmo + j];
                        }
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t pa = o + a, pb = o + b;
                            const double de = w->eps[s * n + pb] - w->eps[s * n + pa];
                            if (a != b && fabs(de) > GDFT_ROT_GAP)
                                ux[pa * nmo + pb] = (double)(((double)f_mo[pa * nmo + pb]
                                                                - w->eps[s * n + pb] * (double)s_mo[pa * nmo + pb])
                                    / de);
                            else
                                ux[pa * nmo + pb] = -0.5 * s_mo[pa * nmo + pb];
                        }
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++) {
                            const double uai = sol[x * dim + c.off[s] + i * v + a];
                            ux[(o + a) * nmo + i] = uai;
                            ux[i * nmo + o + a] = -uai - s_mo[i * nmo + o + a];
                        }
                    gdft_arena_free(xam);
                }
            }
            if (bl->set_threads && saved_u > 0)
                bl->set_threads(saved_u);
        }
        if (!status && out->polard) {
            memset(out->polard, 0, (size_t)(9 * nx) * sizeof(double));
            double *f_rot[2] = { NULL, NULL }, *f_pot[2] = { NULL, NULL };
            double *f_ao = malloc((size_t)(ns * 3 * nn + 1) * sizeof(double));
            double *fe_mo = malloc((size_t)(ns * 3 * nmo * nmo + 1) * sizeof(double));
            double *ue_mo = calloc((size_t)(ns * 3 * nmo * nmo + 1), sizeof(double));
            double *d_e = malloc((size_t)(3 * nn + 1) * sizeof(double));
            status = !f_ao || !fe_mo || !ue_mo || !d_e;
            for (int s = 0; s < ns && !status; s++) {
                f_rot[s] = calloc((size_t)(3 * c.no[s] * nmo + 1), sizeof(double));
                f_pot[s] = malloc((size_t)(3 * c.no[s] * nmo + 1) * sizeof(double));
                if (!f_rot[s] || !f_pot[s])
                    status = -1;
                else {
                    const int64_t o = c.no[s], v = c.nv[s];
                    for (int a = 0; a < 3; a++)
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t ci = 0; ci < v; ci++) {
                                const double u = sol[(nx + a) * dim + c.off[s] + i * v + ci];
                                f_rot[s][(a * o + i) * nmo + o + ci] = u;
                                ue_mo[((s * 3 + a) * nmo + o + ci) * nmo + i] = u;
                                ue_mo[((s * 3 + a) * nmo + i) * nmo + o + ci] = -u;
                            }
                }
            }
            if (!status)
                status = potential_ext(&c, 3, (const double *const *)f_rot, f_pot, f_ao);
            for (int s = 0; s < ns && !status; s++) {
                const int64_t o = c.no[s], v = c.nv[s];
                const double *Cs = c.all[s];
                for (int a = 0; a < 3; a++) {
                    double *fa = fe_mo + (s * 3 + a) * nmo * nmo;
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, f_ao + (s * 3 + a) * nn, n, 0.0, tmp_mo, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp_mo, n, Cs, nmo, 0.0, fa, nmo);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, dip + a * nn, n, 0.0, tmp_mo, n);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, -1.0, tmp_mo, n, Cs, nmo, 1.0, fa, nmo);
                    if (o > 0 && v > 0) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, c.occ[s], o,
                            sol + (nx + a) * dim + c.off[s], v, 0.0, tmp_mo, v);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp_mo, v, Cs + o, nmo, 0.0, d_e + a * nn, n);
                        for (int64_t mu = 0; mu < n; mu++)
                            for (int64_t nu = mu; nu < n; nu++) {
                                const double val = d_e[a * nn + mu * n + nu] + d_e[a * nn + nu * n + mu];
                                d_e[a * nn + mu * n + nu] = val;
                                d_e[a * nn + nu * n + mu] = val;
                            }
                    } else
                        memset(d_e + a * nn, 0, (size_t)nn * sizeof(double));
                }
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        for (int k = 0; k < 3; k++) {
                            const double *irpb = irp + (3 * b + k) * nn;
                            const double *dea = d_e + a * nn;
                            for (int64_t mu = 0; mu < n; mu++) {
                                double acc = 0.0;
                                for (int64_t nu = 0; nu < n; nu++)
                                    acc += (double)dea[mu * n + nu] * (double)irpb[nu * n + mu];
                                const int64_t x = 3 * sk.fn_atm[mu] + k;
                                out->polard[x * 9 + 3 * a + b] -= 2.0 * wgt * acc;
                                out->polard[x * 9 + 3 * b + a] -= 2.0 * wgt * acc;
                            }
                        }
                if (o > 0) {
                    double *pab = malloc((size_t)(nmo * nmo) * sizeof(double));
                    double *wab = malloc((size_t)(nmo * nmo) * sizeof(double));
                    if (pab && wab) {
                        for (int a = 0; a < 3; a++)
                            for (int b = a; b < 3; b++) {
                                const double *ua = ue_mo + (s * 3 + a) * nmo * nmo;
                                const double *ub = ue_mo + (s * 3 + b) * nmo * nmo;
                                const double *fa = fe_mo + (s * 3 + a) * nmo * nmo;
                                const double *fb = fe_mo + (s * 3 + b) * nmo * nmo;
                                memset(pab, 0, (size_t)(nmo * nmo) * sizeof(double));
                                memset(wab, 0, (size_t)(nmo * nmo) * sizeof(double));
                                for (int64_t i = 0; i < o; i++)
                                    for (int64_t j = 0; j < o; j++) {
                                        double u2 = 0.0, w0 = 0.0;
                                        for (int64_t c_idx = o; c_idx < nmo; c_idx++) {
                                            const double uac = ua[c_idx * nmo + i], ubc = ub[c_idx * nmo + j];
                                            const double ubc2 = ub[c_idx * nmo + i], uac2 = ua[c_idx * nmo + j];
                                            u2 += uac * ubc + ubc2 * uac2;
                                            w0 += (double)w->eps[s * n + c_idx] * (uac * ubc + ubc2 * uac2)
                                                + fa[i * nmo + c_idx] * ubc + fb[j * nmo + c_idx] * uac
                                                + fb[i * nmo + c_idx] * uac2 + fa[j * nmo + c_idx] * ubc2;
                                        }
                                        pab[i * nmo + j] = -u2;
                                        wab[i * nmo + j] = w0 - 0.5 * (double)(w->eps[s * n + i] + w->eps[s * n + j]) * u2;
                                    }
                                for (int64_t c1 = o; c1 < nmo; c1++)
                                    for (int64_t c2 = o; c2 < nmo; c2++) {
                                        double u2 = 0.0, w0 = 0.0;
                                        for (int64_t i = 0; i < o; i++) {
                                            const double p = ua[c1 * nmo + i] * ub[c2 * nmo + i] + ub[c1 * nmo + i] * ua[c2 * nmo + i];
                                            u2 += p;
                                            w0 += (double)w->eps[s * n + i] * p;
                                        }
                                        pab[c1 * nmo + c2] = u2;
                                        wab[c1 * nmo + c2] = w0;
                                    }
                                for (int64_t i = 0; i < o; i++)
                                    for (int64_t c1 = o; c1 < nmo; c1++) {
                                        double wov = 0.0;
                                        for (int64_t j = 0; j < o; j++)
                                            wov += fa[i * nmo + j] * ub[c1 * nmo + j] + fb[i * nmo + j] * ua[c1 * nmo + j];
                                        wab[i * nmo + c1] = wov;
                                        wab[c1 * nmo + i] = wov;
                                    }
                                for (int64_t x = 0; x < nx; x++) {
                                    const double *fx = f_mo_all + (s * nx + x) * nmo * nmo;
                                    const double *sx = s_mo_all + (s * nx + x) * nmo * nmo;
                                    const double *ux = nuc->u_mo + (s * nx + x) * nmo * nmo;
                                    double acc = 0.0;
                                    for (int64_t e = 0; e < nmo * nmo; e++)
                                        acc += (double)pab[e] * (double)fx[e] - (double)wab[e] * (double)sx[e];
                                    for (int64_t p = 0; p < nmo; p++)
                                        for (int64_t q = 0; q < nmo; q++) {
                                            double val_a = 0.0, val_b = 0.0;
                                            for (int64_t i = 0; i < o; i++) {
                                                val_a += ux[p * nmo + i] * ua[q * nmo + i] + ua[p * nmo + i] * ux[q * nmo + i];
                                                val_b += ux[p * nmo + i] * ub[q * nmo + i] + ub[p * nmo + i] * ux[q * nmo + i];
                                            }
                                            acc += (double)val_a * (double)fb[p * nmo + q]
                                                + (double)val_b * (double)fa[p * nmo + q];
                                        }
                                    out->polard[x * 9 + 3 * a + b] -= wgt * acc;
                                    if (a != b)
                                        out->polard[x * 9 + 3 * b + a] -= wgt * acc;
                                }
                            }
                    }
                    free(pab), free(wab);
                }
            }
            for (int s = 0; s < 2; s++)
                free(f_rot[s]), free(f_pot[s]);
            free(f_ao), free(fe_mo), free(ue_mo), free(d_e);
        }
        free(f_mo_all), free(s_mo_all), free(tmp_mo);
        if (!nuc_out || status)
            gdft_cphf_nuc_free(nuc);
    }
    for (int s = 0; s < 2; s++) {
        free(part[s].soo), free(part[s].foo), free(part[s].poo), free(part[s].sov), free(part[s].fov), free(part[s].rot);
        free(pot[s]);
    }
    free(rhs), free(sol), free(res), free(hess), free(dip), free(irp), free(over), free(h_u);
    cphf_free(&c);
    gdft_pg_orbits_free(&pgo);
    gdft_skel_free(&sk);
    if (job->bl && job->bl->set_threads && sv_bl_entry > 0)
        job->bl->set_threads(sv_bl_entry);
    return status ? -1 : 0;
}

static int cphf_gpu_apply_cb(void *ctx, int64_t cnt, const double *x, double *ax) {
    cphf_t *c = (cphf_t *)ctx;
    return apply(c, cnt, x, ax);
}

struct cphf_dcpscf_ctx_s {
    const cphf_t *c;
    const gdft_wfn *w;
    const gdft_job *job;
    const double *S_ao;
};

static int cphf_dcpscf_bcsr_g_cb(const gdft_bcsr *X, gdft_bcsr *GX, void *vctx, int nthreads) {
    const cphf_dcpscf_ctx *dc = (const cphf_dcpscf_ctx *)vctx;
    const cphf_t *c = dc->c;
    const gdft_wfn *w = dc->w;
    const gdft_blas *bl = dc->job->bl;
    const int64_t n = w->n, nn = n * n;
    const int nth = nthreads > 0 ? nthreads : dc->job->nthreads;
    double *G_ao = calloc((size_t)nn, sizeof(double));
    if (!G_ao) return -1;
    const gdft_mark mk = gdft_arena_mark();
    double *D_ao = gdft_take((size_t)nn * sizeof(double));
    double *D_tot = gdft_take((size_t)nn * sizeof(double));
    if (!D_ao || !D_tot) {
        gdft_arena_free(mk);
        free(G_ao);
        return -1;
    }
    gdft_bcsr_to_dense(X, D_ao);
    for (int64_t i = 0; i < nn; i++)
        D_tot[i] = 2.0 * D_ao[i];
    if (!c->xc_only) {
        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, D_tot, 1, NULL, G_ao, nth);
        if (w->solv && gdft_solv_resp(w->solv, c->m, 1, D_tot, G_ao, 0)) {
            gdft_arena_free(mk);
            free(G_ao);
            return -1;
        }
    }
    const double hyb = (double)dc->job->func->hyb_x;
    if (!c->xc_only && hyb != 0.0) {
        double *K_ao = gdft_take_zeros((size_t)nn * sizeof(double));
        if (K_ao) {
            if (w->cosx != NULL && w->cosx_grid != NULL) {
                if (gdft_cosx_ex((const gdft_cosx *)w->cosx, bl, dc->job->ci, &w->cosx_grid->xc_grid,
                        c->m->atm, c->m->natm, c->m->bas, c->m->nbas, c->m->env, (int)c->m->env_len,
                        D_ao, nth, K_ao) == 0) {
                    for (int64_t i = 0; i < nn; i++) G_ao[i] -= hyb * K_ao[i];
                }
            } else if (!w->df.pack) {
                const int64_t o = c->no[0];
                if (o > 0 && c->occ[0] && dc->S_ao) {
                    double *sc = gdft_take((size_t)(n * o) * sizeof(double));
                    double *l_ao = gdft_take((size_t)(n * o) * sizeof(double));
                    if (sc && l_ao) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, dc->S_ao, n, c->occ[0], o, 0.0, sc, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, D_ao, n, sc, o, 0.0, l_ao, o);
                        if (gdft_df_tk(bl, w->dfb, w->df.mf.nfit, n, c->occ[0], o, l_ao, 1, 64, K_ao, nth) == 0) {
                            for (int64_t i = 0; i < n; i++)
                                for (int64_t j = 0; j < n; j++)
                                    G_ao[i * n + j] -= hyb * (K_ao[i * n + j] + K_ao[j * n + i]);
                        }
                    }
                }
            }
        }
    }
    if (dc->job->func->is_dft) {
        double *xc_ao = gdft_take_zeros((size_t)nn * sizeof(double));
        if (xc_ao) {
            const gdft_grid *guse = c->use_coarse_xc ? &c->coarse_grid : c->grid;
            const double *muse = c->use_coarse_xc ? c->coarse_map : c->map;
            if (gdft_xc_resp_ao(&c->m->xc_basis, &guse->xc_grid, bl, dc->job->func->level, 1, 1,
                    D_ao, muse, nth, 1, xc_ao) == 0) {
                for (int64_t i = 0; i < nn; i++)
                    G_ao[i] += xc_ao[i];
            }
        }
    }
    gdft_arena_free(mk);
    const int rc = gdft_bcsr_from_dense(n, X->blk_sz, G_ao, 1e-12, GX);
    free(G_ao);
    return rc;
}

static int cphf_dcpscf_g_cb(void *vctx, const double *D_ao, double *G_ao) {
    const cphf_dcpscf_ctx *dc = (const cphf_dcpscf_ctx *)vctx;
    const int64_t n = dc->w->n, nn = n * n;
    const gdft_dfit *d = &dc->w->df;
    const gdft_mark mk = gdft_arena_mark();
    double *fit = gdft_take((size_t)(d->naux + 1) * sizeof(double));
    memset(G_ao, 0, (size_t)nn * sizeof(double));
    gdft_df_coul(dc->job->bl, d->store, &d->mf, n, d->pack, D_ao, 1, fit, G_ao, dc->job->nthreads);
    const double hyb = (double)dc->job->func->hyb_x;
    if (hyb != 0.0 && !d->pack && dc->c && dc->c->no[0] > 0 && dc->c->occ[0] && dc->S_ao) {
        const int64_t o = dc->c->no[0];
        double *K_ao = gdft_take_zeros((size_t)nn * sizeof(double));
        double *sc = gdft_take((size_t)(n * o) * sizeof(double));
        double *l_ao = gdft_take((size_t)(n * o) * sizeof(double));
        if (K_ao && sc && l_ao) {
            dc->job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, dc->S_ao, n, dc->c->occ[0], o, 0.0, sc, o);
            dc->job->bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, D_ao, n, sc, o, 0.0, l_ao, o);
            if (gdft_df_tk(dc->job->bl, d->store, d->mf.nfit, n, dc->c->occ[0], o, l_ao, 1, 64, K_ao, dc->job->nthreads) == 0) {
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        G_ao[i * n + j] -= 0.5 * hyb * (K_ao[i * n + j] + K_ao[j * n + i]);
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}


static int cphf_solve_bcsr_mo(const cphf_t *c, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t cnt, const double *rhs, double *sol, double *res) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, o = c->no[0], v = c->nv[0], dim = o * v;
    if (n <= 0 || o <= 0 || v <= 0 || dim != c->dim || !w->C || !w->eps || !w->D)
        return -1;
    double *S_ao = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, job->nthreads);
    if (!S_ao)
        return -1;
    const gdft_mark mk = gdft_arena_mark();
    double *SC = gdft_take((size_t)nn * sizeof(double));
    double *SCe = gdft_take((size_t)nn * sizeof(double));
    double *F_ao = gdft_take((size_t)nn * sizeof(double));
    double *P_half = gdft_take((size_t)nn * sizeof(double));
    double *SCo = gdft_take((size_t)(n * o) * sizeof(double));
    double *SCv = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * v) * sizeof(double));
    double *Fx_ao = gdft_take((size_t)nn * sizeof(double));
    double *Dx_ao = gdft_take((size_t)nn * sizeof(double));
    double *SDx = gdft_take((size_t)nn * sizeof(double));
    if (!SC || !SCe || !F_ao || !P_half || !SCo || !SCv || !tmp || !Fx_ao || !Dx_ao || !SDx) {
        gdft_arena_free(mk);
        free(S_ao);
        return -1;
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_ao, n, w->C, n, 0.0, SC, n);
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t q = 0; q < n; q++)
            SCe[mu * n + q] = SC[mu * n + q] * w->eps[q];
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, SCe, n, SC, n, 0.0, F_ao, n);
    for (int64_t i = 0; i < nn; i++)
        P_half[i] = 0.5 * w->D[i];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, S_ao, n, c->occ[0], o, 0.0, SCo, o);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, S_ao, n, c->virt[0], v, 0.0, SCv, v);
    const int64_t blk_sz = (n >= 64) ? 16 : 8;
    gdft_bcsr Fb, Db, Sb;
    const char *env_dbf = getenv("GDFT_DCPSCF_BCSR");
    const int force_dbf = (env_dbf && env_dbf[0] == '1');
    int ok = (gdft_bcsr_from_dense(n, blk_sz, F_ao, 1e-12, &Fb) == 0
        && Fb.nblk > 0
        && (force_dbf || (6.0 * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk)) * ((double)Fb.nnz_blk / (double)(Fb.nblk * Fb.nblk))) < 1.0)
        && gdft_bcsr_from_dense(n, blk_sz, P_half, 1e-12, &Db) == 0
        && gdft_bcsr_from_dense(n, blk_sz, S_ao, 1e-12, &Sb) == 0);
    cphf_dcpscf_ctx dctx = { c, w, job, S_ao };
    gdft_dcpscf_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.tau_blk = 1e-10;
    cfg.tol = 1e-9;
    cfg.max_iter = 300;
    for (int64_t k = 0; k < cnt && ok; k++) {
        const gdft_mark kmk = gdft_arena_mark();
        /* Fx_ao = -(SCo * rhs_k * SCv^T + SCv * rhs_k^T * SCo^T) */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, -1.0, SCo, o, rhs + k * dim, v, 0.0, tmp, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tmp, v, SCv, v, 0.0, Fx_ao, n);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = i; j < n; j++) {
                const double symv = Fx_ao[i * n + j] + Fx_ao[j * n + i];
                Fx_ao[i * n + j] = symv;
                Fx_ao[j * n + i] = symv;
            }
        gdft_bcsr Fxb, Dxb;
        int iters = 0;
        if (gdft_bcsr_from_dense(n, blk_sz, Fx_ao, 1e-12, &Fxb) != 0
            || gdft_dcpscf_solve_bcsr(bl, &Fb, &Db, &Sb, &Fxb, NULL, cphf_dcpscf_bcsr_g_cb, &dctx,
                   &cfg, &Dxb, &iters, job->nthreads) != 0) {
            ok = 0;
        } else {
            gdft_bcsr_to_dense(&Dxb, Dx_ao);
            /* U_k = (SCo)^T * Dx_ao * SCv */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, Dx_ao, n, SCv, v, 0.0, tmp, v);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, SCo, o, tmp, v, 0.0, sol + k * dim, v);
            memset(res + k * dim, 0, (size_t)dim * sizeof(double));
        }
        gdft_arena_free(kmk);
    }
    gdft_arena_free(mk);
    free(S_ao);
    return ok ? 0 : -1;
}

int gdft_cphf_polar(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, double *polar) {
    GDFT_SPAN_FN("drv");
    cphf_t c;
    if (cphf_init(&c, w, job, m, grid, 3))
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t dim = c.dim;
    const int ns = m->nspin;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    double *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
    if (!dip) {
        cphf_free(&c);
        return -1;
    }
    enum { POL_BCSR_BSZ = 16, POL_BCSR_MIN_BLKS = 16 };
    const char *env_dc = getenv("GDFT_DCPSCF");
    const char *env_db = getenv("GDFT_DCPSCF_BCSR");
    const int force_bcsr_dc = (env_db && env_db[0] == '1');
    const int force_dc = (env_dc && env_dc[0] == '1');
    const int disable_bcsr_dc = (env_db && env_db[0] == '0');
    const int auto_bcsr_dc = (!disable_bcsr_dc && w->n >= POL_BCSR_BSZ * POL_BCSR_MIN_BLKS
        && job->func && job->func->hyb_x == 0.0 && job->func->hyb_lr == 0.0);
    if (ns == 1 && (force_bcsr_dc || auto_bcsr_dc || force_dc) && w->C && w->eps && w->D) {
        const int64_t n = w->n, nn = n * n, nmo = w->nmo;
        double *S_ao = gdft_vec_ints(job->ci->ovlp, m, m->env, 1, job->nthreads);
        if (S_ao && nmo == n) {
            const gdft_mark dmk = gdft_arena_mark();
            double *SC = gdft_take((size_t)nn * sizeof(double));
            double *SCe = gdft_take((size_t)nn * sizeof(double));
            double *F_ao = gdft_take((size_t)nn * sizeof(double));
            double *Dx = gdft_take((size_t)(3 * nn) * sizeof(double));
            double *P_half = gdft_take((size_t)nn * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_ao, n, w->C, n, 0.0, SC, n);
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t p = 0; p < n; p++)
                    SCe[mu * n + p] = SC[mu * n + p] * w->eps[p];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, SCe, n, SC, n, 0.0, F_ao, n);
            for (int64_t i = 0; i < nn; i++)
                P_half[i] = 0.5 * w->D[i];
            cphf_dcpscf_ctx dctx = { &c, w, job, S_ao };
            int d_ok = 1;
            const int use_bcsr_dc = (job->func && job->func->hyb_x == 0.0 && job->func->hyb_lr == 0.0)
                && (force_bcsr_dc || (!disable_bcsr_dc && n >= POL_BCSR_BSZ * POL_BCSR_MIN_BLKS));
            if (use_bcsr_dc) {
                const int64_t blk_sz = (n >= 64) ? 16 : 8;
                gdft_bcsr Fb, Db, Sb;
                if (gdft_bcsr_from_dense(n, blk_sz, F_ao, 1e-12, &Fb) == 0
                    && gdft_bcsr_from_dense(n, blk_sz, P_half, 1e-12, &Db) == 0
                    && gdft_bcsr_from_dense(n, blk_sz, S_ao, 1e-12, &Sb) == 0) {
                    gdft_dcpscf_cfg cfg;
                    memset(&cfg, 0, sizeof(cfg));
                    cfg.tau_blk = 1e-10;
                    cfg.tol = 1e-9;
                    cfg.max_iter = 300;
                    for (int a = 0; a < 3 && d_ok; a++) {
                        gdft_bcsr Fxb, Dxb;
                        int iters = 0;
                        if (gdft_bcsr_from_dense(n, blk_sz, dip + a * nn, 1e-12, &Fxb) != 0
                            || gdft_dcpscf_solve_bcsr(bl, &Fb, &Db, &Sb, &Fxb, NULL, cphf_dcpscf_bcsr_g_cb, &dctx,
                                   &cfg, &Dxb, &iters, job->nthreads) != 0) {
                            d_ok = 0;
                        } else {
                            gdft_bcsr_to_dense(&Dxb, Dx + a * nn);
                        }
                    }
                } else {
                    d_ok = 0;
                }
            } else {
                for (int a = 0; a < 3 && d_ok; a++) {
                    int iters = 0;
                    if (gdft_dcpscf_solve(bl, n, F_ao, S_ao, w->C, P_half, dip + a * nn, NULL, cphf_dcpscf_g_cb, &dctx,
                            1e-8, 1e-9, 80, Dx + a * nn, &iters) != 0)
                        d_ok = 0;
                }
            }
            if (d_ok) {
                for (int a = 0; a < 3; a++) {
                    for (int b = 0; b < 3; b++) {
                        double tr = 0.0;
                        const double *da = Dx + a * nn, *mb = dip + b * nn;
                        for (int64_t i = 0; i < nn; i++)
                            tr += da[i] * mb[i];
                        polar[a * 3 + b] = -2.0 * tr;
                    }
                }
                gdft_arena_free(dmk);
                free(S_ao);
                free(dip);
                cphf_free(&c);
                return 0;
            }
            gdft_arena_free(dmk);
        }
        free(S_ao);
    }
    double *rhs = calloc((size_t)(3 * dim + 1), sizeof(double));
    double *sol = malloc((size_t)(3 * dim + 1) * sizeof(double));
    double *res = malloc((size_t)(3 * dim + 1) * sizeof(double));
    double *over = calloc(9, sizeof(double));
    int status = !rhs || !sol || !res || !over;
    for (int s = 0; s < ns && !status; s++) {
        const int64_t o = c.no[s], v = c.nv[s];
        double *mo = malloc((size_t)(3 * o * v + 1) * sizeof(double));
        status = !mo;
        if (!status) {
            to_mo(&c, s, 3, dip, c.virt[s], v, mo);
            for (int a = 0; a < 3; a++)
                memcpy(rhs + a * dim + c.off[s], mo + a * o * v, (size_t)(o * v) * sizeof(double));
        }
        free(mo);
    }
    if (!status && w->n >= 150 && ns == 1 && getenv("GDFT_GPU") != NULL && getenv("GDFT_GPU")[0] != '0') {
        gdft_gpu_dev *gdev = NULL;
        if (gdft_gpu_init_hw(0, &gdev) == GDFT_GPU_OK && gdev) {
            int g_iters = 0;
            double g_rel = 1.0;
            if (gdft_gpu_cphf_refine_d(gdev, w->df.naux, w->n, c.no[0], c.nv[0], 3, (double)job->func->hyb_x,
                    NULL, NULL, NULL, NULL, NULL, rhs, cphf_gpu_apply_cb, &c, c.err, 32, sol, &g_iters, &g_rel) == 0) {
                memset(res, 0, (size_t)(3 * dim + 1) * sizeof(double));
                gdft_gpu_shutdown(gdev);
                goto polar_finish;
            }
            gdft_gpu_shutdown(gdev);
        }
    }
    if (!status)
        status = solve(&c, 3, rhs, sol, res);
polar_finish:
    for (int e = 0; e < 9; e++)
        polar[e] = 0.0;
    if (!status && dim) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, rhs, dim, sol, dim, 0.0, over, 3);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, sol, dim, res, dim, 1.0, over, 3);
        for (int e = 0; e < 9; e++)
            polar[e] = 2.0 * wgt * (double)over[e];
    }
    free(rhs), free(sol), free(res), free(dip), free(over);
    cphf_free(&c);
    return status ? -1 : 0;
}

int gdft_cphf_zvec_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nrhs, const double *rhs, double *sol) {
    GDFT_SPAN_FN("drv");
    if (nrhs <= 0)
        return 0;
    const int sv_bl_entry = (job->bl && job->bl->get_threads) ? job->bl->get_threads() : 0;
    if (job->bl && job->bl->set_threads && job->nthreads > 1)
        job->bl->set_threads(job->nthreads);
    cphf_t c;
    if (cphf_init(&c, w, job, m, grid, nrhs)) {
        cphf_free(&c);
        if (job->bl && job->bl->set_threads && sv_bl_entry > 0)
            job->bl->set_threads(sv_bl_entry);
        return -1;
    }
    if (job->cphf_conv <= 0.0)
        c.err = CPHF_CORR_ERR;
    double *res = malloc((size_t)(nrhs * c.dim + 1) * sizeof(double));
    int status = !res;
    if (!status)
        status = solve(&c, nrhs, rhs, sol, res);
    free(res);
    cphf_free(&c);
    if (job->bl && job->bl->set_threads && sv_bl_entry > 0)
        job->bl->set_threads(sv_bl_entry);
    return status ? -1 : 0;
}

int gdft_cphf_zvec(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *rhs, double *sol) {
    return gdft_cphf_zvec_batch(w, job, m, grid, 1, rhs, sol);
}

/* Dual-Basis DB-CPHF Projection from primary basis s to large basis L */

int gdft_db_cphf_solve(const gdft_blas *blas, const gdft_dual_bas_ctx *db, int64_t npert,
    const double *restrict resp_s, double *restrict resp_L, int nthreads) {
    if (!blas || !db || !db->S_LL || !db->S_Ls || !resp_s || !resp_L || npert <= 0)
        return -1;
    (void)nthreads;
    const int64_t nL = db->n_L, ns = db->n_s;
    const gdft_mark mark = gdft_arena_mark();
    double *Lfac = gdft_take((size_t)nL * (size_t)nL * sizeof(double));
    memcpy(Lfac, db->S_LL, (size_t)nL * (size_t)nL * sizeof(double));
    int64_t info = 0;
    blas->dpotrf("U", &nL, Lfac, &nL, &info, 1);
    if (info != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    /* P_proj = S_LL^{-1} * S_Ls (nL x ns) */
    double *Pproj = gdft_take((size_t)nL * (size_t)ns * sizeof(double));
    memcpy(Pproj, db->S_Ls, (size_t)nL * (size_t)ns * sizeof(double));
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, NO_TRANS, NON_UNIT, nL, ns, 1.0, Lfac, nL, Pproj, ns);
    blas->dtrsm(ROW_MAJOR, SIDE_LEFT, LOWER, TRANS, NON_UNIT, nL, ns, 1.0, Lfac, nL, Pproj, ns);

    double *tmp = gdft_take((size_t)nL * (size_t)ns * sizeof(double));
    for (int64_t p = 0; p < npert; p++) {
        const double *Rs = resp_s + p * ns * ns;
        double *Rl = resp_L + p * nL * nL;
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nL, ns, ns, 1.0, Pproj, ns, Rs, ns, 0.0, tmp, ns);
        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nL, nL, ns, 1.0, tmp, ns, Pproj, ns, 0.0, Rl, nL);
    }
    gdft_arena_free(mark);
    return 0;
}
