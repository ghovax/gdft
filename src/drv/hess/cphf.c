#include "gdft/gdft_sym.h"
/* Coupled-perturbed Hartree-Fock and Kohn-Sham equations of the nuclear and electric-field perturbations, and the
 * Hessian, dipole derivatives and polarizability they complete.
 * Response cap and residual tolerance: job->cphf_maxit caps the Krylov restarts (non-positive keeps CPHF_MAXIT
 * below) and job->cphf_conv overrides CPHF_ERR (non-positive keeps it); a solve whose residual stays above
 * _CPHF_RES_SLOP times the resolved tolerance when the subspace restarts are exhausted returns -1, so the
 * Hessian/polarizability caller fails loudly like Gaussian. The Grid leg refines the quadrature through
 * the grid the caller builds at job->grid_lvl (gdft_grid_init_job), which the Hessian and polarizability paths
 * already honor. */
#include "../../../include/gdft/gdft_la.h"
#include "../../../include/gdft/gdft_pg.h"
#include "gdft_arena.h"
#include "hess.h"
#include <stdatomic.h>

/* trial vectors of one response build, and Krylov iterations before the solve gives up */
enum { CPHF_BATCH = 128,
    CPHF_TK = 32,
    CPHF_MAXIT = 64,
    _CPHF_RES_SLOP = 10 };
/* preconditioned residual at convergence in float64 for sub-0.05 cm-1 harmonic frequencies */
static const double CPHF_ERR = 1e-9;
/* correlated derivatives are first order in CPHF response error: 1e-11 eliminates mode drift */
static const double CPHF_CORR_ERR = 1e-11;
/* directions below this share of the target or of the largest singular value are dropped */
static const double DIR_FLR = 0.25, RANK_FLR = 1e-13;
/* Krylov subspace restart multiplier per RHS vector */
enum { _CPHF_SUB_MULT = 8, _CPHF_REC_MULT = 4 };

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
    c->err = job->cphf_conv > 0.0 ? job->cphf_conv : (job->cphf_tol > 0.0 ? job->cphf_tol : CPHF_ERR);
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
    if (!c->gaps || !c->left || !c->tmp)
        return -1;
    const int want_sym = gdft_job_sym_ok(job, m->natm);
    if (want_sym) {
        const gdft_mark smk = gdft_arena_mark();
        double *ovlp_s = gdft_take_zeros((size_t)nn * sizeof(double));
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
                    double *sc_tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
                    double *us_tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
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
                }
            }
            gdft_arena_free(smk);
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
        if (c->hyb != 0.0 && nfit > 0 && o > 0) {
            c->b_oo[s] = gdft_big_alloc((size_t)nfit * (size_t)o * (size_t)o * sizeof(double));
            c->b_oa[s] = gdft_big_alloc(boa_bytes);
            if (c->b_oo[s] && c->b_oa[s]) {
                const gdft_blas *bl = job->bl;
                const int nth = job->nthreads;
                (void)nth;
                const int sv = bl->get_threads ? bl->get_threads() : 0;
                if (bl->set_threads)
                    bl->set_threads(1);
                const int64_t qb = 8;
                _Atomic int oom = 0;
#pragma omp parallel num_threads(nth)
                {
                    const gdft_mark pm = gdft_arena_mark();
                    double *half = gdft_take((size_t)(qb * n * o) * sizeof(double));
                    double *bfull = gdft_df_store_is_pk(w->dfb) ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
                    const int bad = !half || (gdft_df_store_is_pk(w->dfb) && !bfull);
                    if (bad) atomic_store_explicit(&oom, 1, memory_order_relaxed);
#pragma omp for schedule(static)
                    for (int64_t q0 = 0; q0 < nfit; q0 += qb) {
                        if (bad) continue;
                        const int64_t qn = (nfit - q0) < qb ? (nfit - q0) : qb;
                        if (gdft_df_store_is_pk(w->dfb)) {
                            for (int64_t k = 0; k < qn; k++) {
                                gdft_df_pk_unpack_one(w->dfb, q0 + k, bfull);
                                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, bfull, n, c->occ[s], o,
                                    0.0, half + k * n * o, o);
                            }
                        } else {
                            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, qn * n, o, n, 1.0, gdft_df_store_dense(w->dfb) + q0 * nn, n, c->occ[s], o,
                                0.0, half, o);
                        }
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
                if (bl->set_threads && sv > 0)
                    bl->set_threads(sv);
                if (oom) { cphf_free(c); return -1; }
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
    enum { C2F_K_ITER = 12, C2F_K_DC = 2, C2F_K_SETUP = 4, C2F_MIN_RHS = 9 };
    const int want_c2f = (job->grid_lvl != 1 && max_batch >= C2F_MIN_RHS);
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
    const int is_pk = gdft_df_store_is_pk(w->dfb);
    if (is_pk && gdft_df_store_ensure(w->dfb) != 0)
        return -1;
    const gdft_mark am = gdft_arena_mark();
    double *v_parts = gdft_take_zeros((size_t)nth * (size_t)lon * sizeof(double));
    double *t2_parts = gdft_take_zeros((size_t)nth * (size_t)lom * sizeof(double));
    double *left_p = gdft_take((size_t)lon * sizeof(double));
    int *fail_pad = gdft_take_zeros((size_t)(nth * 16) * sizeof(int));
    if (!v_parts || !t2_parts || !left_p || !fail_pad) {
        gdft_arena_free(am);
        return -1;
    }
    /* Pack left_s (len, o, n) -> left_p (o, len * n) so T1 contracts all len RHS in one BLAS-3 GEMM per q. */
    for (int64_t i = 0; i < o; i++)
        for (int64_t k = 0; k < len; k++)
            memcpy(left_p + (i * len + k) * n, left_s + (k * o + i) * n, (size_t)n * sizeof(double));
    const int sv = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const gdft_mark tm = gdft_arena_mark();
        double *w_p = gdft_take((size_t)lon * sizeof(double));
        double *w_blk = gdft_take((size_t)lon * sizeof(double));
        double *m_t = gdft_take((size_t)(lo * o) * sizeof(double));
        double *m_pack = gdft_take((size_t)(lo * o) * sizeof(double));
        double *bfull = is_pk ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
        const int loc_fail = !w_p || !w_blk || !m_t || !m_pack || (is_pk && !bfull);
        if (loc_fail)
            fail_pad[tid * 16] = 1;
        double *v_loc = v_parts + (size_t)tid * (size_t)lon;
        double *t2_loc = t2_parts + (size_t)tid * (size_t)lom;
#pragma omp for schedule(static)
        for (int64_t q = 0; q < nfit; q++) {
            if (loc_fail)
                continue;
            const double *boo_q = c->b_oo[s] + q * o * o;
            const double *boa_q = c->b_oa[s] + q * o * nmo;
            /* T1: W_p (o, len*n) = B^q_oo @ left_p; unpack to w_blk (len*o, n); V_all += w_blk @ B^q */
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, len * n, o, 1.0, boo_q, o, left_p, len * n, 0.0, w_p, len * n);
            for (int64_t k = 0; k < len; k++)
                for (int64_t i = 0; i < o; i++)
                    memcpy(w_blk + (k * o + i) * n, w_p + (i * len + k) * n, (size_t)n * sizeof(double));
            const double *bq = is_pk ? bfull : (gdft_df_store_dense(w->dfb) + q * nn);
            if (is_pk)
                gdft_df_pk_unpack_nz(w->dfb, q, bfull);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, lo, n, n, 1.0, w_blk, n, bq, n, 1.0, v_loc, n);
            /* T2 (batched MO): M_T (len*o, o) = rot_s @ (B^q_oa)^T; transpose o x o blocks -> M_pack; T2 += M_pack @ B^q_oa */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, lo, o, nmo, 1.0, rot_s, nmo, boa_q, nmo, 0.0, m_t, o);
            for (int64_t k = 0; k < len; k++) {
                const double *mtk = m_t + k * o * o;
                double *mpk = m_pack + k * o * o;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        mpk[i * o + j] = mtk[j * o + i];
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, lo, nmo, o, 1.0, m_pack, o, boa_q, nmo, 1.0, t2_loc, nmo);
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && sv > 0)
        bl->set_threads(sv);
    int failed = 0;
    for (int t_i = 0; t_i < nth; t_i++)
        failed |= fail_pad[t_i * 16];
    if (failed) {
        gdft_arena_free(am);
        return -1;
    }

    /* Reduce v_parts -> v_parts[0] and t2_parts -> t2_parts[0], then project V with C_all and subtract hyb*(T1+T2). */
    const double neg_hyb = -c->hyb;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int64_t e = 0; e < lon; e++) {
        double acc = v_parts[e];
        for (int t_i = 1; t_i < nth; t_i++)
            acc += v_parts[(size_t)t_i * (size_t)lon + e];
        v_parts[e] = acc;
    }
#pragma omp parallel for num_threads(nth) schedule(static)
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
static int potential_ao(cphf_t *c, int64_t cnt, const double *const *rot, double *const *out, double *ao_out) {
    const gdft_blas *bl = c->job->bl;
    const gdft_wfn *w = c->w;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n;
    const int ns = c->ns, nth = c->job->nthreads;
    int all_boa = w->dfb != NULL && w->df.mf.nfit > 0;
    for (int s = 0; s < ns; s++)
        if (c->no[s] > 0 && !c->b_oa[s])
            all_boa = 0;
    const int use_mo_j = !c->xc_only && !ao_out && !w->solv && all_boa;
    const int has_lr = !c->xc_only && c->hyb_lr != 0.0 && w->df_lr.store != NULL;
    const int has_k = !c->xc_only && ((c->hyb != 0.0 && w->dfb) || has_lr);
    const int use_mo_k = !c->xc_only && !ao_out && c->hyb != 0.0 && all_boa;
    const int has_ao_ex = has_k && (!use_mo_k || has_lr);
    const int need_ao_sym = (!c->xc_only && !use_mo_j) || (ao_out && c->job->func->is_dft);
    for (int64_t first = 0; first < cnt; first += c->batch) {
        const int64_t len = cnt - first < c->batch ? cnt - first : c->batch;
        const gdft_mark pm = gdft_arena_mark();
        double *sym_buf = need_ao_sym ? gdft_take_zeros((size_t)(len * (ns + 1) * nn) * sizeof(double)) : NULL;
        double *coul_buf = (!c->xc_only && !use_mo_j) ? gdft_take((size_t)(len * nn) * sizeof(double)) : NULL;
        double *ex_buf = has_ao_ex ? gdft_take((size_t)(ns * len * nn) * sizeof(double)) : NULL;
        if ((need_ao_sym && !sym_buf) || (!c->xc_only && !use_mo_j && !coul_buf) || (has_ao_ex && !ex_buf)) {
            gdft_arena_free(pm);
            return -1;
        }
        double *sym_s = sym_buf ? sym_buf + len * nn : NULL;
        double *lefts[2] = { NULL, NULL };
        int64_t left_off = 0;
        for (int s = 0; s < ns; s++) {
            const int64_t o = c->no[s];
            lefts[s] = c->left + left_off;
            left_off += len * o * n;
            if (!o)
                continue;
            const double *rs = rot[s] + first * o * nmo;
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, len * o, n, nmo, 1.0, rs, nmo, c->all[s], nmo, 0.0, lefts[s], n);
            if (has_ao_ex) {
                for (int64_t k = 0; k < len; k++)
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t i = 0; i < o; i++)
                            c->right[s][(k * n + r) * o + i] = lefts[s][(k * o + i) * n + r];
            }
            if (need_ao_sym) {
                const double both = ns == 1 ? 2.0 : 1.0;
                for (int64_t k = 0; k < len; k++) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, o, 1.0, c->occ[s], o, lefts[s] + k * o * n, n, 0.0,
                        c->tmp, n);
                    gdft_symz(n, c->tmp, 1.0, 1.0, 0, c->tmp + nn, nth);
                    for (int64_t e = 0; e < nn; e++) {
                        const double v_sym = c->tmp[nn + e];
                        sym_buf[k * nn + e] += both * v_sym;
                        sym_s[(s * len + k) * nn + e] = v_sym;
                    }
                }
            }
            if (has_ao_ex) {
                double *exs = ex_buf + s * len * nn;
                if (c->hyb != 0.0 && !use_mo_k) {
                    if (gdft_df_tk_store(bl, w->dfb, w->df.mf.nfit, n, c->occ[s], o, c->right[s], len, CPHF_TK, exs, nth)) {
                        gdft_arena_free(pm);
                        return -1;
                    }
                    for (int64_t e = 0; e < len * nn; e++)
                        exs[e] *= c->hyb;
                } else {
                    memset(exs, 0, (size_t)(len * nn) * sizeof(double));
                }
                if (has_lr) {
                    const gdft_mark lrm = gdft_arena_mark();
                    double *ex_lr = gdft_take((size_t)(len * nn) * sizeof(double));
                    if (!ex_lr || gdft_df_tk_store(bl, w->df_lr.store, w->df_lr.mf.nfit, n, c->occ[s], o, c->right[s], len, CPHF_TK, ex_lr, nth)) {
                        gdft_arena_free(lrm);
                        gdft_arena_free(pm);
                        return -1;
                    }
                    for (int64_t e = 0; e < len * nn; e++)
                        exs[e] += c->hyb_lr * ex_lr[e];
                    gdft_arena_free(lrm);
                }
            }
        }
        if (!c->xc_only && !use_mo_j) {
            gdft_df_coul_store(bl, w->dfb, &w->df.mf, n, w->df.pack, sym_buf, len, NULL, coul_buf, nth);
            if (w->solv && gdft_solv_resp(w->solv, c->m, len, sym_buf, coul_buf, 0)) {
                gdft_arena_free(pm);
                return -1;
            }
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
                    muse, nth, c->batch, xc)) {
                gdft_arena_free(pm);
                return -1;
            }
        }
        double *cq = NULL;
        if (use_mo_j) {
            const int64_t nfit = w->df.mf.nfit;
            cq = gdft_take_zeros((size_t)(len * nfit) * sizeof(double));
            if (!cq) {
                gdft_arena_free(pm);
                return -1;
            }
            const double jfac = ns == 1 ? 4.0 : 2.0;
            for (int s = 0; s < ns; s++) {
                const int64_t o = c->no[s];
                if (!o)
                    continue;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, len, nfit, o * nmo, jfac, rot[s] + first * o * nmo, o * nmo,
                    c->b_oa[s], o * nmo, 1.0, cq, nfit);
            }
        }
        for (int s = 0; s < ns; s++) {
            const int64_t o = c->no[s];
            if (!o)
                continue;
            if (c->xc_only && !ao_out) {
                double *dst = out[s] + first * o * nmo;
                if (c->job->func->is_dft)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, len * o, nmo, n, 2.0, c->xc[s], n, c->all[s], nmo, 0.0,
                        dst, nmo);
                else
                    memset(dst, 0, (size_t)(len * o * nmo) * sizeof(double));
                continue;
            }
            if (use_mo_j && !has_ao_ex) {
                double *dst = out[s] + first * o * nmo;
                const int64_t nfit = w->df.mf.nfit;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, len, o * nmo, nfit, 1.0, cq, nfit, c->b_oa[s], o * nmo, 0.0,
                    dst, o * nmo);
                if (c->job->func->is_dft)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, len * o, nmo, n, 2.0, c->xc[s], n, c->all[s], nmo, 1.0,
                        dst, nmo);
                if (use_mo_k && cphf_ex_mo(c, s, len, rot[s] + first * o * nmo, lefts[s], dst)) {
                    gdft_arena_free(pm);
                    return -1;
                }
                continue;
            }
            const int sv_k = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads)
                bl->set_threads(1);
#pragma omp parallel for num_threads(nth) schedule(static)
            for (int64_t k = 0; k < len; k++) {
                double *dst = out[s] + (first + k) * o * nmo;
                const gdft_mark km = gdft_arena_mark();
                double *v = gdft_take((size_t)nn * sizeof(double));
                double *half = gdft_take((size_t)(o * n) * sizeof(double));
                if (!v || !half) {
                    gdft_arena_free(km);
                    continue;
                }
                const double *ex = has_ao_ex ? ex_buf + (s * len + k) * nn : NULL;
                const double *j = use_mo_j ? NULL : coul_buf + k * nn;
                if (has_ao_ex && j)
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            v[a * n + b] = j[a * n + b] - (ex[a * n + b] + ex[b * n + a]);
                else if (has_ao_ex)
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            v[a * n + b] = -(ex[a * n + b] + ex[b * n + a]);
                else
                    for (int64_t e = 0; e < nn; e++)
                        v[e] = j[e];
                if (ao_out)
                    memcpy(ao_out + (s * cnt + first + k) * nn, v, (size_t)nn * sizeof(double));
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, c->occ[s], o, v, n, 0.0, half, n);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 1.0, half, n, c->all[s], nmo, 0.0, dst, nmo);
                if (c->job->func->is_dft)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 2.0, c->xc[s] + k * o * n, n, c->all[s], nmo,
                        1.0, dst, nmo);
                gdft_arena_free(km);
            }
            if (bl->set_threads && sv_k > 0)
                bl->set_threads(sv_k);
            if (use_mo_j) {
                const int64_t nfit = w->df.mf.nfit;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, len, o * nmo, nfit, 1.0, cq, nfit, c->b_oa[s], o * nmo, 1.0,
                    out[s] + first * o * nmo, o * nmo);
            }
            if (use_mo_k && cphf_ex_mo(c, s, len, rot[s] + first * o * nmo, lefts[s], out[s] + first * o * nmo)) {
                gdft_arena_free(pm);
                return -1;
            }
        }
        if (ao_out && c->job->func->is_dft) {
            const gdft_mark xam = gdft_arena_mark();
            double *xc_ao = gdft_take_zeros((size_t)(ns * len * nn) * sizeof(double));
            if (!xc_ao) {
                gdft_arena_free(pm);
                return -1;
            }
            const double *xc_in = ns == 1 ? sym_buf : sym_s;
            const gdft_grid *guse = c->use_coarse_xc ? &c->coarse_grid : c->grid;
            const double *muse = c->use_coarse_xc ? c->coarse_map : c->map;
            int xst = gdft_xc_resp_ao(&c->m->xc_basis, &guse->xc_grid, bl, c->job->func->level, ns, len,
                xc_in, muse, nth, len, xc_ao);
            if (!xst) {
                for (int s = 0; s < ns; s++) {
                    double *dst = ao_out + (s * cnt + first) * nn;
                    const double *src = xc_ao + s * len * nn;
                    for (int64_t e = 0; e < len * nn; e++)
                        dst[e] += src[e];
                }
            }
            gdft_arena_free(xam);
            if (xst) {
                gdft_arena_free(pm);
                return -1;
            }
        }
        gdft_arena_free(pm);
    }
    return 0;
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
static int cphf_apply(void *vctx, int64_t cnt, const double *x, double *out) {
    cphf_t *c = vctx;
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
        status = potential_ao(c, cnt, (const double *const *)rot, pot, NULL);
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
static void cphf_iter_cb(void *vctx, int iter, double max_rel, double tol, int nconv, int total) {
    cphf_t *c = vctx;
    if (!c->use_coarse_xc && c->job->on_cphf && total > 0)
        c->job->on_cphf(c->job->cphf_ctx, 4, iter, max_rel, tol, nconv, total);
}

static int solve_krylov(cphf_t *c, int64_t cnt, const double *rhs, double *sol, double *res,
    double tol_err, int use_rec) {
    const int64_t dim = c->dim;
    if (!dim || !cnt)
        return 0;
    int64_t cap = cnt * _CPHF_SUB_MULT;
    if (cap < 2 * cnt)
        cap = 2 * cnt;
    if (cap > cnt * c->maxit)
        cap = cnt * c->maxit;
    if (cap > dim)
        cap = dim;

    gdft_krylov_recycle rec = { 0 };
    gdft_krylov_recycle *rec_ptr = NULL;
    if (use_rec) {
        int64_t want_cap = cnt * _CPHF_REC_MULT;
        if (want_cap > cap / 2)
            want_cap = cap / 2;
        if (want_cap > c->rec_cap) {
            double *rb = realloc(c->rec_basis, (size_t)(want_cap * dim) * sizeof(double));
            double *rp = realloc(c->rec_prod, (size_t)(want_cap * dim) * sizeof(double));
            double *rr = realloc(c->rec_red, (size_t)(want_cap * want_cap) * sizeof(double));
            if (rb && rp && rr) {
                c->rec_basis = rb, c->rec_prod = rp, c->rec_red = rr;
                c->rec_cap = want_cap;
            }
        }
        if (c->rec_basis && c->rec_prod && c->rec_red && c->rec_cap > 0) {
            rec.size = c->rec_size;
            rec.cap = c->rec_cap;
            rec.basis = c->rec_basis;
            rec.prod = c->rec_prod;
            rec.red = c->rec_red;
            rec_ptr = &rec;
        }
    }

    const gdft_krylov_lin_cfg cfg = {
        .maxit = c->maxit,
        .maxsub = cap,
        .tol = tol_err,
        .res_slop = (double)_CPHF_RES_SLOP,
        .diag_flr = 1e-4,
        .dir_flr = DIR_FLR,
        .rank_flr = RANK_FLR,
        .symmetric = 1,
        .nthreads = c->job->nthreads,
        .on_iter = (!c->use_coarse_xc && c->job->on_cphf) ? cphf_iter_cb : NULL,
        .on_iter_ctx = c,
    };
    const int status = gdft_krylov_lin(c->job->bl, dim, cnt, cphf_apply, c, c->gaps, rhs, &cfg,
        rec_ptr, sol, res, NULL);
    if (!status && rec_ptr)
        c->rec_size = rec.size;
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
    double *ax_c = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *dx = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *dres = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *res_act = gdft_take((size_t)(cnt * dim) * sizeof(double));
    double *rhs_nrm = gdft_take((size_t)cnt * sizeof(double));
    double *df_ratio = gdft_take_zeros((size_t)cnt * sizeof(double));
    int64_t *act = gdft_take((size_t)cnt * sizeof(int64_t));
    if (!ax || !ax_c || !dx || !dres || !res_act || !rhs_nrm || !df_ratio || !act) {
        gdft_arena_free(mk);
        c->use_coarse_xc = 0;
        return solve_krylov(c, cnt, rhs, sol, res, c->err, 1);
    }
    for (int64_t k = 0; k < cnt; k++) {
        rhs_nrm[k] = 1.0 + sqrt(norm2(rhs + k * dim, dim));
        act[k] = k;
    }

    /* Inexact initial coarse-grid solve (coarse-vs-fine XC defect is O(1e-3), so refining past 1e-4 on dc=0 is wasted). */
    c->use_coarse_xc = 1;
    c->xc_only = 0;
    int status = solve_krylov(c, cnt, rhs, sol, res, fmax(c->err * 2.0, 1e-4), 1);
    int converged = 0;
    int64_t nact = cnt;
    const double *step_vec = sol;
    const double target = (double)_CPHF_RES_SLOP * c->err;
    for (int dc = 0; dc < 3 && !status && !converged; dc++) {
        c->xc_only = 1;
        c->use_coarse_xc = 0;
        status = cphf_apply(c, nact, step_vec, ax);
        if (!status) {
            c->use_coarse_xc = 1;
            status = cphf_apply(c, nact, step_vec, ax_c);
        }
        c->xc_only = 0;
        c->use_coarse_xc = 0;
        if (status)
            break;
        double max_rel = 0.0;
        int64_t next_act = 0;
        for (int64_t j = 0; j < nact; j++) {
            const int64_t k = act[j];
            double *rk = res + k * dim;
            const double *af = ax + j * dim;
            const double *ac = ax_c + j * dim;
            double df2 = 0.0;
            for (int64_t e = 0; e < dim; e++) {
                const double d = af[e] - ac[e];
                rk[e] -= d;
                df2 += d * d;
            }
            const double sn = sqrt(norm2(step_vec + j * dim, dim));
            if (sn > 1e-30) {
                const double r = sqrt(df2) / sn;
                if (r > df_ratio[k])
                    df_ratio[k] = r;
            }
            const double rel = sqrt(norm2(rk, dim)) / rhs_nrm[k];
            if (rel > max_rel)
                max_rel = rel;
            if (rel > target)
                act[next_act++] = k;
        }
        if (next_act == 0) {
            converged = 1;
            break;
        }
        nact = next_act;
        if (dc < 2) {
            for (int64_t j = 0; j < nact; j++)
                memcpy(res_act + j * dim, res + act[j] * dim, (size_t)dim * sizeof(double));
            const double dc_tol = dc == 0 ? fmax(c->err, 1e-5 * max_rel) : c->err;
            c->use_coarse_xc = 1;
            status = solve_krylov(c, nact, res_act, dx, dres, dc_tol, 1);
            c->use_coarse_xc = 0;
            if (!status) {
                int64_t rem_act = 0;
                for (int64_t j = 0; j < nact; j++) {
                    const int64_t k = act[j];
                    for (int64_t e = 0; e < dim; e++) {
                        sol[k * dim + e] += dx[j * dim + e];
                        res[k * dim + e] = dres[j * dim + e];
                    }
                    if (dc >= 1 && df_ratio[k] > 0.0) {
                        const double est = (sqrt(norm2(dres + j * dim, dim))
                            + 2.0 * df_ratio[k] * sqrt(norm2(dx + j * dim, dim))) / rhs_nrm[k];
                        if (est <= target)
                            continue;
                    }
                    if (rem_act != j)
                        memcpy(dx + rem_act * dim, dx + j * dim, (size_t)dim * sizeof(double));
                    act[rem_act++] = k;
                }
                if (rem_act == 0) {
                    converged = 1;
                    break;
                }
                nact = rem_act;
                step_vec = dx;
            }
        }
    }
    c->xc_only = 0;
    c->use_coarse_xc = 0;
    if (!status && !converged) {
        for (int64_t j = 0; j < nact; j++)
            memcpy(res_act + j * dim, res + act[j] * dim, (size_t)dim * sizeof(double));
        const int64_t sv_rec = c->rec_size;
        c->rec_size = 0;
        status = solve_krylov(c, nact, res_act, dx, dres, c->err, 0);
        c->rec_size = sv_rec;
        if (!status) {
            for (int64_t j = 0; j < nact; j++) {
                const int64_t k = act[j];
                for (int64_t e = 0; e < dim; e++) {
                    sol[k * dim + e] += dx[j * dim + e];
                    res[k * dim + e] = dres[j * dim + e];
                }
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
    return gdft_hess_run_nuc(w, job, m, grid, out, NULL);
}

typedef struct cphf_dcpscf_ctx_s cphf_dcpscf_ctx;
static int hess_build_raman_polard(cphf_t *c, const gdft_wfn *w, const gdft_job *job, const gdft_skel *sk,
    const double *sol, const double *dip, const double *irp, const gdft_cphf_nuc *nuc,
    const double *f_mo_all, const double *s_mo_all, double *tmp_mo, gdft_freq *out) {
    const gdft_blas *bl = job->bl;
    const int ns = c->ns;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n, dim = c->dim, nx = sk->nx;
    int status = 0;
    memset(out->polard, 0, (size_t)(9 * nx) * sizeof(double));
    double *f_rot[2] = { NULL, NULL }, *f_pot[2] = { NULL, NULL };
    double *f_ao = gdft_take((size_t)(ns * 3 * nn + 1) * sizeof(double));
    double *fe_mo = gdft_take((size_t)(ns * 3 * nmo * nmo + 1) * sizeof(double));
    double *ue_mo = gdft_take_zeros((size_t)(ns * 3 * nmo * nmo + 1) * sizeof(double));
    double *d_e = gdft_take((size_t)(3 * nn + 1) * sizeof(double));
    status = !f_ao || !fe_mo || !ue_mo || !d_e;
    for (int s = 0; s < ns && !status; s++) {
        f_rot[s] = gdft_take_zeros((size_t)(3 * c->no[s] * nmo + 1) * sizeof(double));
        f_pot[s] = gdft_take((size_t)(3 * c->no[s] * nmo + 1) * sizeof(double));
        if (!f_rot[s] || !f_pot[s])
            status = -1;
        else {
            const int64_t o = c->no[s], v = c->nv[s];
            for (int a = 0; a < 3; a++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t ci = 0; ci < v; ci++) {
                        const double u = sol[(nx + a) * dim + c->off[s] + i * v + ci];
                        f_rot[s][(a * o + i) * nmo + o + ci] = u;
                        ue_mo[((s * 3 + a) * nmo + o + ci) * nmo + i] = u;
                        ue_mo[((s * 3 + a) * nmo + i) * nmo + o + ci] = -u;
                    }
        }
    }
    if (!status)
        status = potential_ao(c, 3, (const double *const *)f_rot, f_pot, f_ao);
    for (int s = 0; s < ns && !status; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        const double *Cs = c->all[s];
        for (int a = 0; a < 3; a++) {
            double *fa = fe_mo + (s * 3 + a) * nmo * nmo;
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, f_ao + (s * 3 + a) * nn, n, 0.0, tmp_mo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, 1.0, tmp_mo, n, Cs, nmo, 0.0, fa, nmo);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, Cs, nmo, dip + a * nn, n, 0.0, tmp_mo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nmo, n, -1.0, tmp_mo, n, Cs, nmo, 1.0, fa, nmo);
            if (o > 0 && v > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, c->occ[s], o,
                    sol + (nx + a) * dim + c->off[s], v, 0.0, tmp_mo, v);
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
                        const int64_t x = 3 * sk->fn_atm[mu] + k;
                        out->polard[x * 9 + 3 * a + b] -= 2.0 * wgt * acc;
                        out->polard[x * 9 + 3 * b + a] -= 2.0 * wgt * acc;
                    }
                }
        if (o > 0) {
            double *pab = gdft_take((size_t)(nmo * nmo) * sizeof(double));
            double *wab = gdft_take((size_t)(nmo * nmo) * sizeof(double));
            if (!pab || !wab)
                status = -1;
            else {
                for (int a = 0; a < 3 && !status; a++)
                    for (int b = a; b < 3 && !status; b++) {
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
                        /* Precompute M_ab[p,i] = sum_q ((fb[p,q]+fb[q,p])*ua[q,i] + (fa[p,q]+fa[q,p])*ub[q,i]) via BLAS-3 */
                        const gdft_mark rbm = gdft_arena_mark();
                        double *fs_b = gdft_take((size_t)(nmo * nmo) * sizeof(double));
                        double *fs_a = gdft_take((size_t)(nmo * nmo) * sizeof(double));
                        double *m_ab = gdft_take((size_t)(nmo * o) * sizeof(double));
                        if (!fs_b || !fs_a || !m_ab) {
                            gdft_arena_free(rbm);
                            status = -1;
                            break;
                        }
                        for (int64_t p = 0; p < nmo; p++)
                            for (int64_t q = 0; q < nmo; q++) {
                                fs_b[p * nmo + q] = fb[p * nmo + q] + fb[q * nmo + p];
                                fs_a[p * nmo + q] = fa[p * nmo + q] + fa[q * nmo + p];
                            }
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, o, nmo, 1.0, fs_b, nmo, ua, nmo, 0.0, m_ab, o);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, o, nmo, 1.0, fs_a, nmo, ub, nmo, 1.0, m_ab, o);
                        for (int64_t x = 0; x < nx; x++) {
                            const double *fx = f_mo_all + (s * nx + x) * nmo * nmo;
                            const double *sx = s_mo_all + (s * nx + x) * nmo * nmo;
                            const double *ux = nuc->u_mo + (s * nx + x) * nmo * nmo;
                            double acc = 0.0;
                            for (int64_t e = 0; e < nmo * nmo; e++)
                                acc += pab[e] * fx[e] - wab[e] * sx[e];
                            for (int64_t p = 0; p < nmo; p++)
                                for (int64_t i = 0; i < o; i++)
                                    acc += ux[p * nmo + i] * m_ab[p * o + i];
                            out->polard[x * 9 + 3 * a + b] -= wgt * acc;
                            if (a != b)
                                out->polard[x * 9 + 3 * b + a] -= wgt * acc;
                        }
                        gdft_arena_free(rbm);
                    }
            }
        }
    }
    return status;
}

static int hess_build_nuc_raman(cphf_t *c, const gdft_wfn *w, const gdft_job *job,
    const gdft_skel *sk, const gdft_pg_orb *pgo, int use_sym, int64_t nxu, const double *sol, const double *dip, const double *irp,
    double *const *rots, double *const *pot, gdft_freq *out, gdft_cphf_nuc *nuc_out) {
    GDFT_SPAN_FN("drv");
    const gdft_mark nmark = gdft_arena_mark();
    const gdft_blas *bl = job->bl;
    const int ns = c->ns;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n, dim = c->dim, nx = sk->nx;
    int status = 0;
        gdft_cphf_nuc local_nuc = { 0 };
        gdft_cphf_nuc *nuc = nuc_out ? nuc_out : &local_nuc;
        memset(nuc, 0, sizeof(*nuc));
        nuc->nx = nx, nuc->n = n, nuc->nmo = nmo, nuc->ns = ns;
        nuc->u_mo = calloc((size_t)(ns * nx * nmo * nmo + 1), sizeof(double));
        nuc->eps_d = calloc((size_t)(ns * nx * nmo + 1), sizeof(double));
        nuc->fock_d = calloc((size_t)(ns * nx * nn + 1), sizeof(double));
        nuc->ovlp_d = malloc((size_t)(nx * nn + 1) * sizeof(double));
        nuc->fn_atm = malloc((size_t)(n + 1) * sizeof(int64_t));
        double *f_mo_all = gdft_take((size_t)(ns * nx * nmo * nmo + 1) * sizeof(double));
        double *s_mo_all = gdft_take((size_t)(ns * nx * nmo * nmo + 1) * sizeof(double));
        double *tmp_mo = gdft_take((size_t)(n * nmo + 1) * sizeof(double));
        if (!nuc->u_mo || !nuc->eps_d || !nuc->fock_d || !nuc->ovlp_d || !nuc->fn_atm || !f_mo_all || !s_mo_all
            || !tmp_mo)
            status = -1;
        else {
            memcpy(nuc->ovlp_d, sk->ovlp, (size_t)(nx * nn) * sizeof(double));
            memcpy(nuc->fn_atm, sk->fn_atm, (size_t)n * sizeof(int64_t));
            if (use_sym) {
                double *rots_u[2] = { NULL, NULL }, *pot_u[2] = { NULL, NULL };
                double *fd_u = gdft_take((size_t)(ns * nxu * nn + 1) * sizeof(double));
                if (!fd_u)
                    status = -1;
                for (int s = 0; s < ns && !status; s++) {
                    const int64_t o = c->no[s];
                    rots_u[s] = gdft_take((size_t)(nxu * o * nmo + 1) * sizeof(double));
                    pot_u[s] = gdft_take((size_t)(nxu * o * nmo + 1) * sizeof(double));
                    if (!rots_u[s] || !pot_u[s])
                        status = -1;
                    else
                        for (int64_t xu = 0; xu < nxu; xu++)
                            memcpy(rots_u[s] + xu * o * nmo, rots[s] + pgo->u_map[xu] * o * nmo, (size_t)(o * nmo) * sizeof(double));
                }
                if (!status)
                    status = potential_ao(c, nxu, (const double *const *)rots_u, pot_u, fd_u);
                for (int s = 0; s < ns && !status; s++)
                    for (int64_t xu = 0; xu < nxu; xu++) {
                        const int64_t x = pgo->u_map[xu];
                        const double *src = fd_u + (s * nxu + xu) * nn;
                        const double *skf = sk->fock + (s * nx + x) * nn;
                        double *dst = nuc->fock_d + (s * nx + x) * nn;
                        for (int64_t e = 0; e < nn; e++)
                            dst[e] = src[e] + skf[e];
                    }
            } else {
                status = potential_ao(c, nx, (const double *const *)rots, pot, nuc->fock_d);
                for (int64_t e = 0; !status && e < ns * nx * nn; e++)
                    nuc->fock_d[e] += sk->fock[e];
            }
            const int saved_u = (bl->get_threads && job->nthreads > 1 && nxu > 1) ? bl->get_threads() : 0;
            if (bl->set_threads && job->nthreads > 1 && nxu > 1)
                bl->set_threads(1);
            for (int s = 0; s < ns && !status; s++) {
                const int64_t o = c->no[s], v = c->nv[s];
                const double *Cs = c->all[s];
#pragma omp parallel for num_threads(job->nthreads) schedule(dynamic, 1)
                for (int64_t xu = 0; xu < nxu; xu++) {
                    const int64_t x = use_sym ? pgo->u_map[xu] : xu;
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
                    /* symmetrize MO Fock derivatives before dividing by orbital energy gaps */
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
                            const double uai = sol[x * dim + c->off[s] + i * v + a];
                            ux[(o + a) * nmo + i] = uai;
                            ux[i * nmo + o + a] = -uai - s_mo[i * nmo + o + a];
                        }
                    gdft_arena_free(xam);
                }
            }
            if (bl->set_threads && saved_u > 0)
                bl->set_threads(saved_u);
        }
        if (!status && out->polard)
            status = hess_build_raman_polard(c, w, job, sk, sol, dip, irp, nuc, f_mo_all, s_mo_all, tmp_mo, out);
        if (!nuc_out || status)
            gdft_cphf_nuc_free(nuc);
    gdft_arena_free(nmark);
    return status;
}


static void hess_eckart_proj(int natm, int64_t nx, double *hess_out) {
    for (int A = 0; A < natm; A++) {
        double block[9];
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double sum = 0.0;
                for (int B = 0; B < natm; B++)
                    if (B != A)
                        sum += hess_out[(3 * A + a) * nx + 3 * B + b];
                block[3 * a + b] = -sum;
            }
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                hess_out[(3 * A + a) * nx + 3 * A + b] = 0.5 * (block[3 * a + b] + block[3 * b + a]);
    }
    if (natm <= 1)
        return;
    const double inv_n = 1.0 / (double)natm;
    double tot_m[3][3];
    memset(tot_m, 0, sizeof(tot_m));
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            double tsum = 0.0;
            for (int A = 0; A < natm; A++)
                for (int B = 0; B < natm; B++)
                    tsum += hess_out[(3 * A + a) * nx + 3 * B + b];
            tot_m[a][b] = tsum * inv_n * inv_n;
        }
    const gdft_mark pm = gdft_arena_mark();
    double *rm = gdft_take((size_t)(natm * 9) * sizeof(double));
    if (rm) {
        for (int A = 0; A < natm; A++)
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    double s = 0.0;
                    for (int B = 0; B < natm; B++)
                        s += hess_out[(3 * A + a) * nx + 3 * B + b];
                    rm[(A * 3 + a) * 3 + b] = s * inv_n;
                }
        for (int A = 0; A < natm; A++)
            for (int B = 0; B < natm; B++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++)
                        hess_out[(3 * A + a) * nx + 3 * B + b] += -rm[(A * 3 + a) * 3 + b]
                            - rm[(B * 3 + b) * 3 + a] + tot_m[a][b];
    }
    gdft_arena_free(pm);
}

static int hess_dip_polar(cphf_t *c, const gdft_wfn *w, const gdft_mol *m, const gdft_skel *sk,
    const gdft_pg_orb *pgo, int use_sym, int64_t nxu, double wgt, const double *rhs, const double *sol,
    const double *res, const double *dip, const double *irp, double *rots[2], double *over, gdft_freq *out) {
    const gdft_blas *bl = c->job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nx = sk->nx, dim = c->dim;
    const int ns = m->nspin;
    int status = 0;
    memset(out->dipd, 0, (size_t)(3 * nx) * sizeof(double));
    for (int64_t x = 0; x < nx; x++)
        out->dipd[3 * x + x % 3] = (double)m->zval[x / 3];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            double *restrict acc = c->tmp;
            memset(acc, 0, (size_t)n * sizeof(double));
            for (int64_t nu = 0; nu < n; nu++) {
                const double *restrict row = irp + (3 * b + a) * nn + nu * n, *restrict d = w->D_f + nu * n;
                for (int64_t mu = 0; mu < n; mu++)
                    acc[mu] += d[mu] * row[mu];
            }
            for (int64_t mu = 0; mu < n; mu++)
                out->dipd[3 * (3 * sk->fn_atm[mu] + a) + b] += 2.0 * acc[mu];
        }
    for (int a = 0; a < 9; a++)
        out->polar[a] = 0.0;
    for (int s = 0; s < ns && !status; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        double *mo = gdft_take((size_t)(3 * o * nmo + 1) * sizeof(double));
        if (!mo)
            return -1;
        to_mo(c, s, 3, dip, c->all[s], nmo, mo);
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++)
                memcpy(rots[s] + (x * o + i) * nmo + o, sol + x * dim + c->off[s] + i * v, (size_t)v * sizeof(double));
        if (o) {
            if (use_sym) {
                double *rot_u = gdft_take((size_t)(nxu * o * nmo + 1) * sizeof(double));
                double *ov_u = gdft_take((size_t)(3 * nxu + 1) * sizeof(double));
                if (!rot_u || !ov_u)
                    return -1;
                for (int64_t xu = 0; xu < nxu; xu++)
                    memcpy(rot_u + xu * o * nmo, rots[s] + pgo->u_map[xu] * o * nmo, (size_t)(o * nmo) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, o * nmo, 1.0, rot_u, o * nmo, mo, o * nmo, 0.0, ov_u, 3);
                for (int A = 0; A < m->natm; A++) {
                    const int u = pgo->atm_orbit[A], g = pgo->atm_g[A];
                    const double *Rm = pgo->r_mat + g * 9;
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            double sum = 0.0;
                            for (int c2 = 0; c2 < 3; c2++)
                                for (int d2 = 0; d2 < 3; d2++)
                                    sum += Rm[a * 3 + c2] * ov_u[(3 * u + c2) * 3 + d2] * Rm[b * 3 + d2];
                            out->dipd[3 * (3 * A + a) + b] -= 2.0 * wgt * sum;
                        }
                }
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, 3, o * nmo, 1.0, rots[s], o * nmo, mo, o * nmo, 0.0, over, 3);
                for (int64_t e = 0; e < 3 * nx; e++)
                    out->dipd[e] -= 2.0 * wgt * over[e];
            }
        }
    }
    if (!status && dim) {
        const double *field = sol + nx * dim;
        if (use_sym) {
            double *res_u = gdft_take((size_t)(nxu * dim + 1) * sizeof(double));
            double *ov_u = gdft_take((size_t)(3 * nxu + 1) * sizeof(double));
            if (!res_u || !ov_u)
                return -1;
            for (int64_t xu = 0; xu < nxu; xu++)
                memcpy(res_u + xu * dim, res + pgo->u_map[xu] * dim, (size_t)dim * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, 3, dim, 1.0, res_u, dim, field, dim, 0.0, ov_u, 3);
            for (int A = 0; A < m->natm; A++) {
                const int u = pgo->atm_orbit[A], g = pgo->atm_g[A];
                const double *Rm = pgo->r_mat + g * 9;
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        double sum = 0.0;
                        for (int c2 = 0; c2 < 3; c2++)
                            for (int d2 = 0; d2 < 3; d2++)
                                sum += Rm[a * 3 + c2] * ov_u[(3 * u + c2) * 3 + d2] * Rm[b * 3 + d2];
                        out->dipd[3 * (3 * A + a) + b] -= 2.0 * wgt * sum;
                    }
            }
        } else {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, 3, dim, 1.0, res, dim, field, dim, 0.0, over, 3);
            for (int64_t e = 0; e < 3 * nx; e++)
                out->dipd[e] -= 2.0 * wgt * over[e];
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, rhs + nx * dim, dim, field, dim, 0.0, over, 3);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, field, dim, res + nx * dim, dim, 1.0, over, 3);
        for (int e = 0; e < 9; e++)
            out->polar[e] = 2.0 * wgt * over[e];
    }
    return status;
}

int gdft_hess_run_nuc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_freq *out,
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
    const gdft_mark hmark = gdft_arena_mark();
    double *rhs = gdft_take_zeros((size_t)(nrhs * dim + 1) * sizeof(double)), *sol = gdft_take_zeros((size_t)(nrhs * dim + 1) * sizeof(double));
    double *res = gdft_take_zeros((size_t)(nrhs * dim + 1) * sizeof(double));
    double *hess = gdft_take_zeros((size_t)(nx * nx) * sizeof(double));
    double *dip = status ? NULL : gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
    status |= !rhs || !sol || !res || !hess || !dip;
    for (int s = 0; s < ns && !status; s++) {
        part_t *p = &part[s];
        const int64_t o = c.no[s], v = c.nv[s];
        p->soo = gdft_take((size_t)(nx * o * o + 1) * sizeof(double));
        p->foo = gdft_take((size_t)(nx * o * o + 1) * sizeof(double));
        p->poo = gdft_take((size_t)(nx * o * o + 1) * sizeof(double));
        p->sov = gdft_take_zeros((size_t)(nx * o * v + 1) * sizeof(double));
        p->fov = gdft_take_zeros((size_t)(nx * o * v + 1) * sizeof(double));
        p->rot = gdft_take_zeros((size_t)(nx * o * nmo + 1) * sizeof(double));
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
        pot[s] = gdft_take((size_t)(nx * c.no[s] * nmo + 1) * sizeof(double));
        rots[s] = part[s].rot;
        status = !pot[s];
    }
    if (!status)
        status = potential_ao(&c, nx, (const double *const *)rots, pot, NULL);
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
        double *mo = gdft_take((size_t)(3 * o * v + 1) * sizeof(double));
        status = !mo;
        if (!status) {
            to_mo(&c, s, 3, dip, c.virt[s], v, mo);
            for (int a = 0; a < 3; a++)
                memcpy(rhs + (nx + a) * dim + c.off[s], mo + a * o * v, (size_t)(o * v) * sizeof(double));
        }
    }
    gdft_pg_orb pgo = { 0 };
    const int use_sym = gdft_job_sym_ok(job, m->natm) && !out->polard && gdft_pg_orbits(m->natm, m->sym_z, m->xyz_f, bl, GDFT_PG_TOL, &pgo) == 0 && pgo.nu < m->natm;
    const int64_t nxu = use_sym ? pgo.nx_u : nx, nrhs_u = nxu + 3;
    if (!status) {
        if (use_sym) {
            double *rhs_u = gdft_take((size_t)(nrhs_u * dim + 1) * sizeof(double));
            double *sol_u = gdft_take((size_t)(nrhs_u * dim + 1) * sizeof(double));
            double *res_u = gdft_take((size_t)(nrhs_u * dim + 1) * sizeof(double));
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
        } else {
            status = solve(&c, nrhs, rhs, sol, res);
        }
    }
    if (!status && job->on_cphf)
        job->on_cphf(job->cphf_ctx, 5, 0, 0.0, c.err, (int)nrhs_u, (int)nrhs_u);
    /* Hessian: the terms of the occupied rotations, then the variational response correction */
    double *h_u = (use_sym && !status) ? gdft_take_zeros((size_t)(nxu * nx) * sizeof(double)) : NULL;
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
    double *over = status ? NULL : gdft_take_zeros((size_t)(nx * nx + 3 * nx + 9) * sizeof(double));
    status |= !over;
    if (!status) {
        if (dim) {
            if (use_sym) {
                double *sol_u = gdft_take((size_t)(nxu * dim + 1) * sizeof(double));
                if (!sol_u)
                    status = -1;
                else {
                    for (int64_t xu = 0; xu < nxu; xu++)
                        memcpy(sol_u + xu * dim, sol + pgo.u_map[xu] * dim, (size_t)dim * sizeof(double));
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nxu, nx, dim, 1.0, sol_u, dim, rhs, dim, 0.0, over, nx);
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
        hess_eckart_proj(m->natm, nx, out->hess);
    }
    double *irp = status ? NULL : gdft_vec_ints(job->ci->irp, m, m->env, 9, job->nthreads);
    status |= !irp;
    if (!status) {
        double *rots_dp[2] = { part[0].rot, part[1].rot };
        status = hess_dip_polar(&c, w, m, &sk, &pgo, use_sym, nxu, wgt, rhs, sol, res, dip, irp, rots_dp, over, out);
    }
    if (!status && (nuc_out || out->polard)) {
        double *rots_in[2] = { part[0].rot, part[1].rot };
        status = hess_build_nuc_raman(&c, w, job, &sk, &pgo, use_sym, nxu, sol, dip, irp, rots_in, pot, out, nuc_out);
    }
    free(dip), free(irp);
    gdft_arena_free(hmark);
    cphf_free(&c);
    gdft_pg_orbits_free(&pgo);
    gdft_skel_free(&sk);
    if (job->bl && job->bl->set_threads && sv_bl_entry > 0)
        job->bl->set_threads(sv_bl_entry);
    return status ? -1 : 0;
}

int gdft_cphf_polar(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double *polar) {
    GDFT_SPAN_FN("drv");
    cphf_t c;
    if (cphf_init(&c, w, job, m, grid, 3)) {
        cphf_free(&c);
        return -1;
    }
    const gdft_mark amark = gdft_arena_mark();
    const gdft_blas *bl = job->bl;
    const int ns = c.ns;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    const int64_t n = c.n, nn = n * n, dim = c.dim;
    double *dip = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    const int64_t sh[2] = { 0, m->nbas };
    const int64_t work = gdft_query_work(job->ci->r, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
    gdft_int_mat(job->ci->r, 0, work, dip, m->ao_offs, sh, sh, 1, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env,
        job->nthreads);

    double *rhs = gdft_take_zeros((size_t)(3 * dim + 1) * sizeof(double));
    double *sol = gdft_take((size_t)(3 * dim + 1) * sizeof(double));
    double *res = gdft_take((size_t)(3 * dim + 1) * sizeof(double));
    double *over = gdft_take_zeros(9 * sizeof(double));
    for (int s = 0; s < ns; s++) {
        const int64_t o = c.no[s], v = c.nv[s];
        double *mo = gdft_take((size_t)(3 * o * v + 1) * sizeof(double));
        to_mo(&c, s, 3, dip, c.virt[s], v, mo);
        for (int a = 0; a < 3; a++)
            memcpy(rhs + a * dim + c.off[s], mo + a * o * v, (size_t)(o * v) * sizeof(double));
    }
    int status = solve(&c, 3, rhs, sol, res);
    for (int e = 0; e < 9; e++)
        polar[e] = 0.0;
    if (!status && dim) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, rhs, dim, sol, dim, 0.0, over, 3);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0, sol, dim, res, dim, 1.0, over, 3);
        for (int e = 0; e < 9; e++)
            polar[e] = 2.0 * wgt * over[e];
    }
    gdft_arena_free(amark);
    cphf_free(&c);
    return status ? -1 : 0;
}

int gdft_cphf_zvec_batch(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int64_t nrhs, const double *rhs, double *sol) {
    GDFT_SPAN_FN("drv");
    if (nrhs <= 0) {
        return 0;
    }
    cphf_t c;
    if (cphf_init(&c, w, job, m, grid, nrhs)) {
        cphf_free(&c);
        return -1;
    }
    if (job->cphf_conv <= 0.0 && c.err > CPHF_CORR_ERR)
        c.err = CPHF_CORR_ERR;
    const gdft_mark amark = gdft_arena_mark();
    double *res = gdft_take((size_t)(nrhs * c.dim + 1) * sizeof(double));
    int status = solve(&c, nrhs, rhs, sol, res);
    gdft_arena_free(amark);
    cphf_free(&c);
    return status ? -1 : 0;
}

