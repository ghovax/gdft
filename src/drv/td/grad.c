/* Analytic gradient of one excitation energy (Furche-Ahlrichs): relaxed difference density from a single Z-vector
 * solve, energy-weighted density, and their contraction with the integral and fixed-grid XC derivatives. */
#include "td.h"
#include "gdft_arena.h"

/* Z-vector relative residual and iteration limit; step of the central difference giving third XC derivatives */
enum { _Z_MAXIT = 80 };
static const double _Z_RESID = 1e-5;
static const double _XC3_STEP = 5e-3;
static const double _TD_SCREEN = 1e-10;

/* AO matrices and grid fields of one gradient, in the order they are allocated */
typedef struct {
    double *p_oo, *p_vv, *unrel, *sym, *asym; /* densities */
    double *v_unrel, *v_sym, *v_asym, *v_d3, *v_resp; /* response potentials */
    double *resp, *diff, *weighted, *eps; /* eps: orbital energies, o occupied then v virtual */
    double *half_o, *half_v, *rhs, *z, *r, *p, *ap, *lx, *ly, *lz, *wide_x, *wide_y;
    double *f_unrel, *f_sym, *f_resp, *vpot_third; /* (5, np) grid fields; potentials of the third derivative */
    double *coul_in, *coul, *coeff;
} zbuf;

static double *take(double **cur, int64_t cnt) {
    double *out = *cur;
    *cur += cnt;
    return out;
}

/* potential fields (5, np) of density fields (5, np) through a kernel map */
static void map_fields(const td_op *op, const double *map, const double *restrict in, double *restrict out) {
    const int64_t np = op->np, nc = op->nc;
    const double *from[5];
    double *to[5];
    for (int64_t a = 0; a < nc; a++)
        from[a] = in + a * np, to[a] = out + a * np;
    gdft_xc_map(nc, np, map, np, from, to);
    memset(out + nc * np, 0, (size_t)((5 - nc) * np) * sizeof(double));
}

/* out = a op(b)' for row-major matrices */
static void gemm(const td_op *op, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha, const double *a,
    const double *b, double beta, double *c) {
    op->job->bl->dgemm(ROW_MAJOR, ta ? TRANS : NO_TRANS, tb ? TRANS : NO_TRANS, m, n, k, alpha, a, ta ? m : k, b, tb ? k : n, beta, c, n);
}

/* out += cx-scaled K(left right^T), plus its transpose times mirror (0 for none) */
static int add_ex(const td_op *op, const double *left, const double *right, double scale, double mirror,
    double *work, double *out) {
    const int64_t n = op->n;
    if (gdft_df_tk_store(op->job->bl, op->w->dfb, op->w->df.nfit, n, left, op->o, right, 1, 1, work, op->nthreads))
        return -1;
    for (int64_t e = 0; e < n * n; e++)
        op->tmp[e] = (double)work[e];
    gdft_symz(n, op->tmp, scale, mirror, 1, out, op->nthreads);
    return 0;
}

/* long-range exchange contribution using w->dfb_lr */
static int add_ex_lr(const td_op *op, const double *left, const double *right, double scale, double mirror,
    double *work, double *out) {
    const int64_t n = op->n;
    if (!op->w->df_lr.store || op->w->df_lr.nfit <= 0)
        return 0;
    if (gdft_df_tk_store(op->job->bl, op->w->df_lr.store, op->w->df_lr.nfit, n, left, op->o, right, 1, 1, work, op->nthreads))
        return -1;
    for (int64_t e = 0; e < n * n; e++)
        op->tmp[e] = (double)work[e];
    gdft_symz(n, op->tmp, scale, mirror, 1, out, op->nthreads);
    return 0;
}

/* third-derivative potential of the transition density, g_xc[T, T] / 4, as fields (5, np) */
static int third_fields(td_op *op, const double *f_sym, double sign, double *pot) {
    const int64_t np = op->np, nc = op->nc;
    const int is_mgga = nc == 5 && op->tau != NULL;
    const gdft_mark tmark = gdft_arena_mark();
    double *buf = gdft_take((size_t)((is_mgga ? 28 : 24) * np) * sizeof(double));
    if (!buf) {
        gdft_arena_free(tmark);
        return -1;
    }
    double *rho = buf, *ground = rho + 2 * np, *in_rho = ground + 6 * np, *in_grad = in_rho + 2 * np;
    double *vpot = in_grad + 6 * np, *vec = vpot + 2 * np;
    double *tau = is_mgga ? vec + 6 * np : NULL, *in_tau = is_mgga ? tau + 2 * np : NULL;
    for (int s = 0; s < 2; s++) {
        const double sg = s ? sign : 1.0;
        for (int64_t p = 0; p < np; p++) {
            in_rho[s * np + p] = sg * f_sym[p];
            if (is_mgga)
                in_tau[s * np + p] = sg * f_sym[4 * np + p];
        }
        for (int x = 0; x < 3; x++)
            for (int64_t p = 0; p < np; p++)
                in_grad[(s * 3 + x) * np + p] = nc > 1 ? sg * f_sym[(1 + x) * np + p] : 0.0;
    }
    memset(pot, 0, (size_t)(5 * np) * sizeof(double));
    td_kern kern = { 0 };
    int status = 0;
    for (int dir = -1; dir <= 1 && !status; dir += 2) {
        const double h = (double)dir * _XC3_STEP;
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1)
        for (int64_t e = 0; e < 2 * np; e++) {
            const double moved = op->rho[e] + h * in_rho[e];
            rho[e] = moved > 0.0 ? moved : 0.0;
            if (is_mgga) {
                const double tm = op->tau[e] + h * in_tau[e];
                tau[e] = tm > 0.0 ? tm : 0.0;
            }
        }
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1)
        for (int64_t e = 0; e < 6 * np; e++) {
            ground[e] = op->ground[e] + h * in_grad[e];
        }
        status = td_kern_make_mgga(&op->job->func->fxc, np, rho, ground, tau, op->nthreads, &kern);
        if (status)
            break;
        /* average of the two spin outputs, central difference, and the factor of one half twice over */
        const double wt = (double)dir * 0.5 / (2.0 * _XC3_STEP) * 0.25;
        if (nc > 1) {
            gdft_xc_rvec(kern.h0, kern.rr, kern.rs, kern.ss, ground, 2, 1, np, 1.0, in_rho, in_grad, op->nthreads,
                vpot, vec);
            if (is_mgga) {
                static const int SYM_T[2][2] = { { 0, 1 }, { 1, 2 } };
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1)
                for (int64_t p = 0; p < np; p++) {
                    const double ra = in_rho[p], rb = in_rho[np + p];
                    const double ta = in_tau[p], tb = in_tau[np + p];
                    double ds0 = 0.0, ds1 = 0.0, ds2 = 0.0;
                    for (int x = 0; x < 3; x++) {
                        const double ga = ground[x * np + p], gb = ground[(3 + x) * np + p];
                        const double dga = in_grad[x * np + p], dgb = in_grad[(3 + x) * np + p];
                        ds0 += 2.0 * ga * dga;
                        ds1 += ga * dgb + gb * dga;
                        ds2 += 2.0 * gb * dgb;
                    }
                    double vt_sum = 0.0;
                    for (int s = 0; s < 2; s++) {
                        vpot[s * np + p] += kern.rt[(s * 2 + 0) * np + p] * ta + kern.rt[(s * 2 + 1) * np + p] * tb;
                        const double c_ss = kern.st[((2 * s) * 2 + 0) * np + p] * ta + kern.st[((2 * s) * 2 + 1) * np + p] * tb;
                        const double c_ab = kern.st[(1 * 2 + 0) * np + p] * ta + kern.st[(1 * 2 + 1) * np + p] * tb;
                        for (int x = 0; x < 3; x++) {
                            const double gs = ground[(s * 3 + x) * np + p];
                            const double go = ground[((1 - s) * 3 + x) * np + p];
                            vec[(s * 3 + x) * np + p] += 2.0 * c_ss * gs + c_ab * go;
                        }
                        vt_sum += kern.rt[(0 * 2 + s) * np + p] * ra + kern.rt[(1 * 2 + s) * np + p] * rb
                            + kern.st[(0 * 2 + s) * np + p] * ds0 + kern.st[(1 * 2 + s) * np + p] * ds1
                            + kern.st[(2 * 2 + s) * np + p] * ds2
                            + kern.tt[SYM_T[s][0] * np + p] * ta + kern.tt[SYM_T[s][1] * np + p] * tb;
                    }
                    pot[4 * np + p] += wt * vt_sum;
                }
            }
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1)
            for (int64_t p = 0; p < np; p++) {
                pot[p] += wt * (vpot[p] + vpot[np + p]);
                for (int x = 0; x < 3; x++)
                    pot[(1 + x) * np + p] += wt * (vec[x * np + p] + vec[(3 + x) * np + p]);
            }
        } else {
            /* rr rows are aa, ab, bb */
            for (int64_t p = 0; p < np; p++)
                pot[p] += wt * ((kern.rr[p] + kern.rr[np + p]) * in_rho[p] + (kern.rr[np + p] + kern.rr[2 * np + p]) * in_rho[np + p]);
        }
    }
    td_kern_free(&kern);
    gdft_arena_free(tmark);
    return status ? -1 : 0;
}

/* Coulomb part of response potentials: out += scale J(dens) for cnt matrices, with optional fit coefficients */
static void coulomb(const td_op *op, int64_t cnt, const double *dens, double *coeff, double *coul) {
    gdft_df_coul_store(op->job->bl, op->w->dfb, &op->w->df.mf, op->n, op->w->df.pack, dens, cnt, coeff, coul, op->nthreads);
}

static void add_scaled(double *out, double scale, const double *in, int64_t cnt) {
    for (int64_t e = 0; e < cnt; e++)
        out[e] += scale * (double)in[e];
}

/* (A + B) z = rhs by conjugate gradients preconditioned with the orbital gaps */
static int solve_z(td_op *op, zbuf *b) {
    GDFT_SPAN_FN("excited");
    const int64_t dim = op->o * op->v;
    op->static_resp = 1;
    double *z = b->z, *r = b->r, *p = b->p, *ap = b->ap;
    double goal = 0.0, rz = 0.0;
    for (int64_t k = 0; k < dim; k++) {
        z[k] = 0.0, r[k] = b->rhs[k];
        p[k] = r[k] / op->gaps[k];
        goal += (double)r[k] * r[k];
        rz += (double)r[k] * p[k];
    }
    if (goal == 0.0)
        return 0;
    const double tgt = _Z_RESID * (double)sqrt(goal);
    double rho = (double)rz;
    for (int it = 0; it < _Z_MAXIT; it++) {
        if (td_apply(op, 1, p, 0, 1, ap, NULL))
            return op->static_resp = 0, -1;
        const int state = gdft_cg_step(dim, p, ap, op->gaps, rho, tgt, z, r, p, &rho);
        if (state)
            return op->static_resp = 0, state != 2;
    }
    op->static_resp = 0;
    return 1;
}

/* the metric root R with R R^T = V^-1 as a dense (naux, nfit) matrix; owned is set when it was built here */
static const double *dense_root_mf(const td_op *op, const gdft_metfac *mf, double **owned) {
    *owned = NULL;
    if (!mf->low)
        return mf->rm12;
    double *root = gdft_big_alloc((size_t)(mf->naux * mf->naux) * sizeof(double));
    if (!root)
        return NULL;
    memset(root, 0, (size_t)(mf->naux * mf->naux) * sizeof(double));
    for (int64_t p = 0; p < mf->naux; p++)
        root[p * mf->naux + p] = 1.0;
    gdft_metfac_rx(op->job->bl, mf, mf->naux, root, op->nthreads);
    return *owned = root;
}

/* two-electron part: fitted Coulomb and exchange derivatives of the excitation densities, added into grad */
typedef int (*td_grad_intg_fn)(double *, int *, int *, int *, int, int *, int, double *, void *, double *);

static void td_metric_grad_stream(int64_t fn, int64_t w2, const int64_t *offs, int64_t norb,
    int64_t nsh, int64_t n, int64_t naux, const double *metric, double *rows,
    const int *atm, int natm, const int *bas, const double *env, int nthreads) {
    int64_t max_sh = 1;
    for (int64_t s = norb; s < nsh; s++) {
        const int64_t ns = offs[s + 1] - offs[s];
        if (ns > max_sh) max_sh = ns;
    }
    const int nth = nthreads > 1 ? nthreads : 1;
    (void)nth;
    const td_grad_intg_fn cfn = (td_grad_intg_fn)fn;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1 && nsh - norb >= 2)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *blk = gdft_take((size_t)(3 * max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(w2 > 0 ? w2 : 1) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t i = norb; i < nsh; i++) {
            const int64_t ni = offs[i + 1] - offs[i], i0 = offs[i] - n;
            memset(rows + 3 * i0, 0, (size_t)(3 * ni) * sizeof(double));
            if (!blk || !work) continue;
            for (int64_t j = norb; j < nsh; j++) {
                const int64_t nj = offs[j + 1] - offs[j], j0 = offs[j] - n;
                double m_max = 0.0;
                for (int64_t a = 0; a < ni; a++) {
                    const double *mrow = metric + (i0 + a) * naux + j0;
                    for (int64_t b = 0; b < nj; b++) {
                        const double av = fabs(mrow[b]);
                        if (av > m_max) m_max = av;
                    }
                }
                if (m_max <= 1.0e-15) continue;
                int shs[2] = { (int)i, (int)j };
                if (!cfn(blk, NULL, shs, (int *)atm, natm, (int *)bas, (int)nsh, (double *)env, NULL, work))
                    continue;
                for (int c = 0; c < 3; c++)
                    for (int64_t b = 0; b < nj; b++)
                        for (int64_t a = 0; a < ni; a++)
                            rows[3 * (i0 + a) + c] += blk[(c * nj + b) * ni + a] * metric[(i0 + a) * naux + (j0 + b)];
            }
        }
        gdft_arena_free(tm);
    }
}

static int two_elec_grad(td_op *op, const zbuf *b, const double *x, const double *y, int triplet, int paired,
    double *grad) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const gdft_dfit *d = &op->w->df;
    const gdft_cint *ci = op->job->ci;
    const int64_t n = op->n, nn = n * n, naux = d->mf.naux, norb = m->nbas, nax = d->nsh - norb;
    const int nthreads = op->nthreads;
    double *wts = gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
    const gdft_mark emark = gdft_arena_mark();
    double *met = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    double *metric = gdft_take((size_t)(naux * naux) * sizeof(double));
    double *dens = gdft_take((size_t)nn * sizeof(double)), *schw = gdft_take((size_t)(norb * norb) * sizeof(double));
    double *orb = gdft_take_zeros((size_t)(3 * norb) * sizeof(double)), *aux = gdft_take_zeros((size_t)(3 * nax) * sizeof(double));
    double *coeff = gdft_take_zeros((size_t)(3 * naux) * sizeof(double)), *owned = NULL;
    double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
    int status = !wts || !met || !metric || !dens || !schw || !orb || !aux || !coeff || !rows;
    if (!status) {
        for (int64_t e = 0; e < nn; e++)
            dens[e] = op->w->D_f[e];
        for (int64_t p = 0; p < 3 * naux; p++)
            coeff[p] = (double)b->coeff[p];
        memset(wts, 0, (size_t)(naux * nn) * sizeof(double));
        gdft_exg_jwts(naux, n, nthreads, coeff, coeff + naux, triplet ? NULL : coeff + 2 * naux, dens, b->diff,
            triplet ? NULL : b->sym, wts, met);
        if (op->hyb != 0.0) {
            const double *root = dense_root_mf(op, &d->mf, &owned);
            status = !root || gdft_exg_dfk_store(op->job->bl, d->nfit, naux, n, op->o, op->v, nthreads, op->hyb, op->w->dfb, root, op->occ, op->virt, b->diff, x, y, paired, wts, met);
        }
    }
    if (!status) {
        for (int64_t e = 0; e < naux * naux; e++)
            metric[e] = met[e];
        for (int64_t e = 0; e < norb * norb; e++)
            schw[e] = (double)op->w->schwarz[e];
        const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
        void *opt = NULL;
        ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w3 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w2 = gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env);
        gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, d->offs, ao_sh, aux_sh, wts, coeff, dens, n, schw, _TD_SCREEN, orb,
            aux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
        ci->opt_del(&opt);
        td_metric_grad_stream(ci->iperi2c, w2, d->offs, norb, d->nsh, n, naux, metric, rows,
            m->atm, m->natm, d->bas, d->env, nthreads);
        for (int64_t s = 0; s < d->nsh; s++) {
            const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
            for (int k = 0; k < 3; k++) {
                if (s < norb) {
                    grad[3 * a + k] -= 2.0 * orb[3 * s + k];
                    continue;
                }
                double tot = -(double)aux[3 * (s - norb) + k];
                for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                    tot += rows[3 * p + k];
                grad[3 * a + k] += (double)tot;
            }
        }
    }
    gdft_big_free(wts), gdft_big_free(owned);
    if (!status && op->hyb_lr != 0.0 && op->w->df_lr.store) {
        const gdft_dfit *dl = &op->w->df_lr;
        const int64_t naux_l = dl->mf.naux, nax_l = dl->nsh - norb;
        double *wts_l = gdft_big_alloc((size_t)(naux_l * nn) * sizeof(double));
        double *owned_l = NULL;
        const gdft_mark lmark = gdft_arena_mark();
        double *met_l = gdft_take_zeros((size_t)(naux_l * naux_l) * sizeof(double));
        double *orb_l = gdft_take_zeros((size_t)(3 * norb) * sizeof(double));
        double *aux_l = gdft_take_zeros((size_t)(3 * nax_l) * sizeof(double));
        double *coeff_l = gdft_take_zeros((size_t)naux_l * sizeof(double));
        double *deriv_l = gdft_take_zeros((size_t)(3 * naux_l * naux_l) * sizeof(double));
        double *rows_l = gdft_take((size_t)(3 * naux_l) * sizeof(double));
        status = !wts_l || !met_l || !orb_l || !aux_l || !coeff_l || !deriv_l || !rows_l;
        if (!status) {
            memset(wts_l, 0, (size_t)(naux_l * nn) * sizeof(double));
            const double *root_l = dense_root_mf(op, &dl->mf, &owned_l);
            status = !root_l || gdft_exg_dfk_store(op->job->bl, dl->nfit, naux_l, n, op->o, op->v, nthreads, op->hyb_lr,
                dl->store, root_l, op->occ, op->virt, b->diff, x, y, paired, wts_l, met_l);
        }
        if (!status) {
            const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, dl->nsh };
            void *opt = NULL;
            ci->opt_iperi3c(&opt, m->atm, m->natm, dl->bas, dl->nsh, dl->env);
            const int64_t w3 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, dl->bas, dl->nsh, dl->env);
            const int64_t w2 = gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, dl->bas, dl->nsh, dl->env);
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, dl->offs, ao_sh, aux_sh, wts_l, coeff_l, dens, n, schw, _TD_SCREEN,
                orb_l, aux_l, m->atm, m->natm, dl->bas, dl->nsh, dl->env, nthreads);
            ci->opt_del(&opt);
            gdft_int_mat(ci->iperi2c, 0, w2, deriv_l, dl->offs, aux_sh, aux_sh, 0, 3, naux_l, naux_l, m->atm, m->natm,
                dl->bas, dl->nsh, dl->env, nthreads);
            gdft_metric_grad(deriv_l, met_l, naux_l, rows_l, nthreads);
            for (int64_t s = 0; s < dl->nsh; s++) {
                const int a = dl->bas[s * BAS_SLOTS + ATOM_OF];
                for (int k = 0; k < 3; k++) {
                    if (s < norb) {
                        grad[3 * a + k] -= 2.0 * orb_l[3 * s + k];
                        continue;
                    }
                    double tot = -(double)aux_l[3 * (s - norb) + k];
                    for (int64_t p = dl->offs[s] - n; p < dl->offs[s + 1] - n; p++)
                        tot += rows_l[3 * p + k];
                    grad[3 * a + k] += (double)tot;
                }
            }
        }
        gdft_big_free(wts_l), gdft_big_free(owned_l);
        gdft_arena_free(lmark);
    }
    gdft_arena_free(emark);
    return status ? -1 : 0;
}

/* fixed-grid XC derivative: the relaxed density in the ground potential, the ground density in the response and third
 * derivative potentials, and the transition density in its response potential */
static int xc_grad_part(td_op *op, const zbuf *b, int triplet, double *grad) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const int64_t n = op->n, nn = n * n, np = op->np;
    const gdft_mark xmark = gdft_arena_mark();
    double *dens = gdft_take((size_t)(3 * nn) * sizeof(double)), *fields = gdft_take_zeros((size_t)(15 * np) * sizeof(double));
    double *dfield = gdft_take((size_t)(10 * np) * sizeof(double)), *rows = gdft_take((size_t)(3 * n) * sizeof(double));
    int status = !dens || !fields || !dfield || !rows;
    if (!status) {
        double *delta = dfield, *pot = dfield + 5 * np;
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1)
        for (int64_t e = 0; e < 5 * np; e++) {
            delta[e] = b->f_unrel[e] + b->f_resp[e];
        }
        /* ground potential: v_rho and (2 v_aa + v_ab) of the alpha gradient */
        double *ground = fields, *relax = fields + 5 * np, *trans = fields + 10 * np;
        memcpy(ground, op->kern.v0, (size_t)np * sizeof(double));
        if (op->nc > 1) {
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1)
            for (int64_t p = 0; p < np; p++) {
                const double c0 = 2.0 * op->kern.h0[p] + op->kern.h0[np + p];
                ground[1 * np + p] = c0 * op->ground[0 * np + p];
                ground[2 * np + p] = c0 * op->ground[1 * np + p];
                ground[3 * np + p] = c0 * op->ground[2 * np + p];
            }
        }
        if (op->nc == 5)
            memcpy(ground + 4 * np, op->kern.t0, (size_t)np * sizeof(double));
        map_fields(op, op->map[0], delta, pot);
        for (int64_t e = 0; e < 5 * np; e++)
            relax[e] = 0.5 * (pot[e] + b->vpot_third[e]);
        map_fields(op, op->map[triplet], b->f_sym, pot);
        for (int64_t e = 0; e < 5 * np; e++)
            trans[e] = 0.5 * pot[e];
        memcpy(dens, b->diff, (size_t)nn * sizeof(double));
        memcpy(dens + nn, op->w->D_f, (size_t)nn * sizeof(double));
        memcpy(dens + 2 * nn, b->sym, (size_t)nn * sizeof(double));
        const int64_t *own_g = op->grid->blks + op->grid->nblk + 1;
        int64_t *fn_atm = gdft_take((size_t)n * sizeof(int64_t));
        if (!fn_atm) {
            status = -1;
        } else {
            for (int64_t mu = 0; mu < n; mu++)
                fn_atm[mu] = m->sh_atm[m->ao_sh[mu]];
            status = gdft_xc_grad_mol(&m->xc_basis, &op->grid->xc_grid, NULL, op->job->bl, 3, op->job->func->level,
                m->natm, fn_atm, own_g, dens, fields, NULL, NULL, op->nthreads, grad);
        }
        /* Becke weight derivative of excitation XC energy: sum_i (dw_i / dR_A) * (v_xc . delta + 0.5 * f_sym . K . f_sym) */
        if (!status && m->natm > 1 && np > 0) {
            const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
            const int64_t *own = op->grid->blks + op->grid->nblk + 1;
            const double *rad_wts = op->grid->wts + np, *inv_dist = op->grid->wts + 2 * np, *adj = inv_dist + nn_atm;
            const gdft_mark gmark = gdft_arena_mark();
            double *eps_td = gdft_take_zeros((size_t)np * sizeof(double));
            double *wgrad = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
            if (!eps_td || !wgrad) {
                status = -1;
            } else {
                const int64_t ncomp = op->nc;
                for (int64_t c = 0; c < ncomp; c++) {
                    const double *gc = ground + c * np, *dc = delta + c * np;
                    const double *tc = trans + c * np, *sc = b->f_sym + c * np;
                    for (int64_t p = 0; p < np; p++)
                        eps_td[p] += gc[p] * dc[p] + 0.5 * tc[p] * sc[p];
                }
                gdft_becke_grad(op->grid->pts, own, rad_wts, np, m->xyz_f, m->natm, inv_dist, adj, 3, eps_td, wgrad, op->nthreads);
                for (int e = 0; e < 3 * m->natm; e++)
                    grad[e] += (double)wgrad[e];
            }
            gdft_arena_free(gmark);
        }
    }
    gdft_arena_free(xmark);
    return status ? -1 : 0;
}

/* A frozen core makes the energy depend on the split between core and active orbitals, which canonical orbitals fix by
 * a vanishing Fock block. Its multipliers follow from the orbital gradient, join the occupied block of the unrelaxed
 * density and add their potential. */
static int core_relax(td_op *op, zbuf *b, double *work) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const gdft_blas *bl = op->job->bl;
    const int64_t n = op->n, o = op->o, nn = n * n, np = op->np, naux = op->w->df.mf.naux;
    const int dft = op->job->func->is_dft, level = op->job->func->level;
    const gdft_mark crmark = gdft_arena_mark();
    double *store = gdft_take_zeros((size_t)(2 * o * o + n * o + 2 * nn) * sizeof(double));
    double *fields = dft ? gdft_take((size_t)(10 * np) * sizeof(double)) : NULL;
    double *coeff = gdft_take((size_t)naux * sizeof(double));
    int status = !store || !coeff || (dft && !fields);
    if (!status) {
        double *orb = store, *mult = orb + o * o, *half = mult + o * o, *dens = half + n * o;
        gemm(op, 1, 0, o, o, n, 1.0, op->occ, b->half_o, 0.0, orb);
        for (int64_t c = 0; c < op->core; c++) {
            const double ec = b->eps[c];
            double *restrict mc = mult + c * o;
            const double *restrict oc = orb + c * o;
#pragma omp simd
            for (int64_t i = op->core; i < o; i++)
                mc[i] = (oc[i] - orb[i * o + c]) / (b->eps[i] - ec);
            for (int64_t i = op->core; i < o; i++)
                mult[i * o + c] = mc[i];
        }
        for (int64_t e = 0; e < o * o; e++)
            b->p_oo[e] += mult[e];
        gemm(op, 0, 0, n, o, o, 1.0, op->occ, mult, 0.0, half);
        gemm(op, 0, 1, n, n, o, 1.0, half, op->occ, 0.0, dens);
        for (int64_t e = 0; e < nn; e++)
            b->unrel[e] += dens[e], b->coul_in[e] = dens[e];
        coulomb(op, 1, b->coul_in, coeff, b->coul);
        for (int64_t p = 0; p < naux; p++)
            b->coeff[naux + p] += coeff[p];
        add_scaled(b->v_unrel, 2.0, b->coul, nn);
        if (op->hyb != 0.0)
            status = add_ex(op, op->occ, half, -op->hyb, 0.0, work, b->v_unrel);
        if (!status && op->hyb_lr != 0.0)
            status = add_ex_lr(op, op->occ, half, -op->hyb_lr, 0.0, work, b->v_unrel);
    }
    if (!status && dft) {
        double *dens = store + 2 * o * o + n * o, *wide = dens + nn, *pot = fields + 5 * np;
        status = gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 1, level, dens, op->nthreads, fields);
        if (!status) {
            for (int64_t e = 0; e < 5 * np; e++)
                b->f_unrel[e] += fields[e];
            map_fields(op, op->map[0], fields, pot);
            status = gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 1, level, pot, op->nthreads, wide);
        }
        if (!status)
            for (int64_t e = 0; e < nn; e++)
                b->v_unrel[e] += wide[e];
    }
    gdft_arena_free(crmark);
    return status ? -1 : 0;
}

/* relaxed difference and energy-weighted densities of amplitudes x, y (o, v) */
static int relax_dens(td_op *op, zbuf *b, const double *x, const double *y, int triplet) {
    GDFT_SPAN_FN("excited");
    const gdft_blas *bl = op->job->bl;
    const gdft_mol *m = op->m;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, np = op->np, naux = op->w->df.mf.naux;
    const int nthreads = op->nthreads, dft = op->job->func->is_dft, level = op->job->func->level;
    const double cx = op->hyb, coul_scale = triplet ? 0.0 : 2.0;
    const gdft_mark rmark = gdft_arena_mark();
    double *half = gdft_take((size_t)nn * sizeof(double));
    double *work = gdft_take((size_t)nn * sizeof(double));
    double *fields = dft ? gdft_take((size_t)(25 * np) * sizeof(double)) : NULL;
    double *vxc = gdft_take((size_t)(3 * nn) * sizeof(double));
    int status = !half || !work || !vxc || (dft && !fields);
    if (!status)
        status = gdft_exg_chblk(bl, n, o, v, nthreads, op->occ, op->virt, x, y, b->p_oo, b->p_vv, b->unrel,
            b->sym, b->asym);
    if (!status) {
        /* Coulomb potentials of the unrelaxed and transition densities; the coefficients of D0 come along */
        for (int64_t e = 0; e < nn; e++) {
            b->coul_in[e] = op->w->D[e];
            b->coul_in[nn + e] = b->unrel[e];
            b->coul_in[2 * nn + e] = b->sym[e];
        }
        coulomb(op, 3, b->coul_in, b->coeff, b->coul);
        if (op->w->solv && (gdft_solv_resp(op->w->solv, op->m, 1, b->coul_in + nn, b->coul + nn, 0) || (!triplet && gdft_solv_resp(op->w->solv, op->m, 1, b->coul_in + 2 * nn, b->coul + 2 * nn, 1))))
            return gdft_arena_free(rmark), -1;
        memset(b->v_unrel, 0, (size_t)nn * sizeof(double));
        memset(b->v_sym, 0, (size_t)nn * sizeof(double));
        memset(b->v_asym, 0, (size_t)nn * sizeof(double));
        memset(b->v_d3, 0, (size_t)nn * sizeof(double));
        add_scaled(b->v_unrel, 2.0, b->coul + nn, nn);
        add_scaled(b->v_sym, coul_scale, b->coul + 2 * nn, nn);
        gemm(op, 0, 1, n, o, v, 1.0, op->virt, x, 0.0, b->lx);
        gemm(op, 0, 1, n, o, v, 1.0, op->virt, y, 0.0, b->ly);
        for (int64_t e = 0; e < n * o; e++)
            b->wide_x[e] = b->lx[e] + b->ly[e], b->wide_y[e] = b->lx[e] - b->ly[e];
    }
    if (!status && (cx != 0.0 || op->hyb_lr != 0.0)) {
        /* K(unrel) from its occupied and virtual factors */
        double *occ_oo = half;
        gemm(op, 0, 0, n, o, o, 1.0, op->occ, b->p_oo, 0.0, occ_oo);
        if (cx != 0.0)
            status = add_ex(op, op->occ, occ_oo, -cx, 0.0, work, b->v_unrel) || add_ex(op, b->lx, b->lx, -cx, 0.0, work, b->v_unrel) || add_ex(op, b->ly, b->ly, -cx, 0.0, work, b->v_unrel) || add_ex(op, op->occ, b->wide_x, -cx, 1.0, work, b->v_sym) || add_ex(op, op->occ, b->wide_y, -cx, -1.0, work, b->v_asym);
        if (!status && op->hyb_lr != 0.0) {
            const double clr = op->hyb_lr;
            status = add_ex_lr(op, op->occ, occ_oo, -clr, 0.0, work, b->v_unrel) || add_ex_lr(op, b->lx, b->lx, -clr, 0.0, work, b->v_unrel) || add_ex_lr(op, b->ly, b->ly, -clr, 0.0, work, b->v_unrel) || add_ex_lr(op, op->occ, b->wide_x, -clr, 1.0, work, b->v_sym) || add_ex_lr(op, op->occ, b->wide_y, -clr, -1.0, work, b->v_asym);
        }
    }
    if (!status && dft) {
        const gdft_mark bmark = gdft_arena_mark();
        double *both = gdft_take((size_t)(2 * nn) * sizeof(double));
        double *dens_fields = fields + 15 * np;
        status = !both;
        if (!status) {
            memcpy(both, b->unrel, (size_t)nn * sizeof(double));
            memcpy(both + nn, b->sym, (size_t)nn * sizeof(double));
            status = gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 2, level, both, nthreads, dens_fields);
        }
        if (!status) {
            memcpy(b->f_unrel, dens_fields, (size_t)(5 * np) * sizeof(double));
            memcpy(b->f_sym, dens_fields + 5 * np, (size_t)(5 * np) * sizeof(double));
            map_fields(op, op->map[0], b->f_unrel, fields);
            map_fields(op, op->map[triplet], b->f_sym, fields + 5 * np);
            status = third_fields(op, b->f_sym, triplet ? -1.0 : 1.0, b->vpot_third);
            memcpy(fields + 10 * np, b->vpot_third, (size_t)(5 * np) * sizeof(double));
        }
        if (!status)
            status = gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 3, level, fields, nthreads, vxc);
        if (!status)
            for (int64_t e = 0; e < nn; e++)
                b->v_unrel[e] += vxc[e], b->v_sym[e] += vxc[nn + e], b->v_d3[e] = vxc[2 * nn + e];
        gdft_arena_free(bmark);
    }
    /* the core multipliers need the orbital gradient and then change it */
    for (int pass = op->core ? 0 : 1; pass < 2 && !status; pass++) {
        status = gdft_exg_zrhs(bl, n, o, v, nthreads, op->occ, op->virt, b->p_oo, b->p_vv, x, y, b->v_unrel,
            b->v_d3, b->v_sym, b->v_asym, b->half_o, b->half_v, b->rhs);
        if (!status && !pass)
            status = core_relax(op, b, work);
    }
    if (!status)
        status = solve_z(op, b);
    if (!status)
        status = gdft_exg_zdm(bl, n, o, v, nthreads, op->occ, op->virt, b->z, b->unrel, b->resp, b->diff);
    if (!status) {
        /* potential of the orbital response; its fit coefficients complete those of the difference density */
        const gdft_mark rfmark = gdft_arena_mark();
        double *coeff_resp = gdft_take((size_t)naux * sizeof(double));
        status = !coeff_resp;
        if (!status) {
            for (int64_t e = 0; e < nn; e++)
                b->coul_in[e] = b->resp[e];
            coulomb(op, 1, b->coul_in, coeff_resp, b->coul);
            if (op->w->solv && gdft_solv_resp(op->w->solv, op->m, 1, b->coul_in, b->coul, 0))
                status = -1;
            for (int64_t p = 0; p < naux; p++)
                b->coeff[naux + p] += coeff_resp[p];
            memset(b->v_resp, 0, (size_t)nn * sizeof(double));
            add_scaled(b->v_resp, 2.0, b->coul, nn);
        }
        gdft_arena_free(rfmark);
    }
    if (!status && (cx != 0.0 || op->hyb_lr != 0.0)) {
        gemm(op, 0, 1, n, o, v, 1.0, op->virt, b->z, 0.0, b->lz);
        if (cx != 0.0)
            status = add_ex(op, op->occ, b->lz, -cx, 1.0, work, b->v_resp);
        if (!status && op->hyb_lr != 0.0)
            status = add_ex_lr(op, op->occ, b->lz, -op->hyb_lr, 1.0, work, b->v_resp);
    }
    if (!status && dft) {
        status = gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 1, level, b->resp, nthreads, b->f_resp);
        if (!status) {
            map_fields(op, op->map[0], b->f_resp, fields);
            status = gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 1, level, fields, nthreads, vxc);
        }
        if (!status)
            for (int64_t e = 0; e < nn; e++)
                b->v_resp[e] += vxc[e];
    }
    if (!status) {
        memset(b->weighted, 0, (size_t)nn * sizeof(double));
        status = gdft_exg_w(bl, n, o, v, nthreads, b->eps, op->occ, op->virt, b->p_oo, b->p_vv, b->z, b->half_o,
            b->half_v, b->v_resp,
            b->weighted);
    }
    gdft_arena_free(rmark);
    return status ? -1 : 0;
}

/* gradient (natm, 3) of the excitation energy with amplitudes x, y (o, v), added into grad */
int td_grad(td_op *op, const double *x, const double *y, int triplet, int paired, double *grad) {
    GDFT_SPAN_FN("excited");
    /* the exact-integral reference backend has no excited gradient */
    if (!op->w->dfb)
        return -1;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v, np = op->job->func->is_dft ? op->np : 0;
    const int64_t naux = op->w->df.mf.naux;
    const int64_t total = 13 * nn + o * o + v * v + n * o + n * v + 5 * dim + 5 * n * o + 20 * np + o + v;
    const gdft_mark zmark = gdft_arena_mark();
    double *store = gdft_take_zeros((size_t)total * sizeof(double));
    zbuf b = { 0 };
    b.coul_in = gdft_take((size_t)(3 * nn) * sizeof(double));
    b.coul = gdft_take((size_t)(3 * nn) * sizeof(double));
    b.coeff = gdft_take((size_t)(3 * naux) * sizeof(double));
    double *part = gdft_take_zeros((size_t)(3 * op->m->natm) * sizeof(double));
    int status = !store || !b.coul_in || !b.coul || !b.coeff || !part;
    if (!status) {
        double *cur = store;
        double **mats[] = { &b.unrel, &b.sym, &b.asym, &b.v_unrel, &b.v_sym, &b.v_asym, &b.v_d3,
            &b.v_resp, &b.resp, &b.diff, &b.weighted };
        for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++)
            *mats[i] = take(&cur, nn);
        b.p_oo = take(&cur, o * o), b.p_vv = take(&cur, v * v);
        b.half_o = take(&cur, n * o), b.half_v = take(&cur, n * v);
        b.rhs = take(&cur, dim), b.z = take(&cur, dim), b.r = take(&cur, dim), b.p = take(&cur, dim);
        b.ap = take(&cur, dim);
        b.lx = take(&cur, n * o), b.ly = take(&cur, n * o), b.lz = take(&cur, n * o);
        b.wide_x = take(&cur, n * o), b.wide_y = take(&cur, n * o);
        b.f_unrel = take(&cur, 5 * np), b.f_sym = take(&cur, 5 * np), b.f_resp = take(&cur, 5 * np);
        b.vpot_third = take(&cur, 5 * np);
        b.eps = take(&cur, o + v);
        for (int64_t p = 0; p < o + v; p++)
            b.eps[p] = (double)op->w->eps[p];
        status = relax_dens(op, &b, x, y, triplet);
    }
    if (!status)
        status = gdft_grad_1e(op->job, op->m, b.diff, b.weighted, op->nthreads, part);
    if (!status)
        status = two_elec_grad(op, &b, x, y, triplet, paired, part);
    if (!status && op->job->func->is_dft)
        status = xc_grad_part(op, &b, triplet, part);
    if (!status && op->w->solv)
        status = gdft_solv_grad_resp(op->w->solv, op->m, op->w->D_f, b.diff, b.sym, triplet, grad);
    if (!status)
        for (int e = 0; e < 3 * op->m->natm; e++)
            grad[e] += (double)part[e];
    gdft_arena_free(zmark);
    return status ? -1 : 0;
}

/* Compute first-order AO overlap derivative S^{R,(x)}_{mu,nu} = <chi_mu | d/dR_x chi_nu> for all 3*natm coords.
 * libcint ipovlp returns <nabla_1 chi_mu | chi_nu>, so <chi_mu | d/dR_A chi_nu> = -<chi_mu | nabla_2 chi_nu>
 * = -<nabla_1 chi_nu | chi_mu> for nu on atom A. */
static int td_ao_ipovlp(const gdft_job *job, const gdft_mol *m, double *ip3) {
    const int64_t n = m->nao, nn = n * n;
    const int natm = m->natm;
    memset(ip3, 0, (size_t)(3 * nn) * sizeof(double));
    const int64_t shs[2] = { 0, m->nbas };
    const int64_t w = gdft_query_work(job->ci->ipovlp, 2, m->atm, natm, m->bas, m->nbas, m->env);
    gdft_int_mat(job->ci->ipovlp, 0, w, ip3, m->ao_offs, shs, shs, 0, 3, n, n,
        m->atm, natm, m->bas, m->nbas, m->env, job->nthreads);
    return 0;
}

static void td_contract_sright(const gdft_mol *m, const double *ip3, const double *m_ao, double *out_nx) {
    const int64_t n = m->nao, nn = n * n;
    memset(out_nx, 0, (size_t)(3 * m->natm) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        const double *mrow = m_ao + mu * n;
        for (int64_t nu = 0; nu < n; nu++) {
            const double mv = mrow[nu];
            if (mv == 0.0) continue;
            const int atom_nu = (int)m->sh_atm[m->ao_sh[nu]];
            const int64_t idx = nu * n + mu;
            out_nx[3 * atom_nu + 0] -= mv * ip3[0 * nn + idx];
            out_nx[3 * atom_nu + 1] -= mv * ip3[1 * nn + idx];
            out_nx[3 * atom_nu + 2] -= mv * ip3[2 * nn + idx];
        }
    }
}

/* Ground-to-excited Chernyak-Mukamel coupling:
 * <Psi_0 | d/dR_x Psi_J> = sqrt(2) * sum_{ia} (X^J_{ia} + Y^J_{ia}) * (U^{(x)}_{ia} + S^{R,(x)}_{ia}). */
static int td_nacv_gs_ex(const td_op *op, const gdft_cphf_nuc *nuc, const double *ip3,
    const double *xj, const double *yj, double sgn, double *nac_vec) {
    const gdft_blas *bl = op->job->bl;
    const gdft_mol *m = op->m;
    const int nx = 3 * m->natm;
    const int64_t n = op->n, nn = n * n, nmo = op->w->nmo, core = op->core, o = op->o, v = op->v, dim = o * v;
    const gdft_mark mk = gdft_arena_mark();
    double *xpy = gdft_take((size_t)dim * sizeof(double));
    double *tmp = gdft_take((size_t)(n * v) * sizeof(double));
    double *m_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *sr_nx = gdft_take_zeros((size_t)nx * sizeof(double));
    if (!xpy || !tmp || !m_ao || !sr_nx)
        return gdft_arena_free(mk), -1;
    for (int64_t e = 0; e < dim; e++)
        xpy[e] = xj[e] + yj[e];
    bl->dgemm(101, 111, 111, n, v, o, 1.0, op->occ, o, xpy, v, 0.0, tmp, v);
    bl->dgemm(101, 111, 112, n, n, v, 1.0, tmp, v, op->virt, v, 0.0, m_ao, n);
    td_contract_sright(m, ip3, m_ao, sr_nx);
    const double fac = sgn * sqrt(2.0);
    for (int x = 0; x < nx; x++) {
        const double *ux = nuc->u_mo + (int64_t)x * nmo * nmo;
        double acc = sr_nx[x];
        for (int64_t i = 0; i < o; i++) {
            const int64_t pi = core + i;
            for (int64_t a = 0; a < v; a++)
                acc += xpy[i * v + a] * ux[pi * nmo + m->nocc + a];
        }
        nac_vec[x] = fac * acc;
    }
    gdft_arena_free(mk);
    return 0;
}

/* Accumulate DF 2-electron AO derivative weights for a single (x, y) pair scaled by `scale`. */
static int td_nacv_df_pair_wts(td_op *op, const double *x, const double *y, int paired, double scale,
    const double *root, double *wts, double *met) {
    const gdft_dfit *d = &op->w->df;
    const int64_t n = op->n, nn = n * n, naux = d->mf.naux, o = op->o, v = op->v, dim = o * v;
    const gdft_mark mk = gdft_arena_mark();
    double *xpy = gdft_take((size_t)dim * sizeof(double));
    double *lx = gdft_take((size_t)(n * o) * sizeof(double));
    double *sym = gdft_take_zeros((size_t)nn * sizeof(double));
    double *zero_nn = gdft_take_zeros((size_t)nn * sizeof(double));
    double *zero_aux = gdft_take_zeros((size_t)naux * sizeof(double));
    double *ct = gdft_take_zeros((size_t)naux * sizeof(double));
    double *coul_tmp = gdft_take_zeros((size_t)nn * sizeof(double));
    double *w_loc = gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
    double *m_loc = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    int status = !xpy || !lx || !sym || !zero_nn || !zero_aux || !ct || !coul_tmp || !w_loc || !m_loc;
    if (!status) {
        for (int64_t e = 0; e < dim; e++)
            xpy[e] = x[e] + y[e];
        gemm(op, 0, 1, n, o, v, 1.0, op->virt, xpy, 0.0, lx);
        gemm(op, 0, 1, n, n, o, 1.0, lx, op->occ, 0.0, sym);
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = mu; nu < n; nu++) {
                const double s = sym[mu * n + nu] + sym[nu * n + mu];
                sym[mu * n + nu] = sym[nu * n + mu] = s;
            }
        coulomb(op, 1, sym, ct, coul_tmp);
        memset(w_loc, 0, (size_t)(naux * nn) * sizeof(double));
        gdft_exg_jwts(naux, n, op->nthreads, zero_aux, zero_aux, ct, zero_nn, zero_nn, sym, w_loc, m_loc);
        if (op->hyb != 0.0)
            status = gdft_exg_dfk_store(op->job->bl, d->nfit, naux, n, o, v, op->nthreads, op->hyb, op->w->dfb, root,
                op->occ, op->virt, zero_nn, x, y, paired, w_loc, m_loc);
        if (!status) {
            const int64_t nwn = naux * nn, naa = naux * naux;
            for (int64_t e = 0; e < nwn; e++)
                wts[e] += scale * w_loc[e];
            for (int64_t e = 0; e < naa; e++)
                met[e] += scale * m_loc[e];
        }
    }
    gdft_big_free(w_loc);
    gdft_arena_free(mk);
    return status ? -1 : 0;
}

/* Bilinear DF 2-electron AO integral derivative:
 * 0.5 * [(X^I+Y^I)^T (A+B)_{2e}^{[x]} (X^J+Y^J) + (X^I-Y^I)^T (A-B)_{2e}^{[x]} (X^J-Y^J)]
 * evaluated via exact polarization 0.25 * (Q(I+J) - Q(I-J)) in a single 3c/2c integral derivative pass. */
static int td_nacv_ao_2e(td_op *op, const double *xi, const double *yi, const double *xj, const double *yj,
    int paired, double *ao_grad) {
    const gdft_mol *m = op->m;
    const gdft_dfit *d = &op->w->df;
    const gdft_cint *ci = op->job->ci;
    const int64_t n = op->n, nn = n * n, naux = d->mf.naux, norb = m->nbas, nax = d->nsh - norb;
    const int64_t dim = op->o * op->v;
    const int nthreads = op->nthreads;
    memset(ao_grad, 0, (size_t)(3 * m->natm) * sizeof(double));
    if (!op->w->dfb)
        return 0;
    double *wts = gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
    const gdft_mark mk = gdft_arena_mark();
    double *met = gdft_take_zeros((size_t)(naux * naux) * sizeof(double));
    double *xp = gdft_take((size_t)dim * sizeof(double)), *yp = gdft_take((size_t)dim * sizeof(double));
    double *xm = gdft_take((size_t)dim * sizeof(double)), *ym = gdft_take((size_t)dim * sizeof(double));
    double *schw = gdft_take((size_t)(norb * norb) * sizeof(double));
    double *orb = gdft_take_zeros((size_t)(3 * norb) * sizeof(double));
    double *aux = gdft_take_zeros((size_t)(3 * nax) * sizeof(double));
    double *zero_c = gdft_take_zeros((size_t)naux * sizeof(double));
    double *zero_d = gdft_take_zeros((size_t)nn * sizeof(double));
    double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
    double *owned = NULL;
    int status = !wts || !met || !xp || !yp || !xm || !ym || !schw || !orb || !aux || !zero_c || !zero_d || !rows;
    if (!status) {
        memset(wts, 0, (size_t)(naux * nn) * sizeof(double));
        for (int64_t e = 0; e < dim; e++) {
            xp[e] = xi[e] + xj[e], yp[e] = yi[e] + yj[e];
            xm[e] = xi[e] - xj[e], ym[e] = yi[e] - yj[e];
        }
        const double *root = op->hyb != 0.0 ? dense_root_mf(op, &d->mf, &owned) : NULL;
        if (op->hyb != 0.0 && !root)
            status = -1;
        if (!status)
            status = td_nacv_df_pair_wts(op, xp, yp, paired, 0.25, root, wts, met)
                || td_nacv_df_pair_wts(op, xm, ym, paired, -0.25, root, wts, met);
    }
    if (!status) {
        for (int64_t e = 0; e < norb * norb; e++)
            schw[e] = (double)op->w->schwarz[e];
        const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, d->nsh };
        void *opt = NULL;
        ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w3 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
        const int64_t w2 = gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env);
        gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, d->offs, ao_sh, aux_sh, wts, zero_c, zero_d, n, schw, _TD_SCREEN,
            orb, aux, m->atm, m->natm, d->bas, d->nsh, d->env, nthreads);
        ci->opt_del(&opt);
        td_metric_grad_stream(ci->iperi2c, w2, d->offs, norb, d->nsh, n, naux, met, rows,
            m->atm, m->natm, d->bas, d->env, nthreads);
        for (int64_t s = 0; s < d->nsh; s++) {
            const int a = d->bas[s * BAS_SLOTS + ATOM_OF];
            for (int k = 0; k < 3; k++) {
                if (s < norb) {
                    ao_grad[3 * a + k] -= 2.0 * orb[3 * s + k];
                    continue;
                }
                double tot = -aux[3 * (s - norb) + k];
                for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                    tot += rows[3 * p + k];
                ao_grad[3 * a + k] += tot;
            }
        }
    }
    gdft_big_free(wts), gdft_big_free(owned);
    gdft_arena_free(mk);
    return status ? -1 : 0;
}

/* Bilinear DFT XC kernel AO + Becke weight derivative for (T_sym^I | f_xc^{[x]} | T_sym^J). */
static int td_nacv_ao_xc(td_op *op, const double *t_sym_i, const double *t_sym_j, double *ao_grad) {
    if (!op->job->func->is_dft || op->np <= 0)
        return 0;
    const gdft_mol *m = op->m;
    const int64_t n = op->n, nn = n * n, np = op->np;
    const int nx = 3 * m->natm;
    const gdft_mark mk = gdft_arena_mark();
    double *dens = gdft_take((size_t)(2 * nn) * sizeof(double));
    double *f_i = gdft_take_zeros((size_t)(5 * np) * sizeof(double));
    double *f_j = gdft_take_zeros((size_t)(5 * np) * sizeof(double));
    double *p_i = gdft_take_zeros((size_t)(5 * np) * sizeof(double));
    double *p_j = gdft_take_zeros((size_t)(5 * np) * sizeof(double));
    double *fields = gdft_take_zeros((size_t)(10 * np) * sizeof(double));
    double *xc_g = gdft_take_zeros((size_t)nx * sizeof(double));
    int64_t *fn_atm = gdft_take((size_t)n * sizeof(int64_t));
    int status = !dens || !f_i || !f_j || !p_i || !p_j || !fields || !xc_g || !fn_atm;
    if (!status) {
        memcpy(dens, t_sym_i, (size_t)nn * sizeof(double));
        memcpy(dens + nn, t_sym_j, (size_t)nn * sizeof(double));
        double *f_both = gdft_take_zeros((size_t)(10 * np) * sizeof(double));
        if (!f_both) {
            status = -1;
        } else {
            status = gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, op->job->bl, 2, op->job->func->level,
                dens, op->nthreads, f_both);
            if (!status) {
                memcpy(f_i, f_both, (size_t)(5 * np) * sizeof(double));
                memcpy(f_j, f_both + 5 * np, (size_t)(5 * np) * sizeof(double));
                map_fields(op, op->map[0], f_i, p_i);
                map_fields(op, op->map[0], f_j, p_j);
                for (int64_t e = 0; e < 5 * np; e++) {
                    fields[e] = 0.25 * p_j[e];
                    fields[5 * np + e] = 0.25 * p_i[e];
                }
                for (int64_t mu = 0; mu < n; mu++)
                    fn_atm[mu] = m->sh_atm[m->ao_sh[mu]];
                const int64_t *own_g = op->grid->blks + op->grid->nblk + 1;
                status = gdft_xc_grad_mol(&m->xc_basis, &op->grid->xc_grid, NULL, op->job->bl, 2,
                    op->job->func->level, m->natm, fn_atm, own_g, dens, fields, NULL, NULL, op->nthreads, xc_g);
                if (!status && m->natm > 1) {
                    const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
                    const double *rad_wts = op->grid->wts + np, *inv_dist = op->grid->wts + 2 * np,
                                 *adj = inv_dist + nn_atm;
                    double *eps_ij = gdft_take_zeros((size_t)np * sizeof(double));
                    double *wgrad = gdft_take_zeros((size_t)nx * sizeof(double));
                    if (eps_ij && wgrad) {
                        for (int64_t c = 0; c < op->nc; c++) {
                            const double *fi_c = f_i + c * np, *pj_c = p_j + c * np;
                            for (int64_t p = 0; p < np; p++)
                                eps_ij[p] += 0.25 * pj_c[p] * fi_c[p];
                        }
                        gdft_becke_grad(op->grid->pts, own_g, rad_wts, np, m->xyz_f, m->natm, inv_dist, adj, 3,
                            eps_ij, wgrad, op->nthreads);
                        for (int x = 0; x < nx; x++)
                            xc_g[x] += wgrad[x];
                    }
                }
                for (int x = 0; x < nx; x++)
                    ao_grad[x] += xc_g[x];
            }
        }
    }
    gdft_arena_free(mk);
    return status ? -1 : 0;
}

/* Excited-to-excited Furche/Subotnik response coupling d_{IJ}^{[x]} = <Psi_I | d/dR_x Psi_J>. */
static int td_nacv_ex_ex(td_op *op, const gdft_cphf_nuc *nuc, const double *ip3,
    const double *xi, const double *yi, const double *xj, const double *yj,
    int paired, double de, double *nac_vec) {
    if (fabs(de) < 1e-12)
        return -1;
    const gdft_blas *bl = op->job->bl;
    const gdft_mol *m = op->m;
    const int nx = 3 * m->natm;
    const int64_t n = op->n, nn = n * n, nmo = op->w->nmo, core = op->core, o = op->o, v = op->v, dim = o * v;
    const double *c_o = op->occ, *c_v = op->virt;
    const gdft_mark mk = gdft_arena_mark();

    double *xpy_i = gdft_take((size_t)dim * sizeof(double)), *xmy_i = gdft_take((size_t)dim * sizeof(double));
    double *xpy_j = gdft_take((size_t)dim * sizeof(double)), *xmy_j = gdft_take((size_t)dim * sizeof(double));
    double *lx_j = gdft_take((size_t)(n * o) * sizeof(double)), *ly_j = gdft_take((size_t)(n * o) * sizeof(double));
    double *lx_i = gdft_take((size_t)(n * o) * sizeof(double));
    double *t_sym_i = gdft_take_zeros((size_t)nn * sizeof(double)), *t_sym_j = gdft_take_zeros((size_t)nn * sizeof(double));
    double *g_sym_j = gdft_take_zeros((size_t)nn * sizeof(double)), *g_asym_j = gdft_take_zeros((size_t)nn * sizeof(double));
    double *dt_j = gdft_take_zeros((size_t)nn * sizeof(double)), *g_dtj = gdft_take_zeros((size_t)nn * sizeof(double));
    double *ex_w = gdft_take((size_t)nn * sizeof(double)), *t_mo = gdft_take((size_t)dim * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *c_ox = gdft_take((size_t)(n * o) * sizeof(double)), *c_vx = gdft_take((size_t)(n * v) * sizeof(double));
    double *m_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double)), *m_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    double *m_ao = gdft_take_zeros((size_t)nn * sizeof(double)), *sr_nx = gdft_take_zeros((size_t)nx * sizeof(double));
    double *ao_grad = gdft_take_zeros((size_t)nx * sizeof(double));
    if (!xpy_i || !xmy_i || !xpy_j || !xmy_j || !lx_j || !ly_j || !lx_i || !t_sym_i || !t_sym_j || !g_sym_j
        || !g_asym_j || !dt_j || !g_dtj || !ex_w || !t_mo || !tmp || !c_ox || !c_vx || !m_vv || !m_oo || !m_ao
        || !sr_nx || !ao_grad)
        return gdft_arena_free(mk), -1;

    for (int64_t e = 0; e < dim; e++) {
        xpy_i[e] = xi[e] + yi[e], xmy_i[e] = xi[e] - yi[e];
        xpy_j[e] = xj[e] + yj[e], xmy_j[e] = xj[e] - yj[e];
    }
    bl->dgemm(101, 111, 112, n, o, v, 1.0, c_v, v, xpy_i, v, 0.0, lx_i, o);
    bl->dgemm(101, 111, 112, n, n, o, 1.0, lx_i, o, c_o, o, 0.0, t_sym_i, n);
    bl->dgemm(101, 111, 112, n, o, v, 1.0, c_v, v, xpy_j, v, 0.0, lx_j, o);
    bl->dgemm(101, 111, 112, n, n, o, 1.0, lx_j, o, c_o, o, 0.0, t_sym_j, n);
    bl->dgemm(101, 111, 112, n, o, v, 1.0, c_v, v, xmy_j, v, 0.0, ly_j, o);
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t nu = mu; nu < n; nu++) {
            const double si = t_sym_i[mu * n + nu] + t_sym_i[nu * n + mu];
            const double sj = t_sym_j[mu * n + nu] + t_sym_j[nu * n + mu];
            t_sym_i[mu * n + nu] = t_sym_i[nu * n + mu] = si;
            t_sym_j[mu * n + nu] = t_sym_j[nu * n + mu] = sj;
        }

    /* Unperturbed G_sym[T_sym^J] = 2 J[T_sym^J] - c_x K[T_sym^J] + f_xc[T_sym^J] and G_asym = -c_x K[T_asym^J]. */
    if (op->w->dfb) {
        coulomb(op, 1, t_sym_j, NULL, g_sym_j);
        for (int64_t e = 0; e < nn; e++)
            g_sym_j[e] *= 2.0;
        if (op->hyb != 0.0) {
            add_ex(op, c_o, lx_j, -op->hyb, 1.0, ex_w, g_sym_j);
            add_ex(op, c_o, ly_j, -op->hyb, -1.0, ex_w, g_asym_j);
        }
    }
    if (op->job->func->is_dft && op->np > 0) {
        double *f_j = gdft_take_zeros((size_t)(5 * op->np) * sizeof(double));
        double *p_j = gdft_take_zeros((size_t)(5 * op->np) * sizeof(double));
        double *vxc_j = gdft_take_zeros((size_t)nn * sizeof(double));
        if (f_j && p_j && vxc_j) {
            if (gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 1, op->job->func->level,
                    t_sym_j, op->nthreads, f_j) == 0) {
                map_fields(op, op->map[0], f_j, p_j);
                if (gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 1, op->job->func->level,
                        p_j, op->nthreads, vxc_j) == 0)
                    for (int64_t e = 0; e < nn; e++)
                        g_sym_j[e] += vxc_j[e];
            }
        }
    }

    /* Exact AO 2e + XC integral derivatives for (X^I, Y^I)^T (A, B)^{[x]} (X^J, Y^J). */
    int status = td_nacv_ao_2e(op, xi, yi, xj, yj, paired, ao_grad);
    if (!status && op->job->func->is_dft)
        status = td_nacv_ao_xc(op, t_sym_i, t_sym_j, ao_grad);

    /* MO-derivative overlap matrices M_vv, M_oo and S^R contraction. */
    bl->dgemm(101, 112, 111, v, v, o, 1.0, xi, v, xj, v, 0.0, m_vv, v);
    bl->dgemm(101, 112, 111, v, v, o, -1.0, yi, v, yj, v, 1.0, m_vv, v);
    bl->dgemm(101, 111, 112, o, o, v, 1.0, xj, v, xi, v, 0.0, m_oo, o);
    bl->dgemm(101, 111, 112, o, o, v, -1.0, yj, v, yi, v, 1.0, m_oo, o);
    bl->dgemm(101, 111, 111, n, v, v, 1.0, c_v, v, m_vv, v, 0.0, tmp, v);
    bl->dgemm(101, 111, 112, n, n, v, 1.0, tmp, v, c_v, v, 0.0, m_ao, n);
    bl->dgemm(101, 111, 111, n, o, o, 1.0, c_o, o, m_oo, o, 0.0, tmp, o);
    bl->dgemm(101, 111, 112, n, n, o, -1.0, tmp, o, c_o, o, 1.0, m_ao, n);
    td_contract_sright(m, ip3, m_ao, sr_nx);

    for (int x = 0; !status && x < nx; x++) {
        const double *ux = nuc->u_mo + (int64_t)x * nmo * nmo;
        const double *ed = nuc->eps_d + (int64_t)x * nmo;
        bl->dgemm(101, 111, 111, n, o, nmo, 1.0, op->w->C_f, nmo, ux + core, nmo, 0.0, c_ox, o);
        bl->dgemm(101, 111, 111, n, v, nmo, 1.0, op->w->C_f, nmo, ux + m->nocc, nmo, 0.0, c_vx, v);

        double h_ij_x = ao_grad[x];
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const double d_eps = ed[m->nocc + a] - ed[core + i];
                h_ij_x += (xi[i * v + a] * xj[i * v + a] + yi[i * v + a] * yj[i * v + a]) * d_eps;
            }

        /* Symmetric (A+B) C^{(x)} response */
        bl->dgemm(101, 111, 112, n, o, v, 1.0, c_vx, v, xpy_j, v, 0.0, tmp, o);
        bl->dgemm(101, 111, 112, n, n, o, 1.0, tmp, o, c_o, o, 0.0, dt_j, n);
        bl->dgemm(101, 111, 112, n, n, o, 1.0, lx_j, o, c_ox, o, 1.0, dt_j, n);
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t nu = mu; nu < n; nu++) {
                const double s = dt_j[mu * n + nu] + dt_j[nu * n + mu];
                dt_j[mu * n + nu] = dt_j[nu * n + mu] = s;
            }
        if (op->w->dfb) {
            memset(g_dtj, 0, (size_t)nn * sizeof(double));
            coulomb(op, 1, dt_j, NULL, g_dtj);
            for (int64_t e = 0; e < nn; e++)
                g_dtj[e] *= 2.0;
            if (op->hyb != 0.0) {
                add_ex(op, c_o, tmp, -op->hyb, 1.0, ex_w, g_dtj);
                add_ex(op, c_ox, lx_j, -op->hyb, 1.0, ex_w, g_dtj);
            }
            if (op->job->func->is_dft && op->np > 0) {
                const gdft_mark xmk = gdft_arena_mark();
                double *fd = gdft_take_zeros((size_t)(5 * op->np) * sizeof(double));
                double *pd = gdft_take_zeros((size_t)(5 * op->np) * sizeof(double));
                double *vx = gdft_take_zeros((size_t)nn * sizeof(double));
                if (fd && pd && vx && gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 1,
                        op->job->func->level, dt_j, op->nthreads, fd) == 0) {
                    map_fields(op, op->map[0], fd, pd);
                    if (gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 1, op->job->func->level,
                            pd, op->nthreads, vx) == 0)
                        for (int64_t e = 0; e < nn; e++)
                            g_dtj[e] += vx[e];
                }
                gdft_arena_free(xmk);
            }
            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_dtj, n, c_v, v, 0.0, tmp, v);
            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_o, o, tmp, v, 0.0, t_mo, v);
            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_sym_j, n, c_v, v, 0.0, tmp, v);
            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_ox, o, tmp, v, 1.0, t_mo, v);
            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_sym_j, n, c_vx, v, 0.0, tmp, v);
            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_o, o, tmp, v, 1.0, t_mo, v);
            for (int64_t e = 0; e < dim; e++)
                h_ij_x += 0.5 * xpy_i[e] * t_mo[e];
        }

        /* Antisymmetric (A-B) exchange C^{(x)} response */
        if (op->w->dfb && op->hyb != 0.0) {
            memset(g_dtj, 0, (size_t)nn * sizeof(double));
            bl->dgemm(101, 111, 112, n, o, v, 1.0, c_vx, v, xmy_j, v, 0.0, tmp, o);
            add_ex(op, c_o, tmp, -op->hyb, -1.0, ex_w, g_dtj);
            add_ex(op, c_ox, ly_j, -op->hyb, -1.0, ex_w, g_dtj);
            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_dtj, n, c_v, v, 0.0, tmp, v);
            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_o, o, tmp, v, 0.0, t_mo, v);
            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_asym_j, n, c_v, v, 0.0, tmp, v);
            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_ox, o, tmp, v, 1.0, t_mo, v);
            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_asym_j, n, c_vx, v, 0.0, tmp, v);
            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_o, o, tmp, v, 1.0, t_mo, v);
            for (int64_t e = 0; e < dim; e++)
                h_ij_x += 0.5 * xmy_i[e] * t_mo[e];
        }

        double ov_term = sr_nx[x];
        for (int64_t a = 0; a < v; a++)
            for (int64_t b = 0; b < v; b++)
                ov_term += m_vv[a * v + b] * ux[(m->nocc + a) * nmo + (m->nocc + b)];
        for (int64_t j = 0; j < o; j++)
            for (int64_t i = 0; i < o; i++)
                ov_term -= m_oo[j * o + i] * ux[(core + j) * nmo + (core + i)];
        nac_vec[x] = h_ij_x / de + ov_term;
    }

    gdft_arena_free(mk);
    return status ? -1 : 0;
}

/* Analytic TDDFT/TDA non-adiabatic derivative coupling vector d_{IJ} = <Psi_I | d/dR Psi_J>
 * via Chernyak-Mukamel (0->J) and Furche/Subotnik response coupling (I->J) using exact CPHF U^{(x)},
 * exact AO overlap derivative S^{R,(x)}, and exact first-order response derivative A^{(x)}. */
int gdft_td_nacv(const gdft_job *job, int state_i, int state_j, int paired, double *nac_vec, double *de_ij) {
    GDFT_SPAN_STAGE(_sp_nacv, "excited", "td_nacv");
    if (!job || !nac_vec || state_i < 0 || state_j < 0 || state_i == state_j)
        return -1;
    gdft_job dj = *job;
    dj.nosymm = 1;
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res scf_res = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, &dj);
    if (!status && dj.func->is_dft)
        gdft_grid_init_job(&grid, &m, &dj, 1, dj.nthreads);
    if (!status)
        status = gdft_scf_run(&w, &dj, &m, dj.func->is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark_t);
    if (!status && (scf_res.scf_unconv || m.nspin != 1))
        status = -1;

    const int natm = m.natm, nx = 3 * natm;
    const int64_t n = w.n, nmo = w.nmo, nn = n * n;
    const int64_t core = dj.nfrozen, o = m.nocc - core, v = nmo - m.nocc, dim = o * v;
    const int want = state_i > state_j ? state_i : state_j;

    td_op op = { 0 };
    int op_ready = 0;
    if (!status && core >= 0 && o > 0 && v > 0) {
        status = td_op_init(&op, &w, &dj, &m, dj.func->is_dft ? &grid : NULL, 16, core);
        op_ready = !status;
    } else {
        status = -1;
    }

    gdft_freq gs_freq = { 0 };
    gdft_cphf_nuc nuc = { 0 };
    const gdft_mark amark = gdft_arena_mark();
    double *energy = NULL, *x_all = NULL, *y_all = NULL, *ip3 = NULL;
    if (!status) {
        energy = gdft_take((size_t)want * sizeof(double));
        x_all = gdft_take((size_t)((int64_t)want * dim) * sizeof(double));
        y_all = gdft_take_zeros((size_t)((int64_t)want * dim) * sizeof(double));
        ip3 = gdft_take((size_t)(3 * nn) * sizeof(double));
        gs_freq.hess = gdft_take_zeros((size_t)(nx * nx) * sizeof(double));
        gs_freq.dipd = gdft_take_zeros((size_t)(3 * nx) * sizeof(double));
        if (!energy || !x_all || !y_all || !ip3 || !gs_freq.hess || !gs_freq.dipd)
            status = -1;
    }
    if (!status)
        status = td_solve_roots(&op, want, 0, paired, energy, x_all, y_all);
    if (!status)
        status = gdft_hess_run_nuc(&w, &dj, &m, dj.func->is_dft ? &grid : NULL, &gs_freq, &nuc);
    if (!status)
        status = td_ao_ipovlp(&dj, &m, ip3);

    if (!status) {
        const double ei = state_i == 0 ? 0.0 : energy[state_i - 1];
        const double ej = state_j == 0 ? 0.0 : energy[state_j - 1];
        const double de = ej - ei;
        if (de_ij)
            *de_ij = de;
        memset(nac_vec, 0, (size_t)nx * sizeof(double));
        if (state_i == 0 || state_j == 0) {
            const int st = state_i == 0 ? state_j : state_i;
            const double sgn = state_i == 0 ? 1.0 : -1.0;
            status = td_nacv_gs_ex(&op, &nuc, ip3, x_all + (int64_t)(st - 1) * dim,
                y_all + (int64_t)(st - 1) * dim, sgn, nac_vec);
        } else {
            status = td_nacv_ex_ex(&op, &nuc, ip3, x_all + (int64_t)(state_i - 1) * dim,
                y_all + (int64_t)(state_i - 1) * dim, x_all + (int64_t)(state_j - 1) * dim,
                y_all + (int64_t)(state_j - 1) * dim, paired, de, nac_vec);
        }
    }

    gdft_cphf_nuc_free(&nuc);
    gdft_arena_free(amark);
    if (op_ready)
        td_op_free(&op);
    gdft_wfn_free(&w, &dj);
    if (dj.func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}
