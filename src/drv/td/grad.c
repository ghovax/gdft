/* Analytic gradient of one excitation energy (Furche-Ahlrichs): relaxed difference density from a single Z-vector
 * solve, energy-weighted density, and their contraction with the integral and fixed-grid XC derivatives. */
#include "td.h"
#include "gdft_arena.h"

/* Z-vector relative residual and iteration limit; step of the central difference giving third XC derivatives */
enum { Z_MAXIT = 80 };
static const double Z_RESID = 1e-5;
static const double XC3_STEP = 5e-3;
static const double TD_SCREEN = 1e-10;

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

/* out = a op(b)' for row-major float matrices */
static void gemm(const td_op *op, int ta, int tb, int64_t m, int64_t n, int64_t k, double alpha, const double *a,
    const double *b, double beta, double *c) {
    op->job->bl->dgemm(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, alpha, a, ta ? m : k, b, tb ? k : n, beta, c, n);
}

/* out += cx-scaled K(left right^T), plus its transpose times mirror (0 for none) */
static int add_ex(const td_op *op, const double *left, const double *right, double scale, double mirror,
    double *work, double *out) {
    const int64_t n = op->n;
    if (op->use_cosx && op->hyb != 0.0 && op->hyb_lr == 0.0) {
        const gdft_mark cmark = gdft_arena_mark();
        double *pm = gdft_take((size_t)(n * n) * sizeof(double));
        if (!pm) {
            gdft_arena_free(cmark);
            return -1;
        }
        gemm(op, 0, 1, n, n, op->o, 1.0, left, right, 0.0, pm);
        const int rc = gdft_cosx_tk_batch(&op->cosx, op->job->bl, op->job->ci, &op->cosx_grid.xc_grid,
            op->m->atm, op->m->natm, op->m->bas, op->m->nbas, op->m->env, op->m->env_len,
            pm, 1, 0, op->nthreads, work);
        gdft_arena_free(cmark);
        if (rc)
            return -1;
    } else if (gdft_df_tk(op->job->bl, op->w->dfb, op->w->df.nfit, n, left, op->o, right, 1, 1, work, op->nthreads)) {
        return -1;
    }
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
    if (gdft_df_tk(op->job->bl, op->w->df_lr.store, op->w->df_lr.nfit, n, left, op->o, right, 1, 1, work, op->nthreads))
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
        const double h = (double)dir * XC3_STEP;
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
        for (int64_t e = 0; e < 2 * np; e++) {
            const double moved = op->rho[e] + h * in_rho[e];
            rho[e] = moved > 0.0 ? moved : 0.0;
            if (is_mgga) {
                const double tm = op->tau[e] + h * in_tau[e];
                tau[e] = tm > 0.0 ? tm : 0.0;
            }
        }
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
        for (int64_t e = 0; e < 6 * np; e++) {
            ground[e] = op->ground[e] + h * in_grad[e];
        }
        status = td_kern_make_mgga(&op->job->func->fxc, np, rho, ground, tau, op->nthreads, &kern);
        if (status)
            break;
        /* average of the two spin outputs, central difference, and the factor of one half twice over */
        const double wt = (double)dir * 0.5 / (2.0 * XC3_STEP) * 0.25;
        if (nc > 1) {
            gdft_xc_rvec(kern.h0, kern.rr, kern.rs, kern.ss, ground, 2, 1, np, 1.0, in_rho, in_grad, op->nthreads,
                vpot, vec);
            if (is_mgga) {
                static const int SYM_T[2][2] = { { 0, 1 }, { 1, 2 } };
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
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
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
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
    gdft_df_coul(op->job->bl, op->w->dfb, &op->w->df.mf, op->n, op->w->df.pack, dens, cnt, coeff, coul, op->nthreads);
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
    const double tgt = Z_RESID * (double)sqrt(goal);
    double rho = (double)rz;
    for (int it = 0; it < Z_MAXIT; it++) {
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
/* Seminumerical RIJCOSX nuclear gradient for excited-state hybrid exchange:
 * differentiates E_K^COSX = -hyb * (Tr[P K[D0]] + 0.5*Tr[T_sym K[T_sym]] + (paired?0.5:0)*Tr[T_asym K[T_asym]])
 * via overlap-fitted Q*G*X^T with iprinv point-charge derivatives and ipovlp overlap-fitting derivatives. */
int gdft_cosx_td_grad(const td_op *op, const double *d0, const double *p_diff,
    const double *t_sym, const double *t_asym, int paired, double *grad) {
    if (!op || !op->use_cosx || !op->job->ci->rinv || !op->job->ci->iprinv || !op->job->ci->ipovlp)
        return -1;
    const gdft_mol *m = op->m;
    const gdft_blas *bl = op->job->bl;
    const gdft_cint *ci = op->job->ci;
    const int64_t n = op->n, nn = n * n, npt = op->cosx_grid.npt;
    const int natm = m->natm, nth = op->nthreads;
    if (npt <= 0)
        return 0;

    const gdft_mark mark = gdft_arena_mark();
    double *k_d0 = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_p = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_ts = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_ta = paired ? gdft_take_zeros((size_t)nn * sizeof(double)) : NULL;
    double *ipov = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *w_ov = gdft_take_zeros((size_t)nn * sizeof(double));
    double *env_g = gdft_take((size_t)m->env_len * sizeof(double));
    double *a_ip = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    if (!k_d0 || !k_p || !k_ts || (paired && !k_ta) || !ipov || !w_ov || !env_g || !a_ip) {
        gdft_arena_free(mark);
        return -1;
    }

    int status = gdft_cosx_tk_batch(&op->cosx, bl, ci, &op->cosx_grid.xc_grid, m->atm, natm, m->bas, m->nbas,
        m->env, m->env_len, d0, 1, 1, nth, k_d0);
    if (!status)
        status = gdft_cosx_tk_batch(&op->cosx, bl, ci, &op->cosx_grid.xc_grid, m->atm, natm, m->bas, m->nbas,
            m->env, m->env_len, p_diff, 1, 1, nth, k_p);
    if (!status)
        status = gdft_cosx_tk_batch(&op->cosx, bl, ci, &op->cosx_grid.xc_grid, m->atm, natm, m->bas, m->nbas,
            m->env, m->env_len, t_sym, 1, 1, nth, k_ts);
    if (!status && paired && t_asym)
        status = gdft_cosx_tk_batch(&op->cosx, bl, ci, &op->cosx_grid.xc_grid, m->atm, natm, m->bas, m->nbas,
            m->env, m->env_len, t_asym, 1, 0, nth, k_ta);

    if (!status) {
        const int64_t shs[2] = { 0, m->nbas };
        const int64_t w_ipov = gdft_query_work(ci->ipovlp, 2, m->atm, natm, m->bas, m->nbas, m->env);
        gdft_int_mat(ci->ipovlp, 0, w_ipov, ipov, m->ao_offs, shs, shs, 0, 3, n, n,
            m->atm, natm, m->bas, m->nbas, m->env, nth);
        bl->dgemm(101, 111, 111, n, n, n, 0.5, p_diff, n, k_d0, n, 0.0, w_ov, n);
        bl->dgemm(101, 111, 111, n, n, n, 0.5, d0, n, k_p, n, 1.0, w_ov, n);
        bl->dgemm(101, 111, 111, n, n, n, 0.5, t_sym, n, k_ts, n, 1.0, w_ov, n);
        if (paired && t_asym)
            bl->dgemm(101, 111, 111, n, n, n, 0.5, t_asym, n, k_ta, n, 1.0, w_ov, n);
        const double hyb = op->hyb;
        for (int64_t mu = 0; mu < n; mu++) {
            const int amu = (int)m->sh_atm[m->ao_sh[mu]];
            for (int64_t nu = 0; nu < n; nu++) {
                const double wmn = w_ov[mu * n + nu] + w_ov[nu * n + mu];
                for (int c = 0; c < 3; c++)
                    grad[3 * amu + c] += hyb * wmn * ipov[c * nn + mu * n + nu];
            }
        }
    }

    if (!status) {
        const int64_t shs[2] = { 0, m->nbas };
        memcpy(env_g, m->env, (size_t)m->env_len * sizeof(double));
        const int64_t w_ipr = gdft_query_work(ci->iprinv, 2, m->atm, natm, m->bas, m->nbas, env_g);
        const double hyb = op->hyb;
        const double *pts = op->cosx_grid.pts;
        const double *wts = op->cosx_grid.wts;
        const double *qmat = op->cosx.qmat;
        double *vp = gdft_take((size_t)n * sizeof(double));
        double *vd = gdft_take((size_t)n * sizeof(double));
        double *vs = gdft_take((size_t)n * sizeof(double));
        double *va = (paired && t_asym) ? gdft_take((size_t)n * sizeof(double)) : NULL;
        for (int64_t g = 0; g < npt && vp && vd && vs; g++) {
            const double wg = wts[g];
            if (fabs(wg) < 1e-14)
                continue;
            const double *qg = qmat + g * n;
            double m_norm = 0.0;
            for (int64_t mu = 0; mu < n; mu++) {
                double sp = 0.0, sd = 0.0, ss = 0.0, sa = 0.0;
                for (int64_t nu = 0; nu < n; nu++) {
                    const double qn = qg[nu];
                    sp += p_diff[mu * n + nu] * qn;
                    sd += d0[mu * n + nu] * qn;
                    ss += t_sym[mu * n + nu] * qn;
                    if (va)
                        sa += t_asym[mu * n + nu] * qn;
                }
                vp[mu] = sp;
                vd[mu] = sd;
                vs[mu] = ss;
                if (va)
                    va[mu] = sa;
                m_norm += sp * sp + sd * sd + ss * ss + sa * sa;
            }
            if (m_norm < 1e-22)
                continue;
            env_g[4] = pts[3 * g + 0];
            env_g[5] = pts[3 * g + 1];
            env_g[6] = pts[3 * g + 2];
            memset(a_ip, 0, (size_t)(3 * nn) * sizeof(double));
            gdft_int_mat(ci->iprinv, 0, w_ipr, a_ip, m->ao_offs, shs, shs, 0, 3, n, n,
                m->atm, natm, m->bas, m->nbas, env_g, 1);
            for (int64_t mu = 0; mu < n; mu++) {
                const int amu = (int)m->sh_atm[m->ao_sh[mu]];
                for (int64_t nu = 0; nu < n; nu++) {
                    const double m_mn = vp[mu] * vd[nu] + vd[mu] * vp[nu] + vs[mu] * vs[nu]
                        + (va ? va[mu] * va[nu] : 0.0);
                    if (fabs(m_mn) < 1e-18)
                        continue;
                    for (int c = 0; c < 3; c++)
                        grad[3 * amu + c] += 2.0 * hyb * wg * m_mn * a_ip[c * nn + mu * n + nu];
                }
            }
        }
    }
    gdft_arena_free(mark);
    return status;
}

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
        const char *cg_env = getenv("GDFT_TD_COSX_GRAD");
        const int use_cosx_grad = op->use_cosx && op->hyb != 0.0 && op->hyb_lr == 0.0 && (cg_env && cg_env[0] == '1');
        if (use_cosx_grad) {
            status = gdft_cosx_td_grad(op, dens, b->diff, b->sym, b->asym, paired, grad);
        } else if (op->hyb != 0.0) {
            const double *root = dense_root_mf(op, &d->mf, &owned);
            status = !root || gdft_exg_dfk(op->job->bl, d->nfit, naux, n, op->o, op->v, nthreads, op->hyb, op->w->dfb, root, op->occ, op->virt, b->diff, x, y, paired, wts, met);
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
        gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, d->offs, ao_sh, aux_sh, wts, coeff, dens, n, schw, TD_SCREEN, orb,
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
            status = !root_l || gdft_exg_dfk(op->job->bl, dl->nfit, naux_l, n, op->o, op->v, nthreads, op->hyb_lr,
                dl->store, root_l, op->occ, op->virt, b->diff, x, y, paired, wts_l, met_l);
        }
        if (!status) {
            const int64_t ao_sh[2] = { 0, norb }, aux_sh[2] = { norb, dl->nsh };
            void *opt = NULL;
            ci->opt_iperi3c(&opt, m->atm, m->natm, dl->bas, dl->nsh, dl->env);
            const int64_t w3 = gdft_query_work(ci->iperi3c, 3, m->atm, m->natm, dl->bas, dl->nsh, dl->env);
            const int64_t w2 = gdft_query_work(ci->iperi2c, 2, m->atm, m->natm, dl->bas, dl->nsh, dl->env);
            gdft_3c_grad(ci->iperi3c, (int64_t)opt, w3, dl->offs, ao_sh, aux_sh, wts_l, coeff_l, dens, n, schw, TD_SCREEN,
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
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
        for (int64_t e = 0; e < 5 * np; e++) {
            delta[e] = b->f_unrel[e] + b->f_resp[e];
        }
        /* ground potential: v_rho and (2 v_aa + v_ab) of the alpha gradient */
        double *ground = fields, *relax = fields + 5 * np, *trans = fields + 10 * np;
        memcpy(ground, op->kern.v0, (size_t)np * sizeof(double));
        if (op->nc > 1) {
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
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

/* Analytic TDDFT/TDA non-adiabatic derivative coupling vector d_{IJ} = <Psi_I | d/dR Psi_J>
 * via Chernyak-Mukamel (0->J) and Furche/Subotnik response coupling (I->J) using exact CPHF U^{(x)},
 * exact AO overlap derivative S^{R,(x)}, and exact first-order response derivative A^{(x)}. */
int gdft_td_nacv(const gdft_job *job, int state_i, int state_j, int paired, double *nac_vec, double *de_ij) {
    if (!job || !nac_vec || state_i < 0 || state_j < 0 || state_i == state_j)
        return -1;
    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_grid grid = { 0 };
    gdft_res scf_res = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 0, &scf_res, &mark_t);
    if (!status && (scf_res.scf_unconv || m.nspin != 1))
        status = -1;

    const int natm = m.natm, nx = 3 * natm;
    const int64_t n = w.n, nmo = w.nmo, nn = n * n;
    const int64_t core = job->nfrozen, o = m.nocc - core, v = nmo - m.nocc, dim = o * v;
    const int want = state_i > state_j ? state_i : state_j;

    td_op op = { 0 };
    int op_ready = 0;
    if (!status && core >= 0 && o > 0 && v > 0) {
        status = td_op_init(&op, &w, job, &m, job->func->is_dft ? &grid : NULL, 16, core);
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
        status = gdft_hess_run_ext(&w, job, &m, job->func->is_dft ? &grid : NULL, &gs_freq, &nuc);
    if (!status)
        status = td_ao_ipovlp(job, &m, ip3);

    if (!status) {
        const gdft_blas *bl = job->bl;
        const double ei = state_i == 0 ? 0.0 : energy[state_i - 1];
        const double ej = state_j == 0 ? 0.0 : energy[state_j - 1];
        const double de = ej - ei;
        if (de_ij)
            *de_ij = de;
        memset(nac_vec, 0, (size_t)nx * sizeof(double));

        double *tmp = gdft_take((size_t)(n * nmo) * sizeof(double));
        double *sr_nx = gdft_take_zeros((size_t)nx * sizeof(double));
        double *m_ao = gdft_take_zeros((size_t)nn * sizeof(double));
        if (!tmp || !sr_nx || !m_ao) {
            status = -1;
        } else if (state_i == 0 || state_j == 0) {
            /* Ground-to-excited Chernyak-Mukamel coupling:
             * <Psi_0 | d/dR_x Psi_J> = sqrt(2) * sum_{ia} (X^J_{ia} + Y^J_{ia}) * (U^{(x)}_{ia} + S^{R,(x)}_{ia}). */
            const int st = state_i == 0 ? state_j : state_i;
            const double sgn = state_i == 0 ? 1.0 : -1.0;
            const double *xj = x_all + (int64_t)(st - 1) * dim;
            const double *yj = y_all + (int64_t)(st - 1) * dim;
            const double fac = sgn * sqrt(2.0);
            double *xpy_v = gdft_take((size_t)dim * sizeof(double));
            if (xpy_v) {
                for (int64_t e = 0; e < dim; e++) xpy_v[e] = xj[e] + yj[e];
                bl->dgemm(101, 111, 111, n, v, o, 1.0, op.occ, o, xpy_v, v, 0.0, tmp, v);
                bl->dgemm(101, 111, 112, n, n, v, 1.0, tmp, v, op.virt, v, 0.0, m_ao, n);
                td_contract_sright(&m, ip3, m_ao, sr_nx);
                for (int x = 0; x < nx; x++) {
                    const double *ux = nuc.u_mo + (int64_t)x * nmo * nmo;
                    double acc = sr_nx[x];
                    for (int64_t i = 0; i < o; i++) {
                        const int64_t pi = core + i;
                        for (int64_t a = 0; a < v; a++)
                            acc += xpy_v[i * v + a] * ux[pi * nmo + m.nocc + a];
                    }
                    nac_vec[x] = fac * acc;
                }
            } else {
                status = -1;
            }
        } else {
            /* Excited-to-excited Furche/Subotnik response coupling:
             * d_{IJ}^{[x]} = [(X^I)^T A^{(x)} X^J + ...] / (E_J - E_I) + MO-derivative overlap term. */
            const double *xi = x_all + (int64_t)(state_i - 1) * dim;
            const double *yi = y_all + (int64_t)(state_i - 1) * dim;
            const double *xj = x_all + (int64_t)(state_j - 1) * dim;
            const double *yj = y_all + (int64_t)(state_j - 1) * dim;
            if (fabs(de) < 1e-12) {
                status = -1;
            } else {
                /* Unrelaxed I-J symmetric transition density P^{IJ}_{vv}, P^{IJ}_{oo} and AO density D^{IJ}. */
                double *p_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
                double *p_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double));
                double *d_ij = gdft_take_zeros((size_t)nn * sizeof(double));
                double *c_o = op.occ, *c_v = op.virt;
                double *c_ox = gdft_take((size_t)(n * o) * sizeof(double));
                double *c_vx = gdft_take((size_t)(n * v) * sizeof(double));
                double *t_sym_i = gdft_take_zeros((size_t)nn * sizeof(double));
                double *t_sym_j = gdft_take_zeros((size_t)nn * sizeof(double));
                double *dt_j = gdft_take_zeros((size_t)nn * sizeof(double));
                double *g_tj = gdft_take_zeros((size_t)nn * sizeof(double));
                double *g_dtj = gdft_take_zeros((size_t)nn * sizeof(double));
                double *ex_w = gdft_take((size_t)nn * sizeof(double));
                double *t_mo = gdft_take((size_t)(o * v) * sizeof(double));
                if (!p_oo || !p_vv || !d_ij || !c_ox || !c_vx || !t_sym_i || !t_sym_j || !dt_j || !g_tj || !g_dtj
                    || !ex_w || !t_mo) {
                    status = -1;
                } else {
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t j = 0; j < o; j++)
                            for (int64_t a = 0; a < v; a++)
                                p_oo[i * o + j] -= 0.5 * (xi[i * v + a] * xj[j * v + a] + yi[i * v + a] * yj[j * v + a]
                                    + xj[i * v + a] * xi[j * v + a] + yj[i * v + a] * yi[j * v + a]);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t i = 0; i < o; i++)
                                p_vv[a * v + b] += 0.5 * (xi[i * v + a] * xj[i * v + b] + yi[i * v + a] * yj[i * v + b]
                                    + xj[i * v + a] * xi[i * v + b] + yj[i * v + a] * yi[i * v + b]);
                    /* Build T_sym^J = C_o (X^J+Y^J) C_v^T + h.c. and its unperturbed response G[T_sym^J]. */
                    double *xpy_j = gdft_take((size_t)dim * sizeof(double));
                    double *xpy_i = gdft_take((size_t)dim * sizeof(double));
                    for (int64_t e = 0; e < dim; e++) {
                        xpy_j[e] = xj[e] + yj[e];
                        xpy_i[e] = xi[e] + yi[e];
                    }
                    double *lx_j = gdft_take((size_t)(n * o) * sizeof(double));
                    bl->dgemm(101, 111, 112, n, o, v, 1.0, c_v, v, xpy_j, v, 0.0, lx_j, o);
                    bl->dgemm(101, 111, 112, n, n, o, 1.0, lx_j, o, c_o, o, 0.0, t_sym_j, n);
                    for (int64_t mu = 0; mu < n; mu++)
                        for (int64_t nu = mu; nu < n; nu++) {
                            const double s = t_sym_j[mu * n + nu] + t_sym_j[nu * n + mu];
                            t_sym_j[mu * n + nu] = t_sym_j[nu * n + mu] = s;
                        }
                    /* Unperturbed 2e response G[T_sym^J] = 2 J[T_sym^J] - c_x K[T_sym^J]. */
                    if (w.dfb) {
                        coulomb(&op, 1, t_sym_j, NULL, g_tj);
                        for (int64_t e = 0; e < nn; e++)
                            g_tj[e] *= 2.0;
                        if (op.hyb != 0.0)
                            add_ex(&op, lx_j, c_o, -op.hyb, 1.0, ex_w, g_tj);
                    }
                    /* Precompute MO-overlap coupling matrices M_vv, M_oo and contract S^R once in O(nn). */
                    double *m_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double));
                    double *m_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
                    if (m_vv && m_oo) {
                        bl->dgemm(101, 112, 111, v, v, o, 1.0, xi, v, xj, v, 0.0, m_vv, v);
                        bl->dgemm(101, 112, 111, v, v, o, -1.0, yi, v, yj, v, 1.0, m_vv, v);
                        bl->dgemm(101, 111, 112, o, o, v, 1.0, xj, v, xi, v, 0.0, m_oo, o);
                        bl->dgemm(101, 111, 112, o, o, v, -1.0, yj, v, yi, v, 1.0, m_oo, o);
                        bl->dgemm(101, 111, 111, n, v, v, 1.0, c_v, v, m_vv, v, 0.0, tmp, v);
                        bl->dgemm(101, 111, 112, n, n, v, 1.0, tmp, v, c_v, v, 0.0, m_ao, n);
                        bl->dgemm(101, 111, 111, n, o, o, 1.0, c_o, o, m_oo, o, 0.0, tmp, o);
                        bl->dgemm(101, 111, 112, n, n, o, -1.0, tmp, o, c_o, o, 1.0, m_ao, n);
                        td_contract_sright(&m, ip3, m_ao, sr_nx);
                    }
                    /* For each coordinate x, evaluate <X^I | A^{(x)} | X^J> / de + MO overlap term. */
                    for (int x = 0; x < nx; x++) {
                        const double *ux = nuc.u_mo + (int64_t)x * nmo * nmo;
                        const double *ed = nuc.eps_d + (int64_t)x * nmo;

                        /* Perturbed C_o^{(x)} = C * U_{:, o}, C_v^{(x)} = C * U_{:, v}. */
                        bl->dgemm(101, 111, 111, n, o, nmo, 1.0, w.C_f, nmo, ux + core, nmo, 0.0, c_ox, o);
                        bl->dgemm(101, 111, 111, n, v, nmo, 1.0, w.C_f, nmo, ux + m.nocc, nmo, 0.0, c_vx, v);

                        /* 1. Orbital energy derivative part of (X^I)^T A^{(x)} X^J. */
                        double h_ij_x = 0.0;
                        for (int64_t i = 0; i < o; i++)
                            for (int64_t a = 0; a < v; a++) {
                                const double d_eps = ed[m.nocc + a] - ed[core + i];
                                h_ij_x += (xi[i * v + a] * xj[i * v + a] + yi[i * v + a] * yj[i * v + a]) * d_eps;
                            }

                        /* 2. Perturbed transition density response: C^{(x)} terms in (X^I)^T G[T^J]^{(x)}. */
                        bl->dgemm(101, 111, 112, n, o, v, 1.0, c_vx, v, xpy_j, v, 0.0, tmp, o);
                        bl->dgemm(101, 111, 112, n, n, o, 1.0, tmp, o, c_o, o, 0.0, dt_j, n);
                        bl->dgemm(101, 111, 112, n, n, o, 1.0, lx_j, o, c_ox, o, 1.0, dt_j, n);
                        for (int64_t mu = 0; mu < n; mu++)
                            for (int64_t nu = mu; nu < n; nu++) {
                                const double s = dt_j[mu * n + nu] + dt_j[nu * n + mu];
                                dt_j[mu * n + nu] = dt_j[nu * n + mu] = s;
                            }
                        if (w.dfb) {
                            memset(g_dtj, 0, (size_t)nn * sizeof(double));
                            coulomb(&op, 1, dt_j, NULL, g_dtj);
                            for (int64_t e = 0; e < nn; e++)
                                g_dtj[e] *= 2.0;
                            if (op.hyb != 0.0) {
                                add_ex(&op, tmp, c_o, -op.hyb, 1.0, ex_w, g_dtj);
                                add_ex(&op, lx_j, c_ox, -op.hyb, 1.0, ex_w, g_dtj);
                            }
                            /* Contract (X^I + Y^I) with C_o^T G[dT^J] C_v + C_ox^T G[T^J] C_v + C_o^T G[T^J] C_vx. */
                            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_dtj, n, c_v, v, 0.0, tmp, v);
                            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_o, o, tmp, v, 0.0, t_mo, v);
                            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_tj, n, c_v, v, 0.0, tmp, v);
                            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_ox, o, tmp, v, 1.0, t_mo, v);
                            bl->dgemm(101, 111, 111, n, v, n, 1.0, g_tj, n, c_vx, v, 0.0, tmp, v);
                            bl->dgemm(101, 112, 111, o, v, n, 1.0, c_o, o, tmp, v, 1.0, t_mo, v);
                            for (int64_t e = 0; e < dim; e++)
                                h_ij_x += 0.5 * xpy_i[e] * t_mo[e];
                        }

                        /* 3. Exact MO-derivative overlap coupling via precomputed M_vv, M_oo, and S^R contraction. */
                        double ov_term = sr_nx[x];
                        if (m_vv && m_oo) {
                            for (int64_t a = 0; a < v; a++)
                                for (int64_t b = 0; b < v; b++)
                                    ov_term += m_vv[a * v + b] * ux[(m.nocc + a) * nmo + (m.nocc + b)];
                            for (int64_t j = 0; j < o; j++)
                                for (int64_t i = 0; i < o; i++)
                                    ov_term -= m_oo[j * o + i] * ux[(core + j) * nmo + (core + i)];
                        }
                        nac_vec[x] = h_ij_x / de + ov_term;
                    }
                }
            }
        }
    }

    gdft_cphf_nuc_free(&nuc);
    gdft_arena_free(amark);
    if (op_ready)
        td_op_free(&op);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status ? -1 : 0;
}
