/* Analytic gradient of one excitation energy (Furche-Ahlrichs): relaxed difference density from a single Z-vector
 * solve, energy-weighted density, and their contraction with the integral and fixed-grid XC derivatives. */
#include "td.h"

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
    const double *from[4];
    double *to[4];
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
    if (gdft_df_tk(op->job->bl, op->w->dfb, op->w->df.nfit, n, left, op->o, right, 1, 1, work, op->nthreads))
        return -1;
    for (int64_t e = 0; e < n * n; e++)
        op->tmp[e] = (double)work[e];
    gdft_symz(n, op->tmp, scale, mirror, 1, out, op->nthreads);
    return 0;
}

/* third-derivative potential of the transition density, g_xc[T, T] / 4, as fields (5, np) */
static int third_fields(td_op *op, const double *f_sym, double sign, double *pot) {
    const int64_t np = op->np, nc = op->nc;
    double *buf = malloc((size_t)(24 * np) * sizeof(double));
    if (!buf)
        return -1;
    double *rho = buf, *ground = rho + 2 * np, *in_rho = ground + 6 * np, *in_grad = in_rho + 2 * np;
    double *vpot = in_grad + 6 * np, *vec = vpot + 2 * np;
    for (int s = 0; s < 2; s++) {
        const double sg = s ? sign : 1.0;
        for (int64_t p = 0; p < np; p++)
            in_rho[s * np + p] = sg * f_sym[p];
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
        }
#pragma omp parallel for num_threads(op->nthreads) schedule(static) if (op->nthreads > 1 && np >= 4096)
        for (int64_t e = 0; e < 6 * np; e++) {
            ground[e] = op->ground[e] + h * in_grad[e];
        }
        status = td_kern_make(&op->job->func->fxc, np, rho, ground, op->nthreads, &kern);
        if (status)
            break;
        /* average of the two spin outputs, central difference, and the factor of one half twice over */
        const double wt = (double)dir * 0.5 / (2.0 * XC3_STEP) * 0.25;
        if (nc > 1) {
            gdft_xc_rvec(kern.h0, kern.rr, kern.rs, kern.ss, ground, 2, 1, np, 1.0, in_rho, in_grad, op->nthreads,
                vpot, vec);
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
    free(buf);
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
static const double *dense_root(const td_op *op, double **owned) {
    const gdft_metfac *mf = &op->w->df.mf;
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
static int two_elec_grad(td_op *op, const zbuf *b, const double *x, const double *y, int triplet, int paired,
    double *grad) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const gdft_dfit *d = &op->w->df;
    const gdft_cint *ci = op->job->ci;
    const int64_t n = op->n, nn = n * n, naux = d->mf.naux, norb = m->nbas, nax = d->nsh - norb;
    const int nthreads = op->nthreads;
    double *wts = gdft_big_alloc((size_t)(naux * nn) * sizeof(double));
    double *met = calloc((size_t)(naux * naux), sizeof(double));
    double *metric = malloc((size_t)(naux * naux) * sizeof(double));
    double *dens = malloc((size_t)nn * sizeof(double)), *schw = malloc((size_t)(norb * norb) * sizeof(double));
    double *orb = calloc((size_t)(3 * norb), sizeof(double)), *aux = calloc((size_t)(3 * nax), sizeof(double));
    double *coeff = calloc((size_t)(3 * naux), sizeof(double)), *owned = NULL;
    double *deriv = calloc((size_t)(3 * naux * naux), sizeof(double)), *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int status = !wts || !met || !metric || !dens || !schw || !orb || !aux || !coeff || !deriv || !rows;
    if (!status) {
        for (int64_t e = 0; e < nn; e++)
            dens[e] = op->w->D_f[e];
        for (int64_t p = 0; p < 3 * naux; p++)
            coeff[p] = (double)b->coeff[p];
        memset(wts, 0, (size_t)(naux * nn) * sizeof(double));
        gdft_exg_jwts(naux, n, nthreads, coeff, coeff + naux, triplet ? NULL : coeff + 2 * naux, dens, b->diff,
            triplet ? NULL : b->sym, wts, met);
        if (op->hyb != 0.0) {
            const double *root = dense_root(op, &owned);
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
        gdft_int_mat(ci->iperi2c, 0, w2, deriv, d->offs, aux_sh, aux_sh, 0, 3, naux, naux, m->atm, m->natm, d->bas,
            d->nsh, d->env, nthreads);
        gdft_metric_grad(deriv, metric, naux, rows, nthreads);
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
    free(met), free(metric), free(dens), free(schw), free(orb), free(aux), free(coeff), free(deriv), free(rows);
    return status ? -1 : 0;
}

/* fixed-grid XC derivative: the relaxed density in the ground potential, the ground density in the response and third
 * derivative potentials, and the transition density in its response potential */
static int xc_grad_part(td_op *op, const zbuf *b, int triplet, double *grad) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const int64_t n = op->n, nn = n * n, np = op->np;
    double *dens = malloc((size_t)(3 * nn) * sizeof(double)), *fields = calloc((size_t)(15 * np), sizeof(double));
    double *dfield = malloc((size_t)(10 * np) * sizeof(double)), *rows = malloc((size_t)(3 * n) * sizeof(double));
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
        status = gdft_xc_gfld(&m->xc_basis, &op->grid->xc_grid, op->job->bl, 3, op->job->func->level, dens, fields,
            op->nthreads, rows);
        for (int64_t mu = 0; mu < n && !status; mu++) {
            const int64_t a = m->sh_atm[m->ao_sh[mu]];
            for (int x = 0; x < 3; x++)
                grad[3 * a + x] -= 2.0 * rows[3 * mu + x];
        }
        /* Becke weight derivative of excitation XC energy: sum_i (dw_i / dR_A) * (v_xc . delta + 0.5 * f_sym . K . f_sym) */
        if (!status && m->natm > 1 && np > 0) {
            const int64_t nn_atm = (int64_t)m->natm * (int64_t)m->natm;
            const int64_t *own = op->grid->blks + op->grid->nblk + 1;
            const double *rad_wts = op->grid->wts + np, *inv_dist = op->grid->wts + 2 * np, *adj = inv_dist + nn_atm;
            double *eps_td = calloc((size_t)np, sizeof(double));
            double *wgrad = calloc((size_t)(3 * m->natm), sizeof(double));
            if (!eps_td || !wgrad) {
                status = -1;
            } else {
                const int64_t ncomp = op->nc;
                for (int64_t c = 0; c < ncomp; c++) {
                    const double *gc = ground + c * np, *dc = delta + c * np;
                    const double *tc = trans + c * np, *sc = b->f_sym + c * np;
                    for (int64_t p = 0; p < np; p++)
                        eps_td[p] += gc[p] * dc[p] + tc[p] * sc[p];
                }
                gdft_becke_grad(op->grid->pts, own, rad_wts, np, m->xyz_f, m->natm, inv_dist, adj, 3, eps_td, wgrad, op->nthreads);
                for (int e = 0; e < 3 * m->natm; e++)
                    grad[e] += (double)wgrad[e];
            }
            free(eps_td), free(wgrad);
        }
    }
    free(dens), free(fields), free(dfield), free(rows);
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
    double *store = calloc((size_t)(2 * o * o + n * o + 2 * nn), sizeof(double));
    double *fields = dft ? malloc((size_t)(10 * np) * sizeof(double)) : NULL;
    double *coeff = malloc((size_t)naux * sizeof(double));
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
    free(store), free(fields), free(coeff);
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
    double *half = malloc((size_t)nn * sizeof(double));
    double *work = malloc((size_t)nn * sizeof(double));
    double *fields = dft ? malloc((size_t)(25 * np) * sizeof(double)) : NULL;
    double *vxc = malloc((size_t)(3 * nn) * sizeof(double));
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
            return free(half), free(work), free(fields), free(vxc), -1;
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
    if (!status && cx != 0.0) {
        /* K(unrel) from its occupied and virtual factors */
        double *occ_oo = half;
        gemm(op, 0, 0, n, o, o, 1.0, op->occ, b->p_oo, 0.0, occ_oo);
        status = add_ex(op, op->occ, occ_oo, -cx, 0.0, work, b->v_unrel) || add_ex(op, b->lx, b->lx, -cx, 0.0, work, b->v_unrel) || add_ex(op, b->ly, b->ly, -cx, 0.0, work, b->v_unrel) || add_ex(op, op->occ, b->wide_x, -cx, 1.0, work, b->v_sym) || add_ex(op, op->occ, b->wide_y, -cx, -1.0, work, b->v_asym);
    }
    if (!status && dft) {
        double *both = malloc((size_t)(2 * nn) * sizeof(double));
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
        free(both);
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
        double *coeff_resp = malloc((size_t)naux * sizeof(double));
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
        free(coeff_resp);
    }
    if (!status && cx != 0.0) {
        gemm(op, 0, 1, n, o, v, 1.0, op->virt, b->z, 0.0, b->lz);
        status = add_ex(op, op->occ, b->lz, -cx, 1.0, work, b->v_resp);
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
    free(half), free(work), free(fields), free(vxc);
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
    double *store = calloc((size_t)total, sizeof(double));
    zbuf b = { 0 };
    b.coul_in = malloc((size_t)(3 * nn) * sizeof(double));
    b.coul = malloc((size_t)(3 * nn) * sizeof(double));
    b.coeff = malloc((size_t)(3 * naux) * sizeof(double));
    double *part = calloc((size_t)(3 * op->m->natm), sizeof(double));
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
    free(store), free(b.coul_in), free(b.coul), free(b.coeff), free(part);
    return status ? -1 : 0;
}
