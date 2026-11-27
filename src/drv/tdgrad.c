/* Analytic gradient of one excitation energy (Furche-Ahlrichs): relaxed difference density from a single Z-vector
 * solve, energy-weighted density, and their contraction with the integral and fixed-grid XC derivatives. */
#include "td.h"

/* Z-vector relative residual and iteration limit; step of the central difference giving third XC derivatives */
enum { Z_MAXIT = 80 };
static const float Z_RESID = 1e-5f;
static const float XC3_STEP = 5e-3f;
static const double TD_SCREEN = 1e-10;

/* AO matrices and grid fields of one gradient, in the order they are allocated */
typedef struct {
    float *p_oo, *p_vv, *unrel, *sym, *asym;           /* densities */
    float *v_unrel, *v_sym, *v_asym, *v_d3, *v_resp;   /* response potentials */
    float *resp, *diff, *weighted, *fock;
    float *half_o, *half_v, *rhs, *z, *r, *p, *ap, *lx, *ly, *lz, *wide_x, *wide_y;
    float *f_unrel, *f_sym, *f_resp, *pot_third; /* (5, np) grid fields; potentials of the third derivative */
    double *coul_in, *coul, *coeff;
} zbuf;

static float *take(float **cur, int64_t cnt) {
    float *out = *cur;
    *cur += cnt;
    return out;
}

/* potential fields (5, np) of density fields (5, np) through a kernel map */
static void map_fields(const td_op *op, const float *map, const float *restrict in, float *restrict out) {
    const int64_t np = op->np, nc = op->nc;
    memset(out, 0, (size_t)(5 * np) * sizeof(float));
    for (int64_t a = 0; a < nc; a++)
        for (int64_t b = 0; b < nc; b++) {
            const float *restrict x = in + b * np;
            float *restrict y = out + a * np;
            const int64_t stride = nc * nc, at = a * nc + b;
#pragma omp simd
            for (int64_t p = 0; p < np; p++) y[p] += map[p * stride + at] * x[p];
        }
}

/* out = a op(b)' for row-major float matrices */
static void gemm(const td_op *op, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float *a,
                 const float *b, float beta, float *c) {
    op->job->bl->sgemm(101, ta ? 112 : 111, tb ? 112 : 111, m, n, k, alpha, a, ta ? m : k, b, tb ? k : n, beta, c, n);
}

/* m (n, n) = half + half^T or half - half^T of half = occ amp virt^T; left receives virt amp^T (n, o) */
static void transition_dens(const td_op *op, const float *amp, float sign, float *left, float *half, float *m) {
    const int64_t n = op->n, o = op->o, v = op->v;
    gemm(op, 0, 1, n, o, v, 1.0f, op->virt, amp, 0.0f, left);
    gemm(op, 0, 1, n, n, o, 1.0f, op->occ, left, 0.0f, half);
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) m[i * n + j] = half[i * n + j] + sign * half[j * n + i];
}

/* out += cx-scaled K(left right^T), plus its transpose times mirror (0 for none) */
static int add_exchange(const td_op *op, const float *left, const float *right, float scale, float mirror,
                        double *work, float *out) {
    const int64_t n = op->n;
    if (gdft_df_tk(op->job->bl, op->w->dfb, op->w->df.nfit, n, left, op->o, right, 1, 1, work, op->nthreads)) return -1;
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++) out[i * n + j] += scale * (float)(work[i * n + j] + mirror * work[j * n + i]);
    return 0;
}

/* third-derivative potential of the transition density, g_xc[T, T] / 4, as fields (5, np) */
static int third_fields(td_op *op, const float *f_sym, float sign, float *pot) {
    const int64_t np = op->np, nc = op->nc;
    float *buf = malloc((size_t)(24 * np) * sizeof(float));
    if (!buf) return -1;
    float *rho = buf, *ground = rho + 2 * np, *in_rho = ground + 6 * np, *in_grad = in_rho + 2 * np;
    float *vpot = in_grad + 6 * np, *vec = vpot + 2 * np;
    for (int s = 0; s < 2; s++) {
        const float sg = s ? sign : 1.0f;
        for (int64_t p = 0; p < np; p++) in_rho[s * np + p] = sg * f_sym[p];
        for (int x = 0; x < 3; x++)
            for (int64_t p = 0; p < np; p++) in_grad[(s * 3 + x) * np + p] = nc > 1 ? sg * f_sym[(1 + x) * np + p] : 0.0f;
    }
    memset(pot, 0, (size_t)(5 * np) * sizeof(float));
    td_kern kern = {0};
    int status = 0;
    for (int dir = -1; dir <= 1 && !status; dir += 2) {
        const float h = (float)dir * XC3_STEP;
        for (int64_t e = 0; e < 2 * np; e++) {
            const float moved = op->rho[e] + h * in_rho[e];
            rho[e] = moved > 0.0f ? moved : 0.0f;
        }
        for (int64_t e = 0; e < 6 * np; e++) ground[e] = op->ground[e] + h * in_grad[e];
        status = td_kern_make(&op->job->func->fxc, np, rho, ground, &kern);
        if (status) break;
        /* average of the two spin outputs, central difference, and the factor of one half twice over */
        const float wt = (float)dir * 0.5f / (2.0f * XC3_STEP) * 0.25f;
        if (nc > 1) {
            gdft_xc_rvec(kern.h0, kern.rr, kern.rs, kern.ss, ground, 2, 1, np, 1.0f, in_rho, in_grad, op->nthreads,
                         vpot, vec);
            for (int64_t p = 0; p < np; p++) pot[p] += wt * (vpot[p] + vpot[np + p]);
            for (int x = 0; x < 3; x++)
                for (int64_t p = 0; p < np; p++) pot[(1 + x) * np + p] += wt * (vec[x * np + p] + vec[(3 + x) * np + p]);
        } else {
            /* rr rows are aa, ab, bb */
            for (int64_t p = 0; p < np; p++)
                pot[p] += wt * ((kern.rr[p] + kern.rr[np + p]) * in_rho[p] +
                                (kern.rr[np + p] + kern.rr[2 * np + p]) * in_rho[np + p]);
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

static void add_scaled(float *out, float scale, const double *in, int64_t cnt) {
    for (int64_t e = 0; e < cnt; e++) out[e] += scale * (float)in[e];
}

/* (A + B) z = rhs by conjugate gradients preconditioned with the orbital gaps */
static int solve_z(td_op *op, zbuf *b) {
    GDFT_SPAN_FN("excited");
    const int64_t dim = op->o * op->v;
    float *z = b->z, *r = b->r, *p = b->p, *ap = b->ap;
    double goal = 0.0, rz = 0.0;
    for (int64_t k = 0; k < dim; k++) {
        z[k] = 0.0f, r[k] = b->rhs[k];
        p[k] = r[k] / op->gaps[k];
        goal += (double)r[k] * r[k];
        rz += (double)r[k] * p[k];
    }
    goal *= (double)Z_RESID * Z_RESID;
    double norm = goal / ((double)Z_RESID * Z_RESID);
    for (int it = 0; it < Z_MAXIT && norm > goal; it++) {
        if (td_apply(op, 1, p, 0, 1, ap, NULL)) return -1;
        double pap = 0.0;
        for (int64_t k = 0; k < dim; k++) pap += (double)p[k] * ap[k];
        if (!(pap > 0.0)) return -1;
        const float step = (float)(rz / pap);
        double next = 0.0;
        norm = 0.0;
        for (int64_t k = 0; k < dim; k++) {
            z[k] += step * p[k];
            r[k] -= step * ap[k];
            norm += (double)r[k] * r[k];
            next += (double)r[k] * r[k] / op->gaps[k];
        }
        const float beta = (float)(next / rz);
        rz = next;
        for (int64_t k = 0; k < dim; k++) p[k] = r[k] / op->gaps[k] + beta * p[k];
    }
    return norm > goal;
}

/* AO Fock matrix of the canonical orbitals, S C eps C^T S */
static int ao_fock(const td_op *op, float *fock) {
    const gdft_mol *m = op->m;
    const int64_t n = op->n, nmo = op->w->nmo;
    const int64_t shs[2] = {0, m->nbas};
    double *wide = calloc((size_t)(n * n), sizeof(double));
    float *ovlp = malloc((size_t)(n * n) * sizeof(float)), *sc = malloc((size_t)(2 * n * nmo) * sizeof(float));
    if (!wide || !ovlp || !sc) return free(wide), free(ovlp), free(sc), -1;
    gdft_int_mat(op->job->ci->ovlp, 0, gdft_query_work(op->job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env),
                 wide, m->ao_offs, shs, shs, 0, 1, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, op->nthreads);
    for (int64_t e = 0; e < n * n; e++) ovlp[e] = (float)wide[e];
    gemm(op, 0, 0, n, nmo, n, 1.0f, ovlp, op->w->C_f, 0.0f, sc);
    for (int64_t i = 0; i < n; i++)
        for (int64_t k = 0; k < nmo; k++) sc[n * nmo + i * nmo + k] = sc[i * nmo + k] * (float)op->w->eps[k];
    gemm(op, 0, 1, n, n, nmo, 1.0f, sc + n * nmo, sc, 0.0f, fock);
    free(wide), free(ovlp), free(sc);
    return 0;
}

/* One fitted exchange term coef * sum_P <A^T C^P Bm, C^T C^P Dm> of the energy: adds its three-index weights (naux,
 * n, n) and metric weights (naux, naux). A and C are (n, k), Bm and Dm (n, l); a null Bm is the unit matrix. */
static int exchange_weights(const td_op *op, float coef, const float *a, const float *bm, const float *c,
                            const float *dm, int64_t l, float *wts, double *metric) {
    GDFT_SPAN_FN("excited");
    const gdft_blas *bl = op->job->bl;
    const gdft_metfac *mf = &op->w->df.mf;
    const int64_t n = op->n, k = op->o, nfit = op->w->df.nfit, naux = mf->naux, kl = k * l;
    const float *facs = op->w->dfb;
    float *x = gdft_big_alloc((size_t)(nfit * kl) * sizeof(float));
    float *y = gdft_big_alloc((size_t)(nfit * kl) * sizeof(float));
    float *gh = mf->low ? NULL : gdft_big_alloc((size_t)(2 * naux * kl) * sizeof(float));
    float *tmp = malloc((size_t)(2 * n * (k > l ? k : l) + 2 * n * n) * sizeof(float));
    float *met = malloc((size_t)(naux * naux) * sizeof(float));
    int status = !x || !y || (!mf->low && !gh) || !tmp || !met;
    if (!status) {
        for (int side = 0; side < 2; side++) {
            const float *left = side ? c : a, *right = side ? dm : bm;
            float *out = side ? y : x;
            for (int64_t q = 0; q < nfit; q++) {
                gemm(op, 1, 0, k, n, n, 1.0f, left, facs + q * n * n, 0.0f, tmp);
                if (right)
                    gemm(op, 0, 0, k, l, n, 1.0f, tmp, right, 0.0f, out + q * kl);
                else
                    memcpy(out + q * kl, tmp, (size_t)kl * sizeof(float));
            }
        }
        float *g = x, *h = y;
        if (mf->low) {
            gdft_metfac_rx(bl, mf, kl, x, op->nthreads);
            gdft_metfac_rx(bl, mf, kl, y, op->nthreads);
        } else {
            g = gh, h = gh + naux * kl;
            gemm(op, 0, 0, naux, kl, nfit, 1.0f, mf->rm12, x, 0.0f, g);
            gemm(op, 0, 0, naux, kl, nfit, 1.0f, mf->rm12, y, 0.0f, h);
        }
        gemm(op, 0, 1, naux, naux, kl, 1.0f, g, h, 0.0f, met);
        for (int64_t p = 0; p < naux; p++)
            for (int64_t q = 0; q < naux; q++) metric[p * naux + q] += (double)(coef * (met[p * naux + q] + met[q * naux + p]));
        float *half = tmp, *full = tmp + n * (k > l ? k : l);
        for (int64_t p = 0; p < naux; p++) {
            /* a H bm^T + c G dm^T */
            for (int side = 0; side < 2; side++) {
                const float *outer = side ? c : a, *inner = side ? dm : bm;
                const float *mid = (side ? g : h) + p * kl;
                gemm(op, 0, 0, n, l, k, 1.0f, outer, mid, 0.0f, half);
                if (inner)
                    gemm(op, 0, 1, n, n, l, 1.0f, half, inner, 0.0f, full);
                else
                    memcpy(full, half, (size_t)(n * n) * sizeof(float));
                float *restrict w = wts + p * n * n;
                for (int64_t e = 0; e < n * n; e++) w[e] += coef * full[e];
            }
        }
    }
    gdft_big_free(x), gdft_big_free(y), gdft_big_free(gh);
    free(tmp), free(met);
    return status ? -1 : 0;
}

/* two-electron part: fitted Coulomb and exchange derivatives of the excitation densities, added into grad */
static int two_electron_grad(td_op *op, const zbuf *b, int triplet, int paired, float *grad) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const gdft_dfit *d = &op->w->df;
    const gdft_cint *ci = op->job->ci;
    const int64_t n = op->n, o = op->o, nn = n * n, naux = d->mf.naux, norb = m->nbas, nax = d->nsh - norb;
    const int nthreads = op->nthreads;
    float *wts = gdft_big_alloc((size_t)(naux * nn) * sizeof(float));
    double *metric = calloc((size_t)(naux * naux), sizeof(double));
    float *dens = malloc((size_t)nn * sizeof(float)), *schw = malloc((size_t)(norb * norb) * sizeof(float));
    float *orb = calloc((size_t)(3 * norb), sizeof(float)), *aux = calloc((size_t)(3 * nax), sizeof(float));
    float *coeff = calloc((size_t)naux, sizeof(float));
    double *deriv = calloc((size_t)(3 * naux * naux), sizeof(double)), *rows = malloc((size_t)(3 * naux) * sizeof(double));
    int status = !wts || !metric || !dens || !schw || !orb || !aux || !coeff || !deriv || !rows;
    if (!status) {
        /* coefficients of D0, of the relaxed difference density and of the transition density */
        const double *c_g = b->coeff, *c_d = b->coeff + naux, *c_t = triplet ? NULL : b->coeff + 2 * naux;
        for (int64_t e = 0; e < nn; e++) dens[e] = op->w->D_f[e];
        for (int64_t p = 0; p < naux; p++) {
            float *restrict w = wts + p * nn;
            const float g = (float)c_g[p], dd = (float)c_d[p], t = c_t ? (float)c_t[p] : 0.0f;
#pragma omp simd
            for (int64_t e = 0; e < nn; e++) w[e] = g * b->diff[e] + dd * dens[e] + t * b->sym[e];
            for (int64_t q = 0; q < naux; q++)
                metric[p * naux + q] = c_g[p] * c_d[q] + c_d[p] * c_g[q] + (c_t ? c_t[p] * c_t[q] : 0.0);
        }
        const float cx = op->hyb;
        if (cx != 0.0f) {
            status = exchange_weights(op, -cx, op->occ, NULL, op->occ, b->diff, n, wts, metric) ||
                     exchange_weights(op, -cx, op->occ, op->occ, b->lx, b->lx, o, wts, metric);
            if (!status && paired)
                status = exchange_weights(op, -cx, op->occ, op->occ, b->ly, b->ly, o, wts, metric) ||
                         exchange_weights(op, -2.0f * cx, op->occ, b->ly, b->lx, op->occ, o, wts, metric);
        }
    }
    if (!status) {
        /* the integral derivative takes weights symmetric in the orbital pair */
        for (int64_t p = 0; p < naux; p++)
            for (int64_t i = 0; i < n; i++)
                for (int64_t j = 0; j < i; j++) {
                    const float avg = 0.5f * (wts[(p * n + i) * n + j] + wts[(p * n + j) * n + i]);
                    wts[(p * n + i) * n + j] = wts[(p * n + j) * n + i] = avg;
                }
        for (int64_t e = 0; e < norb * norb; e++) schw[e] = (float)op->w->schwarz[e];
        const int64_t ao_sh[2] = {0, norb}, aux_sh[2] = {norb, d->nsh};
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
                    grad[3 * a + k] -= 2.0f * orb[3 * s + k];
                    continue;
                }
                double tot = -(double)aux[3 * (s - norb) + k];
                for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++) tot += rows[3 * p + k];
                grad[3 * a + k] += (float)tot;
            }
        }
    }
    gdft_big_free(wts);
    free(metric), free(dens), free(schw), free(orb), free(aux), free(coeff), free(deriv), free(rows);
    return status ? -1 : 0;
}

/* one-electron and nuclear-attraction derivatives of the relaxed and energy-weighted densities */
static int one_electron_grad(const td_op *op, const zbuf *b, float *grad) {
    const gdft_mol *m = op->m;
    const gdft_cint *ci = op->job->ci;
    const int64_t n = op->n, nn = n * n;
    const int64_t shs[2] = {0, m->nbas}, fns[3] = {ci->ipovlp, ci->ipkin, ci->ipnuc};
    double *wide = malloc((size_t)(3 * nn) * sizeof(double));
    float *core = calloc((size_t)(6 * nn), sizeof(float)), *part = calloc((size_t)(3 * m->natm), sizeof(float));
    int64_t *atom = malloc((size_t)n * sizeof(int64_t));
    int status = !wide || !core || !part || !atom;
    if (!status) {
        float *ovlp = core + 3 * nn;
        for (int t = 0; t < 3; t++) {
            memset(wide, 0, (size_t)(3 * nn) * sizeof(double));
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, m->bas, m->nbas, m->env), wide,
                         m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, op->nthreads);
            float *out = t ? core : ovlp;
            for (int64_t e = 0; e < 3 * nn; e++) out[e] += (float)wide[e];
        }
        for (int64_t mu = 0; mu < n; mu++) atom[mu] = m->sh_atm[m->ao_sh[mu]];
        status = gdft_exg_1e(n, m->natm, op->nthreads, core, ovlp, b->diff, b->weighted, atom, part);
        for (int e = 0; e < 3 * m->natm; e++) grad[e] += part[e];
        gdft_nuc_grad(ci->iprinv, 0, gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, m->env), part,
                      m->ao_offs, b->diff, shs, n, m->env_len, m->atm, m->natm, m->bas, m->nbas, m->env, op->nthreads);
        for (int e = 0; e < 3 * m->natm; e++) grad[e] += part[e];
    }
    free(wide), free(core), free(part), free(atom);
    return status ? -1 : 0;
}

/* fixed-grid XC derivative: the relaxed density in the ground potential, the ground density in the response and third
 * derivative potentials, and the transition density in its response potential */
static int xc_grad_part(td_op *op, const zbuf *b, int triplet, float *grad) {
    GDFT_SPAN_FN("excited");
    const gdft_mol *m = op->m;
    const int64_t n = op->n, nn = n * n, np = op->np;
    float *dens = malloc((size_t)(3 * nn) * sizeof(float)), *fields = calloc((size_t)(15 * np), sizeof(float));
    float *dfield = malloc((size_t)(10 * np) * sizeof(float)), *rows = malloc((size_t)(3 * n) * sizeof(float));
    int status = !dens || !fields || !dfield || !rows;
    if (!status) {
        float *delta = dfield, *pot = dfield + 5 * np;
        for (int64_t e = 0; e < 5 * np; e++) delta[e] = b->f_unrel[e] + b->f_resp[e];
        /* ground potential: v_rho and (2 v_aa + v_ab) of the alpha gradient */
        float *ground = fields, *relax = fields + 5 * np, *trans = fields + 10 * np;
        for (int64_t p = 0; p < np; p++) ground[p] = op->kern.v0[p];
        for (int x = 0; x < 3 && op->nc > 1; x++)
            for (int64_t p = 0; p < np; p++)
                ground[(1 + x) * np + p] = (2.0f * op->kern.h0[p] + op->kern.h0[np + p]) * op->ground[x * np + p];
        map_fields(op, op->map[0], delta, pot);
        for (int64_t e = 0; e < 5 * np; e++) relax[e] = 0.5f * (pot[e] + b->pot_third[e]);
        map_fields(op, op->map[triplet], b->f_sym, pot);
        for (int64_t e = 0; e < 5 * np; e++) trans[e] = 0.5f * pot[e];
        memcpy(dens, b->diff, (size_t)nn * sizeof(float));
        memcpy(dens + nn, op->w->D_f, (size_t)nn * sizeof(float));
        memcpy(dens + 2 * nn, b->sym, (size_t)nn * sizeof(float));
        status = gdft_xc_gfld(&m->xc_basis, &op->grid->xc_grid, op->job->bl, 3, op->job->func->level, dens, fields,
                              op->nthreads, rows);
        for (int64_t mu = 0; mu < n && !status; mu++) {
            const int64_t a = m->sh_atm[m->ao_sh[mu]];
            for (int x = 0; x < 3; x++) grad[3 * a + x] -= 2.0f * rows[3 * mu + x];
        }
    }
    free(dens), free(fields), free(dfield), free(rows);
    return status ? -1 : 0;
}

/* relaxed difference and energy-weighted densities of amplitudes x, y (o, v) */
static int relaxed_densities(td_op *op, zbuf *b, const float *x, const float *y, int triplet) {
    GDFT_SPAN_FN("excited");
    const gdft_blas *bl = op->job->bl;
    const gdft_mol *m = op->m;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, np = op->np, naux = op->w->df.mf.naux;
    const int nthreads = op->nthreads, dft = op->job->func->is_dft, level = op->job->func->level;
    const float cx = op->hyb, coul_scale = triplet ? 0.0f : 2.0f;
    float *half = malloc((size_t)nn * sizeof(float));
    double *work = malloc((size_t)nn * sizeof(double));
    float *fields = dft ? malloc((size_t)(25 * np) * sizeof(float)) : NULL;
    float *vxc = malloc((size_t)(3 * nn) * sizeof(float));
    int status = !half || !work || !vxc || (dft && !fields);
    if (!status) status = gdft_exg_chblk(bl, n, o, v, nthreads, op->occ, op->virt, x, y, b->p_oo, b->p_vv, b->unrel,
                                         b->sym, b->asym);
    if (!status) {
        /* Coulomb potentials of the unrelaxed and transition densities; the coefficients of D0 come along */
        for (int64_t e = 0; e < nn; e++) {
            b->coul_in[e] = op->w->D[e];
            b->coul_in[nn + e] = b->unrel[e];
            b->coul_in[2 * nn + e] = b->sym[e];
        }
        coulomb(op, 3, b->coul_in, b->coeff, b->coul);
        memset(b->v_unrel, 0, (size_t)nn * sizeof(float));
        memset(b->v_sym, 0, (size_t)nn * sizeof(float));
        memset(b->v_asym, 0, (size_t)nn * sizeof(float));
        memset(b->v_d3, 0, (size_t)nn * sizeof(float));
        add_scaled(b->v_unrel, 2.0f, b->coul + nn, nn);
        add_scaled(b->v_sym, coul_scale, b->coul + 2 * nn, nn);
        gemm(op, 0, 1, n, o, v, 1.0f, op->virt, x, 0.0f, b->lx);
        gemm(op, 0, 1, n, o, v, 1.0f, op->virt, y, 0.0f, b->ly);
        for (int64_t e = 0; e < n * o; e++) b->wide_x[e] = b->lx[e] + b->ly[e], b->wide_y[e] = b->lx[e] - b->ly[e];
    }
    if (!status && cx != 0.0f) {
        /* K(unrel) from its occupied and virtual factors */
        float *occ_oo = half;
        gemm(op, 0, 0, n, o, o, 1.0f, op->occ, b->p_oo, 0.0f, occ_oo);
        status = add_exchange(op, op->occ, occ_oo, -cx, 0.0f, work, b->v_unrel) ||
                 add_exchange(op, b->lx, b->lx, -cx, 0.0f, work, b->v_unrel) ||
                 add_exchange(op, b->ly, b->ly, -cx, 0.0f, work, b->v_unrel) ||
                 add_exchange(op, op->occ, b->wide_x, -cx, 1.0f, work, b->v_sym) ||
                 add_exchange(op, op->occ, b->wide_y, -cx, -1.0f, work, b->v_asym);
    }
    if (!status && dft) {
        float *both = malloc((size_t)(2 * nn) * sizeof(float));
        float *dens_fields = fields + 15 * np;
        status = !both;
        if (!status) {
            memcpy(both, b->unrel, (size_t)nn * sizeof(float));
            memcpy(both + nn, b->sym, (size_t)nn * sizeof(float));
            status = gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 2, level, both, nthreads, dens_fields);
        }
        if (!status) {
            memcpy(b->f_unrel, dens_fields, (size_t)(5 * np) * sizeof(float));
            memcpy(b->f_sym, dens_fields + 5 * np, (size_t)(5 * np) * sizeof(float));
            map_fields(op, op->map[0], b->f_unrel, fields);
            map_fields(op, op->map[triplet], b->f_sym, fields + 5 * np);
            status = third_fields(op, b->f_sym, triplet ? -1.0f : 1.0f, b->pot_third);
            memcpy(fields + 10 * np, b->pot_third, (size_t)(5 * np) * sizeof(float));
        }
        if (!status)
            status = gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 3, level, fields, nthreads, vxc);
        if (!status)
            for (int64_t e = 0; e < nn; e++)
                b->v_unrel[e] += vxc[e], b->v_sym[e] += vxc[nn + e], b->v_d3[e] = vxc[2 * nn + e];
        free(both);
    }
    if (!status) status = ao_fock(op, b->fock);
    if (!status)
        status = gdft_exg_zrhs(bl, n, o, v, nthreads, b->fock, op->occ, op->virt, b->p_oo, b->p_vv, x, y, b->v_unrel,
                               b->v_d3, b->v_sym, b->v_asym, b->half_o, b->half_v, b->rhs);
    if (!status) status = solve_z(op, b);
    if (!status) status = gdft_exg_zdm(bl, n, o, v, nthreads, op->occ, op->virt, b->z, b->unrel, b->resp, b->diff);
    if (!status) {
        /* potential of the orbital response; its fit coefficients complete those of the difference density */
        double *coeff_resp = malloc((size_t)naux * sizeof(double));
        status = !coeff_resp;
        if (!status) {
            for (int64_t e = 0; e < nn; e++) b->coul_in[e] = b->resp[e];
            coulomb(op, 1, b->coul_in, coeff_resp, b->coul);
            for (int64_t p = 0; p < naux; p++) b->coeff[naux + p] += coeff_resp[p];
            memset(b->v_resp, 0, (size_t)nn * sizeof(float));
            add_scaled(b->v_resp, 2.0f, b->coul, nn);
        }
        free(coeff_resp);
    }
    if (!status && cx != 0.0f) {
        gemm(op, 0, 1, n, o, v, 1.0f, op->virt, b->z, 0.0f, b->lz);
        status = add_exchange(op, op->occ, b->lz, -cx, 1.0f, work, b->v_resp);
    }
    if (!status && dft) {
        status = gdft_xc_dens(&m->xc_basis, &op->grid->xc_grid, bl, 1, level, b->resp, nthreads, b->f_resp);
        if (!status) {
            map_fields(op, op->map[0], b->f_resp, fields);
            status = gdft_xc_integrate(&m->xc_basis, &op->grid->xc_grid, bl, 1, level, fields, nthreads, vxc);
        }
        if (!status)
            for (int64_t e = 0; e < nn; e++) b->v_resp[e] += vxc[e];
    }
    if (!status) {
        memset(b->weighted, 0, (size_t)nn * sizeof(float));
        status = gdft_exg_w(bl, n, o, v, nthreads, b->fock, op->occ, op->virt, b->z, b->half_o, b->half_v, b->v_resp,
                            b->weighted);
    }
    free(half), free(work), free(fields), free(vxc);
    return status ? -1 : 0;
}

/* gradient (natm, 3) of the excitation energy with amplitudes x, y (o, v), added into grad */
int td_gradient(td_op *op, const float *x, const float *y, int triplet, int paired, double *grad) {
    GDFT_SPAN_FN("excited");
    /* the exact-integral reference backend has no excited gradient */
    if (!op->w->dfb) return -1;
    const int64_t n = op->n, o = op->o, v = op->v, nn = n * n, dim = o * v, np = op->job->func->is_dft ? op->np : 0;
    const int64_t naux = op->w->df.mf.naux;
    const int64_t total = 14 * nn + o * o + v * v + n * o + n * v + 5 * dim + 5 * n * o + 20 * np;
    float *store = calloc((size_t)total, sizeof(float));
    zbuf b = {0};
    b.coul_in = malloc((size_t)(3 * nn) * sizeof(double));
    b.coul = malloc((size_t)(3 * nn) * sizeof(double));
    b.coeff = malloc((size_t)(3 * naux) * sizeof(double));
    float *part = calloc((size_t)(3 * op->m->natm), sizeof(float));
    int status = !store || !b.coul_in || !b.coul || !b.coeff || !part;
    if (!status) {
        float *cur = store;
        float **mats[] = {&b.unrel,  &b.sym,  &b.asym,   &b.v_unrel, &b.v_sym,    &b.v_asym, &b.v_d3,
                          &b.v_resp, &b.resp, &b.diff,   &b.weighted, &b.fock};
        for (size_t i = 0; i < sizeof(mats) / sizeof(mats[0]); i++) *mats[i] = take(&cur, nn);
        b.p_oo = take(&cur, o * o), b.p_vv = take(&cur, v * v);
        b.half_o = take(&cur, n * o), b.half_v = take(&cur, n * v);
        b.rhs = take(&cur, dim), b.z = take(&cur, dim), b.r = take(&cur, dim), b.p = take(&cur, dim);
        b.ap = take(&cur, dim);
        b.lx = take(&cur, n * o), b.ly = take(&cur, n * o), b.lz = take(&cur, n * o);
        b.wide_x = take(&cur, n * o), b.wide_y = take(&cur, n * o);
        b.f_unrel = take(&cur, 5 * np), b.f_sym = take(&cur, 5 * np), b.f_resp = take(&cur, 5 * np);
        b.pot_third = take(&cur, 5 * np);
        status = relaxed_densities(op, &b, x, y, triplet);
    }
    if (!status) status = one_electron_grad(op, &b, part);
    if (!status) status = two_electron_grad(op, &b, triplet, paired, part);
    if (!status && op->job->func->is_dft) status = xc_grad_part(op, &b, triplet, part);
    if (!status)
        for (int e = 0; e < 3 * op->m->natm; e++) grad[e] += (double)part[e];
    free(store), free(b.coul_in), free(b.coul), free(b.coeff), free(part);
    return status ? -1 : 0;
}
