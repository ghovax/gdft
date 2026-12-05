/* Wavefunction stability analysis (Davidson on the orbital Hessian) and Stable=Opt re-optimization. */
#include "../priv.h"
#include "../td/td.h"
#include "gdft_arena.h"

enum { STAB_MAXDAV = 24,
    STAB_MAXOPT = 5 };
static const double STAB_TOL = 1e-4, STAB_FLR = 1e-4, STAB_UNSTAB = -1e-4, STAB_STEP = 0.25;

typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    int ns, triplet;
    int64_t n, nmo, no[2], nv[2], dim;
    double hyb, hyb_lr;
    double *all[2], *occ[2], *map;
    double *sym, *coul, *ex;
    double *left, *right, *xc, *tmp;
    int use_cosx;
    gdft_grid cosx_grid;
    gdft_cosx cosx;
} stab_t;

static void stab_free(stab_t *s) {
    free(s->all[0]);
    free(s->all[1]);
    free(s->occ[0]);
    free(s->occ[1]);
    free(s->map);
    free(s->sym);
    free(s->coul);
    free(s->ex);
    free(s->left);
    free(s->right);
    free(s->xc);
    free(s->tmp);
    if (s->use_cosx) {
        gdft_cosx_free(&s->cosx);
        gdft_grid_free(&s->cosx_grid);
    }
}

static int stab_init(stab_t *s, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    int triplet) {
    memset(s, 0, sizeof(*s));
    s->w = w, s->job = job, s->m = m, s->grid = grid;
    s->n = w->n, s->nmo = w->nmo;
    s->triplet = triplet && m->nspin == 1;
    s->ns = s->triplet ? 2 : m->nspin;
    s->hyb = (double)job->func->hyb_x;
    s->hyb_lr = (double)job->func->hyb_lr;
    const int64_t n = s->n, nmo = s->nmo, nn = n * n;
    for (int sp = 0; sp < s->ns; sp++) {
        const int src = s->triplet ? 0 : sp;
        s->no[sp] = m->nel[src];
        s->nv[sp] = nmo - s->no[sp];
        if (!s->triplet)
            s->dim += s->no[sp] * s->nv[sp];
        s->all[sp] = calloc((size_t)(n * nmo), sizeof(double));
        s->occ[sp] = malloc((size_t)(n * (s->no[sp] > 0 ? s->no[sp] : 1)) * sizeof(double));
        if (!s->all[sp] || !s->occ[sp])
            return stab_free(s), -1;
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t k = 0; k < nmo; k++)
                s->all[sp][mu * nmo + k] = w->C_f[(src * n + mu) * nmo + k];
            for (int64_t k = 0; k < s->no[sp]; k++)
                s->occ[sp][mu * s->no[sp] + k] = s->all[sp][mu * nmo + k];
        }
    }
    if (w->dfb && s->hyb != 0.0 && s->hyb_lr == 0.0 && w->df.pack) {
        double *ovlp = calloc((size_t)nn, sizeof(double));
        if (ovlp) {
            const int64_t sh_rng[2] = { 0, m->nbas };
            const int64_t wk = gdft_query_work(job->ci->ovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env);
            gdft_int_mat(job->ci->ovlp, 0, wk, ovlp, m->ao_offs, sh_rng, sh_rng, 1, 1, n, n,
                m->atm, m->natm, m->bas, m->nbas, m->env, job->nthreads);
            gdft_grid_cosx_init(&s->cosx_grid, m, job->nthreads);
            if (!gdft_cosx_init(&s->cosx, job->bl, job->ci, &m->xc_basis, &s->cosx_grid.xc_grid,
                    m->atm, m->natm, m->bas, m->nbas, m->env, m->ao_offs, w->schwarz, ovlp,
                    job->nthreads, gdft_cosx_pair_tol(job)))
                s->use_cosx = 1;
            else
                gdft_grid_free(&s->cosx_grid);
            free(ovlp);
        }
    }
    if (s->triplet)
        s->dim = s->no[0] * s->nv[0];
    const int64_t max_o = s->no[0] > s->no[1] ? s->no[0] : s->no[1];
    s->sym = malloc((size_t)nn * sizeof(double));
    s->coul = malloc((size_t)nn * sizeof(double));
    s->ex = malloc((size_t)(s->ns * nn) * sizeof(double));
    s->left = malloc((size_t)(s->ns * max_o * n) * sizeof(double));
    s->right = malloc((size_t)(s->ns * max_o * n) * sizeof(double));
    s->xc = malloc((size_t)(s->ns * max_o * n) * sizeof(double));
    s->tmp = malloc((size_t)(2 * nn + n * nmo) * sizeof(double));
    if (!s->sym || !s->coul || !s->ex || !s->left || !s->right || !s->xc || !s->tmp)
        return stab_free(s), -1;
    if (!job->func->is_dft || job->func->level > 1)
        return 0;
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int nc = job->func->level ? 4 : 1;
    /* two spin channels of five density blocks; the triplet pass fills both */
    double *rho = malloc((size_t)(10 * np) * sizeof(double));
    s->map = malloc((size_t)(s->ns * nc * s->ns * nc * np) * sizeof(double));
    td_kern k = { 0 };
    int status = !rho || !s->map;
    if (!status) {
        if (s->triplet) {
            /* spin-polarized density (rho/2, rho/2) for triplet XC kernel */
            double *ds = malloc((size_t)(2 * nn) * sizeof(double));
            if (!ds)
                status = -1;
            else {
                for (int64_t i = 0; i < nn; i++)
                    ds[i] = ds[nn + i] = 0.5 * w->D_f[i];
                status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, 2, job->func->level, ds, job->nthreads,
                    rho);
                if (!status) {
                    double *gbuf = job->func->level ? malloc((size_t)(6 * np) * sizeof(double)) : NULL;
                    if (job->func->level && !gbuf)
                        status = -1;
                    else {
                        for (int sp = 0; sp < 2 && gbuf; sp++)
                            for (int x = 0; x < 3; x++)
                                memcpy(gbuf + (sp * 3 + x) * np, rho + sp * 5 * np + (1 + x) * np,
                                    (size_t)np * sizeof(double));
                        double *rbuf = malloc((size_t)(2 * np) * sizeof(double));
                        if (!rbuf)
                            status = -1;
                        else {
                            memcpy(rbuf, rho, (size_t)np * sizeof(double));
                            memcpy(rbuf + np, rho + 5 * np, (size_t)np * sizeof(double));
                            status = td_kern_make(&job->func->fxc, np, rbuf, gbuf, job->nthreads, &k);
                            if (!status)
                                status = td_kern_map(&k, gbuf, np, nc, 2, 1.0, job->nthreads, s->map);
                            free(rbuf);
                        }
                        free(gbuf);
                    }
                }
                free(ds);
            }
        } else {
            status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, s->ns, job->func->level,
                s->ns == 1 ? w->D_f : w->Ds_f, job->nthreads, rho);
            if (!status) {
                /* td_kern_make always reads both spin channels; a closed shell carries half the density in each */
                double *rbuf = malloc((size_t)(2 * np) * sizeof(double));
                double *gbuf = job->func->level ? malloc((size_t)(6 * np) * sizeof(double)) : NULL;
                if (!rbuf || (job->func->level && !gbuf))
                    status = -1;
                else {
                    for (int sp = 0; sp < 2; sp++) {
                        const int src = s->ns == 1 ? 0 : sp;
                        const double h = s->ns == 1 ? 0.5 : 1.0;
                        for (int64_t p = 0; p < np; p++)
                            rbuf[sp * np + p] = h * rho[src * 5 * np + p];
                        for (int x = 0; x < 3 && gbuf; x++)
                            for (int64_t p = 0; p < np; p++)
                                gbuf[(sp * 3 + x) * np + p] = h * rho[src * 5 * np + (1 + x) * np + p];
                    }
                    status = td_kern_make(&job->func->fxc, np, rbuf, gbuf, job->nthreads, &k);
                    if (!status)
                        status = td_kern_map(&k, gbuf, np, nc, s->ns, 1.0, job->nthreads, s->map);
                }
                free(rbuf), free(gbuf);
            }
        }
    }
    td_kern_free(&k);
    free(rho);
    return status ? -1 : 0;
}

static int stab_hvp(stab_t *s, const double *x, double *hx) {
    const gdft_blas *bl = s->job->bl;
    const gdft_wfn *w = s->w;
    const int64_t n = s->n, nmo = s->nmo, nn = n * n;
    const int ns = s->ns, nth = s->job->nthreads;
    const int64_t max_o = s->no[0] > s->no[1] ? s->no[0] : s->no[1];
    const gdft_mark amark = gdft_arena_mark();
    double *rot = gdft_take_zeros((size_t)(max_o * nmo) * sizeof(double));
    double *half = s->tmp + nn, *dst = s->tmp + 2 * nn;

    memset(s->sym, 0, (size_t)nn * sizeof(double));
    memset(s->coul, 0, (size_t)nn * sizeof(double));
    const double *lefts[2] = { NULL, NULL };
    int64_t off = 0;
    for (int sp = 0; sp < ns; sp++) {
        const int64_t o = s->no[sp], v = s->nv[sp];
        double *ls = s->left + sp * max_o * n;
        lefts[sp] = ls;
        if (!o || !v) {
            off += s->triplet ? 0 : o * v;
            continue;
        }
        const double *xs = x + (s->triplet ? 0 : off);
        const double sign = (s->triplet && sp == 1) ? -1.0 : 1.0;
        memset(rot, 0, (size_t)(o * nmo) * sizeof(double));
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                rot[i * nmo + o + a] = sign * xs[i * v + a];
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, n, nmo, 1.0, rot, nmo, s->all[sp], nmo, 0.0, ls, n);
        for (int64_t r = 0; r < n; r++)
            for (int64_t i = 0; i < o; i++)
                s->right[sp * max_o * n + r * o + i] = ls[i * n + r];
        if (!s->triplet) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, o, 1.0, s->occ[sp], o, ls, n, 0.0, s->tmp, n);
            gdft_symz(n, s->tmp, 1.0, 1.0, 0, half, nth);
            const double both = ns == 1 ? 2.0 : 1.0;
            for (int64_t e = 0; e < nn; e++)
                s->sym[e] += both * (double)half[e];
        }
        if (s->hyb != 0.0 || (s->hyb_lr != 0.0 && w->df_lr.store)) {
            double *exs = s->ex + sp * nn;
            if (s->hyb != 0.0) {
                if (s->use_cosx) {
                    if (s->triplet) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, o, 1.0, s->occ[sp], o, ls, n, 0.0, s->tmp, n);
                        if (gdft_cosx_tk_batch(&s->cosx, bl, s->job->ci, &s->cosx_grid.xc_grid,
                                s->m->atm, s->m->natm, s->m->bas, s->m->nbas, s->m->env, s->m->env_len,
                                s->tmp, 1, 0, nth, exs))
                            return gdft_arena_free(amark), -1;
                        for (int64_t e = 0; e < nn; e++)
                            exs[e] *= (double)s->hyb;
                    } else {
                        if (gdft_cosx_tk_batch(&s->cosx, bl, s->job->ci, &s->cosx_grid.xc_grid,
                                s->m->atm, s->m->natm, s->m->bas, s->m->nbas, s->m->env, s->m->env_len,
                                half, 1, 1, nth, exs))
                            return gdft_arena_free(amark), -1;
                        for (int64_t e = 0; e < nn; e++)
                            exs[e] *= 0.5 * (double)s->hyb;
                    }
                } else {
                    if (gdft_df_tk(bl, w->dfb, w->df.mf.nfit, n, s->occ[sp], o, s->right + sp * max_o * n, 1, 32, exs, nth))
                        return gdft_arena_free(amark), -1;
                    for (int64_t e = 0; e < nn; e++)
                        exs[e] *= (double)s->hyb;
                }
            } else {
                memset(exs, 0, (size_t)nn * sizeof(double));
            }
            if (s->hyb_lr != 0.0 && w->df_lr.store) {
                double *ex_lr = gdft_take((size_t)nn * sizeof(double));
                if (!ex_lr || gdft_df_tk(bl, w->df_lr.store, w->df_lr.mf.nfit, n, s->occ[sp], o, s->right + sp * max_o * n, 1, 32, ex_lr, nth))
                    return gdft_arena_free(amark), -1;
                for (int64_t e = 0; e < nn; e++)
                    exs[e] += (double)s->hyb_lr * ex_lr[e];
            }
        }
        off += o * v;
    }
    if (!s->triplet) {
        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, s->sym, 1, NULL, s->coul, nth);
        if (w->solv && gdft_solv_resp(w->solv, s->m, 1, s->sym, s->coul, 0))
            return gdft_arena_free(amark), -1;
    }
    if (s->job->func->is_dft && s->map) {
        double *xcs[2] = { s->xc, s->xc + max_o * n };
        if (gdft_xc_resp(&s->m->xc_basis, &s->grid->xc_grid, bl, s->job->func->level > 0, ns,
                (const double *const *)s->occ, s->no, 1, lefts, s->map, nth, 1, xcs))
            return gdft_arena_free(amark), -1;
    }

    off = 0;
    const int nloop = s->triplet ? 1 : ns;
    for (int sp = 0; sp < nloop; sp++) {
        const int64_t o = s->no[sp], v = s->nv[sp];
        if (!o || !v)
            continue;
        const double *ex = s->ex + sp * nn, *j = s->coul;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nn > 4096)
        for (int64_t a = 0; a < n; a++) {
            double *restrict dst_row = s->tmp + a * n;
            const double *restrict j_row = j + a * n;
            const double *restrict ex_row = ex + a * n;
#pragma omp simd
            for (int64_t b = 0; b < n; b++) {
                double val = s->triplet ? 0.0 : j_row[b];
                if (s->hyb != 0.0 || (s->hyb_lr != 0.0 && w->df_lr.store))
                    val -= (ex_row[b] + ex[b * n + a]);
                dst_row[b] = (double)val;
            }
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, s->occ[sp], o, s->tmp, n, 0.0, half, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 1.0, half, n, s->all[sp], nmo, 0.0, dst, nmo);
        if (s->job->func->is_dft && s->map)
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 2.0, s->xc + sp * max_o * n, n, s->all[sp], nmo,
                1.0, dst, nmo);
        const double *xs = x + off;
        double *hxs = hx + off;
        const double *es = w->eps + (s->triplet ? 0 : sp * n);
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && o * v > 4096)
        for (int64_t i = 0; i < o; i++) {
            const double ei = (double)es[i];
            const double *restrict xrow = xs + i * v;
            const double *restrict drow = dst + i * nmo + o;
            double *restrict hxrow = hxs + i * v;
#pragma omp simd
            for (int64_t a = 0; a < v; a++)
                hxrow[a] = ((double)es[o + a] - ei) * xrow[a] + drow[a];
        }
        off += o * v;
    }
    gdft_arena_free(amark);
    return 0;
}

static int run_dav(stab_t *s, double *out_eig, double *out_vec) {
    const int64_t dim = s->dim;
    if (dim <= 0)
        return *out_eig = 0.0, 0;
    const int64_t maxk = dim < STAB_MAXDAV ? dim : STAB_MAXDAV;
    double *diag = malloc((size_t)dim * sizeof(double));
    double *basis = malloc((size_t)(maxk * dim) * sizeof(double));
    double *prods = malloc((size_t)(maxk * dim) * sizeof(double));
    double *cand = malloc((size_t)dim * sizeof(double));
    if (!diag || !basis || !prods || !cand)
        return free(diag), free(basis), free(prods), free(cand), -1;

    int64_t off = 0, best = 0;
    double min_d = 1e30;
    const int nloop = s->triplet ? 1 : s->ns;
    for (int sp = 0; sp < nloop; sp++) {
        const int64_t o = s->no[sp], v = s->nv[sp];
        const double *es = s->w->eps + (s->triplet ? 0 : sp * s->n);
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                double d = (double)(es[o + a] - es[i]);
                if (d < STAB_FLR)
                    d = STAB_FLR;
                diag[off] = d;
                if (d < min_d)
                    min_d = d, best = off;
                off++;
            }
    }
    memset(basis, 0, (size_t)dim * sizeof(double));
    basis[best] = 1.0;
    int status = 0, conv = 0;
    double curv = 0.0, cnorm = 0.0;
    for (int64_t k = 1; k <= maxk && !status; k++) {
        status = stab_hvp(s, basis + (k - 1) * dim, prods + (k - 1) * dim);
        if (!status)
            status = gdft_dav_step(s->job->bl, k, dim, basis, prods, diag, STAB_FLR, STAB_TOL, &curv, out_vec, cand,
                &cnorm, &conv);
        if (conv || k == maxk || cnorm <= STAB_TOL)
            break;
        memcpy(basis + k * dim, cand, (size_t)dim * sizeof(double));
    }
    *out_eig = curv;
    free(diag), free(basis), free(prods), free(cand);
    return status;
}

static int check_once(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    double *out_eig, int *out_type, double *out_vec, int64_t *out_dim) {
    stab_t si;
    double eig_i = 0.0;
    if (stab_init(&si, w, job, m, grid, 0))
        return -1;
    double *vec_i = malloc((size_t)(si.dim > 0 ? si.dim : 1) * sizeof(double));
    int status = !vec_i || run_dav(&si, &eig_i, vec_i);
    if (!status && m->nspin == 1) {
        stab_t st;
        double eig_t = 0.0;
        if (stab_init(&st, w, job, m, grid, 1))
            status = -1;
        else {
            double *vec_t = malloc((size_t)(st.dim > 0 ? st.dim : 1) * sizeof(double));
            status = !vec_t || run_dav(&st, &eig_t, vec_t);
            if (!status && eig_t < eig_i && eig_t < STAB_UNSTAB) {
                *out_eig = (double)eig_t, *out_type = 2, *out_dim = st.dim;
                if (out_vec)
                    memcpy(out_vec, vec_t, (size_t)st.dim * sizeof(double));
                free(vec_t), stab_free(&st), free(vec_i), stab_free(&si);
                return 0;
            }
            free(vec_t), stab_free(&st);
        }
    }
    if (!status) {
        *out_eig = (double)eig_i;
        *out_type = eig_i < STAB_UNSTAB ? 1 : 0;
        *out_dim = si.dim;
        if (out_vec && si.dim > 0)
            memcpy(out_vec, vec_i, (size_t)si.dim * sizeof(double));
    }
    free(vec_i), stab_free(&si);
    return status ? -1 : 0;
}

int gdft_stab_run(gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int opt, gdft_res *res,
    double *mark) {
    if (!w->dfb)
        return -1;
    double eig = 0.0;
    int utype = 0;
    int64_t dim = (m->nel[0] * (w->nmo - m->nel[0])) + (m->nspin == 2 ? m->nel[1] * (w->nmo - m->nel[1]) : 0);
    /* RHF -> UHF switches nspin from 1 to 2 and doubles the orbital-rotation dimension */
    const int64_t cap = m->nspin == 1 ? 2 * dim : dim;
    double *vec = calloc((size_t)(cap > 0 ? cap : 1), sizeof(double));
    if (!vec)
        return -1;
    int status = check_once(w, job, m, grid, &eig, &utype, vec, &dim);
    res->stab_eig = eig, res->stab_unstable = utype;
    if (!opt || status || !utype)
        return free(vec), status;

    gdft_job cur_job = *job;
    gdft_mol cur_m = *m;
    gdft_grid cur_grid = { 0 };
    int own_m = 0;
    for (int cyc = 0; !status && utype && cyc < STAB_MAXOPT; cyc++) {
        const int64_t n = w->n, nmo = w->nmo, nn = n * n;
        const int next_ns = (utype == 2 || cur_m.nspin == 2) ? 2 : 1;
        double *warm_buf = calloc((size_t)(next_ns * nn), sizeof(double));
        double *kmat = calloc((size_t)(nmo * nmo), sizeof(double));
        double *rot = malloc((size_t)(nmo * nmo) * sizeof(double));
        double *cnew = malloc((size_t)(n * nmo) * sizeof(double));
        if (!warm_buf || !kmat || !rot || !cnew) {
            free(warm_buf), free(kmat), free(rot), free(cnew);
            status = -1;
            break;
        }
        int64_t off = 0;
        for (int sp = 0; sp < next_ns; sp++) {
            const int src = (utype == 2) ? 0 : sp;
            const int64_t o = cur_m.nel[src], v = nmo - o;
            const double sign = (utype == 2 && sp == 1) ? -STAB_STEP : STAB_STEP;
            memset(kmat, 0, (size_t)(nmo * nmo) * sizeof(double));
            const double *xs = vec + (utype == 2 ? 0 : off);
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const double val = sign * xs[i * v + a];
                    kmat[i * nmo + o + a] = val;
                    kmat[(o + a) * nmo + i] = -val;
                }
            off += o * v;
            status = gdft_skew_exp(cur_job.bl, nmo, kmat, rot);
            if (status)
                break;
            cur_job.bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C_f + src * n * nmo, nmo, rot,
                nmo, 0.0, cnew, nmo);
            const double occ = next_ns == 1 ? 2.0 : 1.0;
            for (int64_t mu = 0; mu < n; mu++)
                for (int64_t nu = 0; nu < n; nu++) {
                    double sum = 0.0;
                    for (int64_t i = 0; i < o; i++)
                        sum += (double)cnew[mu * nmo + i] * (double)cnew[nu * nmo + i];
                    warm_buf[sp * nn + mu * n + nu] = occ * sum;
                }
        }
        free(kmat), free(rot), free(cnew);
        if (status) {
            free(warm_buf);
            break;
        }
        if (utype == 2 && cur_m.nspin == 1) {
            cur_job.unres = 1, cur_job.rohf = 0;
            if (own_m) {
                if (cur_job.func->is_dft)
                    gdft_grid_free(&cur_grid);
                gdft_mol_free(&cur_m);
            }
            if (gdft_mol_init(&cur_m, &cur_job)) {
                free(warm_buf);
                status = -1;
                break;
            }
            if (cur_job.func->is_dft)
                gdft_grid_init_job(&cur_grid, &cur_m, &cur_job, cur_job.func->level > 0 ? 1 : 0, cur_job.nthreads);
            own_m = 1;
        }
        gdft_wfn_free(w, &cur_job);
        gdft_warm warm = { .dens = warm_buf, .size = next_ns * nn };
        status = gdft_scf_run(w, &cur_job, &cur_m, cur_job.func->is_dft ? (own_m ? &cur_grid : grid) : NULL, &warm,
            0, res, mark);
        free(warm_buf);
        if (!status && !res->scf_unconv)
            status = check_once(w, &cur_job, &cur_m, own_m ? &cur_grid : grid, &eig, &utype, vec, &dim);
        res->stab_eig = eig, res->stab_unstable = utype;
    }
    if (own_m) {
        if (cur_job.func->is_dft)
            gdft_grid_free(&cur_grid);
        gdft_mol_free(&cur_m);
    }
    free(vec);
    return status;
}
