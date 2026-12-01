/* Coupled-perturbed Hartree-Fock and Kohn-Sham equations of the nuclear and electric-field perturbations, and the
 * Hessian, dipole derivatives and polarizability they complete.
 * Response cap and residual tolerance: job->cphf_maxit caps the Krylov restarts (non-positive keeps CPHF_MAXIT
 * below) and job->cphf_conv overrides CPHF_ERR (non-positive keeps it); a solve whose residual stays above
 * _CPHF_RES_SLOP times the resolved tolerance when the subspace restarts are exhausted returns -1, so the
 * Hessian/polarizability caller fails loudly like Gaussian. The Grid leg refines the quadrature through
 * the grid the caller builds at job->grid_lvl (gdft_grid_init_job), which the Hessian and polarizability paths
 * already honor. */
#include "hess.h"

/* trial vectors of one response build, and Krylov iterations before the solve gives up */
enum { CPHF_BATCH = 32,
    CPHF_TK = 32,
    CPHF_MAXIT = 60,
    _CPHF_RES_SLOP = 10 };
/* preconditioned residual at convergence; the Hessian error is quadratic in it */
static const float CPHF_ERR = 1e-4f;
/* directions below this share of the target or of the largest singular value are dropped */
static const float DIR_FLR = 0.3f, RANK_FLR = 1e-10f;
/* bytes of the Krylov basis and its products */
static const double KRYLOV_BYTES = 1e9;

typedef struct {
    const gdft_wfn *w;
    const gdft_job *job;
    const gdft_mol *m;
    const gdft_grid *grid;
    int ns;
    int maxit; /* Krylov restart cap resolved from job->cphf_maxit in cphf_init */
    float err; /* residual tolerance resolved from job->cphf_conv in cphf_init */
    int64_t n, nmo, dim; /* dim: occupied-virtual pairs of all sets */
    int64_t no[2], nv[2], off[3];
    float hyb, *occ[2], *virt[2], *all[2], *gaps, *map;
    float *left, *right[2], *xc[2], *tmp;
    double *sym, *coul, *ex;
} cphf_t;

static void cphf_free(cphf_t *c) {
    for (int s = 0; s < 2; s++)
        free(c->occ[s]), free(c->virt[s]), free(c->all[s]), free(c->right[s]), free(c->xc[s]);
    free(c->gaps), free(c->map), free(c->left), free(c->tmp), free(c->sym), free(c->coul), free(c->ex);
}

static int cphf_init(cphf_t *c, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid) {
    memset(c, 0, sizeof(*c));
    c->w = w, c->job = job, c->m = m, c->grid = grid, c->ns = m->nspin, c->n = w->n, c->nmo = w->nmo;
    c->maxit = job->cphf_maxit > 0 ? job->cphf_maxit : CPHF_MAXIT;
    c->err = job->cphf_conv > 0.0f ? job->cphf_conv : CPHF_ERR;
    c->hyb = (float)job->func->hyb_x;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n;
    int64_t most = 1;
    for (int s = 0; s < c->ns; s++) {
        c->no[s] = m->nel[s], c->nv[s] = nmo - c->no[s];
        c->off[s + 1] = c->off[s] + c->no[s] * c->nv[s];
        if (c->no[s] > most)
            most = c->no[s];
    }
    c->dim = c->off[c->ns];
    c->gaps = malloc((size_t)(c->dim + 1) * sizeof(float));
    c->left = malloc((size_t)(c->ns * CPHF_BATCH * most * n) * sizeof(float));
    c->tmp = malloc((size_t)(3 * nn) * sizeof(float));
    c->sym = malloc((size_t)(CPHF_BATCH * (c->ns + 1) * nn) * sizeof(double));
    c->coul = malloc((size_t)(CPHF_BATCH * nn) * sizeof(double));
    c->ex = malloc((size_t)(c->ns * CPHF_BATCH * nn) * sizeof(double));
    if (!c->gaps || !c->left || !c->tmp || !c->sym || !c->coul || !c->ex)
        return -1;
    for (int s = 0; s < c->ns; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        c->occ[s] = malloc((size_t)(n * o + 1) * sizeof(float));
        c->virt[s] = malloc((size_t)(n * v + 1) * sizeof(float));
        c->all[s] = malloc((size_t)(n * nmo) * sizeof(float));
        c->right[s] = malloc((size_t)(CPHF_BATCH * n * o + 1) * sizeof(float));
        c->xc[s] = malloc((size_t)(CPHF_BATCH * o * n + 1) * sizeof(float));
        if (!c->occ[s] || !c->virt[s] || !c->all[s] || !c->right[s] || !c->xc[s])
            return -1;
        memcpy(c->all[s], w->C_f + s * n * nmo, (size_t)(n * nmo) * sizeof(float));
        for (int64_t r = 0; r < n; r++) {
            memcpy(c->occ[s] + r * o, c->all[s] + r * nmo, (size_t)o * sizeof(float));
            memcpy(c->virt[s] + r * v, c->all[s] + r * nmo + o, (size_t)v * sizeof(float));
        }
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++)
                c->gaps[c->off[s] + i * v + a] = (float)(w->eps[s * n + o + a] - w->eps[s * n + i]);
    }
    if (!job->func->is_dft)
        return 0;
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int nc = job->func->level ? 4 : 1;
    float *rho = malloc((size_t)(8 * np) * sizeof(float));
    c->map = malloc((size_t)(c->ns * nc * c->ns * nc * np) * sizeof(float));
    td_kern k = { 0 };
    int status = !rho || !c->map || td_xc_ground(w, job, m, grid, rho, rho + 2 * np, &k);
    if (!status)
        status = td_kern_map(&k, rho + 2 * np, np, nc, c->ns, 1.0f, job->nthreads, c->map);
    td_kern_free(&k);
    free(rho);
    return status ? -1 : 0;
}

/* potential of the density changes of the rotations rot[s] (cnt, o, nmo): out[s] (cnt, o, nmo) = C_o^T V C */
static int potential(cphf_t *c, int64_t cnt, const float *const *rot, float *const *out) {
    const gdft_blas *bl = c->job->bl;
    const gdft_wfn *w = c->w;
    const int64_t n = c->n, nmo = c->nmo, nn = n * n;
    const int ns = c->ns, nth = c->job->nthreads;
    for (int64_t first = 0; first < cnt; first += CPHF_BATCH) {
        const int64_t len = cnt - first < CPHF_BATCH ? cnt - first : CPHF_BATCH;
        float *lefts[2] = { NULL, NULL };
        /* J of the density change of all sets; restricted sets stand for both spins */
        memset(c->coul, 0, (size_t)(len * nn) * sizeof(double));
        for (int64_t e = 0; e < len * nn; e++)
            c->sym[e] = 0.0;
        for (int s = 0; s < ns; s++) {
            const int64_t o = c->no[s];
            lefts[s] = c->left + s * CPHF_BATCH * (o > c->no[0] ? o : c->no[0]) * n;
            if (!o)
                continue;
            /* L^T = U C^T */
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, len * o, n, nmo, 1.0f, rot[s] + first * o * nmo, nmo, c->all[s], nmo,
                0.0f, lefts[s], n);
            for (int64_t k = 0; k < len; k++) {
                for (int64_t r = 0; r < n; r++)
                    for (int64_t i = 0; i < o; i++)
                        c->right[s][(k * n + r) * o + i] = lefts[s][(k * o + i) * n + r];
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, o, 1.0f, c->occ[s], o, lefts[s] + k * o * n, n, 0.0f,
                    c->tmp, n);
                gdft_symz(n, c->tmp, 1.0f, 1.0f, 0, c->tmp + nn, nth);
                const double both = ns == 1 ? 2.0 : 1.0;
                for (int64_t e = 0; e < nn; e++)
                    c->sym[k * nn + e] += both * (double)c->tmp[nn + e];
            }
            if (c->hyb != 0.0f && gdft_df_tk(bl, w->dfb, w->df.mf.nfit, n, c->occ[s], o, c->right[s], len, CPHF_TK, c->ex + s * CPHF_BATCH * nn, nth))
                return -1;
        }
        gdft_df_coul(bl, w->dfb, &w->df.mf, n, w->df.pack, c->sym, len, NULL, c->coul, nth);
        if (w->solv && gdft_solv_resp(w->solv, c->m, len, c->sym, c->coul, 0))
            return -1;
        if (c->job->func->is_dft) {
            const float *occ[2], *left[2];
            float *xc[2];
            int64_t no[2];
            for (int s = 0; s < ns; s++)
                occ[s] = c->occ[s], left[s] = lefts[s], xc[s] = c->xc[s], no[s] = c->no[s];
            if (gdft_xc_resp(&c->m->xc_basis, &c->grid->xc_grid, bl, c->job->func->level > 0, ns, occ, no, len, left,
                    c->map, nth, CPHF_BATCH, xc))
                return -1;
        }
        for (int s = 0; s < ns; s++) {
            const int64_t o = c->no[s];
            if (!o)
                continue;
            float *half = c->tmp + nn;
            for (int64_t k = 0; k < len; k++) {
                const double *ex = c->ex + (s * CPHF_BATCH + k) * nn, *j = c->coul + k * nn;
                float *v = c->tmp;
                if (c->hyb != 0.0f)
                    for (int64_t a = 0; a < n; a++)
                        for (int64_t b = 0; b < n; b++)
                            v[a * n + b] = (float)(j[a * n + b] - c->hyb * (ex[a * n + b] + ex[b * n + a]));
                else
                    for (int64_t e = 0; e < nn; e++)
                        v[e] = (float)j[e];
                bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0f, c->occ[s], o, v, n, 0.0f, half, n);
                float *dst = out[s] + (first + k) * o * nmo;
                bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 1.0f, half, n, c->all[s], nmo, 0.0f, dst, nmo);
                /* the grid response of one-sided densities: twice it is the potential of the symmetric change */
                if (c->job->func->is_dft)
                    bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, nmo, n, 2.0f, c->xc[s] + k * o * n, n, c->all[s], nmo,
                        1.0f, dst, nmo);
            }
        }
    }
    return 0;
}

/* squared norm; the compiler splits the reduction over its vector lanes */
static float norm2(const float *restrict x, int64_t n) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++)
        sum += x[i] * x[i];
    return sum;
}

/* (A + B) x for occupied-virtual vectors x (cnt, dim) */
static int apply(cphf_t *c, int64_t cnt, const float *x, float *out) {
    float *rot[2] = { NULL, NULL }, *pot[2] = { NULL, NULL };
    int status = 0;
    for (int s = 0; s < c->ns; s++) {
        const int64_t len = cnt * c->no[s] * c->nmo;
        rot[s] = calloc((size_t)(len + 1), sizeof(float)), pot[s] = malloc((size_t)(len + 1) * sizeof(float));
        status |= !rot[s] || !pot[s];
    }
    for (int s = 0; s < c->ns && !status; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        for (int64_t k = 0; k < cnt; k++)
            for (int64_t i = 0; i < o; i++)
                memcpy(rot[s] + (k * o + i) * c->nmo + o, x + k * c->dim + c->off[s] + i * v, (size_t)v * sizeof(float));
    }
    if (!status)
        status = potential(c, cnt, (const float *const *)rot, pot);
    for (int s = 0; s < c->ns && !status; s++) {
        const int64_t o = c->no[s], v = c->nv[s];
        for (int64_t k = 0; k < cnt; k++)
            for (int64_t i = 0; i < o; i++) {
                const float *restrict p = pot[s] + (k * o + i) * c->nmo + o, *restrict g = c->gaps + c->off[s] + i * v;
                const float *restrict in = x + k * c->dim + c->off[s] + i * v;
                float *restrict dst = out + k * c->dim + c->off[s] + i * v;
#pragma omp simd
                for (int64_t a = 0; a < v; a++)
                    dst[a] = g[a] * in[a] + p[a];
            }
    }
    for (int s = 0; s < 2; s++)
        free(rot[s]), free(pot[s]);
    return status ? -1 : 0;
}

/* preconditioned block Krylov solve of (A + B) x = b for cnt right-hand sides (cnt, dim): sol and the residual res =
 * b - (A + B) x; restarted from the residual when the subspace is full */
static int solve(cphf_t *c, int64_t cnt, const float *rhs, float *sol, float *res) {
    const gdft_blas *bl = c->job->bl;
    const int64_t dim = c->dim;
    /* without virtual orbitals nothing rotates */
    if (!dim)
        return 0;
    int64_t cap = (int64_t)(KRYLOV_BYTES / (8.0 * (double)(dim + 1)));
    if (cap < 2 * cnt)
        cap = 2 * cnt;
    if (cap > cnt * c->maxit)
        cap = cnt * c->maxit;
    if (cap > dim)
        cap = dim;
    float *scl = malloc((size_t)(dim + 1) * sizeof(float));
    float *proj = malloc((size_t)(cnt * dim + 1) * sizeof(float)), *left = malloc((size_t)(cnt * dim + 1) * sizeof(float));
    float *cand = malloc((size_t)(cnt * dim + 1) * sizeof(float)), *dirs = malloc((size_t)(cnt * dim + 1) * sizeof(float));
    float *basis = malloc((size_t)(cap * dim + 1) * sizeof(float)), *prod = malloc((size_t)(cap * dim + 1) * sizeof(float));
    float *red = malloc((size_t)(cap * cap + 1) * sizeof(float)), *lu = malloc((size_t)(cap * cap + 1) * sizeof(float));
    float *coeff = malloc((size_t)(cnt * cap + 1) * sizeof(float));
    int64_t *piv = malloc((size_t)(cap + 1) * sizeof(int64_t));
    int status = !scl || !proj || !left || !cand || !dirs || !basis || !prod || !red || !lu || !coeff || !piv;
    int64_t size = 0;
    if (!status) {
        for (int64_t e = 0; e < dim; e++)
            scl[e] = sqrtf(c->gaps[e]);
        for (int64_t k = 0; k < cnt; k++)
            for (int64_t e = 0; e < dim; e++)
                proj[k * dim + e] = rhs[k * dim + e] / scl[e];
        memcpy(left, proj, (size_t)(cnt * dim) * sizeof(float));
        memset(sol, 0, (size_t)(cnt * dim) * sizeof(float));
    }
    int done = dim == 0;
    for (int it = 0; it < c->maxit && !done && !status; it++) {
        int64_t nact = 0;
        for (int64_t k = 0; k < cnt; k++) {
            if (sqrtf(norm2(left + k * dim, dim)) <= c->err)
                continue;
            for (int64_t e = 0; e < dim; e++)
                cand[nact * dim + e] = left[k * dim + e] / c->err;
            nact++;
        }
        if (!nact) {
            done = 1;
            break;
        }
        int64_t got = 0;
        status = gdft_krylov_orth(bl, nact, size, dim, DIR_FLR, RANK_FLR, cand, basis, dirs, &got);
        if (status || !got)
            break;
        if (size + got > cap) {
            /* fold the subspace solution into sol and restart from the residual */
            if (!size)
                got = cap;
            else {
                for (int64_t k = 0; k < cnt; k++)
                    bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, dim, 1, size, 1.0f, basis, dim, coeff + k * size, 1, 1.0f,
                        sol + k * dim, 1);
                memcpy(proj, left, (size_t)(cnt * dim) * sizeof(float));
                size = 0;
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
        /* reduced matrix (size, size), kept in a (cap, cap) array */
        const int64_t total = size + got;
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, total, got, dim, 1.0f, basis, dim, prod + size * dim, dim, 0.0f,
            red + size, cap);
        for (int64_t i = 0; i < total; i++)
            for (int64_t j = size; j < total; j++)
                red[j * cap + i] = red[i * cap + j];
        size = total;
        for (int64_t i = 0; i < size; i++)
            memcpy(lu + i * size, red + i * cap, (size_t)size * sizeof(float));
        /* column-major right-hand sides (size, cnt) */
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, cnt, size, dim, 1.0f, proj, dim, basis, dim, 0.0f, coeff, size);
        int64_t info = 0;
        bl->sgetrf(&size, &size, lu, &size, piv, &info);
        if (!info)
            bl->sgetrs("N", &size, &cnt, lu, &size, piv, coeff, &size, &info, 1);
        status = info != 0;
        memcpy(left, proj, (size_t)(cnt * dim) * sizeof(float));
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, -1.0f, coeff, size, prod, dim, 1.0f, left, dim);
    }
    if (!status) {
        if (size)
            bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, cnt, dim, size, 1.0f, coeff, size, basis, dim, 1.0f, sol, dim);
        for (int64_t k = 0; k < cnt; k++) {
            if (sqrtf(norm2(left + k * dim, dim)) > (float)_CPHF_RES_SLOP * c->err)
                status = 1;
            for (int64_t e = 0; e < dim; e++) {
                sol[k * dim + e] /= scl[e];
                res[k * dim + e] = left[k * dim + e] * scl[e];
            }
        }
    }
    free(scl), free(proj), free(left), free(cand), free(dirs), free(basis), free(prod), free(red), free(lu);
    free(coeff), free(piv);
    return status ? -1 : 0;
}

/* out (cnt, o, cols) = C_o^T M_k R for the matrices m (cnt, n, n) */
static void to_mo(const cphf_t *c, int s, int64_t cnt, const float *mats, const float *right, int64_t cols, float *out) {
    const gdft_blas *bl = c->job->bl;
    const int64_t n = c->n, o = c->no[s];
    for (int64_t k = 0; k < cnt && o && cols; k++) {
        bl->sgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0f, c->occ[s], o, mats + k * n * n, n, 0.0f, c->tmp, n);
        bl->sgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, cols, n, 1.0f, c->tmp, n, right, cols, 0.0f, out + k * o * cols,
            cols);
    }
}

/* derivative parts of one orbital set, all (nx, o, o) or (nx, o, nmo) */
typedef struct {
    float *soo, *foo, *poo, *sov, *fov, *rot;
} part_t;

int gdft_hess_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, gdft_freq *out) {
    GDFT_SPAN_FN("drv");
    gdft_skel sk = { 0 };
    cphf_t c;
    if (gdft_skel_make(&sk, w, job, m, grid))
        return -1;
    int status = cphf_init(&c, w, job, m, grid);
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nx = sk.nx, nrhs = nx + 3, dim = status ? 0 : c.dim;
    const int ns = m->nspin;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    part_t part[2] = { { 0 }, { 0 } };
    float *rhs = calloc((size_t)(nrhs * dim + 1), sizeof(float)), *sol = malloc((size_t)(nrhs * dim + 1) * sizeof(float));
    float *res = malloc((size_t)(nrhs * dim + 1) * sizeof(float));
    double *hess = calloc((size_t)(nx * nx), sizeof(double));
    float *dip = status ? NULL : gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
    status |= !rhs || !sol || !res || !hess || !dip;
    for (int s = 0; s < ns && !status; s++) {
        part_t *p = &part[s];
        const int64_t o = c.no[s], v = c.nv[s];
        p->soo = malloc((size_t)(nx * o * o + 1) * sizeof(float));
        p->foo = malloc((size_t)(nx * o * o + 1) * sizeof(float));
        p->poo = malloc((size_t)(nx * o * o + 1) * sizeof(float));
        p->sov = malloc((size_t)(nx * o * v + 1) * sizeof(float));
        p->fov = malloc((size_t)(nx * o * v + 1) * sizeof(float));
        p->rot = calloc((size_t)(nx * o * nmo + 1), sizeof(float));
        status = !p->soo || !p->foo || !p->poo || !p->sov || !p->fov || !p->rot;
        if (status)
            break;
        const float *fock = sk.fock + s * nx * nn;
        to_mo(&c, s, nx, sk.ovlp, c.occ[s], o, p->soo), to_mo(&c, s, nx, fock, c.occ[s], o, p->foo);
        to_mo(&c, s, nx, sk.ovlp, c.virt[s], v, p->sov), to_mo(&c, s, nx, fock, c.virt[s], v, p->fov);
        /* the occupied-occupied rotation is fixed by orthonormality */
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    p->rot[(x * o + i) * nmo + j] = -0.5f * p->soo[(x * o + i) * o + j];
    }
    float *pot[2] = { NULL, NULL }, *rots[2] = { NULL, NULL };
    for (int s = 0; s < ns && !status; s++) {
        pot[s] = malloc((size_t)(nx * c.no[s] * nmo + 1) * sizeof(float));
        rots[s] = part[s].rot;
        status = !pot[s];
    }
    if (!status)
        status = potential(&c, nx, (const float *const *)rots, pot);
    for (int s = 0; s < ns && !status; s++) {
        part_t *p = &part[s];
        const int64_t o = c.no[s], v = c.nv[s];
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++) {
                const float ei = (float)w->eps[s * n + i];
                for (int64_t j = 0; j < o; j++)
                    p->poo[(x * o + i) * o + j] = pot[s][(x * o + i) * nmo + j];
                for (int64_t a = 0; a < v; a++) {
                    const int64_t e = (x * o + i) * v + a;
                    rhs[x * dim + c.off[s] + i * v + a] = -(p->fov[e] - ei * p->sov[e] + pot[s][(x * o + i) * nmo + o + a]);
                }
            }
        float *mo = malloc((size_t)(3 * o * v + 1) * sizeof(float));
        status = !mo;
        if (!status) {
            to_mo(&c, s, 3, dip, c.virt[s], v, mo);
            for (int a = 0; a < 3; a++)
                memcpy(rhs + (nx + a) * dim + c.off[s], mo + a * o * v, (size_t)(o * v) * sizeof(float));
        }
        free(mo);
    }
    if (!status)
        status = solve(&c, nrhs, rhs, sol, res);
    /* Hessian: the terms of the occupied rotations, then the variational response correction */
    for (int s = 0; s < ns && !status; s++) {
        const part_t *p = &part[s];
        const int64_t o = c.no[s], oo = o * o;
        if (!o)
            continue;
        float *weighted = malloc((size_t)(nx * oo) * sizeof(float)), *sum = malloc((size_t)(nx * nx) * sizeof(float));
        status = !weighted || !sum;
        if (!status) {
            for (int64_t x = 0; x < nx; x++)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        weighted[x * oo + i * o + j] = (float)(w->eps[s * n + i] + w->eps[s * n + j]) * p->soo[x * oo + i * o + j];
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, oo, 1.0f, weighted, oo, p->soo, oo, 0.0f, sum, nx);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, oo, -1.0f, p->foo, oo, p->soo, oo, 1.0f, sum, nx);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, oo, -1.0f, p->soo, oo, p->foo, oo, 1.0f, sum, nx);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, oo, -1.0f, p->soo, oo, p->poo, oo, 1.0f, sum, nx);
            for (int64_t e = 0; e < nx * nx; e++)
                hess[e] += wgt * (double)sum[e];
        }
        free(weighted), free(sum);
    }
    /* overlaps of the solutions with the right-hand sides and the residuals */
    float *over = status ? NULL : calloc((size_t)(nx * nx + 3 * nx + 9), sizeof(float));
    status |= !over;
    if (!status) {
        if (dim) {
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, dim, 1.0f, rhs, dim, sol, dim, 0.0f, over, nx);
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, nx, dim, 1.0f, sol, dim, res, dim, 1.0f, over, nx);
        }
        for (int64_t e = 0; e < nx * nx; e++)
            hess[e] -= 2.0 * wgt * (double)over[e];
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
    }
    /* dipole derivatives: nuclei, moving basis functions, then orbital rotations */
    float *irp = status ? NULL : gdft_vec_ints(job->ci->irp, m, m->env, 9, job->nthreads);
    status |= !irp;
    if (!status) {
        memset(out->dipd, 0, (size_t)(3 * nx) * sizeof(double));
        for (int64_t x = 0; x < nx; x++)
            out->dipd[3 * x + x % 3] = (double)m->zval[x / 3];
        /* the density is symmetric, so its rows run along the rows of the integrals */
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                float *restrict acc = c.tmp;
                memset(acc, 0, (size_t)n * sizeof(float));
                for (int64_t nu = 0; nu < n; nu++) {
                    const float *restrict row = irp + (3 * b + a) * nn + nu * n, *restrict d = w->D_f + nu * n;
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
        float *mo = malloc((size_t)(3 * o * nmo + 1) * sizeof(float));
        status = !mo;
        if (status)
            break;
        to_mo(&c, s, 3, dip, c.all[s], nmo, mo);
        for (int64_t x = 0; x < nx; x++)
            for (int64_t i = 0; i < o; i++)
                memcpy(part[s].rot + (x * o + i) * nmo + o, sol + x * dim + c.off[s] + i * v, (size_t)v * sizeof(float));
        if (o) {
            bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, 3, o * nmo, 1.0f, part[s].rot, o * nmo, mo, o * nmo, 0.0f, over, 3);
            for (int64_t e = 0; e < 3 * nx; e++)
                out->dipd[e] -= 2.0 * wgt * (double)over[e];
        }
        free(mo);
    }
    if (!status && dim) {
        const float *field = sol + nx * dim;
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, nx, 3, dim, 1.0f, res, dim, field, dim, 0.0f, over, 3);
        for (int64_t e = 0; e < 3 * nx; e++)
            out->dipd[e] -= 2.0 * wgt * (double)over[e];
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0f, rhs + nx * dim, dim, field, dim, 0.0f, over, 3);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0f, field, dim, res + nx * dim, dim, 1.0f, over, 3);
        for (int e = 0; e < 9; e++)
            out->polar[e] = 2.0 * wgt * (double)over[e];
    }
    for (int s = 0; s < 2; s++) {
        free(part[s].soo), free(part[s].foo), free(part[s].poo), free(part[s].sov), free(part[s].fov), free(part[s].rot);
        free(pot[s]);
    }
    free(rhs), free(sol), free(res), free(hess), free(dip), free(irp), free(over);
    cphf_free(&c);
    gdft_skel_free(&sk);
    return status ? -1 : 0;
}

int gdft_cphf_polar(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, double *polar) {
    GDFT_SPAN_FN("drv");
    cphf_t c;
    if (cphf_init(&c, w, job, m, grid))
        return -1;
    const gdft_blas *bl = job->bl;
    const int64_t dim = c.dim;
    const int ns = m->nspin;
    const double wgt = ns == 1 ? 2.0 : 1.0;
    float *rhs = calloc((size_t)(3 * dim + 1), sizeof(float));
    float *sol = malloc((size_t)(3 * dim + 1) * sizeof(float));
    float *res = malloc((size_t)(3 * dim + 1) * sizeof(float));
    float *dip = gdft_vec_ints(job->ci->r, m, m->env, 3, job->nthreads);
    float *over = calloc(9, sizeof(float));
    int status = !rhs || !sol || !res || !dip || !over;
    for (int s = 0; s < ns && !status; s++) {
        const int64_t o = c.no[s], v = c.nv[s];
        float *mo = malloc((size_t)(3 * o * v + 1) * sizeof(float));
        status = !mo;
        if (!status) {
            to_mo(&c, s, 3, dip, c.virt[s], v, mo);
            for (int a = 0; a < 3; a++)
                memcpy(rhs + a * dim + c.off[s], mo + a * o * v, (size_t)(o * v) * sizeof(float));
        }
        free(mo);
    }
    if (!status)
        status = solve(&c, 3, rhs, sol, res);
    for (int e = 0; e < 9; e++)
        polar[e] = 0.0;
    if (!status && dim) {
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0f, rhs, dim, sol, dim, 0.0f, over, 3);
        bl->sgemm(ROW_MAJOR, NO_TRANS, TRANS, 3, 3, dim, 1.0f, sol, dim, res, dim, 1.0f, over, 3);
        for (int e = 0; e < 9; e++)
            polar[e] = 2.0 * wgt * (double)over[e];
    }
    free(rhs), free(sol), free(res), free(dip), free(over);
    cphf_free(&c);
    return status ? -1 : 0;
}
