#include <stdio.h>
/* Block Davidson for singlet and triplet TDA and TD roots of a closed-shell wave function, their transition moments,
 * oscillator strengths and leading orbital pairs. */
#include "gdft_arena.h"
#include "../../../include/gdft/gdft_pg.h"
#include "td.h"

/* Davidson limits: subspace vectors per tracked root before a restart, iterations, and largest residual element at
 * convergence (strengths need tighter roots than energies, which are second order in the residual). Extra tracked
 * roots beyond the requested ones keep states of a symmetry missed by the guess from being skipped. */
enum { TD_SPAN = 8,
    TD_MAXIT = 80,
    TD_PAD = 4,
    TD_OPCAP = 32 };
static const double TD_RESID = 1e-7;
/* COSX quadrature carries a ~2e-5 non-Hermiticity floor while eigenvalues converge to < 1e-6 eV */
static const double TD_RESID_COSX = 1e-4;
/* residual below which an extra tracked root is trusted to lie where it is */
static const double TD_PROBE = 2e-3;
static const double TD_GUESS_TIE = 1e-4;
static const double TD_ORTH = 1e-7;
static const double TD_SYM_TOL = 1e-5;
static const double TD_SYM_DEGEN = 1e-4;
enum { TD_SYM_PTS = 24 };

/* orbital pairs above the cut, X first and Y second, in orbital order */
static void list_pairs(int64_t core, int64_t o, int64_t v, const double *sum, const double *diff, double cut, gdft_state *state) {
    state->ncont = 0;
    for (int deexc = 0; deexc < (diff ? 2 : 1); deexc++)
        for (int64_t k = 0; k < o * v && state->ncont < GDFT_NCONT; k++) {
            /* X = (plus + minus) / 2 and Y = (plus - minus) / 2; TDA has X only */
            const double amp = !diff ? sum[k] : 0.5 * (deexc ? sum[k] - diff[k] : sum[k] + diff[k]);
            const double c = amp * (double)M_SQRT1_2;
            if (fabs(c) > cut)
                state->cont[state->ncont++] = (gdft_excont) { (int32_t)(core + k / v), (int32_t)(core + o + k % v), deexc, c };
        }
}

/* roots of one spin multiplicity: values and X+Y (plus) and X-Y (minus) rows; TDA keeps X in plus */
typedef struct {
    int64_t cnt;
    double *energy, *plus, *minus;
    int unconv;
} td_roots;

/* unit guesses on the lowest orbital gaps, degenerate partners included */
static int64_t guess_vecs(const td_op *op, int64_t want, int64_t cap, double *basis) {
    const int64_t dim = op->o * op->v;
    const gdft_mark am = gdft_arena_mark();
    int8_t *used = gdft_take_zeros((size_t)dim);
    if (!used)
        return gdft_arena_free(am), 0;
    int64_t cnt = 0;
    double last = 0.0;
    while (cnt < cap) {
        int64_t best = -1;
        for (int64_t k = 0; k < dim; k++)
            if (!used[k] && (best < 0 || op->gaps[k] < op->gaps[best]))
                best = k;
        if (best < 0 || (cnt >= want && op->gaps[best] - last > TD_GUESS_TIE))
            break;
        used[best] = 1, last = op->gaps[best];
        memset(basis + cnt * dim, 0, (size_t)dim * sizeof(double));
        basis[cnt++ * dim + best] = 1.0;
    }
    gdft_arena_free(am);
    return cnt;
}

/* basis and images replaced by their combinations q (k, size) */
static void rotate_rows(const gdft_blas *bl, const double *q, int64_t k, int64_t size, int64_t dim, double *rows,
    double *work) {
    bl->dgemm(101, 111, 111, k, dim, size, 1.0, q, size, rows, dim, 0.0, work, dim);
    memcpy(rows, work, (size_t)(k * dim) * sizeof(double));
}

static int davidson(td_op *op, int64_t want, int triplet, int paired, td_roots *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("nstates", want);
    const gdft_blas *bl = op->job->bl;
    const int nthreads = op->nthreads;
    const int64_t dim = op->o * op->v;
    const int64_t ns = want < dim ? want : dim;
    int64_t track = ns + (ns / 2 > TD_PAD ? ns / 2 : TD_PAD);
    if (track > dim)
        track = dim;
    int64_t cap = track * TD_SPAN;
    if (cap > dim)
        cap = dim;
    int64_t gcap = 2 * track < cap ? 2 * track : cap;
    const gdft_mark am = gdft_arena_mark();
    double *basis = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *img = gdft_take((size_t)(cap * dim) * sizeof(double));
    double *imgm = paired ? gdft_take((size_t)(cap * dim) * sizeof(double)) : NULL;
    double *energy = gdft_take((size_t)gcap * sizeof(double));
    double *coeff = gdft_take((size_t)(2 * cap * gcap) * sizeof(double));
    double *vecs = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *resid = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *corr = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    double *q = gdft_take((size_t)(4 * gcap * cap) * sizeof(double));
    double *work = gdft_take((size_t)(2 * gcap * dim) * sizeof(double));
    int8_t *pending = gdft_take((size_t)gcap);
    double *delta = gdft_take((size_t)gcap * sizeof(double));
    out->energy = malloc((size_t)ns * sizeof(double));
    out->plus = malloc((size_t)(ns * dim) * sizeof(double));
    out->minus = paired ? malloc((size_t)(ns * dim) * sizeof(double)) : NULL;
    int status = -1;
    if (!basis || !img || (paired && !imgm) || !energy || !coeff || !vecs || !resid || !corr || !q || !work || !pending || !delta || !out->energy || !out->plus || (paired && !out->minus))
        goto done;
    int64_t size = guess_vecs(op, track, gcap, basis), fresh = 0;
    if (!size)
        goto done;
    track = size;
    double *plus = vecs, *minus = vecs + gcap * dim, *res_p = resid, *res_m = resid + gcap * dim;
    double *c_plus = coeff, *c_minus = coeff + cap * gcap;
    const int maxit = op->job->td_maxit > 0 ? op->job->td_maxit : TD_MAXIT;
    const double resid_tol = op->job->td_conv > 0.0 ? op->job->td_conv : (op->use_cosx ? TD_RESID_COSX : TD_RESID);
    for (int it = 0; it < maxit; it++) {
        const int64_t nnew = size - fresh;
        if (nnew > 0 && td_apply(op, nnew, basis + fresh * dim, triplet, paired, img + fresh * dim, paired ? imgm + fresh * dim : NULL))
            goto done;
        fresh = size;
        if (paired ? gdft_dav_rpa(bl, size, dim, track, nthreads, basis, img, imgm, energy, c_plus, c_minus, plus,
                         minus, res_p, res_m)
                   : gdft_dav_tda(bl, size, dim, track, nthreads, basis, img, energy, c_plus, plus, res_p))
            goto done;
        /* converged roots are locked: they receive no further correction */
        int open = 0;
        for (int64_t s = 0; s < ns; s++) {
            double worst = gdft_scf_max_f(dim, res_p + s * dim);
            if (paired)
                worst = fmax(worst, gdft_scf_max_f(dim, res_m + s * dim));
            delta[s] = worst;
            pending[s] = worst > resid_tol;
            open += pending[s];
        }
        out->unconv = open;
        /* a tracked root above the requested ones can still belong below them: refine it while its residual norm
         * reaches down to the highest requested value */
        int probe = 0;
        for (int64_t s = ns; s < track; s++) {
            double worst = gdft_scf_max_f(dim, res_p + s * dim);
            double norm = 0.0;
            const double *restrict rp = res_p + s * dim;
#pragma omp simd reduction(+ : norm)
            for (int64_t k = 0; k < dim; k++)
                norm += (double)rp[k] * (double)rp[k];
            if (paired) {
                worst = fmax(worst, gdft_scf_max_f(dim, res_m + s * dim));
                const double *restrict rm = res_m + s * dim;
#pragma omp simd reduction(+ : norm)
                for (int64_t k = 0; k < dim; k++)
                    norm += (double)rm[k] * (double)rm[k];
            }
            pending[s] = worst > TD_PROBE && energy[s] - (double)sqrt(norm) < energy[ns - 1];
            probe += pending[s];
        }
        {
            double max_res = 0.0;
            for (int64_t s = 0; s < ns; s++)
                max_res = fmax(max_res, (double)gdft_scf_max_f(dim, res_p + s * dim));
            if (ns > 0)
                GDFT_COUNTER("td_e1", (double)energy[0] * 27.211386245988);
            GDFT_COUNTER("td_sub", (double)size);
            GDFT_COUNTER("td_res", max_res);
            gdft_trc_flush();
        }
        if (op->job->on_td) {
            const gdft_td_iter info = { .mult = triplet ? 3 : 1, .iter = it + 1, .dim = size, .nnew = nnew, .cap = cap, .npair = dim, .nroot = (int)ns, .ha = energy, .delta = delta, .tol = TD_RESID, .done = !open && !probe };
            op->job->on_td(op->job->td_ctx, &info);
        }
        if ((!open && !probe) || size >= dim)
            break;
        int64_t ncorr = 0, nadd = 0;
        gdft_dav_corr(track, dim, paired, nthreads, 0.1, energy, pending, op->gaps, res_p, paired ? res_m : NULL, corr,
            &ncorr);
        if (!ncorr)
            break;
        if (size + ncorr > cap && cap < dim) {
            /* thick restart on the Ritz vectors; their images follow linearly, without new response builds */
            int64_t m = 0, kept = 0;
            for (int side = 0; side < (paired ? 2 : 1); side++)
                for (int64_t s = 0; s < track; s++, m++)
                    for (int64_t r = 0; r < size; r++)
                        q[m * size + r] = (side ? c_minus : c_plus)[r * track + s];
            double *kq = q + 2 * gcap * cap;
            if (gdft_dav_orth(bl, m, 0, size, nthreads, TD_ORTH, q, NULL, kq, &kept))
                goto done;
            rotate_rows(bl, kq, kept, size, dim, basis, work);
            rotate_rows(bl, kq, kept, size, dim, img, work);
            if (paired)
                rotate_rows(bl, kq, kept, size, dim, imgm, work);
            size = fresh = kept;
        }
        if (gdft_dav_orth(bl, ncorr, size, dim, nthreads, TD_ORTH, corr, basis, work, &nadd))
            goto done;
        if (nadd > cap - size)
            nadd = cap - size;
        if (!nadd)
            break;
        memcpy(basis + size * dim, work, (size_t)(nadd * dim) * sizeof(double));
        size += nadd;
    }
    out->cnt = ns;
    memcpy(out->energy, energy, (size_t)ns * sizeof(double));
    memcpy(out->plus, plus, (size_t)(ns * dim) * sizeof(double));
    if (paired)
        memcpy(out->minus, minus, (size_t)(ns * dim) * sizeof(double));
    status = 0;
done:
    gdft_arena_free(am);
    return status;
}

void td_sym_free(td_sym_blk *sb) {
    for (int r = 0; r < GDFT_PG_ABEL; r++)
        free(sb->idx[r]);
    memset(sb, 0, sizeof(*sb));
}

static int td_irrep_of(int nirr, const int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], int64_t base, const double *val) {
    double norm = 0.0;
    for (int64_t p = 0; p < base; p++)
        norm += val[p] * val[p];
    if (!(norm > 1e-24))
        return -1;
    int c[GDFT_PG_ABEL] = { 1 };
    for (int op = 1; op < nirr; op++) {
        double dot = 0.0;
        for (int64_t p = 0; p < base; p++)
            dot += val[p] * val[op * base + p];
        const double ratio = dot / norm;
        if (!(fabs(fabs(ratio) - 1.0) < TD_SYM_TOL))
            return -1;
        c[op] = ratio > 0.0 ? 1 : -1;
    }
    for (int r = 0; r < nirr; r++)
        if (!memcmp(c, chi[r], (size_t)nirr * sizeof(int)))
            return r;
    return -1;
}

/* Exact cyclic Jacobi eigensolver for small symmetric matrices (k <= 6); columns of V are eigenvectors. */
static void jacobi_small(int64_t k, double *A, double *V) {
    memset(V, 0, (size_t)(k * k) * sizeof(double));
    for (int64_t i = 0; i < k; i++)
        V[i * k + i] = 1.0;
    for (int sw = 0; sw < 50; sw++) {
        double off = 0.0;
        for (int64_t p = 0; p < k; p++)
            for (int64_t q = p + 1; q < k; q++)
                off += fabs(A[p * k + q]);
        if (off < 1e-14)
            break;
        for (int64_t p = 0; p < k; p++) {
            for (int64_t q = p + 1; q < k; q++) {
                const double apq = A[p * k + q];
                if (fabs(apq) < 1e-15)
                    continue;
                const double tau = (A[q * k + q] - A[p * k + p]) / (2.0 * apq);
                const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * k + p] -= t * apq;
                A[q * k + q] += t * apq;
                A[p * k + q] = A[q * k + p] = 0.0;
                for (int64_t r = 0; r < k; r++) {
                    if (r != p && r != q) {
                        const double arp = A[r * k + p], arq = A[r * k + q];
                        A[r * k + p] = A[p * k + r] = c * arp - s * arq;
                        A[r * k + q] = A[q * k + r] = s * arp + c * arq;
                    }
                    const double vrp = V[r * k + p], vrq = V[r * k + q];
                    V[r * k + p] = c * vrp - s * vrq;
                    V[r * k + q] = s * vrp + c * vrq;
                }
            }
        }
    }
}

/* Rotate degenerate MO clusters into pure Abelian irreps when allow_rot is set. */
static void td_sym_classify_mos(int nirr, const int chi[GDFT_PG_ABEL][GDFT_PG_ABEL],
    int64_t base, int64_t np, int64_t n, int64_t nmo, const double *eps, int allow_rot,
    double *C_mo, double *val_mo, int *irr) {
    for (int64_t p = 0; p < nmo; p++)
        irr[p] = td_irrep_of(nirr, chi, base, val_mo + p * np);
    if (!allow_rot)
        return;
    for (int64_t p0 = 0; p0 < nmo;) {
        int64_t p1 = p0 + 1;
        while (p1 < nmo && fabs(eps[p1] - eps[p0]) < TD_SYM_DEGEN)
            p1++;
        const int64_t k = p1 - p0;
        int need = 0;
        for (int64_t q = p0; q < p1; q++)
            if (irr[q] < 0)
                need = 1;
        if (need && k >= 2 && k <= 6) {
            double H[36] = { 0 }, U[36] = { 0 };
            for (int r = 0; r < nirr; r++) {
                const double wt = (double)(r + 1) * (double)(r + 1);
                for (int64_t a = 0; a < k; a++) {
                    for (int64_t b = a; b < k; b++) {
                        double acc = 0.0;
                        const double *va = val_mo + (p0 + a) * np;
                        const double *vb = val_mo + (p0 + b) * np;
                        for (int64_t pt = 0; pt < base; pt++) {
                            double pa = 0.0, pb = 0.0;
                            for (int g = 0; g < nirr; g++) {
                                pa += (double)chi[r][g] * va[g * base + pt];
                                pb += (double)chi[r][g] * vb[g * base + pt];
                            }
                            acc += pa * pb;
                        }
                        H[a * k + b] += wt * acc / (double)(nirr * nirr);
                    }
                }
            }
            for (int64_t a = 0; a < k; a++)
                for (int64_t b = 0; b < a; b++)
                    H[a * k + b] = H[b * k + a];
            jacobi_small(k, H, U);
            {
                /* U columns are eigenvectors (row-major: U[a * k + col]) */
                double *c_new = malloc((size_t)(n * k) * sizeof(double));
                double *v_new = malloc((size_t)(k * np) * sizeof(double));
                if (c_new && v_new) {
                    for (int64_t r = 0; r < n; r++)
                        for (int64_t j = 0; j < k; j++) {
                            double s = 0.0;
                            for (int64_t a = 0; a < k; a++)
                                s += C_mo[r * nmo + p0 + a] * U[a * k + j];
                            c_new[r * k + j] = s;
                        }
                    for (int64_t j = 0; j < k; j++)
                        for (int64_t pt = 0; pt < np; pt++) {
                            double s = 0.0;
                            for (int64_t a = 0; a < k; a++)
                                s += U[a * k + j] * val_mo[(p0 + a) * np + pt];
                            v_new[j * np + pt] = s;
                        }
                    int all_ok = 1;
                    int new_irr[6];
                    for (int64_t j = 0; j < k; j++) {
                        new_irr[j] = td_irrep_of(nirr, chi, base, v_new + j * np);
                        if (new_irr[j] < 0)
                            all_ok = 0;
                    }
                    if (all_ok) {
                        for (int64_t r = 0; r < n; r++)
                            for (int64_t j = 0; j < k; j++)
                                C_mo[r * nmo + p0 + j] = c_new[r * k + j];
                        memcpy(val_mo + p0 * np, v_new, (size_t)(k * np) * sizeof(double));
                        for (int64_t j = 0; j < k; j++)
                            irr[p0 + j] = new_irr[j];
                    }
                }
                free(c_new), free(v_new);
            }
        }
        p0 = p1;
    }
}

/* Partition particle-hole pairs (i, a) into Abelian irrep blocks when !nosymm and |A| > 1. */
int td_sym_setup(td_op *op, int64_t core, int allow_rot, td_sym_blk *sb) {
    memset(sb, 0, sizeof(*sb));
    if (op->job->nosymm || op->o <= 0 || op->v <= 0)
        return 0;
    const gdft_mol *m = op->m;
    const gdft_blas *bl = op->job->bl;
    gdft_pg pg;
    if (gdft_pg_find(m->natm, m->z, m->xyz_f, bl, GDFT_PG_TOL, &pg) != 0 || pg.nabel <= 1)
        return 0;
    char names[GDFT_PG_ABEL][4];
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL];
    const int nirr = gdft_pg_irreps(&pg, names, chi);
    if (nirr <= 1)
        return 0;
    const int64_t n = m->nao, base = (int64_t)m->natm * TD_SYM_PTS, np = base * nirr, nsh = m->xc_basis.nshell;
    double *pts = malloc((size_t)(3 * np) * sizeof(double));
    int64_t *shells = malloc((size_t)nsh * sizeof(int64_t));
    double *phi = malloc((size_t)(n * np) * sizeof(double));
    double *val_o = malloc((size_t)(op->o * np) * sizeof(double));
    double *val_v = malloc((size_t)(op->v * np) * sizeof(double));
    int *irr_o = malloc((size_t)op->o * sizeof(int));
    int *irr_v = malloc((size_t)op->v * sizeof(int));
    if (!pts || !shells || !phi || !val_o || !val_v || !irr_o || !irr_v) {
        free(pts), free(shells), free(phi), free(val_o), free(val_v), free(irr_o), free(irr_v);
        return 0;
    }
    for (int a = 0; a < m->natm; a++)
        for (int k = 0; k < TD_SYM_PTS; k++) {
            const double z = 1.0 - 2.0 * ((double)k + 0.5) / TD_SYM_PTS, ring = sqrt(1.0 - z * z);
            const double angle = 2.39996323 * (double)k, radius = 0.4 + 0.5 * (double)(k % 3);
            const double dir[3] = { ring * cos(angle), ring * sin(angle), z };
            for (int x = 0; x < 3; x++)
                pts[x * np + a * TD_SYM_PTS + k] = m->xyz_f[3 * a + x] + radius * dir[x];
        }
    for (int g = 1; g < nirr; g++)
        for (int x = 0; x < 3; x++) {
            double mat[3] = { 0.0, 0.0, 0.0 };
            for (int y = 0; y < 3; y++)
                for (int k = 0; k < 3; k++)
                    mat[y] += (double)pg.aop[g][k] * pg.rot[3 * k + x] * pg.rot[3 * k + y];
            double *restrict out = pts + x * np + g * base;
            for (int64_t p = 0; p < base; p++)
                out[p] = pg.ctr[x] + mat[0] * (pts[p] - pg.ctr[0]) + mat[1] * (pts[np + p] - pg.ctr[1])
                    + mat[2] * (pts[2 * np + p] - pg.ctr[2]);
        }
    for (int64_t k = 0; k < nsh; k++)
        shells[k] = k;
    int ok = gdft_xc_bas_eval(&m->xc_basis, pts, np, np, 0, shells, nsh, n, op->nthreads, phi) == 0;
    if (ok) {
        bl->dgemm(101, 112, 111, op->o, np, n, 1.0, op->occ, op->o, phi, np, 0.0, val_o, np);
        bl->dgemm(101, 112, 111, op->v, np, n, 1.0, op->virt, op->v, phi, np, 0.0, val_v, np);
        td_sym_classify_mos(nirr, chi, base, np, n, op->o, op->w->eps + core, allow_rot, op->occ, val_o, irr_o);
        td_sym_classify_mos(nirr, chi, base, np, n, op->v, op->w->eps + m->nocc, allow_rot, op->virt, val_v, irr_v);
        for (int64_t i = 0; i < op->o && ok; i++)
            if (irr_o[i] < 0)
                ok = 0;
        for (int64_t a = 0; a < op->v && ok; a++)
            if (irr_v[a] < 0)
                ok = 0;
    }
    if (ok) {
        int prod[GDFT_PG_ABEL][GDFT_PG_ABEL] = { { 0 } };
        for (int a = 0; a < nirr; a++)
            for (int b = 0; b < nirr; b++)
                for (int r = 0; r < nirr; r++) {
                    int same = 1;
                    for (int g = 0; g < nirr; g++)
                        same &= chi[r][g] == chi[a][g] * chi[b][g];
                    if (same)
                        prod[a][b] = r;
                }
        for (int64_t i = 0; i < op->o; i++)
            for (int64_t a = 0; a < op->v; a++)
                sb->dim[prod[irr_o[i]][irr_v[a]]]++;
        int64_t cur[GDFT_PG_ABEL] = { 0 };
        for (int r = 0; r < nirr; r++) {
            if (sb->dim[r] > 0) {
                sb->idx[r] = malloc((size_t)sb->dim[r] * sizeof(int64_t));
                if (!sb->idx[r])
                    ok = 0;
            }
        }
        if (ok) {
            for (int64_t i = 0; i < op->o; i++)
                for (int64_t a = 0; a < op->v; a++) {
                    const int r = prod[irr_o[i]][irr_v[a]];
                    sb->idx[r][cur[r]++] = i * op->v + a;
                }
            sb->nirr = nirr;
        } else {
            td_sym_free(sb);
        }
    }
    free(pts), free(shells), free(phi), free(val_o), free(val_v), free(irr_o), free(irr_v);
    return sb->nirr;
}

typedef struct {
    int64_t dim, track, cap, gcap, size, fresh;
    double *gaps, *basis, *img, *imgm;
    double *energy, *coeff, *vecs, *resid, *corr, *q, *work;
    int8_t *pending;
} td_irr_dav;

typedef struct {
    double e;
    double worst;
    double norm;
    int r;
    int64_t s;
} td_root_ref;

static int cmp_root_ref(const void *a, const void *b) {
    const double ea = ((const td_root_ref *)a)->e;
    const double eb = ((const td_root_ref *)b)->e;
    return (ea > eb) - (ea < eb);
}

/* Abelian irrep-blocked Davidson: maintains independent compact subspaces per irrep while batching td_apply calls. */
static int davidson_sym(td_op *op, const td_sym_blk *sb, int64_t want, int triplet, int paired, td_roots *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("nstates", want);
    const gdft_blas *bl = op->job->bl;
    const int nthreads = op->nthreads;
    const int nirr = sb->nirr;
    const int64_t full_dim = op->o * op->v;
    const int64_t ns = want < full_dim ? want : full_dim;
    const int maxit = op->job->td_maxit > 0 ? op->job->td_maxit : TD_MAXIT;
    const double resid_tol = op->job->td_conv > 0.0 ? op->job->td_conv : (op->use_cosx ? TD_RESID_COSX : TD_RESID);

    out->energy = malloc((size_t)ns * sizeof(double));
    out->plus = malloc((size_t)(ns * full_dim) * sizeof(double));
    out->minus = paired ? malloc((size_t)(ns * full_dim) * sizeof(double)) : NULL;
    td_irr_dav blk[GDFT_PG_ABEL];
    memset(blk, 0, sizeof(blk));
    int status = -1;
    if (!out->energy || !out->plus || (paired && !out->minus))
        goto cleanup;

    /* Count how many of the global lowest (ns + pad) orbital gaps fall in each irrep. */
    int64_t init_want[GDFT_PG_ABEL] = { 0 };
    int64_t global_track = ns + (ns / 2 > TD_PAD ? ns / 2 : TD_PAD);
    if (global_track > full_dim)
        global_track = full_dim;
    {
        int8_t *used = calloc((size_t)full_dim, 1);
        int *pair_irr = malloc((size_t)full_dim * sizeof(int));
        if (!used || !pair_irr) {
            free(used), free(pair_irr);
            goto cleanup;
        }
        for (int r = 0; r < nirr; r++)
            for (int64_t k = 0; k < sb->dim[r]; k++)
                pair_irr[sb->idx[r][k]] = r;
        double last = 0.0;
        int64_t picked = 0;
        while (picked < full_dim) {
            int64_t best = -1;
            for (int64_t k = 0; k < full_dim; k++)
                if (!used[k] && (best < 0 || op->gaps[k] < op->gaps[best]))
                    best = k;
            if (best < 0 || (picked >= global_track && op->gaps[best] - last > TD_GUESS_TIE))
                break;
            used[best] = 1, last = op->gaps[best];
            init_want[pair_irr[best]]++;
            picked++;
        }
        free(used), free(pair_irr);
    }

    int64_t max_tot_roots = 0;
    for (int r = 0; r < nirr; r++) {
        const int64_t d = sb->dim[r];
        if (d <= 0)
            continue;
        td_irr_dav *b = &blk[r];
        b->dim = d;
        int64_t tr = init_want[r] > 0 ? init_want[r] : 1;
        if (tr > ns + 2)
            tr = ns + 2;
        if (tr > d)
            tr = d;
        b->track = tr;
        int64_t cap = tr * TD_SPAN;
        if (cap > d)
            cap = d;
        int64_t gcap = 2 * tr < cap ? 2 * tr : cap;
        b->cap = cap, b->gcap = gcap;
        b->gaps = malloc((size_t)d * sizeof(double));
        b->basis = malloc((size_t)(cap * d) * sizeof(double));
        b->img = malloc((size_t)(cap * d) * sizeof(double));
        b->imgm = paired ? malloc((size_t)(cap * d) * sizeof(double)) : NULL;
        b->energy = malloc((size_t)gcap * sizeof(double));
        b->coeff = malloc((size_t)(2 * cap * gcap) * sizeof(double));
        b->vecs = malloc((size_t)(2 * gcap * d) * sizeof(double));
        b->resid = malloc((size_t)(2 * gcap * d) * sizeof(double));
        b->corr = malloc((size_t)(2 * gcap * d) * sizeof(double));
        b->q = malloc((size_t)(4 * gcap * cap) * sizeof(double));
        b->work = malloc((size_t)(2 * gcap * d) * sizeof(double));
        b->pending = malloc((size_t)gcap);
        if (!b->gaps || !b->basis || !b->img || (paired && !b->imgm) || !b->energy || !b->coeff
            || !b->vecs || !b->resid || !b->corr || !b->q || !b->work || !b->pending)
            goto cleanup;
        for (int64_t k = 0; k < d; k++)
            b->gaps[k] = op->gaps[sb->idx[r][k]];
        /* Unit guesses on lowest gaps within this irrep */
        int8_t *u = calloc((size_t)d, 1);
        if (!u)
            goto cleanup;
        int64_t cnt = 0;
        double last_g = 0.0;
        while (cnt < gcap) {
            int64_t best = -1;
            for (int64_t k = 0; k < d; k++)
                if (!u[k] && (best < 0 || b->gaps[k] < b->gaps[best]))
                    best = k;
            if (best < 0 || (cnt >= tr && b->gaps[best] - last_g > TD_GUESS_TIE))
                break;
            u[best] = 1, last_g = b->gaps[best];
            memset(b->basis + cnt * d, 0, (size_t)d * sizeof(double));
            b->basis[cnt++ * d + best] = 1.0;
        }
        free(u);
        b->size = cnt;
        b->track = cnt;
        b->fresh = 0;
        max_tot_roots += cnt;
    }

    td_root_ref *refs = malloc((size_t)(max_tot_roots ? max_tot_roots : 1) * sizeof(*refs));
    double *glob_e = malloc((size_t)ns * sizeof(double));
    double *glob_d = malloc((size_t)ns * sizeof(double));
    if (!refs || !glob_e || !glob_d) {
        free(refs), free(glob_e), free(glob_d);
        goto cleanup;
    }

    for (int it = 0; it < maxit; it++) {
        int64_t nnew_tot = 0;
        for (int r = 0; r < nirr; r++)
            if (blk[r].dim > 0)
                nnew_tot += blk[r].size - blk[r].fresh;
        if (nnew_tot > 0) {
            const gdft_mark am = gdft_arena_mark();
            double *full_in = gdft_take((size_t)(nnew_tot * full_dim) * sizeof(double));
            double *full_sum = gdft_take((size_t)(nnew_tot * full_dim) * sizeof(double));
            double *full_diff = paired ? gdft_take((size_t)(nnew_tot * full_dim) * sizeof(double)) : NULL;
            if (!full_in || !full_sum || (paired && !full_diff)) {
                gdft_arena_free(am);
                free(refs), free(glob_e), free(glob_d);
                goto cleanup;
            }
            int64_t off = 0;
            for (int r = 0; r < nirr; r++) {
                td_irr_dav *b = &blk[r];
                const int64_t nn = b->size - b->fresh;
                if (b->dim > 0 && nn > 0) {
                    gdft_dav_scatter(nn, b->dim, full_dim, sb->idx[r], b->basis + b->fresh * b->dim, full_in + off * full_dim);
                    off += nn;
                }
            }
            if (td_apply(op, nnew_tot, full_in, triplet, paired, full_sum, full_diff)) {
                gdft_arena_free(am);
                free(refs), free(glob_e), free(glob_d);
                goto cleanup;
            }
            off = 0;
            for (int r = 0; r < nirr; r++) {
                td_irr_dav *b = &blk[r];
                const int64_t nn = b->size - b->fresh;
                if (b->dim > 0 && nn > 0) {
                    gdft_dav_gather(nn, b->dim, full_dim, sb->idx[r], full_sum + off * full_dim, b->img + b->fresh * b->dim);
                    if (paired)
                        gdft_dav_gather(nn, b->dim, full_dim, sb->idx[r], full_diff + off * full_dim, b->imgm + b->fresh * b->dim);
                    b->fresh = b->size;
                    off += nn;
                }
            }
            gdft_arena_free(am);
        }

        int64_t nref = 0;
        int64_t sum_size = 0, sum_cap = 0;
        for (int r = 0; r < nirr; r++) {
            td_irr_dav *b = &blk[r];
            if (b->dim <= 0 || b->size <= 0)
                continue;
            sum_size += b->size, sum_cap += b->cap;
            double *plus = b->vecs, *minus = b->vecs + b->gcap * b->dim;
            double *res_p = b->resid, *res_m = b->resid + b->gcap * b->dim;
            double *c_plus = b->coeff, *c_minus = b->coeff + b->cap * b->gcap;
            if (paired ? gdft_dav_rpa(bl, b->size, b->dim, b->track, nthreads, b->basis, b->img, b->imgm,
                             b->energy, c_plus, c_minus, plus, minus, res_p, res_m)
                       : gdft_dav_tda(bl, b->size, b->dim, b->track, nthreads, b->basis, b->img,
                             b->energy, c_plus, plus, res_p)) {
                free(refs), free(glob_e), free(glob_d);
                goto cleanup;
            }
            memset(b->pending, 0, (size_t)b->gcap);
            for (int64_t s = 0; s < b->track; s++) {
                double worst = gdft_scf_max_f(b->dim, res_p + s * b->dim);
                double norm = 0.0;
                const double *restrict rp = res_p + s * b->dim;
                for (int64_t k = 0; k < b->dim; k++)
                    norm += rp[k] * rp[k];
                if (paired) {
                    worst = fmax(worst, gdft_scf_max_f(b->dim, res_m + s * b->dim));
                    const double *restrict rm = res_m + s * b->dim;
                    for (int64_t k = 0; k < b->dim; k++)
                        norm += rm[k] * rm[k];
                }
                refs[nref++] = (td_root_ref) { b->energy[s], worst, sqrt(norm), r, s };
            }
        }
        qsort(refs, (size_t)nref, sizeof(*refs), cmp_root_ref);
        const double e_cut = refs[ns - 1].e;
        int open = 0, probe = 0;
        for (int64_t i = 0; i < nref; i++) {
            td_irr_dav *b = &blk[refs[i].r];
            if (i < ns) {
                glob_e[i] = refs[i].e;
                glob_d[i] = refs[i].worst;
                const int8_t pend = (refs[i].worst > resid_tol && b->size < b->dim) ? 1 : 0;
                b->pending[refs[i].s] = pend;
                open += refs[i].worst > resid_tol;
            } else {
                const int8_t pend = (refs[i].worst > TD_PROBE && refs[i].e - refs[i].norm < e_cut && b->size < b->dim) ? 1 : 0;
                b->pending[refs[i].s] = pend;
                probe += pend;
            }
        }
        out->unconv = open;
        if (op->job->on_td) {
            const gdft_td_iter info = { .mult = triplet ? 3 : 1, .iter = it + 1, .dim = sum_size, .nnew = nnew_tot,
                .cap = sum_cap, .npair = full_dim, .nroot = (int)ns, .ha = glob_e, .delta = glob_d,
                .tol = resid_tol, .done = !open && !probe };
            op->job->on_td(op->job->td_ctx, &info);
        }
        if (!open && !probe)
            break;
        int64_t added_any = 0;
        for (int r = 0; r < nirr; r++) {
            td_irr_dav *b = &blk[r];
            if (b->dim <= 0 || b->size >= b->dim)
                continue;
            int has_p = 0;
            for (int64_t s = 0; s < b->track; s++)
                has_p |= b->pending[s];
            if (!has_p)
                continue;
            double *res_p = b->resid, *res_m = b->resid + b->gcap * b->dim;
            double *c_plus = b->coeff, *c_minus = b->coeff + b->cap * b->gcap;
            int64_t ncorr = 0, nadd = 0;
            gdft_dav_corr(b->track, b->dim, paired, nthreads, 0.1, b->energy, b->pending, b->gaps,
                res_p, paired ? res_m : NULL, b->corr, &ncorr);
            if (!ncorr)
                continue;
            if (b->size + ncorr > b->cap && b->cap < b->dim) {
                int64_t m = 0, kept = 0;
                for (int side = 0; side < (paired ? 2 : 1); side++)
                    for (int64_t s = 0; s < b->track; s++, m++)
                        for (int64_t j = 0; j < b->size; j++)
                            b->q[m * b->size + j] = (side ? c_minus : c_plus)[j * b->track + s];
                double *kq = b->q + 2 * b->gcap * b->cap;
                if (gdft_dav_orth(bl, m, 0, b->size, nthreads, TD_ORTH, b->q, NULL, kq, &kept)) {
                    free(refs), free(glob_e), free(glob_d);
                    goto cleanup;
                }
                rotate_rows(bl, kq, kept, b->size, b->dim, b->basis, b->work);
                rotate_rows(bl, kq, kept, b->size, b->dim, b->img, b->work);
                if (paired)
                    rotate_rows(bl, kq, kept, b->size, b->dim, b->imgm, b->work);
                b->size = b->fresh = kept;
            }
            if (gdft_dav_orth(bl, ncorr, b->size, b->dim, nthreads, TD_ORTH, b->corr, b->basis, b->work, &nadd)) {
                free(refs), free(glob_e), free(glob_d);
                goto cleanup;
            }
            if (nadd > b->cap - b->size)
                nadd = b->cap - b->size;
            if (nadd > 0) {
                memcpy(b->basis + b->size * b->dim, b->work, (size_t)(nadd * b->dim) * sizeof(double));
                b->size += nadd;
                added_any += nadd;
            }
        }
        if (!added_any)
            break;
    }

    out->cnt = ns;
    for (int64_t i = 0; i < ns; i++) {
        const int r = refs[i].r;
        const int64_t s = refs[i].s;
        td_irr_dav *b = &blk[r];
        out->energy[i] = refs[i].e;
        gdft_dav_scatter(1, b->dim, full_dim, sb->idx[r], b->vecs + s * b->dim, out->plus + i * full_dim);
        if (paired)
            gdft_dav_scatter(1, b->dim, full_dim, sb->idx[r], b->vecs + (b->gcap + s) * b->dim,
                out->minus + i * full_dim);
    }
    free(refs), free(glob_e), free(glob_d);
    status = 0;
cleanup:
    for (int r = 0; r < GDFT_PG_ABEL; r++) {
        free(blk[r].gaps), free(blk[r].basis), free(blk[r].img), free(blk[r].imgm);
        free(blk[r].energy), free(blk[r].coeff), free(blk[r].vecs), free(blk[r].resid);
        free(blk[r].corr), free(blk[r].q), free(blk[r].work), free(blk[r].pending);
    }
    return status;
}

/* rotatory strength of one a.u. of <0|r|n> . <0|r x nabla|n> / 2 in 1e-40 erg esu cm / gauss */
static const double ROT_CGS = 235.7218;

/* <0|O|n> for the three components of an AO operator: X+Y amplitudes for hermitian ones, X-Y for the others */
static int contract3(const td_op *op, const double *ints, int trans, int64_t cnt, const double *amps, double *out) {
    return gdft_exg_tmom(op->job->bl, op->n, op->o, op->v, cnt, op->nthreads, op->occ, op->virt, ints, trans, amps,
        (double)M_SQRT2, out);
}

static void state_stren(gdft_state *st) {
    double len2 = 0.0, vel2 = 0.0, mag2 = 0.0, dot = 0.0;
    const double w = (double)st->ha;
    for (int k = 0; k < 3; k++) {
        len2 += st->dip[k] * st->dip[k];
        vel2 += st->vel[k] * st->vel[k];
        mag2 += st->mag[k] * st->mag[k];
        dot += st->vel[k] * st->mag[k];
        st->rot_len[k] = 3.0 * ROT_CGS * st->dip[k] * st->mag[k];
        st->rot_vel[k] = w > 0.0 ? 3.0 * ROT_CGS * st->vel[k] * st->mag[k] / w : 0.0;
    }
    st->osc = (2.0 / 3.0) * w * len2;
    st->oscv = w > 0.0 ? (2.0 / 3.0) * vel2 / w : 0.0;
    const double norm = sqrt(vel2 * mag2);
    const double cosine = norm > 1e-8 ? fmax(-1.0, fmin(1.0, dot / norm)) : 0.0;
    st->em_angle = acos(cosine) * (double)(180.0 / M_PI);
}

/* transition moments of the singlet states, with the origin at the center of nuclear charge */
static void state_moms(const td_op *op, const td_roots *r, gdft_state *const *states) {
    const gdft_job *job = op->job;
    const gdft_mol *m = op->m;
    if (!job->ci->r || !r->cnt)
        return;
    const int64_t n = op->n, nn = n * n, cnt = r->cnt;
    const int chiral = job->ci->irp && job->ci->rxp;
    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env)
        return;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    double total = 0.0, ctr[3] = { 0.0, 0.0, 0.0 };
    for (int a = 0; a < m->natm; a++) {
        total += m->zval[a];
        for (int k = 0; k < 3; k++)
            ctr[k] += m->zval[a] * m->xyz_d[3 * a + k];
    }
    /* libcint reads the common origin at env[1..3] */
    for (int k = 0; k < 3; k++)
        env[1 + k] = ctr[k] / total;
    double *dip = gdft_vec_ints(job->ci->r, m, env, 3, op->nthreads);
    double *nabla = gdft_vec_ints(job->ci->ipovlp, m, env, 3, op->nthreads);
    double *rxp = chiral ? gdft_vec_ints(job->ci->rxp, m, env, 3, op->nthreads) : NULL;
    double *irp = chiral ? gdft_vec_ints(job->ci->irp, m, env, 9, op->nthreads) : NULL;
    double *sym = malloc((size_t)(6 * nn) * sizeof(double));
    double *mom = calloc((size_t)(15 * cnt), sizeof(double));
    const double *minus = r->minus ? r->minus : r->plus;
    int ok = dip && nabla && sym && mom && (!chiral || (rxp && irp));
    /* <i|nabla a> is the transpose of the bra derivative <nabla i|a> */
    ok = ok && !contract3(op, dip, 0, cnt, r->plus, mom) && !contract3(op, nabla, 1, cnt, minus, mom + 3 * cnt);
    if (ok && chiral) {
        static const int PAIR[6][2] = { { 0, 0 }, { 1, 1 }, { 2, 2 }, { 0, 1 }, { 0, 2 }, { 1, 2 } };
        for (int c = 0; c < 6; c++) {
            const double *ab = irp + (3 * PAIR[c][0] + PAIR[c][1]) * nn, *ba = irp + (3 * PAIR[c][1] + PAIR[c][0]) * nn;
            for (int64_t e = 0; e < nn; e++)
                sym[c * nn + e] = ab[e] + ba[e];
        }
        ok = !contract3(op, rxp, 0, cnt, minus, mom + 6 * cnt) && !contract3(op, sym, 0, cnt, minus, mom + 9 * cnt) && !contract3(op, sym + 3 * nn, 0, cnt, minus, mom + 12 * cnt);
    }
    for (int64_t s = 0; s < cnt && ok; s++) {
        gdft_state *st = states[s];
        if (!st)
            continue;
        for (int k = 0; k < 3; k++) {
            st->dip[k] = mom[3 * s + k], st->vel[k] = mom[3 * (cnt + s) + k];
            st->mag[k] = mom[3 * (2 * cnt + s) + k];
            st->quad[k] = mom[3 * (3 * cnt + s) + k], st->quad[3 + k] = mom[3 * (4 * cnt + s) + k];
        }
        state_stren(st);
    }
    free(env), free(dip), free(nabla), free(rxp), free(irp), free(sym), free(mom);
}

static void state_lbls(const td_op *op, const td_roots *r, gdft_state *const *states) {
    char (*names)[8] = calloc((size_t)(r->cnt ? r->cnt : 1), sizeof(*names));
    if (!names)
        return;
    if (r->cnt && !gdft_sym_lbls(op->m, op->job->bl, op->occ, op->virt, op->o, op->v, r->cnt, r->plus, op->nthreads, names))
        for (int64_t s = 0; s < r->cnt; s++)
            if (states[s])
                memcpy(states[s]->sym, names[s], sizeof(*names));
    free(names);
}

/* the Z-vector and the densities of a frozen-core gradient span every occupied orbital, so the amplitudes are
 * padded with empty core rows */
static int core_grad(const td_op *op, const double *x, const double *y, int triplet, int paired, double *grad) {
    const int64_t core = op->job->nfrozen, dim = (core + op->o) * op->v, at = core * op->v;
    td_op full;
    double *wide = calloc((size_t)(2 * dim), sizeof(double));
    int status = !wide || td_op_init(&full, op->w, op->job, op->m, op->grid, op->cap, 0);
    if (!status) {
        full.core = core;
        memcpy(wide + at, x, (size_t)(op->o * op->v) * sizeof(double));
        memcpy(wide + dim + at, y, (size_t)(op->o * op->v) * sizeof(double));
        status = td_grad(&full, wide, wide + dim, triplet, paired, grad);
    }
    if (wide)
        td_op_free(&full);
    free(wide);
    return status;
}

/* gradient of the root's excitation energy, added to the ground-state gradient already in res->grad */
static int root_grad(td_op *op, int paired, const td_roots *r, int64_t at, int triplet, gdft_res *res) {
    const int64_t dim = op->o * op->v;
    double *x = malloc((size_t)(2 * dim) * sizeof(double));
    if (!x)
        return -1;
    double *y = x + dim;
    const double *plus = r->plus + at * dim, *minus = paired ? r->minus + at * dim : plus;
    for (int64_t k = 0; k < dim; k++)
        x[k] = 0.5 * (plus[k] + minus[k]), y[k] = 0.5 * (plus[k] - minus[k]);
    const int status = op->job->nfrozen ? core_grad(op, x, y, triplet, paired, res->grad)
                                        : td_grad(op, x, y, triplet, paired, res->grad);
    free(x);
    return status;
}

static int td_solve_op(td_op *op, const gdft_job *job, int64_t core, int paired, gdft_res *res) {
    const int64_t o = op->o, v = op->v, dim = o * v;
    int64_t want = job->nstates > 0 ? job->nstates : GDFT_NSTATES;
    if (job->root > want)
        want = job->root;
    const int use_sym = op->sym_blk.nirr > 1;
    td_roots roots[2] = { { 0 }, { 0 } };
    int status = 0;
    for (int mult = 0; mult < 2 && !status; mult++) {
        if (job->mult != GDFT_BOTH && (int)job->mult != mult)
            continue;
        status = use_sym ? davidson_sym(op, &op->sym_blk, want, mult, paired, &roots[mult])
                         : davidson(op, want, mult, paired, &roots[mult]);
    }
    if (!status) {
        /* both multiplicities are listed together by energy */
        int64_t at[2] = { 0, 0 }, total = roots[0].cnt + roots[1].cnt, kept = 0;
        gdft_state **slot = calloc((size_t)(2 * (total ? total : 1)), sizeof(*slot));
        if (!slot)
            status = -1;
        for (int64_t s = 0; s < total && !status; s++) {
            const int mult = at[0] >= roots[0].cnt || (at[1] < roots[1].cnt && roots[1].energy[at[1]] < roots[0].energy[at[0]]);
            const int64_t r = at[mult]++;
            if (!res->states || kept >= res->state_cap)
                continue;
            gdft_state *st = &res->states[kept++];
            memset(st, 0, sizeof(*st));
            st->em_angle = 90.0;
            snprintf(st->sym, sizeof(st->sym), "?Sym");
            st->ha = (double)roots[mult].energy[r];
            st->mult = mult ? 3 : 1;
            slot[mult * total + r] = st;
            const double cut = job->td_print_cut > 0.0 ? job->td_print_cut : GDFT_EXC_CUT;
            list_pairs(core, o, v, roots[mult].plus + r * dim, paired ? roots[mult].minus + r * dim : NULL, cut, st);
        }
        if (!status) {
            res->n_ex = (int)kept;
            res->td_unconv = roots[0].unconv + roots[1].unconv;
            res->has_osc = job->ci->r != 0;
            state_moms(op, &roots[0], slot);
            for (int mult = 0; mult < 2 && !job->nosymm; mult++)
                state_lbls(op, &roots[mult], slot + mult * total);
        }
        free(slot);
    }
    if (!status && job->root > 0) {
        /* the root counts through both multiplicities in energy order */
        int64_t at[2] = { 0, 0 }, total = roots[0].cnt + roots[1].cnt;
        int mult = 0;
        status = job->root > total;
        for (int s = 0; s < job->root && !status; s++) {
            mult = at[0] >= roots[0].cnt || (at[1] < roots[1].cnt && roots[1].energy[at[1]] < roots[0].energy[at[0]]);
            at[mult]++;
        }
        if (!status) {
            res->energy_root = res->energy + (double)roots[mult].energy[at[mult] - 1];
            if (res->grad && !res->td_unconv && !op->is_ris)
                status = root_grad(op, paired, &roots[mult], at[mult] - 1, mult, res);
        }
    }
    for (int mult = 0; mult < 2; mult++)
        free(roots[mult].energy), free(roots[mult].plus), free(roots[mult].minus);
    return status;
}

int gdft_td_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int paired,
    gdft_res *res) {
    GDFT_SPAN_FN("drv");
    const char *ris_env = getenv("GDFT_TD_RIS");
    if (ris_env && ris_env[0] == '1')
        return gdft_td_ris_wfn(w, job, m, paired, res);
    const int64_t core = job->nfrozen, o = m->nocc - core, v = w->nmo - m->nocc;
    td_op op;
    int status = core >= 0 && o > 0 && v > 0 ? td_op_init(&op, w, job, m, grid, TD_OPCAP, core) : -1;
    if (!status)
        status = td_solve_op(&op, job, core, paired, res);
    if (core >= 0 && o > 0 && v > 0)
        td_op_free(&op);
    return status;
}

int gdft_td_ris_wfn(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int paired, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    const int64_t core = job->nfrozen, o = m->nocc - core, v = w->nmo - m->nocc;
    td_op op;
    int status = core >= 0 && o > 0 && v > 0 ? td_op_init_ris(&op, w, job, m, TD_OPCAP, core) : -1;
    if (!status)
        status = td_solve_op(&op, job, core, paired, res);
    if (core >= 0 && o > 0 && v > 0)
        td_op_free(&op);
    return status;
}

int gdft_td_ris_run(const gdft_job *job, int paired, gdft_res *res) {
    GDFT_SPAN_FN("drv");
    if (!job || !res || !job->func || !job->bl || !job->ci || job->unres)
        return -1;
    gdft_mol m = { 0 };
    gdft_grid grid = { 0 };
    gdft_wfn w = { 0 };
    double mark = now_sec();
    int status = gdft_mol_init(&m, job);
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, &m, job, 1, job->nthreads);
    if (!status)
        status = gdft_scf_run(&w, job, &m, job->func->is_dft ? &grid : NULL, NULL, 1, res, &mark);
    if (!status && !res->scf_unconv)
        status = gdft_td_ris_wfn(&w, job, &m, paired, res);
    gdft_wfn_free(&w, job);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&m);
    return status;
}

/* Excited-state Hessian for GDFT_FREQ with job->root > 0: analytic ground-state Hessian + excitation-energy
 * Hessian from analytic td_grad differentiation. */
int gdft_td_hess(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    gdft_freq *freq) {
    GDFT_SPAN_FN("excited");
    (void)grid;
    const int natm = m->natm, nx = 3 * natm;
    const double h = 1e-4;
    const size_t wlen = (size_t)w->n * (size_t)w->n;
    double *wbuf = malloc((wlen ? wlen : 1) * sizeof(double));
    double *gp = malloc((size_t)nx * sizeof(double));
    double *gm = malloc((size_t)nx * sizeof(double));
    double *dh = calloc((size_t)(nx * nx), sizeof(double));
    double *dd = calloc((size_t)(3 * nx), sizeof(double));
    double *xyz = malloc((size_t)nx * sizeof(double));
    if (!wbuf || !gp || !gm || !dh || !dd || !xyz) {
        free(wbuf), free(gp), free(gm), free(dh), free(dd), free(xyz);
        return -1;
    }
    gdft_pg_orb pgo = { 0 };
    const int use_sym = !job->nosymm && gdft_pg_orbits(m->natm, m->z, m->xyz_f, job->bl, GDFT_PG_TOL, &pgo) == 0 && pgo.nu < m->natm;
    const int nxu = use_sym ? (int)pgo.nx_u : nx;
    double *dh_u = use_sym ? calloc((size_t)(nxu * nx), sizeof(double)) : NULL;
    double *dd_u = use_sym ? calloc((size_t)(3 * nxu), sizeof(double)) : NULL;
    memcpy(xyz, m->xyz_d, (size_t)nx * sizeof(double));
    int status = (use_sym && (!dh_u || !dd_u)) ? -1 : 0;
    for (int xu = 0; xu < nxu && !status; xu++) {
        const int x = use_sym ? (int)pgo.u_map[xu] : xu;
        double dp_ex[3] = { 0.0, 0.0, 0.0 }, dm_ex[3] = { 0.0, 0.0, 0.0 };
        for (int sgn = -1; sgn <= 1 && !status; sgn += 2) {
            const double x0 = xyz[x];
            xyz[x] = x0 + (double)sgn * h;
            gdft_mol dm = { 0 };
            gdft_wfn dw = { 0 };
            gdft_grid dg = { 0 };
            gdft_job dj = *job;
            dj.xyz = xyz;
            dj.nosymm = 1;
            status = gdft_mol_init(&dm, &dj);
            if (!status && job->func->is_dft)
                gdft_grid_init_job(&dg, &dm, &dj, 1, dj.nthreads);
            memcpy(wbuf, w->D, wlen * sizeof(double));
            gdft_warm warm = { .dens = wbuf, .size = (int64_t)wlen };
            gdft_res dr = { .grad = sgn > 0 ? gp : gm };
            dr.state_cap = job->nstates > 0 ? job->nstates : GDFT_NSTATES;
            if (job->root > dr.state_cap)
                dr.state_cap = job->root;
            dr.states = calloc((size_t)dr.state_cap, sizeof(*dr.states));
            if (!dr.states)
                status = -1;
            double mark = 0.0;
            if (!status)
                status = gdft_scf_run(&dw, &dj, &dm, job->func->is_dft ? &dg : NULL, &warm, 0, &dr, &mark);
            if (!status && dr.scf_unconv)
                status = -1;
            if (!status)
                status = gdft_grad_run(&dw, &dj, &dm, job->func->is_dft ? &dg : NULL, &dr, &mark);
            double *g0 = malloc((size_t)nx * sizeof(double));
            if (!g0)
                status = -1;
            if (!status) {
                memcpy(g0, dr.grad, (size_t)nx * sizeof(double));
                memset(dr.grad, 0, (size_t)nx * sizeof(double));
                status = gdft_td_run(&dw, &dj, &dm, job->func->is_dft ? &dg : NULL, !dj.root_tda, &dr);
            }
            if (!status) {
                double *gt = sgn > 0 ? gp : gm;
                for (int y = 0; y < nx; y++)
                    gt[y] -= g0[y];
                if (job->root - 1 < dr.n_ex) {
                    double *dvec = sgn > 0 ? dp_ex : dm_ex;
                    for (int k = 0; k < 3; k++)
                        dvec[k] = (double)dr.states[job->root - 1].dip[k];
                }
            }
            free(g0);
            free(dr.states);
            gdft_wfn_free(&dw, &dj);
            if (job->func->is_dft)
                gdft_grid_free(&dg);
            gdft_mol_free(&dm);
            xyz[x] = x0;
        }
        if (!status) {
            const double inv = 0.5 / h;
            double *dh_row = use_sym ? dh_u + xu * nx : dh + x * nx;
            double *dd_row = use_sym ? dd_u + 3 * xu : dd + 3 * x;
            for (int y = 0; y < nx; y++)
                dh_row[y] = inv * (gp[y] - gm[y]);
            for (int k = 0; k < 3; k++)
                dd_row[k] = inv * (dp_ex[k] - dm_ex[k]);
        }
    }
    if (!status && use_sym) {
        for (int A = 0; A < natm; A++) {
            const int u = pgo.atm_orbit[A], g = pgo.atm_g[A];
            const double *R = pgo.r_mat + g * 9;
            for (int B = 0; B < natm; B++) {
                int Bp = 0;
                for (int t2 = 0; t2 < natm; t2++)
                    if (pgo.perm[g * natm + t2] == B) {
                        Bp = t2;
                        break;
                    }
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        double sum = 0.0;
                        for (int c = 0; c < 3; c++)
                            for (int d2 = 0; d2 < 3; d2++)
                                sum += (double)R[a * 3 + c] * dh_u[(3 * u + c) * nx + 3 * Bp + d2] * (double)R[b * 3 + d2];
                        dh[(3 * A + a) * nx + 3 * B + b] = sum;
                    }
            }
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    double sum = 0.0;
                    for (int c = 0; c < 3; c++)
                        for (int d2 = 0; d2 < 3; d2++)
                            sum += (double)R[a * 3 + c] * dd_u[3 * (3 * u + c) + d2] * (double)R[b * 3 + d2];
                    dd[3 * (3 * A + a) + b] = sum;
                }
        }
    }
    if (!status) {
        for (int x = 0; x < nx; x++)
            for (int y = 0; y < nx; y++)
                freq->hess[x * nx + y] += 0.5 * (dh[x * nx + y] + dh[y * nx + x]);
        for (int e = 0; e < 3 * nx; e++)
            freq->dipd[e] += dd[e];
    }
    gdft_pg_orbits_free(&pgo);
    free(dh_u), free(dd_u);
    free(wbuf), free(gp), free(gm), free(dh), free(dd), free(xyz);
    return status;
}
