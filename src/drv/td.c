/* Block Davidson for singlet and triplet TDA and TD roots of a closed-shell wave function, their transition moments,
 * oscillator strengths and leading orbital pairs. */
#include "td.h"

/* Davidson limits: subspace vectors per tracked root before a restart, iterations, and largest residual element at
 * convergence (strengths need tighter roots than energies, which are second order in the residual). Extra tracked
 * roots beyond the requested ones keep states of a symmetry missed by the guess from being skipped. */
enum { TD_SPAN = 8, TD_MAXIT = 80, TD_PAD = 4, TD_OPCAP = 32 };
static const float TD_RESID = 2e-5f;
/* residual below which an extra tracked root is trusted to lie where it is */
static const float TD_PROBE = 2e-3f;
static const float TD_GUESS_TIE = 1e-4f;
static const float TD_ORTH = 1e-5f;

/* AO integrals of a vector operator in float32 for the moment kernel; the libcint buffer is double */
static float *vector_ints(int64_t fn, const gdft_mol *m, double *env, int comp, int nthreads) {
    const int64_t n = m->nao, len = (int64_t)comp * n * n;
    const int64_t shs[2] = {0, m->nbas};
    const int64_t wsize = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, env);
    double *wide = calloc((size_t)len, sizeof(double));
    float *out = malloc((size_t)len * sizeof(float));
    if (wide && out) {
        gdft_int_mat(fn, 0, wsize, wide, m->ao_offs, shs, shs, 0, comp, n, n, m->atm, m->natm, m->bas, m->nbas, env,
                     nthreads);
        for (int64_t i = 0; i < len; i++) out[i] = (float)wide[i];
    } else {
        free(out);
        out = NULL;
    }
    free(wide);
    return out;
}

/* orbital pairs above the cut, X first and Y second, in orbital order */
static void list_pairs(int64_t o, int64_t v, const float *sum, const float *diff, gdft_state *state) {
    state->ncont = 0;
    for (int deexc = 0; deexc < (diff ? 2 : 1); deexc++)
        for (int64_t k = 0; k < o * v && state->ncont < GDFT_NCONT; k++) {
            /* X = (plus + minus) / 2 and Y = (plus - minus) / 2; TDA has X only */
            const float amp = !diff ? sum[k] : 0.5f * (deexc ? sum[k] - diff[k] : sum[k] + diff[k]);
            const float c = amp * (float)M_SQRT1_2;
            if (fabsf(c) > GDFT_EXC_CUT)
                state->cont[state->ncont++] = (gdft_excont){(int32_t)(k / v), (int32_t)(o + k % v), deexc, c};
        }
}

/* roots of one spin multiplicity: values and X+Y (plus) and X-Y (minus) rows; TDA keeps X in plus */
typedef struct {
    int64_t cnt;
    float *energy, *plus, *minus;
    int unconv;
} td_roots;

/* unit guesses on the lowest orbital gaps, degenerate partners included */
static int64_t guess_vectors(const td_op *op, int64_t want, int64_t cap, float *basis) {
    const int64_t dim = op->o * op->v;
    int8_t *used = calloc((size_t)dim, 1);
    if (!used) return 0;
    int64_t cnt = 0;
    float last = 0.0f;
    while (cnt < cap) {
        int64_t best = -1;
        for (int64_t k = 0; k < dim; k++)
            if (!used[k] && (best < 0 || op->gaps[k] < op->gaps[best])) best = k;
        if (best < 0 || (cnt >= want && op->gaps[best] - last > TD_GUESS_TIE)) break;
        used[best] = 1, last = op->gaps[best];
        memset(basis + cnt * dim, 0, (size_t)dim * sizeof(float));
        basis[cnt++ * dim + best] = 1.0f;
    }
    free(used);
    return cnt;
}

/* basis and images replaced by their combinations q (k, size) */
static void rotate_rows(const gdft_blas *bl, const float *q, int64_t k, int64_t size, int64_t dim, float *rows,
                        float *work) {
    bl->sgemm(101, 111, 111, k, dim, size, 1.0f, q, size, rows, dim, 0.0f, work, dim);
    memcpy(rows, work, (size_t)(k * dim) * sizeof(float));
}

static int davidson(td_op *op, int64_t want, int triplet, int paired, td_roots *out) {
    GDFT_SPAN_FN("excited");
    GDFT_SPAN_N("nstates", want);
    const gdft_blas *bl = op->job->bl;
    const int nthreads = op->nthreads;
    const int64_t dim = op->o * op->v;
    const int64_t ns = want < dim ? want : dim;
    int64_t track = ns + (ns / 2 > TD_PAD ? ns / 2 : TD_PAD);
    if (track > dim) track = dim;
    int64_t cap = track * TD_SPAN;
    if (cap > dim) cap = dim;
    int64_t gcap = 2 * track < cap ? 2 * track : cap;
    float *basis = malloc((size_t)(cap * dim) * sizeof(float));
    float *img = malloc((size_t)(cap * dim) * sizeof(float));
    float *imgm = paired ? malloc((size_t)(cap * dim) * sizeof(float)) : NULL;
    float *energy = malloc((size_t)gcap * sizeof(float));
    float *coeff = malloc((size_t)(2 * cap * gcap) * sizeof(float));
    float *vecs = malloc((size_t)(2 * gcap * dim) * sizeof(float));
    float *resid = malloc((size_t)(2 * gcap * dim) * sizeof(float));
    float *corr = malloc((size_t)(2 * gcap * dim) * sizeof(float));
    float *q = malloc((size_t)(4 * gcap * cap) * sizeof(float));
    float *work = malloc((size_t)(2 * gcap * dim) * sizeof(float));
    int8_t *pending = malloc((size_t)gcap);
    out->energy = malloc((size_t)ns * sizeof(float));
    out->plus = malloc((size_t)(ns * dim) * sizeof(float));
    out->minus = paired ? malloc((size_t)(ns * dim) * sizeof(float)) : NULL;
    int status = -1;
    if (!basis || !img || (paired && !imgm) || !energy || !coeff || !vecs || !resid || !corr || !q || !work ||
        !pending || !out->energy || !out->plus || (paired && !out->minus))
        goto done;
    int64_t size = guess_vectors(op, track, gcap, basis), fresh = 0;
    if (!size) goto done;
    track = size;
    float *plus = vecs, *minus = vecs + gcap * dim, *res_p = resid, *res_m = resid + gcap * dim;
    float *c_plus = coeff, *c_minus = coeff + cap * gcap;
    for (int it = 0; it < TD_MAXIT; it++) {
        if (size > fresh && td_apply(op, size - fresh, basis + fresh * dim, triplet, paired, img + fresh * dim,
                                     paired ? imgm + fresh * dim : NULL))
            goto done;
        fresh = size;
        if (paired ? gdft_dav_rpa(bl, size, dim, track, nthreads, basis, img, imgm, energy, c_plus, c_minus, plus,
                                  minus, res_p, res_m)
                   : gdft_dav_tda(bl, size, dim, track, nthreads, basis, img, energy, c_plus, plus, res_p))
            goto done;
        /* converged roots are locked: they receive no further correction */
        int open = 0;
        for (int64_t s = 0; s < ns; s++) {
            float worst = gdft_scf_max_f(dim, res_p + s * dim);
            if (paired) worst = fmaxf(worst, gdft_scf_max_f(dim, res_m + s * dim));
            pending[s] = worst > TD_RESID;
            open += pending[s];
        }
        out->unconv = open;
        /* a tracked root above the requested ones can still belong below them: refine it while its residual norm
         * reaches down to the highest requested value */
        int probe = 0;
        for (int64_t s = ns; s < track; s++) {
            float worst = gdft_scf_max_f(dim, res_p + s * dim);
            double norm = 0.0;
            for (int64_t k = 0; k < dim; k++) norm += (double)res_p[s * dim + k] * res_p[s * dim + k];
            if (paired) {
                worst = fmaxf(worst, gdft_scf_max_f(dim, res_m + s * dim));
                for (int64_t k = 0; k < dim; k++) norm += (double)res_m[s * dim + k] * res_m[s * dim + k];
            }
            pending[s] = worst > TD_PROBE && energy[s] - (float)sqrt(norm) < energy[ns - 1];
            probe += pending[s];
        }
        if ((!open && !probe) || size >= dim) break;
        int64_t ncorr = 0, nadd = 0;
        gdft_dav_corr(track, dim, paired, nthreads, 0.1f, energy, pending, op->gaps, res_p, paired ? res_m : NULL, corr,
                      &ncorr);
        if (!ncorr) break;
        if (size + ncorr > cap && cap < dim) {
            /* thick restart on the Ritz vectors; their images follow linearly, without new response builds */
            int64_t m = 0, kept = 0;
            for (int side = 0; side < (paired ? 2 : 1); side++)
                for (int64_t s = 0; s < track; s++, m++)
                    for (int64_t r = 0; r < size; r++) q[m * size + r] = (side ? c_minus : c_plus)[r * track + s];
            float *kq = q + 2 * gcap * cap;
            if (gdft_dav_orth(bl, m, 0, size, nthreads, TD_ORTH, q, NULL, kq, &kept)) goto done;
            rotate_rows(bl, kq, kept, size, dim, basis, work);
            rotate_rows(bl, kq, kept, size, dim, img, work);
            if (paired) rotate_rows(bl, kq, kept, size, dim, imgm, work);
            size = fresh = kept;
        }
        if (gdft_dav_orth(bl, ncorr, size, dim, nthreads, TD_ORTH, corr, basis, work, &nadd)) goto done;
        if (nadd > cap - size) nadd = cap - size;
        if (!nadd) break;
        memcpy(basis + size * dim, work, (size_t)(nadd * dim) * sizeof(float));
        size += nadd;
    }
    out->cnt = ns;
    memcpy(out->energy, energy, (size_t)ns * sizeof(float));
    memcpy(out->plus, plus, (size_t)(ns * dim) * sizeof(float));
    if (paired) memcpy(out->minus, minus, (size_t)(ns * dim) * sizeof(float));
    status = 0;
done:
    free(basis), free(img), free(imgm), free(energy), free(coeff), free(vecs), free(resid), free(corr), free(q);
    free(work), free(pending);
    return status;
}

/* transition dipoles and oscillator strengths of the singlet states */
static void state_moments(const td_op *op, int paired, const td_roots *r, gdft_state *const *states) {
    const gdft_job *job = op->job;
    const gdft_mol *m = op->m;
    if (!job->ci->r || !r->cnt) return;
    const int64_t n = op->n, o = op->o, v = op->v, cnt = r->cnt;
    float *dip = vector_ints(job->ci->r, m, m->env, 3, op->nthreads);
    float *nabla = vector_ints(job->ci->ipovlp, m, m->env, 3, op->nthreads);
    float *mom = malloc((size_t)(6 * cnt) * sizeof(float));
    const float scl = (float)M_SQRT2;
    const float *minus = r->minus ? r->minus : r->plus;
    (void)paired;
    if (dip && nabla && mom &&
        !gdft_exg_tmom(job->bl, n, o, v, cnt, op->nthreads, op->occ, op->virt, dip, 0, r->plus, scl, mom) &&
        /* <i|nabla a> is the transpose of the bra derivative <nabla i|a> */
        !gdft_exg_tmom(job->bl, n, o, v, cnt, op->nthreads, op->occ, op->virt, nabla, 1, minus, scl, mom + 3 * cnt))
        for (int64_t s = 0; s < cnt; s++) {
            gdft_state *st = states[s];
            if (!st) continue;
            float len2 = 0.0f, vel2 = 0.0f;
            for (int k = 0; k < 3; k++) {
                st->dip[k] = mom[3 * s + k], st->vel[k] = mom[3 * (cnt + s) + k];
                len2 += st->dip[k] * st->dip[k];
                vel2 += st->vel[k] * st->vel[k];
            }
            st->osc = (2.0f / 3.0f) * (float)st->ha * len2;
            st->oscv = st->ha > 0.0 ? (2.0f / 3.0f) * vel2 / (float)st->ha : 0.0f;
        }
    free(dip), free(nabla), free(mom);
}

/* gradient of the root's excitation energy, added to the ground-state gradient already in res->grad */
static int root_gradient(td_op *op, int paired, const td_roots *r, int64_t at, int triplet, gdft_res *res) {
    const int64_t dim = op->o * op->v;
    float *x = malloc((size_t)(2 * dim) * sizeof(float));
    if (!x) return -1;
    float *y = x + dim;
    const float *plus = r->plus + at * dim, *minus = paired ? r->minus + at * dim : plus;
    for (int64_t k = 0; k < dim; k++) x[k] = 0.5f * (plus[k] + minus[k]), y[k] = 0.5f * (plus[k] - minus[k]);
    const int status = td_gradient(op, x, y, triplet, paired, res->grad);
    free(x);
    return status;
}

int gdft_td_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, int paired,
                gdft_res *res) {
    GDFT_SPAN_FN("drv");
    const int64_t o = m->nocc, v = w->nmo - m->nocc, dim = o * v;
    int64_t want = job->nstates > 0 ? job->nstates : GDFT_NSTATES;
    if (job->root > want) want = job->root;
    td_op op;
    td_roots roots[2] = {{0}, {0}};
    int status = dim > 0 ? td_op_init(&op, w, job, m, grid, TD_OPCAP) : -1;
    for (int mult = 0; mult < 2 && !status; mult++) {
        if (job->mult != GDFT_BOTH && (int)job->mult != mult) continue;
        status = davidson(&op, want, mult, paired, &roots[mult]);
    }
    if (!status) {
        /* both multiplicities are listed together by energy */
        int64_t at[2] = {0, 0}, total = roots[0].cnt + roots[1].cnt, kept = 0;
        gdft_state **slot = calloc((size_t)(2 * (total ? total : 1)), sizeof(*slot));
        if (!slot) status = -1;
        for (int64_t s = 0; s < total && !status; s++) {
            const int mult = at[0] >= roots[0].cnt ||
                             (at[1] < roots[1].cnt && roots[1].energy[at[1]] < roots[0].energy[at[0]]);
            const int64_t r = at[mult]++;
            if (!res->states || kept >= res->state_cap) continue;
            gdft_state *st = &res->states[kept++];
            memset(st, 0, sizeof(*st));
            st->ha = (double)roots[mult].energy[r];
            st->mult = mult ? 3 : 1;
            slot[mult * total + r] = st;
            list_pairs(o, v, roots[mult].plus + r * dim, paired ? roots[mult].minus + r * dim : NULL, st);
        }
        if (!status) {
            res->n_ex = (int)kept;
            res->td_unconv = roots[0].unconv + roots[1].unconv;
            res->has_osc = job->ci->r != 0;
            state_moments(&op, paired, &roots[0], slot);
        }
        free(slot);
    }
    if (!status && job->root > 0) {
        /* the root counts through both multiplicities in energy order */
        int64_t at[2] = {0, 0}, total = roots[0].cnt + roots[1].cnt;
        int mult = 0;
        status = job->root > total;
        for (int s = 0; s < job->root && !status; s++) {
            mult = at[0] >= roots[0].cnt || (at[1] < roots[1].cnt && roots[1].energy[at[1]] < roots[0].energy[at[0]]);
            at[mult]++;
        }
        if (!status) {
            res->energy_root = res->energy + (double)roots[mult].energy[at[mult] - 1];
            if (res->grad && !res->td_unconv)
                status = root_gradient(&op, paired, &roots[mult], at[mult] - 1, mult, res);
        }
    }
    for (int mult = 0; mult < 2; mult++) free(roots[mult].energy), free(roots[mult].plus), free(roots[mult].minus);
    if (dim > 0) td_op_free(&op);
    return status;
}
