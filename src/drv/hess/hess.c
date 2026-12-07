/* Analytic nuclear Hessian: second derivatives of the integrals at a fixed wave function and the first derivatives of
 * the Fock and overlap matrices. */
#include "hess.h"
#include "gdft_arena.h"

/* libcint env slot of the origin of 1/|r - R| */
enum { PTR_RINV = 4 };
/* bytes of one block of second-derivative three-center integrals, and occupied pairs per Gram block */
enum {
#ifdef __EMSCRIPTEN__
    INT_BYTES = 64 << 20,
#else
    INT_BYTES = 16 << 20,
#endif
    PAIR_BLK = 8
};

void gdft_skel_free(gdft_skel *s) {
    free(s->hess), free(s->fock), free(s->ovlp), free(s->fn_atm);
    memset(s, 0, sizeof(*s));
}

/* index of component (a, b) of the atom pair (i, j) in a (natm, natm, 3, 3) array */
static inline int64_t at_pair(int natm, int64_t i, int64_t j, int a, int b) {
    return ((i * natm + j) * 3 + a) * 3 + b;
}

/* derivative of nuclear attraction or overlap on the rows of one atom, symmetrized, added to out (3, n, n) */
static void add_rows(int64_t n, const int64_t *fn_atm, int64_t atom, const double *first, double *out) {
    for (int x = 0; x < 3; x++) {
        const double *restrict src = first + x * n * n;
        double *restrict dst = out + x * n * n;
        for (int64_t i = 0; i < n; i++) {
            if (fn_atm[i] != atom)
                continue;
#pragma omp simd
            for (int64_t j = 0; j < n; j++)
                dst[i * n + j] -= src[i * n + j];
            for (int64_t j = 0; j < n; j++)
                dst[j * n + i] -= src[i * n + j];
        }
    }
}

static void nuc_repulsion(const gdft_mol *m, double *hess) {
    for (int i = 0; i < m->natm; i++)
        for (int j = i + 1; j < m->natm; j++) {
            double d[3], r2 = 0.0;
            for (int a = 0; a < 3; a++)
                d[a] = m->xyz_d[3 * i + a] - m->xyz_d[3 * j + a], r2 += d[a] * d[a];
            const double r3 = r2 * sqrt(r2), zz = (double)(m->zval[i] * m->zval[j]);
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) {
                    const double t = zz * (3.0 * d[a] * d[b] / r2 - (a == b)) / r3;
                    hess[at_pair(m->natm, i, i, a, b)] += t, hess[at_pair(m->natm, j, j, a, b)] += t;
                    hess[at_pair(m->natm, i, j, a, b)] -= t, hess[at_pair(m->natm, j, i, a, b)] -= t;
                }
        }
}

/* Direct libcint double-precision 1e integral matrix (avoids float32 truncation on large nuclear 2nd derivatives). */
static double *vec_ints_d(int64_t fn, const gdft_mol *m, double *env, int comp, int nthreads) {
    const int64_t n = m->nao, len = (int64_t)comp * n * n;
    const int64_t shs[2] = { 0, m->nbas };
    const int64_t wsize = gdft_query_work(fn, 2, m->atm, m->natm, m->bas, m->nbas, env);
    double *wide = calloc((size_t)len, sizeof(double));
    if (wide)
        gdft_int_mat(fn, 0, wsize, wide, m->ao_offs, shs, shs, 0, comp, n, n, m->atm, m->natm, m->bas, m->nbas, env,
            nthreads);
    return wide;
}

/* one-electron and overlap terms; core receives h^x (nx, n, n) */
static int one_elec(gdft_skel *s, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *core) {
    const gdft_cint *ci = job->ci;
    const int64_t n = s->n, nn = n * n;
    const int natm = m->natm, nth = job->nthreads;
    const int ns = m->nspin;
    /* Double-precision energy-weighted density and 1e 2nd-derivative contractions avoid O(1e3) nuclear cancellation. */
    double *ew = calloc((size_t)nn, sizeof(double)), *occ = malloc((size_t)(n * m->nocc + 1) * sizeof(double));
    double *wocc = malloc((size_t)(n * m->nocc + 1) * sizeof(double));
    double *part = calloc((size_t)(9 * natm * natm), sizeof(double));
    double *env = malloc((size_t)m->env_len * sizeof(double));
    int status = !ew || !occ || !wocc || !part || !env;
    for (int t = 0; t < ns && !status; t++) {
        const double occn = ns == 1 ? 2.0 : 1.0;
        const int64_t no = m->nel[t];
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < no; k++) {
                occ[mu * no + k] = w->C[(t * n + mu) * w->nmo + k];
                wocc[mu * no + k] = (occn * w->eps[t * n + k]) * occ[mu * no + k];
            }
        if (no)
            job->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, no, 1.0, wocc, no, occ, no, 1.0, ew, n);
    }
    const double *D = w->D;
    double *kk = NULL, *vv = NULL, *pp = NULL;
    double *dk = NULL, *dv = NULL, *dp = NULL;
    if (!status) {
        memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
        kk = vec_ints_d(ci->ipkinip, m, env, 9, nth), vv = vec_ints_d(ci->ipnucip, m, env, 9, nth);
        pp = vec_ints_d(ci->ipovlpip, m, env, 9, nth), dk = gdft_vec_ints(ci->ipkin, m, env, 3, nth);
        dv = gdft_vec_ints(ci->ipnuc, m, env, 3, nth), dp = gdft_vec_ints(ci->ipovlp, m, env, 3, nth);
        status = !kk || !vv || !pp || !dk || !dv || !dp;
    }
    if (!status) {
        for (int c = 0; c < 9; c++)
            for (int64_t i = 0; i < n; i++) {
                const double *restrict t = kk + c * nn + i * n, *restrict v = vv + c * nn + i * n;
                const double *restrict o = pp + c * nn + i * n, *restrict d = D + i * n, *restrict e = ew + i * n;
                /* one reduction per run of functions on one atom */
                for (int64_t first = 0, end; first < n; first = end) {
                    for (end = first + 1; end < n && s->fn_atm[end] == s->fn_atm[first]; end++) {
                    }
                    double sum = 0.0;
                    for (int64_t j = first; j < end; j++)
                        sum += (t[j] + v[j]) * d[j] - o[j] * e[j];
                    part[at_pair(natm, s->fn_atm[i], s->fn_atm[first], c / 3, c % 3)] += 2.0 * sum;
                }
            }
        for (int64_t e = 0; e < 3 * nn; e++)
            dk[e] += dv[e];
        for (int A = 0; A < natm; A++) {
            add_rows(n, s->fn_atm, A, dk, core + 3 * A * nn);
            add_rows(n, s->fn_atm, A, dp, s->ovlp + 3 * A * nn);
        }
    }
    free(kk), free(vv), free(pp), free(dk), free(dv), free(dp);
    /* the nuclear attraction of every nucleus: operator derivatives */
    for (int A = 0; A < natm && !status; A++) {
        for (int a = 0; a < 3; a++)
            env[PTR_RINV + a] = m->xyz_d[3 * A + a];
        double *first = gdft_vec_ints(ci->iprinv, m, env, 3, nth);
        double *bra = vec_ints_d(ci->ipiprinv, m, env, 9, nth), *ket = vec_ints_d(ci->iprinvip, m, env, 9, nth);
        status = !first || !bra || !ket;
        if (!status) {
            const double z = (double)m->zval[A];
            const double zd = (double)m->zval[A];
            for (int x = 0; x < 3; x++)
                for (int64_t i = 0; i < n; i++)
                    for (int64_t j = 0; j < n; j++)
                        core[(3 * A + x) * nn + i * n + j] -= z * (first[x * nn + i * n + j] + first[x * nn + j * n + i]);
            for (int c = 0; c < 9; c++)
                for (int64_t i = 0; i < n; i++) {
                    double sum = 0.0;
                    const double *restrict a = bra + c * nn + i * n, *restrict b = ket + c * nn + i * n, *restrict d = D + i * n;
                    for (int64_t j = 0; j < n; j++)
                        sum += (a[j] + b[j]) * d[j];
                    const double val = 2.0 * zd * sum;
                    part[at_pair(natm, s->fn_atm[i], A, c / 3, c % 3)] += val;
                    part[at_pair(natm, A, s->fn_atm[i], c % 3, c / 3)] += val;
                }
        }
        free(first), free(bra), free(ket);
    }
    /* translational invariance fixes the blocks of one atom */
    for (int A = 0; A < natm && !status; A++)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) {
                double sum = 0.0;
                for (int B = 0; B < natm; B++)
                    if (B != A)
                        sum += part[at_pair(natm, A, B, a, b)];
                part[at_pair(natm, A, A, a, b)] = -sum;
            }
    if (!status && m->necp)
        status = gdft_ecp_hess(m, job->bl, w->D_f, nth, part, core);
    for (int e = 0; !status && e < 9 * natm * natm; e++)
        s->hess[e] += part[e];
    free(ew), free(occ), free(wocc), free(part), free(env);
    return status ? -1 : 0;
}

/* one set of occupied orbitals scaled by the roots of their occupations, and its fitted intermediates */
typedef struct {
    int64_t o;
    int spin;
    double *occ, *fitted, *coeff, *fitpair; /* (n, o), (naux, n, o), (naux, o, o), (nfit, o, o) */
    double *half, *pairs, *orb_part; /* derivative accumulators (atm_part streamed into fock) */
} chan_t;

static void chan_free(chan_t *c) {
    free(c->occ), free(c->fitted), free(c->coeff), free(c->fitpair), free(c->half), free(c->pairs), free(c->orb_part);
}

static int64_t hess_run_end(const int64_t *atoms, int64_t begin, int64_t cnt) {
    int64_t end = begin + 1;
    while (end < cnt && atoms[end] == atoms[begin])
        end++;
    return end;
}

static void hess_trans_blk(const double *restrict src, double *restrict dst, int64_t rows, int64_t cols, int nthreads) {
#pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1)
    for (int64_t j0 = 0; j0 < cols; j0 += 16) {
        const int64_t j1 = j0 + 16 < cols ? j0 + 16 : cols;
        for (int64_t i0 = 0; i0 < rows; i0 += 16) {
            const int64_t i1 = i0 + 16 < rows ? i0 + 16 : rows;
            for (int64_t i = i0; i < i1; i++)
                for (int64_t j = j0; j < j1; j++)
                    dst[j * rows + i] = src[i * cols + j];
        }
    }
}

/* Streamed exchange block accumulator: symmetrizes and scales atom contributions directly into fock_out (3*natom*n*n). */
static int df_chacc_stream(const gdft_blas *restrict blas, int64_t n, int64_t o, int64_t nb, int64_t naux, int64_t natom,
    int64_t b0, int nthreads, const double *h0, const double *occ, const double *df_blk,
    const int64_t *restrict own, const int64_t *restrict fn_atm, double scale,
    double *half, double *aux_pairs, double *orb_part, double *fock_out) {
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n, no = n * o, oo = o * o;
    double *expd = gdft_take((size_t)(nb * nn) * sizeof(double));
    double *trn0 = gdft_take((size_t)(nb * nn) * sizeof(double));
    double *trn1 = gdft_take((size_t)(nb * nn) * sizeof(double));
    double *proj = gdft_take((size_t)(nb * no) * sizeof(double));
    double *df_pack = gdft_take((size_t)(nb * no) * sizeof(double));
    double *half_pack = gdft_take((size_t)(nb * no) * sizeof(double));
    if (blas->set_threads)
        blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
    {
#pragma omp for schedule(static) nowait
        for (int64_t p = 0; p < nb; p++)
            blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, occ, o, df_blk + p * no, o, 0.0, expd + p * nn, n);
#pragma omp for schedule(static) nowait
        for (int64_t mu = 0; mu < n; mu++) {
            double *restrict dst = df_pack + mu * nb * o;
            for (int64_t p = 0; p < nb; p++)
                memcpy(dst + p * o, df_blk + p * no + mu * o, (size_t)o * sizeof(double));
        }
    }
    for (int64_t axis = 0; axis < 3; axis++) {
        hess_trans_blk(h0 + axis * nn * nb, trn0, nn, nb, nthreads);
        double *half_axis = half + (axis * naux + b0) * no;
        double *pairs_axis = aux_pairs + (axis * naux + b0) * oo;
        const int64_t mu_tile = 16;
        const int64_t mu_nblk = (n + mu_tile - 1) / mu_tile;
        if (blas->set_threads)
            blas->set_threads(1);
#pragma omp parallel num_threads(nthreads)
        {
#pragma omp for schedule(static)
            for (int64_t p = 0; p < nb; p++) {
                const double *restrict src = trn0 + p * nn;
                double *restrict dst = trn1 + p * nn;
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++)
                        dst[mu * n + nu] = -(src[mu * n + nu] + src[nu * n + mu]);
                double *hp = half_axis + p * no;
                double *pp = proj + p * no;
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, src, n, occ, o, 0.0, hp, o);
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, dst, n, occ, o, 0.0, pp, o);
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, pp, o, 0.0, pairs_axis + p * oo, o);
            }
#pragma omp for schedule(static)
            for (int64_t mu = 0; mu < n; mu++) {
                double *restrict dst = half_pack + mu * nb * o;
                for (int64_t p = 0; p < nb; p++)
                    memcpy(dst + p * o, half_axis + p * no + mu * o, (size_t)o * sizeof(double));
            }
#pragma omp for schedule(guided) nowait
            for (int64_t bm = 0; bm < mu_nblk; bm++) {
                const int64_t mu0 = bm * mu_tile;
                const int64_t nm = n - mu0 < mu_tile ? n - mu0 : mu_tile;
                blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nm, n, nb * o, 1.0, half_pack + mu0 * nb * o, nb * o, df_pack,
                    nb * o, 1.0, orb_part + axis * nn + mu0 * n, n);
            }
#pragma omp for schedule(guided) nowait
            for (int64_t atom = 0; atom < natom; atom++) {
                const gdft_mark amark = gdft_arena_mark();
                double *tmp = gdft_take_zeros((size_t)nn * sizeof(double));
                int touched = 0;
                for (int64_t begin = 0, end; begin < n; begin = end) {
                    end = hess_run_end(fn_atm, begin, n);
                    if (fn_atm[begin] != atom)
                        continue;
                    const int64_t cnt = end - begin;
                    double *apack = gdft_take((size_t)(nb * cnt * n) * sizeof(double));
                    double *bpack = gdft_take((size_t)(nb * cnt * n) * sizeof(double));
                    for (int64_t p = 0; p < nb; p++) {
                        memcpy(apack + p * cnt * n, trn0 + p * nn + begin * n, (size_t)(cnt * n) * sizeof(double));
                        memcpy(bpack + p * cnt * n, expd + p * nn + begin * n, (size_t)(cnt * n) * sizeof(double));
                    }
                    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, nb * cnt, -1.0, apack, n, bpack, n, 1.0, tmp, n);
                    touched = 1;
                }
                for (int64_t begin = 0, end; begin < nb; begin = end) {
                    end = hess_run_end(own, begin, nb);
                    if (own[begin] != atom)
                        continue;
                    const int64_t cnt = end - begin;
                    double *ppack = gdft_take((size_t)(n * cnt * o) * sizeof(double));
                    double *fpack = gdft_take((size_t)(n * cnt * o) * sizeof(double));
                    for (int64_t mu = 0; mu < n; mu++) {
                        double *pd = ppack + mu * cnt * o;
                        double *fd = fpack + mu * cnt * o;
                        for (int64_t p = 0; p < cnt; p++) {
                            memcpy(pd + p * o, proj + (begin + p) * no + mu * o, (size_t)o * sizeof(double));
                            memcpy(fd + p * o, df_blk + (begin + p) * no + mu * o, (size_t)o * sizeof(double));
                        }
                    }
                    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, cnt * o, -1.0, ppack, cnt * o, fpack, cnt * o,
                        1.0, tmp, n);
                    touched = 1;
                }
                if (touched) {
                    double *dst = fock_out + (atom * 3 + axis) * nn;
                    for (int64_t i = 0; i < n; i++) {
                        dst[i * n + i] += scale * 2.0 * tmp[i * n + i];
                        for (int64_t j = 0; j < i; j++) {
                            const double sym = scale * (tmp[i * n + j] + tmp[j * n + i]);
                            dst[i * n + j] += sym;
                            dst[j * n + i] += sym;
                        }
                    }
                }
                gdft_arena_free(amark);
            }
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

/* Streamed exchange derivative completion: adds orb_part and metric terms directly into fock_out without kder. */
static int df_chd_stream(const gdft_blas *restrict blas, int64_t naux, int64_t n, int64_t o, int64_t natom, int nthreads,
    const double *metric, const double *df, const double *orb_part, const int64_t *restrict fn_atm,
    const int64_t *restrict aux_atm, double scale, double *fock_out) {
    const int saved = blas->get_threads ? blas->get_threads() : 0;
    const gdft_mark mark = gdft_arena_mark();
    const int64_t nn = n * n, no = n * o;
    double *ctr = gdft_take((size_t)(naux * no) * sizeof(double));
    const int64_t p_tile = 32;
    const int64_t p_nblk = (naux + p_tile - 1) / p_tile;
    if (blas->set_threads)
        blas->set_threads(1);
    for (int64_t axis = 0; axis < 3; axis++) {
#pragma omp parallel for num_threads(nthreads) schedule(guided) if (nthreads > 1)
        for (int64_t bp = 0; bp < p_nblk; bp++) {
            const int64_t p0 = bp * p_tile;
            const int64_t np_blk = naux - p0 < p_tile ? naux - p0 : p_tile;
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, np_blk, no, naux, 1.0,
                metric + axis * naux * naux + p0 * naux, naux, df, no, 0.0, ctr + p0 * no, no);
        }
#pragma omp parallel num_threads(nthreads)
        {
#pragma omp for schedule(guided) nowait
            for (int64_t atom = 0; atom < natom; atom++) {
                const gdft_mark amark = gdft_arena_mark();
                double *tmp = gdft_take_zeros((size_t)nn * sizeof(double));
                const double *orb = orb_part + axis * nn;
                for (int64_t mu = 0; mu < n; mu++) {
                    if (fn_atm[mu] != atom)
                        continue;
                    for (int64_t nu = 0; nu < n; nu++)
                        tmp[mu * n + nu] -= orb[mu * n + nu];
                }
                for (int64_t begin = 0, end; begin < naux; begin = end) {
                    end = hess_run_end(aux_atm, begin, naux);
                    if (aux_atm[begin] != atom)
                        continue;
                    for (int64_t p = begin; p < end; p++)
                        blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 1.0, df + p * no, o, ctr + p * no, o, 1.0, tmp, n);
                }
                double *dst = fock_out + (atom * 3 + axis) * nn;
                for (int64_t i = 0; i < n; i++) {
                    dst[i * n + i] += scale * 2.0 * tmp[i * n + i];
                    for (int64_t j = 0; j < i; j++) {
                        const double sym = scale * (tmp[i * n + j] + tmp[j * n + i]);
                        dst[i * n + j] += sym;
                        dst[j * n + i] += sym;
                    }
                }
                gdft_arena_free(amark);
            }
        }
    }
    gdft_arena_free(mark);
    if (blas->set_threads)
        blas->set_threads(saved);
    return 0;
}

typedef struct {
    int64_t n, nax, nfit, natm, nax_sh;
    double *facs, *root, *coul, *metric; /* (nfit, n, n), (naux, nfit), (naux,), (3, naux, naux) */
    double *coul_d; /* (naux,) in double to avoid float32 truncation in 2c metric Hessian */
    double *dmetric; /* (3, naux, naux), unrounded for the exchange fitting response */
    int64_t *aux_atm;
} fit_t;

static void fit_free(fit_t *f) { free(f->facs), free(f->root), free(f->coul), free(f->coul_d), free(f->metric), free(f->dmetric), free(f->aux_atm); }

/* Double-precision 2-center metric second-derivative Hessian contraction (avoids near-null float32 amplification). */
static void mhess_d(int64_t naux, int natm, const int64_t *aux_atm, const double *same, const double *mixed,
    const double *wts, double *hess) {
    for (int64_t p = 0; p < naux; p++) {
        const int64_t ap = aux_atm[p];
        const double *restrict wp = wts + p * naux;
        for (int64_t c = 0; c < 9; c++) {
            const double *restrict sp = same + (c * naux + p) * naux;
            double dsum = 0.0;
            for (int64_t q = 0; q < naux; q++)
                dsum += sp[q] * wp[q];
            hess[(ap * natm + ap) * 9 + c] -= dsum;
            const double *restrict mp = mixed + (c * naux + p) * naux;
            for (int64_t begin = 0, end; begin < naux; begin = end) {
                const int64_t aq = aux_atm[begin];
                for (end = begin + 1; end < naux && aux_atm[end] == aq; end++) {
                }
                double psum = 0.0;
                for (int64_t q = begin; q < end; q++)
                    psum += mp[q] * wp[q];
                hess[(ap * natm + aq) * 9 + c] -= psum;
            }
        }
    }
}

/* factors B = R^T (munu|P) with R R^T = V^-1, and the Coulomb coefficients c = R (B . D) */
static int fit_make(fit_t *f, const gdft_wfn *w, const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, int with_coul) {
    const gdft_blas *bl = job->bl;
    const int64_t n = w->n, nn = n * n, naux = d->naux, nfit = d->mf.nfit;
    *f = (fit_t) { .n = n, .nax = naux, .nfit = nfit, .natm = m->natm, .nax_sh = d->nsh - m->nbas };
    f->facs = malloc((size_t)(nfit * nn) * sizeof(double));
    f->root = calloc((size_t)(naux * naux), sizeof(double));
    f->coul = malloc((size_t)naux * sizeof(double));
    f->metric = malloc((size_t)(3 * naux * naux) * sizeof(double));
    f->aux_atm = malloc((size_t)naux * sizeof(int64_t));
    double *unit = calloc((size_t)(naux * naux), sizeof(double));
    double *fitc = malloc((size_t)naux * sizeof(double));
    double *wide = calloc((size_t)(3 * naux * naux), sizeof(double));
    int status = !f->facs || !f->root || !f->coul || !f->metric || !f->aux_atm || !unit || !fitc || !wide;
    if (!status && d->pack) {
        const int64_t len = naux * (n * (n + 1) / 2);
        double *raw = malloc((size_t)len * sizeof(double));
        status = !raw;
        if (!status)
            memcpy(raw, d->store, (size_t)len * sizeof(double));
        if (!status)
            status = gdft_metfac_facs(bl, &d->mf, raw, n, f->facs, job->nthreads);
        free(raw);
    } else if (!status) {
        memcpy(f->facs, d->store, (size_t)(nfit * nn) * sizeof(double));
    }
    if (!status) {
        if (d->mf.low) {
            for (int64_t p = 0; p < naux; p++)
                unit[p * naux + p] = 1.0;
            gdft_metfac_coeff(bl, &d->mf, unit, naux);
            for (int64_t p = 0; p < naux; p++)
                for (int64_t q = 0; q < nfit; q++)
                    f->root[p * nfit + q] = unit[q * naux + p];
        } else {
            memcpy(f->root, d->mf.rm12, (size_t)(naux * nfit) * sizeof(double));
        }
        /* The Coulomb coefficients come from the metric solve of the SCF, in double by that exception to the float32
         * rule: a float32 product left errors along the near-null directions of the metric, which the derivative
         * response amplified to 25 cm-1 in benzene. */
        if (with_coul) {
            gdft_df_coul(bl, d->store, &d->mf, n, d->pack, w->D, 1, fitc, NULL, job->nthreads);

            for (int64_t p = 0; p < naux; p++)
                f->coul[p] = (double)fitc[p];
        } else {
            memset(fitc, 0, (size_t)naux * sizeof(double));
            memset(f->coul, 0, (size_t)naux * sizeof(double));
        }
        for (int64_t sh = m->nbas; sh < d->nsh; sh++)
            for (int64_t p = d->offs[sh]; p < d->offs[sh + 1]; p++)
                f->aux_atm[p - n] = d->bas[sh * BAS_SLOTS + ATOM_OF];
        const int64_t shs[2] = { m->nbas, d->nsh };
        const int64_t wsize = gdft_query_work(job->ci->iperi2c, 2, m->atm, m->natm, d->bas, d->nsh, d->env);
        gdft_int_mat(job->ci->iperi2c, 0, wsize, wide, d->offs, shs, shs, 0, 3, naux, naux, m->atm, m->natm, d->bas,
            d->nsh, d->env, job->nthreads);
        for (int64_t e = 0; e < 3 * naux * naux; e++)
            f->metric[e] = (double)wide[e];
    }
    f->coul_d = fitc;
    f->dmetric = wide;
    free(unit);
    return status ? -1 : 0;
}

static int chan_make(chan_t *c, const fit_t *f, const gdft_blas *bl, const double *occ, int64_t o, int spin) {
    const int64_t n = f->n, nn = n * n, naux = f->nax, nfit = f->nfit;
    *c = (chan_t) { .o = o, .spin = spin };
    c->occ = malloc((size_t)(n * o) * sizeof(double));
    c->fitted = malloc((size_t)(naux * n * o) * sizeof(double));
    c->coeff = malloc((size_t)(naux * o * o) * sizeof(double));
    c->half = calloc((size_t)(3 * naux * n * o), sizeof(double));
    c->pairs = calloc((size_t)(3 * naux * o * o), sizeof(double));
    c->orb_part = calloc((size_t)(3 * nn), sizeof(double));
    double *half = malloc((size_t)(nfit * n * o) * sizeof(double)), *pair = malloc((size_t)(nfit * o * o) * sizeof(double));
    c->fitpair = pair;
    const int status = !c->occ || !c->fitted || !c->coeff || !c->half || !c->pairs || !c->orb_part || !half || !pair;
    if (!status) {
        memcpy(c->occ, occ, (size_t)(n * o) * sizeof(double));
        for (int64_t q = 0; q < nfit; q++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, f->facs + q * nn, n, occ, o, 0.0,
                half + q * n * o, o);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, half + q * n * o, o, 0.0, pair + q * o * o,
                o);
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, n * o, nfit, 1.0, f->root, nfit, half, n * o, 0.0, c->fitted,
            n * o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, o * o, nfit, 1.0, f->root, nfit, pair, o * o, 0.0, c->coeff,
            o * o);
    }
    free(half);
    return status ? -1 : 0;
}

typedef int (*hess_cint_fn)(double *, const int *, const int *, const int *, int, const int *, int, const double *,
    const void *, double *);

/* integrals (comp, n, n, nb) over the fitting shells [k0, k1); range-separated env[8]!=0 goes directly to libcint */
static void three_center(const gdft_wfn *w, const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, int64_t fn, int64_t opt,
    int64_t k0, int64_t k1, int64_t comp, int64_t ipmode, const double *keep, double *out) {
    const int64_t n = w->n, nb = d->offs[k1] - d->offs[k0], ao[2] = { 0, m->nbas }, aux[2] = { k0, k1 };
    const int64_t wsize = gdft_query_work(fn, 3, m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t plane = n * n * nb;
#pragma omp parallel for num_threads(job->nthreads) schedule(static) if (job->nthreads > 1 && comp * plane >= 65536)
    for (int64_t c = 0; c < comp; c++)
        memset(out + c * plane, 0, (size_t)plane * sizeof(double));
    if (d->env[8] == 0.0) {
        const double tol3c = w->schwarz ? 1e-11 : 0.0;
        const int64_t psym = (ipmode == 2 && comp == 9) ? 1 : 0;
        const double *qaux = keep + (int64_t)m->nbas * m->nbas + (k0 - m->nbas);
        gdft_3c_deriv(fn, opt, wsize, out, d->offs, ao, aux, comp, n, nb, psym, keep, qaux, tol3c,
            m->atm, m->natm, d->bas, d->nsh, d->env, job->nthreads, ipmode);
        if (psym)
            gdft_3c_mirror(out, 9, n, nb, 1, job->nthreads);
        return;
    }
    int64_t max_sh = 1;
    for (int64_t s = 0; s < d->nsh; s++) {
        const int64_t ns = d->offs[s + 1] - d->offs[s];
        if (ns > max_sh)
            max_sh = ns;
    }
    const int64_t axao = d->offs[k0];
    const hess_cint_fn cfn = (hess_cint_fn)(intptr_t)fn;
    const void *copt = (const void *)(intptr_t)opt;
#pragma omp parallel num_threads(job->nthreads)
    {
        const gdft_mark am = gdft_arena_mark();
        double *blk = gdft_take((size_t)(comp * max_sh * max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(wsize > 0 ? wsize : 1) * sizeof(double));
#pragma omp for schedule(dynamic, 1) collapse(2)
        for (int64_t i = 0; i < m->nbas; i++) {
            for (int64_t j = 0; j < m->nbas; j++) {
                const int64_t i0 = d->offs[i], ni = d->offs[i + 1] - i0;
                const int64_t j0 = d->offs[j], nj = d->offs[j + 1] - j0;
                const int64_t nji = ni * nj;
                for (int64_t k = k0; k < k1; k++) {
                    const int64_t ko = d->offs[k] - axao, nk = d->offs[k + 1] - d->offs[k];
                    int shs[3] = { (int)i, (int)j, (int)k };
                    if (!cfn(blk, NULL, shs, m->atm, m->natm, d->bas, d->nsh, d->env, copt, work))
                        continue;
                    for (int64_t c = 0; c < comp; c++) {
                        double *restrict c_out = out + ((c * n + i0) * n + j0) * nb + ko;
                        const double *restrict c_blk = blk + c * nk * nji;
                        for (int64_t a = 0; a < ni; a++)
                            for (int64_t b = 0; b < nj; b++) {
                                double *restrict dst = c_out + (a * n + b) * nb;
                                const double *restrict src = c_blk + b * ni + a;
                                for (int64_t l = 0; l < nk; l++)
                                    dst[l] = (double)src[l * nji];
                            }
                    }
                }
            }
        }
        gdft_arena_free(am);
    }
}

/* Build wts-weighted symmetric shell-pair Schwarz bounds keep_w (nbas*nbas) from wts (n, n, nb). */
static void wts_pair_bounds(const double *restrict keep, const double *restrict wts, const int64_t *restrict offs,
    int64_t nbas, int64_t n, int64_t nb, int nthreads, double *restrict keep_w) {
#pragma omp parallel for collapse(2) num_threads(nthreads) schedule(static) if (nthreads > 1 && nbas >= 16)
    for (int64_t i = 0; i < nbas; i++) {
        for (int64_t j = 0; j < nbas; j++) {
            const int64_t i0 = offs[i], i1 = offs[i + 1], j0 = offs[j], j1 = offs[j + 1];
            double mx = 0.0;
            for (int64_t a = i0; a < i1; a++) {
                for (int64_t b = j0; b < j1; b++) {
                    const double *restrict row = wts + (a * n + b) * nb;
                    for (int64_t p = 0; p < nb; p++) {
                        const double v = fabs(row[p]);
                        if (v > mx)
                            mx = v;
                    }
                }
            }
            keep_w[i * nbas + j] = keep[i * nbas + j] * mx;
        }
    }
    for (int64_t i = 0; i < nbas; i++)
        for (int64_t j = i + 1; j < nbas; j++) {
            const double mx = fmax(keep_w[i * nbas + j], keep_w[j * nbas + i]);
            keep_w[i * nbas + j] = mx, keep_w[j * nbas + i] = mx;
        }
}

/* weights W (n, n, nb) = c_P D + 2 lambda sum_s O c^P O^T of the second-derivative integrals */
static void three_weights(const fit_t *f, const gdft_blas *bl, const double *dens, const chan_t *ch, int nch,
    double lambda, int64_t b0, int64_t nb, int nthreads, double *wts) {
    const int64_t n = f->n, nn = n * n;
    if (n <= 0 || nn <= 0 || nb <= 0)
        return;
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads && nthreads > 1 && nb > 1)
        bl->set_threads(1);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && nb > 1)
    {
        const gdft_mark am = gdft_arena_mark();
        double *one = gdft_take((size_t)(nn + 1) * sizeof(double));
        double *half = gdft_take((size_t)nn * sizeof(double));
#pragma omp for schedule(dynamic, 1)
        for (int64_t p = 0; p < nb; p++) {
            const double c = f->coul[b0 + p];
#pragma omp simd
            for (int64_t e = 0; e < nn; e++)
                one[e] = c * dens[e];
            for (int s = 0; s < nch; s++) {
                const int64_t o = ch[s].o;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, ch[s].occ, o, ch[s].coeff + (b0 + p) * o * o,
                    o, 0.0, half, o);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, 2.0 * lambda, half, o, ch[s].occ, o, 1.0, one, n);
            }
            for (int64_t e = 0; e < nn; e++)
                wts[e * nb + p] = one[e];
        }
        gdft_arena_free(am);
    }
    if (bl->set_threads && saved > 0 && nthreads > 1 && nb > 1)
        bl->set_threads(saved);
}

/* Coulomb and exchange second derivatives and the derivatives J^x - kfac K^x added to fock */
static int two_elec(gdft_skel *s, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m) {
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const gdft_dfit *d = &w->df;
    const int64_t n = s->n, nn = n * n, nx = s->nx;
    const int natm = m->natm, ns = m->nspin, nth = job->nthreads;
    const double hyb = (double)job->func->hyb_x, kfac = ns == 1 ? 0.5 : 1.0, lambda = -0.5 * kfac * hyb;
    const int nch = hyb != 0.0 ? ns : 0;
    fit_t f;
    chan_t ch[2] = { { 0 }, { 0 } };
    int status = fit_make(&f, w, d, job, m, 1);
    double *occ = malloc((size_t)(n * m->nocc + 1) * sizeof(double));
    status |= !occ;
    int used = 0;
    for (int t = 0; t < nch && !status; t++) {
        const int64_t no = m->nel[t];
        if (!no)
            continue;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < no; k++)
                occ[mu * no + k] = (double)(sqrt(ns == 1 ? 2.0 : 1.0) * w->C[(t * n + mu) * w->nmo + k]);
        status = chan_make(&ch[used], &f, bl, occ, no, t);
        used++;
    }
    const int64_t naux = status ? 0 : f.nax;
    /* fitting blocks of whole shells */
    const int64_t ibytes = (int64_t)(nth > 8 ? 512 : 64) << 20;
    int64_t limit = ibytes / (9 * nn * (int64_t)sizeof(double)), widest = 0;
    int64_t *cut = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0;
    status |= !cut;
    if (!status) {
        cut[0] = m->nbas;
        for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
            if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > limit)
                cut[++ncut] = sh;
        for (int64_t b = 0; b < ncut; b++) {
            const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
            if (nb > widest)
                widest = nb;
        }
    }
    double *first = status ? NULL : malloc((size_t)(3 * nn * widest) * sizeof(double));
    double *same = status ? NULL : malloc((size_t)(9 * nn * widest) * sizeof(double));
    double *cross = status ? NULL : malloc((size_t)(9 * nn * widest) * sizeof(double));
    double *wts = status ? NULL : malloc((size_t)(nn * widest + 1) * sizeof(double));
    double *work = malloc((size_t)(2 * nn) * sizeof(double));
    double *keep = malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double));
    double *proj = calloc((size_t)(3 * nn), sizeof(double)), *df_orb = calloc((size_t)(3 * n * naux + 1), sizeof(double));
    double *df_aux = calloc((size_t)(3 * naux + 1), sizeof(double)), *aux_coul = calloc((size_t)(nx * nn), sizeof(double));
    int64_t *range = malloc((size_t)(3 * (naux + 1)) * sizeof(int64_t));
    status |= !first || !same || !cross || !wts || !work || !keep || !proj || !df_orb || !df_aux || !aux_coul || !range;
    void *opt = NULL;
    if (!status) {
        const int64_t n2s = (int64_t)m->nbas * m->nbas;
        for (int64_t e = 0; e < n2s; e++)
            keep[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
            double qk = 1.0;
            if (d->mf.scl) {
                qk = 0.0;
                const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
                for (int64_t p = p0; p < p1; p++) {
                    const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                    if (vp > qk)
                        qk = vp;
                }
            }
            keep[n2s + (sh - m->nbas)] = qk;
        }
        ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
    }
    for (int64_t b = 0; b < ncut && !status; b++) {
        const int64_t b0 = d->offs[cut[b]] - n, nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
        const int64_t *own = f.aux_atm + b0;
        three_center(w, d, job, m, ci->iperi3c, (int64_t)opt, cut[b], cut[b + 1], 3, 0, keep, first);
        status = gdft_df_jblk(bl, n, nb, naux, natm, b0, nth, first, NULL, w->D_f, f.coul + b0, own, proj, df_orb, df_aux,
            aux_coul);
        for (int t = 0; t < used && !status; t++)
            status = df_chacc_stream(bl, n, ch[t].o, nb, naux, natm, b0, nth, first, ch[t].occ,
                ch[t].fitted + b0 * n * ch[t].o, own, s->fn_atm, -kfac * hyb, ch[t].half, ch[t].pairs,
                ch[t].orb_part, s->fock + ch[t].spin * nx * nn);
        if (status)
            break;
        const char *env_cxh = getenv("GDFT_COSX_HESS");
        const int use_cosx_hess = (hyb != 0.0 && m->natm > 0
            && ((env_cxh && env_cxh[0] != '0') || (!env_cxh && w->cosx != NULL && w->cosx_grid != NULL)));
        three_weights(&f, bl, w->D_f, ch, used, use_cosx_hess ? 0.0 : lambda, b0, nb, nth, wts);
        const gdft_mark kwm = gdft_arena_mark();
        double *keep_w = gdft_take((size_t)((int64_t)m->nbas * m->nbas + d->nsh) * sizeof(double));
        const double *kuse = keep;
        if (keep_w && w->schwarz) {
            wts_pair_bounds(keep, wts, d->offs, m->nbas, n, nb, nth, keep_w);
            memcpy(keep_w + (int64_t)m->nbas * m->nbas, keep + (int64_t)m->nbas * m->nbas,
                (size_t)(d->nsh - m->nbas) * sizeof(double));
            kuse = keep_w;
        }
        three_center(w, d, job, m, ci->eri3c_ipip, 0, cut[b], cut[b + 1], 9, 1, kuse, same);
        three_center(w, d, job, m, ci->eri3c_ipvip, 0, cut[b], cut[b + 1], 9, 2, kuse, cross);
        gdft_arena_free(kwm);
        int64_t nr = 0;
        for (int64_t p = 0; p < nb; p++)
            if (!p || own[p] != own[p - 1]) {
                range[3 * nr] = own[p], range[3 * nr + 1] = p, range[3 * nr + 2] = nb;
                if (nr)
                    range[3 * nr - 1] = p;
                nr++;
            }
        const gdft_mark lm = gdft_arena_mark();
        int64_t *atoms = range + 0, *lo = gdft_take((size_t)(3 * nr + 1) * sizeof(int64_t));
        status = !lo;
        if (!status) {
            for (int64_t r = 0; r < nr; r++)
                lo[r] = atoms[3 * r], lo[nr + r] = range[3 * r + 1], lo[2 * nr + r] = range[3 * r + 2];
            status = gdft_df_hess2(n, nb, natm, nr, nth, s->fn_atm, lo, lo + nr, lo + 2 * nr, wts, same, cross, NULL, NULL,
                s->hess);
        }
        gdft_arena_free(lm);
    }
    if (opt)
        ci->opt_del(&opt);
    free(first), free(same), free(cross), free(wts), free(work), free(keep), free(range), free(cut);
    /* metric second derivatives in double precision, weighted by c c^T + 2 lambda sum_ij c^ij c^ij T */
    if (!status) {
        double *dd = calloc((size_t)(18 * naux * naux), sizeof(double));
        double *mw_d = calloc((size_t)(naux * naux), sizeof(double));
        double *mw = used ? malloc((size_t)(naux * naux) * sizeof(double)) : NULL;
        status = !dd || !mw_d || (used && !mw);
        const int64_t fns[2] = { ci->eri2c_ipip, ci->eri2c_ipvip }, shs[2] = { m->nbas, d->nsh };
        for (int t = 0; t < 2 && !status; t++)
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, d->bas, d->nsh, d->env),
                dd + (size_t)t * 9 * (size_t)naux * (size_t)naux, d->offs, shs, shs, 0, 9, naux, naux,
                m->atm, m->natm, d->bas, d->nsh, d->env, nth);
        if (!status) {
            for (int64_t p = 0; p < naux; p++) {
                const double cp = f.coul_d[p];
                double *restrict row = mw_d + p * naux;
                for (int64_t q = 0; q < naux; q++)
                    row[q] = cp * f.coul_d[q];
            }
            for (int t = 0; t < used; t++) {
                const int64_t oo = ch[t].o * ch[t].o;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, oo, 2.0 * lambda, ch[t].coeff, oo, ch[t].coeff, oo,
                    0.0, mw, naux);
                for (int64_t e = 0; e < naux * naux; e++)
                    mw_d[e] += (double)mw[e];
            }
            mhess_d(naux, natm, f.aux_atm, dd, dd + 9 * (size_t)naux * (size_t)naux, mw_d, s->hess);
        }
        free(dd), free(mw_d), free(mw);
    }
    double *coul = status ? NULL : malloc((size_t)(nx * nn) * sizeof(double));
    double *gram = status ? NULL : malloc((size_t)(9 * natm * natm) * sizeof(double));
    status |= !coul || !gram;
    if (!status)
        status = gdft_df_jd(bl, naux, f.nfit, n, natm, nth, f.root, f.facs, f.metric, f.coul, df_orb, df_aux, proj,
            aux_coul, s->fn_atm, f.aux_atm, coul, gram);
    if (!status) {
        for (int e = 0; e < 9 * natm * natm; e++)
            s->hess[e] += gram[e];
        for (int t = 0; t < ns; t++)
            for (int64_t e = 0; e < nx * nn; e++)
                s->fock[t * nx * nn + e] += coul[e];
    }
    /* exchange: streamed derivative matrices and the Gram matrix of the fitting responses */
    double *kgram = status || !used ? NULL : malloc((size_t)(nx * nx) * sizeof(double));
    status |= used && !kgram;
    for (int t = 0, c = 0; t < nch && !status; t++) {
        if (!m->nel[t])
            continue;
        const chan_t *x = &ch[c++];
        status = df_chd_stream(bl, naux, n, x->o, natm, nth, f.metric, x->fitted, x->orb_part, s->fn_atm,
            f.aux_atm, -kfac * hyb, s->fock + t * nx * nn);
        const char *env_cxh_k = getenv("GDFT_COSX_HESS");
        const int skip_df_kgram = (hyb != 0.0 && m->natm > 0
            && ((env_cxh_k && env_cxh_k[0] != '0') || (!env_cxh_k && w->cosx != NULL && w->cosx_grid != NULL)));
        if (!status && !skip_df_kgram) {
            status = gdft_df_gram(bl, naux, f.nfit, n, x->o, natm, PAIR_BLK, nth, &w->df.mf, f.dmetric, x->half, x->pairs,
                x->fitpair, x->occ, f.aux_atm, s->fn_atm, kgram);
            if (status)
                break;
            for (int64_t i = 0; i < nx; i++)
                for (int64_t j = 0; j < nx; j++)
                    s->hess[at_pair(natm, i / 3, j / 3, (int)(i % 3), (int)(j % 3))] += 2.0 * lambda * (double)kgram[i * nx + j];
        } else if (status) {
            break;
        }
    }
    if (!status && m->natm >= 200 && gdft_fmm_marij_should_use(m->natm, m->xyz_f)) {
        gdft_marij mj = { 0 };
        if (!gdft_fmm_marij_init(&mj, m->natm, m->xyz_f, NULL, 8) && mj.n_far_pairs > 0) {
            const gdft_mark mjm = gdft_arena_mark();
            int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
            double *h_far = gdft_take_zeros((size_t)(nx * nx) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++)
                ao_atm[mu] = m->sh_atm[m->ao_sh[mu]];
            if (gdft_fmm_marij_hess_apply(&mj, n, ao_atm, NULL, w->D, nth, h_far) == 0) {
                for (int64_t i = 0; i < nx; i++)
                    for (int64_t j = 0; j < nx; j++)
                        s->hess[at_pair(natm, i / 3, j / 3, (int)(i % 3), (int)(j % 3))] += h_far[i * nx + j];
            }
            gdft_arena_free(mjm);
        }
        gdft_fmm_marij_free(&mj);
    }
    const char *env_cxh2 = getenv("GDFT_COSX_HESS");
    const int do_cosx_hess = (hyb != 0.0 && m->natm > 0
        && ((env_cxh2 && env_cxh2[0] != '0') || (!env_cxh2 && w->cosx != NULL && w->cosx_grid != NULL)));
    if (!status && do_cosx_hess) {
        const int reuse_cx = (w->cosx != NULL && w->cosx_grid != NULL);
        gdft_grid cg_loc = { 0 };
        gdft_cosx cx_loc = { 0 };
        const gdft_grid *cg_use = reuse_cx ? w->cosx_grid : &cg_loc;
        const gdft_cosx *cx_use = reuse_cx ? (const gdft_cosx *)w->cosx : &cx_loc;
        int cx_ok = reuse_cx;
        if (!reuse_cx) {
            gdft_grid_cosx_init(&cg_loc, m, nth);
            cx_ok = (gdft_cosx_init(&cx_loc, bl, ci, &m->xc_basis, &cg_loc.xc_grid, m->atm, m->natm, m->bas, m->nbas, m->env,
                m->ao_offs, w->schwarz, NULL, nth, gdft_cosx_pair_tol(job)) == 0);
        }
        if (cx_ok) {
            const gdft_mark cxm = gdft_arena_mark();
            int64_t *ao_atm = gdft_take((size_t)n * sizeof(int64_t));
            double *h_cx = gdft_take_zeros((size_t)(nx * nx) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++)
                ao_atm[mu] = m->sh_atm[m->ao_sh[mu]];
            if (gdft_cosx_hess_skel(cx_use, bl, ci, &m->xc_basis, &cg_use->xc_grid, m->atm, m->natm, m->bas, m->nbas,
                    m->env, (int)m->env_len, ao_atm, NULL, NULL, NULL, NULL, NULL, w->Ds_f, ns, hyb, nth, h_cx) == 0) {
                for (int64_t i = 0; i < nx; i++)
                    for (int64_t j = 0; j < nx; j++)
                        s->hess[at_pair(natm, i / 3, j / 3, (int)(i % 3), (int)(j % 3))] += h_cx[i * nx + j];
            }
            gdft_arena_free(cxm);
            if (!reuse_cx) gdft_cosx_free(&cx_loc);
        }
        if (!reuse_cx) gdft_grid_free(&cg_loc);
    }
    free(coul), free(gram), free(kgram), free(occ), free(proj), free(df_orb), free(df_aux), free(aux_coul);
    chan_free(&ch[0]), chan_free(&ch[1]);
    fit_free(&f);
    return status ? -1 : 0;
}

/* Exchange-only DF skeleton Hessian and Fock derivatives for range-separated long-range exchange (d->env has omega). */
/* Trim near-null eigendecomposition columns (1/lambda > 1e6) of a rank-deficient LR metric so float32
 * second-derivative contractions stay well-conditioned (energies agree to <1e-7 Ha). */
static int two_elec_ex(gdft_skel *s, const gdft_wfn *w, const gdft_dfit *d_in, double hyb, const gdft_job *job, const gdft_mol *m) {
    static const double _LR_INV_EIG_MAX = 1.0e15;
    gdft_dfit d_trim = *d_in;
    double *trim_rm12 = NULL, *trim_store = NULL;
    if (!d_in->mf.low && d_in->mf.rm12 && !d_in->pack) {
        const int64_t naux = d_in->naux, nfit = d_in->mf.nfit, nn = s->n * s->n;
        int64_t *keep_col = malloc((size_t)(nfit + 1) * sizeof(int64_t));
        int64_t nkeep = 0;
        if (keep_col) {
            for (int64_t k = 0; k < nfit; k++) {
                double norm2 = 0.0;
                for (int64_t p = 0; p < naux; p++) {
                    const double v = (double)d_in->mf.rm12[p * nfit + k];
                    norm2 += v * v;
                }
                if (norm2 <= _LR_INV_EIG_MAX)
                    keep_col[nkeep++] = k;
            }
            if (nkeep < nfit && nkeep > 0) {
                trim_rm12 = malloc((size_t)(naux * nkeep) * sizeof(double));
                trim_store = malloc((size_t)(nkeep * nn) * sizeof(double));
                if (trim_rm12 && trim_store) {
                    for (int64_t p = 0; p < naux; p++)
                        for (int64_t j = 0; j < nkeep; j++)
                            trim_rm12[p * nkeep + j] = d_in->mf.rm12[p * nfit + keep_col[j]];
                    for (int64_t j = 0; j < nkeep; j++)
                        memcpy(trim_store + j * nn, d_in->store + keep_col[j] * nn, (size_t)nn * sizeof(double));
                    d_trim.mf.rm12 = trim_rm12;
                    d_trim.mf.nfit = nkeep;
                    d_trim.nfit = nkeep;
                    d_trim.store = trim_store;
                } else {
                    free(trim_rm12), free(trim_store);
                    trim_rm12 = trim_store = NULL;
                }
            }
            free(keep_col);
        }
    }
    const gdft_dfit *d = &d_trim;
    const gdft_blas *bl = job->bl;
    const gdft_cint *ci = job->ci;
    const int64_t n = s->n, nn = n * n, nx = s->nx;
    const int natm = m->natm, ns = m->nspin, nth = job->nthreads;
    const double kfac = ns == 1 ? 0.5 : 1.0, lambda = -0.5 * kfac * hyb;
    fit_t f;
    chan_t ch[2] = { { 0 }, { 0 } };
    int status = fit_make(&f, w, d, job, m, 0);
    double *occ = malloc((size_t)(n * m->nocc + 1) * sizeof(double));
    status |= !occ;
    int used = 0;
    for (int t = 0; t < ns && !status; t++) {
        const int64_t no = m->nel[t];
        if (!no)
            continue;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < no; k++)
                occ[mu * no + k] = (double)(sqrt(ns == 1 ? 2.0 : 1.0) * w->C[(t * n + mu) * w->nmo + k]);
        status = chan_make(&ch[used], &f, bl, occ, no, t);
        used++;
    }
    const int64_t naux = status ? 0 : f.nax;
    const int64_t ibytes = (int64_t)(nth > 8 ? 512 : 64) << 20;
    int64_t limit = ibytes / (9 * nn * (int64_t)sizeof(double)), widest = 0;
    int64_t *cut = malloc((size_t)(d->nsh + 1) * sizeof(int64_t)), ncut = 0;
    status |= !cut;
    if (!status) {
        cut[0] = m->nbas;
        for (int64_t sh = m->nbas + 1; sh <= d->nsh; sh++)
            if (sh == d->nsh || d->offs[sh + 1] - d->offs[cut[ncut]] > limit)
                cut[++ncut] = sh;
        for (int64_t b = 0; b < ncut; b++) {
            const int64_t nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
            if (nb > widest)
                widest = nb;
        }
    }
    double *first = status ? NULL : malloc((size_t)(3 * nn * widest) * sizeof(double));
    double *same = status ? NULL : malloc((size_t)(9 * nn * widest) * sizeof(double));
    double *cross = status ? NULL : malloc((size_t)(9 * nn * widest) * sizeof(double));
    double *wts = status ? NULL : malloc((size_t)(nn * widest + 1) * sizeof(double));
    double *keep = malloc((size_t)(m->nbas * m->nbas + d->nsh) * sizeof(double));
    int64_t *range = malloc((size_t)(3 * (naux + 1)) * sizeof(int64_t));
    status |= !first || !same || !cross || !wts || !keep || !range;
    void *opt = NULL;
    if (!status) {
        const int64_t n2s = (int64_t)m->nbas * m->nbas;
        for (int64_t e = 0; e < n2s; e++)
            keep[e] = w->schwarz ? (double)w->schwarz[e] : 1.0;
        for (int64_t sh = m->nbas; sh < d->nsh; sh++) {
            double qk = 1.0;
            if (d->mf.scl) {
                qk = 0.0;
                const int64_t p0 = d->offs[sh] - n, p1 = d->offs[sh + 1] - n;
                for (int64_t p = p0; p < p1; p++) {
                    const double vp = d->mf.scl[p] > 0.0 ? (double)(1.0 / d->mf.scl[p]) : 1.0;
                    if (vp > qk)
                        qk = vp;
                }
            }
            keep[n2s + (sh - m->nbas)] = qk;
        }
        ci->opt_iperi3c(&opt, m->atm, m->natm, d->bas, d->nsh, d->env);
    }
    for (int64_t b = 0; b < ncut && !status; b++) {
        const int64_t b0 = d->offs[cut[b]] - n, nb = d->offs[cut[b + 1]] - d->offs[cut[b]];
        const int64_t *own = f.aux_atm + b0;
        three_center(w, d, job, m, ci->iperi3c, (int64_t)opt, cut[b], cut[b + 1], 3, 0, keep, first);
        for (int t = 0; t < used && !status; t++)
            status = df_chacc_stream(bl, n, ch[t].o, nb, naux, natm, b0, nth, first, ch[t].occ,
                ch[t].fitted + b0 * n * ch[t].o, own, s->fn_atm, -kfac * hyb, ch[t].half, ch[t].pairs,
                ch[t].orb_part, s->fock + ch[t].spin * nx * nn);
        if (status)
            break;
        three_weights(&f, bl, w->D_f, ch, used, lambda, b0, nb, nth, wts);
        const gdft_mark kwm = gdft_arena_mark();
        double *keep_w = gdft_take((size_t)((int64_t)m->nbas * m->nbas + d->nsh) * sizeof(double));
        const double *kuse = keep;
        if (keep_w && w->schwarz) {
            wts_pair_bounds(keep, wts, d->offs, m->nbas, n, nb, nth, keep_w);
            memcpy(keep_w + (int64_t)m->nbas * m->nbas, keep + (int64_t)m->nbas * m->nbas,
                (size_t)(d->nsh - m->nbas) * sizeof(double));
            kuse = keep_w;
        }
        three_center(w, d, job, m, ci->eri3c_ipip, 0, cut[b], cut[b + 1], 9, 1, kuse, same);
        three_center(w, d, job, m, ci->eri3c_ipvip, 0, cut[b], cut[b + 1], 9, 2, kuse, cross);
        gdft_arena_free(kwm);
        int64_t nr = 0;
        for (int64_t p = 0; p < nb; p++)
            if (!p || own[p] != own[p - 1]) {
                range[3 * nr] = own[p], range[3 * nr + 1] = p, range[3 * nr + 2] = nb;
                if (nr)
                    range[3 * nr - 1] = p;
                nr++;
            }
        const gdft_mark lm = gdft_arena_mark();
        int64_t *atoms = range + 0, *lo = gdft_take((size_t)(3 * nr + 1) * sizeof(int64_t));
        status = !lo;
        if (!status) {
            for (int64_t r = 0; r < nr; r++)
                lo[r] = atoms[3 * r], lo[nr + r] = range[3 * r + 1], lo[2 * nr + r] = range[3 * r + 2];
            status = gdft_df_hess2(n, nb, natm, nr, nth, s->fn_atm, lo, lo + nr, lo + 2 * nr, wts, same, cross, NULL, NULL,
                s->hess);
        }
        gdft_arena_free(lm);
    }
    if (opt)
        ci->opt_del(&opt);
    free(first), free(same), free(cross), free(wts), free(keep), free(range), free(cut);
    /* LR exchange 2c metric second derivatives in double precision to avoid near-null cancellation. */
    if (!status && used) {
        double *dd = calloc((size_t)(18 * naux * naux), sizeof(double));
        double *mw_d = calloc((size_t)(naux * naux), sizeof(double));
        double *mw = malloc((size_t)(naux * naux) * sizeof(double));
        status = !dd || !mw_d || !mw;
        const int64_t fns[2] = { ci->eri2c_ipip, ci->eri2c_ipvip }, shs[2] = { m->nbas, d->nsh };
        for (int t = 0; t < 2 && !status; t++)
            gdft_int_mat(fns[t], 0, gdft_query_work(fns[t], 2, m->atm, m->natm, d->bas, d->nsh, d->env),
                dd + (size_t)t * 9 * (size_t)naux * (size_t)naux, d->offs, shs, shs, 0, 9, naux, naux,
                m->atm, m->natm, d->bas, d->nsh, d->env, nth);
        if (!status) {
            for (int t = 0; t < used; t++) {
                const int64_t oo = ch[t].o * ch[t].o;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, naux, naux, oo, 2.0 * lambda, ch[t].coeff, oo, ch[t].coeff, oo,
                    0.0, mw, naux);
                for (int64_t e = 0; e < naux * naux; e++)
                    mw_d[e] += (double)mw[e];
            }
            mhess_d(naux, natm, f.aux_atm, dd, dd + 9 * (size_t)naux * (size_t)naux, mw_d, s->hess);
        }
        free(dd), free(mw_d), free(mw);
    }
    double *kgram = status || !used ? NULL : malloc((size_t)(nx * nx) * sizeof(double));
    status |= used && !kgram;
    for (int t = 0, c = 0; t < ns && !status; t++) {
        if (!m->nel[t])
            continue;
        const chan_t *x = &ch[c++];
        status = df_chd_stream(bl, naux, n, x->o, natm, nth, f.metric, x->fitted, x->orb_part, s->fn_atm,
            f.aux_atm, -kfac * hyb, s->fock + t * nx * nn);
        if (!status)
            status = gdft_df_gram(bl, naux, f.nfit, n, x->o, natm, PAIR_BLK, nth, &d->mf, f.dmetric, x->half, x->pairs,
                x->fitpair, x->occ, f.aux_atm, s->fn_atm, kgram);
        if (status)
            break;
        for (int64_t i = 0; i < nx; i++)
            for (int64_t j = 0; j < nx; j++)
                s->hess[at_pair(natm, i / 3, j / 3, (int)(i % 3), (int)(j % 3))] += 2.0 * lambda * (double)kgram[i * nx + j];
    }
    free(kgram), free(occ), free(trim_rm12), free(trim_store);
    chan_free(&ch[0]), chan_free(&ch[1]);
    fit_free(&f);
    return status ? -1 : 0;
}

/* ground-state spin densities rho (2, np), gradients (2, 3, np) and the kernels at them */
int td_xc_ground(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid, double *rho,
    double *grad, td_kern *k) {
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk];
    const int ns = m->nspin, level = job->func->level;
    double *fields = malloc((size_t)(ns * 5 * np) * sizeof(double));
    double *tau = level == 2 ? malloc((size_t)(2 * np) * sizeof(double)) : NULL;
    if (!fields || (level == 2 && !tau) || gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, w->Ds_f, job->nthreads, fields))
        return free(fields), free(tau), -1;
    for (int s = 0; s < 2; s++) {
        const double *src = fields + (ns == 2 ? s : 0) * 5 * np;
        const double part = ns == 2 ? 1.0 : 0.5;
        for (int64_t p = 0; p < np; p++)
            rho[s * np + p] = part * src[p];
        if (tau)
            for (int64_t p = 0; p < np; p++)
                tau[s * np + p] = part * src[4 * np + p];
        for (int x = 0; x < 3; x++)
#pragma omp simd
            for (int64_t p = 0; p < np; p++)
                grad[(s * 3 + x) * np + p] = level ? part * src[(1 + x) * np + p] : 0.0;
    }
    int st = td_kern_make_mgga(&job->func->fxc, np, rho, grad, tau, job->nthreads, k);
    free(fields), free(tau);
    return st;
}

static int xc_part(gdft_skel *s, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid) {
    const int64_t np = grid->xc_grid.blks[grid->xc_grid.nblk], n = s->n, nx = s->nx;
    const int ns = m->nspin, natm = m->natm, level = job->func->level, nc = level == 2 ? 5 : (level ? 4 : 1);
    double *rho = malloc((size_t)(8 * np) * sizeof(double)), *grad = rho ? rho + 2 * np : NULL;
    double *pot = malloc((size_t)(ns * nc * np) * sizeof(double));
    double *map = malloc((size_t)(ns * nc * ns * nc * np) * sizeof(double));
    double *hess = malloc((size_t)(9 * natm * natm) * sizeof(double));
    double *vx = malloc((size_t)(ns * nx * n * n) * sizeof(double));
    td_kern k = { 0 };
    int status = !rho || !pot || !map || !hess || !vx || td_xc_ground(w, job, m, grid, rho, grad, &k);
    if (!status)
        status = td_kern_map(&k, grad, np, nc, ns, 1.0, job->nthreads, map);
    if (!status) {
        for (int t = 0; t < ns; t++) {
            double *out = pot + t * nc * np;
            memcpy(out, k.v0 + t * np, (size_t)np * sizeof(double));
            for (int x = 0; x < 3 && level; x++) {
                const double *restrict own = k.h0 + 2 * t * np, *restrict mix = k.h0 + np;
                const double *restrict a = grad + (t * 3 + x) * np, *restrict b = grad + ((1 - t) * 3 + x) * np;
                double *restrict v = out + (1 + x) * np;
#pragma omp simd
                for (int64_t p = 0; p < np; p++)
                    v[p] = 2.0 * own[p] * a[p] + mix[p] * b[p];
            }
            if (level == 2)
                memcpy(out + 4 * np, k.t0 + t * np, (size_t)np * sizeof(double));
        }
        const int64_t *own_g = natm > 1 ? (grid->blks + grid->nblk + 1) : NULL;
        status = gdft_xc_nuc_mov(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, s->fn_atm, own_g,
            ns == 1 ? w->D_f : w->Ds_f, pot, map, job->nthreads, hess, vx);
    }
    if (!status) {
        /* Becke quadrature weight derivatives: d2w*e_xc, dw*de_xc + sym, and skeleton Fock dw*v_xc*phi*phi */
        if (natm > 1 && np > 0) {
            const int64_t nn_atm = (int64_t)natm * (int64_t)natm;
            const int64_t *own = grid->blks + grid->nblk + 1;
            const double *rad_wts = grid->wts + np, *inv_dist = grid->wts + 2 * np, *adj = inv_dist + nn_atm;
            const int nsig = ns == 1 ? 1 : 3;
            double *fld = malloc((size_t)(ns * 5 * np) * sizeof(double));
            double *erho = malloc((size_t)(ns * np) * sizeof(double));
            double *esig = calloc((size_t)(nsig * np), sizeof(double));
            double *etau = calloc((size_t)(ns * np), sizeof(double));
            double *exc = calloc((size_t)np, sizeof(double));
            double *vr = calloc((size_t)(ns * np), sizeof(double));
            double *vs = calloc((size_t)(nsig * np), sizeof(double));
            double *vt = calloc((size_t)(ns * np), sizeof(double));
            status = !fld || !erho || !esig || !etau || !exc || !vr || !vs || !vt
                || gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, ns == 1 ? w->D_f : w->Ds_f, job->nthreads, fld);
            if (!status) {
                for (int64_t p = 0; p < np; p++) {
                    if (ns == 1) {
                        erho[p] = fld[p] > 0.0 ? fld[p] : 0.0;
                        if (level) {
                            const double gx = fld[np + p], gy = fld[2 * np + p], gz = fld[3 * np + p];
                            esig[p] = gx * gx + gy * gy + gz * gz;
                        }
                        if (level == 2)
                            etau[p] = fld[4 * np + p] > 0.0 ? fld[4 * np + p] : 0.0;
                    } else {
                        const double ra = fld[p] > 0.0 ? fld[p] : 0.0;
                        const double rb = fld[5 * np + p] > 0.0 ? fld[5 * np + p] : 0.0;
                        erho[2 * p] = ra, erho[2 * p + 1] = rb;
                        if (level) {
                            const double gax = fld[np + p], gay = fld[2 * np + p], gaz = fld[3 * np + p];
                            const double gbx = fld[6 * np + p], gby = fld[7 * np + p], gbz = fld[8 * np + p];
                            esig[3 * p] = gax * gax + gay * gay + gaz * gaz;
                            esig[3 * p + 1] = gax * gbx + gay * gby + gaz * gbz;
                            esig[3 * p + 2] = gbx * gbx + gby * gby + gbz * gbz;
                        }
                        if (level == 2) {
                            etau[2 * p] = fld[4 * np + p] > 0.0 ? fld[4 * np + p] : 0.0;
                            etau[2 * p + 1] = fld[9 * np + p] > 0.0 ? fld[9 * np + p] : 0.0;
                        }
                    }
                }
                gdft_xc_eval(&job->func->xc, ns, np, erho, esig, etau, exc, vr, vs, vt, job->nthreads);
                for (int64_t p = 0; p < np; p++) {
                    const double rtot = ns == 1 ? erho[p] : (erho[2 * p] + erho[2 * p + 1]);
                    exc[p] *= rtot;
                }
                gdft_becke_hess(grid->pts, own, rad_wts, np, m->xyz_f, natm, inv_dist, adj, 3, exc, hess, job->nthreads);
                status = gdft_xc_wt_hess(&m->xc_basis, &grid->xc_grid, job->bl, ns, level, natm, s->fn_atm,
                    m->xyz_f, own, rad_wts, inv_dist, adj, ns == 1 ? w->D_f : w->Ds_f, pot, job->nthreads,
                    hess, vx);
            }
            free(fld), free(erho), free(esig), free(etau), free(exc), free(vr), free(vs), free(vt);
        }

        if (!status) {
            for (int64_t e = 0; e < ns * nx * n * n; e++)
                s->fock[e] += vx[e];
        }

        if (!status && natm > 1) {
            /* Komornicki-Fitzgerald exact translational invariance on the complete XC Hessian
             * (basis derivatives + Becke/SSF weight derivatives): H_AA = -sum_{B!=A} H_AB. */
            for (int A = 0; A < natm; A++)
                for (int B = A + 1; B < natm; B++)
                    for (int a = 0; a < 3; a++)
                        for (int b = 0; b < 3; b++) {
                            const int iab = ((A * natm + B) * 3 + a) * 3 + b;
                            const int iba = ((B * natm + A) * 3 + b) * 3 + a;
                            const double v = 0.5 * (hess[iab] + hess[iba]);
                            hess[iab] = v;
                            hess[iba] = v;
                        }
            for (int A = 0; A < natm; A++)
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        double sum = 0.0;
                        for (int B = 0; B < natm; B++) {
                            if (B != A)
                                sum += hess[((A * natm + B) * 3 + a) * 3 + b];
                        }
                        hess[((A * natm + A) * 3 + a) * 3 + b] = -sum;
                    }
        }
        if (!status) {
            for (int e = 0; e < 9 * natm * natm; e++)
                s->hess[e] += (double)hess[e];
        }
    }
    td_kern_free(&k);
    free(rho), free(pot), free(map), free(hess), free(vx);
    return status ? -1 : 0;
}

int gdft_skel_make(gdft_skel *s, const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid) {
    GDFT_SPAN_FN("drv");
    const int64_t n = w->n, nn = n * n, nx = 3 * (int64_t)m->natm;
    const int ns = m->nspin;
    *s = (gdft_skel) { .n = n, .nx = nx };
    s->hess = calloc((size_t)(9 * m->natm * m->natm), sizeof(double));
    s->fock = calloc((size_t)(ns * nx * nn), sizeof(double));
    s->ovlp = calloc((size_t)(nx * nn), sizeof(double));
    s->fn_atm = malloc((size_t)n * sizeof(int64_t));
    double *core = calloc((size_t)(nx * nn), sizeof(double));
    int status = !s->hess || !s->fock || !s->ovlp || !s->fn_atm || !core;
    const int skel_phases = 1 + (job->func->is_dft ? 1 : 0) + (w->solv ? 1 : 0);
    int skel_done = 0;
    if (!status) {
        if (job->on_cphf)
            job->on_cphf(job->cphf_ctx, 0, 0, 0.0, 0.0, skel_done, skel_phases);
        const int64_t *restrict ao_sh = m->ao_sh, *restrict sh_atm = m->sh_atm;
        int64_t *restrict fn_atm = s->fn_atm;
#pragma omp simd
        for (int64_t mu = 0; mu < n; mu++)
            fn_atm[mu] = sh_atm[ao_sh[mu]];
        nuc_repulsion(m, s->hess);
        status = one_elec(s, w, job, m, core);
    }
    for (int t = 0; t < ns && !status; t++)
        memcpy(s->fock + t * nx * nn, core, (size_t)(nx * nn) * sizeof(double));
    free(core);
    if (!status)
        status = two_elec(s, w, job, m);
    if (!status && job->func->hyb_lr != 0.0 && w->df_lr.store)
        status = two_elec_ex(s, w, &w->df_lr, (double)job->func->hyb_lr, job, m);
    skel_done++;
    if (!status && job->func->is_dft) {
        if (job->on_cphf)
            job->on_cphf(job->cphf_ctx, 1, 0, 0.0, 0.0, skel_done, skel_phases);
        status = xc_part(s, w, job, m, grid);
        skel_done++;
    }
    if (!status && w->solv) {
        if (job->on_cphf)
            job->on_cphf(job->cphf_ctx, 2, 0, 0.0, 0.0, skel_done, skel_phases);
        status = gdft_solv_hess(job, m, w->D_f, ns, s->hess, s->fock);
        skel_done++;
    }
    if (status)
        gdft_skel_free(s);
    return status ? -1 : 0;
}
