#include "gdft_arena.h"
/* DensityFit thresholds: three-center screening (job->dfit_tol, the Convergence leg; non-positive keeps
 * _DFIT_TOL), the metric relative-eigenvalue cutoff (job->dfit_metric_tol, the InvToler leg; non-positive keeps
 * _DFIT_METRIC_TOL), and the derivative screening of the fitted gradient (_DFIT_GRAD_TOL). Tightening any of them
 * refines the fit at higher integral cost; loosening past the defaults degrades the fitted Coulomb/exchange the
 * SCF, gradient, and correlated legs consume. */
static const double _DFIT_TOL = 1e-11, _DFIT_METRIC_TOL = 1e-10, _DFIT_GRAD_TOL = 1e-11;
/* Density-fitting setup and gradient over a caller-supplied auxiliary basis. */
#include <stdatomic.h>
#include "gdft_gbs.h"
#include "gdft_parallel.h"
#include "priv.h"

void gdft_3c_stream_free(void *stream);
void gdft_3c_stream_set_opt(void *stream, void *opt, void (*opt_del)(void **));
void gdft_3c_stream_fill_cache(void *stream, int64_t nthreads);
size_t gdft_3c_stream_cache_bytes(const void *stream);
int gdft_df_is_pk(const double *store);
void gdft_df_pk_free(void *store);
size_t gdft_df_pk_bytes(const double *store);
void gdft_df_pk_unpack_one(const double *store, int64_t p, double *restrict full);
int gdft_df_is_lazy_pk(const double *store);
int gdft_df_pk_ensure(const double *store);
int64_t gdft_df_make_lazy(const void *blas, int64_t fn2, int64_t w2, int64_t fn3, int64_t w3,
    void (*opt_new)(void **, int *, int, int *, int, double *), void (*opt_del)(void **),
    const int64_t *offs, int64_t norb, const double *schwarz, double tol, double metric_tol,
    int *atm, int64_t natm, int *bas, int64_t nbas, double *env, int64_t env_len,
    gdft_metfac *mf, double **store, int64_t nthreads);

typedef struct {
    _Atomic int refs;
    int kind;
    double *data;
    gdft_metfac mf;
} df_store_rc_t;

static df_store_rc_t *df_store_rc_init(double *data, const gdft_metfac *mf, int kind) {
    if (!data) return NULL;
    df_store_rc_t *rc = malloc(sizeof(*rc));
    if (!rc) return NULL;
    atomic_init(&rc->refs, 1);
    rc->kind = kind;
    rc->data = data;
    rc->mf = *mf;
    return rc;
}

static void df_store_rc_retain(df_store_rc_t *rc) {
    if (rc) atomic_fetch_add_explicit(&rc->refs, 1, memory_order_relaxed);
}

static void df_store_free_raw(double *data, int kind) {
    if (!data)
        return;
    if (kind == 2)
        gdft_3c_stream_free(data);
    else if (kind == 3 || gdft_df_is_pk(data))
        gdft_df_pk_free(data);
    else
        gdft_big_free(data);
}

static void df_store_rc_release(df_store_rc_t *rc, double *fallback, gdft_metfac *mf_fallback, int kind) {
    if (rc) {
        if (atomic_fetch_sub_explicit(&rc->refs, 1, memory_order_acq_rel) == 1) {
            df_store_free_raw(rc->data, rc->kind);
            gdft_metfac_free(&rc->mf);
            free(rc);
        }
    } else {
        df_store_free_raw(fallback, kind);
        if (mf_fallback)
            gdft_metfac_free(mf_fallback);
    }
}

/* Geometry- and basis-keyed in-memory DF cache (8-slot LRU, thread-safe, atexit-cleaned).
 * Reuses factored metric and 3-center tensors across Opt Freq, Link1, Counterpoise, and ONIOM.
 * Packed J-only jobs stream Direct-RI-J on the fly (pack == 2) with O(N_aux + N_pairs) memory. */
enum {
    _DF_CACHE_CAP = 64
};
typedef struct {
    int valid;
    uint64_t hash;
    int64_t nsh, env_len, naux, nao, nbas, kept, store_len;
    int pack, cartd, necp;
    double omega, tol, metric_tol;
    int *bas;
    double *env;
    int64_t *offs;
    gdft_metfac mf;
    double *store;
    df_store_rc_t *store_rc;
    uint64_t stamp;
} df_cache_slot_t;

static _Thread_local df_cache_slot_t _df_cache[_DF_CACHE_CAP];
static _Thread_local uint64_t _df_cache_tick = 0;
static _Thread_local int _df_cache_atexit_set = 0;

static uint64_t fnv1a_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void df_cache_slot_free(df_cache_slot_t *s) {
    if (!s->valid)
        return;
    free(s->bas), free(s->env), free(s->offs);
    df_store_rc_release(s->store_rc, s->store, &s->mf, s->pack == 2 ? 2 : (gdft_df_is_pk(s->store) ? 3 : 0));
    memset(s, 0, sizeof(*s));
}

static void df_cache_clear(void) {
    for (int i = 0; i < _DF_CACHE_CAP; i++)
        df_cache_slot_free(&_df_cache[i]);
}

void gdft_dfit_free(gdft_dfit *d) {
    df_store_rc_release((df_store_rc_t *)d->store_rc, d->store, &d->mf, d->pack == 2 ? 2 : (gdft_df_is_pk(d->store) ? 3 : 0));
    free(d->env), free(d->bas), free(d->offs);
    memset(d, 0, sizeof(*d));
}

static double *dfit_init_core(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, double omega, int force_pack, int lazy_ri, const gdft_elem *aux_elems, int aux_nelem) {
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    const double tol = job->dfit_tol > 0.0 ? job->dfit_tol : _DFIT_TOL;
    const double metric_tol = job->dfit_metric_tol > 0.0 ? job->dfit_metric_tol : (omega > 0.0 ? 1e-12 : _DFIT_METRIC_TOL);
    const gdft_elem *eb[128] = { 0 };
    const gdft_elem *ob[128] = { 0 };
    gdft_elem gen_aux[128];
    uint8_t gen_used[128] = { 0 };
    memset(gen_aux, 0, sizeof(gen_aux));
    int64_t nsh = m->nbas, nprim = 0, env_len = PTR_ENV_START;
    for (int k = 0; k < aux_nelem; k++)
        eb[aux_elems[k].z] = &aux_elems[k];
    for (int k = 0; k < job->nelem; k++)
        ob[job->elems[k].z] = &job->elems[k];
    for (int a = 0; a < m->natm; a++) {
        const int z = m->z[a];
        if (!eb[z]) {
            if (!ob[z] || gdft_autoaux_build(ob[z], &gen_aux[z])) {
                for (int g = 0; g < 128; g++)
                    if (gen_used[g])
                        gdft_autoaux_free(&gen_aux[g]);
                return NULL;
            }
            gen_used[z] = 1;
            eb[z] = &gen_aux[z];
        }
        nsh += eb[z]->nshell;
        for (int s = 0; s < eb[z]->nshell; s++)
            nprim += eb[z]->shs[s].nprim;
    }
    for (int s = 0; s < m->nbas; s++) {
        const int *b = m->bas + s * BAS_SLOTS;
        const int64_t end = b[PTR_COEFF] + b[NPRIM_OF] * b[NCTR_OF];
        if (end > env_len)
            env_len = end;
    }
    double *env = calloc((size_t)(env_len + 2 * nprim), sizeof(double));
    int *bas = calloc((size_t)(nsh * BAS_SLOTS), sizeof(int));
    int64_t *offs = calloc((size_t)(nsh + 1), sizeof(int64_t));
    memcpy(env, m->env, (size_t)env_len * sizeof(double));
    if (omega > 0.0)
        env[8] = omega;
    memcpy(bas, m->bas, (size_t)(m->nbas * BAS_SLOTS) * sizeof(int));
    memcpy(offs, m->ao_offs, (size_t)m->nbas * sizeof(int64_t));
    offs[m->nbas] = m->nao;
    int64_t sh = m->nbas;
    for (int a = 0; a < m->natm; a++)
        for (int s = 0; s < eb[m->z[a]]->nshell; s++, sh++) {
            const gdft_sh *x = &eb[m->z[a]]->shs[s];
            int *b = bas + sh * BAS_SLOTS;
            b[ATOM_OF] = a, b[ANG_OF] = x->l, b[NPRIM_OF] = x->nprim, b[NCTR_OF] = 1;
            b[PTR_EXP] = (int)env_len;
            for (int i = 0; i < x->nprim; i++)
                env[env_len++] = x->expn[i];
            b[PTR_COEFF] = (int)env_len;
            for (int i = 0; i < x->nprim; i++)
                env[env_len++] = x->coeffs[i];
            offs[sh + 1] = offs[sh] + gdft_nfn(x->l, 0);
        }
    const int cache_slots = 8 < _DF_CACHE_CAP ? 8 : _DF_CACHE_CAP;
    const size_t lru_budget = 256ULL << 20;
    const int64_t n = m->nao, naux = offs[nsh] - n;
    const int pack_req = omega > 0.0 ? 0 : (force_pack || job->func->hyb_x == 0.0);
    const int pack = pack_req ? 2 : 0;
    const int use_lazy_ri = (lazy_ri && omega == 0.0 && !pack_req && !force_pack);
    const int make_pack = pack_req ? 2 : (use_lazy_ri ? 4 : 3);
    double *store = NULL;
    gdft_metfac mf = { 0 };
    int64_t kept = 0;

    /* Check geometry+basis-keyed in-memory DF cache */
    const int64_t nbas_orb = m->nbas;
    const int cartd = job->cartd, necp = m->necp;
    uint64_t key_h = 14695981039346656037ULL;
    key_h = fnv1a_bytes(key_h, &nsh, sizeof(nsh));
    key_h = fnv1a_bytes(key_h, &env_len, sizeof(env_len));
    key_h = fnv1a_bytes(key_h, &naux, sizeof(naux));
    key_h = fnv1a_bytes(key_h, &n, sizeof(n));
    key_h = fnv1a_bytes(key_h, &nbas_orb, sizeof(nbas_orb));
    key_h = fnv1a_bytes(key_h, &make_pack, sizeof(make_pack));
    key_h = fnv1a_bytes(key_h, &cartd, sizeof(cartd));
    key_h = fnv1a_bytes(key_h, &necp, sizeof(necp));
    key_h = fnv1a_bytes(key_h, &omega, sizeof(omega));
    key_h = fnv1a_bytes(key_h, &tol, sizeof(tol));
    key_h = fnv1a_bytes(key_h, &metric_tol, sizeof(metric_tol));
    key_h = fnv1a_bytes(key_h, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int));
    key_h = fnv1a_bytes(key_h, env, (size_t)env_len * sizeof(double));
    key_h = fnv1a_bytes(key_h, offs, (size_t)(nsh + 1) * sizeof(int64_t));
    df_store_rc_t *store_rc = NULL;
    int cache_hit = 0;
    for (int i = 0; i < cache_slots; i++) {
        df_cache_slot_t *sl = &_df_cache[i];
        if (sl->valid && sl->hash == key_h && sl->nsh == nsh && sl->env_len == env_len
            && sl->naux == naux && sl->nao == n && sl->nbas == nbas_orb && sl->pack == make_pack
            && sl->cartd == cartd && sl->necp == necp && sl->omega == omega
            && sl->tol == tol && sl->metric_tol == metric_tol
            && memcmp(sl->bas, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int)) == 0
            && memcmp(sl->env, env, (size_t)env_len * sizeof(double)) == 0
            && memcmp(sl->offs, offs, (size_t)(nsh + 1) * sizeof(int64_t)) == 0) {
            if (sl->store_rc && !sl->mf.h2_ulv) {
                df_store_rc_retain(sl->store_rc);
                mf = sl->store_rc->mf;
                store = sl->store;
                store_rc = sl->store_rc;
                kept = sl->kept;
                sl->stamp = ++_df_cache_tick;
                cache_hit = 1;
            }
            break;
        }
    }

    if (!cache_hit) {

        const int64_t est_len = (make_pack == 2) ? (naux * naux) : (make_pack ? (naux * (n * (n + 1) / 2)) : (naux * n * n));
        const size_t est_bytes = (size_t)est_len * sizeof(double);
        size_t pre_used = 0;
        for (int i = 0; i < cache_slots; i++)
            if (_df_cache[i].valid)
                pre_used += (size_t)_df_cache[i].store_len * sizeof(double);
        while (pre_used > 0 && pre_used + est_bytes > lru_budget) {
            int oldest = -1;
            for (int i = 0; i < cache_slots; i++)
                if (_df_cache[i].valid && (oldest < 0 || _df_cache[i].stamp < _df_cache[oldest].stamp))
                    oldest = i;
            if (oldest < 0)
                break;
            pre_used -= (size_t)_df_cache[oldest].store_len * sizeof(double);
            df_cache_slot_free(&_df_cache[oldest]);
        }
        void *opt = NULL;
        const int64_t w2 = gdft_query_work(ci->eri2c, 2, (int *)m->atm, m->natm, bas, nsh, env);
        const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, bas, nsh, env);
        if (make_pack == 4) {
            kept = gdft_df_make_lazy(job->bl, ci->eri2c, w2, ci->eri3c, w3, ci->opt_eri3c, ci->opt_del,
                offs, m->nbas, schwarz, tol, metric_tol, (int *)m->atm, m->natm, bas, nsh, env, env_len,
                &mf, &store, nthreads);
        } else {
            ci->opt_eri3c(&opt, (int *)m->atm, m->natm, bas, nsh, env);
            kept = gdft_df_make(job->bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
                schwarz, tol, metric_tol, (int *)m->atm, m->natm, bas, nsh, env, make_pack, &mf, &store, nthreads);
        }
        if (pack == 2 && store && kept > 0) {
            gdft_stream_cfg scfg;
            gdft_stream_cfg_init(&scfg);
            if (job->stream_qqr_ext_fac > 0.0)
                scfg.qqr_ext_fac = job->stream_qqr_ext_fac;
            if (job->stream_dtol_fac > 0.0)
                scfg.dtol_fac = job->stream_dtol_fac;
            if (job->marij_cell_h > 0.0)
                scfg.marij_cell_h = job->marij_cell_h;
            if (job->marij_ovlp_max > 0.0)
                scfg.marij_ovlp_max = job->marij_ovlp_max;
            if (job->marij_mp_fac > 0.0)
                scfg.marij_mp_fac = job->marij_mp_fac;
            for (int l = 0; l < 5; l++)
                if (job->marij_ws[l] > 0.0)
                    scfg.marij_ws[l] = job->marij_ws[l];
            gdft_3c_stream_set_cfg(store, &scfg);
            gdft_3c_stream_set_opt(store, opt, ci->opt_del);
            gdft_3c_stream_fill_cache(store, nthreads);
            opt = NULL;
        }
        ci->opt_del(&opt);
        /* Cache DF tensors within a bounded total-memory LRU budget for reuse across Counterpoise / Opt Freq / Link1. */
        const int64_t store_len = (make_pack == 2)
            ? (naux * naux + (int64_t)(gdft_3c_stream_cache_bytes(store) / sizeof(double)))
            : ((make_pack == 3 || make_pack == 4) ? (int64_t)(gdft_df_pk_bytes(store) / sizeof(double))
                                                  : (make_pack ? (naux * (n * (n + 1) / 2)) : (kept * n * n)));
        const size_t store_bytes = (size_t)store_len * sizeof(double);
        if (store && kept > 0) {
            if (!_df_cache_atexit_set) {
                atexit(df_cache_clear);
                _df_cache_atexit_set = 1;
            }
            size_t used_bytes = 0;
            for (int i = 0; i < cache_slots; i++)
                if (_df_cache[i].valid)
                    used_bytes += (size_t)_df_cache[i].store_len * sizeof(double);
            while (used_bytes + store_bytes > lru_budget) {
                int oldest = -1;
                for (int i = 0; i < cache_slots; i++) {
                    if (_df_cache[i].valid && (oldest < 0 || _df_cache[i].stamp < _df_cache[oldest].stamp))
                        oldest = i;
                }
                if (oldest < 0)
                    break;
                used_bytes -= (size_t)_df_cache[oldest].store_len * sizeof(double);
                df_cache_slot_free(&_df_cache[oldest]);
            }
            int victim = 0;
            for (int i = 0; i < cache_slots; i++) {
                if (!_df_cache[i].valid) {
                    victim = i;
                    break;
                }
                if (_df_cache[i].stamp < _df_cache[victim].stamp)
                    victim = i;
            }
            df_cache_slot_t *sl = &_df_cache[victim];
            df_cache_slot_free(sl);
            store_rc = !mf.h2_ulv ? df_store_rc_init(store, &mf, make_pack == 2 ? 2 : (make_pack == 3 ? 3 : 0)) : NULL;
            sl->bas = malloc((size_t)(nsh * BAS_SLOTS) * sizeof(int));
            sl->env = malloc((size_t)env_len * sizeof(double));
            sl->offs = malloc((size_t)(nsh + 1) * sizeof(int64_t));
            if (store_rc && sl->bas && sl->env && sl->offs) {
                memcpy(sl->bas, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int));
                memcpy(sl->env, env, (size_t)env_len * sizeof(double));
                memcpy(sl->offs, offs, (size_t)(nsh + 1) * sizeof(int64_t));
                df_store_rc_retain(store_rc);
                sl->mf = mf;
                sl->store = store;
                sl->store_rc = store_rc;
                sl->hash = key_h, sl->nsh = nsh, sl->env_len = env_len, sl->naux = naux;
                sl->nao = n, sl->nbas = nbas_orb, sl->cartd = cartd, sl->necp = necp;
                sl->kept = kept, sl->store_len = store_len, sl->pack = make_pack;
                sl->omega = omega, sl->tol = tol, sl->metric_tol = metric_tol;
                sl->stamp = ++_df_cache_tick;
                sl->valid = 1;
            } else {
                free(sl->bas), free(sl->env), free(sl->offs);
                gdft_metfac_free(&sl->mf);
                memset(sl, 0, sizeof(*sl));
            }
                }
    }
    for (int g = 0; g < 128; g++)
        if (gen_used[g])
            gdft_autoaux_free(&gen_aux[g]);
    *ctx = (gdft_dfit) { store, pack, mf, env, bas, offs, naux, kept, nsh, store_rc };
    return store;
}

double *gdft_dfit_init_omega(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, double omega) {
    return dfit_init_core(ctx, job, m, schwarz, omega, 0, 0, job->aux, job->naux);
}

double *gdft_dfit_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz) {
    return dfit_init_core(ctx, job, m, schwarz, 0.0, 0, 0, job->aux, job->naux);
}

double *gdft_dfit_init_aux(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz, const gdft_elem *aux, int naux) {
    return dfit_init_core(ctx, job, m, schwarz, 0.0, 0, 1, aux, naux);
}

double *gdft_dfit_init_pack(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz) {
    return dfit_init_core(ctx, job, m, schwarz, 0.0, 1, 0, job->aux, job->naux);
}

/* adds the fitted two-electron gradient of the total density; occ holds L_s with D_s = L_s L_s^T of nset orbital
 * sets, D itself for one set and the two spin densities for two */
int gdft_dfit_grad(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *dens, const double *const *occ, const int64_t *no, int nset, double *grad) {
    const gdft_cint *ci = job->ci;
    /* the kernel takes hyb_x / 4 sum_s tr(D_s K_s), and unrestricted exchange is twice that */
    const double hyb_x = (double)nset * job->func->hyb_x;
    const int nthreads = job->nthreads;
    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const double gtol = job->dfit_grad_tol > 0.0 ? job->dfit_grad_tol : _DFIT_GRAD_TOL;
    const int bad = gdft_df_grad(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->store,
        &d->mf, d->pack, d->offs, m->nbas, schwarz, dens, occ, no, nset, hyb_x, gtol, (int *)m->atm,
        m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    ci->opt_del(&opt);
    return bad;
}

int gdft_dfit_grad_lr(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *const *occ, const int64_t *no, int nset, double hyb_lr, double *grad) {
    const gdft_cint *ci = job->ci;
    const double hyb_x = (double)nset * hyb_lr;
    const int nthreads = job->nthreads;
    const gdft_mark amark = gdft_arena_mark();
    double *zero_d = gdft_take_zeros((size_t)(m->nao * m->nao) * sizeof(double));
    if (!zero_d) {
        gdft_arena_free(amark);
        return -1;
    }
    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const double gtol = job->dfit_grad_tol > 0.0 ? job->dfit_grad_tol : _DFIT_GRAD_TOL;
    const int bad = gdft_df_grad(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->store,
        &d->mf, d->pack, d->offs, m->nbas, schwarz, zero_d, occ, no, nset, hyb_x, gtol,
        (int *)m->atm, m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    ci->opt_del(&opt);
    gdft_arena_free(amark);
    return bad;
}

int gdft_df_bpq(const gdft_blas *bl, const gdft_job *job, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t m,
    const double *store, const double *C, double *bpq) {
    if (nfit <= 0 || n <= 0 || m <= 0)
        return 0;
    const gdft_mark amark = gdft_arena_mark();
    double *ca = gdft_take((size_t)(n * m) * sizeof(double));
    if (!ca) {
        gdft_arena_free(amark);
        return -1;
    }
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t p = 0; p < m; p++)
            ca[mu * m + p] = C[mu * nmo + core + p];
#ifdef _OPENMP
    const int nth = omp_in_parallel() ? 1 : omp_get_max_threads();
#else
    const int nth = 1;
#endif
    const int par_thr = (bl->set_threads || nth <= 1 || gdft_blas_single_thr()) ? nth : 1;
    const int saved = (par_thr > 1 && nfit >= 4 && bl->set_threads && bl->get_threads) ? bl->get_threads() : 0;
    if (saved > 0)
        bl->set_threads(1);
    (void)job;
    const size_t per_p = (size_t)(n * m) * sizeof(double);
    const size_t pb_cap = 8ULL << 20;
    const int64_t pb_max = 16;
    int64_t pb = (per_p > 0 && per_p < pb_cap) ? (int64_t)(pb_cap / per_p) : 1;
    if (pb > pb_max)
        pb = pb_max;
    if (pb < 1)
        pb = 1;
    if (pb > nfit)
        pb = nfit;
    if (gdft_df_is_lazy_pk(store) && gdft_df_pk_ensure(store) != 0) {
        gdft_arena_free(amark);
        return -1;
    }
    const int is_pk = gdft_df_is_pk(store);
    const int64_t nn = n * n, mm = m * m;
    int err = 0;
#pragma omp parallel num_threads(par_thr)
    {
        const gdft_mark tmark = gdft_arena_mark();
        double *tmp = gdft_take((size_t)(pb * n * m) * sizeof(double));
        double *bfull = is_pk ? gdft_take((size_t)nn * sizeof(double)) : NULL;
        const int ok = (tmp != NULL && (!is_pk || bfull != NULL));
        if (!ok) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            err = 1;
        }
#pragma omp for schedule(static)
        for (int64_t p0 = 0; p0 < nfit; p0 += pb) {
            if (!ok)
                continue;
            const int64_t pn = (nfit - p0) < pb ? (nfit - p0) : pb;
            if (is_pk) {
                for (int64_t q = 0; q < pn; q++) {
                    gdft_df_pk_unpack_one(store, p0 + q, bfull);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, m, n, 1.0, bfull, n, ca, m, 0.0, tmp, m);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, ca, m, tmp, m, 0.0, bpq + (p0 + q) * mm, m);
                }
            } else {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, m, n, 1.0, store + p0 * nn, n, ca, m, 0.0, tmp, m);
                for (int64_t q = 0; q < pn; q++)
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, n, 1.0, ca, m, tmp + q * n * m, m, 0.0, bpq + (p0 + q) * mm, m);
            }
        }
        gdft_arena_free(tmark);
    }
    if (saved > 0)
        bl->set_threads(saved);
    gdft_arena_free(amark);
    return err ? -1 : 0;
}
