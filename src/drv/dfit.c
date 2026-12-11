#include "gdft_arena.h"
/* DensityFit thresholds: three-center screening (job->dfit_tol, the Convergence leg; non-positive keeps
 * _DFIT_TOL), the metric relative-eigenvalue cutoff (job->dfit_metric_tol, the InvToler leg; non-positive keeps
 * _DFIT_METRIC_TOL), and the derivative screening of the fitted gradient (_DFIT_GRAD_TOL). Tightening any of them
 * refines the fit at higher integral cost; loosening past the defaults degrades the fitted Coulomb/exchange the
 * SCF, gradient, and correlated legs consume. */
static const double _DFIT_TOL = 1e-11, _DFIT_METRIC_TOL = 1e-10, _DFIT_GRAD_TOL = 1e-11;
/* Density-fitting setup and gradient over a caller-supplied auxiliary basis. */
#include <pthread.h>
#include <stdatomic.h>
#include "gdft_gbs.h"
#include "gdft_parallel.h"
#include "priv.h"

void gdft_3c_stream_set_opt(void *stream, void *opt, void (*opt_del)(void **));
void gdft_3c_stream_fill_cache(void *stream, int64_t nthreads);
size_t gdft_3c_stream_cache_bytes(const void *stream);

typedef struct {
    _Atomic int refs;
    gdft_df_store store;
    gdft_metfac mf;
} df_store_rc_t;

static df_store_rc_t *df_store_rc_init(const gdft_df_store *store, const gdft_metfac *mf) {
    if (!gdft_df_store_valid(store))
        return NULL;
    df_store_rc_t *rc = malloc(sizeof(*rc));
    if (!rc)
        return NULL;
    atomic_init(&rc->refs, 1);
    rc->store = *store;
    rc->mf = *mf;
    return rc;
}

static void df_store_rc_retain(df_store_rc_t *rc) {
    if (rc)
        atomic_fetch_add_explicit(&rc->refs, 1, memory_order_relaxed);
}

static void df_store_rc_release(df_store_rc_t *rc) {
    if (rc && atomic_fetch_sub_explicit(&rc->refs, 1, memory_order_acq_rel) == 1) {
        gdft_df_store_free_raw(&rc->store);
        gdft_metfac_free(&rc->mf);
        free(rc);
    }
}

/* Geometry- and basis-keyed in-memory DF cache (process-wide 8-slot LRU, mutex-guarded, atexit-cleaned).
 * Reuses factored metric and 3-center tensors across Opt Freq, Link1, Counterpoise, and ONIOM. */
enum {
    _DF_CACHE_CAP = 8
};
static const size_t _DF_CACHE_BUDGET = 256ULL << 20;
typedef struct {
    int valid;
    uint64_t hash;
    int64_t nsh, env_len, naux, nao, nbas, kept, store_len;
    gdft_df_store_kind store_kind;
    int cartd, necp;
    double omega, tol, metric_tol;
    int *bas;
    double *env;
    int64_t *offs;
    df_store_rc_t *store_rc;
    uint64_t stamp;
} df_cache_slot_t;

static df_cache_slot_t _df_cache[_DF_CACHE_CAP];
static uint64_t _df_cache_tick = 0;
static pthread_mutex_t _df_cache_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t _df_cache_atexit_once = PTHREAD_ONCE_INIT;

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
    df_store_rc_release(s->store_rc);
    memset(s, 0, sizeof(*s));
}

static void df_cache_clear(void) {
    pthread_mutex_lock(&_df_cache_mtx);
    for (int i = 0; i < _DF_CACHE_CAP; i++)
        df_cache_slot_free(&_df_cache[i]);
    pthread_mutex_unlock(&_df_cache_mtx);
}

static void df_cache_register_atexit(void) {
    atexit(df_cache_clear);
}

void gdft_dfit_free(gdft_dfit *d) {
    if (!d)
        return;
    if (d->store_rc) {
        df_store_rc_release((df_store_rc_t *)d->store_rc);
    } else {
        if (d->store) {
            gdft_df_store_free_raw(d->store);
            free(d->store);
        }
        gdft_metfac_free(&d->mf);
    }
    free(d->env), free(d->bas), free(d->offs);
    memset(d, 0, sizeof(*d));
}

static int dfit_build_aux_tables(const gdft_job *job, const gdft_mol *m, double omega,
    const gdft_elem *aux_elems, int aux_nelem, int64_t *nsh_out, int64_t *env_len_out,
    int **bas_out, double **env_out, int64_t **offs_out) {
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
                return -1;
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
    if (!env || !bas || !offs) {
        free(env), free(bas), free(offs);
        for (int g = 0; g < 128; g++)
            if (gen_used[g])
                gdft_autoaux_free(&gen_aux[g]);
        return -1;
    }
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
    for (int g = 0; g < 128; g++)
        if (gen_used[g])
            gdft_autoaux_free(&gen_aux[g]);
    *nsh_out = nsh, *env_len_out = env_len;
    *bas_out = bas, *env_out = env, *offs_out = offs;
    return 0;
}

static void dfit_cache_insert(uint64_t key_h, int64_t nsh, int64_t env_len, int64_t naux, int64_t n,
    int64_t nbas_orb, int cartd, int necp, gdft_df_store_kind req_kind, double omega, double tol,
    double metric_tol, int64_t kept, int64_t store_len, const int *bas, const double *env,
    const int64_t *offs, df_store_rc_t *store_rc) {
    if (store_len <= 0)
        return;
    const size_t store_bytes = (size_t)store_len * sizeof(double);
    if (store_bytes > _DF_CACHE_BUDGET)
        return;
    pthread_once(&_df_cache_atexit_once, df_cache_register_atexit);
    pthread_mutex_lock(&_df_cache_mtx);
    for (int i = 0; i < _DF_CACHE_CAP; i++) {
        df_cache_slot_t *sl = &_df_cache[i];
        if (sl->valid && sl->hash == key_h && sl->nsh == nsh && sl->env_len == env_len
            && sl->naux == naux && sl->nao == n && sl->nbas == nbas_orb && sl->store_kind == req_kind
            && sl->cartd == cartd && sl->necp == necp && sl->omega == omega
            && sl->tol == tol && sl->metric_tol == metric_tol
            && memcmp(sl->bas, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int)) == 0
            && memcmp(sl->env, env, (size_t)env_len * sizeof(double)) == 0
            && memcmp(sl->offs, offs, (size_t)(nsh + 1) * sizeof(int64_t)) == 0) {
            sl->stamp = ++_df_cache_tick;
            pthread_mutex_unlock(&_df_cache_mtx);
            return;
        }
    }
    size_t used_bytes = 0;
    for (int i = 0; i < _DF_CACHE_CAP; i++)
        if (_df_cache[i].valid)
            used_bytes += (size_t)_df_cache[i].store_len * sizeof(double);
    while (used_bytes + store_bytes > _DF_CACHE_BUDGET) {
        int oldest = -1;
        for (int i = 0; i < _DF_CACHE_CAP; i++)
            if (_df_cache[i].valid && (oldest < 0 || _df_cache[i].stamp < _df_cache[oldest].stamp))
                oldest = i;
        if (oldest < 0)
            break;
        used_bytes -= (size_t)_df_cache[oldest].store_len * sizeof(double);
        df_cache_slot_free(&_df_cache[oldest]);
    }
    int victim = 0;
    for (int i = 0; i < _DF_CACHE_CAP; i++) {
        if (!_df_cache[i].valid) {
            victim = i;
            break;
        }
        if (_df_cache[i].stamp < _df_cache[victim].stamp)
            victim = i;
    }
    df_cache_slot_t *sl = &_df_cache[victim];
    df_cache_slot_free(sl);
    sl->bas = malloc((size_t)(nsh * BAS_SLOTS) * sizeof(int));
    sl->env = malloc((size_t)env_len * sizeof(double));
    sl->offs = malloc((size_t)(nsh + 1) * sizeof(int64_t));
    if (sl->bas && sl->env && sl->offs) {
        memcpy(sl->bas, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int));
        memcpy(sl->env, env, (size_t)env_len * sizeof(double));
        memcpy(sl->offs, offs, (size_t)(nsh + 1) * sizeof(int64_t));
        df_store_rc_retain(store_rc);
        sl->store_rc = store_rc;
        sl->hash = key_h, sl->nsh = nsh, sl->env_len = env_len, sl->naux = naux;
        sl->nao = n, sl->nbas = nbas_orb, sl->cartd = cartd, sl->necp = necp;
        sl->kept = kept, sl->store_len = store_len, sl->store_kind = req_kind;
        sl->omega = omega, sl->tol = tol, sl->metric_tol = metric_tol;
        sl->stamp = ++_df_cache_tick;
        sl->valid = 1;
    } else {
        free(sl->bas), free(sl->env), free(sl->offs);
        memset(sl, 0, sizeof(*sl));
    }
    pthread_mutex_unlock(&_df_cache_mtx);
}

gdft_df_store *gdft_dfit_init(gdft_dfit *ctx, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const gdft_dfit_opts *opts) {
    const double omega = opts ? opts->omega : 0.0;
    const gdft_dfit_mode mode = opts ? opts->mode : GDFT_DFIT_AUTO;
    const gdft_elem *aux_elems = (opts && opts->aux) ? opts->aux : job->aux;
    const int aux_nelem = (opts && opts->aux) ? opts->naux : job->naux;
    const gdft_cint *ci = job->ci;
    const int nthreads = job->nthreads;
    const double tol = job->dfit_tol > 0.0 ? job->dfit_tol : _DFIT_TOL;
    const double metric_tol = job->dfit_metric_tol > 0.0 ? job->dfit_metric_tol : (omega > 0.0 ? 1e-12 : _DFIT_METRIC_TOL);

    int64_t nsh = 0, env_len = 0;
    int *bas = NULL;
    double *env = NULL;
    int64_t *offs = NULL;
    if (dfit_build_aux_tables(job, m, omega, aux_elems, aux_nelem, &nsh, &env_len, &bas, &env, &offs) != 0)
        return NULL;


    const int64_t n = m->nao, naux = offs[nsh] - n;
    const int force_pack = (mode == GDFT_DFIT_PACK);
    const int lazy_ri = (mode == GDFT_DFIT_LAZY_RI);
    const int pack_req = omega > 0.0 ? 0 : (force_pack || job->func->hyb_x == 0.0);
    const int pack = pack_req ? 2 : 0;
    const gdft_df_store_kind req_kind = pack_req ? GDFT_DF_STORE_STREAM
        : ((lazy_ri && omega == 0.0) ? GDFT_DF_STORE_PK_LAZY : GDFT_DF_STORE_PK);

    const int64_t nbas_orb = m->nbas;
    const int cartd = job->cartd, necp = m->necp;
    uint64_t key_h = 14695981039346656037ULL;
    key_h = fnv1a_bytes(key_h, &nsh, sizeof(nsh));
    key_h = fnv1a_bytes(key_h, &env_len, sizeof(env_len));
    key_h = fnv1a_bytes(key_h, &naux, sizeof(naux));
    key_h = fnv1a_bytes(key_h, &n, sizeof(n));
    key_h = fnv1a_bytes(key_h, &nbas_orb, sizeof(nbas_orb));
    key_h = fnv1a_bytes(key_h, &req_kind, sizeof(req_kind));
    key_h = fnv1a_bytes(key_h, &cartd, sizeof(cartd));
    key_h = fnv1a_bytes(key_h, &necp, sizeof(necp));
    key_h = fnv1a_bytes(key_h, &omega, sizeof(omega));
    key_h = fnv1a_bytes(key_h, &tol, sizeof(tol));
    key_h = fnv1a_bytes(key_h, &metric_tol, sizeof(metric_tol));
    key_h = fnv1a_bytes(key_h, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int));
    key_h = fnv1a_bytes(key_h, env, (size_t)env_len * sizeof(double));
    key_h = fnv1a_bytes(key_h, offs, (size_t)(nsh + 1) * sizeof(int64_t));

    df_store_rc_t *store_rc = NULL;
    gdft_metfac mf = { 0 };
    int64_t kept = 0;
    int cache_hit = 0;
    pthread_mutex_lock(&_df_cache_mtx);
    for (int i = 0; i < _DF_CACHE_CAP; i++) {
        df_cache_slot_t *sl = &_df_cache[i];
        if (sl->valid && sl->hash == key_h && sl->nsh == nsh && sl->env_len == env_len
            && sl->naux == naux && sl->nao == n && sl->nbas == nbas_orb && sl->store_kind == req_kind
            && sl->cartd == cartd && sl->necp == necp && sl->omega == omega
            && sl->tol == tol && sl->metric_tol == metric_tol
            && memcmp(sl->bas, bas, (size_t)(nsh * BAS_SLOTS) * sizeof(int)) == 0
            && memcmp(sl->env, env, (size_t)env_len * sizeof(double)) == 0
            && memcmp(sl->offs, offs, (size_t)(nsh + 1) * sizeof(int64_t)) == 0) {
            if (sl->store_rc && !sl->store_rc->mf.h2_ulv) {
                df_store_rc_retain(sl->store_rc);
                mf = sl->store_rc->mf;
                store_rc = sl->store_rc;
                kept = sl->kept;
                sl->stamp = ++_df_cache_tick;
                cache_hit = 1;
            }
            break;
        }
    }
    if (!cache_hit) {
        const int64_t est_len = (req_kind == GDFT_DF_STORE_STREAM) ? (naux * naux) : (naux * (n * (n + 1) / 2));
        const size_t est_bytes = (size_t)est_len * sizeof(double);
        size_t pre_used = 0;
        for (int i = 0; i < _DF_CACHE_CAP; i++)
            if (_df_cache[i].valid)
                pre_used += (size_t)_df_cache[i].store_len * sizeof(double);
        while (pre_used > 0 && pre_used + est_bytes > _DF_CACHE_BUDGET) {
            int oldest = -1;
            for (int i = 0; i < _DF_CACHE_CAP; i++)
                if (_df_cache[i].valid && (oldest < 0 || _df_cache[i].stamp < _df_cache[oldest].stamp))
                    oldest = i;
            if (oldest < 0)
                break;
            pre_used -= (size_t)_df_cache[oldest].store_len * sizeof(double);
            df_cache_slot_free(&_df_cache[oldest]);
        }
    }
    pthread_mutex_unlock(&_df_cache_mtx);

    if (!cache_hit) {
        gdft_df_store raw_store = { 0 };
        void *opt = NULL;
        const int64_t w2 = gdft_query_work(ci->eri2c, 2, (int *)m->atm, m->natm, bas, nsh, env);
        const int64_t w3 = gdft_query_work(ci->eri3c, 3, (int *)m->atm, m->natm, bas, nsh, env);
        if (req_kind == GDFT_DF_STORE_PK_LAZY) {
            kept = gdft_df_make_lazy_store(job->bl, ci->eri2c, w2, ci->eri3c, w3, ci->opt_eri3c, ci->opt_del,
                offs, m->nbas, schwarz, tol, metric_tol, (int *)m->atm, m->natm, bas, nsh, env, env_len,
                &mf, &raw_store, nthreads);
        } else {
            ci->opt_eri3c(&opt, (int *)m->atm, m->natm, bas, nsh, env);
            kept = gdft_df_make_store(job->bl, ci->eri2c, w2, ci->eri3c, (int64_t)opt, w3, offs, m->nbas,
                schwarz, tol, metric_tol, (int *)m->atm, m->natm, bas, nsh, env, req_kind, 0, &mf, &raw_store, nthreads);
        }
        if (raw_store.kind == GDFT_DF_STORE_STREAM && raw_store.u.stream && kept > 0) {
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
            gdft_3c_stream_set_cfg(raw_store.u.stream, &scfg);
            gdft_3c_stream_set_opt(raw_store.u.stream, opt, ci->opt_del);
            gdft_3c_stream_fill_cache(raw_store.u.stream, nthreads);
            opt = NULL;
        }
        ci->opt_del(&opt);
        if (gdft_df_store_valid(&raw_store) && kept > 0) {
            store_rc = df_store_rc_init(&raw_store, &mf);
            if (!store_rc) {
                gdft_df_store_free_raw(&raw_store);
                gdft_metfac_free(&mf);
                free(env), free(bas), free(offs);
                return NULL;
            }
            if (!mf.h2_ulv) {
                const int64_t store_len = (raw_store.kind == GDFT_DF_STORE_STREAM)
                    ? (naux * naux + (int64_t)(gdft_3c_stream_cache_bytes(raw_store.u.stream) / sizeof(double)))
                    : (int64_t)(gdft_df_store_bytes(&raw_store) / sizeof(double));
                dfit_cache_insert(key_h, nsh, env_len, naux, n, nbas_orb, cartd, necp, req_kind,
                    omega, tol, metric_tol, kept, store_len, bas, env, offs, store_rc);
            }
        } else {
            gdft_df_store_free_raw(&raw_store);
            gdft_metfac_free(&mf);
            free(env), free(bas), free(offs);
            return NULL;
        }
    }
    gdft_df_store *store = store_rc ? &store_rc->store : NULL;
    *ctx = (gdft_dfit) { store, pack, mf, env, bas, offs, naux, kept, nsh, store_rc };
    return store;
}

/* adds the fitted two-electron gradient of the total density; occ holds L_s with D_s = L_s L_s^T of nset orbital
 * sets, D itself for one set and the two spin densities for two */
int gdft_dfit_grad(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *dens, const double *const *occ, const int64_t *no, int nset, double *grad) {
    const gdft_cint *ci = job->ci;
    const double hyb_x = (double)nset * job->func->hyb_x;
    const int nthreads = job->nthreads;
    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const double gtol = job->dfit_grad_tol > 0.0 ? job->dfit_grad_tol : _DFIT_GRAD_TOL;
    const int bad = gdft_df_grad_store(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->store,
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
    const int bad = gdft_df_grad_store(job->bl, ci->iperi3c, (int64_t)opt, w3, ci->iperi2c, w2, d->store,
        &d->mf, d->pack, d->offs, m->nbas, schwarz, zero_d, occ, no, nset, hyb_x, gtol,
        (int *)m->atm, m->natm, d->bas, d->nsh, d->env, grad, nthreads);
    ci->opt_del(&opt);
    gdft_arena_free(amark);
    return bad;
}

int gdft_df_bpq(const gdft_blas *bl, const gdft_job *job, int64_t nfit, int64_t n, int64_t nmo, int64_t core, int64_t m,
    const gdft_df_store *store, const double *C, double *bpq) {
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
    if (gdft_df_store_is_lazy_pk(store) && gdft_df_store_ensure(store) != 0) {
        if (saved > 0)
            bl->set_threads(saved);
        gdft_arena_free(amark);
        return -1;
    }
    const int is_pk = gdft_df_store_is_pk(store);
    const double *dense = gdft_df_store_dense(store);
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
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, pn * n, m, n, 1.0, dense + p0 * nn, n, ca, m, 0.0, tmp, m);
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
