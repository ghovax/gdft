/* Recording side of the tracer: one preallocated buffer per thread, written without locks by its owner. */
#include "trc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

enum { MIN_SLOTS = 16,
    SPARE_SLOTS = 4 };
static const int64_t DEF_CAP = 1 << 17;

int gdft_trc_flag;
_Thread_local const char *gdft_trc_cat, *gdft_trc_name;
gdft_trc_state gdft_trc_g;

/* the slot a thread took in the current generation */
static _Thread_local struct {
    unsigned gen;
    int slot;
} mine;

/* lifecycle spinlock; hot-path recording is lock-free */
void trc_lock(void) {
    while (__atomic_exchange_n(&gdft_trc_g.state_lock, 1, __ATOMIC_ACQUIRE))
        continue;
}

void trc_unlock(void) { __atomic_store_n(&gdft_trc_g.state_lock, 0, __ATOMIC_RELEASE); }

/* worker span names, kept for the life of the process because recorded events point at them */
enum { WORK_NAMES = 512,
    WORK_LEN = 96 };
static struct {
    const char *key;
    char text[WORK_LEN];
} works[WORK_NAMES];
static int nwork, work_lock;

const char *gdft_trc_work(const char *name) {
    if (!name)
        return NULL;
    const int seen = __atomic_load_n(&nwork, __ATOMIC_ACQUIRE);
    for (int i = 0; i < seen; i++)
        if (works[i].key == name)
            return works[i].text;
    while (__atomic_exchange_n(&work_lock, 1, __ATOMIC_ACQUIRE))
        continue;
    int i = 0;
    while (i < nwork && works[i].key != name && strcmp(works[i].key, name) != 0)
        i++;
    const char *text = name;
    if (i < WORK_NAMES) {
        if (i == nwork) {
            works[i].key = name;
            snprintf(works[i].text, WORK_LEN, "%s/work", name);
            __atomic_store_n(&nwork, i + 1, __ATOMIC_RELEASE);
        }
        text = works[i].text;
    }
    __atomic_store_n(&work_lock, 0, __ATOMIC_RELEASE);
    return text;
}

double gdft_trc_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void trc_free_locked(void) {
    __atomic_store_n(&gdft_trc_flag, 0, __ATOMIC_RELEASE);
    trc_end_locked();
    gdft_trc_state *g = &gdft_trc_g;
    for (int s = 0; s < g->nslot; s++)
        free(g->bufs[s].ev);
    free(g->bufs);
    g->bufs = NULL, g->nslot = 0, g->nused = 0, g->cap = 0, g->epoch = 0.0;
    __atomic_store_n(&g->lost, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g->flops, 0, __ATOMIC_RELAXED);
    memset(g->mem, 0, sizeof(g->mem));
}

void gdft_trc_free(void) {
    trc_lock();
    trc_free_locked();
    trc_unlock();
}

int trc_start_locked(int nslot, int64_t cap) {
    trc_free_locked();
    gdft_trc_state *g = &gdft_trc_g;
    if (nslot <= 0) {
        nslot = MIN_SLOTS;
#ifdef _OPENMP
        const int team = omp_get_num_procs() > omp_get_max_threads() ? omp_get_num_procs() : omp_get_max_threads();
        if (team + SPARE_SLOTS > nslot)
            nslot = team + SPARE_SLOTS;
#endif
    }
    if (cap <= 0)
        cap = DEF_CAP;
    g->bufs = calloc((size_t)nslot, sizeof(*g->bufs));
    if (!g->bufs)
        return -1;
    g->nslot = nslot, g->cap = cap;
    for (int s = 0; s < nslot; s++) {
        g->bufs[s].ev = malloc((size_t)cap * sizeof(gdft_trc_ev));
        if (!g->bufs[s].ev)
            return trc_free_locked(), -1;
    }
    unsigned next_gen = __atomic_load_n(&g->gen, __ATOMIC_RELAXED) + 1u;
    if (next_gen == 0u)
        next_gen = 1u;
    __atomic_store_n(&g->gen, next_gen, __ATOMIC_RELEASE);
    g->epoch = gdft_trc_now();
    __atomic_store_n(&gdft_trc_flag, 1, __ATOMIC_RELEASE);
    return 0;
}

int gdft_trc_start(int nslot, int64_t cap) {
    trc_lock();
    const int rc = trc_start_locked(nslot, cap);
    trc_unlock();
    return rc;
}

void gdft_trc_stop(void) {
    trc_lock();
    __atomic_store_n(&gdft_trc_flag, 0, __ATOMIC_RELEASE);
    trc_end_locked();
    trc_unlock();
}

void gdft_trc_reset(void) {
    trc_lock();
    gdft_trc_state *g = &gdft_trc_g;
    if (g->bufs) {
        for (int s = 0; s < g->nslot; s++)
            __atomic_store_n(&g->bufs[s].n, 0, __ATOMIC_RELEASE);
        __atomic_store_n(&g->lost, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g->flops, 0, __ATOMIC_RELAXED);
        memset(g->mem, 0, sizeof(g->mem));
        g->epoch = gdft_trc_now();
    }
    trc_unlock();
}

int64_t gdft_trc_dropped(void) { return __atomic_load_n(&gdft_trc_g.lost, __ATOMIC_RELAXED); }

/* reserve the next free event of this thread without publishing it yet */
static gdft_trc_ev *claim_event(int *out_slot, int64_t *out_idx) {
    gdft_trc_state *g = &gdft_trc_g;
    if (!__atomic_load_n(&gdft_trc_flag, __ATOMIC_ACQUIRE) || !g->bufs)
        return NULL;
    const unsigned gen = __atomic_load_n(&g->gen, __ATOMIC_ACQUIRE);
    if (mine.gen != gen)
        mine.gen = gen, mine.slot = __atomic_fetch_add(&g->nused, 1, __ATOMIC_RELAXED);
    if (mine.slot >= 0 && mine.slot < g->nslot) {
        gdft_trc_buf *b = &g->bufs[mine.slot];
        const int64_t idx = __atomic_load_n(&b->n, __ATOMIC_RELAXED);
        if (idx >= 0 && idx < g->cap) {
            gdft_trc_ev *ev = &b->ev[idx];
            ev->tid = mine.slot;
            *out_slot = mine.slot;
            *out_idx = idx;
            return ev;
        }
    }
    __atomic_fetch_add(&g->lost, 1, __ATOMIC_RELAXED);
    return NULL;
}

static void commit_event(int slot, int64_t idx) {
    __atomic_store_n(&gdft_trc_g.bufs[slot].n, idx + 1, __ATOMIC_RELEASE);
}

void gdft_scope_push(const gdft_scope *s) {
    if (!s)
        return;
    const double t1 = gdft_trc_now();
    int slot = 0;
    int64_t idx = 0;
    gdft_trc_ev *ev = claim_event(&slot, &idx);
    if (!ev)
        return;
    ev->name = s->name ? s->name : "unnamed";
    ev->cat = s->cat ? s->cat : "gdft";
    ev->ts = s->t0;
    ev->dur = t1 > s->t0 ? t1 - s->t0 : 0.0;
    ev->kind = GDFT_TRC_SPAN;
    int narg = s->narg;
    if (narg < 0)
        narg = 0;
    if (narg > GDFT_TRC_NARG)
        narg = GDFT_TRC_NARG;
    ev->narg = narg;
    for (int k = 0; k < narg; k++)
        ev->key[k] = s->key[k] ? s->key[k] : "arg", ev->val[k] = s->val[k];
    commit_event(slot, idx);
}

void gdft_trc_span(const char *cat, const char *name, double t0, double t1) {
    int slot = 0;
    int64_t idx = 0;
    gdft_trc_ev *ev = claim_event(&slot, &idx);
    if (!ev)
        return;
    ev->name = name ? name : "unnamed";
    ev->cat = cat ? cat : "gdft";
    ev->ts = t0;
    ev->dur = t1 > t0 ? t1 - t0 : 0.0;
    ev->kind = GDFT_TRC_SPAN;
    ev->narg = 0;
    commit_event(slot, idx);
}

void gdft_trc_count(const char *name, double val) {
    if (name && name[0] == 'f' && strcmp(name, "flops") == 0) {
        if (val > 0.0)
            __atomic_fetch_add(&gdft_trc_g.flops, (uint64_t)val, __ATOMIC_RELAXED);
        return;
    }
    int slot = 0;
    int64_t idx = 0;
    gdft_trc_ev *ev = claim_event(&slot, &idx);
    if (!ev)
        return;
    ev->name = name ? name : "unnamed";
    ev->cat = "counter";
    ev->ts = gdft_trc_now();
    ev->dur = 0.0;
    ev->kind = GDFT_TRC_COUNT;
    ev->narg = 1;
    ev->key[0] = "value";
    ev->val[0] = val;
    commit_event(slot, idx);
}

void gdft_trc_mem(int kind, size_t bytes) {
    static const char *const NAMES[GDFT_MEM_KINDS] = { "arena_bytes", "scratch_bytes", "big_bytes" };
    if (kind < 0 || kind >= GDFT_MEM_KINDS)
        return;
    const int64_t tot = __atomic_add_fetch(&gdft_trc_g.mem[kind], (int64_t)bytes, __ATOMIC_RELAXED);
    gdft_trc_count(NAMES[kind], (double)tot);
}
