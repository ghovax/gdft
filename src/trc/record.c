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

/* worker span names, kept for the life of the process because recorded events point at them */
enum { WORK_NAMES = 512,
    WORK_LEN = 96 };
static struct {
    const char *key;
    char text[WORK_LEN];
} works[WORK_NAMES];
static int nwork, work_lock;

const char *gdft_trc_work(const char *name) {
    const int seen = __atomic_load_n(&nwork, __ATOMIC_ACQUIRE);
    for (int i = 0; i < seen; i++)
        if (works[i].key == name)
            return works[i].text;
    while (__atomic_exchange_n(&work_lock, 1, __ATOMIC_ACQUIRE))
        continue;
    int i = 0;
    while (i < nwork && works[i].key != name)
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

void gdft_trc_free(void) {
    __atomic_store_n(&gdft_trc_flag, 0, __ATOMIC_RELEASE);
    trc_end();
    gdft_trc_state *g = &gdft_trc_g;
    for (int s = 0; s < g->nslot; s++)
        free(g->bufs[s].ev);
    free(g->bufs);
    g->bufs = NULL, g->nslot = 0, g->nused = 0, g->lost = 0;
    memset(g->mem, 0, sizeof(g->mem));
}

int gdft_trc_start(int nslot, int64_t cap) {
    gdft_trc_free();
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
            return gdft_trc_free(), -1;
    }
    g->gen++;
    g->epoch = gdft_trc_now();
    __atomic_store_n(&gdft_trc_flag, 1, __ATOMIC_RELEASE);
    return 0;
}

void gdft_trc_stop(void) {
    __atomic_store_n(&gdft_trc_flag, 0, __ATOMIC_RELEASE);
    trc_end();
}

int64_t gdft_trc_dropped(void) { return __atomic_load_n(&gdft_trc_g.lost, __ATOMIC_RELAXED); }

/* next free event of this thread, null when it has none */
static gdft_trc_ev *claim_event(void) {
    gdft_trc_state *g = &gdft_trc_g;
    if (!__atomic_load_n(&gdft_trc_flag, __ATOMIC_ACQUIRE))
        return NULL;
    if (mine.gen != g->gen)
        mine.gen = g->gen, mine.slot = __atomic_fetch_add(&g->nused, 1, __ATOMIC_RELAXED);
    if (mine.slot < g->nslot) {
        gdft_trc_buf *b = &g->bufs[mine.slot];
        if (b->n < g->cap) {
            gdft_trc_ev *ev = &b->ev[b->n++];
            ev->tid = mine.slot;
            return ev;
        }
    }
    __atomic_fetch_add(&g->lost, 1, __ATOMIC_RELAXED);
    return NULL;
}

void gdft_scope_push(const gdft_scope *s) {
    const double t1 = gdft_trc_now();
    gdft_trc_ev *ev = claim_event();
    if (!ev)
        return;
    ev->name = s->name, ev->cat = s->cat, ev->ts = s->t0, ev->dur = t1 - s->t0, ev->kind = GDFT_TRC_SPAN;
    ev->narg = s->narg;
    for (int k = 0; k < s->narg; k++)
        ev->key[k] = s->key[k], ev->val[k] = s->val[k];
}

void gdft_trc_span(const char *cat, const char *name, double t0, double t1) {
    gdft_trc_ev *ev = claim_event();
    if (!ev)
        return;
    ev->name = name, ev->cat = cat, ev->ts = t0, ev->dur = t1 - t0, ev->kind = GDFT_TRC_SPAN, ev->narg = 0;
}

void gdft_trc_count(const char *name, double val) {
    gdft_trc_ev *ev = claim_event();
    if (!ev)
        return;
    ev->name = name, ev->cat = "counter", ev->ts = gdft_trc_now(), ev->dur = 0.0, ev->kind = GDFT_TRC_COUNT;
    ev->narg = 1, ev->key[0] = "value", ev->val[0] = val;
}

void gdft_trc_mem(int kind, size_t bytes) {
    static const char *const NAMES[GDFT_MEM_KINDS] = { "arena_bytes", "scratch_bytes", "big_bytes" };
    const int64_t tot = __atomic_add_fetch(&gdft_trc_g.mem[kind], (int64_t)bytes, __ATOMIC_RELAXED);
    gdft_trc_count(NAMES[kind], (double)tot);
}
