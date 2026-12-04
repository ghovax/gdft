/* Reading side of the tracer: event visitor and per-span summary. */
#include "trc.h"
#include <stdlib.h>
#include <string.h>

/* nesting is shallow: functions, phases, worker spans */
enum { MAX_DEPTH = 128 };

int gdft_trc_events(gdft_trc_visit fn, void *ctx) {
    const gdft_trc_state *g = &gdft_trc_g;
    if (!fn || !g->bufs)
        return 0;
    for (int s = 0; s < g->nslot; s++) {
        const int64_t n = __atomic_load_n(&g->bufs[s].n, __ATOMIC_ACQUIRE);
        for (int64_t i = 0; i < n; i++) {
            const int stop = fn(ctx, &g->bufs[s].ev[i]);
            if (stop)
                return stop;
        }
    }
    return 0;
}

/* start ascending; the longer span, then the later recorded one, is the enclosing one */
static int order_spans(const void *a, const void *b) {
    const gdft_trc_ev *x = *(const gdft_trc_ev *const *)a, *y = *(const gdft_trc_ev *const *)b;
    if (x->ts != y->ts)
        return x->ts < y->ts ? -1 : 1;
    if (x->dur != y->dur)
        return x->dur > y->dur ? -1 : 1;
    return x > y ? -1 : x < y;
}

static int order_stats(const void *a, const void *b) {
    const double x = ((const gdft_trc_stat *)a)->total, y = ((const gdft_trc_stat *)b)->total;
    return x > y ? -1 : x < y;
}

static int64_t find_stat(gdft_trc_stat *tab, int64_t *n, const gdft_trc_ev *ev) {
    const char *name = ev->name ? ev->name : "unnamed";
    const char *cat = ev->cat ? ev->cat : "gdft";
    for (int64_t i = 0; i < *n; i++)
        if (!strcmp(tab[i].name, name) && !strcmp(tab[i].cat, cat))
            return i;
    tab[*n] = (gdft_trc_stat) { name, cat, 0, 0.0, 0.0 };
    return (*n)++;
}

int64_t gdft_trc_stats(double from, gdft_trc_stat *out, int64_t cap) {
    if (cap < 0 || (cap > 0 && !out))
        return -1;
    const gdft_trc_state *g = &gdft_trc_g;
    if (!g->bufs)
        return 0;
    int64_t total = 0;
    for (int s = 0; s < g->nslot; s++)
        total += __atomic_load_n(&g->bufs[s].n, __ATOMIC_ACQUIRE);
    if (!total)
        return 0;
    const gdft_trc_ev **sorted = malloc((size_t)total * sizeof(*sorted));
    gdft_trc_stat *tab = malloc((size_t)total * sizeof(*tab));
    if (!sorted || !tab)
        return free(sorted), free(tab), -1;
    int64_t n = 0;
    for (int s = 0; s < g->nslot; s++) {
        const int64_t sn = __atomic_load_n(&g->bufs[s].n, __ATOMIC_ACQUIRE);
        int64_t m = 0;
        for (int64_t i = 0; i < sn; i++) {
            const gdft_trc_ev *ev = &g->bufs[s].ev[i];
            if (ev->kind == GDFT_TRC_SPAN && ev->ts >= from)
                sorted[m++] = ev;
        }
        if (m > 1)
            qsort(sorted, (size_t)m, sizeof(*sorted), order_spans);
        const gdft_trc_ev *open[MAX_DEPTH];
        int64_t row[MAX_DEPTH];
        int depth = 0;
        for (int64_t i = 0; i < m; i++) {
            const gdft_trc_ev *ev = sorted[i];
            while (depth && ev->ts >= open[depth - 1]->ts + open[depth - 1]->dur)
                depth--;
            const int64_t k = find_stat(tab, &n, ev);
            tab[k].cnt++, tab[k].total += ev->dur, tab[k].self += ev->dur;
            if (depth)
                tab[row[depth - 1]].self -= ev->dur;
            if (depth < MAX_DEPTH)
                open[depth] = ev, row[depth++] = k;
        }
    }
    if (n > 1)
        qsort(tab, (size_t)n, sizeof(*tab), order_stats);
    for (int64_t i = 0; i < n && i < cap; i++)
        out[i] = tab[i];
    free(sorted), free(tab);
    return n;
}
