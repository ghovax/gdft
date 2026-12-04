/* Chrome Trace Event Format serializer on top of a caller's sink. */
#include "trc.h"
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <unistd.h>

enum { CHUNK = 1 << 12,
    RECORD = 1 << 10 };

typedef struct {
    gdft_trc_sink fn;
    void *ctx;
    size_t len;
    int bad, first;
    char buf[CHUNK];
} out_t;

static void drain_chunk(out_t *o) {
    if (o->len && !o->bad)
        o->bad = o->fn(o->ctx, o->buf, o->len);
    o->len = 0;
}

static void emit_text(out_t *o, const char *fmt, ...) {
    if (o->bad)
        return;
    if (o->len + RECORD > CHUNK)
        drain_chunk(o);
    if (o->bad)
        return;
    va_list ap;
    va_start(ap, fmt);
    const int put = vsnprintf(o->buf + o->len, CHUNK - o->len, fmt, ap);
    va_end(ap);
    if (put < 0 || (size_t)put >= CHUNK - o->len)
        o->bad = -1;
    else
        o->len += (size_t)put;
}

/* names are identifiers; quotes, backslashes and control characters are replaced */
static const char *plain_name(const char *s, char *out, size_t cap) {
    if (!cap)
        return "";
    if (!s) {
        out[0] = '\0';
        return out;
    }
    size_t i = 0;
    for (; s[i] && i + 1 < cap; i++)
        out[i] = (s[i] == '"' || s[i] == '\\' || (unsigned char)s[i] < 32) ? '_' : s[i];
    out[i] = '\0';
    return out;
}

static int write_event(void *ctx, const gdft_trc_ev *ev) {
    out_t *o = ctx;
    char name[96], cat[32], key[32];
    emit_text(o, "%s\n{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"%s\",\"pid\":%d,\"tid\":%d,\"ts\":%.3f", o->first ? "" : ",",
        plain_name(ev->name, name, sizeof(name)), plain_name(ev->cat, cat, sizeof(cat)),
        ev->kind == GDFT_TRC_SPAN ? "X" : "C", (int)getpid(), ev->tid, 1e6 * (ev->ts - gdft_trc_g.epoch));
    o->first = 0;
    if (ev->kind == GDFT_TRC_SPAN)
        emit_text(o, ",\"dur\":%.3f", 1e6 * ev->dur);
    emit_text(o, ",\"args\":{");
    const int narg = ev->narg < 0 ? 0 : (ev->narg > GDFT_TRC_NARG ? GDFT_TRC_NARG : ev->narg);
    for (int k = 0; k < narg; k++) {
        emit_text(o, "%s\"%s\":", k ? "," : "", plain_name(ev->key[k], key, sizeof(key)));
        if (isfinite(ev->val[k]))
            emit_text(o, "%.12g", ev->val[k]);
        else
            emit_text(o, "null");
    }
    emit_text(o, "}}");
    return o->bad;
}

int trc_hdr(gdft_trc_sink fn, void *ctx) {
    out_t o = { .fn = fn, .ctx = ctx };
    emit_text(&o, "{\"traceEvents\":[\n{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%d,\"args\":{\"name\":\"gdft\"}}",
        (int)getpid());
    drain_chunk(&o);
    return o.bad;
}

int trc_thr(gdft_trc_sink fn, void *ctx, int tid) {
    out_t o = { .fn = fn, .ctx = ctx };
    emit_text(&o, ",\n{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":%d,\"args\":{\"name\":\"thread %d\"}}",
        (int)getpid(), tid, tid);
    drain_chunk(&o);
    return o.bad;
}

int trc_ev(gdft_trc_sink fn, void *ctx, const gdft_trc_ev *ev) {
    out_t o = { .fn = fn, .ctx = ctx };
    write_event(&o, ev);
    drain_chunk(&o);
    return o.bad;
}

int trc_ftr(gdft_trc_sink fn, void *ctx, int64_t dropped) {
    out_t o = { .fn = fn, .ctx = ctx };
    emit_text(&o, "\n],\n\"displayTimeUnit\":\"ms\",\n\"otherData\":{\"dropped\":%" PRId64 "}}\n", dropped);
    drain_chunk(&o);
    return o.bad;
}

int gdft_trc_json(gdft_trc_sink fn, void *ctx) {
    if (!fn)
        return -1;
    out_t o = { .fn = fn, .ctx = ctx };
    const gdft_trc_state *g = &gdft_trc_g;
    if (trc_hdr(fn, ctx))
        return -1;
    if (g->bufs) {
        for (int s = 0; s < g->nslot; s++)
            if (__atomic_load_n(&g->bufs[s].n, __ATOMIC_ACQUIRE) && trc_thr(fn, ctx, s))
                return -1;
        gdft_trc_events(write_event, &o);
        drain_chunk(&o);
        if (o.bad)
            return -1;
    }
    return trc_ftr(fn, ctx, gdft_trc_dropped());
}
