/* The file sink and incremental streaming writer: the only place the tracer touches the file system. */
#include "trc.h"
#include <stdio.h>
#include <stdlib.h>

static struct {
    FILE *fp;
    long tail;
    int *seen;
    int nslot, bad;
} strm;

static int file_sink(void *ctx, const void *data, size_t len) { return fwrite(data, 1, len, ctx) != len; }

int gdft_trc_file(const char *path) {
    if (!path || !*path)
        return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp)
        return -1;
    const int bad = gdft_trc_json(file_sink, fp);
    return fclose(fp) || bad ? -1 : 0;
}

int gdft_trc_stream(const char *path) {
    if (!path || !*path)
        return -1;
    trc_lock();
    trc_end_locked();
    if (trc_start_locked(0, 0)) {
        trc_unlock();
        return -1;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        trc_free_locked();
        trc_unlock();
        return -1;
    }
    const int nslot = gdft_trc_g.nslot;
    int *seen = calloc((size_t)(nslot > 0 ? nslot : 1), sizeof(int));
    if (!seen) {
        fclose(fp);
        trc_free_locked();
        trc_unlock();
        return -1;
    }
    int bad = trc_hdr(file_sink, fp);
    const long pos = bad ? 0 : ftell(fp);
    if (!bad)
        bad = pos < 0 || trc_ftr(file_sink, fp, 0) || fflush(fp);
    if (bad) {
        free(seen);
        fclose(fp);
        trc_free_locked();
        trc_unlock();
        return -1;
    }
    strm.fp = fp, strm.tail = pos, strm.seen = seen, strm.nslot = nslot, strm.bad = 0;
    trc_unlock();
    return 0;
}

int trc_flush_locked(void) {
    if (!strm.fp)
        return 0;
    if (strm.bad)
        return -1;
    gdft_trc_state *g = &gdft_trc_g;
    if (!g->bufs)
        return 0;
    if (fseek(strm.fp, strm.tail, SEEK_SET))
        return strm.bad = 1, -1;
    for (int s = 0; s < g->nslot; s++) {
        gdft_trc_buf *b = &g->bufs[s];
        const int64_t n = __atomic_load_n(&b->n, __ATOMIC_ACQUIRE);
        if (!n)
            continue;
        if (s < strm.nslot && !strm.seen[s]) {
            if (trc_thr(file_sink, strm.fp, s))
                return strm.bad = 1, -1;
            strm.seen[s] = 1;
        }
        for (int64_t i = 0; i < n; i++)
            if (trc_ev(file_sink, strm.fp, &b->ev[i]))
                return strm.bad = 1, -1;
        __atomic_store_n(&b->n, 0, __ATOMIC_RELEASE);
    }
    const uint64_t fl = __atomic_exchange_n(&g->flops, 0, __ATOMIC_RELAXED);
    if (fl > 0) {
        gdft_trc_ev fev = { 0 };
        fev.name = "flops", fev.cat = "counter", fev.ts = gdft_trc_now();
        fev.kind = GDFT_TRC_COUNT, fev.narg = 1, fev.key[0] = "value", fev.val[0] = (double)fl;
        if (trc_ev(file_sink, strm.fp, &fev))
            return strm.bad = 1, -1;
    }
    const long pos = ftell(strm.fp);
    if (pos < 0 || trc_ftr(file_sink, strm.fp, gdft_trc_dropped()) || fflush(strm.fp))
        return strm.bad = 1, -1;
    strm.tail = pos;
    return 0;
}

int gdft_trc_flush(void) {
    trc_lock();
    const int rc = trc_flush_locked();
    trc_unlock();
    return rc;
}

void trc_end_locked(void) {
    if (!strm.fp)
        return;
    trc_flush_locked();
    fclose(strm.fp);
    free(strm.seen);
    strm.fp = NULL, strm.seen = NULL, strm.tail = 0, strm.nslot = 0, strm.bad = 0;
}
