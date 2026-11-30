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
    FILE *fp = fopen(path, "wb");
    if (!fp)
        return -1;
    const int bad = gdft_trc_json(file_sink, fp);
    return fclose(fp) || bad ? -1 : 0;
}

int gdft_trc_stream(const char *path) {
    trc_end();
    if (gdft_trc_start(0, 0))
        return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp)
        return gdft_trc_free(), -1;
    const int nslot = gdft_trc_g.nslot;
    int *seen = calloc((size_t)(nslot > 0 ? nslot : 1), sizeof(int));
    if (!seen)
        return fclose(fp), gdft_trc_free(), -1;
    int bad = trc_hdr(file_sink, fp);
    const long pos = bad ? 0 : ftell(fp);
    if (!bad)
        bad = pos < 0 || trc_ftr(file_sink, fp, 0) || fflush(fp);
    if (bad)
        return free(seen), fclose(fp), gdft_trc_free(), -1;
    strm.fp = fp, strm.tail = pos, strm.seen = seen, strm.nslot = nslot, strm.bad = 0;
    return 0;
}

int gdft_trc_flush(void) {
    if (!strm.fp)
        return 0;
    if (strm.bad)
        return -1;
    gdft_trc_state *g = &gdft_trc_g;
    if (fseek(strm.fp, strm.tail, SEEK_SET))
        return strm.bad = 1, -1;
    for (int s = 0; s < g->nslot; s++) {
        gdft_trc_buf *b = &g->bufs[s];
        if (!b->n)
            continue;
        if (s < strm.nslot && !strm.seen[s]) {
            if (trc_thr(file_sink, strm.fp, s))
                return strm.bad = 1, -1;
            strm.seen[s] = 1;
        }
        for (int64_t i = 0; i < b->n; i++)
            if (trc_ev(file_sink, strm.fp, &b->ev[i]))
                return strm.bad = 1, -1;
        b->n = 0;
    }
    const long pos = ftell(strm.fp);
    if (pos < 0 || trc_ftr(file_sink, strm.fp, gdft_trc_dropped()) || fflush(strm.fp))
        return strm.bad = 1, -1;
    strm.tail = pos;
    return 0;
}

void trc_end(void) {
    if (!strm.fp)
        return;
    gdft_trc_flush();
    fclose(strm.fp);
    free(strm.seen);
    strm.fp = NULL, strm.seen = NULL, strm.tail = 0, strm.nslot = 0, strm.bad = 0;
}
