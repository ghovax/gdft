/* The file sink and incremental streaming writer: the only place the tracer touches the file system. */
#include "trc.h"
#include <stdio.h>
#include <stdlib.h>

static struct {
    FILE *fp;
    long tail_pos;
    int *tid_seen;
    int nslot, bad;
} stream;

static int file_sink(void *ctx, const void *data, size_t len) { return fwrite(data, 1, len, ctx) != len; }

int gdft_trc_file(const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    const int bad = gdft_trc_json(file_sink, fp);
    return fclose(fp) || bad ? -1 : 0;
}

int gdft_trc_stream(const char *path) {
    gdft_trc_stream_close();
    if (gdft_trc_start(0, 0)) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return gdft_trc_free(), -1;
    const int nslot = gdft_trc_g.nslot;
    int *seen = calloc((size_t)(nslot > 0 ? nslot : 1), sizeof(int));
    if (!seen) return fclose(fp), gdft_trc_free(), -1;
    int bad = gdft_trc_json_header(file_sink, fp);
    const long pos = bad ? 0 : ftell(fp);
    if (!bad) bad = pos < 0 || gdft_trc_json_footer(file_sink, fp, 0) || fflush(fp);
    if (bad) return free(seen), fclose(fp), gdft_trc_free(), -1;
    stream.fp = fp, stream.tail_pos = pos, stream.tid_seen = seen, stream.nslot = nslot, stream.bad = 0;
    return 0;
}

int gdft_trc_flush(void) {
    if (!stream.fp) return 0;
    if (stream.bad) return -1;
    gdft_trc_state *g = &gdft_trc_g;
    if (fseek(stream.fp, stream.tail_pos, SEEK_SET)) return stream.bad = 1, -1;
    for (int s = 0; s < g->nslot; s++) {
        gdft_trc_buf *b = &g->bufs[s];
        if (!b->n) continue;
        if (s < stream.nslot && !stream.tid_seen[s]) {
            if (gdft_trc_json_thread(file_sink, stream.fp, s)) return stream.bad = 1, -1;
            stream.tid_seen[s] = 1;
        }
        for (int64_t i = 0; i < b->n; i++)
            if (gdft_trc_json_event(file_sink, stream.fp, &b->ev[i])) return stream.bad = 1, -1;
        b->n = 0;
    }
    const long pos = ftell(stream.fp);
    if (pos < 0 || gdft_trc_json_footer(file_sink, stream.fp, gdft_trc_dropped()) || fflush(stream.fp))
        return stream.bad = 1, -1;
    stream.tail_pos = pos;
    return 0;
}

void gdft_trc_stream_close(void) {
    if (!stream.fp) return;
    gdft_trc_flush();
    fclose(stream.fp);
    free(stream.tid_seen);
    stream.fp = NULL, stream.tid_seen = NULL, stream.tail_pos = 0, stream.nslot = 0, stream.bad = 0;
}
