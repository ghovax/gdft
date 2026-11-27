/* The file sink: the only place the tracer touches the file system. */
#include "trc.h"
#include <stdio.h>

static int file_sink(void *ctx, const void *data, size_t len) { return fwrite(data, 1, len, ctx) != len; }

int gdft_trc_file(const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    const int bad = gdft_trc_json(file_sink, fp);
    return fclose(fp) || bad ? -1 : 0;
}
