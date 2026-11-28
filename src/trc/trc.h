/* State shared by the recorder and the exporters. */
#pragma once
#include "../../include/gdft/gdft_trc.h"

typedef struct {
    gdft_trc_ev *ev;
    int64_t n;
} gdft_trc_buf;

typedef struct {
    gdft_trc_buf *bufs;
    int nslot, nused;
    unsigned gen;
    int64_t cap, lost, mem[GDFT_MEM_KINDS];
    double epoch;
} gdft_trc_state;

extern gdft_trc_state gdft_trc_g;

int gdft_trc_json_header(gdft_trc_sink fn, void *ctx);
int gdft_trc_json_thread(gdft_trc_sink fn, void *ctx, int tid);
int gdft_trc_json_event(gdft_trc_sink fn, void *ctx, const gdft_trc_ev *ev);
int gdft_trc_json_footer(gdft_trc_sink fn, void *ctx, int64_t dropped);
void gdft_trc_stream_close(void);
