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
