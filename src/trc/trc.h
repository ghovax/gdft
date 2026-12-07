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
    uint64_t flops;
    double epoch;
    int state_lock;
} gdft_trc_state;

extern gdft_trc_state gdft_trc_g;

void trc_lock(void);
void trc_unlock(void);
int trc_start_locked(int nslot, int64_t cap);
void trc_free_locked(void);

int trc_hdr(gdft_trc_sink fn, void *ctx);
int trc_thr(gdft_trc_sink fn, void *ctx, int tid);
int trc_ev(gdft_trc_sink fn, void *ctx, const gdft_trc_ev *ev);
int trc_ftr(gdft_trc_sink fn, void *ctx, int64_t dropped);
int trc_flush_locked(void);
void trc_end_locked(void);
