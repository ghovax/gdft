/* Table-driven Gaussian 16 IOp(ov/op=val) parser and semantic dispatcher (Overlays 1-11, 99). */
#pragma once
#include "parse.h"

/* Route-level flags that IOp options can adjust before route finalization. */
typedef struct {
    int method, basis, pure, cart, nosymm, full, nstates, spin, root, td, tda, stab;
} gjf_iop_route;

/* Parses all ov/op=val entries in one IOp(...) token, validating against the overlay registry. */
int gjf_iop_parse(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt);

/* Applies all recorded IOps onto job and route state; returns 0 on success or -1 on semantic error. */
int gjf_iop_apply(gjf_rd *rd, gjf_job *job, gjf_iop_route *rt);

/* Looks up the last recorded value of IOp(ov/op). Returns 1 if present (writing *val), 0 otherwise. */
int gjf_iop_find(const gjf_job *job, int ov, int op, int *val);
