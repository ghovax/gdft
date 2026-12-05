#pragma once
/* NumPy .npz archives (stored or deflated entries), which Lotus runs keep their response arrays in. */
#include "pgauss/pg_val.h"

typedef struct {
    const char *name;
    int ndim;
    size_t shape[4], n;
    const double *data; /* converted to double, C order */
} pg_npy;
typedef struct { pg_npy *v; int n; } pg_npz;

pg_npz *pg_npz_read(pg_arena *a, const char *path); /* NULL when unreadable or unsupported */
pg_npz *pg_npz_parse(pg_arena *a, const unsigned char *data, size_t n);
const pg_npy *pg_npz_find(const pg_npz *z, const char *name);
int pg_inflate(const unsigned char *in, size_t nin, unsigned char *out, size_t nout); /* 0 when exactly nout bytes */
