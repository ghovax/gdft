#include "sym.h"
#include <stdlib.h>

sdesc pg_sym_desc(const double *m) {
    sdesc d = {0};
    d.rotation = det33(m) > 0;
    double r[9];
    for (int i = 0; i < 9; i++) r[i] = d.rotation ? m[i] : -m[i];
    double c = (r[0] + r[4] + r[8] - 1) / 2;
    c = c > 1 ? 1 : c < -1 ? -1 : c;
    double angle = acos(c);
    if (angle >= 1e-6) {
        d.has_axis = 1;
        double v[3] = {r[7] - r[5], r[2] - r[6], r[3] - r[1]};
        if (snorm(v) < 1e-3) { /* a half turn: R + 1 = 2 n n^T */
            int best = 0;
            double bn = -1;
            for (int k = 0; k < 3; k++) {
                double col[3] = {r[k] + (k == 0), r[3 + k] + (k == 1), r[6 + k] + (k == 2)};
                if (snorm(col) > bn) { bn = snorm(col); best = k; }
            }
            v[0] = r[best] + (best == 0); v[1] = r[3 + best] + (best == 1); v[2] = r[6 + best] + (best == 2);
        }
        const double n = snorm(v);
        double sign = 1;
        for (int k = 0; k < 3; k++) if (fabs(v[k]) / n > 1e-4) { sign = v[k] > 0 ? 1 : -1; break; }
        for (int k = 0; k < 3; k++) d.axis[k] = sign * v[k] / n;
    }
    d.angle = d.rotation ? angle : M_PI - angle;
    if (d.rotation) d.kind = d.has_axis ? 1 : 0;
    else d.kind = !d.has_axis ? 2 : d.angle < 1e-6 ? 3 : 4;
    return d;
}
int pg_describe(const double op[9], double axis[3], double *angle) {
    const sdesc d = pg_sym_desc(op);
    if (axis) memcpy(axis, d.axis, sizeof(d.axis));
    if (angle) *angle = d.angle;
    return d.kind;
}
typedef struct { long long k[3]; int index; } key3;
static int cmp_key(const void *a, const void *b) {
    const key3 *x = a, *y = b;
    for (int i = 0; i < 3; i++) if (x->k[i] != y->k[i]) return x->k[i] < y->k[i] ? -1 : 1;
    return x->index - y->index;
}
static int cmp_int(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }
int pg_sym_units(const double *v, int n, double *out) {
    const size_t mark = pg_mark(pg_tmp());
    double *u = pg_alloc_raw(pg_tmp(), (size_t)(n + 1) * 3 * sizeof(double));
    key3 *keys = pg_alloc_raw(pg_tmp(), (size_t)(n + 1) * sizeof(*keys));
    int m = 0;
    for (int i = 0; i < n; i++) {
        const double *x = v + 3 * i, len = snorm(x);
        if (!(len > 1e-6)) continue;
        double w[3] = {x[0] / len, x[1] / len, x[2] / len};
        /* the first clearly nonzero component becomes positive, so opposite directions coincide */
        int lead = 0;
        while (lead < 3 && !(fabs(w[lead]) > 1e-4)) lead++;
        if (lead == 3) lead = 0;
        const double s = w[lead] > 0 ? 1 : w[lead] < 0 ? -1 : 0;
        for (int k = 0; k < 3; k++) { u[3 * m + k] = s * w[k]; keys[m].k[k] = llrint(s * w[k] * 1e4); }
        keys[m].index = m;
        m++;
    }
    pg_sort(keys, (size_t)m, sizeof(*keys), cmp_key);
    int *first = pg_alloc_raw(pg_tmp(), (size_t)(m + 1) * sizeof(int));
    int nf = 0;
    for (int i = 0; i < m; i++)
        if (!i || memcmp(keys[i].k, keys[i - 1].k, sizeof(keys[i].k))) first[nf++] = keys[i].index;
    pg_sort(first, (size_t)nf, sizeof(int), cmp_int);
    double *tmp = pg_alloc_raw(pg_tmp(), (size_t)(nf + 1) * 3 * sizeof(double));
    for (int i = 0; i < nf; i++) memcpy(tmp + 3 * i, u + 3 * first[i], 3 * sizeof(double));
    memcpy(out, tmp, (size_t)nf * 3 * sizeof(double));
    pg_release(pg_tmp(), mark);
    return nf;
}
