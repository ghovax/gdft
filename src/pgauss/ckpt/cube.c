#include "pgauss/pg_cube.h"
#include "pgauss/pg_mol.h"
#include "pgauss/pg_num.h"
#include "pgauss/pg_text.h"
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <string.h>
#include <unistd.h>

static inline int isws(char c) { return c == ' ' || (c >= 9 && c <= 13); }
static int next_num(const char **p, const char *end, double *out) {
    const char *c = *p, *next;
    while (c < end && isws(*c)) c++;
    *out = pg_atod(c, end, &next);
    if (next == c || (next < end && !isws(*next))) return 0;
    *p = next;
    return 1;
}
pg_cube *pg_cube_parse(pg_arena *a, const char *text, size_t n) {
    const char *p = text, *end = text + n;
    pg_cube *c = pg_alloc(a, sizeof(*c));
    for (int i = 0; i < 2; i++) {
        const char *q = memchr(p, '\n', (size_t)(end - p));
        if (!q) return NULL;
        c->comment[i] = pg_dup(a, p, (size_t)(q - p));
        p = q + 1;
    }
    double v[4];
#define NUM_(x) do { if (!next_num(&p, end, &(x))) return NULL; } while (0)
    NUM_(v[0]);
    const int signed_atoms = (int)v[0];
    c->natom = signed_atoms < 0 ? -signed_atoms : signed_atoms;
    for (int k = 0; k < 3; k++) NUM_(c->origin[k]);
    c->nval = 1;
    /* an optional value count may end the first line */
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (p < end && *p != '\n') { NUM_(v[0]); c->nval = (int)v[0]; }
    for (int d = 0; d < 3; d++) {
        NUM_(v[0]);
        c->n[d] = (int)v[0];
        if (c->n[d] < 0) { c->n[d] = -c->n[d]; c->angstrom = 1; }
        for (int k = 0; k < 3; k++) NUM_(c->axis[d][k]);
    }
    if (c->natom < 0 || c->natom > 10000000 || c->nval < 1 || c->nval > 100000) return NULL;
    int *z = pg_alloc_raw(a, (size_t)(c->natom + 1) * sizeof(int));
    double *q = pg_alloc_raw(a, (size_t)(c->natom + 1) * sizeof(double)), *x = pg_alloc_raw(a, (size_t)(c->natom + 1) * 3 * sizeof(double));
    for (int i = 0; i < c->natom; i++) {
        NUM_(v[0]);
        z[i] = (int)v[0];
        NUM_(q[i]);
        for (int k = 0; k < 3; k++) NUM_(x[3 * i + k]);
    }
    c->z = z; c->charge = q; c->xyz = x;
    if (signed_atoms < 0) {
        NUM_(v[0]);
        c->nid = (int)v[0];
        if (c->nid < 0 || c->nid > 100000) return NULL;
        int *ids = pg_alloc_raw(a, (size_t)(c->nid + 1) * sizeof(int));
        for (int i = 0; i < c->nid; i++) { NUM_(v[0]); ids[i] = (int)v[0]; }
        c->ids = ids;
        c->nval = c->nid * (c->nval > 0 ? 1 : c->nval);
    }
    double total = (double)c->n[0] * c->n[1] * c->n[2] * c->nval;
    if (c->n[0] < 1 || c->n[1] < 1 || c->n[2] < 1 || total > (double)n) return NULL;
    c->ndata = (size_t)total;
    c->data = pg_alloc_raw(a, c->ndata * sizeof(double));
    for (size_t i = 0; i < c->ndata; i++) NUM_(c->data[i]);
#undef NUM_
    while (p < end && isws(*p)) p++;
    return p == end ? c : NULL;
}
pg_cube *pg_cube_read(pg_arena *a, const char *path) {
    const size_t mark = pg_mark(pg_tmp());
    size_t n;
    const char *text = pg_slurp(pg_tmp(), path, &n);
    pg_cube *c = text ? pg_cube_parse(a, text, n) : NULL;
    pg_release(pg_tmp(), mark);
    return c;
}
typedef struct { int fd, fail; size_t n; char b[4096]; } out;
static void flush(out *o) {
    size_t done = 0;
    while (done < o->n && !o->fail) {
        const ssize_t w = write(o->fd, o->b + done, o->n - done);
        if (w <= 0) o->fail = 1; else done += (size_t)w;
    }
    o->n = 0;
}
static void emit(out *o, const char *fmt, ...) {
    va_list ap;
    if (o->n + 512 > sizeof(o->b)) flush(o);
    va_start(ap, fmt);
    const int k = vsnprintf(o->b + o->n, 512, fmt, ap);
    va_end(ap);
    o->n += k < 511 ? (size_t)k : 511;
}
int pg_cube_write(const pg_cube *c, const char *path) {
    out o;
    o.fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    o.fail = 0;
    o.n = 0;
    if (o.fd < 0) return -1;
    const int sign = c->angstrom ? -1 : 1;
    emit(&o, "%s\n", c->comment[0]);
    emit(&o, "%s\n", c->comment[1]);
    emit(&o, "%5d%12.6f%12.6f%12.6f%5d\n", c->nid ? -c->natom : c->natom, c->origin[0], c->origin[1], c->origin[2], c->nid ? 1 : c->nval);
    for (int d = 0; d < 3; d++) emit(&o, "%5d%12.6f%12.6f%12.6f\n", sign * c->n[d], c->axis[d][0], c->axis[d][1], c->axis[d][2]);
    for (int i = 0; i < c->natom; i++)
        emit(&o, "%5d%12.6f%12.6f%12.6f%12.6f\n", c->z[i], c->charge[i], c->xyz[3 * i], c->xyz[3 * i + 1], c->xyz[3 * i + 2]);
    if (c->nid) {
        emit(&o, "%5d", c->nid);
        for (int i = 0; i < c->nid; i++)
            emit(&o, "%5d%s", c->ids[i], (i % 10 == 8 || i == c->nid - 1) ? "\n" : "");
    }
    const size_t row = (size_t)c->n[2] * (size_t)c->nval;
    for (size_t i = 0; i < c->ndata; i++) emit(&o, "%13.5E%s", c->data[i], (i % row) % 6 == 5 || i % row == row - 1 ? "\n" : "");
    flush(&o);
    if (close(o.fd)) o.fail = 1;
    return o.fail ? -1 : 0;
}
static double volume(const pg_cube *c) {
    const double(*a)[3] = c->axis;
    return fabs(a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]));
}
static inline void span_max(const double *x, size_t n, size_t stride, double *m) {
    double v = *m;
    for (size_t i = 0; i < n; i++) v = x[i * stride] > v ? x[i * stride] : v;
    *m = v;
}
void pg_cube_measure(const pg_cube *c, pg_cube_stats *s) {
    double lo = INFINITY, hi = -INFINITY, sum = 0;
    int bad = 0;
    for (size_t i = 0; i < c->ndata; i++) {
        const double v = c->data[i];
        lo = v < lo ? v : lo;
        hi = v > hi ? v : hi;
        sum += v;
        bad |= !isfinite(v);
    }
    const size_t nx = (size_t)c->n[0], ny = (size_t)c->n[1], nz = (size_t)c->n[2] * (size_t)c->nval;
    double face = -INFINITY;
    span_max(c->data, ny * nz, 1, &face);
    span_max(c->data + (nx - 1) * ny * nz, ny * nz, 1, &face);
    for (size_t x = 0; x < nx; x++) {
        span_max(c->data + x * ny * nz, nz, 1, &face);
        span_max(c->data + x * ny * nz + (ny - 1) * nz, nz, 1, &face);
        for (size_t v = 0; v < (size_t)c->nval; v++) {
            span_max(c->data + x * ny * nz + v, ny, nz, &face);
            span_max(c->data + x * ny * nz + nz - c->nval + v, ny, nz, &face);
        }
    }
    s->minimum = lo; s->maximum = hi; s->sum = sum; s->integral = sum * volume(c); s->boundary_max = face; s->finite = !bad;
}
double pg_cube_registration(const pg_cube *c, const double *xyz, int natom) {
    if (natom != c->natom) return INFINITY;
    const double unit = c->angstrom ? 1.0 : PG_BOHR_ANGSTROM;
    double worst = 0;
    for (int i = 0; i < 3 * natom; i++) {
        const double d = fabs(c->xyz[i] * unit - xyz[i]);
        worst = d > worst ? d : worst;
    }
    return worst;
}
int pg_cube_same_grid(const pg_cube *a, const pg_cube *b) {
    if (a->natom != b->natom || a->angstrom != b->angstrom || memcmp(a->n, b->n, sizeof(a->n)) ||
        memcmp(a->origin, b->origin, sizeof(a->origin)) || memcmp(a->axis, b->axis, sizeof(a->axis))) return 0;
    return !memcmp(a->z, b->z, (size_t)a->natom * sizeof(int)) && !memcmp(a->xyz, b->xyz, (size_t)a->natom * 3 * sizeof(double));
}
pg_val *pg_cube_value(pg_arena *a, const pg_cube *c) {
    pg_val *o = pg_obj(a), *comments = pg_arr(a), *dims = pg_arr(a), *z = pg_arr(a), *stats = pg_obj(a);
    pg_push(a, comments, pg_str(a, c->comment[0]));
    pg_push(a, comments, pg_str(a, c->comment[1]));
    for (int k = 0; k < 3; k++) pg_push(a, dims, pg_int(a, c->n[k]));
    for (int k = 0; k < c->natom; k++) pg_push(a, z, pg_int(a, c->z[k]));
    pg_cube_stats s;
    pg_cube_measure(c, &s);
    pg_add(a, stats, "minimum", pg_num(a, s.minimum));
    pg_add(a, stats, "maximum", pg_num(a, s.maximum));
    pg_add(a, stats, "sum", pg_num(a, s.sum));
    pg_add(a, stats, "integral", pg_num(a, s.integral));
    pg_add(a, stats, "boundary_maximum", pg_num(a, s.boundary_max));
    pg_add(a, stats, "finite", pg_bool(a, s.finite));
    pg_add(a, o, "comments", comments);
    pg_add(a, o, "dimensions", dims);
    pg_add(a, o, "values_per_point", pg_int(a, c->nval));
    pg_add(a, o, "origin", pg_vec(a, c->origin, 3, 0));
    pg_add(a, o, "axes", pg_vec(a, &c->axis[0][0], 9, 3));
    pg_add(a, o, "atomic_numbers", z);
    pg_add(a, o, "coordinates", pg_vec(a, c->xyz, 3 * (size_t)c->natom, 3));
    pg_add(a, o, "statistics", stats);
    return o;
}
