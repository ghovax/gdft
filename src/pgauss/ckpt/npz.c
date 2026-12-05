#include "pgauss/pg_npz.h"
#include "pgauss/pg_text.h"
#include <fcntl.h>
#include <stdlib.h>
#include <math.h>
static double f32_to_f64(uint32_t w) {
    const int sign = (int)(w >> 31), exp = (int)((w >> 23) & 0xffu);
    const uint32_t frac = w & 0x7fffffu;
    if (exp == 0xff) return frac ? NAN : (sign ? -INFINITY : INFINITY);
    if (exp == 0) return frac ? ldexp((double)frac, -149) * (sign ? -1.0 : 1.0) : (sign ? -0.0 : 0.0);
    return ldexp((double)(0x800000u | frac), exp - 150) * (sign ? -1.0 : 1.0);
}
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t le(const unsigned char *p, int n) {
    uint64_t v = 0;
    for (int i = n - 1; i >= 0; i--) v = v << 8 | p[i];
    return v;
}
/* the raw bytes of a file: pg_slurp rewrites line ends, which would corrupt binary data */
static unsigned char *bytes(pg_arena *a, const char *path, size_t *n) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 22) { close(fd); return NULL; }
    unsigned char *b = pg_alloc_raw(a, (size_t)st.st_size);
    size_t got = 0;
    while (got < (size_t)st.st_size) {
        const ssize_t r = read(fd, b + got, (size_t)st.st_size - got);
        if (r <= 0) break;
        got += (size_t)r;
    }
    close(fd);
    *n = got;
    return got == (size_t)st.st_size ? b : NULL;
}
static int parse_npy(pg_arena *a, const unsigned char *d, size_t n, pg_npy *out) {
    if (n < 12 || memcmp(d, "\x93NUMPY", 6)) return -1;
    const int wide = d[6] >= 2;
    const size_t hlen = (size_t)le(d + 8, wide ? 4 : 2), start = (wide ? 12 : 10);
    if (start + hlen > n) return -1;
    const char *h = pg_dup(pg_tmp(), (const char *)d + start, hlen);
    const char *descr = strstr(h, "'descr':"), *shape = strstr(h, "'shape':");
    if (!descr || !shape) return -1;
    descr = strchr(descr + 8, '\'');
    if (!descr) return -1;
    const char kind = descr[2];
    const int size = atoi(descr + 3);
    if (descr[1] == '>' || size < 1 || size > 8) return -1;
    const int fortran = strstr(h, "'fortran_order': True") != NULL;
    shape = strchr(shape, '(');
    if (!shape) return -1;
    out->ndim = 0;
    out->n = 1;
    for (const char *p = shape + 1; *p && *p != ')';) {
        char *e;
        const long v = strtol(p, &e, 10);
        if (e == p) { p++; continue; }
        if (out->ndim >= 4 || v < 0) return -1;
        out->shape[out->ndim++] = (size_t)v;
        out->n *= (size_t)v;
        p = e;
    }
    const unsigned char *x = d + start + hlen;
    if (out->n > (n - start - hlen) / (size_t)size) return -1;
    double *v = pg_alloc_raw(a, (out->n ? out->n : 1) * sizeof(double));
    for (size_t i = 0; i < out->n; i++) {
        size_t src = i;
        if (fortran && out->ndim > 1) { /* column-major to row-major */
            size_t rest = i, idx[4], mul = 1;
            for (int k = out->ndim - 1; k >= 0; k--) { idx[k] = rest % out->shape[k]; rest /= out->shape[k]; }
            src = 0;
            for (int k = 0; k < out->ndim; k++) { src += idx[k] * mul; mul *= out->shape[k]; }
        }
        const unsigned char *s = x + src * (size_t)size;
        const uint64_t u = le(s, size);
        if (kind == 'f' && size == 8) { double t; memcpy(&t, &u, 8); v[i] = t; }
        else if (kind == 'f' && size == 4) v[i] = f32_to_f64((uint32_t)u);
        else if (kind == 'i') {
            const int shift = 64 - 8 * size;
            v[i] = (double)((int64_t)(u << shift) >> shift);
        } else if (kind == 'u' || kind == 'b') v[i] = (double)u;
        else return -1;
    }
    out->data = v;
    return 0;
}
static pg_npz *parse_zip(pg_arena *a, const unsigned char *b, size_t n) {
    size_t eocd = n - 22;
    while (eocd && le(b + eocd, 4) != 0x06054b50 && n - eocd < 65600) eocd--;
    if (le(b + eocd, 4) != 0x06054b50) return NULL;
    uint64_t count = le(b + eocd + 10, 2), off = le(b + eocd + 16, 4);
    if ((count == 0xffff || off == 0xffffffffu) && eocd >= 20 && le(b + eocd - 20, 4) == 0x07064b50) {
        const uint64_t at = le(b + eocd - 12, 8);
        if (at + 56 > n || le(b + at, 4) != 0x06064b50) return NULL;
        count = le(b + at + 32, 8);
        off = le(b + at + 48, 8);
    }
    if (count > 100000) return NULL;
    pg_npz *z = pg_alloc(a, sizeof(*z));
    z->v = pg_alloc(a, (size_t)(count ? count : 1) * sizeof(pg_npy));
    for (uint64_t e = 0; e < count; e++) {
        if (off + 46 > n || le(b + off, 4) != 0x02014b50) return NULL;
        const int method = (int)le(b + off + 10, 2);
        uint64_t csize = le(b + off + 20, 4), usize = le(b + off + 24, 4), local = le(b + off + 42, 4);
        const size_t nn = (size_t)le(b + off + 28, 2), ne = (size_t)le(b + off + 30, 2), nc = (size_t)le(b + off + 32, 2);
        if (off + 46 + nn + ne > n) return NULL;
        for (size_t x = off + 46 + nn; x + 4 <= off + 46 + nn + ne;) { /* zip64 extra field */
            const int id = (int)le(b + x, 2);
            const size_t len = (size_t)le(b + x + 2, 2);
            if (id == 1) {
                size_t at = x + 4;
                if (usize == 0xffffffffu) { usize = le(b + at, 8); at += 8; }
                if (csize == 0xffffffffu) { csize = le(b + at, 8); at += 8; }
                if (local == 0xffffffffu) local = le(b + at, 8);
            }
            x += 4 + len;
        }
        const char *name = (const char *)b + off + 46;
        size_t keep = nn;
        if (keep > 4 && !memcmp(name + keep - 4, ".npy", 4)) keep -= 4;
        if (local + 30 > n) return NULL;
        const uint64_t data = local + 30 + le(b + local + 26, 2) + le(b + local + 28, 2);
        if (data > n || csize > n - data || usize > ((uint64_t)1 << 33)) return NULL;
        const unsigned char *raw = b + data;
        if (method == 8) {
            unsigned char *u = pg_alloc_raw(pg_tmp(), (size_t)usize + 1);
            if (pg_inflate(raw, (size_t)csize, u, (size_t)usize)) return NULL;
            raw = u;
        } else if (method != 0) return NULL;
        z->v[z->n].name = pg_dup(a, name, keep);
        if (!parse_npy(a, raw, (size_t)usize, &z->v[z->n])) z->n++;
        off += 46 + nn + ne + nc;
    }
    return z;
}
pg_npz *pg_npz_parse(pg_arena *a, const unsigned char *data, size_t n) {
    if (!data || n < 22) return NULL;
    const size_t mark = pg_mark(pg_tmp());
    pg_npz *z = parse_zip(a, data, n);
    pg_release(pg_tmp(), mark);
    return z;
}
pg_npz *pg_npz_read(pg_arena *a, const char *path) {
    const size_t mark = pg_mark(pg_tmp());
    size_t n = 0;
    const unsigned char *b = bytes(pg_tmp(), path, &n);
    pg_npz *z = b ? parse_zip(a, b, n) : NULL;
    pg_release(pg_tmp(), mark);
    return z;
}
const pg_npy *pg_npz_find(const pg_npz *z, const char *name) {
    for (int i = 0; i < z->n; i++) if (!strcmp(z->v[i].name, name)) return &z->v[i];
    return NULL;
}
