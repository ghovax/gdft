/* XYZ frames, and MDL SDF and Molfile records. */
#include "pgauss/pg_mol.h"
#include "pgauss/pg_text.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *pg_xyz_frames(pg_arena *a, const int *numbers, int natom, const double *g, int nframes, const int *charge,
                          const int *multiplicity) {
    for (int i = 0; i < natom; i++) if (!pg_symbol(numbers[i])) return NULL;
    for (size_t i = 0; i < (size_t)nframes * 3 * (size_t)natom; i++) if (!isfinite(g[i])) return NULL;
    char pairs[96] = "";
    int k = 0;
    if (charge) k = snprintf(pairs, sizeof(pairs), " charge=%d", *charge);
    if (multiplicity) snprintf(pairs + k, sizeof(pairs) - (size_t)k, " multiplicity=%d", *multiplicity);
    const size_t cap = (size_t)nframes * (128 + (size_t)natom * 80) + 1;
    char *out = pg_alloc_raw(a, cap), *q = out;
    for (int f = 0; f < nframes; f++) {
        q += snprintf(q, 160, "%d\nMolecular geometry%s\n", natom, pairs);
        for (int i = 0; i < natom; i++) {
            const double *x = g + (size_t)f * 3 * natom + 3 * i;
            const size_t left = cap - (size_t)(q - out);
            int w = snprintf(q, left, "%s %.9f %.9f %.9f\n", pg_symbol(numbers[i]), x[0], x[1], x[2]);
            if (w >= 80) w = snprintf(q, left, "%s %.9g %.9g %.9g\n", pg_symbol(numbers[i]), x[0], x[1], x[2]);
            q += w;
        }
    }
    *q = 0;
    return out;
}
static double fixed(pg_span l, size_t from, size_t len, int *bad) {
    if (from >= l.n) { *bad = 1; return 0; }
    const double v = pg_pf(l.s + from, from + len > l.n ? l.n - from : len);
    if (isnan(v)) { *bad = 1; return 0; }
    return v;
}
typedef struct { pg_span *s; double *x; size_t n, cs, nx, cx; long bonds; int bad; } atoms;
static void v2000(const pg_text *t, size_t first, size_t end, pg_span counts, atoms *at) {
    const long n = (long)fixed(counts, 0, 3, &at->bad);
    at->bonds = (long)fixed(counts, 3, 3, &at->bad);
    for (long i = 0; i < n && first + (size_t)i < end; i++) {
        const pg_span row = pg_line(t, first + (size_t)i);
        pg_span sym = row.n > 31 ? pg_strip(row.s + 31, row.n - 31 < 3 ? row.n - 31 : 3) : (pg_span){"", 0};
        PG_VPUSH(at->s, at->n, at->cs, sym);
        for (int k = 0; k < 3; k++) PG_VPUSH(at->x, at->nx, at->cx, fixed(row, (size_t)(10 * k), 10, &at->bad));
    }
}
static void v3000(const pg_text *t, size_t first, size_t end, atoms *at) {
    int block = 0; /* 1 atom, 2 bond */
    for (size_t i = first; i < end; i++) {
        const pg_span l = pg_line(t, i);
        if (!pg_starts(l, "M  V30 ")) continue;
        pg_span f[16];
        const int nf = pg_words(l.s + 7, l.n - 7, f, 16);
        if (nf >= 2 && pg_eq(f[0], "BEGIN") && (pg_eq(f[1], "ATOM") || pg_eq(f[1], "BOND"))) block = pg_eq(f[1], "ATOM") ? 1 : 2;
        else if (nf >= 1 && pg_eq(f[0], "END")) block = 0;
        else if (nf >= 3 && pg_eq(f[0], "COUNTS")) at->bonds = atol(f[2].s);
        else if (block == 1 && nf >= 5) {
            PG_VPUSH(at->s, at->n, at->cs, f[1]);
            for (int k = 0; k < 3; k++) PG_VPUSH(at->x, at->nx, at->cx, pg_pf(f[2 + k].s, f[2 + k].n));
        }
    }
}
/* the header date, MMDDYYHHmm, as ISO text */
static pg_val *written(pg_arena *a, pg_span header) {
    if (header.n < 20) return pg_null(a);
    const char *d = header.s + 10;
    for (int i = 0; i < 10; i++) if (d[i] < '0' || d[i] > '9') return pg_null(a);
#define TWO(i) ((d[i] - '0') * 10 + (d[i + 1] - '0'))
    const int month = TWO(0), day = TWO(2), yy = TWO(4), hour = TWO(6), minute = TWO(8);
    const int year = yy < 69 ? 2000 + yy : 1900 + yy;
    static const int days[] = {31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12 || day < 1 || day > days[month - 1] || hour > 23 || minute > 59) return pg_null(a);
    if (month == 2 && day == 29 && (year % 4 || (!(year % 100) && year % 400))) return pg_null(a);
#undef TWO
    return pg_str(a, pg_fmt(a, "%04d-%02d-%02dT%02d:%02d:00", year, month, day, hour, minute));
}
static pg_val *record(pg_arena *a, const char *block, size_t n, int *error) {
    while (n && *block == '\n') block++, n--;
    while (n && block[n - 1] == '\n') n--;
    const pg_text t = pg_index(pg_tmp(), block, n);
    if (t.nl < 4 || !pg_strip(block, n).n) return NULL;
    const pg_span counts = pg_line(&t, 3);
    size_t mend = t.nl;
    for (size_t i = 0; i < t.nl; i++) if (pg_starts(pg_line(&t, i), "M  END")) { mend = i; break; }
    atoms at = {0};
    if (pg_contains(counts.s, counts.n, "V3000")) v3000(&t, 4, t.nl, &at);
    else if (pg_contains(counts.s, counts.n, "V2000") || pg_strip(counts.s, counts.n < 6 ? counts.n : 6).n)
        v2000(&t, 4, t.nl, counts, &at);
    else { *error = 1; return NULL; }
    if (at.bad) { *error = 1; return NULL; }
    pg_val *numbers = pg_arr(a), *props = pg_obj(a);
    for (size_t i = 0; i < at.n; i++) {
        const int z = pg_atomic_number(at.s[i].s, at.s[i].n);
        if (!z) { *error = 1; return NULL; }
        pg_push(a, numbers, pg_int(a, z));
    }
    const char *name = NULL;
    for (size_t i = mend + 1; i < t.nl; i++) {
        const pg_span l = pg_line(&t, i), s = pg_strip(l.s, l.n);
        if (l.n && *l.s == '>') {
            const char *lt = memchr(l.s, '<', l.n);
            if (lt) {
                const char *gt = memchr(lt + 1, '>', (size_t)(l.s + l.n - lt - 1));
                name = pg_dup(a, lt + 1, gt ? (size_t)(gt - lt - 1) : (size_t)(l.s + l.n - lt - 2));
            } else {
                const pg_span r = pg_strip(l.s + 1, l.n - 1);
                name = pg_dup(a, r.s, r.n);
            }
            pg_set(a, props, name, pg_str(a, ""));
        } else if (name && s.n) {
            const char *old = pg_s(pg_get(props, name));
            const char *joined = pg_fmt(a, "%s\n%.*s", old, (int)l.n, l.s);
            const pg_span x = pg_strip(joined, strlen(joined));
            pg_set(a, props, name, pg_strn(a, x.s, x.n));
        } else if (!s.n) name = NULL;
    }
    const pg_span header = pg_line(&t, 1), title = pg_strip(pg_line(&t, 0).s, pg_line(&t, 0).n);
    const pg_span comment = pg_strip(pg_line(&t, 2).s, pg_line(&t, 2).n);
    pg_span program = header.n > 2 ? (pg_span){header.s + 2, header.n - 2 < 8 ? header.n - 2 : 8} : (pg_span){"", 0};
    while (program.n && (*program.s == ' ' || *program.s == '-')) program.s++, program.n--;
    while (program.n && (program.s[program.n - 1] == ' ' || program.s[program.n - 1] == '-')) program.n--;
    const int dim = header.n >= 22 && (!memcmp(header.s + 20, "2D", 2) || !memcmp(header.s + 20, "3D", 2));
    pg_val *o = pg_obj(a);
    pg_add(a, o, "title", pg_strn(a, title.s, title.n));
    pg_add(a, o, "program", pg_strn(a, program.s, program.n));
    pg_add(a, o, "written", written(a, header));
    pg_add(a, o, "dimensions", pg_strn(a, dim ? header.s + 20 : "", dim ? 2 : 0));
    pg_add(a, o, "comment", pg_strn(a, comment.s, comment.n));
    pg_add(a, o, "numbers", numbers);
    pg_add(a, o, "coordinates", pg_vec(a, at.x, at.nx, 3));
    pg_add(a, o, "bonds", pg_int(a, at.bonds));
    pg_add(a, o, "properties", props);
    return o;
}
pg_val *pg_parse_sdf(pg_arena *a, const char *text, size_t n) {
    const size_t mark = pg_mark(pg_tmp());
    pg_val *out = pg_arr(a);
    const char *p = text, *end = text + n;
    int error = 0;
    while (p <= end && !error) {
        const char *q = pg_memfind(p, (size_t)(end - p), "$$$$");
        pg_val *r = record(a, p, (size_t)((q ? q : end) - p), &error);
        if (r) pg_push(a, out, r);
        if (!q) break;
        p = q + 4;
    }
    pg_release(pg_tmp(), mark);
    return error ? NULL : out;
}
pg_val *pg_read_sdf(pg_arena *a, const char *path) {
    const size_t mark = pg_mark(a);
    size_t n;
    const char *text = pg_slurp(a, path, &n);
    if (!text) { pg_release(a, mark); return NULL; }
    return pg_parse_sdf(a, text, n);
}
int pg_atom_values(const char *text, double *values, int natom) {
    const size_t mark = pg_mark(pg_tmp());
    const pg_span all = pg_strip(text, strlen(text));
    const pg_text t = pg_index(pg_tmp(), all.s, all.n);
    int ok = 0;
    pg_span w[4];
    if (t.nl >= 2 && pg_words(pg_line(&t, 0).s, pg_line(&t, 0).n, w, 4) == 1 && pg_isdigits(w[0].s, w[0].n) &&
        atol(w[0].s) == (long)t.nl - 1) {
        ok = 1;
        for (int i = 0; i < natom; i++) values[i] = 0;
        for (size_t i = 1; i < t.nl && ok; i++) {
            const int nw = pg_words(pg_line(&t, i).s, pg_line(&t, i).n, w, 4);
            if (nw != 2 || !pg_isint(w[0].s, w[0].n)) { ok = 0; break; }
            const long atom = atol(w[0].s);
            const double v = pg_pf(w[1].s, w[1].n);
            const long at = atom - 1 < 0 ? atom - 1 + natom : atom - 1; /* Python's negative index */
            if (at < 0 || at >= natom || isnan(v)) ok = 0; else values[at] = v;
        }
    }
    pg_release(pg_tmp(), mark);
    return ok;
}
int pg_parse_xyz(pg_arena *a, const char *text, size_t n, int **numbers, double **xyz) {
    const size_t mark = pg_mark(pg_tmp());
    const pg_text t = pg_index(pg_tmp(), text, n);
    int result = -1;
    pg_span w[8];
    if (t.nl >= 2 && pg_words(pg_line(&t, 0).s, pg_line(&t, 0).n, w, 8) == 1 && pg_isdigits(w[0].s, w[0].n)) {
        const long count = atol(w[0].s);
        if (count >= 1 && (size_t)count <= t.nl - 2) {
            int *z = pg_alloc_raw(a, (size_t)count * sizeof(int));
            double *x = pg_alloc_raw(a, (size_t)count * 3 * sizeof(double));
            long i = 0;
            for (; i < count; i++) {
                const pg_span l = pg_line(&t, (size_t)i + 2);
                if (pg_words(l.s, l.n, w, 8) < 4) break;
                z[i] = pg_isdigits(w[0].s, w[0].n) ? atoi(w[0].s) : pg_atomic_number(w[0].s, w[0].n);
                for (int k = 0; k < 3; k++) x[3 * i + k] = pg_pf(w[1 + k].s, w[1 + k].n);
                if (z[i] < 1 || isnan(x[3 * i]) || isnan(x[3 * i + 1]) || isnan(x[3 * i + 2])) break;
            }
            if (i == count) { *numbers = z; *xyz = x; result = (int)count; }
        }
    }
    pg_release(pg_tmp(), mark);
    return result;
}
int pg_read_xyz(pg_arena *a, const char *path, int **numbers, double **xyz) {
    size_t n;
    const char *text = pg_slurp(a, path, &n);
    return text ? pg_parse_xyz(a, text, n, numbers, xyz) : -1;
}
