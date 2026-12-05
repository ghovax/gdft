#include "pgauss/pg_ckpt.h"
#include "pgauss/pg_mol.h"
#include "pgauss/pg_num.h"
#include "pgauss/pg_text.h"
#include <math.h>
#include <string.h>
#include <strings.h>

static inline int isws(char c) { return c == ' ' || (c >= 9 && c <= 13); }
static uint64_t hash(const char *s) {
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ull;
    return h;
}
static const char *field(pg_arena *a, const char *s, size_t n) {
    const pg_span x = pg_strip(s, n);
    return pg_dup(a, x.s, x.n);
}
static void index_records(pg_arena *a, pg_fchk *f) {
    int size = 64;
    while (size < 2 * (int)f->nrec + 8) size *= 2;
    f->nhash = size;
    f->hash = pg_alloc(a, (size_t)size * sizeof(int));
    for (size_t i = 0; i < f->nrec; i++) {
        int at = (int)(hash(f->rec[i].name) & (uint64_t)(size - 1));
        while (f->hash[at] && strcmp(f->rec[f->hash[at] - 1].name, f->rec[i].name)) at = (at + 1) & (size - 1);
        f->hash[at] = (int)i + 1; /* a repeated name keeps the later record */
    }
}
pg_fchk *pg_fchk_parse(pg_arena *a, const char *text, size_t n) {
    pg_fchk *f = pg_alloc(a, sizeof(*f));
    const char *p = text, *end = text + n;
    const char *q = memchr(p, '\n', (size_t)(end - p));
    f->title = field(a, p, (size_t)((q ? q : end) - p));
    p = q ? q + 1 : end;
    q = memchr(p, '\n', (size_t)(end - p));
    const size_t len = (size_t)((q ? q : end) - p);
    f->type = field(a, p, len < 10 ? len : 10);
    f->method = field(a, p + (len < 10 ? len : 10), len < 10 ? 0 : (len < 70 ? len - 10 : 60));
    f->basis = field(a, p + (len < 70 ? len : 70), len < 70 ? 0 : (len < 90 ? len - 70 : 20));
    p = q ? q + 1 : end;
    pg_frec *rec = NULL;
    size_t nr = 0, cap = 0;
    const size_t mark = pg_mark(pg_tmp());
    while (p < end) {
        q = memchr(p, '\n', (size_t)(end - p));
        const char *le = q ? q : end, *line = p;
        p = q ? q + 1 : end;
        /* name in 40 columns, blank, type letter, blank, value */
        if (le - line < 43 || !isws(line[40])) continue;
        const char *k = line + 40;
        while (k < le && isws(*k)) k++;
        if (k >= le || (*k != 'I' && *k != 'R' && *k != 'C') || k + 1 >= le || !isws(k[1])) continue;
        const char type = *k++;
        while (k < le && isws(*k)) k++;
        const int array = le - k >= 2 && k[0] == 'N' && k[1] == '=';
        size_t count = 1;
        if (array) {
            const char *c = k + 2;
            while (c < le && isws(*c)) c++;
            const char *next;
            const int64_t v = pg_atoi(c, le, &next);
            if (next == c || v < 0) goto bad;
            count = (size_t)v;
        }
        if (type == 'C') {
            if (array) for (size_t s = (count + 4) / 5; s && p < end; s--) {
                q = memchr(p, '\n', (size_t)(end - p));
                p = q ? q + 1 : end;
            }
            continue;
        }
        pg_frec r = {0};
        pg_span name = pg_strip(line, 40);
        r.name = pg_dup(a, name.s, name.n);
        r.type = type;
        r.array = array;
        r.n = count;
        if (count > n) goto bad; /* a value takes at least one byte */
        const char *c = array ? p : k, *stop = array ? end : le;
        int64_t *iv = NULL;
        double *rv = NULL;
        if (type == 'I') r.i = iv = pg_alloc_raw(a, (count ? count : 1) * sizeof(*iv));
        else r.r = rv = pg_alloc_raw(a, (count ? count : 1) * sizeof(*rv));
        for (size_t v = 0; v < count; v++) {
            while (c < stop && isws(*c)) c++;
            const char *next = c;
            if (type == 'I') iv[v] = pg_atoi(c, stop, &next);
            else rv[v] = pg_atod(c, stop, &next);
            if (next == c) { /* NaN or Infinity as Fortran writes them */
                const char *w = c + (c < stop && (*c == '-' || *c == '+'));
                if (type == 'I' || stop - w < 3 || (strncasecmp(w, "nan", 3) && strncasecmp(w, "inf", 3))) goto bad;
                rv[v] = (w[0] | 32) == 'n' ? NAN : INFINITY * (*c == '-' ? -1 : 1);
                while (next < stop && !isws(*next)) next++;
            } else if (next < stop && !isws(*next)) goto bad;
            c = next;
        }
        if (array) {
            while (c < stop && *c != '\n' && isws(*c)) c++;
            if (count && c < stop && *c != '\n') goto bad; /* more values than declared */
            p = count ? (c < stop ? c + 1 : end) : p;
        }
        PG_VPUSH(rec, nr, cap, r);
    }
    f->nrec = nr;
    f->rec = pg_alloc(a, (nr ? nr : 1) * sizeof(*rec));
    if (nr) memcpy(f->rec, rec, nr * sizeof(*rec));
    pg_release(pg_tmp(), mark);
    index_records(a, f);
    return f;
bad:
    pg_release(pg_tmp(), mark);
    return NULL;
}
pg_fchk *pg_fchk_read(pg_arena *a, const char *path) {
    const size_t mark = pg_mark(pg_tmp());
    size_t n;
    const char *text = pg_slurp(pg_tmp(), path, &n);
    pg_fchk *f = text ? pg_fchk_parse(a, text, n) : NULL;
    pg_release(pg_tmp(), mark);
    return f;
}
const pg_frec *pg_fchk_find(const pg_fchk *f, const char *name) {
    int at = (int)(hash(name) & (uint64_t)(f->nhash - 1));
    while (f->hash[at]) {
        const pg_frec *r = &f->rec[f->hash[at] - 1];
        if (!strcmp(r->name, name)) return r;
        at = (at + 1) & (f->nhash - 1);
    }
    return NULL;
}
const int64_t *pg_fchk_ints(const pg_fchk *f, const char *name, size_t *n) {
    const pg_frec *r = pg_fchk_find(f, name);
    if (n) *n = r && r->type == 'I' ? r->n : 0;
    return r && r->type == 'I' ? r->i : NULL;
}
const double *pg_fchk_reals(const pg_fchk *f, const char *name, size_t *n) {
    const pg_frec *r = pg_fchk_find(f, name);
    if (n) *n = r && r->type == 'R' ? r->n : 0;
    return r && r->type == 'R' ? r->r : NULL;
}
int64_t pg_fchk_int(const pg_fchk *f, const char *name, int64_t fallback) {
    const pg_frec *r = pg_fchk_find(f, name);
    return r && r->type == 'I' && r->n ? r->i[0] : fallback;
}
double pg_fchk_real(const pg_fchk *f, const char *name, double fallback) {
    const pg_frec *r = pg_fchk_find(f, name);
    return r && r->type == 'R' && r->n ? r->r[0] : fallback;
}
pg_val *pg_fchk_value(pg_arena *a, const pg_fchk *f) {
    pg_val *o = pg_obj(a);
    pg_add(a, o, "Type", pg_str(a, f->type));
    pg_add(a, o, "Method", pg_str(a, f->method));
    pg_add(a, o, "Basis", pg_str(a, f->basis));
    for (size_t i = 0; i < f->nrec; i++) {
        const pg_frec *r = pg_fchk_find(f, f->rec[i].name);
        if (r != &f->rec[i]) continue;
        pg_val *v = r->type == 'I' ? (r->array ? pg_ivec(a, r->i, r->n, 0) : pg_int(a, r->i[0]))
                                   : (r->array ? pg_vec(a, r->r, r->n, 0) : pg_num(a, r->r[0]));
        pg_add(a, o, r->name, v);
    }
    return o;
}
int pg_fchk_geometry(const pg_fchk *f, pg_geom *g) {
    size_t nz, nx;
    g->numbers = pg_fchk_ints(f, "Atomic numbers", &nz);
    g->xyz = pg_fchk_reals(f, "Current cartesian coordinates", &nx);
    const int64_t count = pg_fchk_int(f, "Number of atoms", -1);
    if (!g->numbers || !g->xyz || count < 0 || (size_t)count != nz || nx != 3 * nz) return -1;
    for (size_t i = 0; i < nx; i++) if (!isfinite(g->xyz[i])) return -1;
    g->natom = (int)count;
    return 0;
}
int pg_fchk_vibrations(const pg_fchk *f, pg_vib *v) {
    size_t nm, np;
    const double *modes = pg_fchk_reals(f, "Vib-Modes", &nm), *prop = pg_fchk_reals(f, "Vib-E2", &np);
    if (!modes || !prop) return 0;
    if (pg_fchk_geometry(f, &v->geom)) return -1;
    const size_t atoms = (size_t)v->geom.natom;
    if (!atoms || nm % (3 * atoms)) return -1;
    const size_t count = nm / (3 * atoms);
    if (!count || np % count || np / count < 4 || (long)count != 3 * (long)atoms - 6) return -1;
    for (size_t i = 0; i < np; i++) if (!isfinite(prop[i])) return -1;
    v->nmode = (int)count;
    v->frequency = prop;
    v->mass = prop + count;
    v->constant = prop + 2 * count;
    v->intensity = prop + 3 * count;
    v->modes = modes;
    return 1;
}
const char *pg_vib_trajectory(pg_arena *a, const pg_vib *v, int mode, double amplitude, int steps) {
    if (mode < 1 || mode > v->nmode || !isfinite(amplitude) || amplitude < 0 || steps < 5) return NULL;
    const int n = v->geom.natom;
    const double *d = v->modes + (size_t)(mode - 1) * 3 * (size_t)n;
    double scale = 0;
    for (int i = 0; i < n; i++) {
        const double r = sqrt(d[3 * i] * d[3 * i] + d[3 * i + 1] * d[3 * i + 1] + d[3 * i + 2] * d[3 * i + 2]);
        if (r > scale) scale = r;
    }
    if (scale <= 0) return NULL;
    double *g = pg_alloc_raw(a, (size_t)steps * 3 * (size_t)n * sizeof(double));
    int *numbers = pg_alloc_raw(a, (size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) numbers[i] = (int)v->geom.numbers[i];
    for (int s = 0; s < steps; s++) {
        const double phase = sin(2 * M_PI * s / steps);
        for (int i = 0; i < 3 * n; i++)
            g[(size_t)s * 3 * n + i] = v->geom.xyz[i] * PG_BOHR_ANGSTROM + amplitude * phase * d[i] / scale;
    }
    return pg_xyz_frames(a, numbers, n, g, steps, NULL, NULL);
}
int pg_fchk_irc(pg_arena *a, const pg_fchk *f, pg_irc *irc) {
    size_t nr, nx, ng, nz;
    const double *results = pg_fchk_reals(f, "IRC point       1 Results for each geome", &nr);
    const double *xyz = pg_fchk_reals(f, "IRC point       1 Geometries", &nx);
    const double *grad = pg_fchk_reals(f, "IRC point       1 Gradient at each geome", &ng);
    if (!results || !xyz || !grad) return 0;
    const int64_t *numbers = pg_fchk_ints(f, "Atomic numbers", &nz);
    if (!numbers || !nz || nr % 2 || nx % (3 * nz) || nx / (3 * nz) != nr / 2 || ng != nx) return -1;
    const size_t n = nr / 2, w = 3 * nz;
    for (size_t i = 0; i < nr; i++) if (!isfinite(results[i])) return -1;
    int *order = pg_alloc_raw(a, (n ? n : 1) * sizeof(int));
    for (size_t i = 0; i < n; i++) {
        size_t k = i;
        while (k && results[2 * order[k - 1] + 1] > results[2 * i + 1]) order[k] = order[k - 1], k--;
        order[k] = (int)i;
    }
    for (size_t i = 1; i < n; i++) if (!(results[2 * order[i] + 1] > results[2 * order[i - 1] + 1])) return -1;
    double *x = pg_alloc_raw(a, (nx ? nx : 1) * sizeof(double)), *g = pg_alloc_raw(a, (nx ? nx : 1) * sizeof(double));
    double *c = pg_alloc_raw(a, 3 * (n ? n : 1) * sizeof(double)), *e = c + n, *rms = e + n;
    for (size_t i = 0; i < n; i++) {
        const size_t o = (size_t)order[i];
        memcpy(x + i * w, xyz + o * w, w * sizeof(double));
        memcpy(g + i * w, grad + o * w, w * sizeof(double));
        c[i] = results[2 * o + 1];
        e[i] = results[2 * o];
        double s = 0;
        for (size_t k = 0; k < w; k++) s += g[i * w + k] * g[i * w + k];
        rms[i] = sqrt(s / (double)w);
    }
    *irc = (pg_irc){(int)nz, (int)n, numbers, x, c, e, g, rms};
    return 1;
}
const char *pg_irc_frames(pg_arena *a, const pg_irc *irc) {
    const size_t total = (size_t)irc->npoint * 3 * (size_t)irc->natom;
    double *g = pg_alloc_raw(a, (total ? total : 1) * sizeof(double));
    for (size_t i = 0; i < total; i++) g[i] = irc->xyz[i] * PG_BOHR_ANGSTROM;
    int *numbers = pg_alloc_raw(a, (size_t)irc->natom * sizeof(int));
    for (int i = 0; i < irc->natom; i++) numbers[i] = (int)irc->numbers[i];
    return pg_xyz_frames(a, numbers, irc->natom, g, irc->npoint, NULL, NULL);
}
int pg_fchk_is_nto(const pg_fchk *f) {
    static const char *const names[] = {"Alpha Orbital Energies", "Beta Orbital Energies"};
    int found = 0;
    for (int k = 0; k < 2; k++) {
        size_t n;
        const double *e = pg_fchk_reals(f, names[k], &n);
        if (!e) continue;
        found++;
        if (!n) return 0;
        for (size_t i = 0; i < n; i++) if (!(e[i] >= -1e-6 && e[i] <= 1 + 1e-6)) return 0;
    }
    return found > 0;
}
int pg_fchk_nspin(const pg_fchk *f) { return pg_fchk_find(f, "Beta MO coefficients") ? 2 : 1; }
const double *pg_fchk_spin(const pg_fchk *f, int beta, const char *suffix, size_t *n) {
    char name[96];
    snprintf(name, sizeof(name), "%s %s", beta ? "Beta" : "Alpha", suffix);
    const double *v = pg_fchk_reals(f, name, n);
    if (!v && beta && pg_fchk_nspin(f) == 1) {
        snprintf(name, sizeof(name), "Alpha %s", suffix);
        v = pg_fchk_reals(f, name, n);
    }
    return v;
}
