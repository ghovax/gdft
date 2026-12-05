#pragma once
/* Shared by the log readers: one linked job's text, its line index and regex iteration. */
#include "pgauss/pg_log.h"
#include "pgauss/pg_re.h"
#include "pgauss/pg_text.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    pg_arena *a;
    const char *s;     /* linked job text */
    size_t n;
    pg_text t;
    int has_ready;
    uint64_t has[2];
    size_t *sec_v;
    size_t sec_n, sec_cap;
} J;
enum {
    PG_F_IRC = 100,
    PG_F_INTERNAL,
    PG_F_GIC,
    PG_F_OPT,
    PG_F_STAB,
    PG_F_S2,
    PG_F_MO_COEF,
    PG_F_AO_BASIS,
    PG_F_EXCITED,
    PG_F_BONDS,
    PG_F_HESSIAN,
    PG_F_RESPONSE,
    PG_F_NMR,
    PG_F_SOLVENT,
    PG_F_DIEL,
    PG_F_BOYS,
    PG_F_FREQ,
    PG_F_THERMO,
    PG_F_ISOTOPES,
    PG_F_LARGEST_MO,
    PG_F_ENTERING_LINK,
    PG_F_SCF_FAIL,
    PG_F_ERR_TERM,
    PG_F_COUNT
};
static inline int pg_has(const J *j, int bit) {
    return !j->has_ready || (int)((j->has[bit >> 6] >> (bit & 63)) & 1ull);
}

#define NUM PG_NUMBER
/* literal patterns compile once per call site */
#define RXF(p, f) __extension__({ static _Thread_local const pg_re *r_; if (!r_) r_ = pg_rx((p), (f)); r_; })
#define RX(p) RXF(p, 0)
#define RXM(p) RXF(p, PG_RE_M)
#define RXS(p) RXF(p, PG_RE_S)

/* next match of r in s[0, end) at or after *pos */
static inline int nxt(const pg_re *r, const char *s, size_t end, size_t *pos, pg_match *m) {
    if (*pos > end || !pg_re_search(r, s, end, *pos, m)) return 0;
    *pos = m->e[0] > m->b[0] ? m->e[0] : m->b[0] + 1;
    return 1;
}
#define EACH(r, from, end) for (size_t pos_ = (from); nxt((r), j->s, (end), &pos_, &m);)
static inline int first_in(const pg_re *r, const J *j, size_t from, size_t end, pg_match *m) {
    return pg_re_search(r, j->s, end, from, m);
}
static inline int last_in(const pg_re *r, const J *j, pg_match *out) {
    pg_match m;
    int found = 0;
    EACH(r, 0, j->n) { *out = m; found = 1; }
    return found;
}
static inline int last_lit(const char *lit, const pg_re *r, const J *j, pg_match *out) {
    size_t end = j->n, mlen = strlen(lit);
    while (end >= mlen) {
        const char *p = pg_rfind(j->s, end, lit);
        if (!p) return 0;
        size_t pos = (size_t)(p - j->s);
        size_t lb = pos;
        while (lb > 0 && j->s[lb - 1] != '\n') lb--;
        size_t le = pos + mlen;
        while (le < j->n && j->s[le] != '\n') le++;
        if (pg_re_search(r, j->s, le, lb, out)) return 1;
        end = pos;
    }
    return 0;
}
static inline double capf(const J *j, const pg_match *m, int g) {
    return m->b[g] == SIZE_MAX ? NAN : pg_pf(j->s + m->b[g], m->e[g] - m->b[g]);
}
static inline long capi(const J *j, const pg_match *m, int g) {
    return m->b[g] == SIZE_MAX ? 0 : strtol(j->s + m->b[g], NULL, 10);
}
static inline pg_val *caps(const J *j, const pg_match *m, int g) {
    return m->b[g] == SIZE_MAX ? pg_null(j->a) : pg_strn(j->a, j->s + m->b[g], m->e[g] - m->b[g]);
}
static inline pg_val *capstrip(const J *j, const pg_match *m, int g) {
    pg_span x = pg_strip(j->s + m->b[g], m->e[g] - m->b[g]);
    return pg_strn(j->a, x.s, x.n);
}
static inline size_t lineno(const J *j, size_t off) { return pg_lineno(&j->t, off); }
/* index of the first line starting at or after offset */
static inline size_t line_after(const J *j, size_t off) {
    size_t i = pg_lineno(&j->t, off) - 1;
    return j->t.nl && j->t.off[i] >= off ? i : i + 1;
}

#define SET(o, k, v) pg_set(j->a, (o), (k), (v))
#define ADD(o, k, v) pg_add(j->a, (o), (k), (v))
#define PUSH(o, v) pg_push(j->a, (o), (v))
#define NUMV(x) (isnan(x) ? pg_null(j->a) : pg_num(j->a, (x)))
#define INTV(x) pg_int(j->a, (long long)(x))
#define BOOLV(x) pg_bool(j->a, (x))
#define STRV(x) pg_str(j->a, (x))
#define OBJ() pg_obj(j->a)
#define ARR() pg_arr(j->a)
#define NUL() pg_null(j->a)

/* growable array of offsets */
typedef struct { size_t *v; size_t n, cap; } offs;
static inline void offs_push(offs *o, size_t x) {
    if (o->n == o->cap) { o->cap = o->cap * 2 + 32; o->v = pg_trealloc(o->v, o->cap * sizeof(size_t)); }
    o->v[o->n++] = x;
}
static inline size_t offs_lt(const offs *o, size_t x) { /* count of entries below x */
    size_t lo = 0, hi = o->n;
    while (lo < hi) { size_t mid = (lo + hi) / 2; if (o->v[mid] < x) lo = mid + 1; else hi = mid; }
    return lo;
}
void pg_find_all(offs *o, const char *s, size_t n, const char *needle);
const char *pg_ifind(const char *s, size_t n, const char *needle);
void pg_ifind_all(offs *o, const char *s, size_t n, const char *needle);
/* case-insensitive search of a pattern, split at its top-level alternation so each branch keeps its literal */
void pg_isearch_all(offs *o, const J *j, const char *pattern);
int pg_isearch(const J *j, const char *pattern);
typedef struct {
    uint16_t pat;
    uint8_t off, len;
    uint16_t next;
    char lit[28];
} pg_mp_ent;
typedef struct {
    int ready, n, nent;
    uint64_t always[2];
    uint16_t head[8192];
    pg_mp_ent ent[2048];
} pg_mp;
void pg_mp_add(pg_mp *mp, int idx, const char *pattern);
void pg_mp_scan(const pg_mp *mp, const char *s, size_t n, uint64_t out[2]);
void pg_doc_scan(J *j);

/* geometry.c */
typedef struct { size_t off; double energy; long geometry; } pg_evref;
void pg_read_cartesian(J *j, pg_val *job, offs *geo_off, offs *force_off, pg_val **geoms, pg_val **forces);
pg_val *pg_read_evaluations(J *j, const offs *geo_off, const offs *force_off, offs *ev_off, long **ev_geom);
pg_val *pg_read_optimization(J *j, const offs *ev_off, long **opt_eval, long **opt_point, offs *opt_off, int *nopt);
pg_val *pg_read_checks(J *j, size_t from, size_t end);
pg_val *pg_read_scan_points(J *j, const offs *ev_off, int nopt, const long *opt_eval, const long *opt_point);
pg_val *pg_read_internal(J *j);
pg_val *pg_read_gic_counts(J *j);
void pg_read_irc(J *j, pg_val *job, const offs *ev_off);
/* job.c */
pg_val *pg_read_route(J *j);
void pg_read_settings(J *j, pg_val *job, const char *route);
pg_val *pg_read_archives(J *j);
/* electronic.c, excited.c, population.c, properties.c, vibrations.c */
pg_val *pg_read_scf(J *j);
pg_val *pg_read_energies(J *j);
void pg_read_stability(J *j, pg_val *job);
pg_val *pg_read_orbitals(J *j);
pg_val *pg_read_basis(J *j);
void pg_read_excited(J *j, pg_val *job);
pg_val *pg_read_populations(J *j, const offs *ev_off, const long *ev_geom, const offs *geo_off);
pg_val *pg_read_bonds(J *j);
pg_val *pg_read_hessians(J *j);
void pg_read_response(J *j, pg_val *job);
pg_val *pg_read_nmr(J *j);
pg_val *pg_read_solvent(J *j);
pg_val *pg_read_dielectric(J *j);
pg_val *pg_read_boys(J *j);
pg_val *pg_read_frequency_sets(J *j);
void pg_read_thermo(J *j, pg_val *job);
long pg_natoms_last(J *j);
/* status.c */
pg_val *pg_log_status(pg_arena *a, const char *path, pg_val *const *jobs, int njobs, const pg_logopt *opt);
void pg_log_sections(const J *j, pg_val *sections, int job);
pg_val *pg_log_coverage(J *j, pg_val *job, int index, int category);
void pg_log_coverage_and_sections(J *j, pg_val *job, int index, pg_val *coverage, pg_val *sections);
