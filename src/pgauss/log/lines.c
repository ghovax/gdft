/* Account for every line of a log: decoded into a result field, or set aside for a stated reason. */
#include "log.h"
#include "pgauss/pg_tbl.h"

enum { WORDS = 16 };
typedef struct { const pg_re *start, *rows, *ahead, *skip, *epi, *until[8]; int nuntil; } crule;
typedef struct { crule *r; uint64_t always[WORDS], lead[256][WORDS], first[256][WORDS]; int nwords; } catalogue;

static _Thread_local catalogue *compiled;
static _Thread_local pg_arena *keep;
static const catalogue *load(void) {
    if (compiled) return compiled;
    if (pg_tbl_nrules > WORDS * 64) return NULL;
    keep = pg_arena_new();
    catalogue *c = pg_alloc(keep, sizeof(*c));
    c->r = pg_alloc(keep, (size_t)pg_tbl_nrules * sizeof(crule));
    c->nwords = (pg_tbl_nrules + 63) / 64;
    for (int i = 0; i < pg_tbl_nrules; i++) {
        const pg_rule *t = &pg_tbl_rules[i];
        crule *r = &c->r[i];
        r->start = pg_rx(t->start, 0);
        if (t->rows) r->rows = pg_rx(t->rows, 0);
        if (t->ahead) r->ahead = pg_rx(t->ahead, 0);
        if (t->skip) r->skip = pg_rx(t->skip, 0);
        if (t->epi_until) r->epi = pg_rx(t->epi_until, 0);
        for (int k = 0; t->until && t->until[k] && k < 8; k++) r->until[r->nuntil++] = pg_rx(t->until[k], 0);
        unsigned char set[32];
        int ws;
        const uint64_t bit = 1ull << (i % 64);
        if (!pg_re_first(r->start, set, &ws)) c->always[i / 64] |= bit;
        else for (int b = 0; b < 256; b++)
            if ((set[b >> 3] >> (b & 7)) & 1) (ws ? c->lead : c->first)[b][i / 64] |= bit;
    }
    compiled = c;
    return c;
}
static inline int matches(const pg_re *r, pg_span l) {
    pg_match m;
    return pg_re_at(r, l.s, l.n, 0, &m);
}
static int choose(const catalogue *c, const pg_text *t, size_t index) {
    const pg_span l = pg_line(t, index);
    size_t k = 0;
    while (k < l.n && (l.s[k] == ' ' || (l.s[k] >= 9 && l.s[k] <= 13))) k++;
    const unsigned char c0 = l.n ? (unsigned char)l.s[0] : 0, cw = k < l.n ? (unsigned char)l.s[k] : 0;
    for (int w = 0; w < c->nwords; w++) {
        uint64_t bits = c->always[w] | c->lead[cw][w] | c->first[c0][w];
        while (bits) {
            const int i = w * 64 + __builtin_ctzll(bits);
            bits &= bits - 1;
            const crule *r = &c->r[i];
            if (!matches(r->start, l)) continue;
            if (r->ahead) {
                /* the next three lines joined by newlines */
                if (index + 1 >= t->nl) { if (!matches(r->ahead, (pg_span){"", 0})) continue; }
                else {
                    const size_t last = index + 4 < t->nl ? index + 4 : t->nl;
                    const char *b = pg_line(t, index + 1).s;
                    const pg_span e = pg_line(t, last - 1);
                    if (!matches(r->ahead, (pg_span){b, (size_t)(e.s + e.n - b)})) continue;
                }
            }
            return i;
        }
    }
    return -1;
}
static size_t extent(const catalogue *c, int i, const pg_text *t, size_t index) {
    const crule *r = &c->r[i];
    const int within = pg_tbl_rules[i].within;
    size_t end = index + 1;
    if (r->nuntil) {
        const size_t limit = !within ? t->nl : index + (size_t)within < t->nl ? index + (size_t)within : t->nl;
        for (int k = 0; k < r->nuntil; k++) {
            while (end < limit && !matches(r->until[k], pg_line(t, end))) end++;
            if (end >= limit) return within ? index + 1 : t->nl;
            end++;
        }
    }
    if (r->rows) while (end < t->nl && matches(r->rows, pg_line(t, end))) end++;
    return end;
}

/* the sorted distinct numbers a parsed field holds */
typedef struct { double *x; size_t n, cap; } nums;
static inline void keep_num(nums *v, double x) { if (!isnan(x)) PG_VPUSH(v->x, v->n, v->cap, x); }
static inline int wordish(unsigned char c) {
    return (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_' || c >= 128;
}
static inline int isd(char c) { return c >= '0' && c <= '9'; }
/* the next printed decimal at or after *pos; returns its length or 0 */
static size_t decimal(const char *s, size_t n, size_t *pos) {
    for (size_t i = *pos; i < n; i++) {
        size_t p = i;
        if ((s[p] == '-' || s[p] == '+') && i && isd(s[i - 1])) p++;
        else {
            if (i && (wordish((unsigned char)s[i - 1]) || s[i - 1] == '.')) continue;
            if (s[p] == '-' || s[p] == '+') p++;
        }
        if (p < n && isd(s[p])) {
            while (p < n && isd(s[p])) p++;
            if (p >= n || s[p] != '.') continue;
            p++;
            while (p < n && isd(s[p])) p++;
        } else if (p + 1 < n && s[p] == '.' && isd(s[p + 1])) {
            p++;
            while (p < n && isd(s[p])) p++;
        } else continue;
        if (p < n && (s[p] | 32) >= 'd' && (s[p] | 32) <= 'e') {
            size_t q = p + 1;
            if (q < n && (s[q] == '-' || s[q] == '+')) q++;
            if (q < n && isd(s[q])) { while (q < n && isd(s[q])) q++; p = q; }
        }
        if (p < n && (wordish((unsigned char)s[p]) || s[p] == '.')) continue;
        *pos = i;
        return p - i;
    }
    return 0;
}
static void collect(const pg_val *v, nums *out) {
    switch (v->t) {
    case PG_INT: keep_num(out, (double)v->u.i); break;
    case PG_NUM: keep_num(out, v->u.d); break;
    case PG_STR: {
        size_t pos = 0, len;
        while ((len = decimal(v->u.s, v->n, &pos))) { keep_num(out, pg_pf(v->u.s + pos, len)); pos += len; }
        break;
    }
    case PG_VEC: for (uint32_t i = 0; i < v->n; i++) keep_num(out, v->u.f[i]); break;
    case PG_IVEC: for (uint32_t i = 0; i < v->n; i++) keep_num(out, (double)v->u.l[i]); break;
    case PG_ARR: for (uint32_t i = 0; i < v->n; i++) collect(v->u.a[i], out); break;
    case PG_OBJ: for (uint32_t i = 0; i < v->n; i++) collect(v->u.o[i].v, out); break;
    default: break;
    }
}
static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
/* whether some value rounds to the printed decimal */
static int held(const nums *v, const char *token, size_t len) {
    const double value = pg_pf(token, len);
    int decimals = 0, exponent = 0, dot = 0;
    for (size_t i = 0; i < len; i++) {
        const char c = token[i];
        if ((c | 32) == 'e' || (c | 32) == 'd') {
            char buf[16] = {0};
            memcpy(buf, token + i + 1, len - i - 1 < 15 ? len - i - 1 : 15);
            exponent = atoi(buf);
            break;
        }
        if (dot) decimals++;
        if (c == '.') dot = 1;
    }
    static const double p10[] = {
        1e-18, 1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6,
        1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10,
        1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
    const int e = exponent - decimals;
    const double scale = (e >= -18 && e <= 18) ? p10[e + 18] : pow(10.0, e);
    const double width = 0.5 * scale * 1.0001;
    size_t lo = 0, hi = v->n;
    while (lo < hi) { const size_t mid = (lo + hi) / 2; if (v->x[mid] < value - width) lo = mid + 1; else hi = mid; }
    return lo < v->n && v->x[lo] <= value + width;
}
typedef struct field { struct field *next; int job; const char *name; nums v; } field;
static const nums *values(field **cache, const pg_val *jobs, int job, const char *name) {
    for (field *f = *cache; f; f = f->next) if (f->job == job && !strcmp(f->name, name)) return &f->v;
    field *f = pg_alloc(pg_tmp(), sizeof(*f));
    f->job = job;
    f->name = name;
    const pg_val *record = pg_get(pg_at(jobs, (size_t)job), name);
    if (record) collect(record, &f->v);
    if (f->v.n) pg_sort(f->v.x, f->v.n, sizeof(double), cmp_double);
    f->next = *cache;
    *cache = f;
    return &f->v;
}
static void count_in(pg_arena *a, pg_val *obj, const char *key, size_t by) {
    pg_val *v = pg_get(obj, key);
    if (v) v->u.i += (long long)by;
    else pg_add(a, obj, key, pg_int(a, (long long)by));
}
pg_val *pg_account(pg_arena *a, const char *text, size_t n, const pg_val *jobs) {
    const catalogue *c = load();
    if (!c) return NULL;
    const size_t mark = pg_mark(pg_tmp());
    const pg_text t = pg_index(pg_tmp(), text, n);
    offs starts = {0};
    offs_push(&starts, 0);
    int seen_command = 0;
    for (const char *p = text; (p = pg_memfind(p, (size_t)(text + n - p), "Initial command:")); p += 16) {
        const size_t li = pg_lineno(&t, (size_t)(p - text)) - 1;
        if (pg_starts(pg_strip(t.s + t.off[li], pg_line(&t, li).n), "Initial command:") && seen_command++) offs_push(&starts, li);
    }
    pg_val *counts = pg_obj(a), *reasons = pg_obj(a), *unaccounted = pg_arr(a), *unverified = pg_arr(a);
    field *cache = NULL;
    char *seen = NULL;
    size_t nseen = 0, decoded = 0, index = 0;
    seen = pg_alloc(pg_tmp(), (size_t)pg_tbl_nrules * (starts.n + 1));
    nseen = starts.n;
    while (index < t.nl) {
        const int i = choose(c, &t, index);
        if (i < 0) {
            const pg_span l = pg_line(&t, index);
            pg_val *o = pg_obj(a);
            pg_add(a, o, "line", pg_int(a, (long long)index + 1));
            pg_add(a, o, "text", pg_strn(a, l.s, l.n));
            pg_push(a, unaccounted, o);
            index++;
            continue;
        }
        const pg_rule *rule = &pg_tbl_rules[i];
        size_t end = extent(c, i, &t, index);
        count_in(a, counts, rule->id, end - index);
        const int job = (int)offs_lt(&starts, index + 1) - 1;
        const char *reason = rule->ignore;
        if (rule->repeat) {
            char *s = &seen[(size_t)i * (nseen + 1) + (size_t)job];
            reason = *s ? rule->repeat : NULL;
            *s = 1;
        }
        if (!reason) {
            decoded += end - index;
            char jstack[1024], *jheap = NULL;
            const char *joined = NULL;
            size_t njoined = 0;
            if (rule->joined) {
                size_t total = 0;
                for (size_t k = index; k < end; k++) total += pg_line(&t, k).n;
                char *b = total + 1 <= sizeof(jstack) ? jstack : (jheap = pg_tmalloc(total + 1));
                for (size_t k = index; k < end; k++) {
                    const pg_span l = pg_line(&t, k);
                    if (l.n) { memcpy(b + njoined, l.s + 1, l.n - 1); njoined += l.n - 1; }
                }
                b[njoined] = 0;
                joined = b;
            }
            const size_t last = rule->joined ? index + 1 : end;
            for (size_t k = index; k < last; k++) {
                pg_span s = joined ? (pg_span){joined, njoined} : pg_line(&t, k);
                char sstack[1024], *sheap = NULL;
                if (c->r[i].skip) {
                    char *b = s.n * 2 + 1 <= sizeof(sstack) ? sstack : (sheap = pg_tmalloc(s.n * 2 + 1));
                    size_t w = 0, from = 0;
                    pg_match m;
                    for (size_t pos = 0; nxt(c->r[i].skip, s.s, s.n, &pos, &m);) {
                        memcpy(b + w, s.s + from, m.b[0] - from);
                        w += m.b[0] - from;
                        b[w++] = ' ';
                        from = m.e[0];
                    }
                    memcpy(b + w, s.s + from, s.n - from);
                    s = (pg_span){b, w + s.n - from};
                }
                pg_val *missing = NULL;
                size_t pos = 0, len;
                while ((len = decimal(s.s, s.n, &pos))) {
                    int ok = 0;
                    for (int f = 0; rule->fields && rule->fields[f] && !ok; f++)
                        ok = held(values(&cache, jobs, job, rule->fields[f]), s.s + pos, len);
                    if (!ok) {
                        if (!missing) missing = pg_arr(a);
                        pg_push(a, missing, pg_strn(a, s.s + pos, len));
                    }
                    pos += len;
                }
                if (missing) {
                    const pg_span l = pg_line(&t, k);
                    pg_val *o = pg_obj(a), *fields = pg_arr(a);
                    for (int f = 0; rule->fields && rule->fields[f]; f++) pg_push(a, fields, pg_str(a, rule->fields[f]));
                    pg_add(a, o, "line", pg_int(a, (long long)k + 1));
                    pg_add(a, o, "text", pg_strn(a, l.s, l.n));
                    pg_add(a, o, "rule", pg_str(a, rule->id));
                    pg_add(a, o, "fields", fields);
                    pg_add(a, o, "missing", missing);
                    pg_push(a, unverified, o);
                }
                pg_tfree(sheap);
            }
            pg_tfree(jheap);
        } else count_in(a, reasons, reason, end - index);
        if (rule->epi_until) {
            size_t close = end;
            while (close < t.nl && !matches(c->r[i].epi, pg_line(&t, close))) close++;
            if (close < t.nl) {
                count_in(a, counts, rule->id, close - end);
                count_in(a, reasons, rule->epi_ignore, close - end);
                end = close;
            }
        }
        index = end;
    }
    pg_val *out = pg_obj(a);
    pg_add(a, out, "lines", pg_int(a, (long long)t.nl));
    pg_add(a, out, "rules", counts);
    pg_add(a, out, "reasons", reasons);
    pg_add(a, out, "decoded", pg_int(a, (long long)decoded));
    pg_add(a, out, "unaccounted", unaccounted);
    pg_add(a, out, "unverified", unverified);
    pg_release(pg_tmp(), mark);
    return out;
}
pg_val *pg_line_coverage(pg_arena *a, const char *path) {
    pg_arena *work = pg_arena_new();
    size_t n = 0;
    const char *text = pg_slurp(work, path, &n);
    pg_val *log = text ? pg_parse_log(work, text, n, path, NULL) : NULL;
    pg_val *out = pg_account(a, text ? text : "", text ? n : 0, pg_get(log, "jobs"));
    pg_arena_free(work);
    return out;
}
