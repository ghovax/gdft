#include "log.h"

static pg_val *arch_value(J *j, const char *s, size_t n) {
    pg_val *list = ARR();
    size_t b = 0;
    for (size_t i = 0; i <= n; i++) {
        if (i < n && s[i] != ',') continue;
        pg_span p = {s + b, i - b};
        b = i + 1;
        if (pg_isint(p.s, p.n) && p.n < 19) { PUSH(list, INTV(strtoll(p.s, NULL, 10))); continue; }
        pg_span t = pg_strip(p.s, p.n);
        char buf[96];
        if (!t.n || t.n >= sizeof(buf) || memchr(t.s, 'x', t.n) || memchr(t.s, 'X', t.n)) return pg_strn(j->a, s, n);
        memcpy(buf, t.s, t.n); buf[t.n] = 0;
        char *end;
        double v = strtod(buf, &end);
        if (*end) return pg_strn(j->a, s, n);
        PUSH(list, NUMV(v));
    }
    return list->n == 1 ? list->u.a[0] : list;
}
typedef struct { pg_span *v; size_t n, cap; } spans;
static void spans_push(spans *s, const char *p, size_t n) {
    if (s->n == s->cap) { s->cap = s->cap * 2 + 16; s->v = pg_trealloc(s->v, s->cap * sizeof(pg_span)); }
    s->v[s->n++] = (pg_span){p, n};
}
static void split_by(spans *out, pg_span t, char sep, int doubled) {
    size_t b = 0, w = doubled ? 2 : 1;
    for (size_t i = 0; i + w <= t.n; i++) {
        if (t.s[i] != sep || (doubled && t.s[i + 1] != sep)) continue;
        spans_push(out, t.s + b, i - b);
        i += w - 1;
        b = i + 1;
    }
    spans_push(out, t.s + b, t.n - b);
}
pg_val *pg_archive_entry(pg_arena *a, const char *s, size_t n) {
    J local = {.a = a, .s = s, .n = n}, *j = &local;
    char *text = pg_tmalloc(n + 2);
    size_t len = 0;
    const char *p = s, *e = s + n;
    while (p < e) {
        const char *q = memchr(p, '\n', (size_t)(e - p));
        const char *le = q ? q : e, *lb = p;
        if (lb < le && *lb == ' ') lb++;
        memcpy(text + len, lb, (size_t)(le - lb));
        len += (size_t)(le - lb);
        p = q ? q + 1 : e;
        if (len >= 2) {
            size_t t = len;
            while (t && (text[t - 1] == ' ' || text[t - 1] == '\t')) t--;
            if (t >= 2 && text[t - 1] == '@' && text[t - 2] == text[1]) break;
        }
    }
    while (len && (text[len - 1] == ' ' || text[len - 1] == '\t')) len--;
    char *body = pg_dup(a, text, len);
    pg_tfree(text);
    if (len < 4) return NULL;
    const char sep = body[1];
    if (len >= 2 && body[len - 1] == '@' && body[len - 2] == sep) len -= 2;
    spans sec = {0}, head = {0}, mol = {0};
    split_by(&sec, (pg_span){body, len}, sep, 1);
    pg_val *out = NULL;
    if (sec.n < 4) goto done;
    split_by(&head, sec.v[0], sep, 0);
    split_by(&mol, sec.v[3], sep, 0);
    if (head.n < 9 || !mol.n) goto done;
    char *end;
    long charge = strtol(mol.v[0].s, &end, 10);
    if (*end != ',') goto done;
    long mult = strtol(end + 1, NULL, 10);
    pg_val *atoms = ARR(), *zmatrix = ARR();
    int zm = 0, first = 1;
    for (size_t r = 1; r < mol.n; r++) {
        if (!mol.v[r].n) continue;
        spans f = {0};
        split_by(&f, mol.v[r], ',', 0);
        if (first) { zm = f.n == 1; first = 0; }
        pg_val *row = ARR();
        if (zm) for (size_t k = 0; k < f.n; k++) PUSH(row, pg_strn(a, f.v[k].s, f.v[k].n));
        else {
            PUSH(row, pg_strn(a, f.v[0].s, f.v[0].n));
            for (size_t k = f.n >= 3 ? f.n - 3 : 0; k < f.n; k++) PUSH(row, NUMV(pg_pf(f.v[k].s, f.v[k].n)));
        }
        PUSH(zm ? zmatrix : atoms, row);
        pg_tfree(f.v);
    }
    size_t natom = atoms->n ? atoms->n : zmatrix->n;
    pg_val *variables = OBJ(), *props = OBJ(), *arrays = OBJ();
    size_t pstart = 4;
    for (size_t i = 4; i < sec.n; i++) if (pg_starts(sec.v[i], "Version=")) { pstart = i; break; }
    for (size_t i = 4; i < pstart && i < sec.n; i++) {
        spans f = {0};
        split_by(&f, sec.v[i], sep, 0);
        for (size_t k = 0; k < f.n; k++) {
            if (!f.v[k].n) continue;
            const char *eq = memchr(f.v[k].s, '=', f.v[k].n);
            size_t nk = eq ? (size_t)(eq - f.v[k].s) : f.v[k].n;
            SET(variables, pg_dup(a, f.v[k].s, nk), pg_strn(a, eq ? eq + 1 : "", eq ? f.v[k].n - nk - 1 : 0));
        }
        pg_tfree(f.v);
    }
    for (size_t i = pstart; i < sec.n; i++) {
        pg_span x = sec.v[i];
        if (!x.n) continue;
        size_t c = 0;
        while (c < x.n && x.s[c] != ',') c++;
        if (memchr(x.s, '=', c)) {
            spans f = {0};
            split_by(&f, x, sep, 0);
            for (size_t k = 0; k < f.n; k++) {
                if (!f.v[k].n) continue;
                const char *eq = memchr(f.v[k].s, '=', f.v[k].n);
                size_t nk = eq ? (size_t)(eq - f.v[k].s) : f.v[k].n;
                SET(props, pg_dup(a, f.v[k].s, nk), arch_value(j, eq ? eq + 1 : "", eq ? f.v[k].n - nk - 1 : 0));
            }
            pg_tfree(f.v);
            continue;
        }
        pg_val *v = arch_value(j, x.s, x.n);
        if (v->t != PG_ARR) { pg_val *l = ARR(); PUSH(l, v); v = l; }
        if (v->n == 3 * natom * (3 * natom + 1) / 2) SET(arrays, "force_constants", v);
        else if (v->n == 3 * natom) SET(arrays, "first_derivatives", v);
        else {
            pg_val *u = pg_get(arrays, "unrecognized");
            if (!u) { u = ARR(); SET(arrays, "unrecognized", u); }
            PUSH(u, v);
        }
    }
    out = OBJ();
    pg_span host = head.v[2];
    if (pg_starts(host, "GINC-")) host.s += 5, host.n -= 5;
    ADD(out, "host", pg_strn(a, host.s, host.n));
    static const char *const names[] = {"job_type", "method", "basis", "formula", "user", "date"};
    for (int k = 0; k < 6; k++) ADD(out, names[k], pg_strn(a, head.v[3 + k].s, head.v[3 + k].n));
    ADD(out, "route", pg_strn(a, sec.v[1].s, sec.v[1].n));
    ADD(out, "title", pg_strn(a, sec.v[2].s, sec.v[2].n));
    ADD(out, "charge", INTV(charge));
    ADD(out, "multiplicity", INTV(mult));
    ADD(out, "atoms", atoms);
    ADD(out, "zmatrix", zmatrix);
    ADD(out, "variables", variables);
    ADD(out, "properties", props);
    ADD(out, "arrays", arrays);
done:
    pg_tfree(sec.v); pg_tfree(head.v); pg_tfree(mol.v);
    return out;
}
pg_val *pg_read_archives(J *j) {
    pg_val *out = ARR();
    if (!pg_contains(j->s, j->n, "1\\1\\") && !pg_contains(j->s, j->n, "1|1|")) return out;
    pg_match m;
    (void)m;
    for (size_t pos = 0; pos < j->n; ) {
        const char *a1 = pg_memfind(j->s + pos, j->n - pos, " 1\\1\\");
        const char *a2 = pg_memfind(j->s + pos, j->n - pos, " 1|1|");
        const char *hit = (a1 && a2) ? (a1 < a2 ? a1 : a2) : (a1 ? a1 : a2);
        if (!hit) break;
        size_t off = (size_t)(hit - j->s);
        pos = off + 5;
        if (off > 0 && j->s[off - 1] != '\n') continue;
        pg_val *e = pg_archive_entry(j->a, j->s + off, j->n - off);
        if (e) PUSH(out, e);
    }
    return out;
}
