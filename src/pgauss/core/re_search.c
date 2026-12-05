#include "re.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define firstset pg_re_firstset
/* rarity of a byte in Gaussian output: higher is rarer */
static int rarity(unsigned char c) {
    if (c == ' ') return 0;
    if (c >= '0' && c <= '9') return 1;
    if (c == '.' || c == '-') return 1;
    if (strchr("etaoinsr", c)) return 2;
    if (c == '=' || c == '\n') return 3;
    if (c >= 'a' && c <= 'z') return 4;
    if (c >= 'A' && c <= 'Z') return 5;
    return 6;
}
typedef unsigned char v16 __attribute__((vector_size(16)));
/* which of the sixteen starts at s have byte x at i and byte y at k */
static inline v16 both(const char *s, size_t i, size_t k, v16 x, v16 y) {
    v16 a, b;
    memcpy(&a, s + i, 16);
    memcpy(&b, s + k, 16);
    return (v16)((a == x) & (b == y));
}
static inline int any(v16 v) {
    uint64_t half[2];
    memcpy(half, &v, 16);
    return (half[0] | half[1]) != 0;
}
static inline unsigned char to_low(unsigned char c) { return (unsigned)(c - 'A') < 26u ? (unsigned char)(c + 32) : c; }
static inline int lit_eq(const char *p, const char *lit, size_t len, int icase) {
    if (!icase) return !memcmp(p, lit, len);
    for (size_t i = 0; i < len; i++) if (to_low((unsigned char)p[i]) != (unsigned char)lit[i]) return 0;
    return 1;
}
static inline v16 both_i(const char *s, size_t i, size_t k, v16 x, v16 y) {
    v16 a, b;
    memcpy(&a, s + i, 16);
    memcpy(&b, s + k, 16);
    const v16 aA = (v16){0} + 'A', aZ = (v16){0} + 'Z', d = (v16){0} + 32;
    a |= (v16)((a >= aA) & (a <= aZ)) & d;
    b |= (v16)((b >= aA) & (b <= aZ)) & d;
    return (v16)((a == x) & (b == y));
}
static const char *find_lit(const pg_re *r, const char *s, size_t n, size_t from) {
    const size_t len = (size_t)r->nlit, off = (size_t)r->rare;
    const int icase = (r->flags & PG_RE_I) != 0;
    if (len > n) return NULL;
    if (len > 1) { /* 64 starts at a time must agree on two bytes of the literal */
        const size_t two = off == len - 1 ? 0 : len - 1;
        const v16 x = (v16){0} + (unsigned char)r->lit[off], y = (v16){0} + (unsigned char)r->lit[two];
        for (; from + 63 <= n - len; from += 64) {
            const char *at = s + from;
            v16 hit[4];
            if (icase) for (int q = 0; q < 4; q++) hit[q] = both_i(at + 16 * q, off, two, x, y);
            else for (int q = 0; q < 4; q++) hit[q] = both(at + 16 * q, off, two, x, y);
            if (!any(hit[0] | hit[1] | hit[2] | hit[3])) continue;
            for (int h = 0; h < 8; h++) {
                uint64_t bits;
                memcpy(&bits, (const char *)hit + 8 * h, 8);
                for (bits &= 0x8080808080808080ull; bits; bits &= bits - 1) {
                    const char *q = at + 8 * h + __builtin_ctzll(bits) / 8;
                    if (lit_eq(q, r->lit, len, icase)) return q;
                }
            }
        }
        if (from > n - len) return NULL;
    }
    if (icase) {
        const unsigned char target = (unsigned char)r->lit[off];
        for (size_t i = from; i <= n - len; i++)
            if (to_low((unsigned char)s[i + off]) == target && lit_eq(s + i, r->lit, len, 1)) return s + i;
        return NULL;
    }
    const char *p = s + from + off, *end = s + n - len + off + 1;
    while (p < end) {
        p = memchr(p, r->lit[off], (size_t)(end - p));
        if (!p) return NULL;
        if (!memcmp(p - off, r->lit, (size_t)r->nlit)) return p - off;
        p++;
    }
    return NULL;
}
int pg_re_search(const pg_re *r, const char *s, size_t n, size_t from, pg_match *m) {
    if (from > n) return 0;
    if (r->plan == 1) {
        for (const char *q = find_lit(r, s, n, from); q; q = find_lit(r, s, n, (size_t)(q - s) + 1))
            if (pg_re_attempt(r, s, n, (size_t)(q - s), m)) return 1;
        return 0;
    }
    if (r->plan == 2) {
        size_t done = 0; /* line starts below this have been tried */
        for (const char *q = find_lit(r, s, n, from); q; q = find_lit(r, s, n, (size_t)(q - s) + 1)) {
            size_t ls = (size_t)(q - s);
            while (ls > 0 && s[ls - 1] != '\n') ls--;
            if (r->spans) { /* leading \s may start on earlier blank lines */
                size_t top = ls;
                while (top > done) {
                    size_t prev = top - 1;
                    while (prev > 0 && s[prev - 1] != '\n') prev--;
                    size_t k = prev;
                    while (k < top && (s[k] == ' ' || s[k] == '\t' || s[k] == '\n' || s[k] == '\r' || s[k] == '\f')) k++;
                    if (k < top) break;
                    top = prev;
                }
                for (; top < ls; ) {
                    if (top >= from && top >= done && pg_re_attempt(r, s, n, top, m)) return 1;
                    while (s[top] != '\n') top++;
                    top++;
                }
            }
            if (ls >= from && ls >= done && pg_re_attempt(r, s, n, ls, m)) return 1;
            done = ls + 1;
        }
        return 0;
    }
    if (r->plan == 3) {
        size_t p = from;
        if (p && s[p - 1] != '\n') {
            const char *nl = memchr(s + p, '\n', n - p);
            if (!nl) return 0;
            p = (size_t)(nl - s) + 1;
        }
        while (p <= n) {
            if (pg_re_attempt(r, s, n, p, m)) return 1;
            const char *nl = memchr(s + p, '\n', n - p);
            if (!nl) break;
            p = (size_t)(nl - s) + 1;
        }
        return 0;
    }
    if (r->plan == 4) {
        size_t next = from;
        for (const char *q = find_lit(r, s, n, from); q; q = find_lit(r, s, n, (size_t)(q - s) + 1)) {
            size_t at = (size_t)(q - s), ls = at;
            while (ls > next && s[ls - 1] != '\n') ls--;
            for (size_t p = ls > next ? ls : next; p <= at; p++)
                if ((!r->has_first || has(&r->first, (unsigned char)s[p])) && pg_re_attempt(r, s, n, p, m)) return 1;
            next = at + 1;
        }
        return 0;
    }
    for (size_t p = from; p <= n; p++) {
        if (r->has_first) {
            while (p < n && !has(&r->first, (unsigned char)s[p])) p++;
            if (p >= n) return 0;
        }
        if (pg_re_attempt(r, s, n, p, m)) return 1;
    }
    return 0;
}
static int can_newline(const ast *a) {
    switch (a->t) {
    case A_LIT: return a->c == '\n';
    case A_SET: return has(&a->set, '\n');
    case A_BREF: return 1;
    case A_LOOK: case A_BOL: case A_EOL: case A_SOS: case A_EOS: case A_WB: case A_NWB: return 0;
    default: for (int i = 0; i < a->nk; i++) if (can_newline(a->k[i])) return 1; return 0;
    }
}
static void flatten(const ast *a, const ast **out, int *n, int cap) {
    if (*n >= cap) return;
    if (a->t == A_SEQ) for (int i = 0; i < a->nk; i++) flatten(a->k[i], out, n, cap);
    else if (a->t == A_GRP) flatten(a->k[0], out, n, cap);
    else out[(*n)++] = a;
}
void pg_re_plan(pg_re *r, const ast *root) {
    const ast *f[256];
    int n = 0;
    flatten(root, f, &n, 256);
    int bol = n && f[0]->t == A_BOL;
    int ic = (r->flags & PG_RE_I) != 0;
    #define IS_LIT(node) ((node)->t == A_LIT || (ic && (node)->t == A_SET && (node)->c >= 'a' && (node)->c <= 'z'))
    int best = -1, blen = 0;
    for (int i = 0; i < n;) {
        if (!IS_LIT(f[i])) { i++; continue; }
        int j = i;
        while (j < n && IS_LIT(f[j])) j++;
        if (j - i > blen) { best = i; blen = j - i; }
        i = j;
    }
    if (n && IS_LIT(f[0])) {
        best = 0; blen = 0;
        while (blen < n && IS_LIT(f[blen])) blen++;
    }
    #undef IS_LIT
    if (blen > 63) blen = 63;
    r->nlit = blen;
    for (int i = 0; i < blen; i++) r->lit[i] = (char)f[best + i]->c;
    for (int i = 0; i < blen; i++) if (rarity((unsigned char)r->lit[i]) > rarity((unsigned char)r->lit[r->rare])) r->rare = i;
    cset s = {{0}};
    r->has_first = firstset(r->start, &s, 0);
    r->first = s;
    int cross = 0, only_space = 1;
    for (int i = 0; i < best; i++) if (can_newline(f[i])) {
        cross = 1;
        const ast *a = f[i]->t == A_REP ? f[i]->k[0] : f[i];
        if (!(a->t == A_SET && has(&a->set, ' ') && !has(&a->set, 'a') && !has(&a->set, '0'))) only_space = 0;
    }
    if (best == 0 && blen) r->plan = 1;
    else if (bol && blen >= 1 && (!cross || only_space)) { r->plan = 2; r->spans = cross; }
    else if (bol) r->plan = 3;
    else if (blen >= 2 && !cross) r->plan = 4;
    else r->plan = 0;
}
